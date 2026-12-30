"""Build native records and publish source-qualified generations with optional enrichment."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Any

from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.extraction import extract_chunks, is_excluded_content, is_excluded_path
from ragtime.search.local import BUILTIN_DIMENSION, BUILTIN_MODEL, BUILTIN_PROVIDER, builtin_fingerprint, get_builtin_embeddings
from ragtime.search.storage import SearchStore

_BATCH_SIZE = 32
_MAX_REPAIR_BATCHES = 32
_EmbedDocuments = Callable[[list[str]], Awaitable[Sequence[Sequence[float]]]]
_Metadata = Mapping[str, Any]
_logger = logging.getLogger(__name__)


def records_for_text(path: str, text: str, *, metadata: _Metadata | None = None, chunk_size: int = 1200, chunk_overlap: int = 100) -> list[SearchRecord]:
    """Extract the whole file once so that source spans and references are file-relative."""
    chunks = extract_chunks(path, text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        SearchRecord(path, chunk.content, ordinal, chunk.start_line, chunk.end_line, chunk.identifiers, {**(metadata or {}), **chunk.metadata})
        for ordinal, chunk in enumerate(chunks)
    ]


def _identifiers(metadata: _Metadata) -> list[str]:
    supplied = metadata.get("identifiers") or ()
    values: list[str] = [supplied] if isinstance(supplied, str) else list(supplied)
    for key in ("table_name", "table_schema", "part_number", "document_id", "filename"):
        if metadata.get(key) is not None:
            values.append(str(metadata[key]))
    return [value for value in values if isinstance(value, str) and value.strip()]


def records_for_chunks(
    path: str,
    chunks: Sequence[str],
    *,
    metadata: _Metadata | None = None,
    chunk_metadata: Sequence[_Metadata] | None = None,
    start_ordinal: int = 0,
) -> list[SearchRecord]:
    """Preserve sidecar text and ordinal alignment. Never invent file offsets from a split chunk."""
    if chunk_metadata is not None and len(chunk_metadata) != len(chunks):
        raise ValueError("Each chunk requires matching metadata")
    if is_excluded_path(path) or any(is_excluded_content(text) for text in chunks):
        return []
    common = metadata or {}
    shared = _identifiers(common)
    records = []
    for index, text in enumerate(chunks):
        details = {**common, **(chunk_metadata[index] if chunk_metadata is not None else {})}
        identifiers = [*shared, *_identifiers(details)]
        if not details.get("identifiers"):
            parts = extract_chunks(path, text, chunk_size=max(len(text), 1), chunk_overlap=0)
            identifiers.extend(name for part in parts for name in part.identifiers)
            if len(parts) == 1 and "structure" not in details:
                details["structure"] = parts[0].metadata["structure"]
        records.append(
            SearchRecord(path, str(text), start_ordinal + index, details.get("start_line"), details.get("end_line"), tuple(dict.fromkeys(identifiers)), details)
        )
    return records


async def begin_index(
    store: SearchStore,
    scope: SearchScope,
    policy: SearchPolicy,
    *,
    rebuild: bool = False,
    embed_documents: _EmbedDocuments | None = None,
    search_mode: str | None = None,
    asset_dir: Path | None = None,
) -> IndexWriter:
    """Bind an available pack before staging. An injected embedder must supply its own bound identity."""
    if search_mode not in (None, "text", "hybrid"):
        raise ValueError("Index search mode must be hybrid or text")
    enabled = policy.mode == "hybrid" and search_mode != "text"
    if enabled and policy.provider == BUILTIN_PROVIDER:
        if policy.model != BUILTIN_MODEL or policy.dimension != BUILTIN_DIMENSION:
            raise ValueError("An incompatible built-in identity requires an explicit rebuild")
        if embed_documents is None:
            try:
                fingerprint = await asyncio.to_thread(builtin_fingerprint, asset_dir=asset_dir)
                if not policy.config_hash:
                    policy = replace(policy, config_hash=fingerprint)
                enabled = bool(fingerprint) and fingerprint == policy.config_hash
                if enabled and policy.backend == "pgvector":
                    embed_documents = get_builtin_embeddings(asset_dir=asset_dir).aembed_documents
            except (ImportError, OSError, RuntimeError, ValueError):
                enabled = False
        elif not policy.config_hash:
            raise ValueError("A custom embedder requires an explicit pack fingerprint")
    if not enabled or policy.provider != BUILTIN_PROVIDER or policy.backend != "pgvector":
        embed_documents = None
    generation = await store.begin(scope, policy, rebuild=rebuild)
    return IndexWriter(store, generation, enabled, embed_documents)


class IndexWriter:
    """Single-owner staging lifecycle. Repairs happen only after a successful commit."""

    def __init__(self, store: SearchStore, generation: SearchGeneration, enabled: bool, embed_documents: _EmbedDocuments | None) -> None:
        self._store = store
        self.generation = generation
        self.semantic_available = enabled
        self._embed = embed_documents
        self._published = False
        self._aborted = False
        self._caller_transaction = False

    async def __aenter__(self) -> IndexWriter:
        self._require_pending()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        if not self._caller_transaction or exc_type is not None:
            await self.abort()
            return
        # An adapter may close an AsyncExitStack after handling its own transaction error.
        try:
            active = await self._store.active(self.generation.scope)
        except Exception:
            _logger.warning("Cannot confirm the caller's publication; leaving recovery to the next refresh.")
            return
        if active != self.generation:
            await self.abort()
            return
        self._published = True
        await self.repair_missing_embeddings()

    def _require_pending(self) -> None:
        if self._published or self._aborted or self._caller_transaction:
            raise RuntimeError("Index writer no longer accepts staged changes")

    async def _enrich(self, records: Sequence[SearchRecord]) -> list[SearchRecord]:
        if self._embed is None:
            return [replace(record, embedding=None) if record.embedding is not None else record for record in records]
        missing = [record.content for record in records if record.embedding is None]
        try:
            vectors = await self._embed(missing) if missing else ()
        except Exception:
            # Do not retry failing inference for every subsequent file, or repeat it during repair.
            self.semantic_available = False
            self._embed = None
            _logger.warning("Local enrichment is unavailable; retaining searchable text for a later refresh.")
            return list(records)
        if len(vectors) != len(missing):
            raise ValueError("Embedding count does not match the number of missing records")
        inputs = iter(vectors)
        enriched = []
        for record in records:
            vector = record.embedding if record.embedding is not None else next(inputs)
            if len(vector) != self.generation.policy.dimension or not all(math.isfinite(value) for value in vector) or not any(vector):
                raise ValueError("Invalid built-in embedding")
            enriched.append(replace(record, embedding=vector))
        return enriched

    async def stage(self, records: Sequence[SearchRecord]) -> int:
        self._require_pending()
        try:
            for offset in range(0, len(records), _BATCH_SIZE):
                batch = await self._enrich(records[offset : offset + _BATCH_SIZE])
                await self._store.stage(self.generation, batch)
        except BaseException:
            await self.abort()
            raise
        return len(records)

    async def remove(self, paths: Sequence[str]) -> None:
        self._require_pending()
        await self._store.remove(self.generation, paths)

    async def publish(self, *, tx: Any = None, before_publish: Callable[[Any], Awaitable[None]] | None = None) -> None:
        self._require_pending()
        if tx is not None:
            # The caller commits the inventory and the native generation as one unit.
            await self._store.publish(self.generation, tx=tx, before_publish=before_publish)
            self._caller_transaction = True
            return
        try:
            if before_publish is None:
                await self._store.publish(self.generation)
            else:
                await self._store.publish(self.generation, before_publish=before_publish)
        except Exception:
            # An interrupted commit reply is not proof that the transaction rolled back.
            if await self._store.active(self.generation.scope) != self.generation:
                raise
        self._published = True
        await self.repair_missing_embeddings()

    async def repair_missing_embeddings(self) -> int:
        """Bound the work per refresh; a failed model or a superseding generation ends this pass."""
        if not self._published or self._embed is None:
            return 0
        count = 0
        after: tuple[str, int] | None = None
        try:
            for _ in range(_MAX_REPAIR_BATCHES):
                missing = await self._store.missing_embeddings(self.generation, limit=_BATCH_SIZE, after=after)
                if not missing:
                    break
                batch = await self._enrich(missing)
                if not self.semantic_available:
                    break
                updated = await self._store.fill_embeddings(self.generation, batch)
                count += updated
                if updated != len(batch):
                    break
                after = batch[-1].path, batch[-1].ordinal
        except Exception:
            # The text and inventory have already committed; never signal a rollback to the source.
            self.semantic_available = False
            _logger.warning("Local vector repair deferred to the next refresh.")
        return count

    async def abort(self) -> None:
        if not self._published and not self._aborted:
            await self._store.abort(self.generation)
            self._aborted = True
