"""Server-side source and vector adapters for the model-free retrieval core."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from ragtime.core.app_settings import get_app_settings
from ragtime.core.database import get_db
from ragtime.core.faiss_concurrency import faiss_search_coordinator
from ragtime.core.logging import get_logger
from ragtime.indexer.embedding_errors import EmbeddingOperationError
from ragtime.indexer.faiss_refresh import QueryEmbeddingCache, embed_folder_query
from ragtime.indexer.vector_backends import get_faiss_backend, get_pgvector_backend
from ragtime.indexer.vector_utils import get_embeddings_model, public_index_name, search_pgvector_embeddings
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.local import BUILTIN_PROVIDER, builtin_fingerprint
from ragtime.search.policy import compatible
from ragtime.search.retrieval import SearchResult, format_hit, search
from ragtime.search.retrieval.legacy import LEGACY_RECOVERY, legacy_identity
from ragtime.search.storage import SearchStore

logger = get_logger(__name__)

_Authorize = Callable[[SearchScope], Awaitable[bool]]
_Semantic = Callable[[SearchGeneration, Sequence[float], int], Awaitable[Sequence[SearchHit]]]
_DOCUMENT_SOURCES = {"upload", "git"}
_SUMMARY_ORDINAL = -1  # The code splitter's ordinal for a file summary.
_COMMIT_FIELDS = ("type", "commit_hash", "subject", "author", "date")


def _vector_records(name: str, rows: Sequence[dict[str, Any]]) -> list[SearchRecord]:
    records = []
    for row in rows:
        if row.get("index_name") != name:
            continue
        metadata = row.get("metadata") or {}
        path = row.get("file_path") or metadata.get("file_path") or metadata.get("source")
        ordinal = row.get("chunk_index", metadata.get("chunk_index"))
        content = row.get("content")
        if isinstance(path, str) and path and type(ordinal) is int and ordinal >= _SUMMARY_ORDINAL and isinstance(content, str):
            labels = {}
            if metadata.get("type") == "git_commit":
                labels = {key: metadata[key] for key in _COMMIT_FIELDS if isinstance(metadata.get(key), str)}
            records.append(SearchRecord(path, content, ordinal, metadata=labels))
    return records


class _ServerQuery:
    """Keep model bindings and candidate sources local to one caller's query."""

    def __init__(self, db: Any, settings: dict[str, Any], index_names: Mapping[SearchScope, str]) -> None:
        self.store = SearchStore(db)
        self.db = db
        self.settings = settings
        self.index_names = index_names
        self.dbs: Mapping[str, Any] = {}
        self.documents: dict[SearchScope, Any] = {}
        self.legacy_errors: dict[SearchScope, str] = {}
        self._model_keys: dict[str, str] = {}
        self.query_cache: QueryEmbeddingCache = {}
        self.record_type: str | None = None

    def semantic_ready(self, generation: SearchGeneration) -> bool:
        if self.settings.get("search_mode") == "text":
            return False
        scope = generation.scope
        if scope.source not in _DOCUMENT_SOURCES:
            return True
        metadata = self.documents.get(scope)
        if metadata is not None:
            snapshot = getattr(metadata, "configSnapshot", None) or {}
            if metadata.vectorStoreType != generation.policy.backend or snapshot.get("search_mode") == "text" or snapshot.get("semantic_available") is False:
                return False
        if generation.policy.backend != "faiss":
            return True
        handle = self.dbs.get(scope.index_id)
        dimension = getattr(getattr(handle, "index", None), "d", None)
        return handle is not None and (not isinstance(dimension, int) or dimension == generation.policy.dimension)

    async def embed(self, policy: SearchPolicy, query: str) -> list[float] | None:
        builtin = policy.provider == BUILTIN_PROVIDER
        fingerprint = await asyncio.to_thread(builtin_fingerprint) if builtin else None
        if not compatible(policy, self.settings, fingerprint=fingerprint):
            return None
        settings = self.settings
        if builtin:
            # The default may now be an external provider. Never send this query to it.
            settings = {**settings, "embedding_provider": policy.provider, "embedding_model": policy.model, "embedding_dimensions": policy.dimension}
        model = await get_embeddings_model(settings, return_none_on_error=True)
        if model is None or (builtin and getattr(model, "fingerprint", None) != fingerprint):
            return None
        vector, key = await embed_folder_query(query, settings, model, cache=self.query_cache)
        if len(vector) != policy.dimension or not all(map(math.isfinite, vector)) or not any(vector):
            return None
        self._model_keys[policy.config_hash] = key
        return vector

    async def _documents(self, name: str, vector: Sequence[float], limit: int, *, legacy: bool = False) -> list[SearchRecord]:
        db = self.dbs.get(name)
        if db is None:
            raise LookupError("Document vectors unavailable")
        options: dict[str, Any] = {}
        if self.record_type == "git_commit":
            # LangChain filters after the nearest-neighbor fetch. Files can
            # occupy every position ahead of the first matching commit.
            total = db.index.ntotal
            if not total:
                return []
            options.update(filter={"type": "git_commit"}, fetch_k=total)
        if self.settings.get("search_use_mmr", True):
            options.setdefault("fetch_k", max(limit * 4, 20))
            docs = await faiss_search_coordinator.run(
                name,
                db.max_marginal_relevance_search_by_vector,
                vector,
                k=limit,
                lambda_mult=self.settings.get("search_mmr_lambda", 0.5),
                **options,
            )
        else:
            docs = await faiss_search_coordinator.run(name, db.similarity_search_by_vector, vector, k=limit, **options)
        if self.dbs.get(name) is not db:
            raise LookupError("Document vectors replaced")
        rows = [
            {
                "metadata": doc.metadata,
                "content": doc.page_content,
                # The handle is scoped by name; stored names go stale after a rename.
                "index_name": name,
                "chunk_index": doc.metadata.get("chunk_index", rank if legacy else None),
            }
            for rank, doc in enumerate(docs)
        ]
        return _vector_records(name, rows)

    async def document_current(self, scope: SearchScope, advertised: Mapping[str, Any]) -> bool:
        current = await self.db.indexmetadata.find_unique(where={"name": scope.index_id})
        original = self.documents.setdefault(scope, current)
        return bool(
            current
            and original
            and current.enabled
            and current.name == scope.index_id
            and current.sourceType == scope.source
            and current.id == original.id == (advertised.get("id") or current.id)
            and current.vectorStoreType == original.vectorStoreType == advertised.get("vector_store_type", current.vectorStoreType)
            and getattr(current, "path", None) == getattr(original, "path", None)
            and getattr(current, "configSnapshot", None) == getattr(original, "configSnapshot", None)
        )

    async def legacy(self, query: str, scope: SearchScope, limit: int) -> list[SearchHit] | None:
        try:
            return await self._legacy_documents(query, scope, limit)
        except EmbeddingOperationError as exc:
            # The cause can name private hosts; log only the sanitized message.
            logger.warning("Legacy semantic search unavailable: %s", exc)
            self.legacy_errors[scope] = str(exc)
        except Exception:
            self.legacy_errors[scope] = "Search error: Document vectors are unavailable."
        return None

    async def _legacy_documents(self, query: str, scope: SearchScope, limit: int) -> list[SearchHit] | None:
        """Require evidence from this index, never another source's global tracking."""
        name = scope.index_id
        metadata = self.documents[scope]
        backend = metadata.vectorStoreType
        snapshot = getattr(metadata, "configSnapshot", None) or {}
        if snapshot.get("search_mode") or backend not in {"faiss", "pgvector"}:
            return None
        width = getattr(metadata, "embeddingDimension", None)
        if backend == "faiss":
            handle = self.dbs.get(name)
            observed = getattr(getattr(handle, "index", None), "d", None)
            if isinstance(observed, int):
                if width and observed != width:
                    self.legacy_errors[scope] = LEGACY_RECOVERY
                    return None
                width = observed
        proof = legacy_identity(self.settings, snapshot=snapshot, dimension=width)
        if not proof:
            self.legacy_errors[scope] = LEGACY_RECOVERY
            return None
        if backend == "faiss" and self.dbs.get(name) is None:
            self.legacy_errors[scope] = "Search error: Document vectors are unavailable."
            return None
        model = await get_embeddings_model(self.settings)
        if not proof.matches(model):
            self.legacy_errors[scope] = LEGACY_RECOVERY
            return None
        vector, _ = await embed_folder_query(query, self.settings, model, cache=self.query_cache)
        if not any(vector) or not all(map(math.isfinite, vector)) or (proof.dimension and len(vector) != proof.dimension):
            self.legacy_errors[scope] = LEGACY_RECOVERY
            return None
        if backend == "faiss":
            records = await self._documents(name, vector, limit, legacy=True)
        else:
            records = await self._pgvector_records(name, vector, limit)
        return [SearchHit(scope, record, 1 / rank, "semantic") for rank, record in enumerate(records, 1)]

    async def _pgvector_records(self, name: str, vector: Sequence[float], limit: int) -> list[SearchRecord]:
        if self.record_type == "git_commit":
            rows = await search_pgvector_embeddings(
                table_name="filesystem_embeddings",
                query_embedding=list(vector),
                index_name=name,
                max_results=limit,
                extra_where="metadata->>'type' = 'git_commit'",
            )
        else:
            rows = await get_pgvector_backend().search(query_embedding=list(vector), index_name=name, max_results=limit)
        return _vector_records(name, rows)

    async def _records(self, generation: SearchGeneration, vector: Sequence[float], limit: int) -> list[SearchRecord]:
        scope = generation.scope
        name = scope.index_id if scope.source in _DOCUMENT_SOURCES else self.index_names.get(scope, "")
        if not public_index_name(name) or scope.source not in {*_DOCUMENT_SOURCES, "filesystem"}:
            raise LookupError("No scoped vector source")
        if generation.policy.backend == "pgvector":
            return await self._pgvector_records(name, vector, limit)
        elif generation.policy.backend == "faiss" and scope.source == "filesystem":
            rows = await get_faiss_backend().search(
                query_embedding=list(vector), index_name=name, max_results=limit, query_model=self._model_keys[generation.policy.config_hash]
            )
        elif generation.policy.backend == "faiss":
            return await self._documents(name, vector, limit)
        else:
            raise LookupError("Unknown vector backend")
        return _vector_records(name, rows)

    async def semantic(self, generation: SearchGeneration, vector: Sequence[float], limit: int) -> list[SearchHit]:
        candidates = await self._records(generation, vector, limit)
        if not candidates:
            return []
        # A backend publication may straddle a native generation switch. Never
        # return its payload or promote a replacement on the strength of an old vector.
        keys = [(record.path, record.ordinal) for record in candidates]
        current = {(record.path, record.ordinal): record for record in await self.store.lookup(generation, keys)}
        hits = []
        for rank, candidate in enumerate(candidates, 1):
            record = current.get((candidate.path, candidate.ordinal))
            if record is not None and record.content == candidate.content:
                hits.append(SearchHit(generation.scope, record, 1 / rank, "semantic"))
        return hits

    async def run(
        self,
        query: str,
        *,
        scopes: Sequence[SearchScope],
        reauthorize: _Authorize,
        limit: int,
        mode: str,
        semantic: _Semantic | None = None,
        legacy: Callable[[SearchScope], Awaitable[Sequence[SearchHit] | None]] | None = None,
        document_type: str | None = None,
        record_type: str | None = None,
    ) -> SearchResult:
        self.record_type = record_type
        if self.settings.get("search_mode") == "text":
            legacy = None
            if mode == "hybrid":
                mode = "text"
        return await search(
            query,
            store=self.store,
            scopes=scopes,
            reauthorize=reauthorize,
            mode=mode,
            limit=limit,
            embed_query=self.embed,
            semantic=semantic or self.semantic,
            legacy=legacy,
            semantic_ready=self.semantic_ready,
            document_type=document_type,
            record_type=record_type,
        )


async def search_server(
    query: str,
    *,
    scopes: Sequence[SearchScope],
    reauthorize: _Authorize,
    limit: int = 10,
    mode: str = "hybrid",
    semantic: _Semantic | None = None,
    index_names: Mapping[SearchScope, str] | None = None,
    document_type: str | None = None,
    query_cache: QueryEmbeddingCache | None = None,
    record_type: str | None = None,
) -> SearchResult:
    """Resolve compatible models only inside an authorized, active native search."""
    request = _ServerQuery(await get_db(), await get_app_settings(), index_names or {})
    if query_cache is not None:
        request.query_cache = query_cache
    if semantic is None and any(scope.source in _DOCUMENT_SOURCES for scope in scopes):
        from ragtime.rag import rag  # inline-import: keep; RAG components also call this adapter.

        request.dbs = rag.faiss_dbs

    async def authorized(scope: SearchScope) -> bool:
        if not await reauthorize(scope):
            return False
        return scope not in request.documents or await request.document_current(scope, {})

    async def git_legacy(scope: SearchScope) -> list[SearchHit] | None:
        if not await request.document_current(scope, {}):
            return None
        return await request.legacy(query, scope, limit)

    return await request.run(
        query,
        scopes=scopes,
        reauthorize=authorized,
        limit=limit,
        mode=mode,
        semantic=semantic,
        document_type=document_type,
        record_type=record_type,
        legacy=git_legacy if record_type == "git_commit" else None,
    )


def _entry(hit: SearchHit, max_chars: int) -> dict[str, Any]:
    content = hit.record.content
    truncated = 0 < max_chars < len(content)
    return {
        "index_name": hit.scope.index_id,
        "source": format_hit(hit).partition("\n")[0],
        "content": content[:max_chars] + "... (truncated)" if truncated else content,
        "truncated": truncated,
    }


async def search_documents(
    query: str,
    *,
    metadata: Sequence[dict],
    dbs: Mapping[str, Any],
    reauthorize: _Authorize,
    limit: int,
    max_chars_per_result: int,
    mode: str = "hybrid",
) -> tuple[list[dict], list[dict]]:
    """Search the caller's selected document indexes and check durable identity at delivery."""
    if mode not in ("hybrid", "text", "semantic"):
        raise ValueError("Unsupported query mode")
    selected = {
        SearchScope(item["source_type"], item["name"]): item
        for item in metadata
        if item.get("enabled", True) and item.get("source_type") in _DOCUMENT_SOURCES and public_index_name(item.get("name", ""))
    }
    unknown = {
        SearchScope("unknown", item["name"]): item
        for item in metadata
        if item.get("enabled", True) and item.get("source_type") == "unknown" and public_index_name(item.get("name", ""))
    }
    if not selected and not unknown:
        return [], []
    if not query.strip() or limit <= 0:
        return [], []
    db = await get_db()
    request = _ServerQuery(db, await get_app_settings(), {})
    request.dbs = dbs

    async def authorized(scope: SearchScope) -> bool:
        return scope in selected and await reauthorize(scope) and await request.document_current(scope, selected[scope])

    async def legacy(scope: SearchScope) -> list[SearchHit] | None:
        return await request.legacy(query, scope, limit)

    unknown_ready = [scope for scope, item in unknown.items() if await reauthorize(scope) and await request.document_current(scope, item)]
    entries: list[dict] = []
    issues: list[dict[str, Any]] = []
    if selected:
        result = await request.run(query, scopes=list(selected), reauthorize=authorized, limit=limit, mode=mode, legacy=legacy)
        entries = [_entry(hit, max_chars_per_result) for hit in result.hits]
        errors = request.legacy_errors
        if mode == "text" or request.settings.get("search_mode") == "text":
            for scope in result.missing_scopes:
                errors[scope] = "No text index is available. Explicitly rebuild this index in Text mode to enable model-free search."
        issues = [{"index_name": scope.index_id, "message": errors[scope]} for scope in result.missing_scopes if scope in errors]
        for scope in selected:
            if scope in errors or not (notice := result.semantic_notice(scope)):
                continue
            unavailable = scope in result.unavailable_scopes
            issues.append(
                {
                    "index_name": scope.index_id,
                    "message": notice,
                    "code": "semantic_unavailable" if unavailable else "partial_semantic_coverage",
                    "warning": not unavailable or mode != "semantic",
                }
            )
    for scope in unknown_ready:
        if await reauthorize(scope) and await request.document_current(scope, unknown[scope]):
            issues.append({"index_name": scope.index_id, "message": LEGACY_RECOVERY})
    return entries, issues
