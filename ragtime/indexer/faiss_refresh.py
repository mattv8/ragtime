"""Validate a private copy of a folder generation before reusing its vectors."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections import defaultdict
from collections.abc import Awaitable, Iterator
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TypeVar
from weakref import WeakKeyDictionary

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from ragtime.core.faiss_concurrency import faiss_search_coordinator
from ragtime.indexer.faiss_serialization import safe_load_faiss
from ragtime.indexer.memory_utils import estimate_index_memory
from ragtime.indexer.models import AppSettings, FilesystemFileMetadata
from ragtime.indexer.resource_governor import resource_governor

T = TypeVar("T")
_writers: dict[str, asyncio.Task[Any]] = {}


class FolderBusyError(RuntimeError):
    """A conflicting operation already owns a physical folder index."""


class FolderMismatch(ValueError):
    """Positive evidence that a verified folder no longer matches this load."""


def folder_key(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower() or "default"


@contextmanager
def reserve_folder_names(*names: str | None) -> Iterator[None]:
    """Reserve all names before any mutation. Route/service nesting uses the same task."""
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("Folder writes require an asyncio task")
    keys = {folder_key(name) for name in names if name}
    if any(key in _writers and _writers[key] is not task for key in keys):
        raise FolderBusyError("A FAISS folder update is in progress; retry after it finishes.")
    acquired = keys - _writers.keys()
    _writers.update(dict.fromkeys(acquired, task))
    try:
        yield
    finally:
        for key in acquired:
            del _writers[key]


async def finish_folder_io(operation: Awaitable[T]) -> T:
    """Don't release admission, close the spool or roll back a pointer while its thread still runs."""
    task = asyncio.ensure_future(operation)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


def embedding_config_hash(settings: dict) -> str:
    """Use the same settings snapshot as the embedding factory, not a later DB read."""
    fields = ("embedding_provider", "embedding_model", "embedding_dimensions", "openai_compatible_base_url")
    return AppSettings.model_validate({key: settings[key] for key in fields if key in settings}).get_embedding_config_hash()


def embedding_model_key(config_hash: str, embeddings: Any) -> str:
    """Include the actual provider endpoint without writing it into the generation."""
    actual = [getattr(embeddings, key, None) for key in ("provider", "model", "endpoint")]
    if actual[0] == "builtin":
        fingerprint = embeddings.fingerprint
        settings_key = f"builtin:{embeddings.model}:{embeddings.dimension}"
        if not fingerprint or config_hash not in (settings_key, fingerprint):
            raise FolderMismatch("Built-in embedding pack does not match the folder generation")
        config_hash = fingerprint
    return hashlib.sha256(json.dumps([config_hash, *actual]).encode()).hexdigest()


QueryEmbeddingCache = dict[tuple[str, str], asyncio.Task[list[float]]]


async def embed_folder_query(query: str, settings: dict, embeddings: Any, *, cache: QueryEmbeddingCache | None = None) -> tuple[list[float], str]:
    """Freeze the actual provider identity before yielding to the embedding call."""
    if settings.get("search_mode") == "text":
        raise FolderMismatch("Text search does not use embeddings")
    if getattr(embeddings, "provider", None) == "builtin":
        # Native folders retain their selected pack even when the global provider changes.
        config_hash = embedding_config_hash({"embedding_provider": "builtin"})
        key = await asyncio.to_thread(embedding_model_key, config_hash, embeddings)
    else:
        key = embedding_model_key(embedding_config_hash(settings), embeddings)
    if cache is None:
        return await embeddings.aembed_query(query), key
    # Mixed native/legacy searches share one request, including failures, only
    # when the actual endpoint and verified model identity are the same.
    if (query, key) not in cache:
        cache[query, key] = asyncio.create_task(embeddings.aembed_query(query))
    return await cache[query, key], key


@dataclass(frozen=True)
class FolderIdentity:
    tool_id: str
    model: str

    @classmethod
    def for_model(cls, tool_id: str, config_hash: str, embeddings: Any) -> FolderIdentity:
        return cls(tool_id, embedding_model_key(config_hash, embeddings))


async def folder_inventory(db: Any, name: str) -> dict[str, FilesystemFileMetadata]:
    rows = await db.filesystemfilemetadata.find_many(where={"indexName": name})
    return {
        row.filePath: FilesystemFileMetadata(
            id=row.id,
            index_name=name,
            file_path=row.filePath,
            file_hash=row.fileHash,
            file_size=int(row.fileSize),
            mime_type=row.mimeType,
            chunk_count=row.chunkCount,
            last_indexed=row.lastIndexed,
        )
        for row in rows
    }


def inventory_fingerprint(files: dict[str, FilesystemFileMetadata]) -> str:
    # File counts alone cannot detect a crash between pointer replacement and
    # metadata commit when both versions of a file have the same chunk count.
    inventory = sorted((path, row.id, row.file_hash, row.file_size, row.chunk_count) for path, row in files.items())
    payload = json.dumps(inventory).encode()
    return hashlib.sha256(payload).hexdigest()


def generation_bytes(path: Path) -> int:
    return sum((path / file).stat().st_size for file in ("index.faiss", "index.pkl"))


@dataclass
class FolderSnapshot:
    store: FAISS
    rows: dict[str, list[tuple[int, Document]]]
    # Bind the proof to the actual object, not a name that can be renamed,
    # replaced or reused. Keep no additional store alive.
    models: ClassVar[WeakKeyDictionary[FAISS, str]] = WeakKeyDictionary()

    @classmethod
    async def load(
        cls,
        path: Path,
        embeddings: Any,
        index_name: str,
        identity: FolderIdentity,
        files: dict[str, FilesystemFileMetadata],
        dimensions: int | None,
        *,
        new_generation: bool = False,
        lifetime: AsyncExitStack | None = None,
    ) -> FolderSnapshot:
        chunks = sum(row.chunk_count for row in files.values())
        estimate = estimate_index_memory(chunks, dimensions or 0)
        request = resource_governor.estimate_request(
            job_id=f"faiss-folder:{index_name}",
            kind="index_load",
            stage="index_loading",
            steady_bytes=max(estimate["steady_memory_bytes"], await asyncio.to_thread(generation_bytes, path)),
            dimensions=dimensions or 0,
            record_count=chunks,
        )
        # A private copy remains an extra resident index until its last vector
        # has been spooled. Startup and final validation only need a load lease.
        async with AsyncExitStack() as local:
            lease = await (lifetime or local).enter_async_context(resource_governor.acquire(request))
            snapshot = await finish_folder_io(
                faiss_search_coordinator.run(index_name, cls._read, path, embeddings, index_name, identity, files, dimensions, new_generation)
            )
            if lifetime is not None:
                await lease.release_cpu()
            cls.models[snapshot.store] = identity.model
            return snapshot

    @classmethod
    def _read(
        cls,
        path: Path,
        embeddings: Any,
        index_name: str,
        identity: FolderIdentity,
        files: dict[str, FilesystemFileMetadata],
        dimensions: int | None,
        new_generation: bool,
    ) -> FolderSnapshot:
        """Read only trusted local artifacts, never mutate the live search object."""
        import faiss  # inline-import: keep; only FAISS jobs require the native module.

        marker = path / "folder.json"
        expected = {"tool_id": identity.tool_id, "model": identity.model, "inventory": inventory_fingerprint(files), "generation": path.name}
        original_name = index_name
        if not new_generation:
            if not marker.is_file():
                raise ValueError("This older index has no per-folder embedding identity")
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in expected.items()):
                raise FolderMismatch("Folder metadata or embedding configuration differs from the saved generation")
            original_name = saved["name"]
            dimensions = saved["dimension"]
        store = safe_load_faiss(path, embeddings)
        if not isinstance(store.index, faiss.IndexFlatL2) or store.index.d <= 0 or (dimensions is not None and store.index.d != dimensions):
            raise FolderMismatch("Incompatible FAISS index type or embedding dimension")
        rows: dict[str, list[tuple[int, Document]]] = defaultdict(list)
        for position in range(store.index.ntotal):
            doc = store.docstore.search(store.index_to_docstore_id[position])
            if not isinstance(doc, Document):
                raise FolderMismatch("Missing FAISS document")
            metadata = doc.metadata
            source = metadata.get("file_path")
            owner = metadata.get("index_name")
            if not isinstance(source, str) or source not in files or metadata.get("source", source) != source or owner != original_name:
                raise FolderMismatch("FAISS source does not match the file inventory")
            # A supported rename preserves the stable ToolConfig id, not the display name.
            metadata["index_name"] = index_name
            rows[source].append((position, doc))
        if set(rows) != set(files) or any(len(rows[key]) != row.chunk_count for key, row in files.items()):
            raise FolderMismatch("FAISS index is missing tracked chunks")
        if new_generation:
            with marker.open("x", encoding="utf-8") as output:
                json.dump({**expected, "name": index_name, "dimension": store.index.d}, output)
                output.flush()
                os.fsync(output.fileno())
        return cls(store, dict(rows))
