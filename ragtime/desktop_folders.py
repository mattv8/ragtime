"""Offline search. Native folder grants, not index rows, authorize every read."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import threading
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, TypeVar

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from ragtime.desktop_folder_drafts import NETWORK_DRIVE_DETAIL, FolderDraftManager
from ragtime.desktop_folder_grants import (
    FolderGrants,
    GrantError,
    GrantIdentityError,
    GrantNetworkDriveError,
    _Grant,
    _Selection,
    is_folder_code,
)
from ragtime.desktop_folder_store import FolderDelta, FolderInventory, FolderStore, valid_embedding
from ragtime.desktop_indexer_utils import DESKTOP_CHUNK_CHARS, DESKTOP_MAX_CHUNKS
from ragtime.search import local as embeddings
from ragtime.search.contracts import SearchRecord
from ragtime.search.extraction import is_excluded_content, is_excluded_path
from ragtime.search.indexing import records_for_text

_BATCH_SIZE = 16
_FOLDER_CHECK_TIMEOUT = 2.0
_MAX_FOLDER_CHECKS = 8
_RESELECT_ERROR = "Ragtime can't confirm that this is the same folder. Select it again to keep using its index."
_SearchMode = Literal["hybrid", "text"]
_T = TypeVar("_T")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _records(path: str, text: str, signature: str) -> list[SearchRecord]:
    metadata = {"source_hash": _hash(text), "signature": signature, "is_code": is_folder_code(path)}
    return records_for_text(path, text, metadata=metadata, chunk_size=DESKTOP_CHUNK_CHARS)


async def _finish_write(write: Coroutine[Any, Any, _T]) -> _T:
    """Keep the grant lock until the worker has stopped mutating durable state."""
    task = asyncio.create_task(write)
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


async def _apply_text(delta: FolderDelta, rel_path: str, text: str, signature: str, old: Any, repair: bool) -> int:
    """Record one read file in the delta and return the chunks it contributes."""
    if old and not signature and old.source_hash == _hash(text) and not repair:
        return old.count
    records = await asyncio.to_thread(_records, rel_path, text, signature)
    if not records:
        if old:
            delta.removed.add(rel_path)
        return 0
    delta.changed[rel_path] = records
    if repair and old and old.source_hash == records[0].metadata["source_hash"] and old.count == len(records):
        delta.repairs.add(rel_path)
    return len(records)


class DesktopFolders:
    def __init__(
        self,
        profile_root: Path,
        payload_root: Path,
        database_url: str,
        *,
        protected_roots: tuple[Path, ...] = (),
        original_root: Path | None = None,
        saved_device: int | None = None,
    ) -> None:
        self.grants = FolderGrants(profile_root, protected_roots=protected_roots, original_root=original_root, saved_device=saved_device)
        self.store = FolderStore(database_url)
        self.assets = payload_root / "models"
        self._jobs: dict[str, asyncio.Task] = {}
        self._statuses: dict[str, dict] = {}
        self._stats_cache: dict[str, dict[str, Any]] = {}
        self._cancelled: set[str] = set()
        self._model: embeddings.BuiltinEmbeddings | None = None
        self._closing = False
        self._scan = asyncio.Lock()
        self._grant_locks: dict[str, asyncio.Lock] = {}
        self._revisions: dict[str, int] = {}
        self._checks: dict[str, tuple[int, asyncio.Future[bool]]] = {}
        self._renewing: dict[str, asyncio.Event] = {}
        self._stats_epochs: dict[str, int] = {}
        self._stats_lock = threading.Lock()
        self._git_sources: Any = None
        self.drafts = FolderDraftManager(self.grants, self.start_pinned_grant)

    def attach_git_sources(self, git_sources: Any) -> None:
        self._git_sources = git_sources

    def _invalidate_stats(self, key: str) -> None:
        with self._stats_lock:
            self._bump_stats_epoch(key)

    def _bump_stats_epoch(self, key: str) -> None:
        """Caller holds `_stats_lock`."""
        self._stats_epochs[key] = self._stats_epochs.get(key, 0) + 1
        self._stats_cache.pop(key, None)

    async def _pack_identity(self) -> str:
        try:
            return await asyncio.to_thread(embeddings.builtin_fingerprint, asset_dir=self.assets)
        except (OSError, RuntimeError, ValueError):
            return ""

    async def _embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if self._closing:
            raise RuntimeError("Folder search is closing")
        if self._model is None:
            self._model = embeddings.get_builtin_embeddings(asset_dir=self.assets)
        if query:
            return [await self._model.aembed_query(texts[0])]
        return await self._model.aembed_documents(texts)

    @property
    def scanning(self) -> bool:
        return bool(self._jobs or (self._git_sources is not None and self._git_sources.scanning))

    def revision(self, grant_id: str) -> int:
        return self._revisions.get(grant_id, 0)

    def _advance_revision(self, grant_id: str) -> None:
        self._revisions[grant_id] = self.revision(grant_id) + 1

    async def _settled_revision(self, grant_id: str) -> int:
        """Never start a read between the old selection and the new one."""
        while saved := self._renewing.get(grant_id):
            await saved.wait()
        return self.revision(grant_id)

    def _folder_rows(self, entries: list[tuple[dict[str, str], _Grant]]) -> list[dict]:
        return [
            {
                **row,
                "source_kind": "folder",
                "search_mode": grant.search_mode,
                "include_code": grant.include_code,
                "file_patterns": list(grant.file_patterns),
                "exclude_patterns": list(grant.exclude_patterns),
                **self._statuses.get(grant.id, {"state": "idle", "processed": 0, "skipped": 0}),
            }
            for row, grant in entries
        ]

    async def list_folders(self) -> list[dict]:
        return self._folder_rows(await asyncio.to_thread(self.grants.list_snapshot))

    def cached_stats(self, store_keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        with self._stats_lock:
            missing = [key for key in store_keys if key not in self._stats_cache]
            epochs = {key: self._stats_epochs.get(key, 0) for key in missing}
        fetched: Any = {}
        if missing:
            try:
                fetched = self.store.stats(missing)
            except Exception:
                fetched = {}
        with self._stats_lock:
            if isinstance(fetched, dict):
                for key in missing:
                    if self._stats_epochs.get(key, 0) != epochs[key]:
                        continue  # Written while the query ran; the fetched row may be stale.
                    item = fetched.get(key)
                    if isinstance(item, dict) and all(isinstance(name, str) and type(value) in (int, str, type(None)) for name, value in item.items()):
                        self._stats_cache[key] = item
            return {key: dict(self._stats_cache[key]) for key in store_keys if key in self._stats_cache}

    def _start_check(self, grant: _Grant, revision: int) -> tuple[int, asyncio.Future[bool]]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        result = (revision, future)
        self._checks[grant.id] = result

        def finish(reselect: bool) -> None:
            if thread.is_alive():
                loop.call_later(0.001, finish, reselect)
                return
            if not future.done():
                future.set_result(reselect)
            if self._checks.get(grant.id) is result:
                self._checks.pop(grant.id)

        def run() -> None:
            try:
                self.grants.check_grant(grant)
                reselect = False
            except GrantIdentityError:
                reselect = True
            except Exception:
                reselect = False
            try:
                loop.call_soon_threadsafe(finish, reselect)
            except RuntimeError:
                pass

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return result

    async def list_with_identity(self) -> list[dict]:
        loop = asyncio.get_running_loop()
        # Taken before the snapshot, so a renewal in between makes its checks stale.
        revisions = self._revisions.copy()
        entries = await asyncio.to_thread(self.grants.list_snapshot)
        deadline = loop.time() + _FOLDER_CHECK_TIMEOUT
        rows = self._folder_rows(entries)
        remaining = {grant.id: grant for _, grant in entries}
        pending: dict[str, tuple[int, asyncio.Future[bool]]] = {}
        finished: dict[str, tuple[int, bool]] = {}
        while remaining or pending:
            for grant_id, grant in tuple(remaining.items()):
                existing = self._checks.get(grant_id)
                if existing is None and len(self._checks) >= _MAX_FOLDER_CHECKS:
                    continue
                if loop.time() >= deadline:
                    break
                pending[grant_id] = existing or self._start_check(grant, revisions.get(grant_id, 0))
                del remaining[grant_id]
            if not pending and not self._checks:
                break
            wait_for = {future for _, future in pending.values()} | {future for _, future in self._checks.values()}
            delay = max(0.0, deadline - loop.time())
            if not delay:
                break
            done, _ = await asyncio.wait(wait_for, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                break
            for grant_id, (revision, future) in tuple(pending.items()):
                if future in done:
                    finished[grant_id] = (revision, future.result())
                    del pending[grant_id]
        for row in rows:
            result = finished.get(row["id"])
            if result and result[1] and result[0] == self.revision(row["id"]):
                row.update(state="reselect", error=_RESELECT_ERROR)
        stats = await asyncio.to_thread(self.cached_stats, [row["id"] for row in rows])
        needs_pack = any(row["id"] in stats and row["search_mode"] == "hybrid" and "semantic_available" not in row for row in rows)
        pack = await self._pack_identity() if needs_pack else ""
        for row in rows:
            item = stats.get(row["id"])
            if item is None:
                continue
            row.update({key: item[key] for key in ("file_count", "chunk_count", "size_bytes", "last_indexed_at") if key in item})
            if "semantic_available" not in row:
                row["semantic_available"] = (
                    row["search_mode"] == "hybrid"
                    and bool(pack)
                    and item.get("fingerprint") == pack
                    and (item.get("chunk_count") == 0 or (item.get("chunk_count") is not None and item.get("embedded_count") == item.get("chunk_count")))
                )
        return rows

    async def _update_grant(self, grant_id: str, write: Coroutine[Any, Any, _T]) -> _T:
        saved = self._renewing[grant_id] = asyncio.Event()
        self._advance_revision(grant_id)
        try:
            return await _finish_write(write)
        finally:
            self._advance_revision(grant_id)
            del self._renewing[grant_id]
            saved.set()

    async def renew(self, path: Path) -> str:
        """Restore access to the saved grant for this folder. Never creates a new grant."""
        selection = await asyncio.to_thread(self.grants.select, path)
        renew_id = selection.renew_id
        if not renew_id:
            raise GrantError("Select the original folder to restore access, or use Add a folder.")
        async with self._grant_locks.setdefault(renew_id, asyncio.Lock()):
            if await asyncio.to_thread(self.grants.select, path) != selection:
                raise GrantError("selected folder changed before renewal")
            await self.cancel(renew_id)
            grant_id = await self._update_grant(renew_id, asyncio.to_thread(self.grants.grant, path, renew_id=renew_id, expected=selection))
            self._statuses.pop(grant_id, None)
            self._cancelled.discard(grant_id)
            return grant_id

    async def grant(self, path: Path, *, search_mode: _SearchMode = "hybrid", include_code: bool = False) -> str:
        selection = await asyncio.to_thread(self.grants.select, path)
        renew_id = selection.renew_id
        if renew_id:
            async with self._grant_locks.setdefault(renew_id, asyncio.Lock()):
                if await asyncio.to_thread(self.grants.select, path) != selection:
                    raise GrantError("selected folder changed before renewal")
                await self.cancel(renew_id)
                grant_id = await self._update_grant(renew_id, asyncio.to_thread(self.grants.grant, path, renew_id=renew_id, expected=selection))
                self._statuses.pop(grant_id, None)
                self._cancelled.discard(grant_id)
                return grant_id
        grant_id = await asyncio.to_thread(self.grants.grant, path, expected=selection, search_mode=search_mode, include_code=include_code)
        await self.scan(grant_id)
        return grant_id

    async def start_pinned_grant(
        self, root: Path, identity: Any, search_mode: _SearchMode, include_code: bool, file_patterns: Sequence[str], exclude_patterns: Sequence[str]
    ) -> str:
        grant_id = await asyncio.to_thread(
            self.grants.grant,
            root,
            expected=_Selection(root, identity, None),
            search_mode=search_mode,
            include_code=include_code,
            file_patterns=file_patterns,
            exclude_patterns=exclude_patterns,
        )
        await self.scan(grant_id)
        return grant_id

    async def scan(
        self,
        grant_id: str,
        *,
        search_mode: _SearchMode | None = None,
        include_code: bool | None = None,
        file_patterns: Sequence[str] | None = None,
        exclude_patterns: Sequence[str] | None = None,
    ) -> None:
        async with self._grant_locks.setdefault(grant_id, asyncio.Lock()):
            if self._closing or not any(row["id"] == grant_id for row in await self.list_folders()):
                raise GrantError("Unknown folder")
            if any(option is not None for option in (search_mode, include_code, file_patterns, exclude_patterns)):
                if grant_id in self._jobs:
                    await self.cancel(grant_id)
                write = asyncio.to_thread(
                    self.grants.configure,
                    grant_id,
                    search_mode=search_mode,
                    include_code=include_code,
                    file_patterns=file_patterns,
                    exclude_patterns=exclude_patterns,
                )
                await self._update_grant(grant_id, write)
            elif grant_id in self._jobs:
                return
            if self._closing:
                raise GrantError("Folder search is closing")
            self._statuses[grant_id] = {"state": "scanning", "processed": 0, "skipped": 0}
            self._cancelled.discard(grant_id)
            self._jobs[grant_id] = asyncio.create_task(self._index(grant_id))

    async def wait(self, grant_id: str) -> None:
        job = self._jobs.get(grant_id)
        if job:
            await asyncio.shield(job)

    async def cancel(self, grant_id: str) -> None:
        self._cancelled.add(grant_id)
        await self.wait(grant_id)

    async def remove(self, grant_id: str) -> None:
        async with self._grant_locks.setdefault(grant_id, asyncio.Lock()):
            self._advance_revision(grant_id)

            async def finish_removal() -> None:
                if not await asyncio.to_thread(self.grants.revoke, grant_id):
                    raise GrantError("Unknown folder")
                self._advance_revision(grant_id)
                await self.cancel(grant_id)
                await asyncio.to_thread(self.store.remove, grant_id)
                self._invalidate_stats(grant_id)
                self._statuses.pop(grant_id, None)
                self._cancelled.discard(grant_id)

            await _finish_write(finish_removal())

    async def close(self) -> None:
        self._closing = True
        self._cancelled.update(self._jobs)
        await asyncio.gather(*tuple(self._jobs.values()))
        self.drafts.clear()
        if self._model is not None:
            await self._model.aclose()
            self._model = None

    async def preview(self, grant_id: str, path: str) -> str:
        revision = await self._settled_revision(grant_id)
        if is_excluded_path(path):
            raise GrantError("Sensitive file cannot be opened")
        text = await asyncio.to_thread(self.grants.read_text, grant_id, path)
        if revision != self.revision(grant_id):
            raise GrantError("Folder selection changed")
        if is_excluded_content(text):
            raise GrantError("File is not searchable plaintext")
        return text

    async def _inventory(self, grant_id: str) -> dict[str, str]:
        return await asyncio.to_thread(lambda: dict(self.grants.inventory(grant_id)))

    async def _changes(self, grant_id: str, paths: dict[str, str], previous: FolderInventory, pack: str, mode: _SearchMode) -> FolderDelta | None:
        status = self._statuses[grant_id]
        identity = (previous.fingerprint or pack) if mode == "hybrid" else ""
        delta = FolderDelta(identity, previous.files.keys() - paths.keys())
        count = 0
        for path, signature in paths.items():
            if grant_id in self._cancelled:
                return None
            old = previous.files.get(path)
            repair = bool(pack and pack == identity and old and not old.enriched)
            if old and signature and signature == old.signature and not repair:
                count += old.count
            else:
                try:
                    text = await self.preview(grant_id, path)
                except GrantIdentityError:
                    raise
                except (OSError, GrantError):
                    status["skipped"] += 1
                    if old:
                        delta.removed.add(path)
                    continue
                count += await _apply_text(delta, path, text, signature, old, repair)
            if count > DESKTOP_MAX_CHUNKS:
                status.update(state="error", error="Folder is too large. Select a smaller folder.")
                return None
            status["processed"] += 1
        return delta

    async def _enrich(self, grant_id: str, previous: FolderInventory, delta: FolderDelta) -> bool:
        existing = list(delta.changed.keys() & previous.files.keys())
        vectors = {}
        if existing and previous.fingerprint == delta.fingerprint:
            vectors = await asyncio.to_thread(self.store.vectors, grant_id, delta.fingerprint, existing)
        pending = list(dict.fromkeys(r.content for rows in delta.changed.values() for r in rows if r.content not in vectors))
        complete = True
        for start in range(0, len(pending), _BATCH_SIZE):
            if grant_id in self._cancelled:
                return False
            batch = pending[start : start + _BATCH_SIZE]
            try:
                result = await self._embed(batch)
                if len(result) != len(batch) or not all(valid_embedding(vector) for vector in result):
                    complete = False
                    break
                vectors.update(zip(batch, result, strict=True))
            except (ImportError, OSError, RuntimeError, ValueError):
                complete = False
                break
        for path, rows in delta.changed.items():
            delta.changed[path] = [replace(row, embedding=vectors.get(row.content)) for row in rows]
        return complete

    async def _index(self, grant_id: str) -> None:
        status = self._statuses[grant_id]
        revision = self.revision(grant_id)
        try:
            async with self._scan:
                if grant_id in self._cancelled:
                    status["state"] = "cancelled"
                    return
                mode, _ = await asyncio.to_thread(self.grants.options, grant_id)
                paths = await self._inventory(grant_id)
                status["total"] = len(paths)
                previous = await asyncio.to_thread(self.store.inventory, grant_id)
                pack = await self._pack_identity() if mode == "hybrid" else ""
                delta = await self._changes(grant_id, paths, previous, pack, mode)
                if delta is None:
                    if status["state"] != "error":
                        status["state"] = "cancelled"
                    return
                semantic = bool(pack and pack == delta.fingerprint)
                if semantic and delta.changed:
                    semantic = await self._enrich(grant_id, previous, delta)
                if grant_id in self._cancelled:
                    status["state"] = "cancelled"
                    return
                if paths != await self._inventory(grant_id):
                    status.update(state="error", error="The folder changed during indexing. Scan it again.")
                    return
                if grant_id in self._cancelled or revision != self.revision(grant_id):
                    status["state"] = "cancelled"
                    return
                if delta.changed or delta.removed or delta.fingerprint != previous.fingerprint:
                    await asyncio.to_thread(self.store.publish, grant_id, delta)
                else:
                    await asyncio.to_thread(self.store.touch_indexed, grant_id, delta.fingerprint)
                self._invalidate_stats(grant_id)
                status.update(state="ready", semantic_available=semantic)
        except Exception:
            status.update(state="error", error="Could not index this folder. Check access and the installed search resources.")
        finally:
            self._jobs.pop(grant_id, None)

    async def index_external_source(
        self,
        store_key: str,
        *,
        mode: _SearchMode,
        files: Mapping[str, str],
        read_file: Callable[[str], Awaitable[str]],
        is_cancelled: Callable[[], bool],
        on_progress: Callable[[int, int], None] | None = None,
        before_commit: Callable[[], None] | None = None,
        source_revision: str | None = None,
    ) -> dict[str, Any]:
        """Index a source whose files the caller supplies. Returns cancelled=True when it stopped without publishing."""
        extra: dict[str, Any] = {"source_revision": source_revision} if source_revision is not None else {}
        processed = skipped = count = 0

        def stopped() -> dict[str, Any]:
            return {"semantic_available": False, "processed": processed, "skipped": skipped, "cancelled": True}

        async with self._scan:
            if is_cancelled():
                return stopped()
            previous = await asyncio.to_thread(self.store.inventory, store_key)
            pack = await self._pack_identity() if mode == "hybrid" else ""
            identity = (previous.fingerprint or pack) if mode == "hybrid" else ""
            delta = FolderDelta(identity, previous.files.keys() - files.keys())
            for rel_path, signature in files.items():
                if is_cancelled():
                    return stopped()
                old = previous.files.get(rel_path)
                repair = bool(pack and pack == identity and old and not old.enriched)
                if old and signature and signature == old.signature and not repair:
                    count += old.count
                else:
                    try:
                        text = await read_file(rel_path)
                    except (OSError, ValueError):
                        skipped += 1
                        if old:
                            delta.removed.add(rel_path)
                    else:
                        count += await _apply_text(delta, rel_path, text, signature, old, repair)
                if count > DESKTOP_MAX_CHUNKS:
                    raise ValueError("Source is too large. Exclude files or select a smaller repository.")
                processed += 1
                if on_progress is not None:
                    on_progress(processed, len(files))
            semantic = bool(pack and pack == delta.fingerprint)
            if semantic and delta.changed:
                semantic = await self._enrich(store_key, previous, delta)
            if is_cancelled():
                return stopped()
            # Keep the write running to completion on cancellation so the caller can read the committed revision.
            try:
                if delta.changed or delta.removed or delta.fingerprint != previous.fingerprint:
                    await _finish_write(asyncio.to_thread(functools.partial(self.store.publish, store_key, delta, before_commit=before_commit, **extra)))
                else:
                    await _finish_write(
                        asyncio.to_thread(functools.partial(self.store.touch_indexed, store_key, delta.fingerprint, before_commit=before_commit, **extra))
                    )
            finally:
                # The DB may have committed before a cancel or error, so cached stats are always dropped.
                self._invalidate_stats(store_key)
            return {"semantic_available": semantic, "processed": processed, "skipped": skipped}

    async def _query_vector(self, ids: list[str], query: str) -> tuple[str, list[float] | None]:
        if not ids:
            return "", None
        pack = await self._pack_identity()
        if not pack or not await asyncio.to_thread(self.store.has_vectors, ids, pack):
            return "", None
        try:
            vector = (await self._embed([query], query=True))[0]
            if valid_embedding(vector):
                return pack, vector
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
        return "", None

    def _authorized(self, ids: list[str]) -> list[str]:
        authorized = []
        for grant_id in ids:
            try:
                self.grants.require_current(grant_id)
            except (GrantError, OSError):
                continue
            authorized.append(grant_id)
        return authorized

    async def search(self, query: str, grant_id: str | None = None, limit: int = 10, *, local: bool = False) -> list[dict]:
        if not query.strip() or limit <= 0 or self._closing:
            return []
        ids = [row["id"] for row in await self.list_folders() if grant_id is None or grant_id == row["id"]]
        revisions = {item: await self._settled_revision(item) for item in ids}
        authorized = await asyncio.to_thread(self._authorized, ids)
        current = [row for row in await self.list_folders() if row["id"] in authorized and self.revision(row["id"]) == revisions[row["id"]]]
        if not current:
            return []
        ids = [row["id"] for row in current]
        hybrid = [row["id"] for row in current if row["search_mode"] == "hybrid"]
        code = [row["id"] for row in current if local and row["include_code"]]
        fingerprint, vector = await self._query_vector(hybrid, query)
        candidates = await asyncio.to_thread(self.store.search, ids, fingerprint, query, vector, min(100, limit * 3), hybrid_ids=hybrid, code_ids=code)
        results = []
        for row in candidates:
            if row["grant_id"] not in ids or (is_folder_code(row["path"]) and row["grant_id"] not in code):
                continue
            try:
                text = await self.preview(row["grant_id"], row["path"])
            except (OSError, GrantError):
                continue
            if _hash(text) != row["source_hash"]:
                continue
            results.append({key: row[key] for key in ("grant_id", "path", "ordinal", "content", "score", "start_line", "end_line") if key in row})
            if len(results) == limit:
                break
        active = {row["id"] for row in await self.list_folders()}
        return [row for row in results if row["grant_id"] in active and self.revision(row["grant_id"]) == revisions[row["grant_id"]]]

    async def search_store_keys(
        self,
        query: str,
        store_keys: Sequence[str],
        *,
        hybrid_keys: Sequence[str],
        code_keys: Sequence[str],
        verify_file: Callable[[str, str], Awaitable[str | None]],
        limit: int = 10,
    ) -> list[dict]:
        if not query.strip() or not store_keys or limit <= 0:
            return []
        fingerprint, vector = await self._query_vector(list(hybrid_keys), query)
        candidates = await asyncio.to_thread(
            self.store.search,
            list(store_keys),
            fingerprint,
            query,
            vector,
            min(100, limit * 3),
            hybrid_ids=list(hybrid_keys),
            code_ids=list(code_keys),
        )
        results = []
        for row in candidates:
            if row["grant_id"] not in store_keys or (is_folder_code(row["path"]) and row["grant_id"] not in code_keys):
                continue
            text = await verify_file(row["grant_id"], row["path"])
            if text is None or _hash(text) != row["source_hash"]:
                continue
            results.append({key: row[key] for key in ("grant_id", "path", "ordinal", "content", "score", "start_line", "end_line") if key in row})
            if len(results) == limit:
                break
        return results

    def remove_store_key(self, store_key: str) -> None:
        self._invalidate_stats(store_key)
        self.store.remove(store_key)

    def prune_external_keys(self, prefix: str, keep_keys: Sequence[str]) -> None:
        keep = set(keep_keys)
        with self._stats_lock:
            for key in [key for key in self._stats_cache if key.startswith(prefix) and key not in keep]:
                self._bump_stats_epoch(key)
        try:
            self.store.prune_prefix(prefix, list(keep_keys))
        except Exception:
            pass


class FolderPath(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=4096)


class FolderOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search_mode: _SearchMode | None = None
    include_code: StrictBool | None = None
    file_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None


class FolderSelection(FolderPath, FolderOptions):
    pass


class Citation(FolderPath):
    grant_id: str | None = Field(default=None, min_length=1, max_length=128)
    source_id: str | None = Field(default=None, min_length=1, max_length=256)


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=512)
    grant_id: str | None = None
    source_id: str | None = Field(default=None, min_length=1, max_length=256)


router = APIRouter(prefix="/desktop/folders")
_FOLDER_PREFIX = "folder:"
_GIT_PREFIX = "git:"


def _folders(request: Request) -> DesktopFolders:
    return request.app.state.folders


def _source_ref(grant_id: str | None, source_id: str | None) -> tuple[Literal["folder", "git"], str] | None:
    """Resolve the source a request names; None when it names neither."""
    if grant_id is not None and source_id is not None and source_id != f"{_FOLDER_PREFIX}{grant_id}":
        raise HTTPException(422, "The grant_id and source_id name different sources.")
    if source_id is None:
        return ("folder", grant_id) if grant_id is not None else None
    if source_id.startswith(_FOLDER_PREFIX):
        return ("folder", source_id[len(_FOLDER_PREFIX) :])
    if source_id.startswith(_GIT_PREFIX):
        return ("git", source_id[len(_GIT_PREFIX) :])
    raise HTTPException(422, "The source is not recognized.")


def _tag_folder_hits(rows: list[dict]) -> list[dict]:
    return [{**row, "source_id": f"{_FOLDER_PREFIX}{row['grant_id']}", "source_kind": "folder"} for row in rows]


def _interleave_by_rank(sources: Sequence[list[dict]]) -> list[dict]:
    """Order hits by their rank inside each source, so each store's literal-first order survives; score breaks ties."""
    ranked = [(rank, -float(hit["score"]), source_index, hit) for source_index, source in enumerate(sources) for rank, hit in enumerate(source)]
    return [hit for *_, hit in sorted(ranked, key=lambda item: item[:3])]


@router.get("")
async def list_folders(request: Request) -> list[dict]:
    return await _folders(request).list_with_identity()


@router.post("/grant")
async def grant_folder(request: Request, folder: FolderSelection) -> Any:
    folders = _folders(request)
    try:
        selection = await asyncio.to_thread(folders.grants.select, Path(folder.path))
        if not selection.renew_id:
            raise HTTPException(422, "Select the original folder to restore access, or use Add a folder.")
        return {"id": await folders.renew(Path(folder.path))}
    except GrantNetworkDriveError:
        return JSONResponse({"detail": NETWORK_DRIVE_DETAIL, "code": "network_drive_unsupported"}, status_code=422)
    except (GrantError, OSError):
        raise HTTPException(422, "This folder cannot be granted. Select an ordinary local folder.") from None


@router.post("/search")
async def search_folders(request: Request, search: SearchQuery) -> list[dict]:
    folders = _folders(request)
    ref = _source_ref(search.grant_id, search.source_id)
    if ref is None:
        folder_hits = _tag_folder_hits(await folders.search(search.query, None, local=True))
        git_hits = await folders._git_sources.search(search.query, None, local=True) if folders._git_sources is not None else []
        if not git_hits:
            return folder_hits[:10]
        if not folder_hits:
            return git_hits[:10]
        return _interleave_by_rank((folder_hits, git_hits))[:10]
    kind, source = ref
    if kind == "git":
        if folders._git_sources is None:
            raise HTTPException(404, "Git sources are unavailable.")
        return await folders._git_sources.search(search.query, source, local=True)
    return _tag_folder_hits(await folders.search(search.query, source, local=True))


@router.post("/preview")
async def preview(request: Request, citation: Citation) -> dict:
    folders = _folders(request)
    ref = _source_ref(citation.grant_id, citation.source_id)
    if ref is None:
        raise HTTPException(422, "A grant_id or source_id is required.")
    kind, source = ref
    try:
        if kind == "git":
            if folders._git_sources is None:
                raise HTTPException(404, "Git sources are unavailable.")
            return {"content": await folders._git_sources.preview(source, citation.path)}
        return {"content": await folders.preview(source, citation.path)}
    except (GrantError, OSError, KeyError):
        raise HTTPException(404, "The file is no longer available.") from None


@router.post("/{grant_id}/analyze")
async def analyze_folder(request: Request, grant_id: str, options: FolderOptions | None = None) -> dict:
    options = options or FolderOptions()
    try:
        return await _folders(request).drafts.analyze_grant(
            grant_id, include_code=options.include_code, file_patterns=options.file_patterns, exclude_patterns=options.exclude_patterns
        )
    except (GrantError, ValueError, OSError):
        raise HTTPException(422, "This folder is no longer available.") from None


@router.post("/{grant_id}/scan")
async def rescan_folder(request: Request, grant_id: str, options: FolderOptions | None = None) -> None:
    options = options or FolderOptions()
    try:
        await _folders(request).scan(
            grant_id,
            search_mode=options.search_mode,
            include_code=options.include_code,
            file_patterns=options.file_patterns,
            exclude_patterns=options.exclude_patterns,
        )
    except (GrantError, OSError):
        raise HTTPException(422, "This folder is no longer available.") from None


@router.post("/{grant_id}/cancel")
async def cancel_folder(request: Request, grant_id: str) -> None:
    await _folders(request).cancel(grant_id)


@router.delete("/{grant_id}")
async def remove_folder(request: Request, grant_id: str) -> None:
    await _folders(request).remove(grant_id)
    if tools := getattr(request.app.state, "desktop_tools", None):
        tools.remove_choice(f"folder:{grant_id}")
