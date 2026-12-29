"""Offline search. Native folder grants, not index rows, authorize every read."""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ragtime.desktop_embeddings import DesktopEmbeddings, asset_fingerprint
from ragtime.desktop_folder_grants import FolderGrants, GrantError, GrantIdentityError, _Grant
from ragtime.desktop_folder_store import FolderStore

_CHUNK_CHARS = 1400
_MAX_CHUNKS = 8192
_IDLE_SECONDS = 120
_FOLDER_CHECK_TIMEOUT = 2.0
_MAX_FOLDER_CHECKS = 8
_RESELECT_ERROR = "Ragtime can't confirm that this is the same folder. Select it again to keep using its index."
_SECRET_NAME = re.compile(r"(?:^|[._ -])(?:credentials?|passwords?|secrets?|id_rsa|tokens?|api[_-]?keys?)(?:[._ -]|$)", re.I)
_SECRET_CONTENT = re.compile(r"""-----BEGIN (?:\w+ )?PRIVATE KEY-----|(?:password|api[_-]?key|access[_-]?token|client[_-]?secret)["']?\s*[:=]\s*\S""", re.I)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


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
        self._cancelled: set[str] = set()
        self._model: DesktopEmbeddings | None = None
        self._fingerprint = ""
        self._release: asyncio.TimerHandle | None = None
        self._inference = asyncio.Lock()
        self._scan = asyncio.Lock()
        self._grant_locks: dict[str, asyncio.Lock] = {}
        self._revisions: dict[str, int] = {}
        self._checks: dict[str, tuple[int, asyncio.Future[bool]]] = {}
        self._renewing: dict[str, asyncio.Event] = {}

    def _release_model(self) -> None:
        self._model = None
        self._release = None

    async def _embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        async with self._inference:
            if self._release:
                self._release.cancel()
            try:
                if self._model is None:
                    self._model = DesktopEmbeddings(self.assets)
                    self._fingerprint = await asyncio.to_thread(asset_fingerprint, self.assets)
                if query:
                    return [await asyncio.to_thread(self._model.embed_query, texts[0])]
                return await asyncio.to_thread(self._model.embed_documents, texts)
            finally:
                self._release = asyncio.get_running_loop().call_later(_IDLE_SECONDS, self._release_model)

    @property
    def scanning(self) -> bool:
        return bool(self._jobs)

    def revision(self, grant_id: str) -> int:
        return self._revisions.get(grant_id, 0)

    def _advance_revision(self, grant_id: str) -> None:
        self._revisions[grant_id] = self.revision(grant_id) + 1

    async def _settled_revision(self, grant_id: str) -> int:
        """Never start a read between the old selection and the new one."""
        while saved := self._renewing.get(grant_id):
            await saved.wait()
        return self.revision(grant_id)

    async def list_folders(self) -> list[dict]:
        rows = await asyncio.to_thread(self.grants.list_grants)
        return [row | self._statuses.get(row["id"], {"state": "idle", "processed": 0, "skipped": 0}) for row in rows]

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
        rows = [row | self._statuses.get(row["id"], {"state": "idle", "processed": 0, "skipped": 0}) for row, _ in entries]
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
        return rows

    async def grant(self, path: Path) -> str:
        selection = await asyncio.to_thread(self.grants.select, path)
        renew_id = selection.renew_id
        if renew_id:
            async with self._grant_locks.setdefault(renew_id, asyncio.Lock()):
                if await asyncio.to_thread(self.grants.select, path) != selection:
                    raise GrantError("selected folder changed before renewal")
                await self.cancel(renew_id)
                saved = self._renewing[renew_id] = asyncio.Event()
                self._advance_revision(renew_id)
                save = asyncio.create_task(asyncio.to_thread(self.grants.grant, path, renew_id=renew_id, expected=selection))
                cancelled = False
                try:
                    while True:
                        try:
                            grant_id = await asyncio.shield(save)
                            break
                        except asyncio.CancelledError:
                            if save.cancelled():
                                raise
                            cancelled = True
                finally:
                    self._advance_revision(renew_id)
                    del self._renewing[renew_id]
                    saved.set()
                self._statuses.pop(grant_id, None)
                self._cancelled.discard(grant_id)
                if cancelled:
                    raise asyncio.CancelledError
                return grant_id
        grant_id = await asyncio.to_thread(self.grants.grant, path, expected=selection)
        await self.scan(grant_id)
        return grant_id

    async def scan(self, grant_id: str) -> None:
        async with self._grant_locks.setdefault(grant_id, asyncio.Lock()):
            if not any(row["id"] == grant_id for row in await self.list_folders()):
                raise GrantError("Unknown folder")
            if grant_id in self._jobs:
                return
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
                self._statuses.pop(grant_id, None)
                self._cancelled.discard(grant_id)

            removal = asyncio.create_task(finish_removal())
            cancelled = False
            while True:
                try:
                    await asyncio.shield(removal)
                    break
                except asyncio.CancelledError:
                    if removal.cancelled():
                        raise
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError

    async def close(self) -> None:
        self._cancelled.update(self._jobs)
        await asyncio.gather(*tuple(self._jobs.values()))
        if self._release:
            self._release.cancel()
        self._release_model()

    async def preview(self, grant_id: str, path: str) -> str:
        revision = await self._settled_revision(grant_id)
        if _SECRET_NAME.search(Path(path).name):
            raise GrantError("Sensitive file cannot be opened")
        text = await asyncio.to_thread(self.grants.read_text, grant_id, path)
        if revision != self.revision(grant_id):
            raise GrantError("Folder selection changed")
        if "\x00" in text or _SECRET_CONTENT.search(text):
            raise GrantError("File is not searchable plaintext")
        return text

    async def _index(self, grant_id: str) -> None:
        status = self._statuses[grant_id]
        revision = self.revision(grant_id)
        rows: list[tuple[str, int, str, str, str, list[float]]] = []
        try:
            async with self._scan:
                paths = await asyncio.to_thread(lambda: list(self.grants.paths(grant_id)))
                status["total"] = len(paths)
                for path in paths:
                    if grant_id in self._cancelled:
                        status["state"] = "cancelled"
                        return
                    try:
                        text = await self.preview(grant_id, path)
                    except (OSError, GrantError):
                        status["skipped"] += 1
                        continue
                    chunks = [
                        text[offset : offset + _CHUNK_CHARS] for offset in range(0, len(text), _CHUNK_CHARS) if text[offset : offset + _CHUNK_CHARS].strip()
                    ]
                    if len(rows) + len(chunks) > _MAX_CHUNKS:
                        status.update(state="error", error="Folder is too large. Select a smaller folder.")
                        return
                    digest = _hash(text)
                    for start in range(0, len(chunks), 16):
                        if grant_id in self._cancelled:
                            status["state"] = "cancelled"
                            return
                        batch = chunks[start : start + 16]
                        vectors = await self._embed(batch)
                        rows.extend(
                            (path, start + i, self._fingerprint, digest, chunk, vector) for i, (chunk, vector) in enumerate(zip(batch, vectors, strict=True))
                        )
                    status["processed"] += 1
                if grant_id in self._cancelled or revision != self.revision(grant_id):
                    status["state"] = "cancelled"
                    return
                await asyncio.to_thread(self.store.replace, grant_id, rows)
                status["state"] = "ready"
        except Exception:
            status.update(state="error", error="Could not index this folder. Check access and the installed search resources.")
        finally:
            self._jobs.pop(grant_id, None)

    async def search(self, query: str, grant_id: str | None = None, limit: int = 10) -> list[dict]:
        ids = [row["id"] for row in await self.list_folders() if grant_id is None or grant_id == row["id"]]
        revisions = {item: await self._settled_revision(item) for item in ids}
        if not ids or not query.strip():
            return []
        vector = (await self._embed([query], query=True))[0]
        candidates = await asyncio.to_thread(self.store.search, ids, self._fingerprint, query, vector, min(100, limit * 3))
        results = []
        for row in candidates:
            try:
                text = await self.preview(row["grant_id"], row["path"])
            except (OSError, GrantError):
                continue
            if _hash(text) != row["source_hash"]:
                continue
            results.append({key: row[key] for key in ("grant_id", "path", "ordinal", "content", "score")})
            if len(results) == limit:
                break
        active = {row["id"] for row in await self.list_folders()}
        return [row for row in results if row["grant_id"] in active and self.revision(row["grant_id"]) == revisions[row["grant_id"]]]


class FolderPath(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=4096)


class Citation(FolderPath):
    grant_id: str = Field(min_length=1, max_length=128)


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=512)
    grant_id: str | None = None


router = APIRouter(prefix="/desktop/folders")


def _folders(request: Request) -> DesktopFolders:
    return request.app.state.folders


@router.get("")
async def list_folders(request: Request) -> list[dict]:
    return await _folders(request).list_with_identity()


@router.post("/grant")
async def grant_folder(request: Request, folder: FolderPath) -> dict:
    try:
        return {"id": await _folders(request).grant(Path(folder.path))}
    except (GrantError, OSError):
        raise HTTPException(422, "This folder cannot be granted. Select an ordinary local folder.") from None


@router.post("/search")
async def search_folders(request: Request, search: SearchQuery) -> list[dict]:
    return await _folders(request).search(search.query, search.grant_id)


@router.post("/preview")
async def preview(request: Request, citation: Citation) -> dict:
    try:
        return {"content": await _folders(request).preview(citation.grant_id, citation.path)}
    except (GrantError, OSError):
        raise HTTPException(404, "The file is no longer available.") from None


@router.post("/{grant_id}/scan")
async def rescan_folder(request: Request, grant_id: str) -> None:
    await _folders(request).scan(grant_id)


@router.post("/{grant_id}/cancel")
async def cancel_folder(request: Request, grant_id: str) -> None:
    await _folders(request).cancel(grant_id)


@router.delete("/{grant_id}")
async def remove_folder(request: Request, grant_id: str) -> None:
    await _folders(request).remove(grant_id)
    if tools := getattr(request.app.state, "desktop_tools", None):
        tools.remove_choice(f"folder:{grant_id}")
