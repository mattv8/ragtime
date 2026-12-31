"""Ephemeral, reviewed folder selections for the desktop indexer."""

import asyncio
import secrets
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ragtime.desktop_folder_grants import FolderGrants, GrantError, GrantNetworkDriveError
from ragtime.desktop_indexer_utils import normalize_glob_patterns

NETWORK_DRIVE_DETAIL = "Network drives cannot be pinned safely on Windows. Copy the files you need to a local folder, or index a Git repository."
_STALE_DETAIL = "Review is out of date. Re-analyze before indexing."
_UNREADABLE_DETAIL = "This folder cannot be accessed. Choose an ordinary local folder outside application data."
_BUSY_DETAIL = "Too many folder checks are waiting on slow storage. Try again in a moment."
_MAX_ANALYSIS_THREADS = 4
# A timed-out worker keeps its slot until it actually exits, so stuck storage cannot pile up threads.
_ANALYSIS_SLOTS = threading.BoundedSemaphore(_MAX_ANALYSIS_THREADS)
_Options = tuple[Literal["hybrid", "text"], bool, tuple[str, ...], tuple[str, ...]]


class DraftNotFoundError(KeyError):
    pass


class StaleReviewError(RuntimeError):
    pass


class OverLimitError(ValueError):
    pass


async def run_analysis_thread(fn: Callable[[], dict[str, Any]], *, timeout: float = 30.0) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[dict[str, Any]] = loop.create_future()

    def deliver(result: dict[str, Any] | None, error: BaseException | None) -> None:
        if not future.done():
            if error is not None:
                future.set_exception(error)
            else:
                assert result is not None
                future.set_result(result)

    def run() -> None:
        try:
            try:
                result, error = fn(), None
            except BaseException as exc:
                result, error = None, exc
            try:
                loop.call_soon_threadsafe(deliver, result, error)
            except RuntimeError:
                pass  # The event loop may have closed after a timeout.
        finally:
            _ANALYSIS_SLOTS.release()

    if not _ANALYSIS_SLOTS.acquire(blocking=False):
        raise GrantError(_BUSY_DETAIL)
    try:
        threading.Thread(target=run, daemon=True).start()
    except BaseException:
        _ANALYSIS_SLOTS.release()
        raise
    return await asyncio.wait_for(future, timeout)


@dataclass
class _FolderDraft:
    root: Path
    identity: Any
    created_at: float
    review_token: str | None = None
    reviewed_options: _Options | None = None
    over_limit: bool = False


class FolderDraftManager:
    def __init__(
        self,
        grants: FolderGrants,
        start_grant: Callable[
            [Path, Any, Literal["hybrid", "text"], bool, tuple[str, ...], tuple[str, ...]],
            Awaitable[str],
        ],
        *,
        max_drafts: int = 16,
        ttl_seconds: float = 1800.0,
        max_tombstones: int = 64,
        analysis_timeout: float = 30.0,
    ) -> None:
        self._grants = grants
        self._start_grant = start_grant
        self._max_drafts = max_drafts
        self._ttl_seconds = ttl_seconds
        self._max_tombstones = max_tombstones
        self._analysis_timeout = analysis_timeout
        self._drafts: dict[str, _FolderDraft] = {}
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._started_drafts: OrderedDict[str, tuple[str, str]] = OrderedDict()

    def clear(self) -> None:
        self._drafts.clear()

    def _prune(self) -> None:
        now = time.monotonic()
        for draft_id, draft in list(self._drafts.items()):
            if now - draft.created_at >= self._ttl_seconds:
                self._drafts.pop(draft_id)

    def _get(self, draft_id: str) -> _FolderDraft:
        self._prune()
        try:
            return self._drafts[draft_id]
        except KeyError:
            raise DraftNotFoundError(draft_id) from None

    async def create_draft(self, path: Path) -> dict[str, str]:
        root, identity = await asyncio.to_thread(self._grants.pin_draft_root, path)
        self._prune()
        while len(self._drafts) >= self._max_drafts:
            self._drafts.pop(next(iter(self._drafts)))
        draft_id = secrets.token_urlsafe(24)
        self._drafts[draft_id] = _FolderDraft(root, identity, time.monotonic())
        return {"draft_id": draft_id, "label": root.name}

    async def analyze_draft(
        self,
        draft_id: str,
        *,
        search_mode: Literal["hybrid", "text"] = "hybrid",
        include_code: bool = False,
        file_patterns: Sequence[str] = (),
        exclude_patterns: Sequence[str] = (),
    ) -> dict[str, Any]:
        async with self._locks.setdefault(draft_id, asyncio.Lock()):
            draft = self._get(draft_id)
            options: _Options = (
                search_mode,
                include_code,
                normalize_glob_patterns(file_patterns),
                normalize_glob_patterns(exclude_patterns),
            )
            result = await run_analysis_thread(
                lambda: self._grants.analyze_pinned(
                    draft.root,
                    draft.identity,
                    include_code=include_code,
                    file_patterns=options[2],
                    exclude_patterns=options[3],
                ),
                timeout=self._analysis_timeout,
            )
            if self._get(draft_id) is not draft:
                raise DraftNotFoundError(draft_id)
            draft.review_token = secrets.token_urlsafe(24)
            draft.reviewed_options = options
            draft.over_limit = bool(result.get("over_limit"))
            return {**result, "review_token": draft.review_token}

    async def analyze_grant(
        self,
        grant_id: str,
        *,
        include_code: bool | None = None,
        file_patterns: Sequence[str] | None = None,
        exclude_patterns: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return await run_analysis_thread(
            lambda: self._grants.analyze_grant(
                grant_id,
                include_code=include_code,
                file_patterns=file_patterns,
                exclude_patterns=exclude_patterns,
            ),
            timeout=self._analysis_timeout,
        )

    async def start_draft(
        self,
        draft_id: str,
        review_token: str,
        *,
        search_mode: Literal["hybrid", "text"] = "hybrid",
        include_code: bool = False,
        file_patterns: Sequence[str] = (),
        exclude_patterns: Sequence[str] = (),
    ) -> dict[str, str]:
        async with self._locks.setdefault(draft_id, asyncio.Lock()):
            started = self._started_drafts.get(draft_id)
            if started is not None:
                if not secrets.compare_digest(started[0].encode(), review_token.encode()):
                    raise StaleReviewError(_STALE_DETAIL)
                return {"id": started[1]}
            draft = self._get(draft_id)
            options: _Options = (
                search_mode,
                include_code,
                normalize_glob_patterns(file_patterns),
                normalize_glob_patterns(exclude_patterns),
            )
            if (
                draft.review_token is None
                or not secrets.compare_digest(draft.review_token.encode(), review_token.encode())
                or draft.reviewed_options != options
            ):
                raise StaleReviewError(_STALE_DETAIL)
            if draft.over_limit:
                raise OverLimitError("Folder exceeds the 8,192-chunk limit.")
            grant_id = await self._start_grant(draft.root, draft.identity, *options)
            self._started_drafts[draft_id] = (review_token, grant_id)
            while len(self._started_drafts) > self._max_tombstones:
                self._started_drafts.popitem(last=False)
            self._drafts.pop(draft_id, None)
            return {"id": grant_id}

    def discard_draft(self, draft_id: str) -> None:
        self._drafts.pop(draft_id, None)


class DraftOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search_mode: Literal["hybrid", "text"] = "hybrid"
    include_code: bool = False
    file_patterns: list[str] = []
    exclude_patterns: list[str] = []


class DraftStartRequest(DraftOptions):
    review_token: str


class _DraftCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str


draft_router = APIRouter(prefix="/desktop/indexer/drafts")


@draft_router.post("")
async def create_draft(request: Request, body: _DraftCreateRequest) -> Any:
    try:
        return await request.app.state.folders.drafts.create_draft(Path(body.path))
    except GrantNetworkDriveError:
        return JSONResponse({"detail": NETWORK_DRIVE_DETAIL, "code": "network_drive_unsupported"}, status_code=422)
    except OSError as exc:
        raise HTTPException(status_code=422, detail=_UNREADABLE_DETAIL) from exc
    except GrantError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@draft_router.post("/{draft_id}/analyze")
async def analyze_draft(request: Request, draft_id: str, body: DraftOptions) -> Any:
    try:
        return await request.app.state.folders.drafts.analyze_draft(draft_id, **body.model_dump())
    except DraftNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Draft not found") from exc
    except OSError as exc:
        raise HTTPException(status_code=422, detail=_UNREADABLE_DETAIL) from exc
    except (ValueError, GrantError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@draft_router.post("/{draft_id}/start")
async def start_draft(request: Request, draft_id: str, body: DraftStartRequest) -> Any:
    try:
        return await request.app.state.folders.drafts.start_draft(draft_id, **body.model_dump())
    except DraftNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Draft not found") from exc
    except StaleReviewError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=422, detail=_UNREADABLE_DETAIL) from exc
    except (ValueError, GrantError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@draft_router.delete("/{draft_id}")
async def discard_draft(request: Request, draft_id: str) -> dict[str, bool]:
    request.app.state.folders.drafts.discard_draft(draft_id)
    return {"ok": True}
