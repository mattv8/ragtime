"""Workspace lifecycle lock and pinned file authority for development file work.

The lock is an OS ``flock`` on a persistent, per-workspace file under
``INDEX_DATA_PATH/_userspace/file-authority-locks``.  Lock files are never
unlinked: the kernel releases the lock when the descriptor closes or the process
exits.  Callers that hold the lock must not start a runtime, and runtime starts
must acquire the lock before the in-process workspace GC fence.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import os
import stat
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from ragtime.config import settings

LOCK_TIMEOUT_SECONDS = 30.0
LOCK_POLL_SECONDS = 0.02
SAVED_FILE_AUTHORITY = "saved"
WORKSPACE_FILE_AUTHORITY_CAPABILITY = "workspace_file_authority"

_LOCK_DIRECTORY = ("_userspace", "file-authority-locks")


def lifecycle_lock_path(workspace_id: str, data_root: Path | None = None) -> Path:
    root = Path(settings.index_data_path) if data_root is None else Path(data_root)
    digest = hashlib.sha256(workspace_id.encode("utf-8")).hexdigest()
    return root.joinpath(*_LOCK_DIRECTORY, f"{digest}.lock")


def _busy() -> HTTPException:
    return HTTPException(status_code=503, detail="Workspace file authority is busy; retry shortly")


def _unavailable() -> HTTPException:
    return HTTPException(status_code=503, detail="Workspace file authority is unavailable")


def _open_lock_file(path: Path) -> int:
    try:
        os.makedirs(path.parent, mode=0o700, exist_ok=True)
        if not stat.S_ISDIR(os.lstat(path.parent).st_mode):
            raise _unavailable()
        os.chmod(path.parent, 0o700)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise _unavailable() from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _unavailable()
        os.fchmod(fd, 0o600)
        return fd
    except BaseException:
        os.close(fd)
        raise


async def acquire_lifecycle_lock(
    workspace_id: str,
    *,
    data_root: Path | None = None,
    timeout_seconds: float | None = None,
    poll_seconds: float = LOCK_POLL_SECONDS,
) -> int:
    """Return an exclusively locked descriptor, or raise 503 after the bounded wait."""
    timeout = LOCK_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    fd = _open_lock_file(lifecycle_lock_path(workspace_id, data_root))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if loop.time() >= deadline:
                    raise _busy() from None
                await asyncio.sleep(poll_seconds)
            except OSError as exc:
                raise _unavailable() from exc
    except BaseException:
        os.close(fd)
        raise


def release_lifecycle_lock(fd: int) -> None:
    os.close(fd)


@asynccontextmanager
async def workspace_lifecycle_lock(
    workspace_id: str,
    *,
    data_root: Path | None = None,
    timeout_seconds: float | None = None,
) -> AsyncIterator[None]:
    fd = await acquire_lifecycle_lock(workspace_id, data_root=data_root, timeout_seconds=timeout_seconds)
    try:
        yield
    finally:
        release_lifecycle_lock(fd)


@dataclass
class _SavedMountSnapshot:
    mounts: frozenset[tuple[str, Path]] | None = None


@dataclass(frozen=True)
class FileAuthority:
    """Immutable identity captured while the lifecycle lock was held."""

    workspace_id: str
    worker_session_id: str
    row_id: str | None = None
    provider_session_id: str | None = None
    saved_mounts: _SavedMountSnapshot = field(default_factory=_SavedMountSnapshot, init=False, compare=False, repr=False)

    @property
    def is_saved(self) -> bool:
        return self.worker_session_id == SAVED_FILE_AUTHORITY


def saved_file_authority(workspace_id: str) -> FileAuthority:
    return FileAuthority(workspace_id=workspace_id, worker_session_id=SAVED_FILE_AUTHORITY)


# Set only by the outer scope that holds the lifecycle lock.  Nested same-workspace
# work reuses this pin instead of re-acquiring the (non-reentrant) file lock.
_pinned_authority: ContextVar[FileAuthority | None] = ContextVar("workspace_file_authority_pin", default=None)


def current_file_authority(workspace_id: str) -> FileAuthority | None:
    pin = _pinned_authority.get()
    return pin if pin is not None and pin.workspace_id == workspace_id else None


@contextmanager
def pinned_file_authority(authority: FileAuthority) -> Iterator[FileAuthority]:
    token = _pinned_authority.set(authority)
    try:
        yield authority
    finally:
        _pinned_authority.reset(token)


FILE_AUTHORITY_CHANGED_CODE = "file_authority_changed"


def file_authority_changed_detail() -> dict[str, str]:
    return {"code": FILE_AUTHORITY_CHANGED_CODE, "message": "Workspace file authority changed; retry against the current tree"}


def require_manager_capability(health: Any) -> None:
    """Fail closed unless the manager advertises the verified file-authority contract."""
    metadata = health.get("metadata") if isinstance(health, dict) else None
    capabilities = metadata.get("runtime_capabilities") if isinstance(metadata, dict) else None
    if not isinstance(capabilities, dict) or capabilities.get(WORKSPACE_FILE_AUTHORITY_CAPABILITY) is not True:
        raise HTTPException(
            status_code=409,
            detail="Runtime manager does not support workspace file authority; retry after the runtime is upgraded",
        )


def live_file_authority(
    workspace_id: str,
    *,
    row_id: str,
    provider_session_id: str,
    row_state: str,
    status: dict[str, Any],
) -> FileAuthority:
    """Pin a live session only when both the row and the worker are settled and unambiguous."""
    if row_state != "running" or status.get("state") != "running":
        raise HTTPException(status_code=409, detail="Runtime session is changing state; retry shortly")
    worker = status.get("file_authority")
    if not isinstance(worker, str) or not worker.strip() or worker == SAVED_FILE_AUTHORITY:
        raise HTTPException(status_code=409, detail="Runtime file authority is ambiguous; retry shortly")
    return FileAuthority(
        workspace_id=workspace_id,
        worker_session_id=worker,
        row_id=row_id,
        provider_session_id=provider_session_id,
    )
