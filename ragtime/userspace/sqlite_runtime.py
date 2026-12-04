"""Runtime coordination for protected User Space SQLite operations.

The durable marker is deliberately independent from the runtime process.  A
crashed control plane must not accidentally restart a workspace whose database
publication may have been interrupted.
"""

from __future__ import annotations

import asyncio
import contextvars
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import stat
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, TypeVar
from uuid import uuid4

from fastapi import HTTPException

from ragtime.config import settings
from ragtime.core.runtime_manager_client import runtime_manager_enabled, runtime_manager_request
from runtime.core.secure_files import (
    SecureFileError,
    delete_file,
    ensure_directory,
    fsync_directory,
    publish_regular_file,
    sha256_regular_file,
    stat_regular_file,
)

_WORKSPACE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
_MARKER_NAME = "sqlite-maintenance-intent.json"
_MARKER_LOCK_SUFFIX = ".lock"
_OPERATION_LOCK_NAME = "sqlite-operation.lock"
_LEGACY_RECEIPT_NAME = "legacy-restore-recovery.json"
_LEGACY_PRESERVED_NAME = "legacy-restore-preserved"
_DATABASE_DIRECTORY = ".ragtime/db"
_T = TypeVar("_T")
_logger = logging.getLogger(__name__)

_maintenance_held: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("_sqlite_maintenance_held", default=frozenset())
_maintenance_leases: contextvars.ContextVar[dict[str, tuple[str, asyncio.Task[Any]]]] = contextvars.ContextVar("_sqlite_maintenance_leases", default={})
_maintenance_authorities: contextvars.ContextVar[dict[str, tuple[str, str | None, bool, asyncio.Task[Any]]]] = contextvars.ContextVar(
    "_sqlite_maintenance_authorities", default={}
)
_restore_git_lease: contextvars.ContextVar[tuple[str, str, asyncio.Task[Any]] | None] = contextvars.ContextVar("_sqlite_restore_git_lease", default=None)
_operation_held: contextvars.ContextVar[dict[str, tuple[bool, int, int, asyncio.Task[Any]]]] = contextvars.ContextVar("_sqlite_operation_held", default={})
_recovery_held: contextvars.ContextVar[dict[str, asyncio.Task[Any]]] = contextvars.ContextVar("_sqlite_recovery_held", default={})


def restore_refusal_detail(kind: str) -> dict[str, str]:
    details = {
        "receipt": (
            "restore_recovery_required",
            "A previous restore didn't finish. In Database history, choose Abort under Interrupted database maintenance, then try again.",
        ),
        "drain": (
            "restore_recovery_required",
            "Ragtime couldn't confirm the restore stopped, so your live databases were kept. Try Abort again in a minute. If it keeps failing, ask an administrator to restart the workspace runtime.",
        ),
        "cutover": ("runtime_history_cutover_in_progress", "Database history is being upgraded. Try again in a moment."),
    }
    code, message = details[kind]
    return {"code": code, "message": message}


def disk_history_cutover_in_progress() -> bool:
    root = Path(settings.index_data_path).resolve() / "_userspace"
    history = root / "_sqlite_history"
    if os.path.lexists(root / ".sqlite-history-activation-intent.json") or os.path.lexists(history / "activation-v1.json"):
        return True
    journal = history / "transfers" / "import-journal.json"
    try:
        fd = os.open(journal, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                return True
            payload = json.load(source)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if not isinstance(payload, dict) or not isinstance(payload.get("phase"), str) or payload["phase"] not in {"installing", "committed"}:
        return True
    if "activation_required" in payload and type(payload["activation_required"]) is not bool:
        return True
    if payload["phase"] == "installing":
        return True
    required = payload.get("activation_required")
    return type(required) is not bool or required


def _workspace_dir(workspace_id: str) -> Path:
    if not _WORKSPACE_ID_RE.fullmatch(str(workspace_id or "")):
        raise HTTPException(status_code=400, detail="Invalid workspace ID")
    return Path(settings.index_data_path).resolve() / "_userspace" / "workspaces" / workspace_id


def _canonical_root(workspace_id: str) -> Path:
    return _workspace_dir(workspace_id) / "files"


def _marker_path(workspace_id: str) -> Path:
    return _workspace_dir(workspace_id) / "sqlite_backups" / _MARKER_NAME


def _operation_lock_path(workspace_id: str) -> Path:
    return _workspace_dir(workspace_id) / "sqlite_backups" / _OPERATION_LOCK_NAME


class LegacyRestoreReceiptError(ValueError):
    """A legacy restore receipt or its preserved files cannot be verified."""


@dataclass(frozen=True)
class LegacyRestoreDatabase:
    relative_path: str
    preserved_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class LegacyRestoreReceipt:
    version: int
    workspace_id: str
    lease_id: str
    created_at: str
    databases: tuple[LegacyRestoreDatabase, ...]
    container_instance: str | None


def _receipt_path(workspace_id: str) -> Path:
    return _workspace_dir(workspace_id) / "sqlite_backups" / _LEGACY_RECEIPT_NAME


def _require_restore_directory(path: Path) -> None:
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise LegacyRestoreReceiptError("Legacy restore directory is unsafe")


def _valid_restore_name(name: str) -> bool:
    return bool(name and name not in {".", ".."} and "/" not in name and "\\" not in name and "\x00" not in name)


def _parse_legacy_restore_receipt(workspace_id: str, payload: Any) -> LegacyRestoreReceipt:
    try:
        if not isinstance(payload, dict) or set(payload) != {"version", "workspace_id", "lease_id", "created_at", "databases", "container_instance"}:
            raise ValueError
        lease_id = payload["lease_id"]
        created_at = payload["created_at"]
        rows = payload["databases"]
        if (
            type(payload["version"]) is not int
            or payload["version"] != 1
            or payload["workspace_id"] != workspace_id
            or not isinstance(lease_id, str)
            or not _WORKSPACE_ID_RE.fullmatch(lease_id)
            or not isinstance(created_at, str)
            or not isinstance(rows, list)
            or (payload["container_instance"] is not None and not isinstance(payload["container_instance"], str))
        ):
            raise ValueError
        datetime.fromisoformat(created_at)
        databases: list[LegacyRestoreDatabase] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"relative_path", "preserved_path", "sha256", "size_bytes"}:
                raise ValueError
            relative = row["relative_path"]
            digest = row["sha256"]
            size = row["size_bytes"]
            if not isinstance(relative, str) or not relative.startswith(".ragtime/db/"):
                raise ValueError
            name = relative.removeprefix(".ragtime/db/")
            if (
                not _valid_restore_name(name)
                or name in seen
                or row["preserved_path"] != f"{_LEGACY_PRESERVED_NAME}/{lease_id}/blobs/{name}"
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or type(size) is not int
                or size < 0
            ):
                raise ValueError
            seen.add(name)
            databases.append(LegacyRestoreDatabase(relative, row["preserved_path"], digest, size))
        return LegacyRestoreReceipt(1, workspace_id, lease_id, created_at, tuple(databases), payload["container_instance"])
    except (ValueError, TypeError, KeyError) as exc:
        raise LegacyRestoreReceiptError("Legacy restore receipt is invalid") from exc


def read_legacy_restore_receipt(workspace_id: str) -> LegacyRestoreReceipt | None:
    path = _receipt_path(workspace_id)
    try:
        _require_restore_directory(path.parent)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LegacyRestoreReceiptError("Legacy restore receipt is unsafe") from exc
    try:
        with os.fdopen(fd, encoding="utf-8") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise LegacyRestoreReceiptError("Legacy restore receipt is unsafe")
            payload = json.load(source)
    except (OSError, ValueError) as exc:
        raise LegacyRestoreReceiptError("Legacy restore receipt is invalid") from exc
    return _parse_legacy_restore_receipt(workspace_id, payload)


def preserve_legacy_restore_databases(
    workspace_id: str, lease_id: str, files_dir: Path, names: list[str], *, container_instance: str | None = None
) -> LegacyRestoreReceipt:
    from ragtime.userspace.sqlite_history import SqliteHistoryService

    if not _WORKSPACE_ID_RE.fullmatch(lease_id) or len(set(names)) != len(names) or any(not _valid_restore_name(name) for name in names):
        raise LegacyRestoreReceiptError("Invalid legacy restore preservation identity")
    path = _receipt_path(workspace_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require_restore_directory(path.parent)
    if os.path.lexists(path):
        raise LegacyRestoreReceiptError("Legacy restore recovery is already required")
    preserved_root = path.parent / _LEGACY_PRESERVED_NAME
    preserved_root.mkdir(mode=0o700, exist_ok=True)
    _require_restore_directory(preserved_root)
    os.chmod(preserved_root, 0o700)
    _fsync_marker_directory(preserved_root)
    directory = preserved_root / lease_id
    directory.mkdir(mode=0o700)
    os.chmod(directory, 0o700)
    _fsync_marker_directory(directory)
    blobs = directory / "blobs"
    blobs.mkdir(mode=0o700)
    os.chmod(blobs, 0o700)
    _fsync_marker_directory(blobs)
    records: list[LegacyRestoreDatabase] = []
    for name in names:
        SqliteHistoryService._capture_confined(files_dir, name, blobs, name)
        target = blobs / name
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise LegacyRestoreReceiptError("Preserved database is unsafe")
            os.fchmod(fd, 0o600)
            digest = hashlib.sha256()
            size = 0
            while block := os.read(fd, 1024 * 1024):
                digest.update(block)
                size += len(block)
            os.fsync(fd)
        finally:
            os.close(fd)
        records.append(LegacyRestoreDatabase(f".ragtime/db/{name}", f"{_LEGACY_PRESERVED_NAME}/{lease_id}/blobs/{name}", digest.hexdigest(), size))
    _fsync_marker_directory(blobs / "entry")
    receipt = LegacyRestoreReceipt(1, workspace_id, lease_id, datetime.now(timezone.utc).isoformat(), tuple(records), container_instance)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(asdict(receipt), output, sort_keys=True)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        _fsync_marker_directory(path)
    finally:
        temporary.unlink(missing_ok=True)
    return receipt


def publish_legacy_restore_receipt(receipt: LegacyRestoreReceipt, files_dir: Path) -> None:
    if read_legacy_restore_receipt(receipt.workspace_id) != receipt:
        raise LegacyRestoreReceiptError("Legacy restore receipt ownership was lost")
    root = _receipt_path(receipt.workspace_id).parent
    try:
        for database in receipt.databases:
            details = stat_regular_file(root, database.preserved_path)
            if details is None or details.st_size != database.size_bytes or sha256_regular_file(root, database.preserved_path) != database.sha256:
                raise LegacyRestoreReceiptError("Preserved database verification failed")
        ensure_directory(files_dir, _DATABASE_DIRECTORY, mode=0o700)
        for database in receipt.databases:
            publish_regular_file(root, database.preserved_path, files_dir, database.relative_path)
            for suffix in ("-wal", "-shm", "-journal"):
                delete_file(files_dir, database.relative_path + suffix)
            # Sidecar removals must be durable before the caller deletes the receipt.
            fsync_directory(files_dir, _DATABASE_DIRECTORY)
    except (OSError, SecureFileError) as exc:
        raise LegacyRestoreReceiptError("Preserved database is unavailable or unsafe") from exc


def clear_legacy_restore_receipt(receipt: LegacyRestoreReceipt) -> None:
    if read_legacy_restore_receipt(receipt.workspace_id) != receipt:
        raise LegacyRestoreReceiptError("Legacy restore receipt ownership was lost")
    path = _receipt_path(receipt.workspace_id)
    _require_restore_directory(path.parent / _LEGACY_PRESERVED_NAME)
    _require_restore_directory(path.parent / _LEGACY_PRESERVED_NAME / receipt.lease_id)
    path.unlink()
    _fsync_marker_directory(path)
    directory = path.parent / _LEGACY_PRESERVED_NAME / receipt.lease_id
    shutil.rmtree(directory)
    _fsync_marker_directory(directory)


async def run_sqlite_blocking(func: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    """Run blocking SQLite coordination work without orphaning it on cancellation."""
    context = contextvars.copy_context()
    task = asyncio.create_task(asyncio.to_thread(context.run, func, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Do not release a fence or close its descriptor until the kernel call
        # finished.  Repeated cancellation is expected during request teardown.
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        try:
            task.result()
        except BaseException as exc:
            _logger.error("Cancelled SQLite blocking operation completed with an error", exc_info=exc)
        raise


def _open_regular_lock(path: Path) -> int:
    """Open a lock leaf below a no-follow protected directory chain."""
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    root_fd = parent_fd = -1
    try:
        root_fd = os.open(path.parent.parent, directory_flags)
        try:
            parent_fd = os.open(path.parent.name, directory_flags, dir_fd=root_fd)
        except FileNotFoundError:
            os.mkdir(path.parent.name, mode=0o700, dir_fd=root_fd)
            parent_fd = os.open(path.parent.name, directory_flags, dir_fd=root_fd)
        fd = os.open(path.name, file_flags, 0o600, dir_fd=parent_fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OSError("SQLite lock is not a regular file")
        return fd
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=423, detail="SQLite operation lock path is unsafe") from exc
    finally:
        if parent_fd >= 0:
            os.close(parent_fd)
        if root_fd >= 0:
            os.close(root_fd)


def _acquire_operation_lock(path: Path, *, exclusive: bool, nonblocking: bool = False) -> int:
    fd = _open_regular_lock(path)
    flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if nonblocking:
        flags |= fcntl.LOCK_NB
    try:
        fcntl.flock(fd, flags)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _release_operation_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@asynccontextmanager
async def _sqlite_workspace_operation(workspace_id: str, *, exclusive: bool, nonblocking: bool = False) -> AsyncIterator[None]:
    """Hold a process-wide flock for the full control-plane operation body."""
    held = _operation_held.get()
    current = held.get(workspace_id)
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("SQLite workspace operation requires an asyncio task")
    if current is not None and current[3] is task:
        current_exclusive, depth, fd, _owner = current
        if exclusive and not current_exclusive:
            raise HTTPException(status_code=423, detail="SQLite operation cannot upgrade a shared workspace lock")
        updated = dict(held)
        updated[workspace_id] = (current_exclusive, depth + 1, fd, task)
        token = _operation_held.set(updated)
        try:
            yield
        finally:
            _operation_held.reset(token)
        return

    acquired: list[int] = []

    def acquire() -> int:
        fd = _acquire_operation_lock(_operation_lock_path(workspace_id), exclusive=exclusive, nonblocking=nonblocking)
        acquired.append(fd)
        return fd

    try:
        fd = await run_sqlite_blocking(acquire)
    except BlockingIOError as exc:
        raise HTTPException(status_code=423, detail="SQLite workspace operation is active") from exc
    except asyncio.CancelledError:
        if acquired:
            await run_sqlite_blocking(_release_operation_lock, acquired[0])
        raise
    if task is None:  # pragma: no cover - async context managers always run in a task.
        raise RuntimeError("SQLite workspace operation requires an asyncio task")
    token = _operation_held.set({**held, workspace_id: (exclusive, 1, fd, task)})
    try:
        yield
    finally:
        _operation_held.reset(token)
        await run_sqlite_blocking(_release_operation_lock, fd)


@contextmanager
def _marker_lock(path: Path):
    """Serialize marker ownership changes across control-plane processes."""
    lock_path = path.with_name(f"{path.name}{_MARKER_LOCK_SUFFIX}")
    lock_fd = _open_regular_lock(lock_path)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _write_temporary_marker(path: Path, payload: dict[str, object]) -> Path:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def _fsync_marker_directory(path: Path) -> None:
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def read_marker(path: Path) -> dict[str, object] | None:
    """Return a validated marker payload, rejecting unsafe marker shapes.

    Symlinks, directories, and malformed markers raise HTTP 423.
    Missing markers return None.
    """
    try:
        marker_stat = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(marker_stat.st_mode):
        raise HTTPException(status_code=423, detail="SQLite maintenance marker is unsafe")

    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        marker_fd = os.open(path, flags)
        with os.fdopen(marker_fd, "r", encoding="utf-8") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise HTTPException(status_code=423, detail="SQLite maintenance marker is unsafe")
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=423, detail="SQLite maintenance marker is unsafe") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("lease_id"), str):
        raise HTTPException(status_code=423, detail="SQLite maintenance marker is unsafe")
    return payload


# Alias for internal use
_read_regular_marker = read_marker


def _claim_marker(path: Path, payload: dict[str, object]) -> None:
    """Create the initial intent atomically without replacing another lease."""
    with _marker_lock(path):
        if os.path.lexists(path):
            raise HTTPException(status_code=423, detail="SQLite workspace maintenance is already in progress")
        temporary = _write_temporary_marker(path, payload)
        try:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise HTTPException(status_code=423, detail="SQLite workspace maintenance is already in progress") from exc
            _fsync_marker_directory(path)
        finally:
            temporary.unlink(missing_ok=True)
            _fsync_marker_directory(path)


def _update_owned_marker(path: Path, lease_id: str, payload: dict[str, object]) -> None:
    """Advance marker state only while the expected lease still owns it."""
    with _marker_lock(path):
        current = _read_regular_marker(path)
        if current is None or current.get("lease_id") != lease_id or payload.get("lease_id") != lease_id:
            raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")
        temporary = _write_temporary_marker(path, payload)
        try:
            os.replace(temporary, path)
            _fsync_marker_directory(path)
        finally:
            temporary.unlink(missing_ok=True)


def _assert_owned_marker(path: Path, lease_id: str) -> None:
    with _marker_lock(path):
        current = _read_regular_marker(path)
        if current is None or current.get("lease_id") != lease_id:
            raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")


def _remove_owned_marker(path: Path, lease_id: str) -> bool:
    """Remove a marker only if it is a regular marker for the expected lease."""
    with _marker_lock(path):
        current = _read_regular_marker(path)
        if current is None or current.get("lease_id") != lease_id:
            return False
        path.unlink()
        _fsync_marker_directory(path)
        return True


def _disabled_runtime_evidence(workspace_dir: Path) -> bool:
    """Conservatively reject offline maintenance with a retained runtime tree."""
    rootfs_workspace = workspace_dir / "rootfs" / "workspace"
    try:
        return rootfs_workspace.exists() and any(rootfs_workspace.iterdir())
    except OSError:
        return True


def _current_legacy_maintenance_lease_id(workspace_id: str) -> str | None:
    held = _maintenance_leases.get().get(workspace_id)
    return held[0] if held is not None and held[1] is asyncio.current_task() else None


@contextmanager
def legacy_restore_git_lease(workspace_id: str):
    lease_id = _current_legacy_maintenance_lease_id(workspace_id)
    task = asyncio.current_task()
    token = _restore_git_lease.set((workspace_id, lease_id, task) if lease_id and task else None)
    try:
        yield
    finally:
        _restore_git_lease.reset(token)


def current_legacy_restore_git_lease_id(workspace_id: str) -> str | None:
    held = _restore_git_lease.get()
    if held is None or held[0] != workspace_id or held[2] is not asyncio.current_task():
        return None
    return held[1] if _current_legacy_maintenance_lease_id(workspace_id) == held[1] else None


def current_legacy_maintenance_authority(workspace_id: str) -> tuple[str, str | None, bool] | None:
    held = _maintenance_authorities.get().get(workspace_id)
    return held[:3] if held is not None and held[3] is asyncio.current_task() else None


async def close_legacy_restore_git(
    workspace_id: str, lease_id: str | None = None, *, container_instance: str | None = None, receiptless_recovery: bool = False
) -> None:
    lease_id = lease_id or _current_legacy_maintenance_lease_id(workspace_id)
    if lease_id is None:
        return
    try:
        response = await runtime_manager_request(
            "POST",
            f"/workspaces/{workspace_id}/sqlite-maintenance/{lease_id}/close-git",
            json_payload={"container_instance": container_instance},
            retry_safe=False,
        )
        if (
            not isinstance(response, dict)
            or type(response.get("lease_known")) is not bool
            or type(response.get("drained")) is not bool
            or (not response["drained"] and not (receiptless_recovery and response["lease_known"] is False))
        ):
            raise ValueError("Git drain was not confirmed")
    except BaseException as exc:
        raise HTTPException(status_code=503, detail=restore_refusal_detail("drain")) from exc


async def assert_sqlite_workspace_maintenance_held(workspace_id: str) -> None:
    """Assert that the current task holds maintenance for the workspace.

    Raises HTTP 423 if maintenance is not held.
    """
    held = _maintenance_held.get()
    if workspace_id not in held:
        raise HTTPException(
            status_code=423,
            detail="SQLite workspace maintenance is not held in current context",
        )


async def assert_sqlite_workspace_available(workspace_id: str) -> None:
    """Reject platform SQLite mutations while a durable maintenance intent exists."""
    marker = _marker_path(workspace_id)
    if os.path.lexists(marker):
        raise HTTPException(
            status_code=423,
            detail="Workspace SQLite maintenance recovery is required before database access",
        )


@asynccontextmanager
async def sqlite_workspace_access(workspace_id: str, *, maintenance: bool = False, recovery_receipt: LegacyRestoreReceipt | None = None) -> AsyncIterator[Path]:
    """Yield a pinned authoritative root; never guess after runtime ambiguity."""
    if not _workspace_dir(workspace_id).is_dir():
        raise HTTPException(status_code=404, detail="Workspace not found")
    async with _sqlite_workspace_operation(workspace_id, exclusive=maintenance):
        if maintenance and os.path.lexists(_receipt_path(workspace_id)):
            if (
                recovery_receipt is None
                or _recovery_held.get().get(workspace_id) is not asyncio.current_task()
                or await run_sqlite_blocking(read_legacy_restore_receipt, workspace_id) != recovery_receipt
            ):
                raise HTTPException(status_code=409, detail=restore_refusal_detail("receipt"))
            await run_sqlite_blocking(_assert_owned_marker, _marker_path(workspace_id), recovery_receipt.lease_id)
            root = _canonical_root(workspace_id)
            if not root.is_dir():
                raise HTTPException(status_code=503, detail="Canonical workspace files are unavailable")
            yield root
            return
        async with _sqlite_workspace_access_locked(workspace_id, maintenance=maintenance) as root:
            yield root


@asynccontextmanager
async def _sqlite_workspace_access_locked(workspace_id: str, *, maintenance: bool = False) -> AsyncIterator[Path]:
    """Implement access after the local shared/exclusive operation lock is held."""
    workspace_dir = _workspace_dir(workspace_id)
    canonical = _canonical_root(workspace_id)
    if not workspace_dir.is_dir():
        raise HTTPException(status_code=404, detail="Workspace not found")
    await assert_sqlite_workspace_available(workspace_id)
    lease_id = uuid4().hex
    marker = _marker_path(workspace_id)

    async def refuse_cutover() -> None:
        if await run_sqlite_blocking(disk_history_cutover_in_progress):
            if not await run_sqlite_blocking(_remove_owned_marker, marker, lease_id):
                raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")
            raise HTTPException(status_code=409, detail=restore_refusal_detail("cutover"))

    if not runtime_manager_enabled():
        if not canonical.is_dir():
            raise HTTPException(status_code=503, detail="Canonical workspace files are unavailable")
        if not maintenance:
            yield canonical
            return
        await run_sqlite_blocking(
            _claim_marker,
            marker,
            {"workspace_id": workspace_id, "lease_id": lease_id, "state": "offline-acquiring", "origin": "offline"},
        )
        await refuse_cutover()
        if _disabled_runtime_evidence(workspace_dir):
            raise HTTPException(status_code=503, detail="Runtime state is ambiguous while runtime manager is disabled")
        try:
            await run_sqlite_blocking(
                _update_owned_marker,
                marker,
                lease_id,
                {"workspace_id": workspace_id, "lease_id": lease_id, "state": "offline-active", "origin": "offline"},
            )
            offline_token = _maintenance_held.set(_maintenance_held.get() | {workspace_id})
            task = asyncio.current_task()
            if task is None:
                raise RuntimeError("SQLite maintenance requires an asyncio task")
            authority_token = _maintenance_authorities.set({**_maintenance_authorities.get(), workspace_id: (lease_id, None, False, task)})
            try:
                yield canonical
            finally:
                _maintenance_authorities.reset(authority_token)
                _maintenance_held.reset(offline_token)
        except BaseException:
            # An interrupted offline publication is no safer than an online one.
            raise
        else:
            if not await run_sqlite_blocking(_remove_owned_marker, marker, lease_id):
                raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")
        return

    if maintenance:
        await run_sqlite_blocking(
            _claim_marker,
            marker,
            {"workspace_id": workspace_id, "lease_id": lease_id, "state": "acquiring", "origin": "online"},
        )
        await refuse_cutover()
    acquired = False
    online_token: contextvars.Token[frozenset[str]] | None = None
    lease_token: contextvars.Token[dict[str, tuple[str, asyncio.Task[Any]]]] | None = None
    online_authority_token: contextvars.Token[dict[str, tuple[str, str | None, bool, asyncio.Task[Any]]]] | None = None
    try:
        result = await runtime_manager_request(
            "POST",
            f"/workspaces/{workspace_id}/sqlite-maintenance",
            json_payload={"lease_id": lease_id, "maintenance": maintenance},
            retry_safe=False,
            surface_error_status=True,
        )
        acquired = True
        root = Path(str(result.get("authoritative_root") or "")).resolve()
        allowed = (canonical.resolve(), (workspace_dir / "rootfs" / "workspace").resolve())
        if root not in allowed or not root.is_dir():
            raise HTTPException(status_code=503, detail="Runtime returned an invalid authoritative workspace root")
        if maintenance:
            await run_sqlite_blocking(
                _update_owned_marker,
                marker,
                lease_id,
                {"workspace_id": workspace_id, "lease_id": lease_id, "state": "active", "origin": "online"},
            )
            instance = result.get("container_instance")
            if instance is not None and not isinstance(instance, str):
                raise HTTPException(status_code=503, detail="Runtime returned an invalid container identity")
            online_token = _maintenance_held.set(_maintenance_held.get() | {workspace_id})
            task = asyncio.current_task()
            if task is None:
                raise RuntimeError("SQLite maintenance requires an asyncio task")
            lease_token = _maintenance_leases.set({**_maintenance_leases.get(), workspace_id: (lease_id, task)})
            online_authority_token = _maintenance_authorities.set({**_maintenance_authorities.get(), workspace_id: (lease_id, instance, True, task)})
        try:
            yield root
        finally:
            if online_authority_token is not None:
                _maintenance_authorities.reset(online_authority_token)
            if lease_token is not None:
                _maintenance_leases.reset(lease_token)
            if online_token is not None:
                _maintenance_held.reset(online_token)
    except BaseException as exc:
        # A clean conflict proves the worker never admitted this maintenance
        # lease; unlike transport/5xx ambiguity it is safe to clear intent.
        if maintenance and not acquired and isinstance(exc, HTTPException) and exc.status_code == 409:
            await run_sqlite_blocking(_remove_owned_marker, marker, lease_id)
        # Leave the durable marker on every uncertain acquire/release path.
        if acquired and not maintenance:
            await runtime_manager_request("DELETE", f"/workspaces/{workspace_id}/sqlite-maintenance/{lease_id}", retry_safe=False)
        raise
    else:
        if acquired:
            await runtime_manager_request("DELETE", f"/workspaces/{workspace_id}/sqlite-maintenance/{lease_id}", retry_safe=False)
        if maintenance:
            if not await run_sqlite_blocking(_remove_owned_marker, marker, lease_id):
                raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")


@asynccontextmanager
async def sqlite_workspace_recovery(workspace_id: str, lease_id: str) -> AsyncIterator[None]:
    """Own recovery exclusively from receipt handling through marker release.

    A durable marker is crash evidence, not proof that its former holder is
    dead.  The non-blocking exclusive flock is that proof for control-plane
    SQLite operations; manager-origin markers additionally require the manager
    to be available to release the runtime fence.
    """
    marker = _marker_path(workspace_id)
    async with _sqlite_workspace_operation(workspace_id, exclusive=True, nonblocking=True):
        if not os.path.lexists(marker):
            raise HTTPException(status_code=404, detail="SQLite maintenance recovery is not pending")
        payload = await run_sqlite_blocking(read_marker, marker)
        if payload is None or payload.get("lease_id") != lease_id:
            raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")
        origin = payload.get("origin")
        if origin == "offline":
            if _disabled_runtime_evidence(_workspace_dir(workspace_id)):
                raise HTTPException(
                    status_code=503,
                    detail="Offline SQLite recovery is unsafe while a runtime tree may be active; restore the runtime manager",
                )
        elif origin != "online" or not runtime_manager_enabled():
            raise HTTPException(
                status_code=503,
                detail="SQLite recovery requires the runtime manager for online or ambiguous maintenance state",
            )
        task = asyncio.current_task()
        if task is None:  # pragma: no cover - async context managers always run in a task.
            raise RuntimeError("SQLite recovery requires an asyncio task")
        token = _recovery_held.set({**_recovery_held.get(), workspace_id: task})
        try:
            yield
        finally:
            _recovery_held.reset(token)


async def sqlite_workspace_operation_active(workspace_id: str) -> bool:
    """Advisory liveness probe: true means an operation lock cannot be owned now."""
    if not _workspace_dir(workspace_id).is_dir():
        return False
    if workspace_id in _operation_held.get():
        return True
    try:
        fd = await run_sqlite_blocking(_acquire_operation_lock, _operation_lock_path(workspace_id), exclusive=True, nonblocking=True)
    except (BlockingIOError, OSError):
        return True
    await run_sqlite_blocking(_release_operation_lock, fd)
    return False


async def recover_sqlite_workspace_maintenance(workspace_id: str, lease_id: str, *, action: str) -> None:
    """Release a verified recovery lease without reacquiring its operation lock."""
    if action not in {"complete", "abort"}:
        raise HTTPException(status_code=400, detail="Invalid SQLite maintenance recovery action")
    if _recovery_held.get().get(workspace_id) is not asyncio.current_task():
        async with sqlite_workspace_recovery(workspace_id, lease_id):
            await recover_sqlite_workspace_maintenance(workspace_id, lease_id, action=action)
        return
    marker = _marker_path(workspace_id)
    await run_sqlite_blocking(_assert_owned_marker, marker, lease_id)
    if runtime_manager_enabled():
        await runtime_manager_request("DELETE", f"/workspaces/{workspace_id}/sqlite-maintenance/{lease_id}", retry_safe=False)
    if not await run_sqlite_blocking(_remove_owned_marker, marker, lease_id):
        raise HTTPException(status_code=423, detail="SQLite maintenance marker ownership was lost")
