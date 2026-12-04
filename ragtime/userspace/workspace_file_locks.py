"""Cross-process coordination for saved workspace paths."""

import asyncio
import errno
import fcntl
import hashlib
import os
import posixpath
import secrets
import stat
import threading
import unicodedata
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypeVar

import anyio
from fastapi import HTTPException

from ragtime.config import settings
from ragtime.userspace.development_file_authority import _open_lock_file

_locks: dict[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock] = {}
_thread_locks: dict[str, threading.Lock] = {}
_descriptors: dict[str, int] = {}
_pid = os.getpid()
LOCK_TIMEOUT_SECONDS = 10.0
LOCK_POLL_SECONDS = 0.025
_T = TypeVar("_T")


async def run_locked_io(function: Callable[..., _T], *args: object) -> _T:
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


def atomic_write(target: Path, temp_dir: Path, content: str, *, create_only: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(temp_dir, 0o700)
    temporary = temp_dir / secrets.token_hex(16)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as stream:
            if not create_only:
                try:
                    os.fchmod(stream.fileno(), stat.S_IMODE(target.stat().st_mode))
                except FileNotFoundError:
                    pass
            stream.write(content.encode("utf-8"))
        if not create_only:
            os.replace(temporary, target)
            return
        try:
            os.link(temporary, target)
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                raise
            fallback_fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            created = os.fstat(fallback_fd)
            try:
                with os.fdopen(fallback_fd, "wb") as stream:
                    stream.write(content.encode("utf-8"))
            except BaseException:
                try:
                    current = target.stat()
                    if (current.st_dev, current.st_ino) == (created.st_dev, created.st_ino):
                        target.unlink()
                except FileNotFoundError:
                    pass
                raise
    finally:
        temporary.unlink(missing_ok=True)


def _saved_lock_directory(workspace_id: str) -> Path:
    digest = hashlib.sha256(workspace_id.encode("utf-8")).hexdigest()[:32]
    return Path(settings.index_data_path) / "_userspace" / "file-locks" / digest


def _busy() -> HTTPException:
    return HTTPException(status_code=503, detail={"code": "workspace_busy", "message": "Workspace is busy; retry shortly"})


def _path_lock_identity(path: str) -> str:
    return unicodedata.normalize("NFC", posixpath.normpath(path)).casefold()


def _path_shard(path: str) -> int:
    key = _path_lock_identity(path)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % 64


@asynccontextmanager
async def saved_path_locks(workspace_id: str, paths: Iterable[str]) -> AsyncIterator[None]:
    global _pid
    if _pid != os.getpid():
        for fd in _descriptors.values():
            os.close(fd)
        _descriptors.clear()
        _locks.clear()
        _thread_locks.clear()
        _pid = os.getpid()
    directory = _saved_lock_directory(workspace_id)
    lock_paths = [str(directory / f"{shard:02d}.lock") for shard in sorted({_path_shard(path) for path in paths})]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + LOCK_TIMEOUT_SECONDS
    acquired: list[asyncio.Lock] = []
    acquired_threads: list[threading.Lock] = []
    locked_fds: list[int] = []
    opened_paths: list[str] = []
    try:
        for path in lock_paths:
            lock = _locks.setdefault((loop, path), asyncio.Lock())
            try:
                with anyio.fail_after(max(0, deadline - loop.time())):
                    await lock.acquire()
            except TimeoutError:
                raise _busy() from None
            acquired.append(lock)
        for path in lock_paths:
            thread_lock = _thread_locks.setdefault(path, threading.Lock())
            while not thread_lock.acquire(blocking=False):
                if loop.time() >= deadline:
                    raise _busy() from None
                await asyncio.sleep(min(LOCK_POLL_SECONDS, max(0, deadline - loop.time())))
            acquired_threads.append(thread_lock)
        for path in lock_paths:
            existing_fd = _descriptors.get(path)
            if existing_fd is None:
                fd = _open_lock_file(Path(path))
                _descriptors[path] = fd
            else:
                fd = existing_fd
            opened_paths.append(path)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked_fds.append(fd)
                    break
                except BlockingIOError:
                    if loop.time() >= deadline:
                        raise _busy() from None
                    await asyncio.sleep(min(LOCK_POLL_SECONDS, max(0, deadline - loop.time())))
        yield
    finally:
        try:
            for fd in reversed(locked_fds):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            for path in reversed(opened_paths):
                os.close(_descriptors.pop(path))
            for thread_lock in reversed(acquired_threads):
                thread_lock.release()
            for async_lock in reversed(acquired):
                async_lock.release()
