"""Native folder grants for guarded local document reads.

The native picker is the only caller of `FolderGrants.grant`. The renderer receives opaque grant ids and
relative paths, never filesystem paths. Reads and traversal stay pinned to directory handles opened without
following links. Windows pins the entire path from the local drive anchor through the requested entry.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import secrets
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NamedTuple

from ragtime import desktop_windows_files as windows
from ragtime.desktop_documents import DESKTOP_SUFFIXES, document_text
from ragtime.desktop_indexer_utils import (
    build_analysis_result,
    detect_location_warnings,
    is_dataless_or_offline_stat,
    is_prunable_directory,
    matches_source_filters,
    normalize_glob_patterns,
)
from ragtime.search.extraction import CODE_EXTENSIONS

STORE_FILE_NAME = "folder-grants.json"
STORE_VERSION = 1
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TRAVERSAL_ENTRIES = 10_000
MAX_DEPTH = 32
READ_CHUNK_BYTES = 64 * 1024
TEXT_ENCODING = "utf-8"
GRANT_ID_BYTES = 24
_WINDOWS_REPARSE_POINT = 0x400
_DIR_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_FILE_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_CORRUPT_STORE = "folder grant store is corrupt"
_INVALID_PATH = "relative path is not allowed"
_CODE_SUFFIXES = CODE_EXTENSIONS - DESKTOP_SUFFIXES
_SearchMode = Literal["hybrid", "text"]


class GrantError(RuntimeError):
    """Raised when a folder grant is refused or a granted read fails closed."""


class GrantIdentityError(GrantError):
    """The folder opened but its saved identity is not proven."""


class GrantNetworkDriveError(GrantError):
    """Network drives cannot be pinned safely."""


class _Identity(NamedTuple):
    dev: int
    ino: int


@dataclass(frozen=True)
class _Grant:
    id: str
    root: Path
    identity: _Identity
    on_root_failure: Callable[[], None] | None = None
    search_mode: _SearchMode = "hybrid"
    include_code: bool = False
    file_patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.search_mode not in ("hybrid", "text") or not isinstance(self.include_code, bool):
            raise GrantError(_CORRUPT_STORE)
        if any(not isinstance(patterns, tuple) or not all(isinstance(p, str) for p in patterns) for patterns in (self.file_patterns, self.exclude_patterns)):
            raise GrantError(_CORRUPT_STORE)


class _Selection(NamedTuple):
    """The first look at a folder the user selected; the save must find the same one."""

    root: Path
    identity: _Identity
    renew_id: str | None


class _EntryBudget:
    def __init__(self, limit: int) -> None:
        self._remaining = limit

    @property
    def remaining(self) -> int:
        return self._remaining

    def take(self) -> None:
        if self._remaining <= 0:
            raise GrantError("folder traversal exceeds the entry limit")
        self._remaining -= 1


class FolderGrants:
    """Owner-profile store of native folder grants."""

    def __init__(
        self, profile_root: Path, *, protected_roots: tuple[Path, ...] = (), original_root: Path | None = None, saved_device: int | None = None
    ) -> None:
        self._profile_root = Path(profile_root).resolve()
        self._protected_roots = {self._profile_root, *(path.resolve() for path in protected_roots)}
        self._store_path = self._profile_root / STORE_FILE_NAME
        # A failed identity check during configure can call back into _forget_selection.
        self._lock = threading.RLock()
        self._original_root = original_root
        self._saved_device = saved_device
        self._selected: dict[str, _Identity] = {}

    def grant(
        self,
        path: Path,
        *,
        renew_id: str | None = None,
        expected: _Selection | None = None,
        search_mode: _SearchMode = "hybrid",
        include_code: bool = False,
        file_patterns: Sequence[str] | None = None,
        exclude_patterns: Sequence[str] | None = None,
    ) -> str:
        norm_inc, norm_exc = _normalize_patterns(file_patterns), _normalize_patterns(exclude_patterns)
        try:
            root, identity = _pin_root(Path(path))
        except OSError as exc:
            raise GrantError("folder is unavailable") from exc
        if expected is not None and (root, identity) != (expected.root, expected.identity):
            raise GrantError("selected folder changed before it was saved")
        if any(_overlaps(root, path) for path in self._protected_roots):
            raise GrantError("folder overlaps application data")
        grant_id = renew_id or secrets.token_urlsafe(GRANT_ID_BYTES)
        with self._lock:
            grants = self._load()
            if renew_id and not any(grant.id == renew_id and grant.root == root for grant in grants):
                raise GrantError("folder changed before renewal")
            stored = identity
            if os.name != "nt":
                device = self._profile_device()
                stored = _Identity(self._saved_device if self._saved_device and identity.dev == device else 0, identity.ino)
            if renew_id:
                grants = [replace(grant, identity=stored) if grant.id == renew_id else grant for grant in grants]
            else:
                grants.append(
                    _Grant(grant_id, root, stored, search_mode=search_mode, include_code=include_code, file_patterns=norm_inc, exclude_patterns=norm_exc)
                )
            self._save(grants)
            self._selected[grant_id] = identity
        return grant_id

    def revoke(self, grant_id: str) -> bool:
        with self._lock:
            grants = self._load()
            kept = [grant for grant in grants if grant.id != grant_id]
            if len(kept) == len(grants):
                return False
            self._save(kept)
            self._selected.pop(grant_id, None)
            return True

    def list_grants(self) -> list[dict[str, str]]:
        with self._lock:
            return [{"id": grant.id, "label": grant.root.name} for grant in self._load()]

    def list_snapshot(self) -> list[tuple[dict[str, str], _Grant]]:
        with self._lock:
            return [({"id": grant.id, "label": grant.root.name}, self._effective_grant(grant)) for grant in self._load()]

    def options(self, grant_id: str) -> tuple[_SearchMode, bool]:
        with self._lock:
            grant = _find_grant(self._load(), grant_id)
            return grant.search_mode, grant.include_code

    def full_options(self, grant_id: str) -> dict[str, Any]:
        with self._lock:
            grant = _find_grant(self._load(), grant_id)
            return {
                "search_mode": grant.search_mode,
                "include_code": grant.include_code,
                "file_patterns": list(grant.file_patterns),
                "exclude_patterns": list(grant.exclude_patterns),
            }

    def configure(
        self,
        grant_id: str,
        *,
        search_mode: _SearchMode | None = None,
        include_code: bool | None = None,
        file_patterns: Sequence[str] | None = None,
        exclude_patterns: Sequence[str] | None = None,
    ) -> None:
        norm_inc = _normalize_patterns(file_patterns) if file_patterns is not None else None
        norm_exc = _normalize_patterns(exclude_patterns) if exclude_patterns is not None else None
        with self._lock:
            grants = self._load()
            grant = _find_grant(grants, grant_id)
            updated = replace(
                grant,
                search_mode=grant.search_mode if search_mode is None else search_mode,
                include_code=grant.include_code if include_code is None else include_code,
                file_patterns=grant.file_patterns if norm_inc is None else norm_inc,
                exclude_patterns=grant.exclude_patterns if norm_exc is None else norm_exc,
            )
            if updated == grant:
                return
            if updated.include_code and not grant.include_code:
                self.check_grant(self._effective_grant(grant))
            grants[grants.index(grant)] = updated
            self._save(grants)

    def read_text(self, grant_id: str, relative_path: str) -> str:
        grant = self._active_grant(grant_id)
        parts = _relative_parts(relative_path, grant)
        data = _read_relative(grant, parts)
        try:
            if is_folder_code(relative_path):
                if b"\x00" in data:
                    raise GrantError("file is not readable source code")
                return data.decode(TEXT_ENCODING)
            return document_text(parts[-1], data)
        except ValueError as exc:
            raise GrantError("file is not a readable desktop document") from exc

    def paths(self, grant_id: str) -> Iterator[str]:
        return (path for path, _ in self.inventory(grant_id))

    def inventory(self, grant_id: str) -> Iterator[tuple[str, str]]:
        grant = self._active_grant(grant_id)
        return ((path, signature) for path, signature in _walk_grant(grant) if _allowed_path(path, grant))

    def _profile_device(self) -> int | None:
        try:
            return os.lstat(self._original_root).st_dev if self._original_root is not None else None
        except OSError:
            return None

    def _effective_grant(self, grant: _Grant) -> _Grant:
        if os.name == "nt":
            return grant
        selected = self._selected.get(grant.id)
        if selected is not None:
            return replace(grant, identity=selected, on_root_failure=lambda: self._forget_selection(grant.id, selected))
        device = self._profile_device()
        if self._saved_device and grant.identity.dev == self._saved_device and device is not None:
            return replace(grant, identity=_Identity(device, grant.identity.ino))
        return replace(grant, identity=_Identity(-1, -1))

    def _forget_selection(self, grant_id: str, identity: _Identity) -> None:
        with self._lock:
            if self._selected.get(grant_id) == identity:
                self._selected.pop(grant_id)

    def require_current(self, grant_id: str) -> None:
        self.check_grant(self._active_grant(grant_id))

    def check_grant(self, grant: _Grant) -> None:
        if os.name == "nt":
            try:
                with windows.pinned_root(grant.root) as node:
                    if node.identity != grant.identity:
                        raise GrantIdentityError("granted folder changed; renew the grant")
                    return
            except OSError as exc:
                raise GrantError("granted folder is not accessible") from exc
        os.close(_open_root(grant))

    def select(self, path: Path) -> _Selection:
        root, identity = _pin_root(path)
        with self._lock:
            matches = [grant for grant in self._load() if grant.root == root]
        for grant in matches:
            try:
                self.require_current(grant.id)
            except GrantError:
                return _Selection(root, identity, grant.id)
        return _Selection(root, identity, None)

    def pin_draft_root(self, path: Path) -> tuple[Path, _Identity]:
        root, identity = _pin_root(path)
        if any(_overlaps(root, protected) for protected in self._protected_roots):
            raise GrantError("folder overlaps application data")
        return root, identity

    def analyze_grant(
        self, grant_id: str, *, include_code: bool | None = None, file_patterns: Sequence[str] | None = None, exclude_patterns: Sequence[str] | None = None
    ) -> dict[str, Any]:
        grant = self._active_grant(grant_id)
        return self.analyze_pinned(
            grant.root,
            grant.identity,
            include_code=grant.include_code if include_code is None else include_code,
            file_patterns=grant.file_patterns if file_patterns is None else file_patterns,
            exclude_patterns=grant.exclude_patterns if exclude_patterns is None else exclude_patterns,
        )

    def analyze_pinned(
        self, root: Path, identity: _Identity, *, include_code: bool = False, file_patterns: Sequence[str] = (), exclude_patterns: Sequence[str] = ()
    ) -> dict[str, Any]:
        grant = _Grant(
            "draft",
            root,
            identity,
            include_code=include_code,
            file_patterns=_normalize_patterns(file_patterns),
            exclude_patterns=_normalize_patterns(exclude_patterns),
        )
        analysis = _Analysis(grant)
        analysis.walk()
        network, warnings = detect_location_warnings(root)
        if analysis.offline:
            warnings.append("Cloud placeholder files may need to download before indexing.")
        return build_analysis_result(
            label=root.name,
            entries=analysis.entries,
            seen_dirs=analysis.seen_dirs,
            skipped_files=analysis.skipped,
            scanned_entries=analysis.scanned,
            location_warnings=warnings,
            is_network=network,
            elapsed_seconds=analysis.elapsed,
            truncated=analysis.truncated,
            current_excludes=grant.exclude_patterns,
        )

    def _active_grant(self, grant_id: str) -> _Grant:
        with self._lock:
            return self._effective_grant(_find_grant(self._load(), grant_id))

    def _load(self) -> list[_Grant]:
        try:
            raw = self._store_path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise GrantError("folder grant store is unreadable") from exc
        try:
            payload = json.loads(raw.decode(TEXT_ENCODING))
        except ValueError as exc:
            raise GrantError(_CORRUPT_STORE) from exc
        if not isinstance(payload, dict) or payload.get("version") != STORE_VERSION:
            raise GrantError(_CORRUPT_STORE)
        entries = payload.get("grants")
        if not isinstance(entries, list):
            raise GrantError(_CORRUPT_STORE)
        grants = [_grant_from_entry(entry) for entry in entries]
        return [grant for grant in grants if not any(_overlaps(grant.root, path) for path in self._protected_roots)]

    def _save(self, grants: list[_Grant]) -> None:
        payload = {"version": STORE_VERSION, "grants": [_grant_entry(grant) for grant in grants]}
        self._profile_root.mkdir(parents=True, exist_ok=True)
        _write_private_file(self._store_path, json.dumps(payload, sort_keys=True).encode(TEXT_ENCODING))


def _find_grant(grants: list[_Grant], grant_id: str) -> _Grant:
    for grant in grants:
        if grant.id == grant_id:
            return grant
    raise GrantError("unknown or revoked folder grant")


def _grant_entry(grant: _Grant) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": grant.id,
        "root": str(grant.root),
        "dev": grant.identity.dev,
        "ino": grant.identity.ino,
        "search_mode": grant.search_mode,
        "include_code": grant.include_code,
    }
    if grant.file_patterns:
        entry["file_patterns"] = list(grant.file_patterns)
    if grant.exclude_patterns:
        entry["exclude_patterns"] = list(grant.exclude_patterns)
    return entry


def _normalize_patterns(patterns: Sequence[str] | None) -> tuple[str, ...]:
    try:
        return normalize_glob_patterns(patterns)
    except ValueError as exc:
        raise GrantError("invalid glob pattern") from exc


def _stored_patterns(entry: dict[str, Any], key: str) -> tuple[str, ...]:
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise GrantError(_CORRUPT_STORE)
    try:
        return normalize_glob_patterns(value)
    except ValueError as exc:
        raise GrantError(_CORRUPT_STORE) from exc


def _grant_from_entry(entry: object) -> _Grant:
    if not isinstance(entry, dict):
        raise GrantError(_CORRUPT_STORE)
    grant_id, root, dev, ino = entry.get("id"), entry.get("root"), entry.get("dev"), entry.get("ino")
    if not (isinstance(grant_id, str) and isinstance(root, str) and isinstance(dev, int) and isinstance(ino, int)):
        raise GrantError(_CORRUPT_STORE)
    return _Grant(
        grant_id,
        Path(root),
        _Identity(dev, ino),
        search_mode=entry.get("search_mode", "hybrid"),
        include_code=entry.get("include_code", False),
        file_patterns=_stored_patterns(entry, "file_patterns"),
        exclude_patterns=_stored_patterns(entry, "exclude_patterns"),
    )


def _write_private_file(target: Path, data: bytes) -> None:
    fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=".folder-grants-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise
    _fsync_directory(target.parent)


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _identity(st: os.stat_result) -> _Identity:
    return _Identity(st.st_dev, st.st_ino)


def _is_link_like(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _WINDOWS_REPARSE_POINT)


def _pin_root(path: Path) -> tuple[Path, _Identity]:
    if os.name == "nt":
        try:
            with windows.pinned_root(path) as node:
                return path, _Identity(*node.identity)
        except windows.NetworkDriveError as exc:
            raise GrantNetworkDriveError("network drive is not supported for local folder grants") from exc
    if not path.is_absolute():
        raise GrantError("folder path must be absolute")
    first = os.lstat(path)
    _require_plain_directory(first)
    root = path.resolve(strict=True)
    st = os.lstat(root)
    _require_plain_directory(st)
    _require_identity(st, _identity(first))
    if root.parent == root or root.name.startswith("."):
        raise GrantError("folder cannot be a filesystem root or hidden folder")
    return root, _identity(st)


def _require_plain_directory(st: os.stat_result) -> None:
    if _is_link_like(st) or not stat.S_ISDIR(st.st_mode):
        raise GrantError("folder must be a plain directory")


def _overlaps(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _valid_component(name: str) -> bool:
    return bool(name) and not name.startswith(".") and not any(char in name for char in ":\\\x00")


def is_folder_code(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in _CODE_SUFFIXES


def _allowed_path(path: str, grant: _Grant) -> bool:
    return matches_source_filters(
        path,
        include_code=grant.include_code,
        file_patterns=grant.file_patterns,
        exclude_patterns=grant.exclude_patterns,
        allowed_doc_suffixes=DESKTOP_SUFFIXES,
        allowed_code_suffixes=_CODE_SUFFIXES,
    )


def _relative_parts(relative_path: object, grant: _Grant) -> tuple[str, ...]:
    if not isinstance(relative_path, str) or not relative_path:
        raise GrantError(_INVALID_PATH)
    parts = tuple(relative_path.split("/"))
    if len(parts) > MAX_DEPTH + 1 or not all(_valid_component(part) for part in parts):
        raise GrantError(_INVALID_PATH)
    if not _allowed_path(relative_path, grant):
        raise GrantError("file type is not allowed")
    return parts


def _require_identity(st: os.stat_result, expected: _Identity) -> None:
    if _identity(st) != expected:
        raise GrantIdentityError("granted folder changed; renew the grant")


def _open_at(dir_fd: int | None, name: str | Path, flags: int) -> int:
    try:
        return os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise GrantError("granted path is not accessible") from exc


def _entry_stat(dir_fd: int, name: str) -> os.stat_result:
    try:
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except OSError as exc:
        raise GrantError("granted entry is not accessible") from exc


def _require_entry(dir_fd: int, name: str, opened: os.stat_result) -> None:
    current = _entry_stat(dir_fd, name)
    if _is_link_like(current) or _identity(current) != _identity(opened):
        raise GrantError("granted entry changed while opening")


def _open_root(grant: _Grant) -> int:
    try:
        fd = _open_at(None, grant.root, _DIR_OPEN_FLAGS)
        try:
            _require_identity(os.fstat(fd), grant.identity)
        except BaseException:
            os.close(fd)
            raise
    except (GrantError, OSError) as exc:
        if grant.on_root_failure and (
            isinstance(exc, GrantIdentityError)
            or isinstance(exc, (FileNotFoundError, NotADirectoryError))
            or isinstance(exc.__cause__, (FileNotFoundError, NotADirectoryError))
        ):
            grant.on_root_failure()
        raise
    return fd


def _open_dir_at(dir_fd: int, name: str) -> int:
    fd = _open_at(dir_fd, name, _DIR_OPEN_FLAGS)
    try:
        _require_entry(dir_fd, name, os.fstat(fd))
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_bounded(fd: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while total <= MAX_FILE_BYTES:
        chunk = os.read(fd, READ_CHUNK_BYTES)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > MAX_FILE_BYTES:
        raise GrantError("file exceeds the 2 MiB limit")
    return b"".join(chunks)


def _read_file_at(dir_fd: int, name: str) -> bytes:
    fd = _open_at(dir_fd, name, _FILE_OPEN_FLAGS)
    try:
        opened = os.fstat(fd)
        _require_entry(dir_fd, name, opened)
        if not stat.S_ISREG(opened.st_mode):
            raise GrantError("granted path is not a regular file")
        if opened.st_size > MAX_FILE_BYTES:
            raise GrantError("file exceeds the 2 MiB limit")
        return _read_bounded(fd)
    finally:
        os.close(fd)


def _dir_entries(directory: int | Path, limit: int | None = None) -> list[str]:
    """Sorted entry names; reads at most `limit` entries from the directory when one is given."""
    with os.scandir(directory) as entries:
        selected = entries if limit is None else itertools.islice(entries, limit)
        return sorted(entry.name for entry in selected)


def _read_in_dir(dir_fd: int, parts: tuple[str, ...]) -> bytes:
    if len(parts) == 1:
        return _read_file_at(dir_fd, parts[0])
    child = _open_dir_at(dir_fd, parts[0])
    try:
        return _read_in_dir(child, parts[1:])
    finally:
        os.close(child)


def _read_relative(grant: _Grant, parts: tuple[str, ...]) -> bytes:
    if os.name == "nt":
        try:
            with windows.pinned_root(grant.root, grant.identity):
                return windows.read_relative(grant.root, parts, MAX_FILE_BYTES)
        except OSError as exc:
            raise GrantError("granted file is not accessible") from exc
    root_fd = _open_root(grant)
    try:
        return _read_in_dir(root_fd, parts)
    finally:
        os.close(root_fd)


class _Analysis:
    def __init__(self, grant: _Grant) -> None:
        self.grant = grant
        self.budget = _EntryBudget(MAX_TRAVERSAL_ENTRIES)
        self.entries: list[tuple[str, int]] = []
        self.seen_dirs: set[str] = set()
        self.skipped = 0
        self.scanned = 0
        self.elapsed = 0.0
        self.offline = False
        self.truncated = False

    def walk(self) -> None:
        if os.name == "nt":
            try:
                with windows.pinned_root(self.grant.root, self.grant.identity):
                    self._windows(self.grant.root, ())
            except OSError as exc:
                raise GrantError("granted folder is not accessible") from exc
        else:
            fd = _open_root(self.grant)
            try:
                self._posix(fd, ())
            finally:
                os.close(fd)

    def _names(self, directory: int | Path, limit: int | None = None) -> list[str]:
        started = time.perf_counter()
        try:
            return _dir_entries(directory, limit)
        finally:
            self.elapsed += time.perf_counter() - started

    def _entry_limit(self) -> int:
        """One entry past the budget, so a directory that exceeds it still reports truncation."""
        return self.budget.remaining + 1

    def _take(self) -> bool:
        try:
            self.budget.take()
        except GrantError:
            self.truncated = True
            return False
        self.scanned += 1
        return True

    def _file(self, path: str, size: int, offline: bool) -> None:
        if not _allowed_path(path, self.grant) or not 0 < size <= MAX_FILE_BYTES:
            self.skipped += 1
            return
        self.entries.append((path, size))
        self.offline |= offline

    def _posix(self, fd: int, prefix: tuple[str, ...]) -> None:
        self.seen_dirs.add("/".join(prefix))
        for name in self._names(fd, self._entry_limit()):
            if not self._take():
                return
            if not _valid_component(name):
                self.skipped += 1
                continue
            started = time.perf_counter()
            try:
                st = _entry_stat(fd, name)
            finally:
                self.elapsed += time.perf_counter() - started
            path = "/".join((*prefix, name))
            if stat.S_ISDIR(st.st_mode):
                self.seen_dirs.add(path)
                if len(prefix) < MAX_DEPTH and not is_prunable_directory(path, self.grant.exclude_patterns):
                    child = _open_dir_at(fd, name)
                    try:
                        self._posix(child, (*prefix, name))
                    finally:
                        os.close(child)
                    if self.truncated:
                        return
            elif stat.S_ISREG(st.st_mode) and not _is_link_like(st):
                self._file(path, st.st_size, is_dataless_or_offline_stat(st))
            else:
                self.skipped += 1

    def _windows(self, directory: Path, prefix: tuple[str, ...]) -> None:
        self.seen_dirs.add("/".join(prefix))
        for name in self._names(directory, self._entry_limit()):
            if not self._take():
                return
            if not _valid_component(name):
                self.skipped += 1
                continue
            path = "/".join((*prefix, name))
            try:
                with windows.pinned_child(directory, name) as node:
                    if node.directory:
                        self.seen_dirs.add(path)
                        if len(prefix) < MAX_DEPTH and not is_prunable_directory(path, self.grant.exclude_patterns):
                            self._windows(directory / name, (*prefix, name))
                            if self.truncated:
                                return
                    else:
                        self._file(path, node.size, bool(node.attributes & (0x1000 | 0x400000)))
            except OSError:
                self.skipped += 1


def _walk_subdir(dir_fd: int, name: str, prefix: tuple[str, ...], budget: _EntryBudget, exclude_patterns: Sequence[str] = ()) -> Iterator[tuple[str, str]]:
    child = _open_dir_at(dir_fd, name)
    try:
        yield from _walk_dir(child, (*prefix, name), budget, exclude_patterns)
    finally:
        os.close(child)


def _walk_dir(dir_fd: int, prefix: tuple[str, ...], budget: _EntryBudget, exclude_patterns: Sequence[str] = ()) -> Iterator[tuple[str, str]]:
    with os.scandir(dir_fd) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        budget.take()
        if not _valid_component(name):
            continue
        st = _entry_stat(dir_fd, name)
        if stat.S_ISDIR(st.st_mode):
            if len(prefix) < MAX_DEPTH and not is_prunable_directory("/".join((*prefix, name)), exclude_patterns):
                yield from _walk_subdir(dir_fd, name, prefix, budget, exclude_patterns)
        elif stat.S_ISREG(st.st_mode):
            fields = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, stat.S_IMODE(st.st_mode))
            signature = ":".join(map(str, fields)) if st.st_ino and None not in fields else ""
            yield "/".join((*prefix, name)), signature


def _walk_windows(directory: Path, prefix: tuple[str, ...], budget: _EntryBudget, exclude_patterns: Sequence[str] = ()) -> Iterator[tuple[str, str]]:
    with os.scandir(directory) as entries:
        for entry in entries:
            budget.take()
            name = entry.name
            if not _valid_component(name):
                continue
            with contextlib.ExitStack() as stack:
                try:
                    node = stack.enter_context(windows.pinned_child(directory, name))
                except OSError:
                    continue
                if node.directory:
                    if len(prefix) < MAX_DEPTH and not is_prunable_directory("/".join((*prefix, name)), exclude_patterns):
                        yield from _walk_windows(directory / name, (*prefix, name), budget, exclude_patterns)
                else:
                    # Pinned nodes lack change times and permission mode; never trust a partial signature.
                    yield "/".join((*prefix, name)), ""


def _walk_grant(grant: _Grant) -> Iterator[tuple[str, str]]:
    if os.name == "nt":
        try:
            with windows.pinned_root(grant.root, grant.identity):
                yield from _walk_windows(grant.root, (), _EntryBudget(MAX_TRAVERSAL_ENTRIES), grant.exclude_patterns)
        except OSError as exc:
            raise GrantError("granted folder is not accessible") from exc
        return
    root_fd = _open_root(grant)
    try:
        yield from _walk_dir(root_fd, (), _EntryBudget(MAX_TRAVERSAL_ENTRIES), grant.exclude_patterns)
    finally:
        os.close(root_fd)
