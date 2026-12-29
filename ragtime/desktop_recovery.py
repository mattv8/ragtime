"""Recover desktop file publications using a receipt in the same SQL transaction."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import secrets
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ragtime.desktop_generations import _digest, _directory, _files, _identity_matches, _inspect, _mixed_labels, _publish, _sync_directory, _valid_identity
from ragtime.desktop_migrations import DesktopMigrationError

if TYPE_CHECKING:
    import psycopg

_JOURNAL = ".transfer-journal.json"
_JOURNAL_LIMIT = 16 * 1024 * 1024
_ATTACHMENTS = Path("data/_tmp/chat_attachments")
_CONNECTIONS = "connections.json"
_IDENTIFIER = re.compile(r"[0-9a-f]{32}")
_INVALID = "Cannot verify the interrupted desktop transfer"
_LOCK = "SELECT pg_advisory_xact_lock(81737206106950)"


class TransferRecoveryError(RuntimeError):
    """The service must restart before accepting further work."""


@dataclass(frozen=True)
class _Journal:
    token: str
    profile: str
    workspace: str
    items: dict[str, str] = field(default_factory=dict)


def _write(profile: Path, journal: _Journal) -> None:
    _publish(profile / _JOURNAL, asdict(journal), max_bytes=_JOURNAL_LIMIT)


def _destination(profile: Path, name: str) -> Path:
    if name == _CONNECTIONS:
        return profile / name
    if not _IDENTIFIER.fullmatch(name):
        raise DesktopMigrationError(_INVALID)
    directory = profile
    for component in _ATTACHMENTS.parts:
        directory /= component
        if _inspect(directory):
            _directory(directory)
    return directory / name


def _ensure_attachment_directory(profile: Path) -> None:
    directory = profile
    for component in _ATTACHMENTS.parts:
        directory /= component
        if _inspect(directory) is None:
            directory.mkdir(mode=0o700)
            _sync_directory(directory.parent)
        _directory(directory)


class _UnsupportedPublication(Exception):
    pass


@dataclass(frozen=True)
class _Snapshot:
    device: int
    inode: int
    directory: bool
    files: dict[str, tuple[int, int, str]]


def _snapshot(path: Path, device: int | None = None) -> _Snapshot:
    info = _inspect(path)
    if not info:
        raise DesktopMigrationError(_INVALID)
    device = info.st_dev if device is None else device
    if info.st_dev != device:
        raise _UnsupportedPublication
    directory = stat.S_ISDIR(info.st_mode)
    files: dict[str, tuple[int, int, str]] = {}
    if directory:
        for child in path.iterdir():
            child_info = child.lstat()
            if (
                child_info.st_dev != device
                or not stat.S_ISREG(child_info.st_mode)
                or getattr(child_info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise _UnsupportedPublication
            files[child.name] = (child_info.st_dev, child_info.st_ino, _digest(child))
    else:
        files[""] = (info.st_dev, info.st_ino, _digest(path))
    return _Snapshot(info.st_dev, info.st_ino, directory, files)


def _snapshot_stamp(snapshot: _Snapshot, label: str | None = None) -> str:
    root_device = str(snapshot.device) if label is None else label
    digest = hashlib.sha256(f"{root_device}:{snapshot.inode}".encode())
    for name, (device, inode, content) in sorted(snapshot.files.items()):
        file_device = str(device) if label is None else label
        digest.update(f"{name}:{file_device}:{inode}:{content}".encode())
    return digest.hexdigest()


def _stamp(path: Path) -> str:
    return _snapshot_stamp(_snapshot(path))


def _load(profile: Path) -> _Journal | None:
    path = profile / _JOURNAL
    info = _inspect(path)
    if not info:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size > _JOURNAL_LIMIT:
        raise DesktopMigrationError(_INVALID)
    try:
        journal = _Journal(**json.loads(path.read_bytes()))
        current = _directory(profile)
        device = current.partition(":")[0]
        if not _valid_identity(journal.profile) or not _valid_identity(journal.workspace):
            raise DesktopMigrationError(_INVALID)
        exact = _mixed_labels(journal.profile, journal.workspace)
        if (
            not _IDENTIFIER.fullmatch(journal.token)
            or not _identity_matches(journal.profile, current, device, exact=exact)
            or not isinstance(journal.items, dict)
        ):
            raise DesktopMigrationError(_INVALID)
        for name, digest in journal.items.items():
            if (name != _CONNECTIONS and not _IDENTIFIER.fullmatch(name)) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise DesktopMigrationError(_INVALID)
        work = profile / f".transfer-{journal.token}"
        if _inspect(work) and not _identity_matches(journal.workspace, _directory(work), device, exact=exact):
            raise DesktopMigrationError(_INVALID)
    except (ValueError, TypeError) as exc:
        raise DesktopMigrationError(_INVALID) from exc
    return journal


def _owned(profile: Path, journal: _Journal) -> Iterator[tuple[Path, _Snapshot]]:
    device = int(_directory(profile).partition(":")[0])
    label = None if _mixed_labels(journal.profile, journal.workspace) else journal.profile.partition(":")[0]
    for name, expected in journal.items.items():
        path = _destination(profile, name)
        try:
            if _inspect(path):
                snapshot = _snapshot(path, device)
                if _snapshot_stamp(snapshot, label) == expected:
                    yield path, snapshot
        except _UnsupportedPublication:
            continue


def carry_interrupted_transfer(source: Path, candidate: Path) -> None:
    """A cold copy has new file IDs. Carry only still-owned publications, never decrypted staging files."""
    journal = check_transfer_workspace(source)
    if not journal:
        return
    items = journal.items.copy()
    for path, snapshot in _owned(source, journal):
        destination = _destination(candidate, path.name)
        try:
            copied = _snapshot(destination, int(_directory(candidate).partition(":")[0]))
        except _UnsupportedPublication:
            raise DesktopMigrationError(_INVALID) from None
        if snapshot.directory != copied.directory or {name: value[2] for name, value in snapshot.files.items()} != {
            name: value[2] for name, value in copied.files.items()
        }:
            raise DesktopMigrationError(_INVALID)
        items[path.name] = _snapshot_stamp(copied)
    work = candidate / f".transfer-{journal.token}"
    work.mkdir(mode=0o700)
    _write(candidate, _Journal(journal.token, _directory(candidate), _directory(work), items))


def _data_root(work: Path) -> Path:
    profile = work.parent
    if profile.parent.name == "generations" and _IDENTIFIER.fullmatch(profile.name):
        profile = profile.parent.parent
    return profile.parent


def _check_mounts(work: Path) -> None:
    if sys.platform != "linux":
        return
    work = work.parent.resolve(strict=True) / work.name
    data = _data_root(work)
    lines = Path("/proc/self/mountinfo").read_bytes().splitlines()
    if not lines:
        raise DesktopMigrationError(_INVALID)
    for line in lines:
        fields = line.split()
        if len(fields) < 10 or b"-" not in fields[6:]:
            raise DesktopMigrationError(_INVALID)
        raw = re.sub(rb"\\([0-7]{3})", lambda match: bytes([int(match[1], 8)]), fields[4])
        mount = Path(os.fsdecode(raw))
        if mount.is_relative_to(work) or (mount.is_relative_to(data) and work.is_relative_to(mount)):
            raise DesktopMigrationError(_INVALID)


def _transfer_directory(profile: Path, journal: _Journal) -> Path | None:
    """Read-only preflight. Older releases removed the workspace before the journal."""
    work = profile / f".transfer-{journal.token}"
    kept = profile / f"retained-transfer-{journal.token}"
    try:
        active = _inspect(work)
        retained = _inspect(kept)
        mixed = _mixed_labels(journal.profile, journal.workspace)
        if not active and not retained:
            if mixed:
                raise DesktopMigrationError(_INVALID)
            _check_mounts(work)
            return None
        if active and retained:
            raise DesktopMigrationError(_INVALID)
        directory = work if active else kept
        device = _directory(profile).partition(":")[0]
        current = _directory(directory)
        if not _identity_matches(journal.workspace, current, device, exact=mixed):
            raise DesktopMigrationError(_INVALID)
        if current.partition(":")[0] != device or (os.name == "posix" and directory.lstat().st_mode & 0o077):
            raise DesktopMigrationError(_INVALID)
        _check_mounts(directory)
        return directory
    except (OSError, DesktopMigrationError, ValueError) as error:
        raise DesktopMigrationError(_INVALID) from error


def _workspace(profile: Path, journal: _Journal) -> dict[Path, tuple[int, int, int]]:
    """Inventory only the current run's staging files for immediate cleanup."""
    work = _transfer_directory(profile, journal)
    if work is None or work != profile / f".transfer-{journal.token}":
        raise DesktopMigrationError(_INVALID)
    identities: dict[Path, tuple[int, int, int]] = {}
    workspace_device = profile.lstat().st_dev
    try:

        def visit(path: Path) -> None:
            info = _inspect(path)
            if info is None or info.st_dev != workspace_device:
                raise DesktopMigrationError(_INVALID)
            if path.parent == work:
                name = path.name
                if name in (_CONNECTIONS, "database.dump"):
                    if not stat.S_ISREG(info.st_mode):
                        raise DesktopMigrationError(_INVALID)
                elif not stat.S_ISDIR(info.st_mode) or (name not in ("data", "restore") and not _IDENTIFIER.fullmatch(name)):
                    raise DesktopMigrationError(_INVALID)
            identities[path.relative_to(work)] = (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode))
            if stat.S_ISDIR(info.st_mode):
                for child in path.iterdir():
                    visit(child)

        visit(work)
        return identities
    except (OSError, DesktopMigrationError, ValueError) as error:
        raise DesktopMigrationError(_INVALID) from error


def check_transfer_workspace(profile: Path) -> _Journal | None:
    journal = _load(profile)
    if journal:
        _transfer_directory(profile, journal)
    return journal


def _same_entry(info: os.stat_result, identity: tuple[int, int, int]) -> bool:
    return (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)) == identity


def _remove_workspace_posix(work: Path, identities: dict[Path, tuple[int, int, int]]) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(work.parent, flags)

    def remove(parent_fd: int, name: str, relative: Path) -> None:
        fd = os.open(name, flags, dir_fd=parent_fd)
        try:
            if not _same_entry(os.fstat(fd), identities[relative]):
                raise DesktopMigrationError(_INVALID)
            for child in os.listdir(fd):
                key = relative / child
                identity = identities.get(key)
                if identity is None or not _same_entry(os.stat(child, dir_fd=fd, follow_symlinks=False), identity):
                    raise DesktopMigrationError(_INVALID)
                if stat.S_ISDIR(identity[2]):
                    remove(fd, child, key)
                else:
                    os.unlink(child, dir_fd=fd)
        finally:
            os.close(fd)
        if not _same_entry(os.stat(name, dir_fd=parent_fd, follow_symlinks=False), identities[relative]):
            raise DesktopMigrationError(_INVALID)
        if relative != Path("."):
            os.rmdir(name, dir_fd=parent_fd)

    try:
        remove(parent, work.name, Path("."))
    finally:
        os.close(parent)


def _remove_workspace_windows(work: Path, identities: dict[Path, tuple[int, int, int]]) -> None:
    def remove(path: Path) -> None:
        relative = path.relative_to(work)
        info = _inspect(path)
        if info is None or relative not in identities or not _same_entry(info, identities[relative]):
            raise DesktopMigrationError(_INVALID)
        if stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                remove(child)
            if path != work:
                path.rmdir()
        else:
            path.unlink()

    remove(work)


def _discard(profile: Path, journal: _Journal) -> None:
    """Same-run cleanup only. Never unlink a path in the live profile."""
    work = profile / f".transfer-{journal.token}"
    identities = _workspace(profile, journal)
    try:
        path = profile / _JOURNAL
        original = path.lstat()
        if _load(profile) != journal:
            raise DesktopMigrationError(_INVALID)
        _check_mounts(work)
        if os.name == "nt":
            _remove_workspace_windows(work, identities)
        else:
            _remove_workspace_posix(work, identities)
        retired = work / f"journal-{secrets.token_hex(16)}.json"
        _move_new(path, retired)
        if not os.path.samestat(original, retired.lstat()):
            _move_exclusive(retired, path)
            raise DesktopMigrationError(_INVALID)
        retired.unlink()
        work.rmdir()
        _sync_directory(profile)
    except (OSError, KeyError) as error:
        raise DesktopMigrationError(_INVALID) from error


def _check_publications(profile: Path, journal: _Journal, encryption_key: str | None) -> None:
    """Require every published object without replacing a later valid store."""
    for name in journal.items:
        destination = _destination(profile, name)
        info = _inspect(destination)
        if info is None:
            raise DesktopMigrationError("Committed desktop transfer is missing a file")
        if name == _CONNECTIONS:
            if not stat.S_ISREG(info.st_mode):
                raise DesktopMigrationError(_INVALID)
            from ragtime.desktop_connection_schema import validate_connection_store

            try:
                validate_connection_store(destination, encryption_key)
            except (ValueError, OSError):
                raise DesktopMigrationError("Cannot verify the restored connection store") from None
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise DesktopMigrationError(_INVALID)
        metadata = destination / "metadata.json"
        details = _inspect(metadata)
        if not details or not stat.S_ISREG(details.st_mode):
            raise DesktopMigrationError(_INVALID)
        try:
            attachment = json.loads(metadata.read_bytes())
            stored = attachment["stored_name"]
            if attachment["attachment_id"] != name or not re.fullmatch(r"source\.[a-z0-9]+", stored):
                raise DesktopMigrationError(_INVALID)
            source = _inspect(destination / stored)
            if not source or not stat.S_ISREG(source.st_mode) or source.st_size != attachment["size_bytes"]:
                raise DesktopMigrationError(_INVALID)
        except (ValueError, TypeError, KeyError) as error:
            raise DesktopMigrationError(_INVALID) from error


def _move_new(source: Path, target: Path) -> None:
    """Move to a name only Ragtime uses. Works on every file system, unlike _move_exclusive."""
    if os.path.lexists(target):
        raise FileExistsError(target)
    source.rename(target)


def _move_exclusive(source: Path, target: Path) -> None:
    """Return an entry to live data, where another program may have created the name. Not supported everywhere."""
    if os.name == "nt":
        source.rename(target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        result = libc.renamex_np(os.fsencode(source), os.fsencode(target), 4)  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise DesktopMigrationError(_INVALID)
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _withdraw(profile: Path, journal: _Journal) -> None:
    work = profile / f".transfer-{journal.token}"
    device = int(_directory(profile).partition(":")[0])
    label = None if _mixed_labels(journal.profile, journal.workspace) else journal.profile.partition(":")[0]

    for name, expected in journal.items.items():
        held = work / f"quarantine-{name}"
        if _inspect(held):
            # A crash may have interrupted the move before its identity check.
            try:
                if _snapshot_stamp(_snapshot(held, device), label) != expected:
                    raise DesktopMigrationError(_INVALID)
            except _UnsupportedPublication as error:
                raise DesktopMigrationError(_INVALID) from error
    for path, checked in _owned(profile, journal):
        held = work / f"quarantine-{path.name}"
        _move_new(path, held)
        _sync_directory(work)
        _sync_directory(path.parent)
        try:
            if _snapshot(held, device) != checked:
                raise DesktopMigrationError(_INVALID)
        except (_UnsupportedPublication, DesktopMigrationError, OSError) as error:
            try:
                _move_exclusive(held, path)
                _sync_directory(path.parent)
                _sync_directory(work)
            except OSError:
                # Keep the unverified entry and journal for manual recovery.
                pass
            raise DesktopMigrationError(_INVALID) from error


def _kept_message(committed: bool) -> str:
    outcome = (
        "Ragtime completed the restore or import and kept only its leftover files here."
        if committed
        else "Ragtime stopped an unfinished backup, restore or import and kept its files here."
    )
    return f"{outcome} They can include copies of your chats. When you no longer need them, you can delete this folder."


def _write_private(path: Path, content: bytes) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600), "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _record_recovery(kept: Path, message: str) -> None:
    logs = _data_root(kept) / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    _directory(logs)
    record = {"time": datetime.now(timezone.utc).isoformat(), "folder": str(kept), "message": message}
    _publish(logs / "last-transfer-recovery.json", record, max_bytes=8192)


def _rebuild_workspace(profile: Path, journal: _Journal) -> _Journal:
    # Until the folder is renamed, a restart sees the same recoverable missing pair.
    temporary = profile / f".recovery-{secrets.token_hex(16)}"
    temporary.mkdir(mode=0o700)
    label = journal.profile.partition(":")[0]
    updated = replace(journal, workspace=f"{label}:{temporary.lstat().st_ino}")
    _write_private(temporary / "previous-journal.json", (profile / _JOURNAL).read_bytes())
    _sync_directory(temporary)
    _write(profile, updated)
    _move_new(temporary, profile / f".transfer-{journal.token}")
    _sync_directory(profile)
    return updated


def _retain(profile: Path, journal: _Journal, committed: bool) -> None:
    kept = profile / f"retained-transfer-{journal.token}"
    directory = _transfer_directory(profile, journal)
    try:
        if directory is None:
            journal = _rebuild_workspace(profile, journal)
            directory = _transfer_directory(profile, journal)
            if directory is None:
                raise DesktopMigrationError(_INVALID)
        if directory != kept:
            if not committed:
                _withdraw(profile, journal)
            _move_new(directory, kept)
            _sync_directory(profile)
        if _transfer_directory(profile, journal) != kept:
            raise DesktopMigrationError(_INVALID)
        message = _kept_message(committed)
        # Before the journal moves, so a crash cannot leave the folder unexplained.
        with suppress(OSError):
            _write_private(kept / "README.txt", f"{message}\n".encode())
        # Replayed journal entries must not replace an earlier retained journal.
        _move_new(profile / _JOURNAL, kept / f"journal-{secrets.token_hex(16)}.json")
        _sync_directory(kept)
        _sync_directory(profile)
    except OSError as error:
        raise DesktopMigrationError(_INVALID) from error
    with suppress(OSError, DesktopMigrationError):
        _record_recovery(kept, message)


def recover_transfer(profile: Path, url: str, *, encryption_key: str | None = None) -> bool:
    """Return True only for a committed transfer. Never replay SQL or replace a later file."""
    return _finish(profile, url, encryption_key, None)


def _finish(profile: Path, url: str, encryption_key: str | None, current: Publication | None) -> bool:
    journal = check_transfer_workspace(profile)
    if journal is None:
        return False
    import psycopg  # inline-import: keep

    with psycopg.connect(url) as db:
        # A lost COMMIT acknowledgement can race a still-finishing backend.
        # The next statement's READ COMMITTED snapshot sees its final result.
        db.execute(_LOCK)
        receipt = db.execute("SELECT finalized FROM desktop_transfer_commits WHERE id=%s", (journal.token,)).fetchone()
        if receipt is not None and not receipt[0]:
            _check_publications(profile, journal, encryption_key)
            db.execute("UPDATE desktop_transfer_commits SET finalized=true WHERE id=%s", (journal.token,))
    # Keep one finalized receipt until the next transaction. A replayed
    # directory entry must never undo a later user deletion or replacement.
    if (
        current
        and current._journal.workspace == journal.workspace
        and current._journal.token == journal.token
        and (receipt is not None or not current.published)
    ):
        _discard(profile, journal)
    else:
        _retain(profile, journal, receipt is not None)
    return receipt is not None


class Publication:
    def __init__(self, profile: Path) -> None:
        self.profile = profile
        token = secrets.token_hex(16)
        self.work = profile / f".transfer-{token}"
        self.work.mkdir(mode=0o700)
        self.published = False
        self._journal = _Journal(token, _directory(profile), _directory(self.work))
        self._entries: list[tuple[Path, Path, Callable[[Path, Path], object]]] = []
        _write(profile, self._journal)

    def add(self, path: Path, name: str, publish: Callable[[Path, Path], object]) -> None:
        destination = _destination(self.profile, name)
        if not path.is_relative_to(self.work) or _inspect(destination) or name in self._journal.items:
            raise ValueError("Conflicting transfer file")
        if name != _CONNECTIONS:
            _ensure_attachment_directory(self.profile)
        if path.is_dir():
            for file in _files(path).values():
                with file.open("rb+") as stream:
                    os.fsync(stream.fileno())
            _sync_directory(path)
        self._journal.items[name] = _stamp(path)
        self._entries.append((path, destination, publish))

    def publish(self, db: psycopg.Connection[Any]) -> None:
        _write(self.profile, self._journal)
        db.execute(_LOCK)
        db.execute("DELETE FROM desktop_transfer_commits")
        db.execute("INSERT INTO desktop_transfer_commits(id) VALUES (%s)", (self._journal.token,))
        for staged, destination, publish in self._entries:
            if _inspect(destination):
                raise ValueError("Conflicting transfer file")
            try:
                publish(staged, destination)
            except BaseException:
                # A publisher can fail after creating the destination.
                self.published = self.published or os.path.lexists(destination)
                raise
            self.published = True
            _sync_directory(destination.parent)
            _sync_directory(staged.parent)


@contextmanager
def publication(profile: Path, url: str, *, encryption_key: str | None = None) -> Iterator[Publication]:
    if _load(profile):
        raise TransferRecoveryError("An earlier transfer requires recovery")
    transfer = Publication(profile)
    try:
        yield transfer
    except BaseException:
        try:
            committed = _finish(profile, url, encryption_key, None if transfer.published else transfer)
        except Exception:
            raise TransferRecoveryError("The desktop transfer requires recovery") from None
        if committed:
            raise TransferRecoveryError("The desktop transfer committed before interruption") from None
        raise
    else:
        try:
            _finish(profile, url, encryption_key, transfer)
        except Exception:
            raise TransferRecoveryError("The desktop transfer requires recovery") from None
