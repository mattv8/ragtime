"""Cold upgrades. The caller holds the private profile lock and quiesces all writers."""

import errno
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import ContextManager

import psutil

from ragtime.desktop_migrations import DesktopMigrationError

_JOURNAL = "upgrade.json"
_SETTINGS = ("connections.json", "folder-grants.json", "settings.json", "chat-scopes.json", "company.json", "paired_servers.json")
_INVALID = "Unrecognized desktop storage generation"
_MOUNTED_DATA = "Another disk is mounted at Ragtime's data folder. Disconnect it, then select Try again."


class MountedDataError(DesktopMigrationError):
    pass


class MissingJournalError(DesktopMigrationError):
    def __init__(self) -> None:
        super().__init__(
            "Ragtime found your saved data but can't tell which copy is current. Nothing was deleted. "
            "Put the missing upgrade.json file back and select Try again, or restore a Ragtime backup into an empty profile."
        )


def check_data_mount(profile: Path) -> None:
    if os.name != "posix" or sys.platform not in ("darwin", "linux"):
        return
    profile = profile.absolute()
    data = profile.parent
    try:
        try:
            data_info = data.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(data_info.st_mode) or getattr(data_info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            return
        parent_info = data.parent.stat()
        if data_info.st_dev != parent_info.st_dev:
            raise MountedDataError(_MOUNTED_DATA)
        try:
            profile_info = profile.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(profile_info.st_mode) or getattr(profile_info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            return
        if profile_info.st_dev != data_info.st_dev:
            raise MountedDataError(_MOUNTED_DATA)
    except OSError as error:
        raise MountedDataError(_MOUNTED_DATA) from error


def _inspect(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise DesktopMigrationError(_INVALID)
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        raise DesktopMigrationError(_INVALID)
    return info


def _directory(path: Path) -> str:
    info = _inspect(path)
    if not info or not stat.S_ISDIR(info.st_mode):
        raise DesktopMigrationError(_INVALID)
    return f"{info.st_dev}:{info.st_ino}"


def _check_version(path: Path) -> None:
    _directory(path)
    version = path / "PG_VERSION"
    info = _inspect(version)
    if not info or not stat.S_ISREG(info.st_mode) or info.st_size > 16 or version.read_bytes().strip() != b"18":
        raise DesktopMigrationError(_INVALID)


def _check_cluster(path: Path) -> None:
    _check_version(path)
    if _inspect(path / "postmaster.pid"):
        raise DesktopMigrationError("Desktop database is running or needs recovery")


def _check_stopped(path: Path) -> None:
    """Only PostgreSQL may reclaim a stale lock file during crash recovery."""
    pid_file = path / "postmaster.pid"
    info = _inspect(pid_file)
    if not info:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_size > 16384:
        raise DesktopMigrationError(_INVALID)
    lines = pid_file.read_bytes().splitlines()
    if len(lines) < 2 or not re.fullmatch(rb"[1-9][0-9]{0,9}", lines[0]):
        raise DesktopMigrationError(_INVALID)
    pid = int(lines[0])
    if pid > 2**31 - 1 or Path(os.fsdecode(lines[1])) != path.resolve(strict=True):
        raise DesktopMigrationError(_INVALID)
    try:
        if psutil.pid_exists(pid) is not False:
            raise DesktopMigrationError("Desktop database process is still running")
    except (psutil.Error, OSError) as error:
        raise DesktopMigrationError("Cannot verify desktop database process") from error
    current = _inspect(pid_file)
    if not current or not os.path.samestat(info, current) or info.st_mtime_ns != current.st_mtime_ns or info.st_size != current.st_size:
        raise DesktopMigrationError(_INVALID)


def _check_copy_source(path: Path) -> None:
    # A positively identified stopped cluster can still require WAL recovery.
    # The source and stale marker stay untouched; recovery runs in the copy.
    _check_version(path)
    _check_stopped(path)


def _check_legacy_source(path: Path) -> None:
    _check_copy_source(path)
    if not _inspect(path / "postmaster.pid"):
        return
    # Pre-journal installations have no recorded directory ID. A dead PID
    # alone is not evidence that an arbitrary directory is a PG cluster.
    _directory(path / "base")
    _directory(path / "pg_wal")
    _directory(path / "global")
    control = _inspect(path / "global/pg_control")
    if not control or not stat.S_ISREG(control.st_mode) or not control.st_size:
        raise DesktopMigrationError(_INVALID)


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _publish(path: Path, record: dict, *, guard: Callable[[], ContextManager[None]] = nullcontext, max_bytes: int | None = None) -> None:
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with stream:
            json.dump(record, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            if max_bytes is not None and os.fstat(stream.fileno()).st_size > max_bytes:
                raise DesktopMigrationError("Desktop recovery journal exceeds the supported size")
            os.fsync(stream.fileno())
        with guard():
            os.replace(stream.name, path)
            _sync_directory(path.parent)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _reset_prejournal_grants(profile: Path) -> None:
    path = profile / "folder-grants.json"
    try:
        try:
            original = path.lstat()
        except FileNotFoundError:
            original = None
        damaged = original is not None and (
            not stat.S_ISREG(original.st_mode) or bool(getattr(original, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
        )
        payload = None
        if original is not None and not damaged:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
            with os.fdopen(descriptor, "rb") as handle:
                if not os.path.samestat(original, os.fstat(handle.fileno())):
                    raise OSError("folder grant store changed while opening")
                raw = handle.read()
            try:
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict) or payload.get("version") != 1 or not isinstance(payload.get("grants"), list):
                    damaged = True
                elif not all(
                    isinstance(entry, dict)
                    and isinstance(entry.get("id"), str)
                    and isinstance(entry.get("root"), str)
                    and isinstance(entry.get("dev"), int)
                    and isinstance(entry.get("ino"), int)
                    for entry in payload["grants"]
                ):
                    damaged = True
            except (ValueError, RecursionError):
                damaged = True
        if damaged:
            destination = profile / f"folder-grants.damaged-{secrets.token_hex(16)}.json"
            if os.path.lexists(destination):
                raise OSError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
            os.rename(path, destination)
        elif payload is not None and os.name != "nt":
            for entry in payload["grants"]:
                entry["dev"] = 0
            _publish(path, payload)
        _sync_directory(profile)
    except OSError as error:
        raise DesktopMigrationError("Cannot read the saved folder list. Check access to Ragtime's data folder, then select Try again.") from error


def _valid_identity(value: str) -> bool:
    if not isinstance(value, str):
        return False
    device, separator, inode = value.partition(":")
    if not separator or len(device) > 20 or len(inode) > 39:
        return False
    if not re.fullmatch(r"(0|[1-9][0-9]*):(0|[1-9][0-9]*)", value):
        return False
    return int(device) < 2**64 and int(inode) < 2**128


def _mixed_labels(*identities: str) -> bool:
    return len({identity.partition(":")[0] for identity in identities if identity}) > 1


@dataclass(frozen=True)
class _Journal:
    # State is also the pointer: one atomic replacement commits both.
    profile_id: str
    state: str
    version: str
    old: str
    old_id: str
    candidate: str = ""
    candidate_id: str = ""
    old_version: str = ""
    old_schema: str = ""
    old_data: str = ""
    schema: str = ""
    manifest_digest: str = ""
    bootstrap: str = ""

    def cluster(self, profile: Path, name: str, identity: str) -> Path:
        return _cluster(profile, name, identity, exact=_mixed_labels(self.profile_id, self.old_id, self.candidate_id))

    def selected(self, profile: Path) -> Path:
        if self.state == "active":
            return self.cluster(profile, self.candidate, self.candidate_id)
        return self.cluster(profile, self.old, self.old_id)

    def selected_data(self, profile: Path) -> Path:
        # The original layout kept settings and files at the profile root
        # even when PostgreSQL was in a generation directory.
        if self.state == "active":
            return self.selected(profile).parent if self.manifest_digest else profile
        return self.selected(profile).parent if self.old_data else profile

    def selected_release(self) -> tuple[str, str]:
        if self.state in ("active", "initial"):
            return self.version, self.schema
        return self.old_version, self.old_schema


def _identity_matches(saved: str, current: str, device: str, *, exact: bool = False) -> bool:
    if not _valid_identity(saved):
        raise DesktopMigrationError(_INVALID)
    current_device, _, current_inode = current.partition(":")
    return saved == current if exact else current_device == device and saved.partition(":")[2] == current_inode


def _cluster(profile: Path, name: str, identity: str, *, exact: bool = False) -> Path:
    device = _directory(profile).partition(":")[0]
    root = profile
    if name:
        if not re.fullmatch("[0-9a-f]{32}", name):
            raise DesktopMigrationError(_INVALID)
        root = profile / "generations" / name
        if not exact and (_directory(root.parent).partition(":")[0] != device or _directory(root).partition(":")[0] != device):
            raise DesktopMigrationError(_INVALID)
        if exact:
            _directory(root.parent)
            _directory(root)
    cluster = root / "postgres"
    if not _identity_matches(identity, _directory(cluster), device, exact=exact):
        raise DesktopMigrationError(_INVALID)
    return cluster


def _load(profile: Path) -> _Journal | None:
    profile_id = _directory(profile)
    path = profile / _JOURNAL
    info = _inspect(path)
    if not info:
        try:
            (profile / "generations").lstat()
        except FileNotFoundError:
            return None
        raise MissingJournalError
    if not stat.S_ISREG(info.st_mode) or info.st_size > 16384:
        raise DesktopMigrationError(_INVALID)
    try:
        record = _Journal(**json.loads(path.read_bytes()))
    except (TypeError, ValueError) as error:
        raise DesktopMigrationError(_INVALID) from error
    if not all(isinstance(value, str) for value in asdict(record).values()) or not record.version:
        raise DesktopMigrationError(_INVALID)
    if not all(_valid_identity(value) for value in (record.profile_id, record.old_id)) or (record.candidate_id and not _valid_identity(record.candidate_id)):
        raise DesktopMigrationError(_INVALID)
    if record.old_data not in ("", record.old) or any(
        value and not re.fullmatch("[0-9a-f]{64}", value) for value in (record.schema, record.old_schema, record.manifest_digest)
    ):
        raise DesktopMigrationError(_INVALID)
    if record.state in ("initial", "initializing"):
        if record.old or record.candidate or record.candidate_id:
            raise DesktopMigrationError(_INVALID)
        if record.state == "initializing" and (not re.fullmatch("[0-9a-f]{32}", record.bootstrap) or not record.schema):
            raise DesktopMigrationError(_INVALID)
    elif record.state not in ("staged", "pending", "active", "abandoned") or not re.fullmatch("[0-9a-f]{32}", record.candidate):
        raise DesktopMigrationError(_INVALID)
    elif record.old == record.candidate or not record.candidate_id:
        raise DesktopMigrationError(_INVALID)
    if record.profile_id.partition(":")[2] != profile_id.partition(":")[2]:
        raise DesktopMigrationError("This Ragtime data was moved or restored outside Ragtime. Restore a Ragtime backup instead.")
    mixed_labels = _mixed_labels(record.profile_id, record.old_id, record.candidate_id)
    if mixed_labels and record.profile_id != profile_id:
        raise DesktopMigrationError(_INVALID)
    if record.state == "initializing" and _inspect(profile / "postgres") is None:
        if not _identity_matches(record.old_id, _directory(profile / f".bootstrap-{record.bootstrap}"), profile_id.partition(":")[0], exact=mixed_labels):
            raise DesktopMigrationError(_INVALID)
        return record
    record.cluster(profile, record.old, record.old_id)
    return record


def saved_device(profile: Path) -> int | None:
    check_data_mount(profile)
    record = _load(profile)
    return int(record.profile_id.partition(":")[0]) if record else None


def current_cluster(profile: Path) -> Path:
    check_data_mount(profile)
    profile = profile.absolute()
    record = _load(profile)
    path = record.selected(profile) if record else profile / "postgres"
    if record or _inspect(path):
        _check_cluster(path)
        _files(path)
    return path


def prepare_startup(profile: Path, version: str) -> Path:
    """Reconcile interrupted work under the exclusive shell lock, before starting PostgreSQL."""
    check_data_mount(profile)
    profile = profile.absolute()
    record = _load(profile)
    if record and record.state == "initializing":
        if record.version != version:
            raise DesktopMigrationError("Finish initializing with the original desktop build")
        if _inspect(profile / "postgres") is None:
            staged = profile / f".bootstrap-{record.bootstrap}"
            _check_cluster(staged)
            staged.rename(profile / "postgres")
            _sync_directory(profile)
    path = record.selected(profile) if record else profile / "postgres"
    if record or _inspect(path):
        _check_version(path)
        _check_stopped(path)
        _files(path)
    if record and record.state in ("pending", "staged"):
        candidate = record.cluster(profile, record.candidate, record.candidate_id)
        _check_stopped(candidate)
        _files(candidate)
        if record.state == "pending" or record.version != version:
            _publish(profile / _JOURNAL, asdict(replace(record, state="abandoned")))
    return path


def begin_first_install(profile: Path, token: str, version: str, schema: str) -> None:
    """Publish the identity of a completed initdb before its first startup."""
    check_data_mount(profile)
    if _load(profile) or _inspect(profile / "postgres") or not re.fullmatch("[0-9a-f]{32}", token):
        raise DesktopMigrationError(_INVALID)
    staged = profile / f".bootstrap-{token}"
    _check_cluster(staged)
    if _directory(profile).partition(":")[0] != _directory(staged).partition(":")[0]:
        raise DesktopMigrationError(_INVALID)
    intent = _Journal(_directory(profile), "initializing", version, "", _directory(staged), schema=schema, bootstrap=token)
    _reset_prejournal_grants(profile)
    _publish(profile / _JOURNAL, asdict(intent))
    prepare_startup(profile, version)


def initializing(profile: Path, schema: str) -> bool:
    check_data_mount(profile)
    record = _load(profile)
    if not record or record.state != "initializing":
        return False
    if record.schema != schema:
        raise DesktopMigrationError("Desktop bootstrap migration history changed")
    return True


def record_first_install(profile: Path, version: str, schema: str) -> None:
    check_data_mount(profile)
    record = _load(profile)
    if record and (record.state != "initializing" or record.version != version or record.schema != schema):
        raise DesktopMigrationError(_INVALID)
    profile_id = record.profile_id if record else _directory(profile)
    if _directory(profile).partition(":")[0] != _directory(profile / "postgres").partition(":")[0]:
        raise DesktopMigrationError(_INVALID)
    initial = _Journal(
        profile_id, "initial", version, "", f"{profile_id.partition(':')[0]}:{_directory(profile / 'postgres').partition(':')[2]}", schema=schema
    )
    if record is None:
        _reset_prejournal_grants(profile)
    _publish(profile / _JOURNAL, asdict(initial))


def _release(version: str) -> tuple[int, ...] | None:
    if re.fullmatch(r"\d{1,9}\.\d{1,9}\.\d{1,9}", version):
        return tuple(map(int, version.split(".")))
    return None


def _reject_downgrade(selected: str, version: str) -> None:
    previous, requested = _release(selected), _release(version)
    if previous and requested and requested < previous:
        raise DesktopMigrationError("Cannot downgrade active desktop data")


def requires_upgrade(profile: Path, version: str, schema: str) -> bool:
    """Decide before opening the old cluster, which would itself change its bytes."""
    check_data_mount(profile)
    record = _load(profile)
    if not record:
        return (profile / "postgres").exists()
    selected, fingerprint = record.selected_release()
    _reject_downgrade(selected, version)
    return (selected, fingerprint) != (version, schema)


def staged_upgrade(profile: Path, version: str) -> Path | None:
    """Claim a cold snapshot once, before either cluster has been opened."""
    check_data_mount(profile)
    profile = profile.absolute()
    record = _load(profile)
    if not record or record.state != "staged" or record.version != version:
        return None
    _reject_downgrade(record.old_version, version)
    source = record.selected(profile)
    candidate = record.cluster(profile, record.candidate, record.candidate_id)
    _check_copy_source(source)
    _check_cluster(candidate)
    copied = _files(candidate.parent)
    manifest = copied.pop("manifest.json", None)
    if not manifest:
        raise DesktopMigrationError(_INVALID)
    try:
        expected = json.loads(manifest.read_bytes())
    except ValueError as error:
        raise DesktopMigrationError(_INVALID) from error
    if expected != {key: _digest(path) for key, path in copied.items()}:
        raise DesktopMigrationError("Desktop backup verification failed")
    digest = _digest(manifest)
    if (record.manifest_digest and record.manifest_digest != digest) or expected != _snapshot(record.selected_data(profile), source):
        raise DesktopMigrationError("Desktop data changed after staging")
    _publish(profile / _JOURNAL, asdict(replace(record, state="pending", manifest_digest=digest)))
    return candidate


def can_reinstall_previous(profile_root: Path, version: str) -> bool:
    """Read-only eligibility evidence. Never flip a pointer after activation."""
    try:
        check_data_mount(profile_root)
        profile = profile_root.absolute()
        record = _load(profile)
        if not record or record.state not in ("staged", "pending", "abandoned") or record.version != version:
            return False
        previous, requested = _release(record.old_version), _release(version)
        if not previous or not requested or previous >= requested or not record.old_schema:
            return False
        source = record.selected(profile)
        candidate = record.cluster(profile, record.candidate, record.candidate_id)
        _check_cluster(source)
        _check_cluster(candidate)
        manifest = candidate.parent / "manifest.json"
        if not _inspect(manifest) or not record.manifest_digest or _digest(manifest) != record.manifest_digest:
            return False
        return json.loads(manifest.read_bytes()) == _snapshot(record.selected_data(profile), source)
    except (OSError, ValueError, TypeError, DesktopMigrationError):
        return False


def previous_cluster(profile: Path) -> Path | None:
    check_data_mount(profile)
    profile = profile.absolute()
    record = _load(profile)
    if not record or record.state in ("initial", "initializing"):
        return None
    path = record.cluster(profile, record.old, record.old_id)
    _check_cluster(path)
    _files(path)
    return path


def _check_copy_device(path: Path, device: int) -> None:
    info = _inspect(path)
    if not info or info.st_dev != device:
        raise DesktopMigrationError(_INVALID)
    if stat.S_ISDIR(info.st_mode):
        for child in path.iterdir():
            _check_copy_device(child, device)


def _files(root: Path) -> dict[str, Path]:
    files = {}
    for child in root.iterdir():
        info = _inspect(child)
        if not info:
            raise DesktopMigrationError(_INVALID)
        if stat.S_ISDIR(info.st_mode):
            files.update({f"{child.name}/{key}": path for key, path in _files(child).items()})
        else:
            files[child.name] = child
    return files


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_copy(destination: Path, manifest: dict[str, str]) -> None:
    copied = _files(destination)
    if copied.keys() != manifest.keys():
        raise DesktopMigrationError("Desktop backup file list changed")
    for key, path in copied.items():
        path.chmod(0o600)
        with path.open("rb+") as stream:
            os.fsync(stream.fileno())
        if _digest(path) != manifest[key]:
            raise DesktopMigrationError("Desktop backup verification failed")
    for directory, _, _ in os.walk(destination, topdown=False):
        _sync_directory(Path(directory))


def _source_files(profile: Path, source: Path) -> dict[str, Path]:
    trees = {"postgres": source}
    if _inspect(profile / "data"):
        _directory(profile / "data")
        trees["data"] = profile / "data"
    files = {f"{name}/{key}": path for name, root in trees.items() for key, path in _files(root).items()}
    files.pop("postgres/postmaster.pid", None)
    for name in _SETTINGS:
        info = _inspect(profile / name)
        if info:
            if not stat.S_ISREG(info.st_mode):
                raise DesktopMigrationError(_INVALID)
            files[name] = profile / name
    return files


def _snapshot(profile: Path, source: Path) -> dict[str, str]:
    return {name: _digest(path) for name, path in _source_files(profile, source).items()}


def _copy(profile: Path, source: Path, destination: Path) -> None:
    files = _source_files(profile, source)
    size = sum(max(path.stat().st_size, 4096) for path in files.values())
    if shutil.disk_usage(profile).free < size + max(size // 4, 64 * 1024 * 1024):
        raise DesktopMigrationError("Insufficient disk space for desktop upgrade")
    manifest = {key: _digest(path) for key, path in files.items()}
    destination.mkdir(mode=0o700)

    def omit_marker(directory: str, _names: list[str]) -> set[str]:
        return {"postmaster.pid"} if Path(directory) == source else set()

    shutil.copytree(source, destination / "postgres", symlinks=True, ignore=omit_marker)
    _check_copy_source(source)
    if _inspect(profile / "data"):
        shutil.copytree(profile / "data", destination / "data", symlinks=True)
    for name in _SETTINGS:
        if name in files:
            shutil.copy2(files[name], destination / name, follow_symlinks=False)
    _verify_copy(destination, manifest)
    _publish(destination / "manifest.json", manifest)
    _sync_directory(destination.parent)


def prepare_upgrade(profile: Path, version: str) -> Path:
    from ragtime.desktop_recovery import check_transfer_workspace

    check_data_mount(profile)
    profile = profile.absolute()
    record = _load(profile)
    if record and record.state in ("pending", "staged", "initializing"):
        raise DesktopMigrationError("A desktop upgrade is already pending")
    if not isinstance(version, str) or not version.strip() or len(version) > 256:
        raise DesktopMigrationError("Invalid desktop version")
    source = record.selected(profile) if record else profile / "postgres"
    profile_device = int(_directory(profile).partition(":")[0])
    source_device = int(_directory(source).partition(":")[0])
    data = record.selected_data(profile) if record else profile
    check_transfer_workspace(data)
    data_device = int(_directory(data).partition(":")[0])
    mixed = bool(record and _mixed_labels(record.profile_id, record.old_id, record.candidate_id))
    if not mixed and (source_device != profile_device or data_device != profile_device):
        raise DesktopMigrationError(_INVALID)
    _check_copy_device(source, source_device)
    if _inspect(data / "data"):
        _check_copy_device(data / "data", data_device)
    for name in _SETTINGS:
        path = data / name
        try:
            info = path.lstat()
            if info.st_dev != data_device:
                raise DesktopMigrationError(_INVALID)
            if (
                record is None
                and name == "folder-grants.json"
                and (not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            ):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise DesktopMigrationError(_INVALID)
            _check_copy_device(path, data_device)
        except FileNotFoundError:
            continue
        except OSError as error:
            if record is None and name == "folder-grants.json":
                raise DesktopMigrationError("Cannot read the saved folder list. Check access to Ragtime's data folder, then select Try again.") from error
            raise
    if record is None:
        _check_legacy_source(source)
    else:
        _check_copy_source(source)
    old = "" if source.parent == profile else source.parent.name
    previous_version, previous_schema = record.selected_release() if record else ("legacy", "")
    _reject_downgrade(previous_version, version)
    profile_id = record.profile_id if record else _directory(profile)
    label = profile_id.partition(":")[0]
    source_id = f"{label}:{_directory(source).partition(':')[2]}"
    if mixed and record:
        source_id = record.candidate_id if record.state == "active" else record.old_id
    initial = _Journal(profile_id, "initial", previous_version or "legacy", old, source_id)
    generations = profile / "generations"
    if _inspect(generations) and not mixed and int(_directory(generations).partition(":")[0]) != profile_device:
        raise DesktopMigrationError(_INVALID)
    if not record:
        _reset_prejournal_grants(profile)
        _publish(profile / _JOURNAL, asdict(initial))
    generations.mkdir(mode=0o700, exist_ok=True)
    if not mixed and int(_directory(generations).partition(":")[0]) != profile_device:
        raise DesktopMigrationError(_INVALID)
    destination = generations / secrets.token_hex(16)
    _copy(data, source, destination)
    candidate = destination / "postgres"
    _cluster(profile, destination.name, _directory(candidate), exact=mixed)
    _check_cluster(candidate)
    pending = replace(
        initial,
        state="pending",
        version=version,
        old_version=previous_version,
        old_schema=previous_schema,
        old_data=old if data != profile else "",
        candidate=destination.name,
        candidate_id=_directory(candidate) if mixed else f"{label}:{_directory(candidate).partition(':')[2]}",
        manifest_digest=_digest(destination / "manifest.json"),
    )
    _publish(profile / _JOURNAL, asdict(pending))
    return candidate


def _pending(profile: Path, candidate: Path) -> _Journal:
    record = _load(profile)
    if not record or record.state != "pending" or candidate != record.cluster(profile, record.candidate, record.candidate_id):
        raise DesktopMigrationError("Not the pending desktop upgrade")
    return record


def pending_source(profile: Path, candidate: Path) -> tuple[Path, bool]:
    check_data_mount(profile)
    record = _pending(profile, candidate)
    return record.selected_data(profile), not record.old_schema


def activate_upgrade(profile: Path, candidate: Path) -> None:
    """Commit only after the caller migrates, checks and stops the candidate."""
    check_data_mount(profile)
    profile = profile.absolute()
    record = _pending(profile, candidate)
    _check_cluster(record.selected(profile))
    _check_cluster(candidate)
    _files(candidate)
    _publish(profile / _JOURNAL, asdict(replace(record, state="active")))


def activate_running_upgrade(profile: Path, candidate: Path, pid: int, schema: str, *, guard: Callable[[], ContextManager[None]] = nullcontext) -> None:
    """Commit this boot's verified candidate while its own postmaster is running."""
    check_data_mount(profile)
    record = _pending(profile, candidate)
    _check_copy_source(record.selected(profile))
    _check_version(candidate)
    pid_file = candidate / "postmaster.pid"
    info = _inspect(pid_file)
    if not info or not stat.S_ISREG(info.st_mode) or info.st_size > 16384:
        raise DesktopMigrationError(_INVALID)
    lines = pid_file.read_bytes().splitlines()
    if len(lines) < 8 or lines[0] != str(pid).encode() or Path(os.fsdecode(lines[1])) != candidate.resolve() or lines[7].strip() != b"ready":
        raise DesktopMigrationError("Cannot confirm desktop postmaster identity")
    _publish(profile / _JOURNAL, asdict(replace(record, state="active", schema=schema)), guard=guard)


def abandon_upgrade(profile: Path, candidate: Path) -> None:
    check_data_mount(profile)
    profile = profile.absolute()
    record = _pending(profile, candidate)
    _publish(profile / _JOURNAL, asdict(replace(record, state="abandoned")))


def finish_unactivated(profile: Path, candidate: Path) -> None:
    check_data_mount(profile)
    # An fsync error after replacing the journal does not prove that the
    # pointer failed to flip. Re-read it before any compensating action.
    record = _load(profile)
    if record and record.state == "pending":
        abandon_upgrade(profile, candidate)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not re.fullmatch(r"\d+\.\d+\.\d+", sys.argv[1]):
        raise SystemExit(2)
    root = Path.cwd()
    # The shell still holds the profile lock and has already reaped the
    # postmaster. Preserve this verified cold copy until the new build boots.
    backup = prepare_upgrade(root, sys.argv[1])
    _publish(root / _JOURNAL, asdict(replace(_pending(root, backup), state="staged")))
