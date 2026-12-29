"""Portable encrypted backups of a prepared, quiescent desktop profile."""

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import IO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from ragtime.desktop_generations import _sync_directory

_MAGIC = b"RAGBAK01"
_SALT = 16
_TAG = 16
_CHUNK = 1024 * 1024
_MANIFEST_LIMIT = 8 * _CHUNK
_DUMP = "database.dump"
_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", re.IGNORECASE)


class BackupError(RuntimeError):
    """A backup could not be safely created or restored."""


def _require(condition: bool) -> None:
    if not condition:
        raise BackupError("Invalid desktop backup or input.")


def _read_exact(stream: IO[bytes], size: int) -> bytes:
    data = stream.read(size)
    _require(len(data) == size)
    return data


class _Frames:
    def __init__(self, stream: IO[bytes], header: bytes, password: str):
        _require(header.startswith(_MAGIC) and isinstance(password, str) and len(password) >= 12)
        kdf = Scrypt(salt=header[len(_MAGIC) :], length=32, n=2**15, r=8, p=1)
        self.cipher = AESGCM(kdf.derive(password.encode()))
        self.stream = stream
        self.header = header
        self.ordinal = 0

    def _nonce(self) -> bytes:
        nonce = self.ordinal.to_bytes(12, "big")
        self.ordinal += 1
        return nonce

    def write(self, data: bytes) -> None:
        nonce = self._nonce()
        encrypted = self.cipher.encrypt(nonce, data, self.header + nonce)
        self.stream.write(len(encrypted).to_bytes(4, "big"))
        self.stream.write(encrypted)

    def read(self, limit: int) -> bytes:
        size = int.from_bytes(_read_exact(self.stream, 4), "big")
        _require(_TAG < size <= limit + _TAG)
        nonce = self._nonce()
        return self.cipher.decrypt(nonce, _read_exact(self.stream, size), self.header + nonce)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _check_component(name: str) -> None:
    _require(bool(name) and not name.endswith((" ", ".")))
    _require(not re.search(r'[\x00-\x1f<>:"/\\|?*]', name))
    _require(not _DEVICE.fullmatch(name.partition(".")[0].rstrip(" ")))


def _validate_manifest(manifest: dict) -> None:
    _require(isinstance(manifest, dict) and manifest.keys() == {"version", "encryption_key", "files"})
    _require(type(manifest["version"]) is int and manifest["version"] == 1)
    _require(isinstance(manifest["encryption_key"], str) and bool(manifest["encryption_key"]))
    _require(isinstance(manifest["files"], list))
    directories: dict[tuple[int, str], tuple[str, int]] = {}
    files: set[tuple[int, str]] = set()
    for entry in manifest["files"]:
        _require(isinstance(entry, dict) and entry.keys() == {"path", "size", "sha256"})
        _require(type(entry["size"]) is int and 0 <= entry["size"] < 2**63)
        _require(isinstance(entry["sha256"], str) and bool(re.fullmatch("[0-9a-f]{64}", entry["sha256"])))
        name = entry["path"]
        _require(isinstance(name, str) and (name == _DUMP or name.startswith("data/")))
        _require(name.count("/") < 256)
        parent = 0
        parts = name.split("/")
        for index, part in enumerate(parts):
            _check_component(part)
            alias = (parent, unicodedata.normalize("NFC", part.casefold()))
            _require(alias not in files)
            if index == len(parts) - 1:
                _require(alias not in directories)
                files.add(alias)
            else:
                spelling, parent = directories.setdefault(alias, (part, len(directories) + 1))
                _require(spelling == part)
    _require((0, _DUMP) in files)


def _checked_stat(path: Path) -> os.stat_result:
    info = path.lstat()
    _require(not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    _require(stat.S_ISDIR(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1))
    return info


def _open_source(path: Path) -> IO[bytes]:
    info = _checked_stat(path)
    _require(stat.S_ISREG(info.st_mode))
    stream = path.open("rb")
    if not os.path.samestat(info, os.fstat(stream.fileno())):
        stream.close()
        raise BackupError("Backup source changed.")
    return stream


def _files(root: Path, directory: Path) -> Iterator[Path]:
    _require(stat.S_ISDIR(_checked_stat(directory).st_mode))
    for child in directory.iterdir():
        _check_component(child.name)
        if stat.S_ISDIR(_checked_stat(child).st_mode):
            _require(directory != root or child.name == "data")
            yield from _files(root, child)
        else:
            _require(directory != root or child.name == _DUMP)
            yield child


def _manifest(source: Path, key: str) -> dict:
    entries = []
    budget = _MANIFEST_LIMIT
    for path in _files(source, source):
        digest = hashlib.sha256()
        with _open_source(path) as stream:
            while chunk := stream.read(_CHUNK):
                digest.update(chunk)
            entry = {"path": path.relative_to(source).as_posix(), "size": stream.tell(), "sha256": digest.hexdigest()}
        budget -= len(_canonical(entry))
        _require(budget >= 0)
        entries.append(entry)
    entries.sort(key=lambda entry: str(entry["path"]))
    manifest = {"version": 1, "encryption_key": key, "files": entries}
    _validate_manifest(manifest)
    return manifest


def _write_archive(stream: IO[bytes], source: Path, manifest: dict, password: str) -> None:
    metadata = _canonical(manifest)
    _require(len(metadata) <= _MANIFEST_LIMIT)
    header = _MAGIC + os.urandom(_SALT)
    stream.write(header)
    frames = _Frames(stream, header, password)
    frames.write(metadata)
    for entry in manifest["files"]:
        digest = hashlib.sha256()
        with _open_source(source / entry["path"]) as file:
            remaining = entry["size"]
            while remaining:
                chunk = _read_exact(file, min(remaining, _CHUNK))
                digest.update(chunk)
                frames.write(chunk)
                remaining -= len(chunk)
            _require(not file.read(1) and digest.hexdigest() == entry["sha256"])
    frames.write(b"END")


def _links_unsupported(error: OSError) -> bool:
    """FAT and exFAT, the usual formats of USB sticks, have no hard links. Linux reports that as EPERM."""
    windows_code = getattr(error, "winerror", None)
    if windows_code is not None:
        return windows_code in (1, 50)  # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED
    return error.errno in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM)


def _digest(stream: IO[bytes]) -> bytes:
    digest = hashlib.sha256()
    while chunk := stream.read(_CHUNK):
        digest.update(chunk)
    return digest.digest()


def _copy_new_file(finished: Path, destination: Path) -> None:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    # Unbuffered: closing must never write leftovers into a file that was emptied after a failure.
    with finished.open("rb") as source, os.fdopen(os.open(destination, flags, 0o600), "r+b", 0) as target:
        try:
            while chunk := source.read(_CHUNK):
                rest = memoryview(chunk)
                while rest:
                    rest = rest[target.write(rest) :]
            os.fsync(target.fileno())
            source.seek(0)
            target.seek(0)
            if _digest(target) != _digest(source):
                raise OSError(errno.EIO, "The saved file differs")
        except BaseException:
            # The path may name another program's file by now, so only the open handle is safe to use.
            with suppress(OSError):
                os.ftruncate(target.fileno(), 0)
                os.fsync(target.fileno())
            raise


def publish_new_file(finished: Path, destination: Path) -> None:
    """Give a finished file its final name. Never replaces anything."""
    try:
        os.link(finished, destination)
    except OSError as error:
        if not _links_unsupported(error):
            raise
        _copy_new_file(finished, destination)


def export_backup(source: Path, destination: Path, password: str, key: str) -> None:
    """Publish a complete archive without replacing any existing destination."""
    try:
        manifest = _manifest(source, key)
        temporary = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
        try:
            with temporary:
                os.chmod(temporary.name, 0o600)
                _write_archive(temporary.file, source, manifest, password)
                temporary.flush()
                os.fsync(temporary.fileno())
            publish_new_file(Path(temporary.name), destination)
            _sync_directory(destination.parent)
        finally:
            os.unlink(temporary.name)
    except (OSError, ValueError, OverflowError, RecursionError, NotImplementedError):
        raise BackupError("Could not export desktop backup.") from None


def _restore_file(destination: Path, entry: dict, frames: _Frames) -> None:
    *parents, filename = entry["path"].split("/")
    directory = destination
    for component in parents:
        directory /= component
        directory.mkdir(mode=0o700, exist_ok=True)
        _require(stat.S_ISDIR(_checked_stat(directory).st_mode))
    digest = hashlib.sha256()
    with open(directory / filename, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
        remaining = entry["size"]
        while remaining:
            expected = min(remaining, _CHUNK)
            chunk = frames.read(expected)
            _require(len(chunk) == expected)
            output.write(chunk)
            digest.update(chunk)
            remaining -= expected
    _require(digest.hexdigest() == entry["sha256"])


def import_backup(source: Path, destination: Path, password: str) -> str:
    """Restore only to a fresh private directory and return the profile key in memory."""
    try:
        with _open_source(source) as stream:
            frames = _Frames(stream, _read_exact(stream, len(_MAGIC) + _SALT), password)
            metadata = frames.read(_MANIFEST_LIMIT)
            manifest = json.loads(metadata.decode())
            _validate_manifest(manifest)
            _require(metadata == _canonical(manifest))
            destination.mkdir(mode=0o700)
            try:
                for entry in manifest["files"]:
                    _restore_file(destination, entry, frames)
                _require(frames.read(3) == b"END" and not stream.read(1))
                return manifest["encryption_key"]
            except BaseException:
                shutil.rmtree(destination)
                raise
    except (OSError, ValueError, InvalidTag, OverflowError, RecursionError):
        raise BackupError("Could not restore desktop backup.") from None
