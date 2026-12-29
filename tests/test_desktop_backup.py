import errno
import hashlib
import json
import os
import stat
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from ragtime import desktop_backup as backup
from ragtime import desktop_history as history
from ragtime.desktop_backup import BackupError, export_backup, import_backup

PASSWORD = "test-only-12"
KEY = "synthetic-profile-key"


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    root = tmp_path / "profile"
    (root / "data" / "nested").mkdir(parents=True)
    (root / "database.dump").write_bytes(b"synthetic database")
    (root / "data" / "nested" / "empty").touch()
    return root


def test_roundtrip_encrypted_multiframe_profile(profile, tmp_path):
    content = b"synthetic attachment" * 110000
    (profile / "data" / "résumé").write_bytes(content)
    archive = tmp_path / "backup"
    second = tmp_path / "second"
    export_backup(profile, archive, PASSWORD, KEY)
    export_backup(profile, second, PASSWORD, KEY)
    raw = archive.read_bytes()
    assert raw[:8] == b"RAGBAK01"
    assert raw[8:24] != second.read_bytes()[8:24]
    for secret in (KEY.encode(), PASSWORD.encode(), b"synthetic database", b"synthetic attachment", b"database.dump"):
        assert secret not in raw
    offset = 24
    lengths = []
    while offset < len(raw):
        size = int.from_bytes(raw[offset : offset + 4], "big")
        lengths.append(size - 16)
        offset += size + 4
    assert lengths[1:] == [1048576, 1048576, 102848, 18, 3]
    restored = tmp_path / "restored"
    assert import_backup(archive, restored, PASSWORD) == KEY
    assert {p.relative_to(restored): p.read_bytes() for p in restored.rglob("*") if p.is_file()} == {
        p.relative_to(profile): p.read_bytes() for p in profile.rglob("*") if p.is_file()
    }
    if os.name == "posix":
        for path in (archive, restored, *restored.rglob("*")):
            assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)


def test_invalid_archive_leaves_no_partial_restore(profile, tmp_path):
    archive = tmp_path / "backup"
    export_backup(profile, archive, PASSWORD, KEY)
    raw = archive.read_bytes()
    damaged = bytearray(raw)
    damaged[-24] ^= 1
    restored = tmp_path / "out"
    for payload, password in [
        (raw, "synthetic wrong password"),
        (damaged, PASSWORD),
        (raw[:-23], PASSWORD),
        (raw[:-1], PASSWORD),
        (raw + b"x", PASSWORD),
        (raw[:24] + b"\xff" * 4, PASSWORD),
    ]:
        archive.write_bytes(payload)
        with pytest.raises(BackupError) as error:
            import_backup(archive, restored, password)
        assert password not in str(error.value) and KEY not in str(error.value)
        assert not restored.exists()


def test_no_overwrite_or_short_password(profile, tmp_path):
    archive = tmp_path / "backup"
    with pytest.raises(BackupError):
        export_backup(profile, archive, PASSWORD[:-1], KEY)
    assert not archive.exists()
    export_backup(profile, archive, PASSWORD, KEY)
    before = archive.read_bytes()
    with pytest.raises(BackupError):
        export_backup(profile, archive, PASSWORD, KEY)
    assert archive.read_bytes() == before
    with pytest.raises(BackupError):
        import_backup(archive, profile, PASSWORD)
    assert (profile / "database.dump").read_bytes() == b"synthetic database"
    assert set(tmp_path.iterdir()) == {profile, archive}


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "missing", "extra", "device"])
def test_export_rejects_invalid_sources(profile, tmp_path, kind):
    dump = profile / "database.dump"
    if kind == "missing":
        dump.unlink()
    elif kind == "symlink":
        (profile / "data" / "link").symlink_to(profile, target_is_directory=True)
    elif kind == "hardlink":
        os.link(dump, profile / "data" / "alias")
    elif kind == "extra":
        (profile / "other").touch()
    elif os.name != "nt":
        (profile / "data" / "COM1.txt").touch()
    else:
        pytest.skip("Device names cannot be created on Windows")
    with pytest.raises(BackupError):
        export_backup(profile, tmp_path / "archive", PASSWORD, KEY)
    assert set(tmp_path.iterdir()) == {profile}


def _fixture_archive(path, entries):
    header = b"RAGBAK01" + os.urandom(16)
    cipher = AESGCM(Scrypt(salt=header[8:], length=32, n=32768, r=8, p=1).derive(PASSWORD.encode()))
    manifest = {"version": 1, "encryption_key": KEY, "files": entries}
    with path.open("wb") as stream:
        stream.write(header)
        for ordinal, frame in enumerate([json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(), b"END"]):
            nonce = ordinal.to_bytes(12, "big")
            encrypted = cipher.encrypt(nonce, frame, header + nonce)
            stream.write(len(encrypted).to_bytes(4, "big") + encrypted)


def test_authenticated_manifest_validation(tmp_path):
    archive = tmp_path / "archive"
    entry = {"path": "database.dump", "size": 0, "sha256": hashlib.sha256(b"").hexdigest()}
    _fixture_archive(archive, [entry])
    assert import_backup(archive, tmp_path / "valid", PASSWORD) == KEY
    invalid = [[], [entry, entry], [dict(entry, size=False)], [dict(entry, sha256="0" * 64)]]
    invalid.append([entry, dict(entry, path="data/File"), dict(entry, path="data/file")])
    invalid.append([entry, dict(entry, path="data/Folder/a"), dict(entry, path="data/folder/b")])
    invalid.append([entry, dict(entry, path="data/File"), dict(entry, path="data/file/b")])
    for name in ("data/../../escape", "/absolute", "data//x", "data/./x", "data/nul.txt", "data/a\\b", "data/a:b", "data/a."):
        invalid.append([entry, dict(entry, path=name)])
    for entries in invalid:
        _fixture_archive(archive, entries)
        with pytest.raises(BackupError):
            import_backup(archive, tmp_path / "out", PASSWORD)
        assert not (tmp_path / "out").exists()
        assert not (tmp_path / "escape").exists()


def _without_links(monkeypatch, code=errno.ENOTSUP):
    def refuse(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(backup.os, "link", refuse)


@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS])
def test_backup_without_hard_links_can_be_restored(profile, tmp_path, monkeypatch, code):
    _without_links(monkeypatch, code)
    archive = tmp_path / "stick" / "Ragtime.ragtime"
    archive.parent.mkdir()
    backup.export_backup(profile, archive, PASSWORD, KEY)
    assert os.listdir(archive.parent) == [archive.name]
    if os.name == "posix":
        assert archive.stat().st_mode & 0o777 == 0o600
    assert backup.import_backup(archive, tmp_path / "restored", PASSWORD) == KEY


def test_windows_reports_missing_hard_links_as_an_invalid_function():
    unsupported = OSError(errno.EINVAL, "Incorrect function")
    setattr(unsupported, "winerror", 1)
    assert backup._links_unsupported(unsupported)
    assert not backup._links_unsupported(OSError(errno.EINVAL, "Invalid argument"))


@pytest.mark.parametrize("code", [errno.EEXIST, errno.EACCES, errno.EROFS, errno.ENOSPC, errno.EIO])
def test_other_link_failures_never_use_the_copy(profile, tmp_path, monkeypatch, code):
    _without_links(monkeypatch, code)
    archive = tmp_path / "stick.ragtime"
    with pytest.raises(backup.BackupError):
        backup.export_backup(profile, archive, PASSWORD, KEY)
    assert not archive.exists()


def test_copy_never_replaces_a_file_or_follows_a_link(tmp_path, monkeypatch):
    _without_links(monkeypatch)
    finished = tmp_path / "finished"
    finished.write_bytes(b"new")
    taken = tmp_path / "taken"
    taken.write_bytes(b"mine")
    with pytest.raises(FileExistsError):
        backup.publish_new_file(finished, taken)
    assert taken.read_bytes() == b"mine"
    if os.name == "posix":
        linked = tmp_path / "linked"
        linked.symlink_to(tmp_path / "elsewhere")
        with pytest.raises(FileExistsError):
            backup.publish_new_file(finished, linked)
        assert not (tmp_path / "elsewhere").exists()


class _FailingDisk:
    """The real target file, until one operation fails."""

    def __init__(self, stream, failure, swap=None):
        self.stream, self.failure, self.swap = stream, failure, swap
        self.written = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stream.close()

    def fileno(self):
        return self.stream.fileno()

    def seek(self, position):
        return self.stream.seek(position)

    def write(self, data):
        if self.failure == "full" and self.written:
            if self.swap:
                self.swap()
            raise OSError(errno.ENOSPC, "No space left on device")
        size = self.stream.write(data[: max(1, len(data) // 2)])
        self.written += size
        return size

    def read(self, size):
        data = self.stream.read(size)
        return b"x" + data[1:] if self.failure == "corrupt" and data else data


@pytest.mark.parametrize("failure", ["full", "sync", "corrupt"])
def test_failed_copy_is_never_reported_and_leaves_only_an_empty_file(profile, tmp_path, monkeypatch, failure):
    _without_links(monkeypatch)
    real_open = os.fdopen
    monkeypatch.setattr(backup.os, "fdopen", lambda fd, mode, buffering: _FailingDisk(real_open(fd, mode, buffering), failure))
    archive = tmp_path / "stick" / "Ragtime.ragtime"
    archive.parent.mkdir()
    if failure == "sync":
        real_sync = os.fsync

        def fail_on_target(fd):
            if archive.exists() and os.path.samestat(os.fstat(fd), archive.stat()):
                raise OSError(errno.EIO, "Device removed")
            real_sync(fd)

        monkeypatch.setattr(backup.os, "fsync", fail_on_target)
    with pytest.raises(backup.BackupError):
        backup.export_backup(profile, archive, PASSWORD, KEY)
    assert os.listdir(archive.parent) == [archive.name]
    assert archive.read_bytes() == b""
    with pytest.raises(backup.BackupError):
        backup.import_backup(archive, tmp_path / "restored", PASSWORD)
    assert not (tmp_path / "restored").exists()


@pytest.mark.skipif(os.name == "nt", reason="An open file cannot be replaced on Windows")
def test_failed_copy_leaves_a_file_that_took_its_name_alone(tmp_path, monkeypatch):
    _without_links(monkeypatch)
    finished, target = tmp_path / "finished", tmp_path / "target"
    finished.write_bytes(b"new archive")

    def swap():
        target.rename(tmp_path / "moved")
        target.write_bytes(b"other program")

    real_open = os.fdopen
    monkeypatch.setattr(backup.os, "fdopen", lambda fd, mode, buffering: _FailingDisk(real_open(fd, mode, buffering), "full", swap))
    with pytest.raises(OSError):
        backup.publish_new_file(finished, target)
    assert target.read_bytes() == b"other program"
    assert (tmp_path / "moved").read_bytes() == b""


@pytest.mark.parametrize("cut", [0, 1, 30, -1])
def test_empty_or_cut_off_files_are_refused(profile, tmp_path, cut):
    archive = tmp_path / "Ragtime.ragtime"
    backup.export_backup(profile, archive, PASSWORD, KEY)
    archive.write_bytes(archive.read_bytes()[:cut])
    with pytest.raises(backup.BackupError):
        backup.import_backup(archive, tmp_path / "restored", PASSWORD)
    assert not (tmp_path / "restored").exists()
    body = {"version": 1, "chats": [], "branches": [], "attachments": []}
    data = history._canonical({"history": body, "sha256": hashlib.sha256(history._canonical(body)).hexdigest()})
    chats = tmp_path / "Ragtime-chats.json"
    chats.write_bytes(data[:cut])
    with pytest.raises(ValueError):
        history._load(chats)
    chats.write_bytes(data)
    assert history._load(chats) == body


def test_chat_export_without_hard_links(tmp_path, monkeypatch):
    _without_links(monkeypatch)
    database = MagicMock()
    database.__enter__.return_value.execute.return_value.fetchall.return_value = []
    database.__enter__.return_value.execute.return_value.fetchone.return_value = {"id": "owner"}
    monkeypatch.setattr(history.psycopg.Connection, "connect", lambda *_args, **_kwargs: database)
    chats = tmp_path / "stick" / "Ragtime-chats.json"
    chats.parent.mkdir()
    history.export_history("unused", tmp_path / "profile", chats)
    assert os.listdir(chats.parent) == [chats.name]
    assert history._load(chats)["chats"] == []
    before = chats.read_bytes()
    with pytest.raises(FileExistsError):
        history.export_history("unused", tmp_path / "profile", chats)
    assert chats.read_bytes() == before
