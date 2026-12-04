import os
from pathlib import Path
from unittest import mock

import pytest

from runtime.core import secure_files


def test_ensure_directory_creates_requested_mode(tmp_path: Path) -> None:
    secure_files.ensure_directory(tmp_path, ".ragtime/db", mode=0o700)
    assert (tmp_path / ".ragtime" / "db").stat().st_mode & 0o777 == 0o700


def test_ensure_directory_default_mode_unchanged(tmp_path: Path) -> None:
    secure_files.ensure_directory(tmp_path, "data/nested")
    assert (tmp_path / "data" / "nested").is_dir()


def test_fsync_directory_fsyncs_pinned_directory(tmp_path: Path) -> None:
    (tmp_path / "db").mkdir()
    with mock.patch.object(secure_files.os, "fsync") as fsync:
        secure_files.fsync_directory(tmp_path, "db")
    assert fsync.call_count == 1


def test_fsync_directory_refuses_symlink_and_missing(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "db").symlink_to(outside, target_is_directory=True)
    with pytest.raises(secure_files.SecureFileError):
        secure_files.fsync_directory(tmp_path / "root", "db")
    with pytest.raises(FileNotFoundError):
        secure_files.fsync_directory(tmp_path / "root", "missing")


def _inode_of(path: Path) -> int:
    return path.stat().st_ino


def _record_fsyncs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    inodes: list[int] = []
    real_fsync = os.fsync

    def spy(fd: int) -> None:
        inodes.append(os.fstat(fd).st_ino)
        real_fsync(fd)

    monkeypatch.setattr(secure_files.os, "fsync", spy)
    return inodes


def test_ensure_directory_fsyncs_parent_of_each_created_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    root.mkdir()
    inodes = _record_fsyncs(monkeypatch)
    secure_files.ensure_directory(root, "a/b/c", mode=0o700)
    assert inodes == [_inode_of(root), _inode_of(root / "a"), _inode_of(root / "a" / "b")]


def test_ensure_directory_fsyncs_only_parents_whose_entries_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    (root / "a").mkdir(parents=True)
    inodes = _record_fsyncs(monkeypatch)
    secure_files.ensure_directory(root, "a/b/c")
    assert inodes == [_inode_of(root / "a"), _inode_of(root / "a" / "b")]


def test_existing_directories_trigger_no_creation_or_fsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    (root / "a" / "b").mkdir(parents=True)
    inodes = _record_fsyncs(monkeypatch)
    mkdir_calls: list[str] = []
    real_mkdir = os.mkdir

    def recording_mkdir(*args, **kwargs):
        mkdir_calls.append(args[0])
        real_mkdir(*args, **kwargs)

    monkeypatch.setattr(secure_files.os, "mkdir", recording_mkdir)
    secure_files.ensure_directory(root, "a/b")
    assert inodes == []
    assert mkdir_calls == []


def test_symlinked_ancestor_still_refused_and_not_fsynced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    inodes = _record_fsyncs(monkeypatch)
    with pytest.raises(secure_files.SecureFileError):
        secure_files.ensure_directory(root, "link/child")
    assert inodes == []
    assert list(outside.iterdir()) == []
