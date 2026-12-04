import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ragtime.core import server_backup


class ClaudeCodeBackupTests(unittest.TestCase):
    def test_backup_excludes_config_and_separate_credentials_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            for name in ("nested/_claude_code/.credentials.json", "nested/_claude_code/.claude.json", "secure/.credentials.json", "keep.txt"):
                path = data / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            env = {"CLAUDE_CONFIG_DIR": str(data / "nested/_claude_code"), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(data / "secure")}
            with mock.patch.object(server_backup, "DATA_DIR", data), mock.patch.dict(os.environ, env):
                server_backup._copy_backup_data_tree(data, root / "backup")
            self.assertTrue((root / "backup/keep.txt").exists())
            self.assertFalse((root / "backup/nested/_claude_code").exists())
            self.assertFalse((root / "backup/secure").exists())

    def test_backup_includes_directory_when_config_is_outside_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            (data / "_claude_code").mkdir(parents=True)
            (data / "_claude_code/.credentials.json").write_bytes(b"fixture")
            env = {"CLAUDE_CONFIG_DIR": str(root / "outside"), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(root / "outside")}
            with mock.patch.object(server_backup, "DATA_DIR", data), mock.patch.dict(os.environ, env):
                server_backup._copy_backup_data_tree(data, root / "backup")
            self.assertTrue((root / "backup/_claude_code/.credentials.json").exists())

    def test_login_directory_at_data_root_does_not_exclude_all_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "keep.txt").write_bytes(b"fixture")
            (data / ".credentials.json").write_bytes(b"fixture")
            (data / ".claude.json").write_bytes(b"fixture")
            env = {"CLAUDE_CONFIG_DIR": str(data), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(data)}
            with mock.patch.object(server_backup, "DATA_DIR", data), mock.patch.dict(os.environ, env):
                server_backup._copy_backup_data_tree(data, root / "backup")
            self.assertTrue((root / "backup/keep.txt").exists())
            self.assertFalse((root / "backup/.credentials.json").exists())
            self.assertFalse((root / "backup/.claude.json").exists())

    def test_root_login_files_survive_replace_and_rollback(self) -> None:
        for rollback in (False, True):
            with self.subTest(rollback=rollback), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root / "data"
                data.mkdir()
                for name in (".credentials.json", ".claude.json"):
                    (data / name).write_bytes(b"live")
                archive = root / "backup.tar.gz"
                entries = {
                    "backup-meta.json": json.dumps({"format": "tar.gz", "version": 1, "scope": "files"}).encode(),
                    "data/.credentials.json": b"old",
                    "data/.claude.json": b"old",
                    "data/other.txt": b"restored",
                }
                with tarfile.open(archive, "w:gz") as tar:
                    for name, content in entries.items():
                        info = tarfile.TarInfo(name)
                        info.size = len(content)
                        tar.addfile(info, io.BytesIO(content))
                env = {"CLAUDE_CONFIG_DIR": str(data), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(data)}
                with (
                    mock.patch.object(server_backup, "DATA_DIR", data),
                    mock.patch.dict(os.environ, env),
                    mock.patch.object(
                        server_backup, "_invalidate_restored_workspace_runtime_artifacts", side_effect=RuntimeError("rollback") if rollback else None
                    ),
                ):
                    options = server_backup.RestoreOptions(archive_path=archive, restore_confirmation="RESTORE ragtime", replace_data=True)
                    if rollback:
                        with self.assertRaises(server_backup.BackupMutationError):
                            server_backup.restore_backup(options)
                    else:
                        server_backup.restore_backup(options)
                for name in (".credentials.json", ".claude.json"):
                    self.assertEqual((data / name).read_bytes(), b"live")

    def test_root_login_file_exclusions_follow_independent_overrides(self) -> None:
        for config_at_root in (False, True):
            with self.subTest(config_at_root=config_at_root), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root / "data"
                data.mkdir()
                for name in (".credentials.json", ".claude.json"):
                    (data / name).write_bytes(b"fixture")
                env = {
                    "CLAUDE_CONFIG_DIR": str(data if config_at_root else root / "external-config"),
                    "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(root / "external-secure" if config_at_root else data),
                }
                with mock.patch.object(server_backup, "DATA_DIR", data), mock.patch.dict(os.environ, env):
                    server_backup._copy_backup_data_tree(data, root / "backup")
                self.assertEqual((root / "backup/.claude.json").exists(), not config_at_root)
                self.assertEqual((root / "backup/.credentials.json").exists(), config_at_root)

    def test_symlinked_login_and_target_survive_backup_restore_and_rollback(self) -> None:
        for rollback in (False, True):
            with self.subTest(rollback=rollback), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root / "data"
                target = data / "target"
                target.mkdir(parents=True)
                (target / ".credentials.json").write_bytes(b"live")
                login = data / "_claude_code"
                login.symlink_to(target, target_is_directory=True)
                (data / "keep.txt").write_bytes(b"fixture")
                archive = root / "backup.tar.gz"
                entries = {
                    "backup-meta.json": json.dumps({"format": "tar.gz", "version": 1, "scope": "files"}).encode(),
                    "data/_claude_code/.credentials.json": b"old",
                    "data/target/.credentials.json": b"old",
                }
                with tarfile.open(archive, "w:gz") as tar:
                    for name, content in entries.items():
                        info = tarfile.TarInfo(name)
                        info.size = len(content)
                        tar.addfile(info, io.BytesIO(content))
                env = {"CLAUDE_CONFIG_DIR": str(login), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(login)}
                with (
                    mock.patch.object(server_backup, "DATA_DIR", data),
                    mock.patch.dict(os.environ, env),
                    mock.patch.object(
                        server_backup, "_invalidate_restored_workspace_runtime_artifacts", side_effect=RuntimeError("rollback") if rollback else None
                    ),
                ):
                    server_backup._copy_backup_data_tree(data, root / "copy")
                    self.assertTrue((root / "copy/keep.txt").exists())
                    self.assertFalse((root / "copy/_claude_code").is_symlink())
                    self.assertFalse((root / "copy/target").exists())
                    options = server_backup.RestoreOptions(archive_path=archive, restore_confirmation="RESTORE ragtime", replace_data=True)
                    if rollback:
                        with self.assertRaises(server_backup.BackupMutationError):
                            server_backup.restore_backup(options)
                    else:
                        server_backup.restore_backup(options)
                self.assertTrue(login.is_symlink())
                self.assertEqual((target / ".credentials.json").read_bytes(), b"live")

    def test_restore_and_rollback_preserve_live_login(self) -> None:
        for replace in (False, True):
            for rollback in (False, True):
                with self.subTest(replace=replace, rollback=rollback), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    data = root / "data"
                    login = data / "nested/_claude_code"
                    login.mkdir(parents=True)
                    (login / ".credentials.json").write_bytes(b"live")
                    archive = root / "backup.tar.gz"
                    entries = {
                        "backup-meta.json": json.dumps({"format": "tar.gz", "version": 1, "scope": "files"}).encode(),
                        "data/nested/_claude_code/.credentials.json": b"old",
                        "data/other.txt": b"restored",
                    }
                    with tarfile.open(archive, "w:gz") as tar:
                        for name, content in entries.items():
                            info = tarfile.TarInfo(name)
                            info.size = len(content)
                            tar.addfile(info, io.BytesIO(content))
                    env = {"CLAUDE_CONFIG_DIR": str(login), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(login)}

                    def rotate_then_fail() -> None:
                        (login / ".credentials.json").write_bytes(b"rotated")
                        raise RuntimeError("rollback")

                    with (
                        mock.patch.object(server_backup, "DATA_DIR", data),
                        mock.patch.dict(os.environ, env),
                        mock.patch.object(
                            server_backup, "_invalidate_restored_workspace_runtime_artifacts", side_effect=rotate_then_fail if rollback else None
                        ),
                    ):
                        options = server_backup.RestoreOptions(archive_path=archive, restore_confirmation="RESTORE ragtime", replace_data=replace)
                        if rollback:
                            with self.assertRaises(server_backup.BackupMutationError):
                                server_backup.restore_backup(options)
                        else:
                            server_backup.restore_backup(options)
                    self.assertEqual((login / ".credentials.json").read_bytes(), b"rotated" if rollback else b"live")
