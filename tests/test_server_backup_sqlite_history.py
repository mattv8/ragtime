import io
import itertools
import json
import os
import tarfile
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from ragtime.core import server_backup


class ServerBackupSqliteHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        patcher = mock.patch.object(server_backup, "DATA_DIR", Path(temporary.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_portable_export_excludes_live_history_and_marks_key_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            history_root = data / "_userspace" / "_sqlite_history"
            (history_root / "restic").mkdir(parents=True)
            (history_root / "restic" / "secret-pack").write_bytes(b"live")
            for directory_name in ("secrets", "cache", "scratch", "transfers"):
                directory_path = history_root / directory_name
                directory_path.mkdir()
                (directory_path / "repository-password").write_bytes(b"must-not-export")
            workspace_history = data / "_userspace" / "workspaces" / "workspace" / "sqlite_backups"
            workspace_history.mkdir(parents=True)
            (workspace_history / "catalog.json").write_bytes(b"live")
            (data / "keep.txt").write_text("keep", encoding="utf-8")
            output = root / "backup.tar.gz"

            def export(destination: Path, *, include_repository_key: bool):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"immutable-runtime-export")
                return {
                    "version": 1,
                    "repository_id": "a" * 64,
                    "includes_repository_key": include_repository_key,
                    "requires_original_repository_key": not include_repository_key,
                    "bundle": "runtime-sqlite-history/export.bundle",
                }

            with (
                mock.patch.object(server_backup, "DATA_DIR", data),
                mock.patch.object(server_backup, "_runtime_history_status", return_value={"active": True}),
                mock.patch.object(server_backup, "_runtime_history_export", side_effect=export),
            ):
                manifest = server_backup.create_backup(server_backup.BackupOptions(scope=server_backup.BackupScope.FILES, output_path=output))

            assert manifest.sqlite_history is not None
            self.assertEqual(manifest.sqlite_history["repository_id"], "a" * 64)
            self.assertTrue(manifest.sqlite_history["requires_original_repository_key"])
            with tarfile.open(output, "r:gz") as archive:
                names = set(archive.getnames())
            self.assertIn("runtime-sqlite-history/export.bundle", names)
            self.assertIn("data/keep.txt", names)
            self.assertFalse(any(name.startswith("data/_userspace/_sqlite_history/") for name in names))
            self.assertNotIn("data/_userspace/workspaces/workspace/sqlite_backups/catalog.json", names)

            encrypted = root / "backup.ragbak"
            read_fd, write_fd = os.pipe()
            os.write(write_fd, b"backup-password")
            os.close(write_fd)
            with (
                mock.patch.object(server_backup, "DATA_DIR", data),
                mock.patch.object(server_backup, "_runtime_history_status", return_value={"active": True}),
                mock.patch.object(server_backup, "_runtime_history_export", side_effect=export) as exported,
            ):
                encrypted_manifest = server_backup.create_backup(
                    server_backup.BackupOptions(
                        scope=server_backup.BackupScope.FILES,
                        output_path=encrypted,
                        encrypt=True,
                        password_fd=read_fd,
                    )
                )
            os.close(read_fd)
            assert encrypted_manifest.sqlite_history is not None
            self.assertTrue(encrypted_manifest.sqlite_history["includes_repository_key"])
            exported.assert_called_once_with(mock.ANY, include_repository_key=True)

    def test_runtime_private_secrets_never_enter_generic_walker(self) -> None:
        for active in (False, True):
            for directory in ("secrets", "cache", "scratch", "transfers"):
                with self.subTest(active=active, directory=directory):
                    self.assertTrue(
                        server_backup._should_skip_data_path(
                            Path("_userspace") / "_sqlite_history" / directory / "repository-password",
                            skip_runtime_history=active,
                        )
                    )

    def test_restore_import_runs_after_files_and_legacy_archive_skips_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "backup.tar.gz"
            staging = root / "staging"
            (staging / "data").mkdir(parents=True)
            (staging / "data" / "restored.txt").write_text("restored", encoding="utf-8")
            bundle = staging / "runtime-sqlite-history" / "export.bundle"
            bundle.parent.mkdir()
            bundle.write_bytes(b"bundle")
            (staging / "backup-meta.json").write_text(
                json.dumps(
                    {
                        "format": "tar.gz",
                        "version": 2,
                        "scope": "files",
                        "encrypted": False,
                        "includes_managed_key": False,
                        "sqlite_history": {
                            "version": 1,
                            "repository_id": "b" * 64,
                            "includes_repository_key": False,
                            "requires_original_repository_key": True,
                            "bundle": "runtime-sqlite-history/export.bundle",
                        },
                    }
                ),
                encoding="utf-8",
            )
            with tarfile.open(archive, "w:gz") as tar:
                for child in staging.rglob("*"):
                    tar.add(child, child.relative_to(staging).as_posix())

            destination = root / "destination"
            destination.mkdir()
            events: list[str] = []
            original_copy = server_backup._copy_tree_contents

            def copy(*args, **kwargs):
                result = original_copy(*args, **kwargs)
                events.append("files")
                return result

            def imported(*_args):
                self.assertEqual((destination / "restored.txt").read_text(encoding="utf-8"), "restored")
                events.append("history")

            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_copy_tree_contents", side_effect=copy),
                mock.patch.object(server_backup, "_runtime_history_import", side_effect=imported),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
            ):
                server_backup.restore_backup(
                    server_backup.RestoreOptions(
                        archive_path=archive,
                        scope_override=server_backup.BackupScope.FILES,
                        replace_data=True,
                        restore_confirmation="RESTORE ragtime",
                    )
                )
            # The restore safety snapshot also uses the shared copy helper;
            # activation must still happen after the actual files restore.
            self.assertEqual(events[-2:], ["files", "history"])

            # Version-1 archives have no runtime metadata and remain readable.
            legacy = root / "legacy.tar.gz"
            with tarfile.open(legacy, "w:gz") as tar:
                tar.add(staging / "data" / "restored.txt", "data/restored.txt")
            with mock.patch.object(server_backup, "DATA_DIR", destination), mock.patch.object(server_backup, "_runtime_history_import") as imported:
                server_backup.restore_backup(server_backup.RestoreOptions(archive_path=legacy, restore_confirmation="RESTORE ragtime"))
            imported.assert_not_called()

    def test_known_active_runtime_status_failure_is_not_silently_skipped(self) -> None:
        class Response:
            def __init__(self, payload: dict[str, object]) -> None:
                self.payload = payload

            def read(self) -> bytes:
                return json.dumps(self.payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with (
            mock.patch.object(server_backup, "_runtime_history_endpoint", return_value=("http://runtime", "token")),
            mock.patch.object(
                server_backup,
                "urlopen",
                side_effect=[
                    Response({"version": 2, "active": True, "capability": True}),
                    HTTPError("http://runtime/sqlite-history/exports/status", 503, "down", Message(), None),
                ],
            ),
        ):
            with self.assertRaisesRegex(server_backup.BackupError, "status could not be determined"):
                server_backup._runtime_history_status()

        with (
            mock.patch.object(server_backup, "_runtime_history_endpoint", return_value=("http://runtime", "token")),
            mock.patch.object(server_backup, "urlopen", return_value=Response({"version": 2, "active": False, "capability": True})) as request,
        ):
            self.assertIsNone(server_backup._runtime_history_status())
        request.assert_called_once()

    def test_generic_replace_preserves_managed_history_inode_in_place(self) -> None:
        """Generic replacement must not unlink a runtime-owned live lock."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            lock = destination / "_userspace" / "_sqlite_history" / "restic" / "lock"
            lock.parent.mkdir(parents=True)
            lock.write_text("live", encoding="utf-8")
            inode = lock.stat().st_ino
            (destination / "replace-me.txt").write_text("old", encoding="utf-8")
            source = root / "source"
            (source / "replace-me.txt").parent.mkdir(parents=True)
            (source / "replace-me.txt").write_text("new", encoding="utf-8")
            with mock.patch.object(server_backup, "DATA_DIR", destination):
                server_backup._copy_tree_contents(source, destination, replace=True, preserve_runtime_history=True)
            self.assertEqual(lock.stat().st_ino, inode)
            self.assertEqual(lock.read_text(encoding="utf-8"), "live")
            self.assertEqual((destination / "replace-me.txt").read_text(encoding="utf-8"), "new")

    def test_restore_failure_rollback_preserves_runtime_history_key_and_lock_inodes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            history = destination / "_userspace" / "_sqlite_history"
            lock = history / "restic" / "lock"
            key = history / "secrets" / "repository-password"
            lock.parent.mkdir(parents=True)
            key.parent.mkdir(parents=True)
            lock.write_text("live-lock", encoding="utf-8")
            key.write_text("live-key", encoding="utf-8")
            workspace_lock = destination / "_userspace" / "workspaces" / "ws" / "sqlite_backups" / ".lock"
            workspace_lock.parent.mkdir(parents=True)
            workspace_lock.write_text("workspace-lock", encoding="utf-8")
            original_inodes = {path: path.stat().st_ino for path in (lock, key, workspace_lock)}
            (destination / "old.txt").write_text("old", encoding="utf-8")
            staging = root / "staging"
            (staging / "data").mkdir(parents=True)
            (staging / "data" / "new.txt").write_text("new", encoding="utf-8")
            bundle = staging / "runtime-sqlite-history" / "export.bundle"
            bundle.parent.mkdir()
            bundle.write_bytes(b"bundle")
            (staging / "backup-meta.json").write_text(
                json.dumps(
                    {
                        "format": "tar.gz",
                        "version": 2,
                        "scope": "files",
                        "encrypted": False,
                        "includes_managed_key": False,
                        "sqlite_history": {
                            "version": 1,
                            "repository_id": "c" * 64,
                            "includes_repository_key": False,
                            "requires_original_repository_key": True,
                            "bundle": "runtime-sqlite-history/export.bundle",
                        },
                    }
                ),
                encoding="utf-8",
            )
            archive = root / "backup.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for child in staging.rglob("*"):
                    tar.add(child, child.relative_to(staging).as_posix())
            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_runtime_history_import", side_effect=RuntimeError("activation failed")),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
            ):
                with self.assertRaises(server_backup.BackupMutationError):
                    server_backup.restore_backup(
                        server_backup.RestoreOptions(
                            archive_path=archive,
                            scope_override=server_backup.BackupScope.FILES,
                            replace_data=True,
                            restore_confirmation="RESTORE ragtime",
                        )
                    )
            self.assertEqual((destination / "old.txt").read_text(encoding="utf-8"), "old")
            self.assertFalse((destination / "new.txt").exists())
            for path, inode in original_inodes.items():
                self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(key.read_text(encoding="utf-8"), "live-key")

    def test_runtime_history_path_is_exact_workspace_catalog_location(self) -> None:
        self.assertTrue(server_backup._is_runtime_history_path(Path("_userspace/workspaces/ws/sqlite_backups")))
        self.assertTrue(server_backup._is_runtime_history_path(Path("_userspace/workspaces/ws/sqlite_backups/manifest-v1.json")))
        self.assertFalse(server_backup._is_runtime_history_path(Path("_userspace/workspaces/ws/files/sqlite_backups/legacy.db")))


_PENDING_COMPLETE_MESSAGE = "Restore completed. Runtime SQLite history activation is still pending; restart the runtime to finish it."
_IMPORT_FAILED_MESSAGE = "Runtime SQLite history import did not validate and activate"


class _ImportResponse:
    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self.status = status
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        pass


class _UploadConnection:
    """Accepts the bundle upload with an ``accepted`` receipt."""

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def putrequest(self, *_args) -> None:
        pass

    def putheader(self, *_args) -> None:
        pass

    def endheaders(self) -> None:
        pass

    def send(self, _chunk: bytes) -> None:
        pass

    def getresponse(self) -> _ImportResponse:
        return _ImportResponse({"import_id": "imp-1", "status": "accepted"}, status=202)

    def close(self) -> None:
        pass


class RuntimeHistoryImportOutcomeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tempdir.cleanup)
        self.bundle = Path(self._tempdir.name) / "export.bundle"
        self.bundle.write_bytes(b"bundle")
        for patcher in (
            mock.patch.object(server_backup, "_runtime_history_endpoint", return_value=("http://runtime", "token")),
            mock.patch("http.client.HTTPConnection", _UploadConnection),
            mock.patch.object(server_backup.time, "sleep"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _import(self, *poll_receipts: dict[str, object]) -> str:
        responses = [_ImportResponse(receipt) for receipt in poll_receipts]
        with mock.patch.object(server_backup, "_runtime_history_request", side_effect=responses):
            return server_backup._runtime_history_import(self.bundle, {"repository_id": "a" * 64})

    def test_completed_receipt_returns_completed(self) -> None:
        self.assertEqual(self._import({"import_id": "imp-1", "status": "completed"}), "completed")

    def test_recovery_pending_returns_activation_pending_without_raising(self) -> None:
        outcome = self._import({"status": "recovery_pending", "commit_state": "committed", "message": "Restart the runtime to finish activation."})
        self.assertEqual(outcome, "activation_pending")

    def test_recovery_pending_with_unknown_commit_state_keeps_polling_until_completed(self) -> None:
        outcome = self._import(
            {"status": "recovery_pending", "commit_state": "unknown", "message": "Outcome unresolved."},
            {"status": "completed"},
        )
        self.assertEqual(outcome, "completed")

    def test_recovery_pending_without_commit_state_is_not_treated_as_committed(self) -> None:
        outcome = self._import({"status": "recovery_pending", "message": "Restart the runtime to finish activation."}, {"status": "completed"})
        self.assertEqual(outcome, "completed")

    def test_rollback_pending_raises_with_receipt_message(self) -> None:
        with self.assertRaises(server_backup.BackupValidationError) as raised:
            self._import({"status": "rollback_pending", "error": {"code": "x", "message": "Rollback is still pending."}})
        self.assertIn("Rollback is still pending.", str(raised.exception))

    def test_failed_with_error_message_raises_with_that_message(self) -> None:
        with self.assertRaises(server_backup.BackupValidationError) as raised:
            self._import(
                {
                    "status": "failed",
                    "error": {"code": "runtime_history_cutover_in_progress", "message": "Database history is being upgraded. Try again in a moment."},
                }
            )
        self.assertIn("Database history is being upgraded. Try again in a moment.", str(raised.exception))

    def test_failed_with_non_string_error_message_ignores_it(self) -> None:
        with self.assertRaises(server_backup.BackupValidationError) as raised:
            self._import({"status": "failed", "error": {"code": "x", "message": ["not", "a", "string"]}})
        self.assertEqual(str(raised.exception), _IMPORT_FAILED_MESSAGE)

    def test_failed_without_error_keeps_generic_message(self) -> None:
        with self.assertRaises(server_backup.BackupValidationError) as raised:
            self._import({"status": "failed"})
        self.assertEqual(str(raised.exception), _IMPORT_FAILED_MESSAGE)

    def test_poll_timeout_is_unchanged(self) -> None:
        with mock.patch.object(server_backup.time, "monotonic", side_effect=[0.0, 4000.0]):
            with mock.patch.object(server_backup, "_runtime_history_request") as request:
                with self.assertRaisesRegex(server_backup.BackupValidationError, "did not complete in time"):
                    server_backup._runtime_history_import(self.bundle, {"repository_id": "a" * 64})
        request.assert_not_called()

    def _write_archive(self, root: Path) -> Path:
        metadata = {
            "format": "tar.gz",
            "version": 2,
            "scope": "files",
            "encrypted": False,
            "includes_managed_key": False,
            "sqlite_history": dict(
                version=1,
                repository_id="c" * 64,
                includes_repository_key=False,
                requires_original_repository_key=True,
                bundle="runtime-sqlite-history/export.bundle",
            ),
        }
        members = {
            "data/new.txt": b"new",
            "runtime-sqlite-history/export.bundle": b"bundle",
            "backup-meta.json": json.dumps(metadata).encode("utf-8"),
        }
        archive = root / "backup.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, payload in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        return archive

    def _restore(self, archive: Path, events: list[dict[str, object]]) -> None:
        server_backup.restore_backup(
            server_backup.RestoreOptions(
                archive_path=archive,
                scope_override=server_backup.BackupScope.FILES,
                replace_data=True,
                restore_confirmation="RESTORE ragtime",
            ),
            progress=events.append,
        )

    def test_activation_pending_completes_without_rollback_and_reports_pending(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            destination.mkdir()
            (destination / "old.txt").write_text("old", encoding="utf-8")
            archive = self._write_archive(root)
            events: list[dict[str, object]] = []
            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_runtime_history_import", return_value="activation_pending"),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
                mock.patch.object(server_backup, "_restore_snapshot") as rollback,
            ):
                self._restore(archive, events)

            rollback.assert_not_called()
            self.assertTrue((destination / "new.txt").exists())
            self.assertFalse((destination / "old.txt").exists())
            pending = [event for event in events if event["phase"] == "sqlite_history_import_complete"]
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["message"], server_backup._RUNTIME_HISTORY_ACTIVATION_PENDING_MESSAGE)
            final = events[-1]
            self.assertEqual(final["phase"], "complete")
            self.assertEqual(final["progress"], 100)
            self.assertEqual(final["message"], _PENDING_COMPLETE_MESSAGE)

    def test_completed_import_keeps_standard_final_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            destination.mkdir()
            archive = self._write_archive(root)
            events: list[dict[str, object]] = []
            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_runtime_history_import", return_value="completed"),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
            ):
                self._restore(archive, events)
            self.assertEqual(events[-1]["message"], "Restore completed")

    def test_failed_import_surfaces_error_message_and_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            destination.mkdir()
            (destination / "old.txt").write_text("old", encoding="utf-8")
            archive = self._write_archive(root)
            failed: dict[str, object] = {"status": "failed", "error": {"code": "restore_recovery_required", "message": "A previous restore didn't finish."}}
            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_runtime_history_endpoint", return_value=("http://runtime", "token")),
                mock.patch("http.client.HTTPConnection", _UploadConnection),
                mock.patch.object(server_backup.time, "sleep"),
                mock.patch.object(server_backup, "_runtime_history_request", return_value=_ImportResponse(failed)),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
            ):
                with self.assertRaises(server_backup.BackupMutationError) as raised:
                    self._restore(archive, [])

            self.assertIn("A previous restore didn't finish.", str(raised.exception))
            self.assertEqual((destination / "old.txt").read_text(encoding="utf-8"), "old")
            self.assertFalse((destination / "new.txt").exists())

    def test_rollback_pending_surfaces_message_and_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            destination.mkdir()
            (destination / "old.txt").write_text("old", encoding="utf-8")
            archive = self._write_archive(root)
            rollback_pending: dict[str, object] = {
                "status": "rollback_pending",
                "error": {"code": "restore_recovery_required", "message": "Rollback is still pending."},
            }
            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_runtime_history_endpoint", return_value=("http://runtime", "token")),
                mock.patch("http.client.HTTPConnection", _UploadConnection),
                mock.patch.object(server_backup.time, "sleep"),
                mock.patch.object(server_backup, "_runtime_history_request", return_value=_ImportResponse(rollback_pending)),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
            ):
                with self.assertRaises(server_backup.BackupMutationError) as raised:
                    self._restore(archive, [])

            self.assertIn("Rollback is still pending.", str(raised.exception))
            self.assertEqual((destination / "old.txt").read_text(encoding="utf-8"), "old")
            self.assertFalse((destination / "new.txt").exists())

    def test_unresolved_recovery_pending_times_out_into_rollback_not_commit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "destination"
            destination.mkdir()
            (destination / "old.txt").write_text("old", encoding="utf-8")
            archive = self._write_archive(root)
            unresolved: dict[str, object] = {"status": "recovery_pending", "commit_state": "unknown", "message": "Outcome unresolved."}
            # Each reading jumps past the one-hour deadline, so the first check after the deadline is set times out.
            clock = itertools.count(0.0, 4000.0)
            with (
                mock.patch.object(server_backup, "DATA_DIR", destination),
                mock.patch.object(server_backup, "_preflight_runtime_history_import"),
                mock.patch.object(server_backup, "_runtime_history_endpoint", return_value=("http://runtime", "token")),
                mock.patch("http.client.HTTPConnection", _UploadConnection),
                mock.patch.object(server_backup.time, "sleep"),
                mock.patch.object(server_backup.time, "monotonic", side_effect=clock),
                mock.patch.object(server_backup, "_runtime_history_request", return_value=_ImportResponse(unresolved)),
                mock.patch.object(server_backup, "_invalidate_restored_workspace_runtime_artifacts"),
            ):
                with self.assertRaises(server_backup.BackupMutationError) as raised:
                    self._restore(archive, [])

            self.assertIn("did not complete in time", str(raised.exception))
            self.assertEqual((destination / "old.txt").read_text(encoding="utf-8"), "old")
            self.assertFalse((destination / "new.txt").exists())
