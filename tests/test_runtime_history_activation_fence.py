import asyncio
import errno
import fcntl
import io
import json
import logging
import os
import stat
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from runtime.worker.sqlite_history import service as history_service
from runtime.worker.sqlite_history.coordinator import SqliteHistoryCoordinator
from runtime.worker.sqlite_history.transfer import RuntimeHistoryTransfers


def test_import_refuses_pending_legacy_receipt_in_another_workspace(tmp_path: Path) -> None:
    receipt = tmp_path / "workspaces" / "other" / "sqlite_backups" / "legacy-restore-recovery.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "activation-v1.json").write_text('{"version":2,"active":true}')
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)

    with pytest.raises(HTTPException) as error:
        transfers._install_verified(tmp_path, incoming.parent, "00000000-0000-4000-8000-000000000010")

    assert error.value.status_code == 409
    detail: Any = error.value.detail
    assert detail["code"] == "restore_recovery_required"
    assert detail["message"] == ("A previous restore didn't finish. In Database history, choose Abort under Interrupted database maintenance, then try again.")
    assert not coordinator._activation_path.exists()
    assert receipt.exists()
    assert not (tmp_path / ".sqlite-history-activation-intent.json").exists()


def test_import_clears_intent_after_success_and_preserves_lock_inode(tmp_path: Path) -> None:
    target = tmp_path / "workspaces" / "workspace" / "sqlite_backups"
    target.mkdir(parents=True)
    lock = target / "sqlite-operation.lock"
    lock.touch()
    inode = lock.stat().st_ino
    incoming = tmp_path / "incoming"
    catalog = incoming / "workspaces" / "workspace" / "sqlite_backups"
    catalog.mkdir(parents=True)
    (catalog / "manifest-v1.json").write_text("{}")
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())

    RuntimeHistoryTransfers(coordinator)._install_verified(tmp_path, incoming, "00000000-0000-4000-8000-000000000010")

    assert lock.stat().st_ino == inode
    assert (target / "manifest-v1.json").exists()
    assert not (tmp_path / ".sqlite-history-activation-intent.json").exists()


def test_import_clears_intent_after_install_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "activation-v1.json").write_text("{}")
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)

    def fail(*args: object) -> None:
        raise RuntimeError("install failed")

    monkeypatch.setattr(transfers, "_write_journal", fail)
    with pytest.raises(RuntimeError, match="install failed"):
        transfers._install_verified(tmp_path, incoming.parent, "00000000-0000-4000-8000-000000000010")
    assert not (tmp_path / ".sqlite-history-activation-intent.json").exists()


def test_activation_refuses_held_operation_lock(tmp_path: Path) -> None:
    lock = tmp_path / "workspaces" / "workspace" / "sqlite_backups" / "sqlite-operation.lock"
    lock.parent.mkdir(parents=True)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(HTTPException) as error:
            SqliteHistoryCoordinator(tmp_path, SimpleNamespace()).activate()
        detail: Any = error.value.detail
        assert detail["code"] == "restore_recovery_required"
    finally:
        os.close(fd)


def test_start_removes_both_stale_intents(tmp_path: Path) -> None:
    root_intent = tmp_path / ".sqlite-history-activation-intent.json"
    old_intent = tmp_path / "_sqlite_history" / "activation-intent.json"
    old_intent.parent.mkdir()
    root_intent.touch()
    old_intent.touch()
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())

    async def exercise() -> None:
        await coordinator.start()
        await coordinator.shutdown()

    asyncio.run(exercise())
    assert not root_intent.exists()
    assert not old_intent.exists()


def test_activation_removes_orphaned_preserved_copies(tmp_path: Path) -> None:
    preserved = tmp_path / "workspaces" / "workspace" / "sqlite_backups" / "legacy-restore-preserved"
    (preserved / "lease").mkdir(parents=True)
    (preserved / "lease" / "blob").write_bytes(b"orphan")
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    coordinator.activate()
    assert not preserved.exists()
    assert coordinator._active()


def test_import_refuses_legacy_marker_before_replacement(tmp_path: Path) -> None:
    history = tmp_path / "workspaces" / "workspace" / "sqlite_backups"
    history.mkdir(parents=True)
    marker = history / "sqlite-maintenance-intent.json"
    marker.write_text('{"lease_id":"lease","origin":"online"}')
    incoming = tmp_path / "incoming" / "workspaces" / "workspace" / "sqlite_backups"
    incoming.mkdir(parents=True)
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())

    with pytest.raises(HTTPException) as error:
        RuntimeHistoryTransfers(coordinator)._install_verified(tmp_path, tmp_path / "incoming", "00000000-0000-4000-8000-000000000010")
    detail: Any = error.value.detail
    assert detail["code"] == "restore_recovery_required"
    assert marker.exists()
    assert incoming.exists()


def test_activation_retains_preserved_copies_while_operation_lock_is_held(tmp_path: Path) -> None:
    history = tmp_path / "workspaces" / "workspace" / "sqlite_backups"
    preserved = history / "legacy-restore-preserved"
    preserved.mkdir(parents=True)
    (preserved / "blob").write_bytes(b"live")
    fd = os.open(history / "sqlite-operation.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(HTTPException) as error:
            SqliteHistoryCoordinator(tmp_path, SimpleNamespace()).activate()
        detail: Any = error.value.detail
        assert detail["code"] == "restore_recovery_required"
        assert (preserved / "blob").read_bytes() == b"live"
    finally:
        os.close(fd)


@pytest.mark.parametrize("legacy_state", ["marker", "receipt"])
def test_runtime_recovery_refuses_legacy_state(tmp_path: Path, legacy_state: str) -> None:
    root = tmp_path / "workspaces" / "workspace" / "sqlite_backups"
    root.mkdir(parents=True)
    marker = root / "sqlite-maintenance-intent.json"
    marker.write_text('{"lease_id":"lease","origin":"online"}' if legacy_state == "marker" else '{"lease_id":"lease","origin":"runtime"}')
    if legacy_state == "receipt":
        (root / "legacy-restore-recovery.json").write_text("{}")

    async def exercise() -> None:
        token = history_service._runtime_context.set(history_service._RuntimeHistoryContext(tmp_path, SimpleNamespace()))
        try:
            with pytest.raises(HTTPException) as error:
                async with history_service.sqlite_workspace_recovery("workspace", "lease"):
                    pytest.fail("legacy recovery must not enter v2")
            assert error.value.status_code == 409
            detail: Any = error.value.detail
            assert detail["code"] == "legacy_maintenance_active"
            assert "Interrupted database maintenance" in detail["message"]
            assert marker.exists()
        finally:
            history_service._runtime_context.reset(token)

    asyncio.run(exercise())


def test_activate_is_idempotent_with_later_legacy_marker(tmp_path: Path) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    coordinator.activate()
    marker = tmp_path / "workspaces" / "workspace" / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"lease_id":"lease","origin":"online"}')
    assert coordinator.activate()["active"] is True
    assert marker.exists()


def test_import_completion_does_not_rescan_after_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    transfer_id = "00000000-0000-4000-8000-000000000001"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "restic").mkdir()
    scheduled = Mock()
    monkeypatch.setattr(coordinator, "schedule_maintenance", scheduled, raising=False)

    def install(_transfer_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        marker = tmp_path / "workspaces" / "workspace" / "sqlite_backups" / "sqlite-maintenance-intent.json"
        marker.parent.mkdir(parents=True)
        marker.write_text('{"lease_id":"lease","origin":"online"}')
        return True

    monkeypatch.setattr(transfers, "_import_sync", install)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    assert transfers.import_receipt(transfer_id)["status"] == "completed"
    assert coordinator._active()
    scheduled.assert_called_once_with()


def test_import_observation_never_exposes_rollbackable_activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "activation-v1.json").write_text('{"version":2,"active":true}')
    write_journal = transfers._write_journal

    def fail_commit(payload: dict[str, object]) -> None:
        if payload["phase"] == "committed":
            assert not coordinator._active()
            assert coordinator.activation_state() == "activating"
            raise OSError("commit failed")
        write_journal(payload)

    monkeypatch.setattr(transfers, "_write_journal", fail_commit)
    with pytest.raises(OSError, match="commit failed"):
        transfers._install_verified(tmp_path, incoming.parent, "00000000-0000-4000-8000-000000000010", activate=True)
    assert not coordinator._active()
    assert coordinator.activation_state() == "inactive"


@pytest.mark.parametrize("persist_fails", [False, True])
def test_committed_journal_replays_required_activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persist_fails: bool) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    journal = transfers._journal_path()
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({"version": 1, "phase": "committed", "actions": [], "activation_required": True}))
    if persist_fails:
        monkeypatch.setattr(coordinator, "persist_activation", Mock(side_effect=OSError("failure")))
        with pytest.raises(OSError):
            transfers._recover_import_journal()
        assert journal.exists()
        assert not coordinator._active()
    else:
        transfers._recover_import_journal()
        assert coordinator._active()
        assert not journal.exists()


def test_old_committed_journal_does_not_activate(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    journal = transfers._journal_path()
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({"version": 1, "phase": "committed", "actions": []}))
    with caplog.at_level(logging.WARNING):
        transfers._recover_import_journal()
    assert not coordinator._active()
    assert "activation_required" in caplog.text


def test_import_publishes_activation_only_after_committed_journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "activation-v1.json").write_text('{"version":2,"active":true}')
    persist = coordinator.persist_activation

    def persist_after_commit() -> None:
        payload = json.loads(transfers._journal_path().read_text())
        assert payload["phase"] == "committed"
        assert payload["activation_required"] is True
        assert not coordinator._active()
        assert coordinator.activation_state() == "activating"
        persist()
        assert coordinator.activation_state() == "activating"

    monkeypatch.setattr(coordinator, "persist_activation", persist_after_commit)
    transfers._install_verified(tmp_path, incoming.parent, "00000000-0000-4000-8000-000000000010")
    assert coordinator.activation_state() == "active"


def test_existing_activation_is_not_observed_as_active_during_install(tmp_path: Path) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    coordinator.activate()
    journal = tmp_path / "_sqlite_history" / "transfers" / "import-journal.json"
    journal.parent.mkdir(parents=True)
    journal.write_text('{"version":1,"phase":"installing","actions":[]}')
    assert coordinator._active()
    assert coordinator.activation_state() == "activating"


def test_committed_import_pending_recovery_then_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    transfer_id = "00000000-0000-4000-8000-000000000002"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "restic").mkdir()
    persist = coordinator.persist_activation
    monkeypatch.setattr(coordinator, "persist_activation", Mock(side_effect=OSError("unavailable")))

    def install(_transfer_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(transfers, "_import_sync", install)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    assert transfers.import_receipt(transfer_id)["status"] == "recovery_pending"
    assert transfers.import_receipt(transfer_id)["commit_state"] == "committed"
    assert transfers.import_receipt(transfer_id)["message"] == (
        "Runtime SQLite history was imported, but activation didn't finish. Restart the runtime to finish activation."
    )
    assert coordinator.activation_state() == "activating"
    transfers._fail_orphaned_receipts()
    assert transfers.import_receipt(transfer_id)["status"] == "recovery_pending"

    monkeypatch.setattr(coordinator, "persist_activation", persist)
    asyncio.run(transfers.start())
    assert coordinator.activation_state() == "active"
    assert transfers.import_receipt(transfer_id)["status"] == "completed"


def test_committed_import_recovers_in_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    transfer_id = "00000000-0000-4000-8000-000000000003"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "restic").mkdir()
    persist = coordinator.persist_activation
    calls = 0

    def retry_persist() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("once")
        persist()

    monkeypatch.setattr(coordinator, "persist_activation", retry_persist)

    def install(_transfer_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(transfers, "_import_sync", install)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    assert transfers.import_receipt(transfer_id)["status"] == "completed"
    assert coordinator._active()
    assert calls == 2


def test_completed_replay_receipt_survives_journal_cleanup_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    transfer_id = "00000000-0000-4000-8000-000000000004"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "restic").mkdir()
    persist = coordinator.persist_activation
    calls = 0

    def retry_persist() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("once")
        persist()

    def fail_after_unlink() -> None:
        transfers._journal_path().unlink()
        raise OSError("directory fsync failed")

    def install(_transfer_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(coordinator, "persist_activation", retry_persist)
    monkeypatch.setattr(transfers, "_clear_journal", fail_after_unlink)
    monkeypatch.setattr(transfers, "_import_sync", install)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    assert transfers.import_receipt(transfer_id)["status"] == "completed"


@pytest.mark.parametrize("code", ["restore_recovery_required", "runtime_history_cutover_in_progress", "legacy_maintenance_active", "unknown"])
def test_import_refusal_receipt_preserves_only_known_public_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    transfer_id = "00000000-0000-4000-8000-000000000005"
    error = HTTPException(status_code=409, detail={"code": code, "message": "public guidance", "secret": "do not expose"})
    monkeypatch.setattr(transfers, "_import_sync", Mock(side_effect=error))
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    receipt = transfers.import_receipt(transfer_id)
    assert receipt["status"] == "failed"
    if code == "unknown":
        assert "error" not in receipt
    else:
        assert receipt["error"] == {"code": code, "message": "public guidance"}
    assert "secret" not in json.dumps(receipt)


def test_cutover_lock_refusal_has_message(tmp_path: Path) -> None:
    lock = tmp_path / ".sqlite-history-activation.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(HTTPException) as error:
            SqliteHistoryCoordinator(tmp_path, SimpleNamespace()).activate()
        detail: Any = error.value.detail
        assert detail["code"] == "runtime_history_cutover_in_progress"
        assert detail["message"] == "Database history is being upgraded. Try again in a moment."
    finally:
        os.close(fd)


def test_normal_import_completed_before_journal_unlink_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    transfer_id = "00000000-0000-4000-8000-000000000006"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    incoming.mkdir(parents=True)
    (incoming / "restic").mkdir()

    def fail_after_unlink() -> None:
        transfers._journal_path().unlink()
        raise OSError("journal directory fsync failed")

    def install(_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(transfers, "_clear_journal", fail_after_unlink)
    monkeypatch.setattr(transfers, "_import_sync", install)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    assert transfers.import_receipt(transfer_id)["status"] == "completed"


@pytest.mark.parametrize("phase,activation_required", [([], True), ("committed", "true")])
def test_malformed_journal_fails_closed_and_survives_replay(tmp_path: Path, phase: object, activation_required: object) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    journal = transfers._journal_path()
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({"version": 1, "phase": phase, "activation_required": activation_required, "actions": []}))
    with pytest.raises(HTTPException) as error:
        coordinator.activation_state()
    assert error.value.status_code == 503
    (tmp_path / ".sqlite-history-activation-intent.json").touch()
    with pytest.raises(HTTPException) as intent_error:
        coordinator.activation_state()
    assert intent_error.value.status_code == 503
    (tmp_path / ".sqlite-history-activation-intent.json").unlink()
    with pytest.raises(RuntimeError):
        transfers._recover_import_journal()
    assert journal.exists()


def test_install_syncs_rename_parents_before_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    incoming = tmp_path / "incoming" / "_sqlite_history"
    (incoming / "restic").mkdir(parents=True)
    synced: set[Path] = set()
    sync = transfers._fsync_directory
    write = transfers._write_journal

    def record_sync(path: Path) -> None:
        synced.add(path)
        sync(path)

    def check_commit(payload: dict[str, Any]) -> None:
        if payload["phase"] == "committed":
            assert {incoming, tmp_path / "_sqlite_history"} <= synced
        write(payload)

    monkeypatch.setattr(transfers, "_fsync_directory", record_sync)
    monkeypatch.setattr(transfers, "_write_journal", check_commit)
    transfers._install_verified(tmp_path, incoming.parent, "00000000-0000-4000-8000-000000000007")


def test_rollback_syncs_restored_parent_before_journal_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    live = tmp_path / "_sqlite_history"
    (live / "restic").mkdir(parents=True)
    incoming = tmp_path / "incoming" / "_sqlite_history"
    (incoming / "restic").mkdir(parents=True)
    sync = transfers._fsync_directory
    clear = transfers._clear_journal
    synced: set[Path] = set()

    def record_sync(path: Path) -> None:
        synced.add(path)
        sync(path)

    def fail_commit(payload: dict[str, Any]) -> None:
        if payload["phase"] == "committed":
            synced.clear()
            raise OSError("commit failure")
        original_write(payload)

    def check_clear() -> None:
        assert live in synced
        clear()

    original_write = transfers._write_journal
    monkeypatch.setattr(transfers, "_fsync_directory", record_sync)
    monkeypatch.setattr(transfers, "_write_journal", fail_commit)
    monkeypatch.setattr(transfers, "_clear_journal", check_clear)
    with pytest.raises(OSError, match="commit failure"):
        transfers._install_verified(tmp_path, incoming.parent, "00000000-0000-4000-8000-000000000008")


def test_extract_fsyncs_file_before_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "bundle.tar"
    with tarfile.open(bundle, "w") as archive:
        member = tarfile.TarInfo("file")
        member.size = 4
        archive.addfile(member, io.BytesIO(b"data"))
    destination = tmp_path / "out"
    destination.mkdir()
    real_fsync = os.fsync
    synced_files: list[int] = []

    def record_fsync(fd: int) -> None:
        if stat.S_ISREG(os.fstat(fd).st_mode):
            synced_files.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", record_fsync)
    RuntimeHistoryTransfers._safe_extract(bundle, destination)
    assert (destination / "file").read_bytes() == b"data"
    assert len(synced_files) == 1


def test_start_completes_accepted_receipt_for_committed_journal(tmp_path: Path) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    transfer_id = "00000000-0000-4000-8000-000000000009"
    transfers._write_receipt("imports", transfer_id, {"import_id": transfer_id, "status": "accepted"})
    transfers._write_journal({"version": 1, "phase": "committed", "activation_required": True, "actions": [], "transfer_id": transfer_id})
    asyncio.run(transfers.start())
    assert transfers.import_receipt(transfer_id)["status"] == "completed"
    assert not transfers._journal_path().exists()


def test_postcommit_journal_read_error_never_reports_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, SimpleNamespace())
    transfers = RuntimeHistoryTransfers(coordinator)
    transfer_id = "00000000-0000-4000-8000-000000000011"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    (incoming / "restic").mkdir(parents=True)
    persist = coordinator.persist_activation
    read = Path.read_text

    def fail_persist() -> None:
        raise OSError("activation failure")

    def fail_journal_read(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == transfers._journal_path():
            raise OSError("journal read failure")
        return read(path, *args, **kwargs)

    def install(_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(coordinator, "persist_activation", fail_persist)
    monkeypatch.setattr(transfers, "_import_sync", install)
    monkeypatch.setattr(Path, "read_text", fail_journal_read)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    assert transfers.import_receipt(transfer_id)["status"] == "recovery_pending"
    assert transfers.import_receipt(transfer_id)["commit_state"] == "committed"
    asyncio.run(transfers.start())
    assert transfers.import_receipt(transfer_id)["status"] != "failed"
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(coordinator, "persist_activation", persist)
    asyncio.run(transfers.start())
    assert transfers.import_receipt(transfer_id)["status"] == "completed"


def test_partial_rollback_receipt_resolves_failed_on_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    transfer_id = "00000000-0000-4000-8000-000000000013"
    live = tmp_path / "_sqlite_history" / "restic"
    live.mkdir(parents=True)
    (live / "old").write_text("old")
    incoming = tmp_path / "incoming" / "_sqlite_history"
    (incoming / "restic").mkdir(parents=True)
    replace = os.replace
    calls = 0

    def fail_renames(source: Any, target: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal calls
        if Path(source) == incoming / "restic" or (Path(target) == live and ".before-import-" in str(source)):
            calls += 1
            raise OSError("install or rollback failed")
        replace(source, target, *args, **kwargs)

    def install(_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(os, "replace", fail_renames)
    monkeypatch.setattr(transfers, "_import_sync", install)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    receipt = transfers.import_receipt(transfer_id)
    assert receipt["status"] == "rollback_pending"
    assert "rollback didn't finish" in receipt["message"]
    assert calls == 2
    monkeypatch.setattr(os, "replace", replace)
    asyncio.run(transfers.start())
    assert transfers.import_receipt(transfer_id)["status"] == "failed"
    assert (live / "old").read_text() == "old"


def test_unreadable_commit_outcome_is_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    transfer_id = "00000000-0000-4000-8000-000000000014"
    incoming = tmp_path / "incoming" / "_sqlite_history"
    (incoming / "restic").mkdir(parents=True)
    write = transfers._write_journal
    read = Path.read_text

    def fail_commit(payload: dict[str, Any]) -> None:
        if payload["phase"] == "committed":
            raise OSError("commit uncertain")
        write(payload)

    def fail_journal_read(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == transfers._journal_path():
            raise OSError("unreadable")
        return read(path, *args, **kwargs)

    def install(_id: str, _metadata: dict[str, object]) -> bool:
        transfers._install_verified(tmp_path, incoming.parent, transfer_id, activate=True)
        return True

    monkeypatch.setattr(transfers, "_write_journal", fail_commit)
    monkeypatch.setattr(transfers, "_import_sync", install)
    monkeypatch.setattr(Path, "read_text", fail_journal_read)
    lock = transfers._acquire_transfer_lock("imports", transfer_id)
    asyncio.run(transfers._run_import(transfer_id, {}, lock))
    receipt = transfers.import_receipt(transfer_id)
    assert receipt["status"] == "recovery_pending"
    assert receipt["commit_state"] == "unknown"


def test_malformed_journal_never_fails_orphaned_import(tmp_path: Path) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    transfer_id = "00000000-0000-4000-8000-000000000015"
    transfers._write_receipt("imports", transfer_id, {"import_id": transfer_id, "status": "accepted"})
    transfers._journal_path().write_text('{"phase":"installing"}')
    transfers._fail_orphaned_receipts()
    assert transfers.import_receipt(transfer_id)["status"] == "accepted"


def test_restart_preserves_pending_receipt_on_journal_metadata_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    transfer_id = "00000000-0000-4000-8000-000000000016"
    transfers._write_receipt("imports", transfer_id, {"import_id": transfer_id, "status": "recovery_pending", "commit_state": "committed"})
    transfers._write_journal({"version": 1, "phase": "committed", "activation_required": True, "actions": [], "transfer_id": transfer_id})
    original_lstat = os.lstat

    def fail_journal_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if Path(path) == transfers._journal_path():
            raise OSError(errno.EIO, "journal metadata unavailable")
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fail_journal_lstat)
    asyncio.run(transfers.start())
    assert transfers.import_receipt(transfer_id)["status"] == "recovery_pending"
    monkeypatch.setattr(os, "lstat", original_lstat)
    asyncio.run(transfers.start())
    assert transfers.import_receipt(transfer_id)["status"] == "completed"


def test_nested_and_new_destination_directories_synced_before_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    incoming = tmp_path / "incoming"
    shard = incoming / "_sqlite_history" / "restic" / "data" / "shard"
    shard.mkdir(parents=True)
    (shard / "pack").write_bytes(b"data")
    catalog = incoming / "workspaces" / "ws" / "sqlite_backups"
    catalog.mkdir(parents=True)
    synced: set[Path] = set()
    sync = transfers._fsync_directory
    write = transfers._write_journal

    def record(path: Path) -> None:
        synced.add(path)
        sync(path)

    def check(payload: dict[str, Any]) -> None:
        if payload["phase"] == "committed":
            assert shard in synced
            assert tmp_path / "workspaces" in synced
            assert tmp_path in synced
        write(payload)

    monkeypatch.setattr(transfers, "_fsync_directory", record)
    monkeypatch.setattr(transfers, "_write_journal", check)
    transfers._install_verified(tmp_path, incoming, "00000000-0000-4000-8000-000000000012")


def test_rollback_retry_resyncs_parent_after_backup_was_consumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transfers = RuntimeHistoryTransfers(SqliteHistoryCoordinator(tmp_path, SimpleNamespace()))
    target = tmp_path / "target"
    backup = tmp_path / "backup"
    target.write_text("new")
    backup.write_text("old")
    sync = transfers._fsync_directory
    clear = transfers._clear_journal
    calls = 0

    def fail_once(path: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("first fsync failed")
        sync(path)

    def check_clear() -> None:
        assert calls >= 2
        clear()

    monkeypatch.setattr(transfers, "_fsync_directory", fail_once)
    monkeypatch.setattr(transfers, "_clear_journal", check_clear)
    transfers._journal_path().parent.mkdir(parents=True)
    transfers._journal_path().write_text(
        json.dumps({"version": 1, "phase": "installing", "actions": [{"target": "target", "backup": "backup", "had_existing": True}]})
    )
    with pytest.raises(RuntimeError):
        transfers._recover_import_journal()
    assert transfers._journal_path().exists()
    transfers._recover_import_journal()
    assert calls >= 2
    assert not transfers._journal_path().exists()
    assert target.read_text() == "old"
