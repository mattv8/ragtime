import asyncio
import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from ragtime.userspace import sqlite_history, sqlite_runtime
from ragtime.userspace.service import UserSpaceService
from runtime.worker.sqlite_history.coordinator import SqliteHistoryCoordinator


def test_receipt_roundtrip_verifies_all_before_idempotent_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    db = root / ".ragtime" / "db"
    db.mkdir(parents=True)
    (db / "a.sqlite3").write_bytes(b"live-a")
    (db / "b.sqlite3").write_bytes(b"live-b")
    monkeypatch.setattr(
        sqlite_history.SqliteHistoryService,
        "_capture_confined",
        lambda source, name, dest, output: shutil.copyfile(source / ".ragtime" / "db" / name, dest / output),
    )
    receipt = sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", root, ["a.sqlite3", "b.sqlite3"])
    assert sqlite_runtime.read_legacy_restore_receipt("workspace") == receipt
    receipt_path = root.parent / "sqlite_backups" / "legacy-restore-recovery.json"
    preserved_dir = root.parent / "sqlite_backups" / "legacy-restore-preserved" / "lease"
    assert receipt_path.stat().st_mode & 0o777 == 0o600
    assert preserved_dir.stat().st_mode & 0o777 == 0o700
    assert (preserved_dir / "blobs" / "a.sqlite3").stat().st_mode & 0o777 == 0o600
    marker = receipt_path.parent / "sqlite-maintenance-intent.json"
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "origin": "offline"}))

    async def access_recovery() -> None:
        async with sqlite_runtime.sqlite_workspace_recovery("workspace", "lease"):
            async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True, recovery_receipt=receipt) as recovered_root:
                assert recovered_root == root

    asyncio.run(access_recovery())
    (db / "a.sqlite3").write_bytes(b"historical")
    (db / "b.sqlite3").write_bytes(b"historical")
    preserved = root.parent / "sqlite_backups" / "legacy-restore-preserved" / "lease" / "blobs" / "b.sqlite3"
    preserved.write_bytes(b"corrupt")
    with pytest.raises(sqlite_runtime.LegacyRestoreReceiptError):
        sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    assert (db / "a.sqlite3").read_bytes() == b"historical"
    preserved.write_bytes(b"live-b")
    sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    assert (db / "a.sqlite3").read_bytes() == b"live-a"
    assert (db / "b.sqlite3").read_bytes() == b"live-b"
    sqlite_runtime.clear_legacy_restore_receipt(receipt)
    assert sqlite_runtime.read_legacy_restore_receipt("workspace") is None
    assert not preserved_dir.exists()


def test_malformed_receipt_and_maintenance_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    root.mkdir(parents=True)
    marker = root.parent / "sqlite_backups" / "legacy-restore-recovery.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"version": 1}))
    with pytest.raises(sqlite_runtime.LegacyRestoreReceiptError):
        sqlite_runtime.read_legacy_restore_receipt("workspace")

    async def exercise() -> None:
        with pytest.raises(HTTPException) as error:
            async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True):
                pass
        assert error.value.status_code == 409
        assert isinstance(error.value.detail, dict)
        assert cast(dict[str, str], error.value.detail)["code"] == "restore_recovery_required"
        assert (
            cast(dict[str, str], error.value.detail)["message"]
            == "A previous restore didn't finish. In Database history, choose Abort under Interrupted database maintenance, then try again."
        )

    asyncio.run(exercise())


def test_receipt_publish_failure_never_exposes_partial_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    root.mkdir(parents=True)
    monkeypatch.setattr(sqlite_runtime.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("interrupted")))
    with pytest.raises(OSError):
        sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", root, [])
    assert sqlite_runtime.read_legacy_restore_receipt("workspace") is None
    assert not list((root.parent / "sqlite_backups").glob("*.tmp"))


def test_receipt_rejects_symlink_and_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    history = tmp_path / "_userspace" / "workspaces" / "workspace" / "sqlite_backups"
    history.mkdir(parents=True)
    receipt_path = history / "legacy-restore-recovery.json"
    receipt_path.symlink_to(tmp_path / "missing")
    with pytest.raises(sqlite_runtime.LegacyRestoreReceiptError):
        sqlite_runtime.read_legacy_restore_receipt("workspace")
    receipt_path.unlink()
    receipt_path.write_text(
        json.dumps(
            {
                "version": 1,
                "workspace_id": "workspace",
                "lease_id": "lease",
                "created_at": "2026-01-01T00:00:00+00:00",
                "container_instance": None,
                "databases": [
                    {
                        "relative_path": ".ragtime/db/../outside",
                        "preserved_path": "legacy-restore-preserved/lease/../outside",
                        "sha256": "0" * 64,
                        "size_bytes": 0,
                    }
                ],
            }
        )
    )
    with pytest.raises(sqlite_runtime.LegacyRestoreReceiptError):
        sqlite_runtime.read_legacy_restore_receipt("workspace")


def test_close_git_rejects_negative_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    async def request(*args: object, **kwargs: object) -> dict[str, object]:
        return {"drained": False, "lease_known": True}

    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)

    async def exercise() -> None:
        with pytest.raises(HTTPException) as error:
            await sqlite_runtime.close_legacy_restore_git("workspace", "lease", container_instance="instance")
        assert isinstance(error.value.detail, dict)
        assert cast(dict[str, str], error.value.detail)["code"] == "restore_recovery_required"
        assert cast(dict[str, str], error.value.detail)["message"] == (
            "Ragtime couldn't confirm the restore stopped, so your live databases were kept. Try Abort again in a minute. "
            "If it keeps failing, ask an administrator to restart the workspace runtime."
        )

    asyncio.run(exercise())


@pytest.mark.parametrize("lease_known", [True, False])
@pytest.mark.parametrize("v2_active", [False, True])
def test_recovery_refuses_uncertain_then_restores_live_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lease_known: bool, v2_active: bool
) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    db = root / ".ragtime" / "db"
    db.mkdir(parents=True)
    database = db / "live.sqlite3"
    database.write_bytes(b"live")
    monkeypatch.setattr(
        sqlite_history.SqliteHistoryService,
        "_capture_confined",
        lambda source, name, dest, output: shutil.copyfile(source / ".ragtime" / "db" / name, dest / output),
    )
    receipt = sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", root, ["live.sqlite3"], container_instance="old-instance")
    marker = root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "origin": "online", "state": "active"}))
    database.write_bytes(b"historical")
    calls: list[tuple[str, str]] = []
    drained = False

    async def request(method: str, path: str, **kwargs: object) -> dict[str, object]:
        calls.append((method, path))
        if path.endswith("/close-git"):
            assert kwargs["json_payload"] == {"container_instance": "old-instance"}
            return {"drained": drained, "lease_known": lease_known}
        return {}

    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
    history = sqlite_history.SqliteHistoryService(lambda _workspace: root)
    monkeypatch.setattr(history, "runtime_history_active", lambda: asyncio.sleep(0, result=v2_active))

    async def exercise() -> None:
        nonlocal drained
        with pytest.raises(HTTPException) as error:
            await history.recover_operation("workspace", "lease", action="abort")
        assert error.value.status_code == 409
        assert sqlite_runtime.read_legacy_restore_receipt("workspace") == receipt
        assert database.read_bytes() == b"historical"
        assert marker.exists()
        drained = True
        preserved = root.parent / "sqlite_backups" / "legacy-restore-preserved" / "lease" / "blobs" / "live.sqlite3"
        preserved.write_bytes(b"corrupt")
        with pytest.raises(HTTPException) as mismatch:
            await history.recover_operation("workspace", "lease", action="abort")
        assert mismatch.value.status_code == 409
        assert database.read_bytes() == b"historical"
        preserved.write_bytes(b"live")
        clear = sqlite_history.clear_legacy_restore_receipt

        def interrupted_clear(_receipt: sqlite_runtime.LegacyRestoreReceipt) -> None:
            raise OSError("interrupted before receipt deletion")

        monkeypatch.setattr(sqlite_history, "clear_legacy_restore_receipt", interrupted_clear)
        with pytest.raises(OSError):
            await history.recover_operation("workspace", "lease", action="abort")
        assert database.read_bytes() == b"live"
        assert sqlite_runtime.read_legacy_restore_receipt("workspace") == receipt
        assert marker.exists()
        monkeypatch.setattr(sqlite_history, "clear_legacy_restore_receipt", clear)
        result = await history.recover_operation("workspace", "lease", action="abort")
        assert result["status"] == "aborted"
        assert database.read_bytes() == b"live"
        assert not marker.exists()
        assert sqlite_runtime.read_legacy_restore_receipt("workspace") is None
        assert any(method == "DELETE" for method, _ in calls)

    asyncio.run(exercise())


def test_runtime_cutover_rejects_pending_legacy_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    runtime_root = tmp_path / "_userspace"
    files = runtime_root / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", files, [])
    coordinator = SqliteHistoryCoordinator(runtime_root, Mock())
    with pytest.raises(HTTPException) as error:
        coordinator.activate()
    assert error.value.status_code == 409
    assert isinstance(error.value.detail, dict)
    assert cast(dict[str, str], error.value.detail)["code"] == "restore_recovery_required"

    history = sqlite_history.SqliteHistoryService(lambda _: files)
    monkeypatch.setattr(history, "runtime_history_active", AsyncMock(return_value=True))
    monkeypatch.setattr(history, "_runtime_history_request", AsyncMock())
    monkeypatch.setattr(sqlite_history, "get_sqlite_history_service", lambda: history)

    async def exercise() -> None:
        with pytest.raises(HTTPException) as restore_error:
            async with UserSpaceService()._guarded_code_restore("workspace"):
                pass
        assert isinstance(restore_error.value.detail, dict)
        assert cast(dict[str, str], restore_error.value.detail)["code"] == "restore_recovery_required"
        with pytest.raises(HTTPException) as recovery_error:
            await history.recover_operation("workspace", "lease", action="abort")
        assert isinstance(recovery_error.value.detail, dict)
        assert cast(dict[str, str], recovery_error.value.detail)["code"] == "restore_recovery_required"
        history._runtime_history_request.assert_not_awaited()

    asyncio.run(exercise())


def test_activation_observation_reports_intent(tmp_path: Path) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, Mock())
    assert coordinator.activation_state() == "inactive"
    intent = tmp_path / ".sqlite-history-activation-intent.json"
    intent.write_text("{}")
    assert coordinator.activation_state() == "activating"
    assert coordinator._active() is False
    activation = tmp_path / "_sqlite_history" / "activation-v1.json"
    activation.parent.mkdir()
    activation.write_text('{"version": 2, "active": true}')
    assert coordinator.activation_state() == "activating"
    intent.unlink()
    assert coordinator.activation_state() == "active"


def test_start_clears_stale_activation_intent(tmp_path: Path) -> None:
    coordinator = SqliteHistoryCoordinator(tmp_path, Mock())
    intent = tmp_path / "_sqlite_history" / "activation-intent.json"
    intent.parent.mkdir()
    intent.write_text("{}")
    coordinator._bootstrap = Mock(start=AsyncMock(), shutdown=AsyncMock())
    coordinator._transfers = Mock(start=AsyncMock(), shutdown=AsyncMock())

    async def exercise() -> None:
        await coordinator.start()
        assert not intent.exists()
        assert coordinator.activation_state() == "inactive"
        await coordinator.shutdown()

    asyncio.run(exercise())


def test_offline_cutover_observes_shared_activation_intent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_history, "runtime_manager_enabled", lambda: False)
    intent = tmp_path / "_userspace" / ".sqlite-history-activation-intent.json"
    intent.parent.mkdir(parents=True)
    intent.write_text("{}")
    assert asyncio.run(sqlite_history.SqliteHistoryService.runtime_history_cutover_in_progress())


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        (None, False),
        ('{"phase":"installing"}', True),
        ('{"phase":"committed","activation_required":true}', True),
        ('{"phase":"committed","activation_required":false}', False),
        ("{bad", True),
        ('{"phase":"committed","activation_required":"yes"}', True),
    ],
)
def test_import_journal_blocks_local_cutover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: str | None, expected: bool) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: False)
    monkeypatch.setattr(sqlite_history, "runtime_manager_enabled", lambda: False)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    journal = tmp_path / "_userspace" / "_sqlite_history" / "transfers" / "import-journal.json"
    if contents is not None:
        journal.parent.mkdir(parents=True)
        journal.write_text(contents)
    assert asyncio.run(sqlite_history.SqliteHistoryService.runtime_history_cutover_in_progress()) is expected

    async def exercise() -> None:
        if expected:
            with pytest.raises(HTTPException) as error:
                async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True):
                    pytest.fail("pending import must block maintenance")
            assert isinstance(error.value.detail, dict)
            assert cast(dict[str, str], error.value.detail)["code"] == "runtime_history_cutover_in_progress"
        else:
            async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True):
                pass

    asyncio.run(exercise())


@pytest.mark.parametrize("journal_state", ["absent", "installing", "committed", "malformed", "unreadable", "array_phase", "string_required"])
def test_offline_catalog_writers_observe_import_journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal_state: str) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_history, "runtime_manager_enabled", lambda: False)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    history = sqlite_history.SqliteHistoryService(lambda _: files)
    root = files.parent / "sqlite_backups"
    history._save(root, {"version": 1, "workspace_id": "workspace", "backups": [{"id": "backup"}], "previews": {}, "operations": {}})
    journal = tmp_path / "_userspace" / "_sqlite_history" / "transfers" / "import-journal.json"
    if journal_state != "absent":
        journal.parent.mkdir(parents=True)
        if journal_state == "unreadable":
            journal.mkdir()
        else:
            journal.write_text(
                {
                    "installing": '{"phase":"installing"}',
                    "committed": '{"phase":"committed","activation_required":true}',
                    "malformed": "{bad",
                    "array_phase": '{"phase":["installing"]}',
                    "string_required": '{"phase":"installing","activation_required":"true"}',
                }[journal_state]
            )

    async def exercise() -> None:
        if journal_state == "absent":
            assert await history.capture_workspace_databases("workspace", trigger="manual", files_dir=files) == []
            await history.delete("workspace", "backup")
            assert history._load(root, "workspace")["backups"] == []
            return
        for operation in (
            lambda: history.capture_workspace_databases("workspace", trigger="manual", files_dir=files),
            lambda: history.delete("workspace", "backup"),
        ):
            with pytest.raises(HTTPException) as error:
                await operation()
            assert error.value.status_code == 409
            assert error.value.detail == {
                "code": "runtime_history_cutover_in_progress",
                "message": "Database history is being upgraded. Try again in a moment.",
            }
        assert history._load(root, "workspace")["backups"] == [{"id": "backup"}]

    asyncio.run(exercise())


def test_online_observation_503_refuses_legacy_catalog_writers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_history, "runtime_manager_enabled", lambda: True)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    history = sqlite_history.SqliteHistoryService(lambda _: files)
    monkeypatch.setattr(
        sqlite_history.SqliteHistoryService,
        "_runtime_history_request",
        AsyncMock(side_effect=HTTPException(status_code=503, detail="activation state unavailable")),
    )

    async def exercise() -> None:
        for operation in (
            lambda: history.capture_workspace_databases("workspace", trigger="manual", files_dir=files),
            lambda: history.delete("workspace", "backup"),
        ):
            with pytest.raises(HTTPException) as error:
                await operation()
            assert error.value.status_code == 503
        assert not (files.parent / "sqlite_backups").exists()

    asyncio.run(exercise())


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("activation_path", [".sqlite-history-activation-intent.json", "_sqlite_history/activation-v1.json"])
def test_maintenance_checks_activation_after_marker_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, online: bool, activation_path: str) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: online)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    marker = files.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    original_claim = sqlite_runtime._claim_marker

    def claim_then_activate(path: Path, payload: dict[str, object]) -> None:
        original_claim(path, payload)
        assert marker.exists()
        activation = tmp_path / "_userspace" / activation_path
        activation.parent.mkdir(parents=True, exist_ok=True)
        activation.write_text("{}")

    monkeypatch.setattr(sqlite_runtime, "_claim_marker", claim_then_activate)
    request = AsyncMock(return_value={"authoritative_root": str(files)})
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)

    async def exercise() -> None:
        with pytest.raises(HTTPException) as error:
            async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True):
                pytest.fail("maintenance must not be admitted")
        assert error.value.status_code == 409
        assert isinstance(error.value.detail, dict)
        assert cast(dict[str, str], error.value.detail)["code"] == "runtime_history_cutover_in_progress"
        assert cast(dict[str, str], error.value.detail)["message"] == "Database history is being upgraded. Try again in a moment."
        assert not marker.exists()
        request.assert_not_awaited()

    asyncio.run(exercise())


def test_marker_only_abort_drains_and_releases_even_when_v2_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    marker = files.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "origin": "online", "state": "active"}))
    calls: list[str] = []
    drained = False

    async def request(method: str, path: str, **kwargs: object) -> dict[str, object]:
        calls.append("close" if path.endswith("/close-git") else method)
        if path.endswith("/close-git"):
            return {"drained": drained, "lease_known": True}
        return {}

    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
    history = sqlite_history.SqliteHistoryService(lambda _: files)
    monkeypatch.setattr(history, "runtime_history_active", AsyncMock(return_value=True))
    remote = AsyncMock()
    monkeypatch.setattr(history, "_runtime_history_request", remote)

    async def exercise() -> None:
        nonlocal drained
        with pytest.raises(HTTPException) as error:
            await history.recover_operation("workspace", "lease", action="abort")
        assert error.value.status_code == 503
        assert isinstance(error.value.detail, dict)
        assert cast(dict[str, str], error.value.detail)["code"] == "restore_recovery_required"
        assert calls == ["close"]
        assert marker.exists()
        drained = True
        result = await history.recover_operation("workspace", "lease", action="abort")
        assert result["status"] == "aborted"
        assert calls == ["close", "close", "DELETE"]
        assert not marker.exists()
        remote.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.parametrize("state", ["acquiring", "active"])
def test_marker_only_abort_releases_unknown_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    marker = files.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "origin": "online", "state": state}))
    calls: list[str] = []

    async def request(method: str, path: str, **kwargs: object) -> dict[str, object]:
        calls.append("close" if path.endswith("/close-git") else method)
        assert marker.exists()
        return {"drained": False, "lease_known": False} if path.endswith("/close-git") else {}

    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
    history = sqlite_history.SqliteHistoryService(lambda _: files)
    result = asyncio.run(history.recover_operation("workspace", "lease", action="abort"))
    assert result["status"] == "aborted"
    assert calls == ["close", "DELETE"]
    assert not marker.exists()


def test_receipt_recovery_rejects_unknown_lease_without_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    receipt = sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", files, [])
    marker = files.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "origin": "online", "state": "active"}))
    request = AsyncMock(return_value={"drained": False, "lease_known": False})
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
    history = sqlite_history.SqliteHistoryService(lambda _: files)
    with pytest.raises(HTTPException) as error:
        asyncio.run(history.recover_operation("workspace", "lease", action="abort"))
    assert isinstance(error.value.detail, dict)
    assert cast(dict[str, str], error.value.detail)["code"] == "restore_recovery_required"
    assert marker.exists()
    assert sqlite_runtime.read_legacy_restore_receipt("workspace") == receipt
    assert request.await_count == 1


@pytest.mark.parametrize("v2_active", [False, True])
def test_abort_reads_receipt_after_exclusive_recovery_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, v2_active: bool) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: False)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    marker = files.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "origin": "offline"}))
    real_recovery = sqlite_history.sqlite_workspace_recovery

    @asynccontextmanager
    async def appear_before_lock(workspace_id: str, lease_id: str):
        sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", files, [])
        async with real_recovery(workspace_id, lease_id):
            yield

    monkeypatch.setattr(sqlite_history, "sqlite_workspace_recovery", appear_before_lock)
    history = sqlite_history.SqliteHistoryService(lambda _: files)
    monkeypatch.setattr(history, "runtime_history_active", AsyncMock(return_value=v2_active))
    remote = AsyncMock()
    monkeypatch.setattr(history, "_runtime_history_request", remote)
    result = asyncio.run(history.recover_operation("workspace", "lease", action="abort"))
    assert result["status"] == "aborted"
    assert not marker.exists()
    assert sqlite_runtime.read_legacy_restore_receipt("workspace") is None
    remote.assert_not_awaited()


def test_cutover_after_receipt_aborts_without_git_and_releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    files = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    files.mkdir(parents=True)
    calls: list[str] = []

    async def request(method: str, path: str, **kwargs: object) -> dict[str, object]:
        calls.append(method)
        return {"authoritative_root": str(files)} if method == "POST" else {}

    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
    monkeypatch.setattr(sqlite_history, "runtime_manager_enabled", lambda: True)
    coordinator = SqliteHistoryCoordinator(tmp_path / "_userspace", Mock())
    intent = tmp_path / "_userspace" / ".sqlite-history-activation-intent.json"

    async def observation(*args: object, **kwargs: object) -> dict[str, object]:
        assert sqlite_runtime.read_legacy_restore_receipt("workspace") is not None
        intent.write_text("{}")
        return {"state": coordinator.activation_state(), "active": coordinator._active()}

    monkeypatch.setattr(sqlite_history.SqliteHistoryService, "_runtime_history_request", observation)
    history = Mock(
        runtime_history_active=AsyncMock(return_value=False),
        runtime_history_cutover_in_progress=sqlite_history.SqliteHistoryService.runtime_history_cutover_in_progress,
        capture_workspace_databases=AsyncMock(),
    )
    monkeypatch.setattr(sqlite_history, "get_sqlite_history_service", lambda: history)

    async def exercise() -> None:
        with pytest.raises(HTTPException) as error:
            async with UserSpaceService()._guarded_code_restore("workspace"):
                pytest.fail("Git must not run")
        assert isinstance(error.value.detail, dict)
        assert cast(dict[str, str], error.value.detail)["code"] == "runtime_history_cutover_in_progress"
        assert calls == ["POST", "DELETE"]
        assert sqlite_runtime.read_legacy_restore_receipt("workspace") is None
        assert not (files.parent / "sqlite_backups" / "sqlite-maintenance-intent.json").exists()

    asyncio.run(exercise())


def _preserve_two_databases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[sqlite_runtime.LegacyRestoreReceipt, Path, Path]:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    db = root / ".ragtime" / "db"
    db.mkdir(parents=True)
    (db / "a.sqlite3").write_bytes(b"live-a")
    (db / "b.sqlite3").write_bytes(b"live-b")
    monkeypatch.setattr(
        sqlite_history.SqliteHistoryService,
        "_capture_confined",
        lambda source, name, dest, output: shutil.copyfile(source / ".ragtime" / "db" / name, dest / output),
    )
    receipt = sqlite_runtime.preserve_legacy_restore_databases("workspace", "lease", root, ["a.sqlite3", "b.sqlite3"])
    (db / "a.sqlite3").write_bytes(b"historical-a")
    (db / "b.sqlite3").write_bytes(b"historical-b")
    return receipt, root, db


def test_publish_recreates_missing_database_directory_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt, root, db = _preserve_two_databases(tmp_path, monkeypatch)
    shutil.rmtree(root / ".ragtime")
    sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    assert (db / "a.sqlite3").read_bytes() == b"live-a"
    assert (db / "b.sqlite3").read_bytes() == b"live-b"
    assert db.stat().st_mode & 0o777 == 0o700
    assert sqlite_runtime.read_legacy_restore_receipt("workspace") == receipt


def test_publish_refuses_symlinked_database_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt, root, db = _preserve_two_databases(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.rmtree(db)
    db.symlink_to(outside, target_is_directory=True)
    with pytest.raises(sqlite_runtime.LegacyRestoreReceiptError):
        sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    assert list(outside.iterdir()) == []


def test_publish_fsyncs_database_directory_after_each_database_and_sidecar_removal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt, root, db = _preserve_two_databases(tmp_path, monkeypatch)
    (db / "a.sqlite3-wal").write_bytes(b"wal")
    (db / "b.sqlite3-journal").write_bytes(b"journal")
    events: list[tuple[str, str]] = []
    real_delete = sqlite_runtime.delete_file
    real_fsync = sqlite_runtime.fsync_directory

    def spy_delete(root_path: Path, relative: str) -> bool:
        events.append(("delete", relative))
        return real_delete(root_path, relative)

    def spy_fsync(root_path: Path, relative: str) -> None:
        events.append(("fsync", relative))
        real_fsync(root_path, relative)

    monkeypatch.setattr(sqlite_runtime, "delete_file", spy_delete)
    monkeypatch.setattr(sqlite_runtime, "fsync_directory", spy_fsync)
    sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    assert not (db / "a.sqlite3-wal").exists()
    assert not (db / "b.sqlite3-journal").exists()
    directory = ".ragtime/db"
    assert events == [
        ("delete", f"{directory}/a.sqlite3-wal"),
        ("delete", f"{directory}/a.sqlite3-shm"),
        ("delete", f"{directory}/a.sqlite3-journal"),
        ("fsync", directory),
        ("delete", f"{directory}/b.sqlite3-wal"),
        ("delete", f"{directory}/b.sqlite3-shm"),
        ("delete", f"{directory}/b.sqlite3-journal"),
        ("fsync", directory),
    ]


def test_publish_is_idempotent_with_sidecars_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt, root, db = _preserve_two_databases(tmp_path, monkeypatch)
    (db / "a.sqlite3-wal").write_bytes(b"wal")
    sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    (db / "a.sqlite3-wal").write_bytes(b"wal-again")
    sqlite_runtime.publish_legacy_restore_receipt(receipt, root)
    assert not (db / "a.sqlite3-wal").exists()
    assert (db / "a.sqlite3").read_bytes() == b"live-a"
    assert (db / "b.sqlite3").read_bytes() == b"live-b"
