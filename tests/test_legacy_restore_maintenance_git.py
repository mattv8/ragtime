import asyncio
import hashlib
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from ragtime.userspace import development_changesets, runtime_service, service, sqlite_history, sqlite_runtime
from runtime import auth
from runtime.manager import api as manager_api
from runtime.manager import service as manager_service
from runtime.worker.service import WorkerService
from tests.test_development_changesets import PRINCIPAL, FakeAuthority, FakeWorkspace


def test_online_maintenance_lease_is_scoped_to_owner_and_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    root.mkdir(parents=True)
    issued: list[str] = []

    async def request(method: str, path: str, **kwargs: Any) -> dict[str, str]:
        if method == "POST":
            issued.append(str(kwargs["json_payload"]["lease_id"]))
            return {"authoritative_root": str(root)}
        return {}

    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)

    async def exercise() -> None:
        assert sqlite_runtime._current_legacy_maintenance_lease_id("workspace") is None
        async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True):
            assert sqlite_runtime._current_legacy_maintenance_lease_id("workspace") == issued[0]
            assert sqlite_runtime._current_legacy_maintenance_lease_id("other") is None

            async def child_lease() -> str | None:
                return sqlite_runtime._current_legacy_maintenance_lease_id("workspace")

            assert await asyncio.create_task(child_lease()) is None
            assert sqlite_runtime.current_legacy_restore_git_lease_id("workspace") is None
            with pytest.raises(ValueError), sqlite_runtime.legacy_restore_git_lease("workspace"):
                assert sqlite_runtime.current_legacy_restore_git_lease_id("workspace") == issued[0]
                assert sqlite_runtime.current_legacy_restore_git_lease_id("other") is None

                async def child_guard() -> str | None:
                    return sqlite_runtime.current_legacy_restore_git_lease_id("workspace")

                assert await asyncio.create_task(child_guard()) is None
                raise ValueError("restore failed")
            assert sqlite_runtime.current_legacy_restore_git_lease_id("workspace") is None
        assert sqlite_runtime._current_legacy_maintenance_lease_id("workspace") is None

    asyncio.run(exercise())


@pytest.mark.parametrize("snapshot_id", ["ordinary", "checkpoint"])
def test_snapshot_restore_through_manager_preserves_database(snapshot_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path / "_userspace"))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    worker = WorkerService()
    monkeypatch.setattr(manager_api, "get_worker_service", lambda: worker)
    monkeypatch.setattr(manager_service, "get_worker_service", lambda: worker)
    monkeypatch.setattr("runtime.worker.service.workspace_mirror_required", lambda *_: False)
    monkeypatch.setenv("RUNTIME_AUTH_TOKEN", "test-runtime-token")
    app = manager_api.create_app()
    app.dependency_overrides[auth.require_manager_auth] = auth._create_runtime_auth_dependency()
    _, root, _ = worker._resolve_workspace_root("workspace")
    source = root / "source.txt"
    source.write_bytes(b"original\r\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.test"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
    database = root / ".ragtime" / "db" / "live.sqlite3"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE live (value TEXT)")
        connection.execute("INSERT INTO live VALUES ('historical')")
    historical = database.read_bytes()
    subprocess.run(["git", "-C", str(root), "add", "-f", "source.txt", ".ragtime/db/live.sqlite3"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "snapshot"], check=True)
    historical_commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    history = Mock(
        runtime_history_active=AsyncMock(return_value=False),
        runtime_history_cutover_in_progress=AsyncMock(return_value=False),
        capture_workspace_databases=AsyncMock(),
    )
    monkeypatch.setattr(sqlite_history, "get_sqlite_history_service", lambda: history)
    monkeypatch.setattr(
        sqlite_history.SqliteHistoryService, "_capture_confined", lambda _root, name, dest, dest_name: shutil.copyfile(database, dest / dest_name)
    )
    row: dict[str, Any] = {}

    async def query(sql: str) -> list[dict[str, Any]]:
        if "s.git_commit_hash" in sql:
            return [row]
        if "current_snapshot_branch_id" in sql:
            return [{"current_snapshot_branch_id": "branch"}]
        return []

    database_service = Mock(query_raw=AsyncMock(side_effect=query), execute_raw=AsyncMock())
    monkeypatch.setattr(service, "get_db", AsyncMock(return_value=database_service))
    controller = service.UserSpaceService()
    for name in (
        "_ensure_snapshot_timeline",
        "_ensure_workspace_git_repo",
        "_enforce_workspace_access",
        "_activate_branch",
        "_set_current_snapshot_cursor",
        "clear_workspace_changed_file_acknowledgements_for_all_users",
        "_touch_workspace",
        "_mark_workspace_code_index_dirty",
    ):
        monkeypatch.setattr(controller, name, AsyncMock())
    monkeypatch.setattr(runtime_service.userspace_runtime_service, "_require_runtime_manager", lambda: None)
    monkeypatch.setattr(runtime_service.userspace_runtime_service, "_manager_file_authority_query", AsyncMock(return_value=None))
    monkeypatch.setattr(controller, "_list_workspace_mount_target_repo_paths", AsyncMock(return_value=[]))
    monkeypatch.setattr(controller, "get_snapshot_timeline", AsyncMock(return_value=Mock(snapshots=[])))
    monkeypatch.setattr(controller, "_nudge_workspace_scm_watch_due", Mock())

    async def exercise() -> None:
        materialized_historical: list[bytes] = []
        events: list[str] = []
        publish = sqlite_runtime.publish_legacy_restore_receipt
        clear = sqlite_runtime.clear_legacy_restore_receipt

        def tracked_publish(receipt: sqlite_runtime.LegacyRestoreReceipt, files: Path) -> None:
            assert events[-1] == "drained"
            publish(receipt, files)
            events.append("published")

        def tracked_clear(receipt: sqlite_runtime.LegacyRestoreReceipt) -> None:
            assert events[-1] == "published"
            assert sqlite_runtime.read_legacy_restore_receipt("workspace") == receipt
            clear(receipt)
            events.append("cleared")

        monkeypatch.setattr(sqlite_runtime, "publish_legacy_restore_receipt", tracked_publish)
        monkeypatch.setattr(sqlite_runtime, "clear_legacy_restore_receipt", tracked_clear)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime", headers={"Authorization": "Bearer test-runtime-token"}
        ) as client:

            async def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
                if path.endswith("/git") and kwargs["json_payload"].get("legacy_maintenance_lease_id"):
                    assert kwargs["retry_safe"] is False
                    assert sqlite_runtime.read_legacy_restore_receipt("workspace") is not None
                    events.append("git")
                response = await client.request(method, path, json=kwargs.get("json_payload"))
                if response.is_error:
                    raise HTTPException(status_code=response.status_code, detail=response.text)
                if path.endswith("/close-git"):
                    assert response.json()["drained"] is True
                    events.append("drained")
                if snapshot_id == "ordinary" and path.endswith("/git") and kwargs["json_payload"].get("args") == ["reset", "--hard", historical_commit]:
                    materialized_historical.append(database.read_bytes())
                return response.json() if response.content else {}

            monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
            monkeypatch.setattr(runtime_service.userspace_runtime_service, "_runtime_manager_request", request)
            if snapshot_id == "checkpoint":
                fake = FakeWorkspace({"source.txt": "original\r\n"})
                snapshots: list[Any] = []
                original_upsert = fake.upsert_workspace_file

                async def checkpoint(*args: Any, **kwargs: Any) -> Any:
                    snapshot = await controller.create_snapshot(*args, **kwargs)
                    snapshots.append(snapshot)
                    return snapshot

                async def upsert(*args: Any, **kwargs: Any) -> Any:
                    result = await original_upsert(*args, **kwargs)
                    source.write_bytes(fake.files["source.txt"].encode())
                    return result

                monkeypatch.setattr(fake, "create_snapshot", checkpoint)
                monkeypatch.setattr(fake, "upsert_workspace_file", upsert)
                monkeypatch.setattr(development_changesets, "userspace_service", fake)
                monkeypatch.setattr(runtime_service.userspace_runtime_service, "workspace_file_authority", lambda _: FakeAuthority())
                result = await development_changesets.apply_changeset(
                    PRINCIPAL,
                    "workspace",
                    {
                        "checkpoint": True,
                        "changes": [{"op": "write", "path": "source.txt", "base_hash": hashlib.sha256(b"original\r\n").hexdigest(), "content": "edited\r\n"}],
                    },
                )
                assert result["checkpoint_id"] == snapshots[0].id
                assert result["results"][0]["status"] == "applied"
                created = snapshots[0]
            else:
                created = await controller.create_snapshot("workspace", "user", snapshot_id)
                subprocess.run(["git", "-C", str(root), "add", "-f", ".ragtime/db/live.sqlite3"], check=True)
                subprocess.run(["git", "-C", str(root), "commit", "-qm", "retain tracked database"], check=True)
            row.update(
                id=created.id,
                workspace_id="workspace",
                branch_id=created.branch_id,
                git_commit_hash=historical_commit if snapshot_id == "ordinary" else created.git_commit_hash,
                created_at=created.created_at,
            )
            source.write_bytes(b"edited\r\n")
            with sqlite3.connect(database) as connection:
                connection.execute("UPDATE live SET value = 'preserved'")
            before = database.read_bytes()
            assert before != historical
            snapshot = await controller.restore_snapshot("workspace", created.id, "user")
            assert snapshot.id == created.id
            assert events[-3:] == ["drained", "published", "cleared"]
            assert "git" in events
            if snapshot_id == "ordinary":
                assert materialized_historical == [historical]
        assert source.read_bytes() == b"original\r\n"
        assert database.read_bytes() == before
        assert not (root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json").exists()
        assert not worker._workspace_maintenance

    asyncio.run(exercise())


def test_worker_legacy_git_requires_matching_exclusive_lease_and_active_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path))
    worker = WorkerService()
    _, root, spec = worker._resolve_workspace_root("workspace")
    marker = root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    worker._workspace_maintenance["workspace"] = {"lease": (True, spec)}

    async def git(*args: Any, **kwargs: Any) -> tuple[int, bytes, bytes]:
        assert kwargs.get("tree_root", root) == root
        return 0, b"ok", b""

    monkeypatch.setattr(worker, "_run_git_in_workspace_raw", git)

    def write_marker(**overrides: str) -> None:
        marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "state": "active", "origin": "online"} | overrides))

    async def exercise() -> None:
        write_marker()
        for workspace, lease in [("workspace", None), ("workspace", "wrong"), ("other", "lease")]:
            with pytest.raises(HTTPException) as error:
                await worker.run_workspace_git_command(workspace, args=["status"], legacy_maintenance_lease_id=lease)
            assert error.value.status_code == 423
        response = await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")
        assert response.returncode == 0
        for changes in ({"state": "acquiring"}, {"origin": "offline"}, {"workspace_id": "other"}, {"lease_id": "other"}):
            write_marker(**changes)
            with pytest.raises(HTTPException):
                await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")
        marker.write_text("{bad json")
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")
        marker.unlink()
        marker.symlink_to(root / "source")
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")
        marker.unlink()
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"])
        worker._workspace_maintenance["workspace"]["lease"] = (False, spec)
        assert (await worker.run_workspace_git_command("workspace", args=["status"])).returncode == 0
        worker._workspace_maintenance["workspace"]["lease"] = (True, spec)
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")
        write_marker()
        worker._workspace_maintenance["workspace"]["lease"] = (False, spec)
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")
        worker._workspace_maintenance.clear()
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")

    asyncio.run(exercise())


def test_offline_maintenance_has_no_online_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: False)
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    root.mkdir(parents=True)

    async def exercise() -> None:
        async with sqlite_runtime.sqlite_workspace_access("workspace", maintenance=True):
            assert sqlite_runtime._current_legacy_maintenance_lease_id("workspace") is None

    asyncio.run(exercise())


def test_cancelled_git_drains_before_lease_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path))
    worker = WorkerService()
    _, root, spec = worker._resolve_workspace_root("workspace")
    marker = root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "state": "active", "origin": "online"}))
    worker._workspace_maintenance["workspace"] = {"lease": (True, spec)}
    monkeypatch.setattr("runtime.worker.service.workspace_mirror_required", lambda *_: False)

    async def exercise() -> None:
        started, finish = asyncio.Event(), asyncio.Event()

        async def git(*args: Any, **kwargs: Any) -> tuple[int, bytes, bytes]:
            started.set()
            await finish.wait()
            return 0, b"", b""

        monkeypatch.setattr(worker, "_run_git_in_workspace_raw", git)
        command = asyncio.create_task(worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease"))
        await started.wait()
        command.cancel()
        release = asyncio.create_task(worker.release_sqlite_workspace_access("workspace", "lease"))
        await asyncio.sleep(0.05)
        assert not command.done()
        assert not release.done()
        assert "lease" in worker._workspace_maintenance["workspace"]
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await command
        await release
        assert "workspace" not in worker._workspace_maintenance
        with pytest.raises(HTTPException):
            await worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease")

    asyncio.run(exercise())


def test_close_git_admission_waits_for_running_git_and_blocks_late_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path))
    worker = WorkerService()
    _, root, spec = worker._resolve_workspace_root("workspace")
    marker = root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "lease", "state": "active", "origin": "online"}))
    worker._workspace_maintenance["workspace"] = {"lease": (True, spec)}

    async def exercise() -> None:
        started, finish = asyncio.Event(), asyncio.Event()

        async def git(*args: Any, **kwargs: Any) -> tuple[int, bytes, bytes]:
            started.set()
            await finish.wait()
            return 0, b"", b""

        monkeypatch.setattr(worker, "_run_git_in_workspace_raw", git)
        command = asyncio.create_task(worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease"))
        await started.wait()
        close = asyncio.create_task(worker.close_legacy_maintenance_git("workspace", "lease"))
        await asyncio.sleep(0.05)
        assert not close.done()
        late = asyncio.create_task(worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="lease"))
        finish.set()
        await command
        await close
        with pytest.raises(HTTPException):
            await late
        assert worker._workspace_maintenance["workspace"]["lease"][0]

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", [TimeoutError, asyncio.CancelledError])
def test_uncertain_git_drain_keeps_lease_and_never_publishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path / "_userspace"))
    worker = WorkerService()
    root = tmp_path / "_userspace" / "workspaces" / "workspace" / "files"
    root.mkdir(parents=True)
    requests: list[tuple[str, str]] = []
    _, _, spec = worker._resolve_workspace_root("workspace")

    async def request(method: str, path: str, **kwargs: Any) -> dict[str, str]:
        requests.append((method, path))
        if path.endswith("/close-git"):
            raise failure("lost acknowledgment")
        if method == "POST":
            worker._workspace_maintenance["workspace"] = {kwargs["json_payload"]["lease_id"]: (True, spec)}
        return {"authoritative_root": str(root)}

    history = Mock(
        runtime_history_active=AsyncMock(return_value=False),
        runtime_history_cutover_in_progress=AsyncMock(return_value=False),
        capture_workspace_databases=AsyncMock(),
    )
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)
    monkeypatch.setattr(sqlite_history, "get_sqlite_history_service", lambda: history)
    monkeypatch.setattr(sqlite_history.SqliteHistoryService, "_database_names", lambda _root: ["live.sqlite3"])
    monkeypatch.setattr(sqlite_history.SqliteHistoryService, "_capture_confined", lambda _root, _name, dest, output: (dest / output).write_bytes(b"live"))
    publication = Mock()
    monkeypatch.setattr(sqlite_runtime, "publish_regular_file", publication)
    controller = service.UserSpaceService()

    async def exercise() -> None:
        started, finish = asyncio.Event(), asyncio.Event()
        database = root / "live.sqlite3"
        database.write_bytes(b"live")

        async def git(*args: Any, **kwargs: Any) -> tuple[int, bytes, bytes]:
            started.set()
            await finish.wait()
            database.write_bytes(b"historical")
            return 0, b"", b""

        monkeypatch.setattr(worker, "_run_git_in_workspace_raw", git)
        command: asyncio.Task[Any] | None = None
        with pytest.raises(HTTPException) as error:
            async with controller._guarded_code_restore("workspace"):
                lease_id = sqlite_runtime._current_legacy_maintenance_lease_id("workspace")
                command = asyncio.create_task(worker.run_workspace_git_command("workspace", args=["reset"], legacy_maintenance_lease_id=lease_id))
                await started.wait()
                raise TimeoutError("git response lost")
        assert error.value.status_code == 503
        assert isinstance(error.value.detail, dict)
        assert cast(dict[str, str], error.value.detail)["code"] == "restore_recovery_required"
        assert not publication.called
        assert all(method != "DELETE" for method, _ in requests)
        assert (root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json").exists()
        assert worker._workspace_maintenance
        assert database.read_bytes() == b"live"
        finish.set()
        assert command is not None
        await command
        assert database.read_bytes() == b"historical"
        assert worker._workspace_maintenance

    asyncio.run(exercise())


def test_lost_git_response_drains_before_database_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_runtime.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(sqlite_runtime, "runtime_manager_enabled", lambda: True)
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path / "_userspace"))
    worker = WorkerService()
    _, root, spec = worker._resolve_workspace_root("workspace")
    database = root / ".ragtime" / "db" / "live.sqlite3"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"live")
    history = Mock(
        runtime_history_active=AsyncMock(return_value=False),
        runtime_history_cutover_in_progress=AsyncMock(return_value=False),
        capture_workspace_databases=AsyncMock(),
    )
    monkeypatch.setattr(sqlite_history, "get_sqlite_history_service", lambda: history)
    monkeypatch.setattr(sqlite_history.SqliteHistoryService, "_database_names", lambda _root: ["live.sqlite3"])
    monkeypatch.setattr(
        sqlite_history.SqliteHistoryService, "_capture_confined", lambda _root, name, dest, dest_name: shutil.copyfile(database, dest / dest_name)
    )
    controller = service.UserSpaceService()

    async def exercise() -> None:
        started, finish, closing = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def git(*args: Any, **kwargs: Any) -> tuple[int, bytes, bytes]:
            started.set()
            await finish.wait()
            database.write_bytes(b"historical")
            return 0, b"", b""

        async def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            if path.endswith("/close-git"):
                closing.set()
                status = await worker.close_legacy_maintenance_git("workspace", path.split("/")[-2])
                return status
            if method == "POST":
                worker._workspace_maintenance["workspace"] = {kwargs["json_payload"]["lease_id"]: (True, spec)}
                return {"authoritative_root": str(root)}
            await worker.release_sqlite_workspace_access("workspace", path.split("/")[-1])
            return {}

        monkeypatch.setattr(worker, "_run_git_in_workspace_raw", git)
        monkeypatch.setattr("runtime.worker.service.workspace_mirror_required", lambda *_: False)
        monkeypatch.setattr(sqlite_runtime, "runtime_manager_request", request)

        async def restore() -> None:
            async with controller._guarded_code_restore("workspace"):
                lease_id = sqlite_runtime._current_legacy_maintenance_lease_id("workspace")
                command = asyncio.create_task(worker.run_workspace_git_command("workspace", args=["reset"], legacy_maintenance_lease_id=lease_id))
                await started.wait()
                command.add_done_callback(lambda completed: completed.result())
                raise TimeoutError("git response lost")

        operation = asyncio.create_task(restore())
        await closing.wait()
        assert database.read_bytes() == b"live"
        assert not operation.done()
        finish.set()
        with pytest.raises(TimeoutError):
            await operation
        assert database.read_bytes() == b"live"
        assert not worker._workspace_maintenance
        assert not (root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json").exists()

    asyncio.run(exercise())
