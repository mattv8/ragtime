import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from runtime import auth
from runtime.manager import api as manager_api
from runtime.manager import service as manager_service
from runtime.worker.sandbox import SandboxSpec
from runtime.worker.service import WorkerService, _runtime_container_instance


def test_container_instance_uses_boot_id_and_pid_one_start_time(monkeypatch):
    monkeypatch.setattr("runtime.worker.service.sys.platform", "linux")
    values = {"/proc/sys/kernel/random/boot_id": "boot\n", "/proc/1/stat": "1 (a name) " + " ".join(["x"] * 19 + ["123"])}
    monkeypatch.setattr(Path, "read_text", lambda self: values[str(self)])
    assert _runtime_container_instance() == hashlib.sha256(b"boot:123").hexdigest()


def test_container_instance_unavailable_on_read_failure(monkeypatch):
    monkeypatch.setattr("runtime.worker.service.sys.platform", "linux")

    def unreadable(_self):
        raise OSError("unavailable")

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert _runtime_container_instance() is None


def test_lease_registration_includes_container_instance(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setattr("runtime.worker.service.workspace_mirror_required", lambda *_: False)
    worker = WorkerService()
    worker._container_instance = "instance"

    async def exercise():
        result = await worker.acquire_sqlite_workspace_access("workspace", "lease", maintenance=True)
        assert result["container_instance"] == "instance"

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("current", "previous", "drained"),
    [("a", "a", False), ("a", "b", True), (None, "b", False), ("a", None, False)],
)
def test_unknown_lease_requires_changed_container(current, previous, drained):
    async def exercise():
        worker = WorkerService()
        worker._container_instance = current
        status = await worker.close_legacy_maintenance_git("workspace", "lease", previous)
        assert status == {"drained": drained, "lease_known": False}

    asyncio.run(exercise())


def test_known_lease_closes_admission_and_is_idempotent():
    async def exercise():
        worker = WorkerService()
        worker._workspace_maintenance["workspace"] = {"lease": (True, cast(SandboxSpec, None))}
        assert await worker.close_legacy_maintenance_git("workspace", "lease") == {"drained": True, "lease_known": True}
        assert await worker.close_legacy_maintenance_git("workspace", "lease") == {"drained": True, "lease_known": True}
        assert ("workspace", "lease") in worker._closed_legacy_git

    asyncio.run(exercise())


def test_known_lease_waits_for_admitted_work_and_refuses_after_timeout(monkeypatch):
    async def exercise():
        worker = WorkerService()
        worker._workspace_maintenance["workspace"] = {"lease": (True, cast(SandboxSpec, None))}
        monkeypatch.setattr(worker, "_LEGACY_GIT_DRAIN_TIMEOUT_SECONDS", 0.01)
        async with worker._workspace_file_lock("workspace"):
            assert await worker.close_legacy_maintenance_git("workspace", "lease") == {"drained": False, "lease_known": True}
            assert ("workspace", "lease") in worker._closed_legacy_git
        assert await worker.close_legacy_maintenance_git("workspace", "lease") == {"drained": True, "lease_known": True}

    asyncio.run(exercise())


def test_manager_drain_response_and_authentication(monkeypatch):
    worker = WorkerService()
    worker._container_instance = "current"
    monkeypatch.setattr(manager_api, "get_worker_service", lambda: worker)
    monkeypatch.setattr(manager_service, "get_worker_service", lambda: worker)
    monkeypatch.setenv("RUNTIME_AUTH_TOKEN", "test-token")
    app = manager_api.create_app()
    app.dependency_overrides[auth.require_manager_auth] = auth._create_runtime_auth_dependency()

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://runtime") as client:
            path = "/workspaces/workspace/sqlite-maintenance/lease/close-git"
            assert (await client.post(path, json={"container_instance": "old"})).status_code == 401
            response = await client.post(path, json={"container_instance": "old"}, headers={"Authorization": "Bearer test-token"})
            assert response.status_code == 200
            assert response.json() == {"drained": True, "lease_known": False}

    asyncio.run(exercise())


def test_unknown_lease_refuses_while_workspace_lock_is_held(monkeypatch):
    async def exercise():
        worker = WorkerService()
        worker._container_instance = "new"
        monkeypatch.setattr(worker, "_LEGACY_GIT_DRAIN_TIMEOUT_SECONDS", 0.01)
        async with worker._workspace_file_lock("workspace"):
            assert await worker.close_legacy_maintenance_git("workspace", "lease", "old") == {"drained": False, "lease_known": False}

    asyncio.run(exercise())


def test_unknown_lease_refuses_while_another_git_is_admitted(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNTIME_WORKSPACE_ROOT", str(tmp_path))
    worker = WorkerService()
    worker._container_instance = "new"
    _, root, spec = worker._resolve_workspace_root("workspace")
    marker = root.parent / "sqlite_backups" / "sqlite-maintenance-intent.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"workspace_id": "workspace", "lease_id": "current", "state": "active", "origin": "online"}))
    worker._workspace_maintenance["workspace"] = {"current": (True, spec)}
    monkeypatch.setattr(worker, "_LEGACY_GIT_DRAIN_TIMEOUT_SECONDS", 0.01)

    async def exercise():
        started, finish = asyncio.Event(), asyncio.Event()

        async def git(*args: Any, **kwargs: Any) -> tuple[int, bytes, bytes]:
            started.set()
            await finish.wait()
            return 0, b"", b""

        monkeypatch.setattr(worker, "_run_git_in_workspace_raw", git)
        task = asyncio.create_task(worker.run_workspace_git_command("workspace", args=["status"], legacy_maintenance_lease_id="current"))
        await started.wait()
        try:
            assert await worker.close_legacy_maintenance_git("workspace", "old-lease", "old") == {"drained": False, "lease_known": False}
        finally:
            finish.set()
            await task

    asyncio.run(exercise())
