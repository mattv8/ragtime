import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
from fastapi import HTTPException

from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_bootstrap import read_operation_contract
from ragtime.userspace.development_file_authority import FileAuthority, pinned_file_authority
from ragtime.userspace.development_routes import DevelopmentOperationRequest, execute_operation, get_operations
from ragtime.userspace.development_service import DevelopmentService, _file_mutation_locks, development_service, userspace_service
from ragtime.userspace.runtime_service import userspace_runtime_service
from tests.test_development_authority_context import _row


@pytest.mark.parametrize("operation", ["file_write", "file_patch", "file_delete"])
def test_file_mutation_holds_authority_before_path_lock(operation):
    asyncio.run(check_file_mutation_holds_authority_before_path_lock(operation))


async def check_file_mutation_holds_authority_before_path_lock(operation):
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"write"}))
    service = DevelopmentService()
    events = []

    @asynccontextmanager
    async def authority(_workspace_id):
        events.append("authority")
        yield

    class PathLock:
        async def acquire(self):
            events.append("lock")

        def release(self):
            pass

    arguments = {"path": "file.txt", "expected_hash": service._hash("old")}
    if operation == "file_write":
        arguments["content"] = "new"
    elif operation == "file_patch":
        arguments.update(old="old", new="new")
    with (
        mock.patch.object(service, "_workspace", new=mock.AsyncMock()),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "workspace_file_authority", authority),
        mock.patch.object(userspace_service, "_get_workspace_file_mutation_locks", new=mock.AsyncMock(return_value=[PathLock()])),
        mock.patch.object(userspace_service, "get_workspace_file", new=mock.AsyncMock(return_value=SimpleNamespace(content="old"))) as read,
        mock.patch.object(userspace_service, "delete_workspace_file", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "upsert_workspace_file", new=mock.AsyncMock(return_value=SimpleNamespace(path="file.txt", updated_at=None))),
        mock.patch.object(service, "_build_file_write_request", return_value=object()),
    ):
        await service._execute_unprotected(principal, "workspace", operation, arguments)
    assert events == ["authority", "lock"]
    assert read.await_args is not None
    assert read.await_args.kwargs["initialize_git"] is False


def test_module_write_locks_entrypoint():
    asyncio.run(check_module_write_locks_entrypoint())


async def check_module_write_locks_entrypoint():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"write"}))
    service = DevelopmentService()

    @asynccontextmanager
    async def authority(_workspace_id):
        yield

    with (
        mock.patch.object(service, "_workspace", new=mock.AsyncMock()),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "workspace_file_authority", authority),
        mock.patch.object(userspace_service, "_get_workspace_file_mutation_locks", new=mock.AsyncMock(return_value=[asyncio.Lock(), asyncio.Lock()])) as locks,
        mock.patch.object(userspace_service, "get_workspace_file", new=mock.AsyncMock(side_effect=HTTPException(status_code=404, detail="File not found"))),
        mock.patch.object(userspace_service, "upsert_workspace_file", new=mock.AsyncMock(return_value=SimpleNamespace(path="dashboard/a.ts", updated_at=None))),
        mock.patch.object(service, "_build_file_write_request", return_value=object()),
    ):
        await service._execute_unprotected(principal, "workspace", "file_write", {"path": "dashboard/a.ts", "content": "new", "expected_hash": None})
    locks.assert_awaited_once_with("workspace", ["dashboard/a.ts", "dashboard/main.ts"])


def test_path_lock_timeout_returns_busy_without_mutation():
    asyncio.run(check_path_lock_timeout_returns_busy_without_mutation())


async def check_path_lock_timeout_returns_busy_without_mutation():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"write"}))
    service = DevelopmentService()
    lock = asyncio.Lock()
    await lock.acquire()

    @asynccontextmanager
    async def authority(_workspace_id):
        yield

    with (
        mock.patch.object(service, "_workspace", new=mock.AsyncMock()),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "workspace_file_authority", authority),
        mock.patch.object(userspace_service, "_get_workspace_file_mutation_locks", new=mock.AsyncMock(return_value=[lock])),
        mock.patch("ragtime.userspace.development_service.PATH_LOCK_TIMEOUT_SECONDS", 0.01, create=True),
        mock.patch.object(userspace_service, "get_workspace_file", new=mock.AsyncMock()) as read,
    ):
        with pytest.raises(HTTPException) as caught:
            await service._execute_unprotected(principal, "workspace", "file_delete", {"path": "a.txt", "expected_hash": "hash"})
    assert caught.value.status_code == 503
    assert cast(Any, caught.value.detail)["code"] == "workspace_busy"
    read.assert_not_awaited()
    lock.release()


def test_cancelled_path_lock_waiter_does_not_enter_or_leak():
    asyncio.run(check_cancelled_path_lock_waiter_does_not_enter_or_leak())


async def check_cancelled_path_lock_waiter_does_not_enter_or_leak():
    acquire_task = None

    class TrackedLock(asyncio.Lock):
        async def acquire(self):
            nonlocal acquire_task
            acquire_task = asyncio.current_task()
            return await super().acquire()

    lock = TrackedLock()
    await lock.acquire()
    entered = False

    async def waiter():
        nonlocal entered
        async with _file_mutation_locks("workspace", ["a.txt"]):
            entered = True

    with mock.patch.object(userspace_service, "_get_workspace_file_mutation_locks", new=mock.AsyncMock(return_value=[lock])):
        task = asyncio.create_task(waiter())
        while not lock._waiters:
            await asyncio.sleep(0)
        lock.release()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert acquire_task is task
    assert not entered
    assert not lock.locked()


@pytest.mark.parametrize("operation", ["file_write", "file_patch", "file_delete"])
def test_equal_hash_transition_refuses_mutation(operation, tmp_path):
    asyncio.run(check_equal_hash_transition_refuses_mutation(operation, tmp_path))


async def check_equal_hash_transition_refuses_mutation(operation, tmp_path: Path):
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"write"}))
    service = DevelopmentService()
    trees = {"saved": "old", "live": "old"}
    active = mock.AsyncMock(return_value=None)

    async def read(*_args, **_kwargs):
        active.return_value = _row()
        return SimpleNamespace(content=trees["saved"])

    async def write(workspace_id, path, request, user_id, **kwargs):
        await userspace_runtime_service.write_active_workspace_file_internal(
            workspace_id, path, request.content, expected_content_hash=kwargs["expected_content_hash"], require_content_hash=True, artifact_metadata=None
        )
        trees["saved"] = request.content

    async def delete(workspace_id, path, user_id, **kwargs):
        await userspace_runtime_service.delete_active_workspace_file_internal(
            workspace_id, path, expected_content_hash=kwargs["expected_content_hash"], require_content_hash=True
        )
        trees["saved"] = ""

    arguments = {"path": "a.txt", "expected_hash": service._hash("old")}
    if operation == "file_write":
        arguments["content"] = "new"
    elif operation == "file_patch":
        arguments.update(old="old", new="new")
    with (
        mock.patch.object(service, "_workspace", new=mock.AsyncMock()),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "_file_authority_root", return_value=tmp_path),
        mock.patch.object(userspace_runtime_service, "_get_active_session_row", new=active),
        mock.patch.object(userspace_runtime_service, "_get_latest_session_row", new=mock.AsyncMock(return_value=None)),
        mock.patch.object(userspace_service, "get_workspace_file", new=mock.AsyncMock(side_effect=read)),
        mock.patch.object(userspace_service, "upsert_workspace_file", new=mock.AsyncMock(side_effect=write)),
        mock.patch.object(userspace_service, "delete_workspace_file", new=mock.AsyncMock(side_effect=delete)),
        mock.patch.object(service, "_build_file_write_request", return_value=SimpleNamespace(content="new")),
        mock.patch.object(userspace_runtime_service, "_runtime_provider_write_file", new=mock.AsyncMock()) as provider_write,
        mock.patch.object(userspace_runtime_service, "_runtime_provider_delete_file", new=mock.AsyncMock()) as provider_delete,
    ):
        with pytest.raises(HTTPException) as caught:
            await service._execute_unprotected(principal, "workspace", operation, arguments)
    assert caught.value.status_code == 409
    assert cast(Any, caught.value.detail)["code"] == "file_authority_changed"
    assert trees == {"saved": "old", "live": "old"}
    provider_write.assert_not_awaited()
    provider_delete.assert_not_awaited()


def test_snapshot_git_preparation_does_not_stop_or_invalidate(tmp_path):
    asyncio.run(check_snapshot_git_preparation_does_not_stop_or_invalidate(tmp_path))


async def check_snapshot_git_preparation_does_not_stop_or_invalidate(tmp_path: Path):
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"write"}))
    service = DevelopmentService()

    with (
        mock.patch.object(service, "_workspace", new=mock.AsyncMock()),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "_file_authority_root", return_value=tmp_path),
        mock.patch.object(userspace_runtime_service, "_get_active_session_row", new=mock.AsyncMock(return_value=None)),
        mock.patch.object(userspace_runtime_service, "_get_latest_session_row", new=mock.AsyncMock(return_value=None)),
        mock.patch.object(userspace_runtime_service, "stop_runtime_session", new=mock.AsyncMock()) as stop,
        mock.patch.object(userspace_runtime_service, "invalidate_workspace_runtime_state", new=mock.AsyncMock()) as invalidate,
        mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_ensure_snapshot_timeline", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_stage_workspace_snapshot_files", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_run_git", new=mock.AsyncMock(return_value=SimpleNamespace(returncode=0, stdout="1"))),
        mock.patch.object(userspace_service, "_activate_branch", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_set_current_snapshot_cursor", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_all_users", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_touch_workspace", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "get_snapshot_timeline", new=mock.AsyncMock(return_value=SimpleNamespace(snapshots=[]))),
        mock.patch.object(userspace_service, "_nudge_workspace_scm_watch_due"),
        mock.patch(
            "ragtime.userspace.service.get_db",
            new=mock.AsyncMock(return_value=SimpleNamespace(query_raw=mock.AsyncMock(return_value=[]), execute_raw=mock.AsyncMock())),
        ),
        mock.patch("ragtime.userspace.sqlite_backup_queue.get_sqlite_backup_queue_service", return_value=SimpleNamespace(enqueue=mock.AsyncMock())),
    ):
        result = await service._execute_unprotected(principal, "workspace", "snapshot_create", {})
    assert result["id"]
    stop.assert_not_awaited()
    invalidate.assert_not_awaited()


def test_http_adapter_hides_and_rejects_transfer_operations():
    asyncio.run(check_http_adapter_hides_and_rejects_transfer_operations())


async def check_http_adapter_hides_and_rejects_transfer_operations():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"read", "write"}))
    operations = [item for item in development_service.list_operations() if item["name"] in {"files_export", "transfer_stage_create", "files_apply"}]
    with mock.patch.object(development_service, "list_authorized_operations", new=mock.AsyncMock(return_value=operations)):
        result = await get_operations("workspace", principal)
    assert [item["name"] for item in result["operations"]] == ["files_apply"]
    for operation, arguments in (("files_export", {}), ("transfer_stage_create", {}), ("files_apply", {"staged_id": "id"})):
        with pytest.raises(HTTPException) as caught:
            await execute_operation("workspace", operation, DevelopmentOperationRequest(arguments=arguments), principal)
        detail = cast(Any, caught.value.detail)
        assert isinstance(detail, dict)
        assert detail["code"] == "operation_not_allowed"


def test_http_contract_projects_inline_only():
    asyncio.run(check_http_contract_projects_inline_only())


async def check_http_contract_projects_inline_only():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"read", "write"}))
    operations = development_service.list_operations()
    with mock.patch.object(development_service, "list_authorized_operations", new=mock.AsyncMock(return_value=operations)):
        result = await get_operations("workspace", principal)
    apply = next(item for item in result["operations"] if item["name"] == "files_apply")
    assert "staged_id" not in json.dumps(apply)
    with mock.patch.object(development_service, "execute", new=mock.AsyncMock(return_value=next(item for item in operations if item["name"] == "files_apply"))):
        described = await execute_operation("workspace", "operation_describe", DevelopmentOperationRequest(arguments={"operation": "files_apply"}), principal)
    assert described == apply
    for name in ("files_export", "transfer_stage_create"):
        with pytest.raises(HTTPException) as caught:
            await execute_operation("workspace", "operation_describe", DevelopmentOperationRequest(arguments={"operation": name}), principal)
        assert cast(Any, caught.value.detail)["code"] == "operation_not_allowed"
    with mock.patch.object(development_service, "execute", new=mock.AsyncMock(return_value={"ok": True})) as execute:
        assert await execute_operation("workspace", "files_apply", DevelopmentOperationRequest(arguments={"changes": [{}]}), principal) == {"ok": True}
    execute.assert_awaited_once()


def test_pinned_listing_bypasses_warm_saved_cache():
    asyncio.run(check_pinned_listing_bypasses_warm_saved_cache())


async def check_pinned_listing_bypasses_warm_saved_cache():
    workspace_id = "cached-test"
    userspace_service._file_list_cache[workspace_id] = ([], False, time.monotonic())
    with (
        pinned_file_authority(FileAuthority(workspace_id, "worker", row_id="row", provider_session_id="provider")),
        mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "has_active_workspace_session", new=mock.AsyncMock(return_value=False)),
        mock.patch.object(userspace_runtime_service, "_get_active_session_row", new=mock.AsyncMock(return_value=None)),
        mock.patch.object(userspace_service, "resolve_workspace_mounts_for_runtime", new=mock.AsyncMock(return_value=[])),
    ):
        with pytest.raises(HTTPException) as caught:
            await userspace_service.list_workspace_files(workspace_id, "user")
    assert cast(Any, caught.value.detail)["code"] == "file_authority_changed"
    userspace_service._file_list_cache.pop(workspace_id, None)


def test_batch_registry_describes_change_variants_and_transfer_bounds():
    operations = {item["name"]: item["input_schema"] for item in development_service.list_operations()}
    changes = operations["files_apply"]["properties"]["changes"]["items"]
    assert len(changes["oneOf"]) == 4
    assert all("base_hash" in variant["required"] for variant in changes["oneOf"])
    assert "oneOf" in operations["files_apply"]
    assert operations["transfer_stage_create"]["properties"]["sha256"]["pattern"] == "^[0-9a-f]{64}$"
    assert operations["transfer_stage_create"]["properties"]["bytes"]["minimum"] == 1


def test_batch_contract_pages_reconstruct_the_schema():
    operations = development_service.list_operations()
    offset = 0
    revision = None
    text = ""
    while True:
        page = read_operation_contract("files_apply", revision, operations=operations, offset=offset)
        assert len(json.dumps(page).encode()) <= 24 * 1024
        text += page["text"]
        revision = page["sha256"]
        if page["next_offset"] is None:
            break
        offset = page["next_offset"]
    schema = json.loads(text)["input_schema"]
    assert {variant["properties"]["op"]["const"] for variant in schema["properties"]["changes"]["items"]["oneOf"]} == {"write", "patch", "delete", "move"}
    assert schema["$defs"]["Edit"]["properties"]["old"]["minLength"] == 1


def test_exec_start_wait_uses_remaining_budget():
    asyncio.run(check_exec_start_wait_uses_remaining_budget())


def test_exec_start_without_wait_still_bounds_post():
    asyncio.run(check_exec_start_without_wait_still_bounds_post())


def test_exec_dispatch_bounds_slow_preflight():
    asyncio.run(check_exec_dispatch_bounds_slow_preflight())


def test_acknowledged_exec_survives_stalled_poll():
    asyncio.run(check_acknowledged_exec_survives_stalled_poll())


async def check_acknowledged_exec_survives_stalled_poll():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))
    service = DevelopmentService()

    async def manager(method, *_args, **_kwargs):
        if method == "POST":
            return {"id": "job", "status": "running"}
        await asyncio.sleep(2)
        return {}

    with (
        mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=6)),
        mock.patch("ragtime.userspace.development_service.authorize_external_content", new=mock.AsyncMock()),
        mock.patch("ragtime.core.app_settings.get_app_settings", new=mock.AsyncMock(return_value={})),
        mock.patch("ragtime.core.userspace_limits.resolve_userspace_exec_timeout", return_value=30),
        mock.patch.object(service, "_workspace", new=mock.AsyncMock()),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(
            userspace_runtime_service, "get_runtime_session", new=mock.AsyncMock(return_value=SimpleNamespace(session=SimpleNamespace(provider_session_id="p")))
        ),
        mock.patch.object(userspace_runtime_service, "_runtime_manager_request", new=mock.AsyncMock(side_effect=manager)) as request,
    ):
        result = await service.execute(principal, "workspace", "exec_start", {"command": "echo", "wait_seconds": 1})
    assert result["id"] == "job"
    assert result["observation_code"] == "observation_unavailable"
    assert [call.args[0] for call in request.await_args_list] == ["POST", "GET"]
    assert request.await_args_list[0].kwargs["retry_safe"] is False


@pytest.mark.parametrize("target", [[], {}])
def test_http_describe_rejects_non_string_target(target):
    asyncio.run(check_http_describe_rejects_non_string_target(target))


async def check_http_describe_rejects_non_string_target(target):
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"read"}))
    with mock.patch("ragtime.userspace.development_service.authorize_external_content", new=mock.AsyncMock()):
        with pytest.raises(HTTPException) as caught:
            await execute_operation("workspace", "operation_describe", DevelopmentOperationRequest(arguments={"operation": target}), principal)
    assert caught.value.status_code == 422


def test_exec_dispatch_bounds_cold_settings_lookup():
    asyncio.run(check_exec_dispatch_bounds_cold_settings_lookup())


async def check_exec_dispatch_bounds_cold_settings_lookup():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))

    async def slow():
        await asyncio.sleep(2)
        return 6

    with mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(side_effect=slow)):
        started = asyncio.get_running_loop().time()
        with pytest.raises(HTTPException) as caught:
            await DevelopmentService().execute(principal, "workspace", "exec_start", {"command": "echo"})
    assert caught.value.status_code == 504
    assert asyncio.get_running_loop().time() - started < 0.8


async def check_exec_dispatch_bounds_slow_preflight():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))
    service = DevelopmentService()

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(2)

    with (
        mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=6)),
        mock.patch("ragtime.userspace.development_service.authorize_external_content", new=mock.AsyncMock()),
        mock.patch.object(service, "_workspace", new=mock.AsyncMock(side_effect=slow)),
        mock.patch.object(service, "_audit_operation", new=mock.AsyncMock()),
        mock.patch.object(service, "_exec", new=mock.AsyncMock(return_value={})),
        mock.patch.object(userspace_runtime_service, "_runtime_manager_request", new=mock.AsyncMock()) as request,
    ):
        started = asyncio.get_running_loop().time()
        with pytest.raises(HTTPException) as caught:
            await service.execute(principal, "workspace", "exec_start", {"command": "echo"})
    assert caught.value.status_code == 504
    assert asyncio.get_running_loop().time() - started < 1.5
    request.assert_not_awaited()


@pytest.mark.parametrize("slow_lookup", ["session", "settings"])
def test_exec_deadline_bounds_lookup(slow_lookup):
    asyncio.run(check_exec_deadline_bounds_lookup(slow_lookup))


async def check_exec_deadline_bounds_lookup(slow_lookup):
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))
    service = DevelopmentService()

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(2)

    session = mock.AsyncMock(return_value=SimpleNamespace(session=SimpleNamespace(provider_session_id="p")))
    settings = mock.AsyncMock(return_value={})
    if slow_lookup == "session":
        session.side_effect = slow
    else:
        settings.side_effect = slow
    started = asyncio.get_running_loop().time()
    with (
        mock.patch.object(userspace_runtime_service, "get_runtime_session", new=session),
        mock.patch.object(userspace_runtime_service, "_runtime_manager_request", new=mock.AsyncMock()) as request,
        mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=6)),
        mock.patch("ragtime.core.app_settings.get_app_settings", new=settings),
    ):
        with pytest.raises(HTTPException) as caught:
            await service._exec(principal, "workspace", "exec_start", {"command": "echo"})
    assert caught.value.status_code == 504
    assert asyncio.get_running_loop().time() - started < 1.5
    request.assert_not_awaited()


async def check_exec_start_without_wait_still_bounds_post():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))
    service = DevelopmentService()

    async def slow_post(*_args, **_kwargs):
        await asyncio.sleep(2)
        return {"id": "job"}

    with (
        mock.patch.object(
            userspace_runtime_service, "get_runtime_session", new=mock.AsyncMock(return_value=SimpleNamespace(session=SimpleNamespace(provider_session_id="p")))
        ),
        mock.patch.object(userspace_runtime_service, "_runtime_manager_request", new=mock.AsyncMock(side_effect=slow_post)) as request,
        mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=6)),
        mock.patch("ragtime.core.app_settings.get_app_settings", new=mock.AsyncMock(return_value={})),
        mock.patch("ragtime.core.userspace_limits.resolve_userspace_exec_timeout", return_value=30),
    ):
        with pytest.raises(HTTPException) as caught:
            await service._exec(principal, "workspace", "exec_start", {"command": "echo"})
    assert caught.value.status_code == 504
    assert request.await_count == 1


async def check_exec_start_wait_uses_remaining_budget():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))
    service = DevelopmentService()

    async def slow_post(*_args, **_kwargs):
        await asyncio.sleep(0.1)
        return {"id": "job", "status": "running"}

    with (
        mock.patch.object(
            userspace_runtime_service, "get_runtime_session", new=mock.AsyncMock(return_value=SimpleNamespace(session=SimpleNamespace(provider_session_id="p")))
        ),
        mock.patch.object(userspace_runtime_service, "_runtime_manager_request", new=mock.AsyncMock(side_effect=slow_post)) as request,
        mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=6)),
        mock.patch("ragtime.core.app_settings.get_app_settings", new=mock.AsyncMock(return_value={})),
        mock.patch("ragtime.core.userspace_limits.resolve_userspace_exec_timeout", return_value=30),
        mock.patch.object(service, "_wait_for_exec", new=mock.AsyncMock(return_value={})) as wait,
    ):
        await service._exec(principal, "workspace", "exec_start", {"command": "echo", "wait_seconds": 1})
    assert wait.await_args is not None
    assert 0 < wait.await_args.args[5] < 0.95
    assert request.await_count == 1
    assert request.await_args is not None
    assert request.await_args.kwargs["retry_safe"] is False


def test_exec_get_wait_preserves_cursor():
    asyncio.run(check_exec_get_wait_preserves_cursor())


async def check_exec_get_wait_preserves_cursor():
    principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"exec"}))
    service = DevelopmentService()
    with (
        mock.patch.object(
            userspace_runtime_service, "get_runtime_session", new=mock.AsyncMock(return_value=SimpleNamespace(session=SimpleNamespace(provider_session_id="p")))
        ),
        mock.patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=60)),
        mock.patch.object(
            userspace_runtime_service,
            "_runtime_manager_request",
            new=mock.AsyncMock(side_effect=[{"status": "running", "cursor": 7}, {"status": "complete", "cursor": 12}]),
        ) as request,
    ):
        result = await service._exec(principal, "workspace", "exec_get", {"job_id": "job", "cursor": 7, "limit": 5, "wait_seconds": 1})
    assert result["cursor"] == 12
    assert request.await_count == 2
    assert all(call.args[1] == "/sessions/p/exec-jobs/job?cursor=7&limit=5" for call in request.await_args_list)
