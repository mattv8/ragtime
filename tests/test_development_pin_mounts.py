import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_file_authority import pinned_file_authority, saved_file_authority
from ragtime.userspace.development_service import DevelopmentService, userspace_service
from ragtime.userspace.models import CreateWorkspaceMountRequest, UpdateWorkspaceMountRequest
from ragtime.userspace.runtime_service import userspace_runtime_service, workspace_lifecycle_lock
from ragtime.userspace.service import UserSpaceService


def test_saved_pin_refuses_new_mount(tmp_path):
    asyncio.run(_saved_pin_refuses_new_mount(tmp_path))


async def _saved_pin_refuses_new_mount(tmp_path):
    service = UserSpaceService()
    source = tmp_path / "source"
    source.mkdir()
    mounts = []
    service.resolve_workspace_mounts_for_runtime = AsyncMock(side_effect=lambda _: list(mounts))
    service._resolve_workspace_file_path = lambda workspace_id, relative_path: tmp_path / "files" / relative_path
    with pinned_file_authority(saved_file_authority("workspace")):
        await service._resolve_workspace_tree_file_path("workspace", "mounted/file")
        mounts.append({"target_path": "/workspace/mounted", "source_local_path": str(source)})
        with pytest.raises(HTTPException) as error:
            await service._resolve_workspace_tree_file_path("workspace", "mounted/file")
    assert error.value.status_code == 409
    assert isinstance(error.value.detail, dict)
    assert cast(Any, error.value.detail)["code"] == "file_authority_changed"
    assert not (source / "file").exists()


def test_saved_pin_preserves_existing_mount(tmp_path):
    asyncio.run(_saved_pin_preserves_existing_mount(tmp_path))


async def _saved_pin_preserves_existing_mount(tmp_path):
    service = UserSpaceService()
    source = tmp_path / "source"
    source.mkdir()
    service.resolve_workspace_mounts_for_runtime = AsyncMock(return_value=[{"target_path": "/workspace/mounted", "source_local_path": str(source)}])
    with pinned_file_authority(saved_file_authority("workspace")):
        path = await service._resolve_workspace_tree_file_path("workspace", "mounted/file")
        path.write_text("content")
        assert await service._resolve_workspace_tree_file_path("workspace", "mounted/file") == path
    assert (source / "file").read_text() == "content"


@pytest.mark.parametrize("replacement", ["removed", "changed", "nested"])
def test_saved_pin_refuses_mount_retarget(tmp_path, replacement):
    async def check():
        service = UserSpaceService()
        source = tmp_path / "source"
        other = tmp_path / "other"
        source.mkdir()
        other.mkdir()
        mounts = [{"target_path": "/workspace/mounted", "source_local_path": str(source)}]
        service.resolve_workspace_mounts_for_runtime = AsyncMock(side_effect=lambda _: list(mounts))
        service._resolve_workspace_file_path = lambda workspace_id, relative_path: tmp_path / "files" / relative_path
        with pinned_file_authority(saved_file_authority("workspace")):
            await service._resolve_workspace_tree_file_path("workspace", "mounted/nested/file")
            if replacement == "removed":
                mounts.clear()
            elif replacement == "changed":
                mounts[0]["source_local_path"] = str(other)
            else:
                mounts.append({"target_path": "/workspace/mounted/nested", "source_local_path": str(other)})
            with pytest.raises(HTTPException) as error:
                await service._resolve_workspace_tree_file_path("workspace", "mounted/nested/file")
            assert error.value.status_code == 409

    asyncio.run(check())


@pytest.mark.parametrize("transition", ["none", "activate", "disable", "maintenance"])
def test_dispatcher_saved_pin_mount_write(tmp_path, monkeypatch, transition):
    async def check():
        files = tmp_path / "workspace" / "files"
        source = tmp_path / "source"
        (files / ".git").mkdir(parents=True)
        source.mkdir()
        (source / "file.txt").write_text("old")
        if transition == "activate":
            (files / "mounted").mkdir()
            (files / "mounted" / "file.txt").write_text("old")
        dispatcher = DevelopmentService()
        principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"read", "write"}))
        mount = {"target_path": "/workspace/mounted", "source_local_path": str(source)}
        mounts = [] if transition == "activate" else [mount]
        disabled = []

        async def activate(*args, **kwargs):
            if transition == "activate":
                mounts.append(mount)
            return await original_write(*args, **kwargs)

        async def git(*args, **kwargs):
            if transition == "disable":
                disabled[:] = ["mounted"]
            if transition == "maintenance":
                raise HTTPException(status_code=423, detail="maintenance")
            return SimpleNamespace(returncode=0, stdout="configured", stderr="")

        original_write = userspace_runtime_service.write_active_workspace_file_internal
        monkeypatch.setattr("ragtime.userspace.workspace_file_locks.settings.index_data_path", str(tmp_path))
        with (
            mock.patch.object(dispatcher, "_workspace", new=AsyncMock()),
            mock.patch.object(dispatcher, "_audit_operation", new=AsyncMock()),
            mock.patch.object(userspace_runtime_service, "_file_authority_root", return_value=tmp_path),
            mock.patch.object(userspace_runtime_service, "_get_active_session_row", new=AsyncMock(return_value=None)),
            mock.patch.object(userspace_runtime_service, "_get_latest_session_row", new=AsyncMock(return_value=None)),
            mock.patch.object(userspace_service, "_run_git", side_effect=git),
            mock.patch.object(userspace_service, "_workspace_files_dir", return_value=files),
            mock.patch.object(userspace_service, "_workspace_git_dir", return_value=files / ".git"),
            mock.patch.object(userspace_service, "_workspace_dir", return_value=files.parent),
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=AsyncMock(return_value=SimpleNamespace())),
            mock.patch.object(
                userspace_service, "_list_disabled_workspace_mount_target_repo_paths", new=AsyncMock(side_effect=lambda _, **kwargs: list(disabled))
            ),
            mock.patch.object(userspace_service, "resolve_workspace_mounts_for_runtime", new=AsyncMock(side_effect=lambda _: list(mounts))),
            mock.patch.object(userspace_runtime_service, "write_active_workspace_file_internal", side_effect=activate),
            mock.patch.object(userspace_service, "_resolve_effective_workspace_tool_ids", new=AsyncMock(return_value=[])),
            mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", new=AsyncMock()),
            mock.patch.object(userspace_service, "_touch_workspace", new=AsyncMock()),
            mock.patch.object(userspace_service, "_mark_workspace_code_index_dirty", new=AsyncMock()),
        ):
            async with userspace_runtime_service.workspace_file_authority("workspace"):
                if transition != "none":
                    with pytest.raises(HTTPException) as error:
                        await dispatcher._execute_unprotected(
                            principal, "workspace", "file_write", {"path": "mounted/file.txt", "content": "new", "expected_hash": dispatcher._hash("old")}
                        )
                    if transition == "maintenance":
                        assert error.value.status_code == 423
                    else:
                        assert cast(Any, error.value.detail)["code"] == "file_authority_changed"
                    assert (source / "file.txt").read_text() == "old"
                    if transition == "activate":
                        assert (files / "mounted" / "file.txt").read_text() == "old"
                    else:
                        assert not (files / "mounted" / "file.txt").exists()
                    return
                await dispatcher._execute_unprotected(
                    principal, "workspace", "file_write", {"path": "mounted/file.txt", "content": "new", "expected_hash": dispatcher._hash("old")}
                )
                result = await dispatcher._execute_unprotected(principal, "workspace", "file_read", {"path": "mounted/file.txt"})
        assert result["content"] == "new"
        assert (source / "file.txt").read_text() == "new"
        assert not (files / "mounted" / "file.txt").exists()

    asyncio.run(check())


def test_saved_git_ensure_surfaces_maintenance_refusal(tmp_path):
    async def check():
        service = UserSpaceService()
        service._workspace_files_dir = lambda workspace_id: tmp_path
        (tmp_path / ".git").mkdir()
        service._workspace_git_dir = lambda workspace_id: tmp_path / ".git"
        service._run_git = AsyncMock(side_effect=HTTPException(status_code=423, detail="maintenance"))
        with pinned_file_authority(saved_file_authority("workspace")):
            with pytest.raises(HTTPException) as error:
                await service._ensure_workspace_git_repo("workspace")
        assert error.value.status_code == 423

    asyncio.run(check())


def test_saved_git_ensure_repairs_identity_without_gitignore(tmp_path):
    async def check():
        service = UserSpaceService()
        (tmp_path / ".git").mkdir()
        service._workspace_files_dir = lambda workspace_id: tmp_path
        service._workspace_git_dir = lambda workspace_id: tmp_path / ".git"
        service._run_git = AsyncMock(return_value=SimpleNamespace(returncode=1, stdout="", stderr=""))
        with pinned_file_authority(saved_file_authority("workspace")):
            await service._ensure_workspace_git_repo("workspace")
        calls = [call.args[1] for call in service._run_git.await_args_list]
        assert ["config", "--local", "user.name", "Ragtime User Space"] in calls
        assert any(args[:3] == ["config", "--local", "user.email"] and len(args) == 4 for args in calls)
        assert not (tmp_path / ".gitignore").exists()

    asyncio.run(check())


def test_preexisting_disabled_mount_keeps_legacy_error(tmp_path):
    async def check():
        service = UserSpaceService()
        service._list_disabled_workspace_mount_target_repo_paths = AsyncMock(return_value=["mounted"])
        with pinned_file_authority(saved_file_authority("workspace")):
            with pytest.raises(HTTPException) as error:
                await service.ensure_workspace_path_not_in_disabled_mount("workspace", "mounted/file")
        assert error.value.status_code == 409
        assert isinstance(error.value.detail, str)

    asyncio.run(check())


def test_nested_recorded_mount_disabled_with_parent_reports_authority_change(tmp_path, monkeypatch):
    async def check():
        service = UserSpaceService()
        source = tmp_path / "source"
        source.mkdir()
        service.resolve_workspace_mounts_for_runtime = AsyncMock(return_value=[{"target_path": "/workspace/m/sub", "source_local_path": str(source)}])
        rows = [SimpleNamespace(targetPath="/workspace/m"), SimpleNamespace(targetPath="/workspace/m/sub")]
        db = SimpleNamespace(workspacemount=SimpleNamespace(find_many=AsyncMock(return_value=rows)))
        monkeypatch.setattr("ragtime.userspace.service.get_db", AsyncMock(return_value=db))
        with pinned_file_authority(saved_file_authority("workspace")):
            await service._resolve_workspace_tree_file_path("workspace", "m/sub/file")
            with pytest.raises(HTTPException) as error:
                await service.ensure_workspace_path_not_in_disabled_mount("workspace", "m/sub/file")
        assert cast(Any, error.value.detail)["code"] == "file_authority_changed"
        assert await service._list_disabled_workspace_mount_target_repo_paths("workspace") == ["m"]

    asyncio.run(check())


def test_mount_create_waits_for_lifecycle_fence(tmp_path, monkeypatch):
    async def check():
        service = UserSpaceService()
        service._enforce_workspace_access = AsyncMock()
        service._get_scoped_mount_source = AsyncMock(
            return_value=SimpleNamespace(id="source", approved_paths=["."], source_type="filesystem", mount_backend="local", connection_config={})
        )
        monkeypatch.setattr(service, "_workspace_mount_from_record", lambda record, mount_source=None: record)
        created = asyncio.Event()

        async def create(**kwargs):
            created.set()
            return kwargs["data"]

        db = SimpleNamespace(
            workspacemount=SimpleNamespace(count=AsyncMock(return_value=0), create=create),
            workspace=SimpleNamespace(update=AsyncMock()),
        )
        monkeypatch.setattr("ragtime.userspace.service.get_db", AsyncMock(return_value=db))
        monkeypatch.setattr(userspace_runtime_service, "_file_authority_root", lambda: tmp_path)
        request = CreateWorkspaceMountRequest(mount_source_id="source", source_path=".", target_path="/workspace/mounted")
        async with workspace_lifecycle_lock("workspace", data_root=tmp_path):
            task = asyncio.create_task(service.create_workspace_mount("workspace", "user", request))
            await asyncio.sleep(0.1)
            assert not created.is_set()
        await asyncio.wait_for(task, timeout=2)
        assert created.is_set()

    asyncio.run(check())


def test_same_target_update_waits_for_lifecycle_fence(tmp_path, monkeypatch):
    async def check():
        service = UserSpaceService()
        service._enforce_workspace_access = AsyncMock()
        service._enforce_workspace_mount_edit_access = AsyncMock()
        reached_write = asyncio.Event()
        updated = asyncio.Event()
        source = SimpleNamespace(sourceType="filesystem", enabled=True)
        row = SimpleNamespace(targetPath="/workspace/mounted", mountSource=source, enabled=True, autoSyncEnabled=False)

        async def invalidate(mount_id):
            reached_write.set()

        async def update(**_kwargs):
            updated.set()
            return row

        service._invalidate_workspace_mount_sync_preview = invalidate
        db = SimpleNamespace(
            workspacemount=SimpleNamespace(find_first=AsyncMock(return_value=row), update=update),
            workspace=SimpleNamespace(update=AsyncMock()),
        )
        monkeypatch.setattr("ragtime.userspace.service.get_db", AsyncMock(return_value=db))
        monkeypatch.setattr(userspace_runtime_service, "_file_authority_root", lambda: tmp_path)
        monkeypatch.setattr(service, "_userspace_mount_source_from_record", lambda *args, **kwargs: None)
        monkeypatch.setattr(service, "_workspace_mount_from_record", lambda *args, **kwargs: row)
        request = UpdateWorkspaceMountRequest(target_path="/workspace/mounted")
        async with workspace_lifecycle_lock("workspace", data_root=tmp_path):
            task = asyncio.create_task(service.update_workspace_mount("workspace", "user", "mount", request))
            await asyncio.wait_for(reached_write.wait(), 2)
            row.targetPath = "/workspace/other"
            await asyncio.sleep(0.05)
            assert not updated.is_set()
        await asyncio.wait_for(task, 2)
        assert updated.is_set()

    asyncio.run(check())
