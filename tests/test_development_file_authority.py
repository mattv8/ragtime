import asyncio
import hashlib
import tempfile
from pathlib import Path
from typing import cast

import pytest
from fastapi import HTTPException

from runtime.manager import service as manager_service
from tests import test_runtime_file_io_coordination as helpers


def test_live_move_rejects_stale_source_hash():
    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = helpers.RuntimeFileCoordinationTests()._install(service, Path(tmp), "one", "workspace")
            source = Path(tmp) / "files" / "old.txt"
            source.write_text("new content")
            old_hash = hashlib.sha256(b"old content").hexdigest()
            with pytest.raises(HTTPException) as error:
                await service.move_file(session.id, "old.txt", "new.txt", expected_content_hash=old_hash, require_content_hash=True)
            assert error.value.status_code == 409
            assert source.read_text() == "new content"
            assert not (source.parent / "new.txt").exists()

    asyncio.run(check())


def _authority_session(helper_cls, service, root, session_id="one", workspace_id="workspace"):
    return helper_cls()._install(service, Path(root), session_id, workspace_id)


@pytest.mark.parametrize("read_only", [False, True])
def test_scoped_file_operations_reject_worker_only_mount(read_only, monkeypatch):
    monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: False)

    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            source = root / "mount"
            source.mkdir()
            (source / "note.txt").write_text("mounted")
            (root / "files" / "local.txt").write_text("local")
            session.workspace_mounts = [{"target_path": "/workspace/mount", "source_local_path": str(source), "read_only": read_only}]
            authority = service._session_response(session).file_authority
            operations = [
                lambda: service.read_file(session.id, "mount/note.txt", file_authority=authority),
                lambda: service.write_file(session.id, "mount/note.txt", "changed", file_authority=authority),
                lambda: service.delete_file(session.id, "mount/note.txt", file_authority=authority),
                lambda: service.move_file(session.id, "mount/note.txt", "local2.txt", file_authority=authority),
                lambda: service.move_file(session.id, "local.txt", "mount/new.txt", file_authority=authority),
            ]
            for operation in operations:
                with pytest.raises(HTTPException) as error:
                    await operation()
                assert error.value.status_code == 409
                detail = cast(object, error.value.detail)
                assert isinstance(detail, dict)
                assert detail["code"] == "file_authority_changed"
            assert (source / "note.txt").read_text() == "mounted"
            assert (root / "files" / "local.txt").read_text() == "local"
            assert (await service.read_file(session.id, "mount/note.txt")).content == "mounted"
            if not read_only:
                await service.write_file(session.id, "mount/note.txt", "legacy")
                assert (source / "note.txt").read_text() == "legacy"
            session.workspace_mounts[0]["source_local_path"] = ""
            with pytest.raises(HTTPException) as error:
                await service.read_file(session.id, "mount/note.txt", file_authority=authority)
            detail = cast(object, error.value.detail)
            assert isinstance(detail, dict)
            assert detail["code"] == "file_authority_changed"
            session.workspace_mounts[0]["target_path"] = "/workspace"
            with pytest.raises(HTTPException) as error:
                await service.read_file(session.id, "local.txt", file_authority=authority)
            detail = cast(object, error.value.detail)
            assert isinstance(detail, dict)
            assert detail["code"] == "file_authority_changed"

    asyncio.run(check())


@pytest.mark.parametrize(
    "target,excludes,allowed",
    [
        ("/workspace/mount/nested", [], False),
        ("/workspace/mount/nested", [":(exclude,top,literal)mount"], True),
        ("/workspace/mount/nested", [":(exclude,top,literal)mount-other"], False),
        ("/workspace", [":(exclude,top,literal)mount"], False),
    ],
)
def test_scoped_git_add_requires_mount_exclusions(target, excludes, allowed, monkeypatch):
    monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: False)

    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            session.workspace_mounts = [{"target_path": target, "source_local_path": str(Path(tmp) / "missing"), "read_only": False}]
            calls = []

            async def run_git(*_args, **kwargs):
                calls.append(kwargs["args"])
                return 0, b"", b""

            monkeypatch.setattr(service, "_run_git_in_workspace_raw", run_git)
            args = ["add", "-A", "--", ".", *excludes]
            if allowed:
                await service.run_workspace_git_command("workspace", args=args, file_authority=f"{session.id}:0")
                assert calls == [args]
            else:
                with pytest.raises(HTTPException) as error:
                    await service.run_workspace_git_command("workspace", args=args, file_authority=f"{session.id}:0")
                assert error.value.status_code == 409
                detail = cast(object, error.value.detail)
                assert isinstance(detail, dict)
                assert detail["code"] == "file_authority_changed"
                assert not calls
            await service.run_workspace_git_command("workspace", args=["add", "-A"])
            assert calls[-1] == ["add", "-A"]

    asyncio.run(check())


def test_mount_refresh_invalidates_same_session_authority(monkeypatch):
    monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: False)

    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            target = Path(tmp) / "files" / "note.txt"
            target.write_text("original")
            initial = service._session_response(session).file_authority

            async def materialize(_session):
                pass

            monkeypatch.setattr(service, "_materialize_workspace_mounts", materialize)
            refreshed = await service.refresh_mounts(session.id, [], replace=True)
            assert refreshed.file_authority != initial
            with pytest.raises(HTTPException) as error:
                await service.write_file(session.id, "note.txt", "changed", file_authority=initial)
            assert error.value.status_code == 409
            assert target.read_text() == "original"
            assert (await service.read_file(session.id, "note.txt", file_authority=refreshed.file_authority)).content == "original"
            again = await service.refresh_mounts(session.id, [], replace=True)
            assert again.file_authority != refreshed.file_authority
            with pytest.raises(HTTPException):
                await service.read_file(session.id, "note.txt", file_authority=refreshed.file_authority)

    asyncio.run(check())


def test_manager_tracks_observed_file_generation(monkeypatch):
    worker = helpers.worker_service.WorkerService()
    monkeypatch.setattr(manager_service, "get_worker_service", lambda: worker)
    with tempfile.TemporaryDirectory() as tmp:
        worker_session = _authority_session(helpers.RuntimeFileCoordinationTests, worker, tmp)
        manager = manager_service.SessionManager()
        observed = worker._session_response(worker_session)
        session = manager._create_session("provider", "workspace", "user", observed, "pty")
        manager._sessions["provider"] = session
        assert manager._as_response(session).file_authority == "one:0"
        worker_session.file_generation += 1
        manager._apply_worker_state(session, worker._session_response(worker_session))
        assert manager._as_response(session).file_authority == "one:1"
        with pytest.raises(HTTPException) as error:
            manager._session_for_file_authority("provider", "one:0")
        assert error.value.status_code == 409
        assert manager._session_for_file_authority("provider", "one:1") is session


def test_scheduled_startup_invalidates_existing_file_authority(monkeypatch):
    monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: False)

    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            (Path(tmp) / "files" / "note.txt").write_text("original")
            old_authority = service._session_response(session).file_authority

            async def startup(*_args):
                pass

            monkeypatch.setattr(service, "_run_startup_pipeline", startup)
            async with service._lock:
                service._schedule_startup_locked(session)
            await service._startup_tasks[session.id]
            session.state = "running"
            new_authority = service._session_response(session).file_authority
            assert new_authority != old_authority
            with pytest.raises(HTTPException):
                await service.read_file(session.id, "note.txt", file_authority=old_authority)
            assert (await service.read_file(session.id, "note.txt", file_authority=new_authority)).content == "original"

    asyncio.run(check())


def test_session_file_ops_reject_changed_active_worker_without_writing():
    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            target = Path(tmp) / "files" / "note.txt"
            target.write_text("kept")
            for call in (
                lambda: service.read_file(session.id, "note.txt", file_authority="other-worker"),
                lambda: service.write_file(session.id, "note.txt", "changed", file_authority="other-worker"),
                lambda: service.delete_file(session.id, "note.txt", file_authority="other-worker"),
                lambda: service.move_file(session.id, "note.txt", "moved.txt", file_authority="other-worker"),
            ):
                with pytest.raises(HTTPException) as error:
                    await call()
                assert error.value.status_code == 409
                detail = cast(object, error.value.detail)
                assert isinstance(detail, dict)
                assert detail["code"] == "file_authority_changed"
            assert target.read_text() == "kept"
            assert not (target.parent / "moved.txt").exists()

    asyncio.run(check())


def test_session_file_ops_accept_matching_worker_and_legacy_omitted_authority(monkeypatch):
    monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: False)

    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            (Path(tmp) / "files" / "note.txt").write_text("legacy")
            read = await service.read_file(session.id, "note.txt", file_authority=f"{session.id}:0")
            assert read.content == "legacy"
            with pytest.raises(HTTPException) as error:
                await service.read_file(session.id, "note.txt", file_authority=session.id)
            assert error.value.status_code == 409
            legacy = await service.read_file(session.id, "note.txt")
            assert legacy.content == "legacy"

    asyncio.run(check())


def test_saved_authority_rejects_live_session_file_ops():
    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            with pytest.raises(HTTPException) as error:
                await service.write_file(session.id, "note.txt", "x", file_authority="saved")
            assert error.value.status_code == 409
            detail = cast(object, error.value.detail)
            assert isinstance(detail, dict)
            assert detail["code"] == "file_authority_changed"
            assert not (Path(tmp) / "files" / "note.txt").exists()

    asyncio.run(check())


def test_workspace_list_and_git_validate_selected_worker_or_saved_absence(monkeypatch):
    monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: False)

    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            with pytest.raises(HTTPException) as error:
                await service.list_workspace_files("workspace", file_authority="saved")
            assert error.value.status_code == 409
            detail = cast(object, error.value.detail)
            assert isinstance(detail, dict)
            assert detail["code"] == "file_authority_changed"
            with pytest.raises(HTTPException) as error:
                await service.list_workspace_files("workspace", file_authority="other-worker")
            assert error.value.status_code == 409
            with pytest.raises(HTTPException) as error:
                await service.run_workspace_git_command("workspace", args=["status"], file_authority="saved")
            assert error.value.status_code == 409
            assert (await service.list_workspace_files("workspace", file_authority=f"{session.id}:0")).files is not None
            session.state = "stopped"
            assert (await service.list_workspace_files("workspace", file_authority="saved")).files is not None
            assert (await service.list_workspace_files("workspace")).files is not None

    asyncio.run(check())


def test_move_cas_legacy_without_hash_still_moves():
    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            source = Path(tmp) / "files" / "old.txt"
            source.write_text("content")
            result = await service.move_file(session.id, "old.txt", "new.txt")
            assert result["success"] is True
            assert (Path(tmp) / "files" / "new.txt").read_text() == "content"
            assert not source.exists()

    asyncio.run(check())


@pytest.mark.parametrize("condition", ["stopped", "starting", "cleanup", "replaced", "missing_mirror"])
def test_scoped_operations_fail_closed_on_unsafe_worker(condition, monkeypatch):
    async def check():
        service = helpers.worker_service.WorkerService()
        with tempfile.TemporaryDirectory() as tmp:
            session = _authority_session(helpers.RuntimeFileCoordinationTests, service, tmp)
            monkeypatch.setattr(helpers.worker_service, "workspace_mirror_required", lambda *_: condition == "missing_mirror")
            source = Path(tmp) / "files" / "old.txt"
            source.write_text("original")
            if condition in {"stopped", "starting"}:
                session.state = condition
            elif condition == "cleanup":
                service._workspace_cleanup_tasks[session.workspace_id] = asyncio.current_task()
            elif condition == "replaced":
                service._provider_to_session[session.provider_session_id] = "replacement"
            operations = [
                lambda: service.read_file(session.id, "old.txt", file_authority=f"{session.id}:0"),
                lambda: service.write_file(session.id, "old.txt", "changed", file_authority=f"{session.id}:0"),
                lambda: service.delete_file(session.id, "old.txt", file_authority=f"{session.id}:0"),
                lambda: service.move_file(session.id, "old.txt", "new.txt", file_authority=f"{session.id}:0"),
                lambda: service.list_workspace_files(session.workspace_id, file_authority=f"{session.id}:0"),
                lambda: service.run_workspace_git_command(session.workspace_id, args=["status"], file_authority=f"{session.id}:0"),
            ]
            for operation in operations:
                with pytest.raises(HTTPException) as error:
                    await operation()
                assert error.value.status_code == 409
                detail = cast(object, error.value.detail)
                assert isinstance(detail, dict)
                assert detail["code"] == "file_authority_changed"
            assert source.read_text() == "original"
            assert not source.with_name("new.txt").exists()

    asyncio.run(check())
