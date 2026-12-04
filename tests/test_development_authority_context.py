import asyncio
import hashlib
import os
import stat
import tempfile
import unittest
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

from fastapi import HTTPException

from ragtime.core.runtime_manager_client import RuntimeSessionStale
from ragtime.userspace import development_file_authority as authority_module
from ragtime.userspace.development_file_authority import (
    acquire_lifecycle_lock,
    file_authority_changed_detail,
    lifecycle_lock_path,
    release_lifecycle_lock,
    workspace_lifecycle_lock,
)
from ragtime.userspace.runtime_service import UserSpaceRuntimeService

WORKSPACE = "workspace-1"
HEALTHY = {"metadata": {"runtime_capabilities": {"workspace_file_authority": True}}}


def _row(*, row_id: str = "row-1", state: str = "running", provider_session_id: str = "pid") -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=row_id,
        workspaceId=WORKSPACE,
        leasedByUserId="user",
        state=state,
        runtimeProvider=UserSpaceRuntimeService()._runtime_provider_name(),
        providerSessionId=provider_session_id,
        previewInternalUrl=None,
        launchFramework=None,
        launchCommand=None,
        launchCwd=None,
        launchPort=None,
        createdAt=now,
        updatedAt=now,
        lastHeartbeatAt=now,
        idleExpiresAt=now,
        ttlExpiresAt=now,
    )


class LifecycleLockTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_lock_path_is_hashed_under_userspace_directory(self) -> None:
        expected = self.root / "_userspace" / "file-authority-locks" / (hashlib.sha256(WORKSPACE.encode()).hexdigest() + ".lock")
        self.assertEqual(expected, lifecycle_lock_path(WORKSPACE, self.root))

    async def test_lock_directory_and_file_are_private_and_never_unlinked(self) -> None:
        fd = await acquire_lifecycle_lock(WORKSPACE, data_root=self.root)
        path = lifecycle_lock_path(WORKSPACE, self.root)
        self.assertEqual(0o700, stat.S_IMODE(os.stat(path.parent).st_mode))
        self.assertEqual(0o600, stat.S_IMODE(os.stat(path).st_mode))
        release_lifecycle_lock(fd)
        self.assertTrue(path.exists())

    async def test_second_holder_fails_closed_then_succeeds_after_release(self) -> None:
        fd = await acquire_lifecycle_lock(WORKSPACE, data_root=self.root)
        with self.assertRaises(HTTPException) as caught:
            await acquire_lifecycle_lock(WORKSPACE, data_root=self.root, timeout_seconds=0.05, poll_seconds=0.01)
        self.assertEqual(503, caught.exception.status_code)
        release_lifecycle_lock(fd)
        second = await acquire_lifecycle_lock(WORKSPACE, data_root=self.root)
        release_lifecycle_lock(second)

    async def test_cancelled_waiter_leaves_no_descriptor_behind(self) -> None:
        fd = await acquire_lifecycle_lock(WORKSPACE, data_root=self.root)
        before = len(os.listdir("/dev/fd"))
        waiter = asyncio.create_task(acquire_lifecycle_lock(WORKSPACE, data_root=self.root, timeout_seconds=5, poll_seconds=0.01))
        await asyncio.sleep(0.05)
        waiter.cancel()
        with suppress(asyncio.CancelledError):
            await waiter
        self.assertEqual(before, len(os.listdir("/dev/fd")))
        release_lifecycle_lock(fd)

    async def test_context_manager_releases_lock_on_exception(self) -> None:
        with self.assertRaises(ValueError):
            async with workspace_lifecycle_lock(WORKSPACE, data_root=self.root):
                raise ValueError("boom")
        fd = await acquire_lifecycle_lock(WORKSPACE, data_root=self.root, timeout_seconds=0.05, poll_seconds=0.01)
        release_lifecycle_lock(fd)


class FileAuthorityContextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.service = UserSpaceRuntimeService()
        self.request = mock.AsyncMock(return_value={})
        self.status = mock.AsyncMock(return_value={"state": "running", "file_authority": "worker-7"})
        self.active_row = mock.AsyncMock(return_value=None)
        self.latest_row = mock.AsyncMock(return_value=None)
        self.patches = [
            mock.patch.object(self.service, "_file_authority_root", return_value=Path(self._tmp.name)),
            mock.patch.object(self.service, "_require_runtime_manager"),
            mock.patch.object(self.service, "_runtime_manager_request", new=self.request),
            mock.patch.object(self.service, "_runtime_provider_get_status", new=self.status),
            mock.patch.object(self.service, "_get_active_session_row", new=self.active_row),
            mock.patch.object(self.service, "_get_latest_session_row", new=self.latest_row),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in reversed(self.patches):
            patch.stop()
        self._tmp.cleanup()

    def _active(self, row: SimpleNamespace) -> None:
        self.active_row.return_value = row

    def _health_true(self) -> None:
        self.request.side_effect = lambda method, path, **kwargs: HEALTHY if path == "/health" else {}

    async def test_saved_authority_without_live_row_skips_manager(self) -> None:
        async with self.service.workspace_file_authority(WORKSPACE) as authority:
            self.assertTrue(authority.is_saved)
            self.assertEqual("saved", authority.worker_session_id)
        self.request.assert_not_awaited()

    async def test_saved_authority_rejects_stopping_latest_row(self) -> None:
        self.latest_row.return_value = _row(state="stopping")
        with self.assertRaises(HTTPException) as caught:
            async with self.service.workspace_file_authority(WORKSPACE):
                pass
        self.assertEqual(409, caught.exception.status_code)

    async def test_saved_authority_rejects_failed_stop(self) -> None:
        row = _row(state="stopped")
        row.lastError = "provider stop failed"
        self.latest_row.return_value = row
        with self.assertRaises(HTTPException) as caught:
            async with self.service.workspace_file_authority(WORKSPACE):
                pass
        detail = cast(object, caught.exception.detail)
        assert isinstance(detail, dict)
        self.assertEqual("file_authority_changed", detail["code"])

    async def test_saved_authority_accepts_only_exact_invalidation_marker(self) -> None:
        row = _row(state="stopped")
        row.lastError = "Workspace snapshot restore invalidated active runtime state"
        self.latest_row.return_value = row
        async with self.service.workspace_file_authority(WORKSPACE) as authority:
            self.assertTrue(authority.is_saved)
        row.lastError += ". Provider stop failed: timeout"
        with self.assertRaises(HTTPException):
            async with self.service.workspace_file_authority(WORKSPACE):
                pass

    async def test_provider_stop_requires_terminal_confirmation_without_error(self) -> None:
        self.request.return_value = {"state": "stopped", "last_error": None}
        await self.service._runtime_provider_stop_session("pid")
        self.request.assert_awaited_once_with("POST", "/sessions/pid/stop", retry_safe=False)
        for response in (None, {}, {"state": "running"}, {"state": "stopped", "last_error": "Worker stop timed out"}):
            with self.subTest(response=response):
                self.request.return_value = response
                with self.assertRaises(HTTPException) as caught:
                    await self.service._runtime_provider_stop_session("pid")
                self.assertEqual(502, caught.exception.status_code)

    async def test_restart_and_invalidation_wait_for_lifecycle_lock(self) -> None:
        held = await acquire_lifecycle_lock(WORKSPACE, data_root=Path(self._tmp.name))
        invalidate = mock.AsyncMock()
        try:
            with (
                mock.patch.object(authority_module, "LOCK_TIMEOUT_SECONDS", 0.05),
                mock.patch("ragtime.userspace.runtime_service.userspace_service.enforce_workspace_role", new=mock.AsyncMock()),
                mock.patch.object(self.service, "_invalidate_workspace_runtime_state_locked", new=invalidate),
            ):
                for operation in (self.service.restart_devserver(WORKSPACE, "user"), self.service.invalidate_workspace_runtime_state(WORKSPACE)):
                    with self.assertRaises(HTTPException) as caught:
                        await operation
                    self.assertEqual(503, caught.exception.status_code)
        finally:
            release_lifecycle_lock(held)
        self.active_row.assert_not_awaited()
        invalidate.assert_not_awaited()

    async def test_invalidation_and_restart_reject_same_workspace_pin(self) -> None:
        with mock.patch("ragtime.userspace.runtime_service.userspace_service.enforce_workspace_role", new=mock.AsyncMock()):
            async with self.service.workspace_file_authority(WORKSPACE):
                for operation in (self.service.restart_devserver(WORKSPACE, "user"), self.service.invalidate_workspace_runtime_state(WORKSPACE)):
                    with self.assertRaises(HTTPException) as caught:
                        await asyncio.wait_for(operation, timeout=0.5)
                    self.assertEqual(409, caught.exception.status_code)

    async def test_restart_releases_lock_before_start(self) -> None:
        async def start(workspace_id, user_id):
            async with workspace_lifecycle_lock(workspace_id, data_root=Path(self._tmp.name), timeout_seconds=0.05):
                return SimpleNamespace(
                    workspace_id=workspace_id,
                    session_id="session",
                    state="running",
                    runtime_operation_id=None,
                    runtime_operation_phase=None,
                    runtime_operation_started_at=None,
                    runtime_operation_updated_at=None,
                )

        with (
            mock.patch("ragtime.userspace.runtime_service.userspace_service.enforce_workspace_role", new=mock.AsyncMock()),
            mock.patch.object(self.service, "start_runtime_session", side_effect=start),
            mock.patch.object(self.service, "_audit", new=mock.AsyncMock()),
        ):
            result = await self.service.restart_devserver(WORKSPACE, "user")
        self.assertTrue(result.success)

    async def test_invalidation_persists_uncertain_stop_and_blocks_saved_authority(self) -> None:
        row = _row()
        model = SimpleNamespace(find_many=mock.AsyncMock(return_value=[row]), update=mock.AsyncMock())
        self.request.return_value = {"state": "stopped", "last_error": "Worker stop timed out"}
        with (
            mock.patch("ragtime.userspace.runtime_service.get_db", new=mock.AsyncMock()),
            mock.patch.object(self.service, "_runtime_session_model", return_value=model),
            mock.patch.object(self.service, "_invalidate_workspace_runtime_caches", new=mock.AsyncMock()),
            mock.patch.object(self.service, "bump_workspace_generation", new=mock.AsyncMock()),
        ):
            await self.service.invalidate_workspace_runtime_state(WORKSPACE)
        last_error = model.update.await_args.kwargs["data"]["lastError"]
        self.assertIn("Provider stop failed", last_error)
        stopped = _row(state="stopped")
        stopped.lastError = last_error
        self.latest_row.return_value = stopped
        with self.assertRaises(HTTPException):
            async with self.service.workspace_file_authority(WORKSPACE):
                pass

    async def test_stop_waits_on_same_lifecycle_lock_as_start(self) -> None:
        held = await acquire_lifecycle_lock(WORKSPACE, data_root=Path(self._tmp.name))
        stop = mock.AsyncMock()
        try:
            with (
                mock.patch.object(authority_module, "LOCK_TIMEOUT_SECONDS", 0.05),
                mock.patch("ragtime.userspace.runtime_service.userspace_service.enforce_workspace_role", new=mock.AsyncMock()),
                mock.patch.object(self.service, "_stop_runtime_session_locked", new=stop),
            ):
                with self.assertRaises(HTTPException) as caught:
                    await self.service.stop_runtime_session(WORKSPACE, "user")
        finally:
            release_lifecycle_lock(held)
        self.assertEqual(503, caught.exception.status_code)
        stop.assert_not_awaited()

    async def test_saved_scope_manager_query_rejects_unsupported_manager(self) -> None:
        self.request.return_value = {"metadata": {"runtime_capabilities": {}}}
        with self.assertRaises(HTTPException) as caught:
            async with self.service.workspace_file_authority(WORKSPACE):
                await self.service._manager_file_authority_query(WORKSPACE)
        self.assertEqual(409, caught.exception.status_code)
        self.status.assert_not_awaited()

    async def test_live_authority_pins_row_and_immutable_worker(self) -> None:
        self._active(_row())
        self._health_true()
        async with self.service.workspace_file_authority(WORKSPACE) as authority:
            self.assertEqual("row-1", authority.row_id)
            self.assertEqual("pid", authority.provider_session_id)
            self.assertEqual("worker-7", authority.worker_session_id)
        self.status.assert_awaited_once()

    async def test_live_authority_rejects_unsupported_manager_before_status(self) -> None:
        self._active(_row())
        self.request.return_value = {"metadata": {"runtime_capabilities": {"workspace_file_authority": False}}}
        with self.assertRaises(HTTPException) as caught:
            async with self.service.workspace_file_authority(WORKSPACE):
                pass
        self.assertEqual(409, caught.exception.status_code)
        self.status.assert_not_awaited()

    async def test_live_authority_rejects_starting_row_and_status(self) -> None:
        self._health_true()
        self._active(_row(state="starting"))
        with self.assertRaises(HTTPException):
            async with self.service.workspace_file_authority(WORKSPACE):
                pass
        self._active(_row())
        for status in ({"state": "starting", "file_authority": "worker-7"}, {"state": "stopping", "file_authority": "worker-7"}):
            self.status.return_value = status
            with self.assertRaises(HTTPException):
                async with self.service.workspace_file_authority(WORKSPACE):
                    pass

    async def test_live_authority_rejects_ambiguous_worker_identity(self) -> None:
        self._health_true()
        self._active(_row())
        for status in ({"state": "running"}, {"state": "running", "file_authority": ""}, {"state": "running", "file_authority": "saved"}):
            self.status.return_value = status
            with self.assertRaises(HTTPException) as caught:
                async with self.service.workspace_file_authority(WORKSPACE):
                    pass
            self.assertEqual(409, caught.exception.status_code)

    async def test_upstream_missing_session_still_reports_stale(self) -> None:
        self._health_true()
        self._active(_row())
        self.status.return_value = None
        with self.assertRaises(RuntimeSessionStale):
            async with self.service.workspace_file_authority(WORKSPACE):
                pass

    async def test_move_sends_pinned_worker_even_if_status_later_names_another_worker(self) -> None:
        self._health_true()
        self._active(_row())
        async with self.service.workspace_file_authority(WORKSPACE):
            self.status.return_value = {"state": "running", "file_authority": "worker-8"}
            self.request.side_effect = None
            self.request.reset_mock()
            self.request.return_value = {}
            await self.service.move_active_workspace_file_internal(WORKSPACE, "a.txt", "b.txt")
        assert self.request.await_args is not None
        path = self.request.await_args.args[1]
        self.assertEqual("/sessions/pid/fs/move?file_authority=worker-7", path)

    async def test_pinned_row_replacement_reports_file_authority_changed(self) -> None:
        self._health_true()
        for replacement in (_row(row_id="row-2"), _row(provider_session_id="other"), _row(state="starting"), None):
            with self.subTest(replacement=replacement):
                self._active(_row())
                async with self.service.workspace_file_authority(WORKSPACE):
                    self.request.reset_mock()
                    self.active_row.return_value = replacement
                    with self.assertRaises(HTTPException) as caught:
                        await self.service.move_active_workspace_file_internal(WORKSPACE, "a.txt", "b.txt")
                    self.assertEqual(caught.exception.status_code, 409)
                    self.assertEqual(caught.exception.detail, file_authority_changed_detail())
                self.request.assert_not_awaited()

    async def test_saved_authority_rejects_active_row_on_move(self) -> None:
        async with self.service.workspace_file_authority(WORKSPACE):
            self._active(_row())
            with self.assertRaises(HTTPException) as caught:
                await self.service.move_active_workspace_file_internal(WORKSPACE, "a.txt", "b.txt")
        self.assertEqual(409, caught.exception.status_code)
        self.assertEqual(caught.exception.detail, file_authority_changed_detail())
        self.request.assert_not_awaited()

    async def test_saved_move_returns_false_for_saved_tree(self) -> None:
        async with self.service.workspace_file_authority(WORKSPACE):
            self.assertFalse(await self.service.move_active_workspace_file_internal(WORKSPACE, "a.txt", "b.txt"))
        self.request.assert_not_awaited()

    async def test_legacy_move_keeps_defaults_without_query_or_flags(self) -> None:
        self._active(_row())
        self.request.return_value = {}
        await self.service.move_active_workspace_file_internal(WORKSPACE, "a.txt", "b.txt")
        assert self.request.await_args is not None
        args, kwargs = self.request.await_args.args, self.request.await_args.kwargs
        self.assertEqual(("POST", "/sessions/pid/fs/move"), args)
        self.assertEqual({"old_path": "a.txt", "new_path": "b.txt"}, kwargs["json_payload"])

    async def test_cas_move_without_authority_is_rejected_before_post(self) -> None:
        self._active(_row())
        with self.assertRaises(HTTPException) as caught:
            await self.service.move_active_workspace_file_internal(
                WORKSPACE,
                "a.txt",
                "b.txt",
                expected_content_hash="abc",
                require_content_hash=True,
            )
        self.assertEqual(409, caught.exception.status_code)
        self.request.assert_not_awaited()

    async def test_cas_move_with_authority_passes_hash_flags_and_worker(self) -> None:
        self._health_true()
        self._active(_row())
        async with self.service.workspace_file_authority(WORKSPACE):
            self.request.reset_mock()
            self.request.side_effect = None
            self.request.return_value = {}
            await self.service.move_active_workspace_file_internal(
                WORKSPACE,
                "a.txt",
                "b.txt",
                expected_content_hash="abc",
                require_content_hash=True,
            )
        assert self.request.await_args is not None
        self.assertEqual("/sessions/pid/fs/move?file_authority=worker-7", self.request.await_args.args[1])
        self.assertEqual(
            {"old_path": "a.txt", "new_path": "b.txt", "expected_content_hash": "abc", "require_content_hash": True},
            self.request.await_args.kwargs["json_payload"],
        )

    async def test_write_with_authority_sends_worker_query(self) -> None:
        self._health_true()
        self._active(_row())
        async with self.service.workspace_file_authority(WORKSPACE):
            self.request.reset_mock()
            self.request.side_effect = None
            self.request.return_value = {}
            await self.service.write_active_workspace_file_internal(
                WORKSPACE,
                "a.txt",
                "data",
                expected_content_hash=None,
                require_content_hash=False,
                artifact_metadata=None,
            )
        assert self.request.await_args is not None
        self.assertIn("?file_authority=worker-7", self.request.await_args.args[1])

    async def test_nested_same_workspace_scope_reuses_pin_without_reacquiring_lock(self) -> None:
        self._health_true()
        self._active(_row())
        with mock.patch.object(authority_module, "LOCK_TIMEOUT_SECONDS", 0.05):
            async with self.service.workspace_file_authority(WORKSPACE) as outer:
                async with self.service.workspace_file_authority(WORKSPACE) as inner:
                    self.assertIs(outer, inner)
                    self.assertEqual("worker-7", inner.worker_session_id)
        self.status.assert_awaited_once()

    async def test_nested_scope_for_other_workspace_is_not_reused(self) -> None:
        self._health_true()
        self._active(_row())
        self.assertIsNone(authority_module.current_file_authority("other-workspace"))
        async with self.service.workspace_file_authority(WORKSPACE):
            self.assertIsNone(authority_module.current_file_authority("other-workspace"))
        self.assertIsNone(authority_module.current_file_authority(WORKSPACE))

    async def test_git_without_pin_keeps_legacy_unguarded_call(self) -> None:
        with mock.patch.object(self.service, "_runtime_workspace_git_command", new=mock.AsyncMock(return_value={"returncode": 0})) as git:
            await self.service.run_workspace_git_command_internal(WORKSPACE, args=["status"])
        assert git.await_args is not None
        self.assertIsNone(git.await_args.kwargs["file_authority"])
        self.status.assert_not_awaited()

    async def test_git_inside_pin_passes_pinned_worker(self) -> None:
        self._health_true()
        self._active(_row())
        with mock.patch.object(self.service, "_runtime_workspace_git_command", new=mock.AsyncMock(return_value={"returncode": 0})) as git:
            async with self.service.workspace_file_authority(WORKSPACE):
                await self.service.run_workspace_git_command_internal(WORKSPACE, args=["status"])
        assert git.await_args is not None
        self.assertEqual("worker-7", git.await_args.kwargs["file_authority"])

    async def test_scoped_git_preserves_authority_loss_without_replay(self) -> None:
        self._health_true()
        self._active(_row())
        async with self.service.workspace_file_authority(WORKSPACE):
            self.request.side_effect = HTTPException(status_code=409, detail='{"detail":{"code":"file_authority_changed","message":"x"}}')
            with self.assertRaises(HTTPException) as changed:
                await self.service.run_workspace_git_command_internal(WORKSPACE, args=["init"])
        detail = cast(object, changed.exception.detail)
        assert isinstance(detail, dict)
        assert self.request.await_args is not None
        self.assertEqual("file_authority_changed", detail["code"])
        self.assertTrue(self.request.await_args.kwargs["surface_error_status"])
        self.assertFalse(self.request.await_args.kwargs["retry_safe"])

    async def test_pinned_move_surfaces_structured_authority_change_and_upstream_cas_conflict(self) -> None:
        self._health_true()
        self._active(_row())
        async with self.service.workspace_file_authority(WORKSPACE):
            self.request.side_effect = HTTPException(
                status_code=409,
                detail='{"detail":{"code":"file_authority_changed","message":"x"}}',
            )
            with self.assertRaises(HTTPException) as changed:
                await self.service.move_active_workspace_file_internal(WORKSPACE, "a", "b", expected_content_hash="h", require_content_hash=True)
            self.assertEqual(409, changed.exception.status_code)
            detail = cast(object, changed.exception.detail)
            assert isinstance(detail, dict)
            self.assertEqual("file_authority_changed", detail["code"])
            self.request.side_effect = HTTPException(status_code=409, detail="content hash mismatch")
            with self.assertRaises(HTTPException) as cas:
                await self.service.move_active_workspace_file_internal(WORKSPACE, "a", "b", expected_content_hash="h", require_content_hash=True)
            self.assertEqual(409, cas.exception.status_code)
            self.request.side_effect = HTTPException(status_code=400, detail="bad path")
            with self.assertRaises(HTTPException) as other:
                await self.service.move_active_workspace_file_internal(WORKSPACE, "a", "b")
            self.assertEqual(502, other.exception.status_code)

    async def test_pinned_write_and_delete_are_routed_with_worker_query(self) -> None:
        self._health_true()
        self._active(_row())
        async with self.service.workspace_file_authority(WORKSPACE):
            self.request.reset_mock()
            self.request.side_effect = None
            self.request.return_value = {}
            self.assertTrue(await self.service.delete_active_workspace_file_internal(WORKSPACE, "a.txt"))
        assert self.request.await_args is not None
        self.assertIn("?file_authority=worker-7", self.request.await_args.args[1])
        self.assertEqual("DELETE", self.request.await_args.args[0])

    async def test_ensure_session_row_refuses_to_nest_under_pinned_scope(self) -> None:
        self._health_true()
        self._active(_row())
        unfenced = mock.AsyncMock()
        with mock.patch.object(self.service, "_ensure_session_row_unfenced", new=unfenced):
            async with self.service.workspace_file_authority(WORKSPACE):
                with self.assertRaises(HTTPException) as caught:
                    await self.service._ensure_session_row(WORKSPACE, "user")
        self.assertEqual(409, caught.exception.status_code)
        unfenced.assert_not_awaited()

    async def test_ensure_session_row_waits_on_lifecycle_lock_before_gc_fence(self) -> None:
        held = await acquire_lifecycle_lock(WORKSPACE, data_root=Path(self._tmp.name))
        unfenced = mock.AsyncMock()
        try:
            with (
                mock.patch.object(authority_module, "LOCK_TIMEOUT_SECONDS", 0.05),
                mock.patch.object(self.service, "_ensure_session_row_unfenced", new=unfenced),
            ):
                with self.assertRaises(HTTPException) as caught:
                    await self.service._ensure_session_row(WORKSPACE, "user")
        finally:
            release_lifecycle_lock(held)
        self.assertEqual(503, caught.exception.status_code)
        unfenced.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
