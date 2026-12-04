import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import httpx
from fastapi import HTTPException

from ragtime.core import runtime_manager_client
from ragtime.core.runtime_manager_client import RuntimeSessionStale
from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_service import DevelopmentService
from ragtime.userspace.models import UserSpaceRuntimeSession, UserSpaceRuntimeSessionResponse
from ragtime.userspace.runtime_service import UserSpaceRuntimeService
from tests.test_runtime_manager_reconciliation import _worker_response


class RuntimeObservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_file_mutations_are_not_retried(self) -> None:
        service = UserSpaceRuntimeService()
        with (
            mock.patch.object(service, "_require_runtime_manager"),
            mock.patch.object(service, "_runtime_manager_request", new=mock.AsyncMock(return_value={})) as request,
        ):
            await service._runtime_provider_write_file("provider", "a", "content")
            await service._runtime_provider_delete_file("provider", "a")
        self.assertTrue(all(call.kwargs["retry_safe"] is False for call in request.await_args_list))

    async def test_provider_status_only_treats_typed_miss_as_missing(self) -> None:
        service = UserSpaceRuntimeService()
        with (
            mock.patch.object(service, "_require_runtime_manager"),
            mock.patch.object(service, "_runtime_manager_request", new=mock.AsyncMock()) as request,
            mock.patch.object(service, "_drop_provider_status_cache", new=mock.AsyncMock()) as drop,
        ):
            request.side_effect = RuntimeSessionStale("manager")
            self.assertIsNone(await service._runtime_provider_get_status("provider"))
            drop.assert_not_awaited()
            for detail in ("Runtime manager request failed (404): Not Found", "unavailable (503): (404)"):
                request.side_effect = HTTPException(status_code=502, detail=detail)
                with self.assertRaises(HTTPException):
                    await service._runtime_provider_get_status("provider")
            drop.assert_not_awaited()


class RuntimeASGITests(unittest.IsolatedAsyncioTestCase):
    async def test_ambiguous_file_mutation_is_not_replayed(self) -> None:
        calls = []

        def fail(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            raise httpx.ReadTimeout("ambiguous", request=request)

        service = UserSpaceRuntimeService()
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
            with (
                mock.patch.object(runtime_manager_client, "_acquire_runtime_manager_client", mock.AsyncMock(return_value=(None, client))),
                mock.patch.object(runtime_manager_client, "_release_runtime_manager_client", mock.AsyncMock()),
                mock.patch.object(service, "_require_runtime_manager"),
            ):
                with self.assertRaises(HTTPException):
                    await service._runtime_provider_write_file("provider", "file.txt", "data")
        self.assertEqual(len(calls), 1)

    async def test_recorded_session_misses_and_job_miss_via_manager(self) -> None:
        from ragtime.userspace.runtime_service import userspace_runtime_service
        from runtime.auth import require_manager_auth
        from runtime.manager import api, models
        from runtime.manager import service as manager_service
        from runtime.worker.service import WorkerService

        worker = WorkerService()
        with mock.patch.object(manager_service, "get_worker_service", return_value=worker):
            manager = manager_service.SessionManager()
        with mock.patch.object(api, "SessionManager", return_value=manager):
            app = api.create_app()
        app.dependency_overrides[require_manager_auth] = lambda: None
        now = datetime.now(timezone.utc)
        active = UserSpaceRuntimeSession(
            id="recorded",
            workspace_id="workspace",
            leased_by_user_id="user",
            state="running",
            provider_session_id="provider",
            created_at=now,
            updated_at=now,
        )
        principal = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"read", "exec"}))
        dev = DevelopmentService()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport) as client:
            with (
                mock.patch.object(manager, "start_session", new=mock.AsyncMock()) as start_session,
                mock.patch.object(manager, "stop_session", new=mock.AsyncMock()) as stop_session,
                mock.patch.object(worker, "_load_exec_jobs_locked", new=mock.Mock()),
                mock.patch.object(runtime_manager_client, "_acquire_runtime_manager_client", mock.AsyncMock(return_value=(None, client))),
                mock.patch.object(runtime_manager_client, "_release_runtime_manager_client", mock.AsyncMock()),
                mock.patch.object(
                    userspace_runtime_service,
                    "get_runtime_session",
                    mock.AsyncMock(return_value=UserSpaceRuntimeSessionResponse(workspace_id="workspace", session=active)),
                ),
                mock.patch.object(userspace_runtime_service, "_get_active_session_row", mock.AsyncMock(return_value=object())),
                mock.patch.object(userspace_runtime_service, "_to_runtime_session", return_value=active),
                mock.patch.object(userspace_runtime_service, "_require_runtime_manager"),
                mock.patch("ragtime.userspace.runtime_service.require_manager_capability"),
                mock.patch("ragtime.userspace.service.userspace_service._run_git", new=mock.AsyncMock()) as git,
                mock.patch("ragtime.userspace.service.userspace_service._enforce_workspace_access", new=mock.AsyncMock()),
                mock.patch("ragtime.userspace.service.userspace_service._workspace_files_dir") as durable,
                mock.patch("ragtime.userspace.planning_service.planning_service._is_admin", new=mock.AsyncMock(return_value=False)),
                mock.patch.object(dev, "_workspace", new=mock.AsyncMock()),
                mock.patch.object(dev, "_audit_operation", new=mock.AsyncMock()),
            ):
                for manager_present in (False, True):
                    if manager_present:
                        manager._sessions["provider"] = manager._create_session(
                            "provider",
                            "workspace",
                            "user",
                            _worker_response(models, "worker"),
                            "token",
                        )
                    with self.assertRaises(RuntimeSessionStale) as raised:
                        await dev._exec(principal, "workspace", "exec_list", {})
                    self.assertEqual(raised.exception.origin, "worker" if manager_present else "manager")
                    with self.assertRaises(RuntimeSessionStale):
                        await dev._execute_unprotected(principal, "workspace", "files_list", {})
                worker._sessions["worker"] = cast(Any, SimpleNamespace(workspace_id="workspace"))
                with self.assertRaises(HTTPException) as job_error:
                    await dev._exec(principal, "workspace", "exec_get", {"job_id": "missing"})
                self.assertNotIsInstance(job_error.exception, RuntimeSessionStale)
                self.assertEqual(job_error.exception.status_code, 404)
                detail = cast(object, job_error.exception.detail)
                assert isinstance(detail, dict)
                self.assertEqual(detail["code"], "exec_job_not_found")
                self.assertNotIn("hint", detail)
                self.assertNotIn("next_operation", detail)
                with self.assertRaises(HTTPException) as cancel_error:
                    await userspace_runtime_service._runtime_manager_request("POST", "/sessions/provider/exec-jobs/missing/cancel", retry_safe=False)
                self.assertEqual(cancel_error.exception.status_code, 404)
                cancel_detail = cast(object, cancel_error.exception.detail)
                assert isinstance(cancel_detail, dict)
                self.assertEqual(cancel_detail["code"], "exec_job_not_found")
                self.assertNotIn("hint", cancel_detail)
                self.assertNotIn("next_operation", cancel_detail)
                git.assert_not_awaited()
                durable.assert_not_called()
                start_session.assert_not_awaited()
                stop_session.assert_not_awaited()
