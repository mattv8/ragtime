from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI, Query

from ragtime.core.mount_health import MountHealthChecker
from ragtime.core.performance import SlowRequestMiddleware
from runtime.auth import ManagerAuth, OptionalManagerAuth
from runtime.manager.models import (
    BridgeCredentialRefreshRequest,
    RuntimeAppRestartRequest,
    RuntimeBridgeCredentialMetadata,
    RuntimeContentProbeRequest,
    RuntimeContentProbeResponse,
    RuntimeExecJobRequest,
    RuntimeExecJobResponse,
    RuntimeExecRequest,
    RuntimeExecResponse,
    RuntimeExternalBrowseRequest,
    RuntimeExternalBrowseResponse,
    RuntimeFileDeleteRequest,
    RuntimeFileMoveRequest,
    RuntimeFileReadResponse,
    RuntimeFileWriteRequest,
    RuntimeLegacyGitDrainRequest,
    RuntimeLegacyGitDrainResponse,
    RuntimeManagerHealthResponse,
    RuntimeManagerMaintenanceAcquireRequest,
    RuntimeManagerMaintenanceLeaseResponse,
    RuntimeManagerMaintenanceRenewRequest,
    RuntimeMcpToolCallRequest,
    RuntimeMcpToolCallResponse,
    RuntimeMcpToolListResponse,
    RuntimeMountRefreshRequest,
    RuntimePdfReadRequest,
    RuntimePdfReadResponse,
    RuntimePtyUrlResponse,
    RuntimeRestartRequest,
    RuntimeScreenshotRequest,
    RuntimeScreenshotResponse,
    RuntimeSessionResponse,
    RuntimeWorkspaceFileListRequest,
    RuntimeWorkspaceFileListResponse,
    RuntimeWorkspaceGitCommandRequest,
    RuntimeWorkspaceGitCommandResponse,
    RuntimeWorkspaceMaintenanceRequest,
    RuntimeWorkspaceMaintenanceResponse,
    RuntimeWorkspaceScmStatusResponse,
    StartSessionRequest,
)
from runtime.manager.service import SessionManager
from runtime.worker import api as worker_api
from runtime.worker.service import get_worker_service
from runtime.worker.sqlite_history.api import history_router
from runtime.worker.sqlite_history.bootstrap_api import bootstrap_router
from runtime.worker.sqlite_history.transfer_api import create_transfer_router

logger = logging.getLogger(__name__)
_mount_health_checker: MountHealthChecker | None = None


def _require_mount_health_checker() -> MountHealthChecker:
    if _mount_health_checker is None:
        raise RuntimeError("Mount health checker has not been initialized")
    return _mount_health_checker


def _mount_health_response() -> dict[str, Any]:
    checker = _require_mount_health_checker()
    checked_at = checker.last_checked_at()
    return {
        "checked_at": checked_at.isoformat() if checked_at else None,
        "mounts": [entry.to_dict() for entry in checker.snapshot()],
    }


def create_app() -> FastAPI:
    manager = SessionManager()
    global _mount_health_checker
    _mount_health_checker = MountHealthChecker(exclude_prefixes=(str(get_worker_service().workspace_root),))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await manager.startup()
        mount_health_task: asyncio.Task[None] | None = None
        last_mount_health_error_log = 0.0
        try:
            # Including the worker router does not enter its lifespan when it
            # is embedded in the manager app, so start its durable history
            # recovery explicitly.
            await get_worker_service().sqlite_history_coordinator().start()

            async def check_mount_health() -> None:
                nonlocal last_mount_health_error_log
                while True:
                    try:
                        await _require_mount_health_checker().check_async()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        now = time.monotonic()
                        if now - last_mount_health_error_log >= 600:
                            logger.exception("Runtime mount health check failed")
                            last_mount_health_error_log = now
                        else:
                            logger.debug("Runtime mount health check failed: %s", exc)
                    await asyncio.sleep(60)

            mount_health_task = asyncio.create_task(check_mount_health())
            yield
        finally:
            try:
                if mount_health_task:
                    mount_health_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await mount_health_task
                await manager.shutdown()
            finally:
                # Also clean up local worker devserver processes (relevant when
                # manager+worker routes are combined in the same app).
                await worker_api.shutdown_worker_resources()

    application = FastAPI(
        title="Ragtime User Space Runtime Manager",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(SlowRequestMiddleware, service="runtime-manager")
    # The manager embeds the worker in this deployment mode, so both surfaces
    # intentionally resolve the same durable coordinator instance.
    application.include_router(history_router("", ManagerAuth, lambda: get_worker_service().sqlite_history_coordinator()))
    application.include_router(bootstrap_router("", ManagerAuth, lambda: get_worker_service().sqlite_history_coordinator()))
    application.include_router(create_transfer_router(lambda: get_worker_service().sqlite_history_coordinator(), ManagerAuth))

    @application.get("/health", response_model=RuntimeManagerHealthResponse)
    async def health(
        is_authenticated: bool = OptionalManagerAuth,
    ) -> RuntimeManagerHealthResponse:
        pool = await manager.pool_status()
        # Unauthenticated container healthchecks only receive liveness;
        # pool/session details require a valid manager bearer token.
        if not is_authenticated:
            return RuntimeManagerHealthResponse(
                status="ok",
                workers_total=0,
                workers_leased=0,
                active_sessions=0,
                max_sessions=0,
                sessions=[],
            )
        return RuntimeManagerHealthResponse(
            status="ok",
            workers_total=pool["workers_total"],
            workers_leased=pool["workers_leased"],
            active_sessions=pool["active_sessions"],
            max_sessions=pool["max_sessions"],
            sessions=pool["sessions"],
            metadata={"runtime_capabilities": {"workspace_file_authority": True}},
        )

    @application.get("/mounts/health")
    async def get_mount_health(_auth: None = ManagerAuth) -> dict[str, Any]:
        return _mount_health_response()

    @application.post("/mounts/health/recheck")
    async def recheck_mount_health(_auth: None = ManagerAuth) -> dict[str, Any]:
        await _require_mount_health_checker().check_async()
        return _mount_health_response()

    @application.post("/sessions/start", response_model=RuntimeSessionResponse)
    async def start_session(
        request: StartSessionRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeSessionResponse:
        return await manager.start_session(request)

    @application.post(
        "/maintenance/lease",
        response_model=RuntimeManagerMaintenanceLeaseResponse,
    )
    async def acquire_maintenance_lease(
        request: RuntimeManagerMaintenanceAcquireRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeManagerMaintenanceLeaseResponse:
        return await manager.acquire_maintenance_lease(request)

    @application.delete(
        "/maintenance/lease/{lease_id}",
        response_model=RuntimeManagerMaintenanceLeaseResponse,
    )
    async def release_maintenance_lease(
        lease_id: str,
        _auth: None = ManagerAuth,
    ) -> RuntimeManagerMaintenanceLeaseResponse:
        return await manager.release_maintenance_lease(lease_id)

    @application.put(
        "/maintenance/lease/{lease_id}",
        response_model=RuntimeManagerMaintenanceLeaseResponse,
    )
    async def renew_maintenance_lease(
        lease_id: str,
        request: RuntimeManagerMaintenanceRenewRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeManagerMaintenanceLeaseResponse:
        return await manager.renew_maintenance_lease(lease_id, request)

    @application.post("/workspaces/{workspace_id}/sqlite-maintenance", response_model=RuntimeWorkspaceMaintenanceResponse)
    async def acquire_sqlite_workspace_maintenance(
        workspace_id: str,
        request: RuntimeWorkspaceMaintenanceRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeWorkspaceMaintenanceResponse:
        return await manager.acquire_sqlite_workspace_maintenance(workspace_id, request)

    @application.delete("/workspaces/{workspace_id}/sqlite-maintenance/{lease_id}", status_code=204)
    async def release_sqlite_workspace_maintenance(workspace_id: str, lease_id: str, _auth: None = ManagerAuth) -> None:
        await manager.release_sqlite_workspace_maintenance(workspace_id, lease_id)

    @application.post("/workspaces/{workspace_id}/sqlite-maintenance/{lease_id}/close-git")
    async def close_legacy_maintenance_git(
        workspace_id: str, lease_id: str, payload: RuntimeLegacyGitDrainRequest | None = None, _auth: None = ManagerAuth
    ) -> RuntimeLegacyGitDrainResponse:
        result = await manager.close_legacy_maintenance_git(workspace_id, lease_id, payload.container_instance if payload else None)
        return RuntimeLegacyGitDrainResponse.model_validate(result)

    @application.get("/sessions/{provider_session_id}", response_model=RuntimeSessionResponse)
    async def get_session(
        provider_session_id: str,
        _auth: None = ManagerAuth,
    ) -> RuntimeSessionResponse:
        return await manager.get_session(provider_session_id)

    @application.post("/sessions/{provider_session_id}/stop", response_model=RuntimeSessionResponse)
    async def stop_session(
        provider_session_id: str,
        _auth: None = ManagerAuth,
    ) -> RuntimeSessionResponse:
        return await manager.stop_session(provider_session_id)

    @application.post("/sessions/{provider_session_id}/restart", response_model=RuntimeSessionResponse)
    async def restart_session(
        provider_session_id: str,
        payload: RuntimeRestartRequest | None = None,
        _auth: None = ManagerAuth,
    ) -> RuntimeSessionResponse:
        return await manager.restart_devserver(
            provider_session_id,
            workspace_env=payload.workspace_env if payload else None,
            workspace_env_visibility=(payload.workspace_env_visibility if payload else None),
            workspace_mounts=payload.workspace_mounts if payload else None,
        )

    @application.post("/sessions/{provider_session_id}/app/restart", response_model=RuntimeSessionResponse)
    async def restart_app(
        provider_session_id: str,
        payload: RuntimeAppRestartRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeSessionResponse:
        return await manager.restart_app(provider_session_id, payload)

    @application.post(
        "/sessions/{provider_session_id}/bridge-credential/refresh",
        response_model=RuntimeBridgeCredentialMetadata,
    )
    async def refresh_bridge_credential(
        provider_session_id: str,
        payload: BridgeCredentialRefreshRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeBridgeCredentialMetadata:
        return await manager.refresh_bridge_credential(provider_session_id, payload)

    @application.post(
        "/sessions/{provider_session_id}/mounts/refresh",
        response_model=RuntimeSessionResponse,
    )
    async def refresh_mounts(
        provider_session_id: str,
        payload: RuntimeMountRefreshRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeSessionResponse:
        return await manager.refresh_mounts(
            provider_session_id,
            workspace_mounts=payload.workspace_mounts,
            replace=payload.replace,
        )

    @application.get(
        "/sessions/{provider_session_id}/pty/ws-url",
        response_model=RuntimePtyUrlResponse,
    )
    async def get_pty_ws_url(
        provider_session_id: str,
        _auth: None = ManagerAuth,
    ) -> RuntimePtyUrlResponse:
        return await manager.get_pty_websocket_url(provider_session_id)

    @application.get(
        "/sessions/{provider_session_id}/fs/{file_path:path}",
        response_model=RuntimeFileReadResponse,
    )
    async def read_file(
        provider_session_id: str,
        file_path: str,
        _auth: None = ManagerAuth,
        file_authority: str | None = Query(default=None),
    ) -> RuntimeFileReadResponse:
        return await manager.read_file(provider_session_id, file_path, file_authority=file_authority)

    @application.put(
        "/sessions/{provider_session_id}/fs/{file_path:path}",
        response_model=RuntimeFileReadResponse,
    )
    async def write_file(
        provider_session_id: str,
        file_path: str,
        payload: RuntimeFileWriteRequest,
        _auth: None = ManagerAuth,
        file_authority: str | None = Query(default=None),
    ) -> RuntimeFileReadResponse:
        return await manager.write_file(
            provider_session_id,
            file_path,
            payload.content,
            expected_content_hash=payload.expected_content_hash,
            require_content_hash=payload.require_content_hash,
            artifact_metadata=payload.artifact_metadata,
            file_authority=file_authority,
        )

    @application.delete("/sessions/{provider_session_id}/fs/{file_path:path}")
    async def delete_file(
        provider_session_id: str,
        file_path: str,
        payload: RuntimeFileDeleteRequest | None = None,
        _auth: None = ManagerAuth,
        file_authority: str | None = Query(default=None),
    ) -> dict[str, Any]:
        payload = payload or RuntimeFileDeleteRequest()
        return await manager.delete_file(
            provider_session_id,
            file_path,
            expected_content_hash=payload.expected_content_hash,
            require_content_hash=payload.require_content_hash,
            file_authority=file_authority,
        )

    @application.post("/sessions/{provider_session_id}/fs/move")
    async def move_file(
        provider_session_id: str,
        payload: RuntimeFileMoveRequest,
        _auth: None = ManagerAuth,
        file_authority: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return await manager.move_file(
            provider_session_id,
            payload.old_path,
            payload.new_path,
            expected_content_hash=payload.expected_content_hash,
            require_content_hash=payload.require_content_hash,
            file_authority=file_authority,
        )

    @application.post(
        "/sessions/{provider_session_id}/screenshot",
        response_model=RuntimeScreenshotResponse,
    )
    async def capture_screenshot(
        provider_session_id: str,
        payload: RuntimeScreenshotRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeScreenshotResponse:
        return await manager.capture_screenshot(provider_session_id, payload)

    @application.post(
        "/sessions/{provider_session_id}/content-probe",
        response_model=RuntimeContentProbeResponse,
    )
    async def content_probe(
        provider_session_id: str,
        payload: RuntimeContentProbeRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeContentProbeResponse:
        return await manager.content_probe(provider_session_id, payload)

    @application.post(
        "/sessions/{provider_session_id}/exec",
        response_model=RuntimeExecResponse,
    )
    async def exec_command(
        provider_session_id: str,
        payload: RuntimeExecRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeExecResponse:
        return await manager.exec_command(
            provider_session_id,
            payload.command,
            timeout_seconds=payload.timeout_seconds,
            cwd=payload.cwd,
        )

    @application.post("/sessions/{provider_session_id}/exec-jobs", response_model=RuntimeExecJobResponse)
    async def start_exec_job(provider_session_id: str, payload: RuntimeExecJobRequest, _auth: None = ManagerAuth) -> RuntimeExecJobResponse:
        return await manager.start_exec_job(
            provider_session_id,
            payload.command,
            timeout_seconds=payload.timeout_seconds,
            cwd=payload.cwd,
            user_id=payload.user_id,
            credential_id=payload.credential_id,
            operation=payload.operation,
        )

    @application.get("/sessions/{provider_session_id}/exec-jobs", response_model=list[RuntimeExecJobResponse])
    async def list_exec_jobs(provider_session_id: str, _auth: None = ManagerAuth) -> list[RuntimeExecJobResponse]:
        return await manager.list_exec_jobs(provider_session_id)

    @application.get("/sessions/{provider_session_id}/exec-jobs/{job_id}", response_model=RuntimeExecJobResponse)
    async def get_exec_job(provider_session_id: str, job_id: str, cursor: int = 0, limit: int = 16384, _auth: None = ManagerAuth) -> RuntimeExecJobResponse:
        return await manager.get_exec_job(provider_session_id, job_id, cursor=cursor, limit=limit)

    @application.post("/sessions/{provider_session_id}/exec-jobs/{job_id}/cancel", response_model=RuntimeExecJobResponse)
    async def cancel_exec_job(provider_session_id: str, job_id: str, _auth: None = ManagerAuth) -> RuntimeExecJobResponse:
        return await manager.cancel_exec_job(provider_session_id, job_id)

    @application.post(
        "/sessions/{provider_session_id}/external-browse",
        response_model=RuntimeExternalBrowseResponse,
    )
    async def external_browse_for_session(
        provider_session_id: str,
        payload: RuntimeExternalBrowseRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeExternalBrowseResponse:
        return await manager.external_browse_for_session(provider_session_id, payload)

    @application.post(
        "/sessions/{provider_session_id}/mcp/tools/call",
        response_model=RuntimeMcpToolCallResponse,
    )
    async def call_mcp_tool(
        provider_session_id: str,
        payload: RuntimeMcpToolCallRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeMcpToolCallResponse:
        return await manager.call_mcp_tool(provider_session_id, payload)

    @application.get(
        "/mcp/tools",
        response_model=RuntimeMcpToolListResponse,
    )
    async def list_global_mcp_tools(
        _auth: None = ManagerAuth,
    ) -> RuntimeMcpToolListResponse:
        return await manager.list_global_mcp_tools()

    @application.get(
        "/sessions/{provider_session_id}/mcp/tools",
        response_model=RuntimeMcpToolListResponse,
    )
    async def list_mcp_tools(
        provider_session_id: str,
        _auth: None = ManagerAuth,
    ) -> RuntimeMcpToolListResponse:
        return await manager.list_mcp_tools(provider_session_id)

    @application.post(
        "/external-browse",
        response_model=RuntimeExternalBrowseResponse,
    )
    async def external_browse(
        payload: RuntimeExternalBrowseRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimeExternalBrowseResponse:
        return await manager.external_browse(payload)

    @application.post(
        "/sessions/{provider_session_id}/pdf-read",
        response_model=RuntimePdfReadResponse,
    )
    async def read_pdf_for_session(
        provider_session_id: str,
        payload: RuntimePdfReadRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimePdfReadResponse:
        return await manager.read_pdf_for_session(provider_session_id, payload)

    @application.post("/pdf-read", response_model=RuntimePdfReadResponse)
    async def read_pdf(
        payload: RuntimePdfReadRequest,
        _auth: None = ManagerAuth,
    ) -> RuntimePdfReadResponse:
        return await manager.read_pdf(payload)

    @application.post(
        "/workspaces/{workspace_id}/files",
        response_model=RuntimeWorkspaceFileListResponse,
    )
    async def list_workspace_files(
        workspace_id: str,
        payload: RuntimeWorkspaceFileListRequest,
        _auth: None = ManagerAuth,
        file_authority: str | None = Query(default=None),
    ) -> RuntimeWorkspaceFileListResponse:
        return await manager.list_workspace_files(
            workspace_id,
            include_dirs=payload.include_dirs,
            workspace_mounts=payload.workspace_mounts,
            file_authority=file_authority,
        )

    @application.post(
        "/workspaces/{workspace_id}/git",
        response_model=RuntimeWorkspaceGitCommandResponse,
    )
    async def run_workspace_git_command(
        workspace_id: str,
        payload: RuntimeWorkspaceGitCommandRequest,
        _auth: None = ManagerAuth,
        file_authority: str | None = Query(default=None),
    ) -> RuntimeWorkspaceGitCommandResponse:
        return await manager.run_workspace_git_command(
            workspace_id,
            args=payload.args,
            env=payload.env,
            sqlite_history_operation_id=payload.sqlite_history_operation_id,
            legacy_maintenance_lease_id=payload.legacy_maintenance_lease_id,
            file_authority=file_authority,
        )

    @application.get(
        "/workspaces/{workspace_id}/scm-status",
        response_model=RuntimeWorkspaceScmStatusResponse,
    )
    async def get_workspace_scm_status(
        workspace_id: str,
        _auth: None = ManagerAuth,
    ) -> RuntimeWorkspaceScmStatusResponse:
        return await manager.get_workspace_scm_status(workspace_id)

    return application


app = create_app()
