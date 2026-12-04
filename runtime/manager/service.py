from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote, urlparse
from uuid import uuid4

from fastapi import HTTPException

from runtime.core.utils import get_positive_int_env, utc_now
from runtime.manager.models import (
    FILE_AUTHORITY_SAVED,
    BridgeCredentialRefreshRequest,
    ManagerSession,
    RuntimeAppRestartRequest,
    RuntimeBridgeCredentialMetadata,
    RuntimeContentProbeRequest,
    RuntimeContentProbeResponse,
    RuntimeExecResponse,
    RuntimeExternalBrowseRequest,
    RuntimeExternalBrowseResponse,
    RuntimeFileReadResponse,
    RuntimeManagerMaintenanceAcquireRequest,
    RuntimeManagerMaintenanceLeaseResponse,
    RuntimeManagerMaintenanceRenewRequest,
    RuntimeMcpToolCallRequest,
    RuntimeMcpToolCallResponse,
    RuntimeMcpToolListResponse,
    RuntimePdfReadRequest,
    RuntimePdfReadResponse,
    RuntimePtyUrlResponse,
    RuntimeScreenshotRequest,
    RuntimeScreenshotResponse,
    RuntimeSessionResponse,
    RuntimeWorkspaceFileListResponse,
    RuntimeWorkspaceGitCommandResponse,
    RuntimeWorkspaceMaintenanceRequest,
    RuntimeWorkspaceMaintenanceResponse,
    RuntimeWorkspaceScmStatusResponse,
    StartSessionRequest,
    WorkerSessionResponse,
    WorkerStartSessionRequest,
    file_authority_changed_detail,
)
from runtime.worker.service import get_worker_service

logger = logging.getLogger(__name__)


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, ManagerSession] = {}
        self._workspace_index: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._worker_service: Any = get_worker_service()
        self._max_sessions = get_positive_int_env(
            "RUNTIME_MAX_SESSIONS",
            12,
        )
        self._lease_ttl_seconds = get_positive_int_env(
            "RUNTIME_LEASE_TTL_SECONDS",
            3600,
        )
        self._reconcile_interval_seconds = get_positive_int_env(
            "RUNTIME_RECONCILE_INTERVAL_SECONDS",
            15,
        )
        self._worker_call_timeout = get_positive_int_env(
            "RUNTIME_WORKER_CALL_TIMEOUT_SECONDS",
            10,
        )
        self._maintenance_lease_ttl_seconds = get_positive_int_env(
            "RUNTIME_MAINTENANCE_LEASE_TTL_SECONDS",
            900,
        )
        self._workspace_start_locks: dict[str, asyncio.Lock] = {}
        self._provider_locks: dict[str, asyncio.Lock] = {}
        self._reconcile_task: asyncio.Task[None] | None = None
        self._reconcile_children: set[asyncio.Task[None]] = set()
        self._maintenance_lease = RuntimeManagerMaintenanceLeaseResponse.inactive()
        self._workspace_sqlite_maintenance: dict[str, dict[str, bool]] = {}

    async def startup(self) -> None:
        if self._reconcile_task is None:
            self._reconcile_task = asyncio.create_task(self._reconcile_loop())

    async def shutdown(self) -> None:
        task = self._reconcile_task
        self._reconcile_task = None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        children = tuple(self._reconcile_children)
        for child in children:
            child.cancel()
        if children:
            await asyncio.gather(*children, return_exceptions=True)

    @staticmethod
    def _as_response(session: ManagerSession) -> RuntimeSessionResponse:
        return RuntimeSessionResponse(
            provider_session_id=session.provider_session_id,
            workspace_id=session.workspace_id,
            state=session.state,
            preview_internal_url=session.preview_internal_url,
            launch_framework=session.launch_framework,
            launch_command=session.launch_command,
            launch_cwd=session.launch_cwd,
            launch_port=session.launch_port,
            runtime_capabilities=session.runtime_capabilities,
            devserver_running=session.devserver_running,
            last_error=session.last_error,
            runtime_operation_id=session.runtime_operation_id,
            runtime_operation_phase=session.runtime_operation_phase,
            runtime_operation_started_at=session.runtime_operation_started_at,
            runtime_operation_updated_at=session.runtime_operation_updated_at,
            bridge_credential=session.bridge_credential,
            file_authority=session.file_authority,
            updated_at=session.updated_at,
        )

    def _ensure_capacity_locked(self) -> None:
        active_sessions = sum(1 for session in self._sessions.values() if session.state in {"running", "starting"})
        if active_sessions >= self._max_sessions:
            raise HTTPException(
                status_code=503,
                detail="Runtime capacity exhausted. Retry after an active session stops.",
            )

    def _expire_maintenance_lease_locked(self, now: datetime) -> None:
        if not self._maintenance_lease.active:
            return
        expires_at = self._maintenance_lease.expires_at
        if expires_at is None or expires_at > now:
            return
        lease_id = self._maintenance_lease.lease_id
        self._maintenance_lease = RuntimeManagerMaintenanceLeaseResponse.inactive()
        logger.info("Runtime maintenance lease %s expired", lease_id)

    def _ensure_launches_allowed_locked(self, now: datetime) -> None:
        self._expire_maintenance_lease_locked(now)
        if self._maintenance_lease.active:
            raise HTTPException(
                status_code=503,
                detail="Runtime maintenance lease is active. Retry after maintenance completes.",
            )

    def _active_session_count_locked(self) -> int:
        return sum(1 for session in self._sessions.values() if session.state in {"running", "starting"})

    def _maintenance_snapshot_locked(self, now: datetime | None = None) -> RuntimeManagerMaintenanceLeaseResponse:
        if now is not None:
            self._expire_maintenance_lease_locked(now)
        if not self._maintenance_lease.active:
            return RuntimeManagerMaintenanceLeaseResponse.inactive()
        return RuntimeManagerMaintenanceLeaseResponse(
            active=True,
            lease_id=self._maintenance_lease.lease_id,
            reason=self._maintenance_lease.reason,
            retry_after_seconds=self._maintenance_lease.retry_after_seconds,
            acquired_at=self._maintenance_lease.acquired_at,
            expires_at=self._maintenance_lease.expires_at,
            active_session_count=self._active_session_count_locked(),
        )

    async def _stop_provider_session_for_maintenance(self, provider_session_id: str) -> bool:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    return True
                worker_session_id = session.worker_session_id

            try:
                worker_data = await asyncio.wait_for(
                    self._worker_service.stop_session(worker_session_id),
                    timeout=self._worker_call_timeout,
                )
            except Exception as exc:
                async with self._lock:
                    session = self._sessions.get(provider_session_id)
                    if session and session.worker_session_id == worker_session_id:
                        session.last_error = f"Maintenance stop failed: {type(exc).__name__}"
                        session.updated_at = utc_now()
                return False

            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if session and session.worker_session_id == worker_session_id:
                    self._apply_worker_state(session, worker_data)
                    session.updated_at = utc_now()
                    if worker_data.state == "stopped":
                        self._workspace_index.pop(session.workspace_id, None)
                        self._sessions.pop(provider_session_id, None)
                        return True
                return worker_data.state == "stopped"

    async def _cleanup_worker_session_for_blocked_start(self, worker_session_id: str) -> None:
        with suppress(Exception):
            await asyncio.wait_for(
                self._worker_service.stop_session(worker_session_id),
                timeout=self._worker_call_timeout,
            )

    def _workspace_start_lock(self, workspace_id: str) -> asyncio.Lock:
        return self._workspace_start_locks.setdefault(workspace_id, asyncio.Lock())

    def _provider_lock(self, provider_session_id: str) -> asyncio.Lock:
        return self._provider_locks.setdefault(provider_session_id, asyncio.Lock())

    @staticmethod
    def _apply_worker_state(
        session: ManagerSession,
        worker_data: WorkerSessionResponse,
    ) -> None:
        """Sync mutable session fields from worker response (single source of truth)."""
        session.state = worker_data.state
        session.preview_internal_url = worker_data.preview_internal_url
        session.launch_framework = worker_data.launch_framework
        session.launch_command = worker_data.launch_command
        session.launch_cwd = worker_data.launch_cwd
        session.launch_port = worker_data.launch_port
        session.runtime_capabilities = worker_data.runtime_capabilities
        session.devserver_running = worker_data.devserver_running
        session.last_error = worker_data.last_error
        session.runtime_operation_id = worker_data.runtime_operation_id
        session.runtime_operation_phase = worker_data.runtime_operation_phase
        session.runtime_operation_started_at = worker_data.runtime_operation_started_at
        session.runtime_operation_updated_at = worker_data.runtime_operation_updated_at
        session.bridge_credential = worker_data.bridge_credential
        session.file_authority = worker_data.file_authority

    def _create_session(
        self,
        provider_session_id: str,
        workspace_id: str,
        leased_by_user_id: str,
        worker_data: WorkerSessionResponse,
        pty_access_token: str,
    ) -> ManagerSession:
        now = utc_now()
        return ManagerSession(
            provider_session_id=provider_session_id,
            workspace_id=workspace_id,
            leased_by_user_id=leased_by_user_id,
            worker_session_id=worker_data.worker_session_id,
            pty_access_token=pty_access_token,
            preview_internal_url=worker_data.preview_internal_url,
            launch_framework=worker_data.launch_framework,
            launch_command=worker_data.launch_command,
            launch_cwd=worker_data.launch_cwd,
            launch_port=worker_data.launch_port,
            runtime_capabilities=worker_data.runtime_capabilities,
            state=worker_data.state,
            devserver_running=worker_data.devserver_running,
            last_error=worker_data.last_error,
            runtime_operation_id=worker_data.runtime_operation_id,
            runtime_operation_phase=worker_data.runtime_operation_phase,
            runtime_operation_started_at=worker_data.runtime_operation_started_at,
            runtime_operation_updated_at=worker_data.runtime_operation_updated_at,
            bridge_credential=worker_data.bridge_credential,
            file_authority=worker_data.file_authority,
            updated_at=now,
            lease_expires_at=now + timedelta(seconds=self._lease_ttl_seconds),
        )

    async def _sync_session_from_worker_by_provider_id(
        self,
        provider_session_id: str,
    ) -> ManagerSession | None:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    return None
                worker_session_id = session.worker_session_id

            worker_data = await asyncio.wait_for(
                self._worker_service.get_session(worker_session_id),
                timeout=self._worker_call_timeout,
            )

            async with self._lock:
                session = self._observed_session_locked(provider_session_id, worker_session_id)
                if session is None:
                    return None
                self._apply_worker_state(session, worker_data)
                now = utc_now()
                session.updated_at = now
                session.lease_expires_at = now + timedelta(seconds=self._lease_ttl_seconds)
                return session

    def _observed_session_locked(
        self,
        provider_session_id: str,
        worker_session_id: str,
        observed_session: ManagerSession | None = None,
    ) -> ManagerSession | None:
        """Return the session only when it still matches a worker observation."""
        session = self._sessions.get(provider_session_id)
        if session is None or session.worker_session_id != worker_session_id or (observed_session is not None and session is not observed_session):
            return None
        return session

    def _purge_terminal_sessions_locked(self, now: datetime) -> None:
        for provider_session_id, session in list(self._sessions.items()):
            if session.state not in {"stopped", "error"}:
                continue
            if session.state == "error" and (now - session.updated_at).total_seconds() < 60:
                continue
            workspace_provider_session = self._workspace_index.get(session.workspace_id)
            if workspace_provider_session == provider_session_id:
                self._workspace_index.pop(session.workspace_id, None)
            self._sessions.pop(provider_session_id, None)

    async def _cleanup_expired_sessions(self, now: datetime) -> None:
        async with self._lock:
            expired_provider_ids = [
                provider_session_id
                for provider_session_id, session in self._sessions.items()
                if session.state in {"starting", "running"} and session.lease_expires_at <= now
            ]

        for provider_session_id in expired_provider_ids:
            async with self._provider_lock(provider_session_id):
                async with self._lock:
                    session = self._sessions.get(provider_session_id)
                    if not session or session.state not in {"starting", "running"} or session.lease_expires_at > now:
                        continue
                    worker_session_id = session.worker_session_id

                with suppress(Exception):
                    await asyncio.wait_for(
                        self._worker_service.stop_session(worker_session_id),
                        timeout=self._worker_call_timeout,
                    )

                async with self._lock:
                    session = self._sessions.get(provider_session_id)
                    if not session or session.worker_session_id != worker_session_id:
                        continue
                    session.state = "stopped"
                    session.devserver_running = False
                    session.last_error = "Lease expired"
                    session.updated_at = now

        async with self._lock:
            self._purge_terminal_sessions_locked(now)

    async def _reconcile_loop(self) -> None:
        while True:
            await asyncio.sleep(self._reconcile_interval_seconds)
            now = utc_now()
            await self._cleanup_expired_sessions(now)
            await self._reconcile_active_sessions()

    async def _reconcile_active_sessions(self) -> None:
        """Run one bounded, failure-isolated heartbeat batch for active sessions."""
        async with self._lock:
            observations = [
                (session.provider_session_id, session.worker_session_id, session)
                for session in self._sessions.values()
                if session.state in {"starting", "running"}
            ]

        if not observations:
            return

        pending = iter(observations)

        async def reconcile_next() -> None:
            while True:
                try:
                    provider_session_id, worker_session_id, observed_session = next(pending)
                except StopIteration:
                    return
                await self._reconcile_observed_session(provider_session_id, worker_session_id, observed_session)

        workers = [asyncio.create_task(reconcile_next()) for _ in range(min(4, self._max_sessions, len(observations)))]
        self._reconcile_children.update(workers)
        try:
            await asyncio.gather(*workers)
        except asyncio.CancelledError:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        finally:
            self._reconcile_children.difference_update(workers)

    async def _reconcile_observed_session(
        self,
        provider_session_id: str,
        worker_session_id: str,
        observed_session: ManagerSession,
    ) -> None:
        """Heartbeat one observed session without allowing stale results to mutate replacements."""
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                if self._observed_session_locked(provider_session_id, worker_session_id, observed_session) is None:
                    return

            try:
                worker_data = await asyncio.wait_for(
                    self._worker_service.get_session(worker_session_id),
                    timeout=self._worker_call_timeout,
                )
            except Exception:
                async with self._lock:
                    session = self._observed_session_locked(provider_session_id, worker_session_id, observed_session)
                    if session is None:
                        return
                    session.state = "error"
                    session.devserver_running = False
                    session.last_error = "Runtime worker heartbeat failed"
                    session.updated_at = utc_now()
                return

            async with self._lock:
                session = self._observed_session_locked(provider_session_id, worker_session_id, observed_session)
                if session is None:
                    return
                self._apply_worker_state(session, worker_data)
                now = utc_now()
                session.updated_at = now
                session.lease_expires_at = now + timedelta(seconds=self._lease_ttl_seconds)

    async def start_session(
        self,
        request: StartSessionRequest,
    ) -> RuntimeSessionResponse:
        await self._cleanup_expired_sessions(utc_now())
        health = await self._worker_service.health()
        capabilities = dict((health.metadata or {}).get("runtime_capabilities") or {})
        if not bool(capabilities.get("bridge_credential_file")):
            raise HTTPException(status_code=409, detail="Runtime worker does not support file bridge credentials")

        async with self._workspace_start_lock(request.workspace_id):
            existing_provider_id: str | None = None
            provider_session_id: str | None = None
            pty_access_token: str | None = None

            async with self._lock:
                self._ensure_launches_allowed_locked(utc_now())
                if request.workspace_id in self._workspace_sqlite_maintenance:
                    raise HTTPException(status_code=423, detail="Workspace SQLite maintenance is active")
                provider_session_id = request.provider_session_id
                if provider_session_id and provider_session_id in self._sessions:
                    existing_provider_id = provider_session_id
                else:
                    existing_id = self._workspace_index.get(request.workspace_id)
                    if existing_id and existing_id in self._sessions:
                        existing_provider_id = existing_id
                    else:
                        self._ensure_capacity_locked()
                        provider_session_id = provider_session_id or (f"mgr-{request.workspace_id[:8]}-{uuid4().hex[:8]}")
                        pty_access_token = uuid4().hex

            if existing_provider_id:
                async with self._provider_lock(existing_provider_id):
                    async with self._lock:
                        session = self._sessions.get(existing_provider_id)
                        if not session:
                            raise HTTPException(
                                status_code=404,
                                detail="Runtime session not found",
                            )
                        if session.workspace_id != request.workspace_id:
                            raise HTTPException(
                                status_code=409,
                                detail="Runtime session workspace does not match requested workspace",
                            )
                        worker_session_id = session.worker_session_id
                        pty_access_token = session.pty_access_token

                    worker_data = await asyncio.wait_for(
                        self._worker_service.start_session(
                            WorkerStartSessionRequest(
                                workspace_id=request.workspace_id,
                                provider_session_id=existing_provider_id,
                                pty_access_token=pty_access_token,
                                workspace_env=request.workspace_env,
                                workspace_env_visibility=request.workspace_env_visibility,
                                workspace_mounts=request.workspace_mounts,
                                bridge_credential_mode=request.bridge_credential_mode,
                                bridge_token_file_initial_token=request.bridge_token_file_initial_token,
                            )
                        ),
                        timeout=self._worker_call_timeout,
                    )

                    async with self._lock:
                        session = self._sessions.get(existing_provider_id)
                        if not session or session.worker_session_id != worker_session_id:
                            raise HTTPException(
                                status_code=404,
                                detail="Runtime session not found",
                            )
                        session.worker_session_id = worker_data.worker_session_id
                        self._apply_worker_state(session, worker_data)
                        now = utc_now()
                        session.leased_by_user_id = request.leased_by_user_id
                        session.lease_expires_at = now + timedelta(seconds=self._lease_ttl_seconds)
                        session.updated_at = now
                        return self._as_response(session)

            if not provider_session_id or pty_access_token is None:
                raise HTTPException(status_code=500, detail="Runtime session start failed")

            worker_request = WorkerStartSessionRequest(
                workspace_id=request.workspace_id,
                provider_session_id=provider_session_id,
                pty_access_token=pty_access_token,
                workspace_env=request.workspace_env,
                workspace_env_visibility=request.workspace_env_visibility,
                workspace_mounts=request.workspace_mounts,
                bridge_credential_mode=request.bridge_credential_mode,
                bridge_token_file_initial_token=request.bridge_token_file_initial_token,
            )
            worker_session = await asyncio.wait_for(
                self._worker_service.start_session(worker_request),
                timeout=self._worker_call_timeout,
            )
            session = self._create_session(
                provider_session_id,
                request.workspace_id,
                request.leased_by_user_id,
                worker_session,
                pty_access_token,
            )

            cleanup_worker_session_id: str | None = None
            duplicate_worker_session_id: str | None = None
            async with self._lock:
                now = utc_now()
                self._expire_maintenance_lease_locked(now)
                if self._maintenance_lease.active:
                    cleanup_worker_session_id = worker_session.worker_session_id
                else:
                    existing_id = self._workspace_index.get(request.workspace_id)
                    if existing_id and existing_id in self._sessions:
                        session = self._sessions[existing_id]
                        duplicate_worker_session_id = worker_session.worker_session_id
                    else:
                        self._sessions[provider_session_id] = session
                        self._workspace_index[session.workspace_id] = session.provider_session_id
                    session.leased_by_user_id = request.leased_by_user_id
                    session.lease_expires_at = now + timedelta(seconds=self._lease_ttl_seconds)
                    session.updated_at = now
                    response = self._as_response(session)

            if cleanup_worker_session_id:
                await self._cleanup_worker_session_for_blocked_start(cleanup_worker_session_id)
                raise HTTPException(
                    status_code=503,
                    detail="Runtime maintenance lease is active. Retry after maintenance completes.",
                )

            if duplicate_worker_session_id:
                with suppress(Exception):
                    await asyncio.wait_for(
                        self._worker_service.stop_session(duplicate_worker_session_id),
                        timeout=self._worker_call_timeout,
                    )

            return response

    async def acquire_maintenance_lease(
        self,
        request: RuntimeManagerMaintenanceAcquireRequest,
    ) -> RuntimeManagerMaintenanceLeaseResponse:
        async with self._lock:
            now = utc_now()
            self._expire_maintenance_lease_locked(now)
            if self._maintenance_lease.active:
                if self._maintenance_lease.lease_id == request.lease_id:
                    snapshot = self._maintenance_snapshot_locked()
                    provider_session_ids = [session.provider_session_id for session in self._sessions.values() if session.state in {"running", "starting"}]
                    lease_id = request.lease_id
                    existing_active = True
                else:
                    raise HTTPException(status_code=409, detail="A different runtime maintenance lease is already active")
            else:
                self._maintenance_lease = RuntimeManagerMaintenanceLeaseResponse(
                    active=True,
                    lease_id=request.lease_id,
                    reason=request.reason,
                    retry_after_seconds=request.retry_after_seconds,
                    acquired_at=now,
                    expires_at=now + timedelta(seconds=self._maintenance_lease_ttl_seconds),
                    active_session_count=self._active_session_count_locked(),
                )
                provider_session_ids = [session.provider_session_id for session in self._sessions.values() if session.state in {"running", "starting"}]
                lease_id = request.lease_id
                existing_active = False
        if not existing_active:
            logger.info("Acquired runtime maintenance lease %s", lease_id)

        for provider_session_id in provider_session_ids:
            stopped = await self._stop_provider_session_for_maintenance(provider_session_id)
            if not stopped:
                logger.warning(
                    "Failed to stop runtime session %s during maintenance lease %s",
                    provider_session_id,
                    lease_id,
                )

        async with self._lock:
            snapshot = self._maintenance_snapshot_locked(utc_now())
            if snapshot.active and snapshot.active_session_count > 0:
                raise HTTPException(
                    status_code=409,
                    detail=(f"Runtime maintenance lease is active but not drained; {snapshot.active_session_count} active sessions remain."),
                )
            return snapshot

    async def release_maintenance_lease(
        self,
        lease_id: str,
    ) -> RuntimeManagerMaintenanceLeaseResponse:
        async with self._lock:
            self._expire_maintenance_lease_locked(utc_now())
            if not self._maintenance_lease.active:
                return RuntimeManagerMaintenanceLeaseResponse.inactive()
            if self._maintenance_lease.lease_id != lease_id:
                raise HTTPException(status_code=409, detail="Runtime maintenance lease is held by a different lease")
            self._maintenance_lease = RuntimeManagerMaintenanceLeaseResponse.inactive()
        logger.info("Released runtime maintenance lease %s", lease_id)
        return RuntimeManagerMaintenanceLeaseResponse.inactive()

    async def renew_maintenance_lease(
        self,
        lease_id: str,
        request: RuntimeManagerMaintenanceRenewRequest,
    ) -> RuntimeManagerMaintenanceLeaseResponse:
        async with self._lock:
            now = utc_now()
            self._expire_maintenance_lease_locked(now)
            if not self._maintenance_lease.active:
                raise HTTPException(status_code=404, detail="Runtime maintenance lease is not active")
            if self._maintenance_lease.lease_id != lease_id:
                raise HTTPException(status_code=409, detail="Runtime maintenance lease is held by a different lease")
            ttl_seconds = self._maintenance_lease_ttl_seconds if request.ttl_seconds is None else request.ttl_seconds
            base_time = now
            if self._maintenance_lease.expires_at is not None and self._maintenance_lease.expires_at > base_time:
                base_time = self._maintenance_lease.expires_at
            self._maintenance_lease = self._maintenance_lease.model_copy(
                update={
                    "expires_at": base_time + timedelta(seconds=ttl_seconds),
                    "active_session_count": self._active_session_count_locked(),
                }
            )
            return self._maintenance_snapshot_locked(now)

    async def get_session(self, provider_session_id: str) -> RuntimeSessionResponse:
        await self._cleanup_expired_sessions(utc_now())
        async with self._lock:
            if provider_session_id not in self._sessions:
                raise HTTPException(status_code=404, detail="Runtime session not found")

        session = await self._sync_session_from_worker_by_provider_id(provider_session_id)
        if session is None:
            raise HTTPException(status_code=409, detail="Runtime session changed during observation")
        return self._as_response(session)

    async def stop_session(self, provider_session_id: str) -> RuntimeSessionResponse:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    raise HTTPException(status_code=404, detail="Runtime session not found")
                if self._workspace_sqlite_maintenance.get(session.workspace_id):
                    raise HTTPException(status_code=423, detail="Workspace SQLite maintenance is active")
                worker_session_id = session.worker_session_id
                response_session = replace(session)
            try:
                worker_data = await asyncio.wait_for(
                    self._worker_service.stop_session(worker_session_id),
                    timeout=self._worker_call_timeout,
                )
                self._apply_worker_state(response_session, worker_data)
            except TimeoutError:
                response_session.state = "stopped"
                response_session.devserver_running = False
                response_session.last_error = "Worker stop timed out"
            response_session.updated_at = utc_now()

            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if session and session.worker_session_id == worker_session_id:
                    self._workspace_index.pop(session.workspace_id, None)
                    self._sessions.pop(provider_session_id, None)
            return self._as_response(response_session)

    async def restart_devserver(
        self,
        provider_session_id: str,
        workspace_env: dict[str, str] | None = None,
        workspace_env_visibility: dict[str, bool] | None = None,
        workspace_mounts: list[dict[str, Any]] | None = None,
    ) -> RuntimeSessionResponse:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    raise HTTPException(status_code=404, detail="Runtime session not found")
                worker_session_id = session.worker_session_id
            worker_data = await asyncio.wait_for(
                self._worker_service.restart_session(
                    worker_session_id,
                    workspace_env,
                    workspace_env_visibility,
                    workspace_mounts,
                ),
                timeout=self._worker_call_timeout,
            )

            async with self._lock:
                return self._apply_worker_data_response(
                    provider_session_id,
                    worker_session_id,
                    worker_data,
                )

    async def refresh_mounts(
        self,
        provider_session_id: str,
        workspace_mounts: list[dict[str, Any]],
        *,
        replace: bool = False,
    ) -> RuntimeSessionResponse:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    raise HTTPException(status_code=404, detail="Runtime session not found")
                worker_session_id = session.worker_session_id
            worker_data = await asyncio.wait_for(
                self._worker_service.refresh_mounts(
                    worker_session_id,
                    workspace_mounts=workspace_mounts,
                    replace=replace,
                ),
                timeout=self._worker_call_timeout,
            )

            async with self._lock:
                return self._apply_worker_data_response(
                    provider_session_id,
                    worker_session_id,
                    worker_data,
                )

    async def refresh_bridge_credential(
        self,
        provider_session_id: str,
        payload: BridgeCredentialRefreshRequest,
    ) -> RuntimeBridgeCredentialMetadata:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    raise HTTPException(status_code=404, detail="Runtime session not found")
                if not bool((session.runtime_capabilities or {}).get("bridge_credential_file")):
                    raise HTTPException(status_code=409, detail="Runtime worker does not support file bridge credentials")
                worker_session_id = session.worker_session_id
            return await self._worker_service.refresh_bridge_credential(
                worker_session_id,
                token=payload.token,
                expected_session_id=payload.expected_session_id,
                expected_revision=payload.expected_revision,
                request_id=payload.request_id,
            )

    async def restart_app(self, provider_session_id: str, payload: RuntimeAppRestartRequest) -> RuntimeSessionResponse:
        async with self._provider_lock(provider_session_id):
            async with self._lock:
                session = self._sessions.get(provider_session_id)
                if not session:
                    raise HTTPException(status_code=404, detail="Runtime session not found")
                worker_session_id = session.worker_session_id
            worker_data = await self._worker_service.restart_app(worker_session_id, payload.request_id)
            async with self._lock:
                return self._apply_worker_data_response(provider_session_id, worker_session_id, worker_data)

    def _apply_worker_data_response(
        self,
        provider_session_id: str,
        worker_session_id: str,
        worker_data: WorkerSessionResponse,
    ) -> RuntimeSessionResponse:
        session = self._sessions.get(provider_session_id)
        if not session or session.worker_session_id != worker_session_id:
            raise HTTPException(status_code=404, detail="Runtime session not found")
        self._apply_worker_state(session, worker_data)
        now = utc_now()
        session.updated_at = now
        session.lease_expires_at = now + timedelta(seconds=self._lease_ttl_seconds)
        return self._as_response(session)

    def _get_session_or_raise(self, provider_session_id: str) -> ManagerSession:
        """Look up a session without acquiring the lock (caller must hold it or accept race)."""
        session = self._sessions.get(provider_session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Runtime session not found")
        return session

    async def get_pty_websocket_url(
        self,
        provider_session_id: str,
    ) -> RuntimePtyUrlResponse:
        session = self._get_session_or_raise(provider_session_id)
        async with self._lock:
            if any(self._workspace_sqlite_maintenance.get(session.workspace_id, {}).values()):
                raise HTTPException(status_code=423, detail="Workspace SQLite maintenance is active")
        parsed = urlparse(session.preview_internal_url)
        if parsed.scheme == "https":
            ws_scheme = "wss"
        elif parsed.scheme == "http":
            ws_scheme = "ws"
        else:
            raise HTTPException(status_code=502, detail="Runtime preview URL invalid")
        ws_url = (
            f"{ws_scheme}://{parsed.hostname}"
            f"{':%d' % parsed.port if parsed.port else ''}"
            f"/worker/sessions/{quote(session.worker_session_id, safe='')}/pty"
            f"?token={quote(session.pty_access_token, safe='')}"
        )
        return RuntimePtyUrlResponse(ws_url=ws_url)

    def _session_for_file_authority(self, provider_session_id: str, file_authority: str | None) -> ManagerSession:
        """Compare the caller's expected live tree before dispatching to the worker.

        The worker repeats the exact-id check under its workspace file lock.
        """
        if file_authority == FILE_AUTHORITY_SAVED and provider_session_id in self._sessions:
            raise HTTPException(status_code=409, detail=file_authority_changed_detail())
        session = self._get_session_or_raise(provider_session_id)
        if file_authority is not None and session.file_authority != file_authority:
            raise HTTPException(status_code=409, detail=file_authority_changed_detail())
        return session

    async def read_file(
        self,
        provider_session_id: str,
        file_path: str,
        *,
        file_authority: str | None = None,
    ) -> RuntimeFileReadResponse:
        session = self._session_for_file_authority(provider_session_id, file_authority)
        return await self._worker_service.read_file(session.worker_session_id, file_path, file_authority=file_authority)

    async def write_file(
        self,
        provider_session_id: str,
        file_path: str,
        content: str,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        artifact_metadata: dict[str, Any] | None = None,
        *,
        file_authority: str | None = None,
    ) -> RuntimeFileReadResponse:
        session = self._session_for_file_authority(provider_session_id, file_authority)
        return await self._worker_service.write_file(
            session.worker_session_id,
            file_path,
            content,
            expected_content_hash=expected_content_hash,
            require_content_hash=require_content_hash,
            artifact_metadata=artifact_metadata,
            file_authority=file_authority,
        )

    async def delete_file(
        self,
        provider_session_id: str,
        file_path: str,
        *,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        session = self._session_for_file_authority(provider_session_id, file_authority)
        return await self._worker_service.delete_file(
            session.worker_session_id,
            file_path,
            expected_content_hash=expected_content_hash,
            require_content_hash=require_content_hash,
            file_authority=file_authority,
        )

    async def move_file(
        self,
        provider_session_id: str,
        old_path: str,
        new_path: str,
        *,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        session = self._session_for_file_authority(provider_session_id, file_authority)
        return await self._worker_service.move_file(
            session.worker_session_id,
            old_path,
            new_path,
            expected_content_hash=expected_content_hash,
            require_content_hash=require_content_hash,
            file_authority=file_authority,
        )

    async def capture_screenshot(
        self,
        provider_session_id: str,
        payload: RuntimeScreenshotRequest,
    ) -> RuntimeScreenshotResponse:
        session = self._get_session_or_raise(provider_session_id)
        return await self._worker_service.capture_screenshot(
            session.worker_session_id,
            payload,
        )

    async def content_probe(
        self,
        provider_session_id: str,
        payload: RuntimeContentProbeRequest,
    ) -> RuntimeContentProbeResponse:
        session = self._get_session_or_raise(provider_session_id)
        return await self._worker_service.content_probe(
            session.worker_session_id,
            payload,
        )

    async def exec_command(
        self,
        provider_session_id: str,
        command: str,
        timeout_seconds: int = 120,
        cwd: str | None = None,
    ) -> RuntimeExecResponse:
        session = self._get_session_or_raise(provider_session_id)
        async with self._lock:
            if any(self._workspace_sqlite_maintenance.get(session.workspace_id, {}).values()):
                raise HTTPException(status_code=423, detail="Workspace SQLite maintenance is active")
        return await self._worker_service.exec_command(
            session.worker_session_id,
            command,
            timeout_seconds=timeout_seconds,
            cwd=cwd,
        )

    async def acquire_sqlite_workspace_maintenance(self, workspace_id: str, request: RuntimeWorkspaceMaintenanceRequest) -> RuntimeWorkspaceMaintenanceResponse:
        """Delegate the per-workspace fence; POST is deliberately non-retryable upstream."""
        health = await self._worker_service.health()
        capabilities = dict((health.metadata or {}).get("runtime_capabilities") or {})
        if not bool(capabilities.get("sqlite_workspace_maintenance")):
            raise HTTPException(status_code=409, detail="Runtime worker upgrade required for SQLite maintenance")
        async with self._lock:
            leases = self._workspace_sqlite_maintenance.setdefault(workspace_id, {})
            current = leases.get(request.lease_id)
            if current is not None and current != request.maintenance:
                raise HTTPException(status_code=409, detail="Workspace SQLite maintenance lease mode conflicts")
            if current is None:
                if request.maintenance and leases or (not request.maintenance and any(leases.values())):
                    raise HTTPException(status_code=409, detail="Workspace SQLite maintenance is already held")
                leases[request.lease_id] = request.maintenance
            newly_registered = current is None
        try:
            result = await self._worker_service.acquire_sqlite_workspace_access(workspace_id, request.lease_id, maintenance=request.maintenance)
            return RuntimeWorkspaceMaintenanceResponse.model_validate(result)
        except Exception:
            if newly_registered:
                async with self._lock:
                    leases = self._workspace_sqlite_maintenance.get(workspace_id, {})
                    if leases.get(request.lease_id) == request.maintenance:
                        leases.pop(request.lease_id, None)
                        if not leases:
                            self._workspace_sqlite_maintenance.pop(workspace_id, None)
            raise

    async def release_sqlite_workspace_maintenance(self, workspace_id: str, lease_id: str) -> None:
        async with self._lock:
            leases = self._workspace_sqlite_maintenance.get(workspace_id, {})
            if leases and lease_id not in leases:
                raise HTTPException(status_code=409, detail="Workspace SQLite maintenance lease owner mismatch")
        await self._worker_service.release_sqlite_workspace_access(workspace_id, lease_id)
        async with self._lock:
            leases = self._workspace_sqlite_maintenance.get(workspace_id, {})
            if lease_id in leases:
                leases.pop(lease_id)
                if not leases:
                    self._workspace_sqlite_maintenance.pop(workspace_id, None)

    async def close_legacy_maintenance_git(self, workspace_id: str, lease_id: str, container_instance: str | None = None) -> dict[str, bool]:
        return await self._worker_service.close_legacy_maintenance_git(workspace_id, lease_id, container_instance)

    async def start_exec_job(
        self,
        provider_session_id: str,
        command: str,
        *,
        timeout_seconds: int = 120,
        cwd: str | None = None,
        user_id: str | None = None,
        credential_id: str | None = None,
        operation: str = "exec",
    ):
        session = self._get_session_or_raise(provider_session_id)
        return await self._worker_service.start_exec_job(
            session.worker_session_id, command, timeout_seconds=timeout_seconds, cwd=cwd, user_id=user_id, credential_id=credential_id, operation=operation
        )

    async def list_exec_jobs(self, provider_session_id: str):
        session = self._get_session_or_raise(provider_session_id)
        return await self._worker_service.list_exec_jobs(session.worker_session_id)

    async def get_exec_job(self, provider_session_id: str, job_id: str, *, cursor: int = 0, limit: int = 16384):
        session = self._get_session_or_raise(provider_session_id)
        return await self._worker_service.get_exec_job(session.worker_session_id, job_id, cursor=cursor, limit=limit)

    async def cancel_exec_job(self, provider_session_id: str, job_id: str):
        session = self._get_session_or_raise(provider_session_id)
        return await self._worker_service.cancel_exec_job(session.worker_session_id, job_id)

    async def external_browse(
        self,
        payload: "RuntimeExternalBrowseRequest",
    ) -> "RuntimeExternalBrowseResponse":
        method = getattr(self._worker_service, "external_browse", None)
        if method is None:
            raise HTTPException(
                status_code=503,
                detail="Runtime external browse capability not available",
            )
        return await asyncio.wait_for(
            method(payload),
            timeout=max(self._worker_call_timeout, int(payload.timeout_ms / 1000) + 5),
        )

    async def external_browse_for_session(
        self,
        provider_session_id: str,
        payload: RuntimeExternalBrowseRequest,
    ) -> RuntimeExternalBrowseResponse:
        session = self._get_session_or_raise(provider_session_id)
        return await asyncio.wait_for(
            self._worker_service.external_browse(
                payload,
                worker_session_id=session.worker_session_id,
            ),
            timeout=max(self._worker_call_timeout, int(payload.timeout_ms / 1000) + 5),
        )

    async def call_mcp_tool(
        self,
        provider_session_id: str,
        payload: RuntimeMcpToolCallRequest,
    ) -> RuntimeMcpToolCallResponse:
        session = self._get_session_or_raise(provider_session_id)
        return await asyncio.wait_for(
            self._worker_service.call_mcp_tool(session.worker_session_id, payload),
            timeout=max(self._worker_call_timeout, int(payload.timeout_ms / 1000) + 15),
        )

    async def list_mcp_tools(
        self,
        provider_session_id: str,
    ) -> RuntimeMcpToolListResponse:
        session = self._get_session_or_raise(provider_session_id)
        return await asyncio.wait_for(
            self._worker_service.list_mcp_tools(session.worker_session_id),
            timeout=self._worker_call_timeout,
        )

    async def list_global_mcp_tools(self) -> RuntimeMcpToolListResponse:
        return await asyncio.wait_for(
            self._worker_service.list_global_mcp_tools(),
            timeout=self._worker_call_timeout,
        )

    async def read_pdf(
        self,
        payload: RuntimePdfReadRequest,
    ) -> RuntimePdfReadResponse:
        method = getattr(self._worker_service, "read_pdf", None)
        if method is None:
            raise HTTPException(
                status_code=503,
                detail="Runtime PDF read capability not available",
            )
        return await asyncio.wait_for(
            method(payload),
            timeout=max(self._worker_call_timeout, 30),
        )

    async def read_pdf_for_session(
        self,
        provider_session_id: str,
        payload: RuntimePdfReadRequest,
    ) -> RuntimePdfReadResponse:
        session = self._get_session_or_raise(provider_session_id)
        return await asyncio.wait_for(
            self._worker_service.read_pdf(
                payload,
                worker_session_id=session.worker_session_id,
            ),
            timeout=max(self._worker_call_timeout, 30),
        )

    async def list_workspace_files(
        self,
        workspace_id: str,
        *,
        include_dirs: bool = False,
        workspace_mounts: list[dict[str, Any]] | None = None,
        file_authority: str | None = None,
    ) -> RuntimeWorkspaceFileListResponse:
        return await self._worker_service.list_workspace_files(
            workspace_id,
            include_dirs=include_dirs,
            workspace_mounts=workspace_mounts or [],
            file_authority=file_authority,
        )

    async def run_workspace_git_command(
        self,
        workspace_id: str,
        *,
        args: list[str],
        env: dict[str, str] | None = None,
        sqlite_history_operation_id: str | None = None,
        legacy_maintenance_lease_id: str | None = None,
        file_authority: str | None = None,
    ) -> RuntimeWorkspaceGitCommandResponse:
        return await self._worker_service.run_workspace_git_command(
            workspace_id,
            args=args,
            env=env,
            sqlite_history_operation_id=sqlite_history_operation_id,
            legacy_maintenance_lease_id=legacy_maintenance_lease_id,
            file_authority=file_authority,
        )

    async def get_workspace_scm_status(
        self,
        workspace_id: str,
    ) -> RuntimeWorkspaceScmStatusResponse:
        return await self._worker_service.get_workspace_scm_status(workspace_id)

    async def pool_status(self) -> dict[str, Any]:
        async def _collect() -> dict[str, Any]:
            async with self._lock:
                active = [s for s in self._sessions.values() if s.state in {"running", "starting"}]
                return {
                    "workers_total": 1,
                    "workers_leased": len(active),
                    "active_sessions": len(active),
                    "max_sessions": self._max_sessions,
                    "sessions": [
                        {
                            "provider_session_id": s.provider_session_id,
                            "workspace_id": s.workspace_id,
                            "state": s.state,
                            "devserver_running": s.devserver_running,
                        }
                        for s in active
                    ],
                }

        try:
            return await asyncio.wait_for(_collect(), timeout=2)
        except TimeoutError:
            # Lock held by reconcile loop; return minimal healthy response
            return {
                "workers_total": 1,
                "workers_leased": -1,
                "active_sessions": -1,
                "max_sessions": self._max_sessions,
                "sessions": [],
            }
