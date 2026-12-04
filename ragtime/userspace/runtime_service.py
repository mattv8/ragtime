from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import os
import re
import socket
import time as _time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, TypedDict, cast
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from fastapi import HTTPException
from jose import JWTError, jwt  # type: ignore[import-untyped]
from prisma import fields as prisma_fields
from prisma.errors import ForeignKeyViolationError
from starlette.websockets import WebSocket

from ragtime.config import settings
from ragtime.core.app_settings import get_app_settings
from ragtime.core.database import get_db
from ragtime.core.datetimes import coerce_utc_datetime, utc_now
from ragtime.core.logging import get_logger
from ragtime.core.runtime_manager_client import (
    RuntimeManagerFailure,
    RuntimeSessionStale,
    get_runtime_manager_request_config,
    runtime_manager_enabled,
    runtime_manager_request,
)
from ragtime.core.runtime_manager_client import (
    RuntimeManagerRequestConfig as _RuntimeManagerRequestConfig,
)
from ragtime.core.userspace_limits import resolve_userspace_exec_timeout
from ragtime.core.workspace_ops import normalize_runtime_file_path
from ragtime.indexer.workspace_state import build_workspace_chat_state
from ragtime.userspace.development_file_authority import (
    FILE_AUTHORITY_CHANGED_CODE,
    FileAuthority,
    current_file_authority,
    file_authority_changed_detail,
    live_file_authority,
    pinned_file_authority,
    require_manager_capability,
    saved_file_authority,
    workspace_lifecycle_lock,
)
from ragtime.userspace.models import (
    RuntimeOperationPhase,
    RuntimeSessionState,
    UserSpaceCapabilityTokenResponse,
    UserSpaceCollabSnapshotResponse,
    UserSpaceFileInfo,
    UserSpaceFileResponse,
    UserSpacePreviewLaunchResponse,
    UserSpacePreviewWarning,
    UserSpaceRuntimeActionResponse,
    UserSpaceRuntimeBridgeStatus,
    UserSpaceRuntimeObservation,
    UserSpaceRuntimeOperation,
    UserSpaceRuntimeSession,
    UserSpaceRuntimeSessionResponse,
    UserSpaceRuntimeStatusResponse,
    UserSpaceWorkspaceTabStateResponse,
)
from ragtime.userspace.preview_probe import (
    PREVIEW_HOST_PROBE_PATH,
    build_preview_probe_url,
    is_preview_probe_response,
)
from ragtime.userspace.runtime_errors import RuntimeVersionConflictError
from ragtime.userspace.service import userspace_service
from ragtime.userspace.workspace_code_index_service import workspace_code_index_service

logger = get_logger(__name__)


class _RuntimeBridgeStatusBaseKwargs(TypedDict):
    bridge_url: str | None
    token_session_id: str | None
    current_session_id: str | None
    issued_at: datetime | None
    expires_at: datetime | None
    last_success_at: datetime | None


_RUNTIME_CAPABILITY_TTL_SECONDS = 900
_RUNTIME_PREVIEW_BOOTSTRAP_TTL_SECONDS = 300
_RUNTIME_PREVIEW_SESSION_TTL_SECONDS = 14400
_RUNTIME_PREVIEW_SESSION_COOKIE_NAME = "userspace_preview_session"
_RUNTIME_DEVSERVER_PORT = 5173
_RUNTIME_PREVIEW_DEFAULT_BASE = f"http://127.0.0.1:{_RUNTIME_DEVSERVER_PORT}"
_RUNTIME_PROVIDER_MANAGER = "microvm_pool_v1"
_PROVIDER_STOP_UNCONFIRMED_DETAIL = "Runtime provider stop was not confirmed"
_INVALIDATED_RUNTIME_STATE_REASON = "Workspace snapshot restore invalidated active runtime state"
_RUNTIME_PREVIEW_GRANT_KIND = "userspace_preview_grant"
_RUNTIME_PREVIEW_SESSION_KIND = "userspace_preview_session"
_RUNTIME_BRIDGE_TOKEN_KIND = "userspace_runtime_bridge"
_RUNTIME_BRIDGE_TOKEN_TTL_SECONDS = 14400
_RUNTIME_BRIDGE_REFRESH_LEAD_SECONDS = 300
_RUNTIME_BRIDGE_REFRESH_WATCH_INTERVAL_SECONDS = 60.0
_RUNTIME_BRIDGE_REFRESH_MAX_CONCURRENCY = 4
# Prevent synchronized preview retries from causing restart storms after a
# failed bridge recovery attempt.
_RUNTIME_BRIDGE_RECOVERY_COOLDOWN_SECONDS = 120
_RUNTIME_BRIDGE_ACTIVE_SESSION_STATES = {"starting", "running"}
# Full mounted base path for the runtime-bridge execute route in
# ragtime/userspace/runtime_routes.py.
_RUNTIME_BRIDGE_ROUTE_BASE = "/indexes/userspace/runtime-bridge"
_RUNTIME_BRIDGE_TOKEN_FILE = "/run/.ragtime-bridge/token"
_RUNTIME_BRIDGE_RESERVED_ENV_KEYS = frozenset({"RAGTIME_BRIDGE_URL", "RAGTIME_BRIDGE_TOKEN", "RAGTIME_BRIDGE_TOKEN_FILE"})
_DEFAULT_USERSPACE_PREVIEW_BASE_DOMAIN = "userspace-preview.lvh.me"
_RUNTIME_PREVIEW_UPSTREAM_CACHE_TTL_SECONDS = 300
_RUNTIME_PROVIDER_STATUS_CACHE_TTL_SECONDS = 2.0
_RUNTIME_PROVIDER_STATUS_STALE_FALLBACK_SECONDS = 8.0
_RUNTIME_GC_SESSION_LIVENESS_GRACE_SECONDS = 120.0
_RUNTIME_GC_SESSION_STATUS_TIMEOUT_SECONDS = 5.0
_RUNTIME_BRIDGE_AUTH_FAILURE_AUDIT_WINDOW_SECONDS = 30.0
_RUNTIME_BRIDGE_AUTH_FAILURE_AUDIT_CACHE_MAX = 1024
_RUNTIME_BRIDGE_AUDIT_SUCCESS_SCAN_LIMIT = 10
_RUNTIME_PREVIEW_PROBE_CACHE_TTL_SECONDS = 3.0
_RUNTIME_PUBLIC_PREVIEW_DNS_CACHE_TTL_SECONDS = 30.0
_RUNTIME_PUBLIC_PREVIEW_PROBE_CACHE_TTL_SECONDS = 30.0
_RUNTIME_PUBLIC_PREVIEW_PROBE_ATTEMPTS = 2
_RUNTIME_PUBLIC_PREVIEW_PROBE_RETRY_DELAY_SECONDS = 0.2
# How often to (re-)log a WARNING for a given unreachable preview origin.
_RUNTIME_PUBLIC_PREVIEW_UNREACHABLE_LOG_INTERVAL_SECONDS = 300.0
_WORKSPACE_SERVICE_START_FAILURE_WINDOW_SECONDS = 300.0
_WORKSPACE_SERVICE_START_FAILURE_LIMIT = 3
_WORKSPACE_SERVICE_START_STATE_MAX = 512
_RUNTIME_RESTART_RECONCILE_ACCEPTED_GRACE_SECONDS = 60


@dataclass
class _CollabDocState:
    workspace_id: str
    file_path: str
    content: str
    disk_content: str
    version: int = 0
    pending_persists: int = 0
    clients: set[WebSocket] = field(default_factory=set)


@dataclass(frozen=True)
class _PreviewUpstreamCacheEntry:
    provider_session_id: str | None
    base_url: str
    cached_at: datetime
    expires_at: datetime


@dataclass(frozen=True)
class _ProviderStatusCacheEntry:
    payload: dict[str, Any]
    cached_at: datetime


@dataclass(frozen=True)
class _PreviewProbeCacheEntry:
    ok: bool
    checked_at: datetime


class UserSpaceRuntimeService:
    def __init__(self) -> None:
        self._collab_docs: dict[tuple[str, str], _CollabDocState] = {}
        self._collab_lock = asyncio.Lock()
        self._runtime_cache_lock = asyncio.Lock()
        self._global_mcp_tools_cache: list[dict[str, Any]] = []
        self._global_mcp_tools_cache_time: datetime = datetime.min.replace(tzinfo=timezone.utc)
        self._global_mcp_tools_last_attempt: datetime = datetime.min.replace(tzinfo=timezone.utc)
        self._workspace_generation: dict[str, int] = {}
        self._collab_presence: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        self._workspace_events: dict[str, asyncio.Condition] = {}
        self._workspace_event_payload: dict[str, dict[str, Any]] = {}
        self._runtime_watch_workspaces: set[str] = set()
        self._runtime_watch_signatures: dict[str, tuple[Any, ...]] = {}
        self._preview_base_domains: set[str] = set()
        self._preview_upstream_cache: dict[str, _PreviewUpstreamCacheEntry] = {}
        self._provider_status_cache: dict[str, _ProviderStatusCacheEntry] = {}
        self._workspace_preview_bridge_readiness_locks: dict[str, asyncio.Lock] = {}
        self._workspace_preview_bridge_readiness_locks_lock = asyncio.Lock()
        self._workspace_preview_bridge_last_recovery_attempt_ts: dict[str, float] = {}
        self._workspace_service_start_locks: dict[str, asyncio.Lock] = {}
        self._workspace_service_start_lock_last_used: dict[str, float] = {}
        self._workspace_service_start_locks_lock = asyncio.Lock()
        self._workspace_service_start_failures: dict[str, list[float]] = {}
        self._workspace_service_start_lock_max = _WORKSPACE_SERVICE_START_STATE_MAX
        self._workspace_service_start_failure_workspace_max = _WORKSPACE_SERVICE_START_STATE_MAX
        self._runtime_bridge_refresh_watch_task: asyncio.Task[None] | None = None
        self._runtime_bridge_auth_failure_audit_dedupe: dict[str, float] = {}
        self._runtime_bridge_auth_failure_audit_lock = asyncio.Lock()
        self._runtime_mount_spec_signatures: dict[str, str] = {}
        self._preview_probe_cache: dict[str, _PreviewProbeCacheEntry] = {}
        self._public_preview_dns_cache: dict[str, _PreviewProbeCacheEntry] = {}
        self._public_preview_probe_cache: dict[str, _PreviewProbeCacheEntry] = {}
        self._probe_tasks: dict[str, asyncio.Task[bool]] = {}
        # Throttle WARNING logs for preview-host unreachability to avoid
        # log-spam when a misconfigured wildcard vhost is probed repeatedly.
        # Maps probe_url -> monotonic timestamp of last emitted warning.
        self._preview_host_unreachable_log_ts: dict[str, float] = {}
        self._runtime_watch_task: asyncio.Task[None] | None = None
        self._runtime_watch_task_lock = asyncio.Lock()
        self._runtime_watch_interval_seconds = float(getattr(settings, "userspace_runtime_watch_interval_seconds", 1.0))
        # Consumed preview bootstrap grant JTIs with monotonic expiry.
        # Enforces single-use semantics for grants presented to
        # /__ragtime/bootstrap so a leaked URL cannot be replayed inside
        # the grant's TTL window.
        self._consumed_preview_grant_jtis: dict[str, float] = {}
        self._consumed_preview_grant_lock = asyncio.Lock()

    @staticmethod
    def _control_plane_base_url() -> str:
        scheme = "https" if bool(getattr(settings, "enable_https", False)) else "http"
        port = str(os.getenv("PORT", "8000") or "8000").strip() or "8000"
        return f"{scheme}://127.0.0.1:{port}"

    @staticmethod
    def _default_public_control_plane_origin() -> str:
        configured = str(getattr(settings, "external_base_url", "") or "").strip()
        if configured:
            parsed = urlsplit(configured)
            return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")

        scheme = "https" if bool(getattr(settings, "enable_https", False)) else "http"
        port = int(getattr(settings, "port", 8000) or 8000)
        host = "localhost"
        default_port = (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
        netloc = host if default_port else f"{host}:{port}"
        return f"{scheme}://{netloc}"

    @staticmethod
    def _runtime_bridge_control_plane_origin() -> str:
        configured_bridge_origin = str(getattr(settings, "runtime_bridge_base_url", "") or "").strip()
        if configured_bridge_origin:
            parsed = urlsplit(configured_bridge_origin)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")
            logger.warning("Ignoring invalid RUNTIME_BRIDGE_BASE_URL for runtime bridge origin resolution")

        public_origin = UserSpaceRuntimeService._default_public_control_plane_origin()
        if bool(getattr(settings, "enable_https", False)):
            return public_origin

        manager_base_url = str(getattr(get_runtime_manager_request_config(), "base_url", "") or "").strip()
        manager_parts = urlsplit(manager_base_url)
        manager_host = manager_parts.hostname
        if not manager_host or UserSpaceRuntimeService._is_loopback_host(manager_host):
            return public_origin

        manager_port = manager_parts.port or (443 if manager_parts.scheme == "https" else 80)
        bridge_host = UserSpaceRuntimeService._discover_runtime_bridge_host(manager_host, manager_port)
        if not bridge_host:
            return public_origin

        internal_scheme = "https" if bool(getattr(settings, "enable_https", False)) else "http"
        internal_port = int(getattr(settings, "port", 8000) or 8000)
        return UserSpaceRuntimeService._build_origin_with_host(internal_scheme, bridge_host, internal_port)

    @staticmethod
    def _is_loopback_host(hostname: str | None) -> bool:
        normalized = str(hostname or "").strip().strip(".").strip("[]").lower()
        if not normalized:
            return False
        if normalized == "localhost" or normalized.endswith(".localhost"):
            return True
        try:
            return ipaddress.ip_address(normalized).is_loopback
        except ValueError:
            return False

    @staticmethod
    def _discover_runtime_bridge_host(manager_host: str, manager_port: int) -> str | None:
        socket_family = socket.AF_INET6 if ":" in str(manager_host).strip().strip("[]") else socket.AF_INET
        try:
            with socket.socket(socket_family, socket.SOCK_DGRAM) as probe_socket:
                probe_socket.connect((manager_host, manager_port))
                local_host = str(probe_socket.getsockname()[0] or "").strip()
                peer_host = str(probe_socket.getpeername()[0] or "").strip()
        except OSError:
            return None
        if not UserSpaceRuntimeService._is_private_or_link_local_ip(peer_host):
            return None
        if not local_host or UserSpaceRuntimeService._is_loopback_host(local_host):
            return None
        return local_host

    @staticmethod
    def _is_private_or_link_local_ip(hostname: str | None) -> bool:
        normalized = str(hostname or "").strip().strip("[]")
        if not normalized:
            return False
        try:
            address = ipaddress.ip_address(normalized)
        except ValueError:
            return False
        return bool(address.is_private or address.is_link_local)

    @staticmethod
    def _build_origin_with_host(scheme: str, host: str, port: int) -> str:
        normalized_host = str(host or "").strip()
        if ":" in normalized_host and not normalized_host.startswith("["):
            normalized_host = f"[{normalized_host}]"
        return f"{scheme}://{normalized_host}:{port}"

    @staticmethod
    def _preview_host_label(workspace_id: str) -> str:
        normalized = re.sub(r"[^a-z0-9-]", "-", str(workspace_id or "").strip().lower())
        normalized = re.sub(r"-{2,}", "-", normalized).strip("-")
        if not normalized:
            digest = hashlib.sha256(f"userspace-preview:{workspace_id}:{settings.encryption_key}".encode("utf-8")).hexdigest()
            normalized = digest[:20]
        return normalized[:63].rstrip("-")

    @staticmethod
    def _is_localhost_like_host(hostname: str | None) -> bool:
        normalized = str(hostname or "").strip().strip(".").lower().strip("[]")
        return normalized in {"localhost", "127.0.0.1", "::1"} or normalized.endswith(".localhost")

    @staticmethod
    def _normalize_preview_base_domain_candidate(value: str | None) -> str | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        parsed = urlsplit(raw if "://" in raw else f"//{raw}")
        candidate = (parsed.hostname or raw).strip().strip(".").lower()
        if candidate.startswith("*."):
            candidate = candidate[2:]
        if not candidate or any(char.isspace() for char in candidate):
            return None
        return candidate

    def _configured_preview_base_domain(self) -> str | None:
        return self._normalize_preview_base_domain_candidate(getattr(settings, "userspace_preview_base_domain", ""))

    def _resolve_preview_base_domain(
        self,
        control_plane_origin: str | None,
    ) -> tuple[str, str]:
        configured = self._configured_preview_base_domain()
        if configured:
            return configured, "configured"

        parsed = urlsplit(str(control_plane_origin or "").strip())
        hostname = str(parsed.hostname or "").strip().strip(".").lower()
        if not hostname:
            raise HTTPException(
                status_code=500,
                detail="Unable to derive userspace preview domain from the current origin",
            )

        if bool(getattr(settings, "debug_mode", False)) and self._is_localhost_like_host(hostname):
            return _DEFAULT_USERSPACE_PREVIEW_BASE_DOMAIN, "debug_default"
        if self._is_localhost_like_host(hostname):
            return "localhost", "derived"
        return hostname, "derived"

    def _remember_preview_base_domain(self, base_domain: str) -> None:
        normalized = self._normalize_preview_base_domain_candidate(base_domain)
        if normalized:
            self._preview_base_domains.add(normalized)

    def get_preview_base_domains(self) -> set[str]:
        domains = {domain for domain in self._preview_base_domains if self._normalize_preview_base_domain_candidate(domain)}
        configured = self._configured_preview_base_domain()
        if configured:
            domains.add(configured)
        elif external_host := self._normalize_preview_base_domain_candidate(
            getattr(settings, "external_base_url", ""),
        ):
            domains.add(external_host)
        if bool(getattr(settings, "debug_mode", False)):
            domains.add(_DEFAULT_USERSPACE_PREVIEW_BASE_DOMAIN)
        return domains

    async def _build_preview_launch_warning(
        self,
        *,
        preview_origin: str,
        resolved_base_domain: str,
        source: str,
        include_network_checks: bool = True,
    ) -> UserSpacePreviewWarning | None:
        parsed = urlsplit(preview_origin)
        preview_host = str(parsed.hostname or "").strip().lower()
        if not preview_host:
            return None

        if source == "debug_default":
            return None
        if self._is_localhost_like_host(resolved_base_domain) or resolved_base_domain.endswith(".localhost"):
            return None
        if resolved_base_domain == _DEFAULT_USERSPACE_PREVIEW_BASE_DOMAIN:
            return UserSpacePreviewWarning(
                issue_code="preview_dev_domain_outside_debug",
                title="Userspace preview domain is using the dev-only default",
                warnings=[
                    "userspace-preview.lvh.me is only meant for local DEBUG_MODE development.",
                    "Either set USERSPACE_PREVIEW_BASE_DOMAIN to a real wildcard DNS/TLS domain, or unset it to auto-derive from your Ragtime origin.",
                ],
                dismiss_key=f"userspace-preview-warning:{resolved_base_domain}:dev-domain",
                resolved_base_domain=resolved_base_domain,
                preview_host=preview_host,
                source=cast(Any, source),
            )

        if not include_network_checks:
            return None

        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if not await self._resolve_preview_host_cached(preview_host, port):
            return UserSpacePreviewWarning(
                issue_code="preview_dns_unresolvable",
                title="Userspace preview DNS is not resolving",
                warnings=[
                    f"{preview_host} did not resolve during preview launch checks.",
                    f"Either configure wildcard DNS/TLS for *.{resolved_base_domain} pointing back to Ragtime, or set USERSPACE_PREVIEW_BASE_DOMAIN to a domain with working wildcard resolution.",
                ],
                dismiss_key=f"userspace-preview-warning:{resolved_base_domain}:dns",
                resolved_base_domain=resolved_base_domain,
                preview_host=preview_host,
                source=cast(Any, source),
            )

        if not await self._probe_public_preview_origin_cached(preview_origin):
            return UserSpacePreviewWarning(
                issue_code="preview_host_unreachable",
                title="Userspace preview subdomains are not reaching Ragtime",
                warnings=[
                    f"{preview_host} resolves in DNS but does not reach Ragtime's public preview endpoint.",
                    f"Either fix wildcard routing/TLS for *.{resolved_base_domain} to reach Ragtime, or set USERSPACE_PREVIEW_BASE_DOMAIN to a domain with working wildcard proxy.",
                ],
                dismiss_key=f"userspace-preview-warning:{resolved_base_domain}:routing",
                resolved_base_domain=resolved_base_domain,
                preview_host=preview_host,
                source=cast(Any, source),
            )
        return None

    def _build_preview_origin(
        self,
        workspace_id: str,
        *,
        control_plane_origin: str | None = None,
    ) -> str:
        parsed = urlsplit(control_plane_origin or self._default_public_control_plane_origin())
        base_domain, _ = self._resolve_preview_base_domain(control_plane_origin or self._default_public_control_plane_origin())
        self._remember_preview_base_domain(base_domain)
        host = f"{self._preview_host_label(workspace_id)}.{base_domain}"
        port = parsed.port
        use_default_port = (parsed.scheme == "https" and port in {None, 443}) or (parsed.scheme == "http" and port in {None, 80})
        netloc = host if use_default_port else f"{host}:{port}"
        return urlunsplit((parsed.scheme or "http", netloc, "", "", "")).rstrip("/")

    def get_preview_origin(
        self,
        workspace_id: str,
        *,
        control_plane_origin: str | None = None,
    ) -> str:
        return self._build_preview_origin(
            workspace_id,
            control_plane_origin=control_plane_origin,
        )

    def _build_preview_token(
        self,
        claims: dict[str, Any],
        *,
        ttl_seconds: int,
    ) -> tuple[str, datetime]:
        now = utc_now()
        expires_at = now + timedelta(seconds=self._clamp_preview_token_ttl_seconds(ttl_seconds))
        payload = {key: value for key, value in claims.items() if value is not None}
        payload.update(
            {
                "iat": int(now.timestamp()),
                "exp": int(expires_at.timestamp()),
                "jti": str(uuid4()),
            }
        )
        token = jwt.encode(payload, settings.encryption_key, algorithm=settings.jwt_algorithm)
        return token, expires_at

    @staticmethod
    def _clamp_preview_token_ttl_seconds(ttl_seconds: int) -> int:
        return max(60, min(ttl_seconds, 86400))

    def _sanitize_preview_path(self, path: str | None, query: str | None = None) -> str:
        normalized = "/" + (path or "").lstrip("/")
        if normalized.startswith("/__ragtime/"):
            normalized = "/"
        if query:
            normalized = f"{normalized}?{query}"
        return normalized

    def _build_preview_launch_expiration(
        self,
        *,
        session_expires_at: datetime | None = None,
    ) -> datetime:
        expires_at = utc_now() + timedelta(seconds=self._clamp_preview_token_ttl_seconds(_RUNTIME_PREVIEW_SESSION_TTL_SECONDS))
        if session_expires_at is None:
            return expires_at
        if session_expires_at.tzinfo is None:
            session_expires_at = session_expires_at.replace(tzinfo=timezone.utc)
        return min(expires_at, session_expires_at)

    async def _describe_preview_launch(
        self,
        *,
        workspace_id: str,
        control_plane_origin: str,
    ) -> tuple[str, UserSpacePreviewWarning | None]:
        resolved_base_domain, source = self._resolve_preview_base_domain(control_plane_origin)
        self._remember_preview_base_domain(resolved_base_domain)
        preview_origin = self._build_preview_origin(
            workspace_id,
            control_plane_origin=control_plane_origin,
        )
        preview_warning = await self._build_preview_launch_warning(
            preview_origin=preview_origin,
            resolved_base_domain=resolved_base_domain,
            source=source,
            include_network_checks=False,
        )
        return preview_origin, preview_warning

    async def _build_workspace_preview_launch_response(
        self,
        *,
        workspace_id: str,
        subject_user_id: str | None,
        control_plane_origin: str,
        path: str,
        parent_origin: str | None,
        mode: str,
        share_token: str | None = None,
        owner_username: str | None = None,
        share_slug: str | None = None,
        share_access_mode: str | None = None,
    ) -> UserSpacePreviewLaunchResponse:
        preview_origin, preview_warning = await self._describe_preview_launch(
            workspace_id=workspace_id,
            control_plane_origin=control_plane_origin,
        )
        preview_host = urlsplit(preview_origin).netloc.lower()
        grant_payload: dict[str, Any] = {
            "kind": _RUNTIME_PREVIEW_GRANT_KIND,
            "sub": subject_user_id,
            "workspace_id": workspace_id,
            "preview_mode": mode,
            "preview_host": preview_host,
            "parent_origin": (parent_origin or "").strip() or None,
            "target_path": path,
            "share_token": share_token,
            "owner_username": owner_username,
            "share_slug": share_slug,
        }
        if share_access_mode:
            grant_payload["share_access_mode"] = share_access_mode
        grant_token, expires_at = self._build_preview_token(
            grant_payload,
            ttl_seconds=_RUNTIME_PREVIEW_BOOTSTRAP_TTL_SECONDS,
        )
        bootstrap_query = urlencode({"grant": grant_token})
        return UserSpacePreviewLaunchResponse(
            workspace_id=workspace_id,
            preview_origin=preview_origin,
            preview_url=f"{preview_origin}/__ragtime/bootstrap?{bootstrap_query}",
            expires_at=expires_at,
            preview_warning=preview_warning,
        )

    async def describe_workspace_preview_launch(
        self,
        workspace_id: str,
        user_id: str,
        *,
        control_plane_origin: str,
        session_expires_at: datetime | None = None,
    ) -> tuple[str, datetime, UserSpacePreviewWarning | None]:
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        await self._ensure_workspace_preview_bridge_ready(session)
        preview_origin, preview_warning = await self._describe_preview_launch(
            workspace_id=workspace_id,
            control_plane_origin=control_plane_origin,
        )
        expires_at = self._build_preview_launch_expiration(
            session_expires_at=session_expires_at,
        )
        return preview_origin, expires_at, preview_warning

    def build_preview_session_token(self, claims: dict[str, Any]) -> tuple[str, datetime]:
        payload = dict(claims)
        payload["kind"] = _RUNTIME_PREVIEW_SESSION_KIND
        return self._build_preview_token(
            payload,
            ttl_seconds=_RUNTIME_PREVIEW_SESSION_TTL_SECONDS,
        )

    def build_runtime_bridge_token(self, workspace_id: str, session_id: str) -> str:
        now = int(_time.time())
        payload = {
            "kind": _RUNTIME_BRIDGE_TOKEN_KIND,
            "workspace_id": workspace_id,
            "session_id": session_id,
            "iat": now,
            "exp": now + _RUNTIME_BRIDGE_TOKEN_TTL_SECONDS,
        }
        return jwt.encode(payload, settings.encryption_key, algorithm=settings.jwt_algorithm)

    def _build_runtime_bridge_env(self, workspace_id: str, session_id: str) -> dict[str, str]:
        origin = self._runtime_bridge_control_plane_origin().rstrip("/")
        return {
            "RAGTIME_BRIDGE_URL": f"{origin}{_RUNTIME_BRIDGE_ROUTE_BASE}",
            "RAGTIME_BRIDGE_TOKEN_FILE": _RUNTIME_BRIDGE_TOKEN_FILE,
        }

    def _decode_signed_token(self, token: str, *, invalid_detail: str) -> dict[str, Any]:
        try:
            return cast(
                dict[str, Any],
                jwt.decode(
                    token,
                    settings.encryption_key,
                    algorithms=[settings.jwt_algorithm],
                ),
            )
        except JWTError as exc:
            raise HTTPException(status_code=401, detail=invalid_detail) from exc

    @staticmethod
    def _parse_runtime_bridge_datetime(value: Any) -> datetime | None:
        if isinstance(value, datetime):
            return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        text = str(value or "").strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)

    async def _log_runtime_bridge_auth_failure(
        self,
        *,
        reason: str,
        claims: dict[str, Any] | None = None,
        current_session_id: str | None = None,
    ) -> None:
        payload = {
            "reason": reason,
            "workspace_id": str((claims or {}).get("workspace_id") or "").strip() or None,
            "token_session_id": str((claims or {}).get("session_id") or "").strip() or None,
            "current_session_id": str(current_session_id or "").strip() or None,
        }
        sanitized_payload = {key: value for key, value in payload.items() if value is not None}
        logger.warning("Runtime bridge auth failed: %s", sanitized_payload)
        if claims is None:
            return
        workspace_id = str(claims.get("workspace_id") or "").strip()
        token_session_id = str(claims.get("session_id") or "").strip() or None
        if not workspace_id:
            return
        dedupe_key = hashlib.sha256(
            json.dumps(
                {
                    "workspace_id": workspace_id,
                    "token_session_id": token_session_id,
                    "reason": reason,
                    "current_session_id": str(current_session_id or "").strip() or None,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        now_ts = _time.monotonic()
        async with self._runtime_bridge_auth_failure_audit_lock:
            expired_keys = [key for key, expiry in self._runtime_bridge_auth_failure_audit_dedupe.items() if expiry <= now_ts]
            for key in expired_keys:
                self._runtime_bridge_auth_failure_audit_dedupe.pop(key, None)
            existing_expiry = self._runtime_bridge_auth_failure_audit_dedupe.get(dedupe_key)
            if existing_expiry is not None and existing_expiry > now_ts:
                return
            if len(self._runtime_bridge_auth_failure_audit_dedupe) >= _RUNTIME_BRIDGE_AUTH_FAILURE_AUDIT_CACHE_MAX:
                oldest_key = min(
                    self._runtime_bridge_auth_failure_audit_dedupe,
                    key=lambda key: self._runtime_bridge_auth_failure_audit_dedupe[key],
                )
                self._runtime_bridge_auth_failure_audit_dedupe.pop(oldest_key, None)
            self._runtime_bridge_auth_failure_audit_dedupe[dedupe_key] = now_ts + _RUNTIME_BRIDGE_AUTH_FAILURE_AUDIT_WINDOW_SECONDS
        await self._audit(
            workspace_id,
            "runtime_bridge_auth_failure",
            user_id=None,
            session_id=token_session_id,
            payload=sanitized_payload,
        )

    @staticmethod
    def _runtime_bridge_audit_payload_error(payload: Any) -> Any:
        if isinstance(payload, dict):
            return payload.get("error")
        if isinstance(payload, str):
            try:
                decoded = json.loads(payload)
            except ValueError:
                return payload
            if isinstance(decoded, dict):
                return decoded.get("error")
        return None

    def _finalize_workspace_env(
        self,
        workspace_id: str,
        session_id: str,
        base_env: dict[str, str],
    ) -> dict[str, str]:
        return {
            **{key: value for key, value in base_env.items() if key not in _RUNTIME_BRIDGE_RESERVED_ENV_KEYS},
            **self._build_runtime_bridge_env(workspace_id, session_id),
        }

    @staticmethod
    def _strip_runtime_bridge_reserved_env(base_env: dict[str, Any]) -> dict[str, Any]:
        """Keep caller-owned environment metadata from overriding platform identity."""
        return {key: value for key, value in base_env.items() if key not in _RUNTIME_BRIDGE_RESERVED_ENV_KEYS}

    def verify_preview_token(self, token: str, *, expected_kind: str) -> dict[str, Any]:
        claims = self._decode_signed_token(token, invalid_detail="Invalid preview token")

        if str(claims.get("kind") or "").strip() != expected_kind:
            raise HTTPException(status_code=401, detail="Invalid preview token")
        workspace_id = str(claims.get("workspace_id") or "").strip()
        if not workspace_id:
            raise HTTPException(status_code=401, detail="Invalid preview token")
        return claims

    async def _get_runtime_session_record(self, session_id: str) -> Any:
        db = await get_db()
        model = self._runtime_session_model(db)
        return await model.find_unique(where={"id": session_id})

    async def verify_runtime_bridge_token(self, token: str | None) -> dict[str, Any]:
        if not token:
            await self._log_runtime_bridge_auth_failure(reason="missing_token")
            raise HTTPException(status_code=401, detail="Runtime bridge token required")
        try:
            claims = self._decode_signed_token(token, invalid_detail="Invalid runtime bridge token")
        except HTTPException:
            await self._log_runtime_bridge_auth_failure(reason="invalid_or_expired_token")
            raise

        workspace_id = str(claims.get("workspace_id") or "").strip()
        session_id = str(claims.get("session_id") or "").strip()
        if claims.get("kind") != _RUNTIME_BRIDGE_TOKEN_KIND or not workspace_id or not session_id:
            await self._log_runtime_bridge_auth_failure(reason="invalid_claims", claims=claims)
            raise HTTPException(status_code=401, detail="Invalid runtime bridge token")

        session = await self._get_runtime_session_record(session_id)
        current_session = await self._get_active_session_row(workspace_id)
        current_session_id = str(getattr(current_session, "id", "") or "").strip() or None
        if current_session_id and current_session_id != session_id:
            await self._log_runtime_bridge_auth_failure(
                reason="session_mismatch",
                claims=claims,
                current_session_id=current_session_id,
            )
            raise HTTPException(status_code=401, detail="Runtime bridge session mismatch")
        if (
            session is None
            or str(getattr(session, "workspaceId", "") or "") != workspace_id
            or str(getattr(session, "state", "") or "") not in _RUNTIME_BRIDGE_ACTIVE_SESSION_STATES
        ):
            await self._log_runtime_bridge_auth_failure(
                reason="session_inactive",
                claims=claims,
                current_session_id=current_session_id,
            )
            raise HTTPException(status_code=401, detail="Runtime bridge session is not active")

        leased_by_user_id = str(getattr(session, "leasedByUserId", "") or "").strip()
        if not leased_by_user_id:
            raise HTTPException(status_code=401, detail="Runtime bridge session is not active")

        claims["leased_by_user_id"] = leased_by_user_id

        return claims

    async def _get_latest_runtime_bridge_success_at(
        self,
        workspace_id: str,
        session_id: str,
    ) -> datetime | None:
        db = await get_db()
        model = self._runtime_audit_model(db)
        try:
            rows = await model.find_many(
                where={
                    "workspaceId": workspace_id,
                    "sessionId": session_id,
                    "eventType": "runtime_bridge_execute",
                },
                order={"createdAt": "desc"},
                take=_RUNTIME_BRIDGE_AUDIT_SUCCESS_SCAN_LIMIT,
            )
        except Exception:
            return None
        for row in rows or []:
            payload = getattr(row, "eventPayload", getattr(row, "event_payload", None))
            if self._runtime_bridge_audit_payload_error(payload) not in {None, "", False}:
                continue
            value = getattr(row, "createdAt", getattr(row, "created_at", None))
            parsed = self._parse_runtime_bridge_datetime(value)
            if parsed is not None:
                return parsed
        return None

    async def _get_runtime_bridge_status_for_session(
        self,
        session: UserSpaceRuntimeSession | None,
        provider_status: dict[str, Any] | None,
        *,
        include_last_success: bool = True,
    ) -> UserSpaceRuntimeBridgeStatus:
        if session is None or session.state not in {"starting", "running"}:
            return UserSpaceRuntimeBridgeStatus(
                state="not_running",
                current_session_id=getattr(session, "id", None) if session else None,
                detail="Runtime session is not active",
            )
        if provider_status is None:
            return UserSpaceRuntimeBridgeStatus(
                state="unavailable",
                current_session_id=session.id,
                detail="Runtime provider status unavailable",
            )
        raw_credential = provider_status.get("bridge_credential")
        if not isinstance(raw_credential, dict):
            return UserSpaceRuntimeBridgeStatus(
                state="missing",
                current_session_id=session.id,
                detail="Runtime bridge credential metadata unavailable",
            )

        bridge_url = str(raw_credential.get("bridge_url") or "").strip() or None
        token_kind = str(raw_credential.get("token_kind") or "").strip() or None
        workspace_id = str(raw_credential.get("workspace_id") or "").strip() or None
        token_session_id = str(raw_credential.get("session_id") or "").strip() or None
        issued_at = self._parse_runtime_bridge_datetime(raw_credential.get("issued_at"))
        expires_at = self._parse_runtime_bridge_datetime(raw_credential.get("expires_at"))
        mode = str(raw_credential.get("mode") or "").strip()
        revision = raw_credential.get("revision", 0)
        if not isinstance(revision, int) or revision < 0:
            revision = 0
        last_success_at = await self._get_latest_runtime_bridge_success_at(session.workspace_id, session.id) if include_last_success else None

        base_kwargs: _RuntimeBridgeStatusBaseKwargs = {
            "bridge_url": bridge_url,
            "token_session_id": token_session_id,
            "current_session_id": session.id,
            "issued_at": issued_at,
            "expires_at": expires_at,
            "last_success_at": last_success_at,
        }

        if mode != "worker_file" or token_kind != _RUNTIME_BRIDGE_TOKEN_KIND or workspace_id != session.workspace_id or not bridge_url or not token_session_id:
            return UserSpaceRuntimeBridgeStatus(
                state="invalid",
                detail="Runtime bridge credential metadata is invalid; perform a full runtime-session restart",
                revision=revision,
                **base_kwargs,
            )
        if expires_at is not None and expires_at <= utc_now():
            return UserSpaceRuntimeBridgeStatus(
                state="expired",
                detail="Runtime bridge credential has expired",
                mode="worker_file",
                revision=revision,
                **base_kwargs,
            )
        if token_session_id != session.id:
            return UserSpaceRuntimeBridgeStatus(
                state="session_mismatch",
                detail="Runtime bridge credential is bound to a different session",
                mode="worker_file",
                revision=revision,
                **base_kwargs,
            )
        return UserSpaceRuntimeBridgeStatus(state="healthy", mode="worker_file", revision=revision, **base_kwargs)

    async def _get_workspace_preview_bridge_readiness_lock(
        self,
        workspace_id: str,
    ) -> asyncio.Lock:
        async with self._workspace_preview_bridge_readiness_locks_lock:
            existing = self._workspace_preview_bridge_readiness_locks.get(workspace_id)
            if existing is None:
                existing = asyncio.Lock()
                self._workspace_preview_bridge_readiness_locks[workspace_id] = existing
            return existing

    async def _get_workspace_service_start_lock(self, workspace_id: str) -> asyncio.Lock:
        async with self._workspace_service_start_locks_lock:
            now_ts = _time.monotonic()
            existing = self._workspace_service_start_locks.get(workspace_id)
            if existing is None:
                existing = asyncio.Lock()
                self._workspace_service_start_locks[workspace_id] = existing
            self._workspace_service_start_lock_last_used[workspace_id] = now_ts
            self._prune_workspace_service_start_locks_locked(protected_workspace_id=workspace_id)
            return existing

    def _prune_workspace_service_start_locks_locked(self, *, protected_workspace_id: str) -> None:
        while len(self._workspace_service_start_locks) > self._workspace_service_start_lock_max:
            removable_workspace_id: str | None = None
            removable_last_used: float | None = None
            for candidate_workspace_id, candidate_lock in self._workspace_service_start_locks.items():
                if candidate_workspace_id == protected_workspace_id or candidate_lock.locked():
                    continue
                candidate_last_used = self._workspace_service_start_lock_last_used.get(candidate_workspace_id, float("-inf"))
                if removable_last_used is None or candidate_last_used < removable_last_used:
                    removable_workspace_id = candidate_workspace_id
                    removable_last_used = candidate_last_used
            if removable_workspace_id is None:
                return
            self._workspace_service_start_locks.pop(removable_workspace_id, None)
            self._workspace_service_start_lock_last_used.pop(removable_workspace_id, None)

    def _prune_all_workspace_service_start_failures(self, now_ts: float) -> None:
        latest_failure_by_workspace: list[tuple[str, float]] = []
        for candidate_workspace_id in list(self._workspace_service_start_failures):
            failures = [
                value
                for value in self._workspace_service_start_failures.get(candidate_workspace_id, [])
                if now_ts - value < _WORKSPACE_SERVICE_START_FAILURE_WINDOW_SECONDS
            ]
            if failures:
                self._workspace_service_start_failures[candidate_workspace_id] = failures
                latest_failure_by_workspace.append((candidate_workspace_id, max(failures)))
            else:
                self._workspace_service_start_failures.pop(candidate_workspace_id, None)
        if len(self._workspace_service_start_failures) <= self._workspace_service_start_failure_workspace_max:
            return
        latest_failure_by_workspace.sort(key=lambda item: item[1])
        for candidate_workspace_id, _ in latest_failure_by_workspace:
            if len(self._workspace_service_start_failures) <= self._workspace_service_start_failure_workspace_max:
                break
            self._workspace_service_start_failures.pop(candidate_workspace_id, None)

    def _prune_workspace_service_start_failures(self, workspace_id: str, now_ts: float) -> list[float]:
        self._prune_all_workspace_service_start_failures(now_ts)
        return list(self._workspace_service_start_failures.get(workspace_id, []))

    def _workspace_service_start_retry_after_seconds(self, failures: list[float], now_ts: float) -> int:
        if not failures:
            return int(_WORKSPACE_SERVICE_START_FAILURE_WINDOW_SECONDS)
        oldest = min(failures)
        remaining = _WORKSPACE_SERVICE_START_FAILURE_WINDOW_SECONDS - (now_ts - oldest)
        return max(1, int(remaining + 0.999999))

    async def ensure_service_preview_session(self, workspace_id: str) -> UserSpaceRuntimeSession:
        now_ts = _time.monotonic()
        failures = self._prune_workspace_service_start_failures(workspace_id, now_ts)
        if len(failures) >= _WORKSPACE_SERVICE_START_FAILURE_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Workspace runtime start is temporarily throttled",
                headers={"Retry-After": str(self._workspace_service_start_retry_after_seconds(failures, now_ts))},
            )
        try:
            session = await self.ensure_shared_preview_session(workspace_id)
        except HTTPException as exc:
            if exc.status_code in {502, 503}:
                failures = self._prune_workspace_service_start_failures(workspace_id, _time.monotonic())
                failures.append(_time.monotonic())
                self._workspace_service_start_failures[workspace_id] = failures
                self._prune_all_workspace_service_start_failures(_time.monotonic())
                retry_after = self._workspace_service_start_retry_after_seconds(failures, _time.monotonic())
                raise HTTPException(
                    status_code=503,
                    detail=str(exc.detail) or "Workspace runtime unavailable",
                    headers={"Retry-After": str(retry_after)},
                ) from exc
            raise
        self._workspace_service_start_failures.pop(workspace_id, None)
        return session

    @staticmethod
    def _bridge_recovery_monotonic() -> float:
        return _time.monotonic()

    @staticmethod
    def _workspace_preview_bridge_status_needs_recovery(
        status: UserSpaceRuntimeBridgeStatus,
    ) -> bool:
        if status.state != "healthy":
            return True
        expires_at = status.expires_at
        if expires_at is None:
            return True
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        refresh_deadline = utc_now() + timedelta(seconds=_RUNTIME_BRIDGE_REFRESH_LEAD_SECONDS)
        return expires_at <= refresh_deadline

    async def _get_workspace_preview_bridge_status(
        self,
        session: UserSpaceRuntimeSession,
        *,
        max_age_seconds: float = 0,
        include_last_success: bool = True,
    ) -> UserSpaceRuntimeBridgeStatus:
        provider_status = await self._runtime_provider_get_status(
            session.provider_session_id,
            max_age_seconds=max_age_seconds,
            allow_stale_on_error=False,
        )
        return await self._get_runtime_bridge_status_for_session(
            session,
            provider_status,
            include_last_success=include_last_success,
        )

    @staticmethod
    def _workspace_preview_bridge_not_ready_detail(
        status: UserSpaceRuntimeBridgeStatus,
    ) -> str:
        if status.state == "healthy":
            return (
                "Runtime bridge credentials are too close to expiry for preview launch "
                f"(must be more than {_RUNTIME_BRIDGE_REFRESH_LEAD_SECONDS} seconds from expiry)"
            )
        return f"Runtime bridge credentials are not ready for preview launch: {status.detail or status.state}"

    async def _ensure_workspace_preview_bridge_ready(
        self,
        session: UserSpaceRuntimeSession,
    ) -> None:
        status = await self._get_workspace_preview_bridge_status(
            session,
            max_age_seconds=_RUNTIME_PROVIDER_STATUS_CACHE_TTL_SECONDS,
            include_last_success=False,
        )
        if not self._workspace_preview_bridge_status_needs_recovery(status):
            return

        workspace_lock = await self._get_workspace_preview_bridge_readiness_lock(session.workspace_id)
        async with workspace_lock:
            status = await self._get_workspace_preview_bridge_status(
                session,
                include_last_success=False,
            )
            if not self._workspace_preview_bridge_status_needs_recovery(status):
                return

            # Missing provider sessions and unusable metadata need lifecycle
            # reconciliation, not credential rotation. No refresh was attempted,
            # so these states must not consume the recovery cooldown.
            if status.state == "unavailable":
                raise HTTPException(status_code=503, detail="Runtime bridge provider status is unavailable; retry shortly")
            if status.state == "not_running":
                raise HTTPException(status_code=503, detail="Runtime session is not running; retry preview launch shortly")
            if status.state in {"missing", "invalid", "session_mismatch"}:
                raise HTTPException(
                    status_code=409,
                    detail="Runtime bridge metadata cannot be refreshed; perform a full runtime-session restart",
                )

            now_ts = self._bridge_recovery_monotonic()
            last_attempt_ts = self._workspace_preview_bridge_last_recovery_attempt_ts.get(session.workspace_id)
            if last_attempt_ts is not None:
                remaining_seconds = _RUNTIME_BRIDGE_RECOVERY_COOLDOWN_SECONDS - (now_ts - last_attempt_ts)
                if remaining_seconds > 0:
                    retry_after_seconds = max(1, int(remaining_seconds + 0.999999))
                    raise HTTPException(
                        status_code=503,
                        detail="Runtime bridge recovery is cooling down; retry preview launch shortly",
                        headers={"Retry-After": str(retry_after_seconds)},
                    )

            self._workspace_preview_bridge_last_recovery_attempt_ts[session.workspace_id] = now_ts

            await self._refresh_file_bridge_credential(session, status)

            active = await self._get_active_session_row(session.workspace_id)
            if active is None:
                raise HTTPException(
                    status_code=502,
                    detail="Runtime session is no longer active after bridge refresh",
                )
            refreshed_session = self._to_runtime_session(active)
            if refreshed_session.id != session.id:
                raise HTTPException(
                    status_code=502,
                    detail="Runtime session changed during bridge refresh",
                )

            refreshed_status = await self._get_workspace_preview_bridge_status(
                refreshed_session,
                include_last_success=False,
            )
            if self._workspace_preview_bridge_status_needs_recovery(refreshed_status):
                raise HTTPException(
                    status_code=502,
                    detail=self._workspace_preview_bridge_not_ready_detail(refreshed_status),
                )

    async def _refresh_file_bridge_credential(self, session: UserSpaceRuntimeSession, status: UserSpaceRuntimeBridgeStatus) -> None:
        """Rotate a worker-file credential without restarting the application."""
        if not session.provider_session_id or status.token_session_id != session.id:
            raise HTTPException(status_code=409, detail="Runtime bridge session changed during refresh")
        provider_status = await self._runtime_provider_get_status(session.provider_session_id, max_age_seconds=0)
        raw = (provider_status or {}).get("bridge_credential")
        if not isinstance(raw, dict) or str(raw.get("mode") or "").strip() != "worker_file":
            raise HTTPException(status_code=409, detail="Runtime worker does not support file bridge credentials")
        revision = raw.get("revision", 0)
        if not isinstance(revision, int) or revision < 0:
            raise HTTPException(status_code=409, detail="Runtime bridge credential revision is invalid")
        try:
            await self._runtime_provider_refresh_bridge_credential(
                session.provider_session_id,
                token=self.build_runtime_bridge_token(session.workspace_id, session.id),
                expected_session_id=session.id,
                expected_revision=revision,
                request_id=str(uuid4()),
            )
        except HTTPException as exc:
            # Re-observe after a conflicted/ambiguous delivery; never replay it.
            if exc.status_code not in {409, 502, 503, 504}:
                raise
            observed = await self._runtime_provider_get_status(session.provider_session_id, max_age_seconds=0)
            credential = (observed or {}).get("bridge_credential")
            refreshed = await self._get_runtime_bridge_status_for_session(session, observed, include_last_success=False)
            if (
                not isinstance(credential, dict)
                or refreshed.state != "healthy"
                or refreshed.mode != "worker_file"
                or refreshed.revision <= revision
                or refreshed.token_session_id != session.id
            ):
                raise HTTPException(status_code=409, detail="Runtime bridge credential refresh was not confirmed") from exc

    async def get_runtime_bridge_status(
        self,
        workspace_id: str,
        user_id: str,
    ) -> UserSpaceRuntimeBridgeStatus:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        active = await self._get_active_session_row(workspace_id)
        session = self._to_runtime_session(active) if active else None
        provider_status = None
        if session is not None:
            try:
                provider_status = await self._runtime_provider_get_status(
                    session.provider_session_id,
                    max_age_seconds=_RUNTIME_PROVIDER_STATUS_CACHE_TTL_SECONDS,
                    allow_stale_on_error=True,
                )
            except HTTPException:
                provider_status = None
        return await self._get_runtime_bridge_status_for_session(session, provider_status)

    async def refresh_runtime_bridge_credentials(
        self,
        workspace_id: str,
        user_id: str,
    ) -> UserSpaceRuntimeBridgeStatus:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        await self._ensure_workspace_preview_bridge_ready(session)
        return await self.get_runtime_bridge_status(workspace_id, user_id)

    async def _refresh_runtime_bridge_credentials_for_active_workspaces(self) -> None:
        db = await get_db()
        model = self._runtime_session_model(db)
        rows = await model.find_many(
            where={"state": {"in": ["starting", "running"]}},
            order={"updatedAt": "desc"},
        )

        newest_sessions_by_workspace: dict[str, UserSpaceRuntimeSession] = {}
        for row in rows or []:
            workspace_id = str(getattr(row, "workspaceId", getattr(row, "workspace_id", "")) or "").strip()
            if not workspace_id or workspace_id in newest_sessions_by_workspace:
                continue
            newest_sessions_by_workspace[workspace_id] = self._to_runtime_session(row)

        semaphore = asyncio.Semaphore(_RUNTIME_BRIDGE_REFRESH_MAX_CONCURRENCY)

        async def refresh_workspace(workspace_id: str, session: UserSpaceRuntimeSession) -> None:
            async with semaphore:
                status_name: str = session.state
                try:
                    status = await self._get_workspace_preview_bridge_status(session)
                    status_name = status.state
                    # The watch only renews credentials. Session recreation and
                    # invalid metadata are handled by the runtime lifecycle.
                    if status.state not in {"healthy", "expired"}:
                        return
                    if not self._workspace_preview_bridge_status_needs_recovery(status):
                        return
                    last_attempt_ts = self._workspace_preview_bridge_last_recovery_attempt_ts.get(workspace_id)
                    if last_attempt_ts is not None and self._bridge_recovery_monotonic() - last_attempt_ts < _RUNTIME_BRIDGE_RECOVERY_COOLDOWN_SECONDS:
                        return
                    await self._ensure_workspace_preview_bridge_ready(session)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Runtime bridge refresh watch failed for workspace %s (status=%s)",
                        workspace_id,
                        status_name,
                        exc_info=True,
                    )

        await asyncio.gather(*(refresh_workspace(workspace_id, session) for workspace_id, session in newest_sessions_by_workspace.items()))

    def schedule_runtime_bridge_refresh_watch(self) -> None:
        task = self._runtime_bridge_refresh_watch_task
        if task is not None and not task.done():
            return
        self._runtime_bridge_refresh_watch_task = asyncio.create_task(
            self._runtime_bridge_refresh_watch_loop(),
            name="userspace-runtime-bridge-refresh-watch",
        )

    @staticmethod
    def _log_runtime_bridge_refresh_watch_task_failure(task: asyncio.Task[None]) -> None:
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return
        if exc is None:
            return
        logger.warning(
            "Runtime bridge refresh watch task failed during shutdown (%s)",
            type(exc).__name__,
        )

    async def shutdown_runtime_bridge_refresh_watch(self) -> None:
        task = self._runtime_bridge_refresh_watch_task
        if task is not None:
            if task.done():
                self._log_runtime_bridge_refresh_watch_task_failure(task)
            else:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    self._log_runtime_bridge_refresh_watch_task_failure(task)
                else:
                    self._log_runtime_bridge_refresh_watch_task_failure(task)
        self._runtime_bridge_refresh_watch_task = None

    async def _runtime_bridge_refresh_watch_loop(self) -> None:
        while True:
            try:
                await self._refresh_runtime_bridge_credentials_for_active_workspaces()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Runtime bridge refresh watch scan failed", exc_info=True)
            await asyncio.sleep(_RUNTIME_BRIDGE_REFRESH_WATCH_INTERVAL_SECONDS)

    async def consume_preview_grant(self, claims: dict[str, Any]) -> None:
        """Enforce single-use semantics for preview bootstrap grants.

        Raises HTTPException(401) if the grant's `jti` has already been
        consumed within its expiry window. Tokens without a `jti` or `exp`
        claim are rejected because replay protection cannot be guaranteed.
        """
        jti = str(claims.get("jti") or "").strip()
        exp_raw = claims.get("exp")
        try:
            exp_ts = float(exp_raw) if exp_raw is not None else 0.0
        except (TypeError, ValueError):
            exp_ts = 0.0
        if not jti or exp_ts <= 0.0:
            raise HTTPException(status_code=401, detail="Invalid preview token")

        now_ts = _time.time()
        async with self._consumed_preview_grant_lock:
            # Opportunistically drop expired entries so the cache stays bounded.
            expired = [key for key, expiry in self._consumed_preview_grant_jtis.items() if expiry <= now_ts]
            for key in expired:
                self._consumed_preview_grant_jtis.pop(key, None)

            if jti in self._consumed_preview_grant_jtis:
                raise HTTPException(
                    status_code=401,
                    detail="Preview grant already used",
                )
            self._consumed_preview_grant_jtis[jti] = exp_ts

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(cast(float, value))
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(cast(str, value).strip())
        return None

    @staticmethod
    def _resolve_provider_last_error(
        payload: dict[str, Any],
        fallback: str | None = None,
    ) -> str | None:
        if "last_error" not in payload:
            return fallback
        raw_value = payload.get("last_error")
        if raw_value is None:
            return None
        if isinstance(raw_value, str):
            normalized = raw_value.strip()
            return normalized or None
        normalized = str(raw_value).strip()
        return normalized or None

    @staticmethod
    def _is_runtime_manager_not_found(exc: HTTPException) -> bool:
        return isinstance(exc, RuntimeManagerFailure) and exc.missing_origin is not None

    @staticmethod
    def _provider_status_needs_start(provider_status: dict[str, Any]) -> bool:
        phase = str(provider_status.get("runtime_operation_phase") or "").strip()
        if phase in {"failed", "stopped"}:
            return True

        state = str(provider_status.get("state") or "").strip()
        if state in {"stopped", "error"}:
            return True

        if provider_status.get("devserver_running") is False and phase not in {
            "queued",
            "provisioning",
            "bootstrapping",
            "deps_install",
            "launching",
            "probing",
        }:
            return True

        return False

    def _runtime_session_model(self, db: Any) -> Any:
        return getattr(db, "userspaceruntimesession")

    @staticmethod
    def _runtime_operation_model(db: Any) -> Any:
        return getattr(db, "workspaceruntimeoperation")

    @staticmethod
    def _missing_runtime_session_field(exc: Exception) -> str | None:
        detail = str(exc)
        marker = "UserSpaceRuntimeSession.data."
        if marker not in detail:
            return None
        tail = detail.split(marker, 1)[1]
        missing_field = tail.split("`", 1)[0].split()[0].strip()
        return missing_field or None

    @staticmethod
    def _sanitize_pg_strings(data: dict[str, Any]) -> dict[str, Any]:
        """Strip null bytes (0x00) that PostgreSQL text columns reject."""
        cleaned: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, str) and "\x00" in value:
                value = value.replace("\x00", "")
            cleaned[key] = value
        return cleaned

    async def _prisma_write_with_field_fallback(
        self,
        model: Any,
        operation: str,
        data: dict[str, Any],
        *,
        where: dict[str, Any] | None = None,
    ) -> Any:
        """Execute a Prisma create/update, auto-stripping unknown fields on retry.

        Args:
            model: Prisma model handle.
            operation: ``"create"`` or ``"update"``.
            data: Field payload (will be copied and sanitized).
            where: Required for ``"update"`` operations.
        """
        payload = self._sanitize_pg_strings(dict(data))
        op_fn = getattr(model, operation)
        attempts = 0
        while True:
            try:
                kwargs: dict[str, Any] = {"data": payload}
                if where is not None:
                    kwargs["where"] = where
                return await op_fn(**kwargs)
            except Exception as exc:
                attempts += 1
                missing_field = self._missing_runtime_session_field(exc)
                if not missing_field or missing_field not in payload or attempts > 8:
                    raise
                payload.pop(missing_field, None)
                logger.warning(
                    "Runtime session %s dropped unsupported prisma field '%s'",
                    operation,
                    missing_field,
                )

    async def _runtime_session_update_row(
        self,
        model: Any,
        row_id: str,
        data: dict[str, Any],
    ) -> Any:
        return await self._prisma_write_with_field_fallback(model, "update", data, where={"id": row_id})

    async def _runtime_session_create_row(
        self,
        model: Any,
        data: dict[str, Any],
    ) -> Any:
        return await self._prisma_write_with_field_fallback(model, "create", data)

    def _runtime_audit_model(self, db: Any) -> Any:
        return getattr(db, "userspaceruntimeauditevent")

    # Cached audit insert shape index to avoid probing every call.
    _audit_shape_index: int | None = None

    def _collab_doc_model(self, db: Any) -> Any:
        return getattr(db, "userspacecollabdoc")

    def _to_runtime_session(self, row: Any) -> UserSpaceRuntimeSession:
        state_value = getattr(row, "state", "stopped")
        state_text = state_value if isinstance(state_value, str) else str(getattr(state_value, "value", state_value))
        if state_text not in {"starting", "running", "stopping", "stopped", "error"}:
            state_text = "stopped"
        state = cast(RuntimeSessionState, state_text)
        return UserSpaceRuntimeSession(
            id=str(getattr(row, "id", "")),
            workspace_id=str(getattr(row, "workspaceId", "")),
            leased_by_user_id=str(getattr(row, "leasedByUserId", "")),
            state=state,
            runtime_provider=str(getattr(row, "runtimeProvider", "microvm_pool_v1")),
            provider_session_id=getattr(row, "providerSessionId", None),
            preview_internal_url=getattr(row, "previewInternalUrl", None),
            launch_framework=getattr(row, "launchFramework", None),
            launch_command=getattr(row, "launchCommand", None),
            launch_cwd=getattr(row, "launchCwd", None),
            launch_port=getattr(row, "launchPort", None),
            created_at=getattr(row, "createdAt"),
            updated_at=getattr(row, "updatedAt"),
            last_heartbeat_at=getattr(row, "lastHeartbeatAt", None),
            idle_expires_at=getattr(row, "idleExpiresAt", None),
            ttl_expires_at=getattr(row, "ttlExpiresAt", None),
            last_error=getattr(row, "lastError", None),
        )

    def _merge_provider_status(
        self,
        session: UserSpaceRuntimeSession,
        provider_status: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a Prisma update payload by merging provider status into session fields.

        Returns only fields that actually changed.  The caller can persist
        or discard the delta as appropriate.
        """
        _valid = {"starting", "running", "stopping", "stopped", "error"}
        state_raw = str(provider_status.get("state") or "").strip()
        state = state_raw if state_raw in _valid else session.state

        preview = str(provider_status.get("preview_internal_url") or "").strip() or session.preview_internal_url or _RUNTIME_PREVIEW_DEFAULT_BASE
        framework = str(provider_status.get("launch_framework") or "").strip() or session.launch_framework
        command = str(provider_status.get("launch_command") or "").strip() or session.launch_command
        cwd = str(provider_status.get("launch_cwd") or "").strip() or session.launch_cwd
        port = self._optional_int(provider_status.get("launch_port")) or session.launch_port
        last_error = self._resolve_provider_last_error(provider_status, fallback=session.last_error)

        update: dict[str, Any] = {}
        if state != session.state:
            update["state"] = state
        if preview != session.preview_internal_url:
            update["previewInternalUrl"] = preview
        if framework != session.launch_framework:
            update["launchFramework"] = framework
        if command != session.launch_command:
            update["launchCommand"] = command
        if cwd != session.launch_cwd:
            update["launchCwd"] = cwd
        if port != session.launch_port:
            update["launchPort"] = port
        if last_error != session.last_error:
            update["lastError"] = last_error

        return update

    def _normalize_file_path(self, file_path: str) -> str:
        return normalize_runtime_file_path(
            file_path,
            is_reserved_path=userspace_service.is_reserved_internal_path,
        )

    async def _get_active_session_row(self, workspace_id: str) -> Any | None:
        db = await get_db()
        model = self._runtime_session_model(db)
        return await model.find_first(
            where={
                "workspaceId": workspace_id,
                "state": {"in": ["starting", "running"]},
            },
            order={"updatedAt": "desc"},
        )

    async def _get_latest_session_row(self, workspace_id: str) -> Any | None:
        db = await get_db()
        model = self._runtime_session_model(db)
        return await model.find_first(
            where={"workspaceId": workspace_id},
            order={"updatedAt": "desc"},
        )

    def _resolve_preview_base_url(self, session: UserSpaceRuntimeSession | None) -> str:
        value = (session.preview_internal_url or "").strip() if session else ""
        if value.startswith("http://") or value.startswith("https://"):
            return value.rstrip("/")
        return _RUNTIME_PREVIEW_DEFAULT_BASE

    @staticmethod
    def _cache_entry_is_fresh(cached_at: datetime, max_age_seconds: float) -> bool:
        if max_age_seconds <= 0:
            return False
        return (datetime.now(timezone.utc) - cached_at).total_seconds() <= max(0.0, max_age_seconds)

    async def _cache_preview_upstream_session(
        self,
        session: UserSpaceRuntimeSession,
    ) -> None:
        now = utc_now()
        async with self._runtime_cache_lock:
            self._preview_upstream_cache[session.workspace_id] = _PreviewUpstreamCacheEntry(
                provider_session_id=session.provider_session_id,
                base_url=self._resolve_preview_base_url(session),
                cached_at=now,
                expires_at=now + timedelta(seconds=_RUNTIME_PREVIEW_UPSTREAM_CACHE_TTL_SECONDS),
            )

    async def _get_cached_preview_upstream_base_url(
        self,
        workspace_id: str,
    ) -> str | None:
        async with self._runtime_cache_lock:
            entry = self._preview_upstream_cache.get(workspace_id)
            if entry is None:
                return None
            if entry.expires_at <= utc_now():
                self._preview_upstream_cache.pop(workspace_id, None)
                return None
            return entry.base_url

    async def _cache_provider_status(
        self,
        provider_session_id: str,
        payload: dict[str, Any],
    ) -> None:
        if not provider_session_id:
            return
        async with self._runtime_cache_lock:
            self._provider_status_cache[provider_session_id] = _ProviderStatusCacheEntry(
                payload=dict(payload),
                cached_at=utc_now(),
            )

    async def _get_cached_provider_status(
        self,
        provider_session_id: str,
        *,
        max_age_seconds: float,
    ) -> dict[str, Any] | None:
        async with self._runtime_cache_lock:
            entry = self._provider_status_cache.get(provider_session_id)
            if entry is None:
                return None
            if not self._cache_entry_is_fresh(entry.cached_at, max_age_seconds):
                return None
            return dict(entry.payload)

    async def _drop_provider_status_cache(
        self,
        provider_session_id: str | None,
    ) -> None:
        if not provider_session_id:
            return
        async with self._runtime_cache_lock:
            self._provider_status_cache.pop(provider_session_id, None)
            self._runtime_mount_spec_signatures.pop(provider_session_id, None)

    async def _mark_provider_session_missing(
        self,
        session: UserSpaceRuntimeSession,
        detail: str,
    ) -> None:
        db = await get_db()
        model = self._runtime_session_model(db)
        await self._runtime_session_update_row(
            model,
            session.id,
            {
                "state": "stopped",
                "lastHeartbeatAt": utc_now(),
                "lastError": detail[:500],
            },
        )
        await self._invalidate_workspace_runtime_caches(
            session.workspace_id,
            invalidate_preview_host=True,
        )

    async def invalidate_preview_session_cache(self, workspace_id: str) -> None:
        async with self._runtime_cache_lock:
            preview_entry = self._preview_upstream_cache.pop(workspace_id, None)
            self._preview_probe_cache.pop(workspace_id, None)
            if preview_entry and preview_entry.provider_session_id:
                self._provider_status_cache.pop(
                    preview_entry.provider_session_id,
                    None,
                )

    async def _invalidate_workspace_runtime_caches(
        self,
        workspace_id: str,
        *,
        invalidate_preview_host: bool = False,
    ) -> None:
        await self.invalidate_preview_session_cache(workspace_id)
        if invalidate_preview_host:
            from ragtime.userspace.preview_host import (
                invalidate_preview_sessions_for_workspace,
            )

            await invalidate_preview_sessions_for_workspace(workspace_id)

    async def _get_cached_probe_result(
        self,
        cache: dict[str, _PreviewProbeCacheEntry],
        key: str,
        *,
        max_age_seconds: float,
    ) -> bool | None:
        async with self._runtime_cache_lock:
            entry = cache.get(key)
            if entry is None:
                return None
            if not self._cache_entry_is_fresh(
                entry.checked_at,
                max_age_seconds,
            ):
                return None
            return entry.ok

    async def _cache_probe_result(
        self,
        cache: dict[str, _PreviewProbeCacheEntry],
        key: str,
        ok: bool,
    ) -> None:
        async with self._runtime_cache_lock:
            cache[key] = _PreviewProbeCacheEntry(ok=ok, checked_at=utc_now())

    async def _run_cached_probe(
        self,
        *,
        cache: dict[str, _PreviewProbeCacheEntry],
        cache_key: str,
        ttl_seconds: float,
        inflight_key: str,
        probe: Callable[[], Any],
    ) -> bool:
        cached = await self._get_cached_probe_result(
            cache,
            cache_key,
            max_age_seconds=ttl_seconds,
        )
        if cached is not None:
            return cached

        async with self._runtime_cache_lock:
            task = self._probe_tasks.get(inflight_key)
            if task is None:
                task = asyncio.create_task(probe())
                self._probe_tasks[inflight_key] = task

        try:
            ok = bool(await task)
        except Exception:
            ok = False
        finally:
            async with self._runtime_cache_lock:
                if self._probe_tasks.get(inflight_key) is task:
                    self._probe_tasks.pop(inflight_key, None)

        await self._cache_probe_result(cache, cache_key, ok)
        return ok

    async def _probe_preview_base_url_cached(
        self,
        workspace_id: str,
        base_url: str,
    ) -> bool:
        return await self._run_cached_probe(
            cache=self._preview_probe_cache,
            cache_key=workspace_id,
            ttl_seconds=_RUNTIME_PREVIEW_PROBE_CACHE_TTL_SECONDS,
            inflight_key=f"workspace-preview:{workspace_id}",
            probe=lambda: self._probe_preview_base_url(base_url),
        )

    async def _resolve_preview_host_cached(self, preview_host: str, port: int) -> bool:
        cache_key = f"{preview_host}:{port}"
        return await self._run_cached_probe(
            cache=self._public_preview_dns_cache,
            cache_key=cache_key,
            ttl_seconds=_RUNTIME_PUBLIC_PREVIEW_DNS_CACHE_TTL_SECONDS,
            inflight_key=f"dns:{cache_key}",
            probe=lambda: self._resolve_preview_host(preview_host, port),
        )

    async def _resolve_preview_host(self, preview_host: str, port: int) -> bool:
        try:
            await asyncio.to_thread(
                socket.getaddrinfo,
                preview_host,
                port,
                type=socket.SOCK_STREAM,
            )
        except OSError:
            return False
        return True

    async def _probe_public_preview_origin_cached(self, preview_origin: str) -> bool:
        probe_url = build_preview_probe_url(preview_origin)
        cache_key = f"{preview_origin.rstrip('/')}|{probe_url}"
        ok = await self._run_cached_probe(
            cache=self._public_preview_probe_cache,
            cache_key=cache_key,
            ttl_seconds=_RUNTIME_PUBLIC_PREVIEW_PROBE_CACHE_TTL_SECONDS,
            inflight_key=f"public-preview:{cache_key}",
            probe=lambda: self._probe_public_preview_origin(
                preview_origin,
                probe_url,
            ),
        )
        if not ok:
            self._log_preview_host_unreachable(preview_origin, probe_url)
        return ok

    def _log_preview_host_unreachable(
        self,
        preview_origin: str,
        probe_url: str,
    ) -> None:
        """Emit a rate-limited WARNING when a preview subdomain is unreachable.

        The reverse proxy in front of Ragtime is a common misconfiguration
        surface; surfacing these probe failures in server logs lets operators
        diagnose ``502 Bad Gateway`` on preview subdomains without inspecting
        per-workspace UI state.
        """

        now = _time.monotonic()
        last = self._preview_host_unreachable_log_ts.get(probe_url, 0.0)
        if now - last < _RUNTIME_PUBLIC_PREVIEW_UNREACHABLE_LOG_INTERVAL_SECONDS:
            return
        self._preview_host_unreachable_log_ts[probe_url] = now
        logger.warning(
            "Preview host unreachable: %s did not respond to public probe %s. Check that the reverse proxy forwards *.<base_domain> to Ragtime.",
            preview_origin,
            probe_url,
        )

    async def _probe_public_preview_origin(
        self,
        preview_origin: str,
        probe_url: str,
    ) -> bool:
        """Probe preview routing with retries and a direct-host fallback.

        ``preview-probe.<base-domain>`` is the primary signal because it avoids
        needing per-workspace routing registration, but some proxies may update
        workspace host routes before the shared probe host. In that case, fall
        back to probing the workspace subdomain directly before reporting an
        unreachable warning.
        """

        timeout = httpx.Timeout(connect=1.0, read=1.0, write=1.0, pool=0.5)
        direct_probe_url = f"{preview_origin.rstrip('/')}{PREVIEW_HOST_PROBE_PATH}"
        candidate_urls = [probe_url]
        if direct_probe_url != probe_url:
            candidate_urls.append(direct_probe_url)

        async def _run_probe() -> bool:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
            ) as client:
                for candidate_url in candidate_urls:
                    for attempt in range(1, _RUNTIME_PUBLIC_PREVIEW_PROBE_ATTEMPTS + 1):
                        try:
                            response = await client.get(candidate_url)
                            if is_preview_probe_response(
                                response.status_code,
                                response.headers,
                            ):
                                return True
                        except Exception:
                            pass

                        if attempt < _RUNTIME_PUBLIC_PREVIEW_PROBE_ATTEMPTS:
                            await asyncio.sleep(_RUNTIME_PUBLIC_PREVIEW_PROBE_RETRY_DELAY_SECONDS * attempt)
            return False

        try:
            return await asyncio.wait_for(_run_probe(), timeout=3.0)
        except asyncio.TimeoutError:
            return False

    async def _probe_preview_base_url(self, base_url: str) -> bool:
        health_candidates = ["/", "/@vite/client"]
        # Reduced timeouts to prevent UI locking during workspace switch
        timeout = httpx.Timeout(connect=0.4, read=0.5, write=0.5, pool=0.4)

        async def check_candidate(client: httpx.AsyncClient, candidate: str) -> bool:
            try:
                response = await client.get(f"{base_url}{candidate}")
                if response.status_code < 500:
                    return True
            except Exception:
                pass
            return False

        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            # Check all health candidates in parallel using asyncio.gather
            results = await asyncio.gather(*(check_candidate(client, c) for c in health_candidates))
            return any(results)

    def _build_capability_token_response(
        self,
        workspace_id: str,
        user_id: str,
        capabilities: list[str],
        *,
        session_id: str | None = None,
        ttl_seconds: int = _RUNTIME_CAPABILITY_TTL_SECONDS,
    ) -> UserSpaceCapabilityTokenResponse:
        now = utc_now()
        expires_at = now + timedelta(seconds=max(60, min(ttl_seconds, 3600)))
        claims = {
            "sub": user_id,
            "workspace_id": workspace_id,
            "session_id": session_id,
            "capabilities": sorted({c for c in capabilities if c}),
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
            "jti": str(uuid4()),
        }
        token = jwt.encode(claims, settings.encryption_key, algorithm=settings.jwt_algorithm)
        return UserSpaceCapabilityTokenResponse(
            token=token,
            expires_at=expires_at,
            workspace_id=workspace_id,
            session_id=session_id,
            capabilities=cast(list[str], claims["capabilities"]),
        )

    def _runtime_provider_name(self) -> str:
        return _RUNTIME_PROVIDER_MANAGER

    def _runtime_manager_request_config(self) -> _RuntimeManagerRequestConfig:
        return get_runtime_manager_request_config()

    def _runtime_manager_enabled(self) -> bool:
        return runtime_manager_enabled(self._runtime_manager_request_config())

    @staticmethod
    def _runtime_mount_spec_signature(workspace_mounts: list[dict[str, Any]]) -> str:
        canonical_specs = [json.dumps(dict(mount), sort_keys=True, separators=(",", ":"), default=str) for mount in workspace_mounts]
        canonical_specs.sort()
        payload = json.dumps(canonical_specs, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def _cache_runtime_mount_spec_signature(
        self,
        provider_session_id: str | None,
        workspace_mounts: list[dict[str, Any]],
    ) -> None:
        if not provider_session_id:
            return
        signature = self._runtime_mount_spec_signature(workspace_mounts)
        async with self._runtime_cache_lock:
            self._runtime_mount_spec_signatures[provider_session_id] = signature

    async def _refresh_runtime_mounts_if_specs_changed(
        self,
        session: UserSpaceRuntimeSession,
    ) -> None:
        provider_session_id = session.provider_session_id
        if not provider_session_id or session.state not in {"running", "starting"}:
            return

        workspace_mounts = await userspace_service.resolve_workspace_mounts_for_runtime(session.workspace_id)
        signature = self._runtime_mount_spec_signature(workspace_mounts)
        async with self._runtime_cache_lock:
            cached_signature = self._runtime_mount_spec_signatures.get(provider_session_id)
        if cached_signature == signature:
            return

        try:
            provider_status = await self._runtime_provider_refresh_mounts(
                provider_session_id,
                workspace_mounts,
                replace=True,
            )
            await self._persist_runtime_mount_refresh_result(session, provider_status)
            await self._cache_runtime_mount_spec_signature(provider_session_id, workspace_mounts)
        except HTTPException as exc:
            if self._is_runtime_manager_not_found(exc):
                detail = str(exc.detail).strip() or "Runtime session not found"
                await self._mark_provider_session_missing(session, detail)
            raise

    def _require_runtime_manager(self) -> None:
        if self._runtime_manager_enabled():
            return
        raise HTTPException(
            status_code=503,
            detail="Runtime manager is required for userspace runtime offload",
        )

    async def _runtime_manager_request(
        self,
        method: str,
        path: str,
        *,
        json_payload: dict[str, Any] | None = None,
        timeout_override_seconds: float | None = None,
        retry_safe: bool = True,
        allow_list_response: bool = False,
        surface_error_status: bool = False,
    ) -> Any:
        return await runtime_manager_request(
            method,
            path,
            json_payload=json_payload,
            timeout_override_seconds=timeout_override_seconds,
            retry_safe=retry_safe,
            allow_list_response=allow_list_response,
            surface_error_status=surface_error_status,
            classify_session_stale=True,
        )

    async def _runtime_provider_start_session(
        self,
        workspace_id: str,
        leased_by_user_id: str,
        session_id: str,
        existing_provider_session_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_runtime_manager()

        workspace_env, workspace_env_visibility, workspace_mounts = await asyncio.gather(
            userspace_service.get_workspace_runtime_environment(workspace_id),
            userspace_service.get_workspace_runtime_environment_visibility(workspace_id),
            userspace_service.resolve_workspace_mounts_for_runtime(workspace_id),
        )
        workspace_env = self._finalize_workspace_env(workspace_id, session_id, workspace_env)
        workspace_env_visibility = self._strip_runtime_bridge_reserved_env(workspace_env_visibility)
        bridge_token = self.build_runtime_bridge_token(workspace_id, session_id)
        payload: dict[str, Any] = {
            "workspace_id": workspace_id,
            "leased_by_user_id": leased_by_user_id,
            "workspace_env": workspace_env,
            "workspace_env_visibility": workspace_env_visibility,
            "workspace_mounts": workspace_mounts,
            "bridge_credential_mode": "worker_file",
            # The manager->worker handoff is private and this field is excluded
            # from wire serialization/logging by the runtime manager models.
            "bridge_token_file_initial_token": bridge_token,
        }
        if existing_provider_session_id:
            payload["provider_session_id"] = existing_provider_session_id

        response = await self._runtime_manager_request(
            "POST",
            "/sessions/start",
            json_payload=payload,
            retry_safe=False,
        )
        await self._cache_runtime_mount_spec_signature(
            str(response.get("provider_session_id") or existing_provider_session_id or ""),
            workspace_mounts,
        )
        return response

    async def _runtime_provider_stop_session(
        self,
        provider_session_id: str | None,
    ) -> None:
        if not provider_session_id:
            return
        self._require_runtime_manager()
        try:
            response = await self._runtime_manager_request(
                "POST",
                f"/sessions/{provider_session_id}/stop",
                retry_safe=False,
            )
        finally:
            await self._drop_provider_status_cache(provider_session_id)
        # A manager timeout returns 200 with last_error set and removes its registry entry,
        # so only an explicit stopped state without a stop marker proves the worker stopped.
        if not isinstance(response, dict) or response.get("state") != "stopped" or self._resolve_provider_last_error(response):
            raise HTTPException(status_code=502, detail=_PROVIDER_STOP_UNCONFIRMED_DETAIL)

    async def _runtime_provider_get_status(
        self,
        provider_session_id: str | None,
        *,
        max_age_seconds: float | None = None,
        allow_stale_on_error: bool = False,
    ) -> dict[str, Any] | None:
        if not provider_session_id:
            return None
        if max_age_seconds is not None:
            cached = await self._get_cached_provider_status(
                provider_session_id,
                max_age_seconds=max_age_seconds,
            )
            if cached is not None:
                return cached
        self._require_runtime_manager()
        try:
            response = await self._runtime_manager_request(
                "GET",
                f"/sessions/{provider_session_id}",
            )
            await self._cache_provider_status(provider_session_id, response)
            return response
        except HTTPException as exc:
            if isinstance(exc, RuntimeSessionStale):
                return None
            if allow_stale_on_error:
                cached = await self._get_cached_provider_status(
                    provider_session_id,
                    max_age_seconds=_RUNTIME_PROVIDER_STATUS_STALE_FALLBACK_SECONDS,
                )
                if cached is not None:
                    return cached
            raise

    async def _runtime_provider_restart_devserver(
        self,
        provider_session_id: str | None,
        workspace_env: dict[str, str] | None = None,
        workspace_env_visibility: dict[str, bool] | None = None,
        workspace_mounts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if not provider_session_id:
            return None
        self._require_runtime_manager()
        json_payload: dict[str, Any] | None = None
        if workspace_env is not None or workspace_env_visibility is not None or workspace_mounts is not None:
            json_payload = {}
            if workspace_env is not None:
                json_payload["workspace_env"] = workspace_env
            if workspace_env_visibility is not None:
                json_payload["workspace_env_visibility"] = workspace_env_visibility
            if workspace_mounts is not None:
                json_payload["workspace_mounts"] = workspace_mounts
        return await self._runtime_manager_request(
            "POST",
            f"/sessions/{provider_session_id}/restart",
            json_payload=json_payload,
            retry_safe=False,
        )

    async def _runtime_provider_restart_app(self, provider_session_id: str, request_id: str) -> dict[str, Any]:
        self._require_runtime_manager()
        return await self._runtime_manager_request(
            "POST",
            f"/sessions/{provider_session_id}/app/restart",
            json_payload={"request_id": request_id},
            retry_safe=False,
            surface_error_status=True,
        )

    async def _runtime_provider_refresh_bridge_credential(
        self, provider_session_id: str, *, token: str, expected_session_id: str, expected_revision: int, request_id: str
    ) -> dict[str, Any]:
        self._require_runtime_manager()
        return await self._runtime_manager_request(
            "POST",
            f"/sessions/{provider_session_id}/bridge-credential/refresh",
            json_payload={
                "token": token,
                "expected_session_id": expected_session_id,
                "expected_revision": expected_revision,
                "request_id": request_id,
            },
            retry_safe=False,
            surface_error_status=True,
        )

    async def _runtime_provider_refresh_mounts(
        self,
        provider_session_id: str | None,
        workspace_mounts: list[dict[str, Any]],
        *,
        replace: bool = False,
    ) -> dict[str, Any] | None:
        if not provider_session_id:
            return None
        self._require_runtime_manager()
        payload: dict[str, Any] = {"workspace_mounts": workspace_mounts}
        if replace:
            payload["replace"] = True
        return await self._runtime_manager_request(
            "POST",
            f"/sessions/{provider_session_id}/mounts/refresh",
            json_payload=payload,
        )

    async def _runtime_provider_get_pty_ws_url(
        self,
        provider_session_id: str | None,
    ) -> str:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        response = await self._runtime_manager_request(
            "GET",
            f"/sessions/{provider_session_id}/pty/ws-url",
        )
        ws_url = str(response.get("ws_url") or "").strip()
        if not ws_url.startswith("ws://") and not ws_url.startswith("wss://"):
            raise HTTPException(status_code=502, detail="Runtime PTY upstream unavailable")
        return ws_url

    async def _runtime_provider_read_file(
        self,
        provider_session_id: str | None,
        file_path: str,
        *,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        path = f"/sessions/{provider_session_id}/fs/{quote(file_path, safe='/@._-~')}"
        if file_authority is None:
            return await self._runtime_manager_request("GET", path)
        return await self._scoped_manager_request("GET", f"{path}?{urlencode({'file_authority': file_authority})}")

    async def read_active_workspace_file_internal(
        self,
        workspace_id: str,
        file_path: str,
    ) -> dict[str, Any] | None:
        """Read from a live worker without creating or refreshing a session."""
        authority = current_file_authority(workspace_id)
        if authority is not None:
            await self._require_pinned_file_authority(authority)
            if authority.is_saved:
                return None
            return await self._runtime_provider_read_file(
                authority.provider_session_id,
                file_path,
                file_authority=authority.worker_session_id,
            )
        active = await self._get_active_session_row(workspace_id)
        if active is None:
            return None
        session = self._to_runtime_session(active)
        # Deliberately propagate provider errors: an active runtime is authoritative,
        # so a stale durable-tree fallback would hide live worker writes.
        return await self._runtime_provider_read_file(session.provider_session_id, file_path)

    async def write_active_workspace_file_internal(
        self,
        workspace_id: str,
        file_path: str,
        content: str,
        *,
        expected_content_hash: str | None,
        require_content_hash: bool,
        artifact_metadata: dict[str, Any] | None,
        authority: FileAuthority | None = None,
    ) -> dict[str, Any] | None:
        if authority is None:
            authority = current_file_authority(workspace_id)
        if authority is not None:
            # A pinned saved authority means the durable tree is the target; None is that fallback.
            if authority.is_saved:
                await self._require_pinned_file_authority(authority)
                return None
            await self._require_pinned_file_authority(authority)
            return await self._runtime_provider_write_file(
                authority.provider_session_id,
                file_path,
                content,
                expected_content_hash=expected_content_hash,
                require_content_hash=require_content_hash,
                artifact_metadata=artifact_metadata,
                file_authority=authority.worker_session_id,
            )
        active = await self._get_active_session_row(workspace_id)
        if active is None:
            return None
        session = self._to_runtime_session(active)
        return await self._runtime_provider_write_file(
            session.provider_session_id,
            file_path,
            content,
            expected_content_hash=expected_content_hash,
            require_content_hash=require_content_hash,
            artifact_metadata=artifact_metadata,
        )

    async def delete_active_workspace_file_internal(
        self,
        workspace_id: str,
        file_path: str,
        *,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        authority: FileAuthority | None = None,
    ) -> bool:
        if authority is None:
            authority = current_file_authority(workspace_id)
        if authority is not None:
            await self._require_pinned_file_authority(authority)
            if authority.is_saved:
                return False
            await self._runtime_provider_delete_file(
                authority.provider_session_id,
                file_path,
                expected_content_hash=expected_content_hash,
                require_content_hash=require_content_hash,
                file_authority=authority.worker_session_id,
            )
            return True
        active = await self._get_active_session_row(workspace_id)
        if active is None:
            return False
        session = self._to_runtime_session(active)
        await self._runtime_provider_delete_file(
            session.provider_session_id,
            file_path,
            expected_content_hash=expected_content_hash,
            require_content_hash=require_content_hash,
        )
        return True

    async def move_active_workspace_file_internal(
        self,
        workspace_id: str,
        old_path: str,
        new_path: str,
        *,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        authority: FileAuthority | None = None,
    ) -> bool:
        if authority is None:
            authority = current_file_authority(workspace_id)
        if authority is None:
            if require_content_hash:
                raise HTTPException(status_code=409, detail="Active runtime move authority is unavailable")
            active = await self._get_active_session_row(workspace_id)
            if active is None:
                return False
            session = self._to_runtime_session(active)
            self._require_runtime_manager()
            await self._runtime_manager_request(
                "POST",
                f"/sessions/{session.provider_session_id}/fs/move",
                json_payload={"old_path": old_path, "new_path": new_path},
                retry_safe=False,
            )
            return True
        if authority.is_saved:
            await self._require_pinned_file_authority(authority)
            return False
        await self._require_pinned_file_authority(authority)
        self._require_runtime_manager()
        payload: dict[str, Any] = {"old_path": old_path, "new_path": new_path}
        if require_content_hash:
            payload["expected_content_hash"] = expected_content_hash
            payload["require_content_hash"] = True
        await self._scoped_manager_request(
            "POST",
            f"/sessions/{authority.provider_session_id}/fs/move?{self._file_authority_query(authority)}",
            json_payload=payload,
            retry_safe=False,
        )
        return True

    @staticmethod
    def _file_authority_query(authority: FileAuthority) -> str:
        return urlencode({"file_authority": authority.worker_session_id})

    async def _runtime_provider_write_file(
        self,
        provider_session_id: str | None,
        file_path: str,
        content: str,
        *,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        artifact_metadata: dict[str, Any] | None = None,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        query = f"?{urlencode({'file_authority': file_authority})}" if file_authority is not None else ""
        sender = self._scoped_manager_request if file_authority is not None else self._runtime_manager_request
        return await sender(
            "PUT",
            f"/sessions/{provider_session_id}/fs/{quote(file_path, safe='/@._-~')}{query}",
            json_payload={
                "content": content,
                "expected_content_hash": expected_content_hash,
                "require_content_hash": require_content_hash,
                "artifact_metadata": artifact_metadata,
            },
            retry_safe=False,
        )

    async def _runtime_provider_delete_file(
        self,
        provider_session_id: str | None,
        file_path: str,
        *,
        expected_content_hash: str | None = None,
        require_content_hash: bool = False,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        json_payload = {"expected_content_hash": expected_content_hash, "require_content_hash": require_content_hash}
        path = f"/sessions/{provider_session_id}/fs/{quote(file_path, safe='/@._-~')}"
        if file_authority is None:
            return await self._runtime_manager_request("DELETE", path, json_payload=json_payload, retry_safe=False)
        return await self._scoped_manager_request(
            "DELETE",
            f"{path}?{urlencode({'file_authority': file_authority})}",
            json_payload=json_payload,
            retry_safe=False,
        )

    async def _runtime_provider_post(
        self,
        provider_session_id: str | None,
        suffix: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        return await self._runtime_manager_request(
            "POST",
            f"/sessions/{provider_session_id}/{suffix}",
            json_payload=payload,
        )

    async def _runtime_provider_capture_screenshot(
        self,
        provider_session_id: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._runtime_provider_post(provider_session_id, "screenshot", payload)

    async def _runtime_provider_content_probe(
        self,
        provider_session_id: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._runtime_provider_post(provider_session_id, "content-probe", payload)

    async def _runtime_provider_external_browse(
        self,
        provider_session_id: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._runtime_provider_post(provider_session_id, "external-browse", payload)

    async def _runtime_provider_mcp_tool_call(
        self,
        provider_session_id: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._runtime_provider_post(provider_session_id, "mcp/tools/call", payload)

    async def _runtime_provider_mcp_tool_list(
        self,
        provider_session_id: str | None,
    ) -> dict[str, Any]:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        return await self._runtime_manager_request(
            "GET",
            f"/sessions/{provider_session_id}/mcp/tools",
        )

    async def _runtime_provider_exec_command(
        self,
        provider_session_id: str | None,
        command: str,
        timeout_seconds: int,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        if not provider_session_id:
            raise HTTPException(status_code=404, detail="Runtime session unavailable")
        self._require_runtime_manager()
        payload: dict[str, Any] = {
            "command": command,
            "timeout_seconds": timeout_seconds,
        }
        if cwd:
            payload["cwd"] = cwd
        return await self._runtime_manager_request(
            "POST",
            f"/sessions/{provider_session_id}/exec",
            json_payload=payload,
            timeout_override_seconds=float(timeout_seconds + 30),
            retry_safe=False,
        )

    # -- Workspace-level runtime manager requests (not session-scoped) --

    async def _runtime_workspace_file_list(
        self,
        workspace_id: str,
        *,
        include_dirs: bool = False,
        workspace_mounts: list[dict[str, Any]] | None = None,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        self._require_runtime_manager()
        payload: dict[str, Any] = {"include_dirs": include_dirs}
        if workspace_mounts is not None:
            payload["workspace_mounts"] = workspace_mounts
        query = f"?{urlencode({'file_authority': file_authority})}" if file_authority is not None else ""
        sender = self._scoped_manager_request if file_authority is not None else self._runtime_manager_request
        return await sender(
            "POST",
            f"/workspaces/{workspace_id}/files{query}",
            json_payload=payload,
        )

    async def _runtime_workspace_git_command(
        self,
        workspace_id: str,
        *,
        args: list[str],
        env: dict[str, str] | None = None,
        file_authority: str | None = None,
    ) -> dict[str, Any]:
        self._require_runtime_manager()
        payload: dict[str, Any] = {"args": args}
        if env is not None:
            payload["env"] = env
        query = f"?{urlencode({'file_authority': file_authority})}" if file_authority is not None else ""
        sender = self._scoped_manager_request if file_authority is not None else self._runtime_manager_request
        return await sender(
            "POST",
            f"/workspaces/{workspace_id}/git{query}",
            json_payload=payload,
            retry_safe=file_authority is None,
        )

    async def _runtime_workspace_scm_status(
        self,
        workspace_id: str,
    ) -> dict[str, Any]:
        self._require_runtime_manager()
        return await self._runtime_manager_request(
            "GET",
            f"/workspaces/{workspace_id}/scm-status",
        )

    async def _ensure_session_row(
        self,
        workspace_id: str,
        leased_by_user_id: str,
        *,
        auto_start: bool = False,
    ) -> UserSpaceRuntimeSession:
        """Serialize every runtime-start admission against legacy source GC."""
        from ragtime.userspace.object_storage.legacy_migration import workspace_gc_fence

        if current_file_authority(workspace_id) is not None:
            # The outer scope holds the non-reentrant lifecycle lock; a start here would deadlock.
            raise HTTPException(status_code=409, detail="Runtime start is unavailable during a file operation; retry shortly")
        # Lock order is fixed: lifecycle file lock first, then the in-process GC fence.
        async with workspace_lifecycle_lock(workspace_id, data_root=self._file_authority_root()):
            async with workspace_gc_fence(workspace_id):
                return await self._ensure_session_row_unfenced(workspace_id, leased_by_user_id, auto_start=auto_start)

    @staticmethod
    def _file_authority_root() -> Path:
        return Path(settings.index_data_path)

    @asynccontextmanager
    async def workspace_file_authority(
        self,
        workspace_id: str,
        *,
        manager_required: bool = False,
    ) -> AsyncIterator[FileAuthority]:
        """Hold the lifecycle lock and yield the pinned live or saved file authority.

        Never starts a runtime.  A live pin requires the manager capability,
        a running row, and an immutable worker identity from a fresh status read.
        """
        nested = current_file_authority(workspace_id)
        if nested is not None:
            # Same-workspace nested work reuses the outer pin; it must not re-acquire the lock.
            if manager_required and nested.is_saved:
                self._require_runtime_manager()
                require_manager_capability(await self._runtime_manager_request("GET", "/health"))
            yield nested
            return
        async with workspace_lifecycle_lock(workspace_id, data_root=self._file_authority_root()):
            authority = await self._capture_file_authority(workspace_id, manager_required=manager_required)
            with pinned_file_authority(authority):
                yield authority

    async def _capture_file_authority(self, workspace_id: str, *, manager_required: bool) -> FileAuthority:
        active = await self._get_active_session_row(workspace_id)
        if active is None:
            latest = await self._get_latest_session_row(workspace_id)
            if latest is not None and self._to_runtime_session(latest).state in {"starting", "stopping"}:
                raise HTTPException(status_code=409, detail="Runtime session is changing state; retry shortly")
            if latest is not None and self._to_runtime_session(latest).state == "stopped":
                # Only a clean stop or the exact successful-invalidation reason proves the tree is settled.
                last_error = getattr(latest, "lastError", None)
                if last_error and last_error != _INVALIDATED_RUNTIME_STATE_REASON:
                    raise HTTPException(status_code=409, detail=file_authority_changed_detail())
            if manager_required:
                self._require_runtime_manager()
                require_manager_capability(await self._runtime_manager_request("GET", "/health"))
            return saved_file_authority(workspace_id)
        session = self._to_runtime_session(active)
        if session.runtime_provider != self._runtime_provider_name() or not session.provider_session_id:
            raise HTTPException(status_code=409, detail="Runtime session provider is unsupported for file authority")
        self._require_runtime_manager()
        require_manager_capability(await self._runtime_manager_request("GET", "/health"))
        status = await self._runtime_provider_get_status(session.provider_session_id)
        if status is None:
            raise RuntimeSessionStale("manager")
        return live_file_authority(
            workspace_id,
            row_id=session.id,
            provider_session_id=session.provider_session_id,
            row_state=session.state,
            status=status,
        )

    async def _manager_file_authority_query(self, workspace_id: str) -> str | None:
        """Return the pinned worker for a scoped manager call, or None for legacy unguarded calls."""
        pinned = current_file_authority(workspace_id)
        if pinned is None:
            return None
        await self._require_pinned_file_authority(pinned)
        if pinned.is_saved:
            self._require_runtime_manager()
            require_manager_capability(await self._runtime_manager_request("GET", "/health"))
        return pinned.worker_session_id

    @staticmethod
    def _upstream_conflict_code(surfaced_detail: Any) -> str | None:
        """Read only the trusted manager's JSON ``{"detail": {"code": ...}}`` body, never free text."""
        if not isinstance(surfaced_detail, str):
            return None
        try:
            body = json.loads(surfaced_detail)
        except ValueError:
            return None
        detail = body.get("detail") if isinstance(body, dict) else None
        code = detail.get("code") if isinstance(detail, dict) else None
        return code if isinstance(code, str) else None

    async def _scoped_manager_request(
        self,
        method: str,
        path: str,
        *,
        json_payload: dict[str, Any] | None = None,
        retry_safe: bool = True,
    ) -> Any:
        """Send a pinned request and preserve known upstream conflict codes."""
        try:
            return await self._runtime_manager_request(
                method,
                path,
                json_payload=json_payload,
                retry_safe=retry_safe,
                surface_error_status=True,
            )
        except RuntimeSessionStale:
            raise
        except HTTPException as exc:
            if exc.status_code == 409:
                code = self._upstream_conflict_code(exc.detail)
                if code == FILE_AUTHORITY_CHANGED_CODE:
                    raise HTTPException(status_code=409, detail=file_authority_changed_detail()) from exc
                if code == "content_hash_conflict":
                    raise HTTPException(status_code=409, detail={"code": code, "message": "Workspace file content has changed."}) from exc
                raise HTTPException(status_code=409, detail="Runtime file conflict; retry against the current tree") from exc
            if 400 <= exc.status_code < 500:
                raise HTTPException(status_code=502, detail="Runtime manager request failed") from exc
            raise

    async def _require_pinned_file_authority(self, authority: FileAuthority) -> Any | None:
        """Re-verify the captured row identity before each scoped mutation."""
        active = await self._get_active_session_row(authority.workspace_id)
        if authority.is_saved:
            if active is not None:
                raise HTTPException(status_code=409, detail="Runtime session became active; retry shortly")
            return None
        if active is None or str(getattr(active, "id", "")) != authority.row_id:
            raise RuntimeSessionStale("manager")
        if getattr(active, "providerSessionId", None) != authority.provider_session_id:
            raise RuntimeSessionStale("manager")
        return active

    async def _ensure_session_row_unfenced(
        self,
        workspace_id: str,
        leased_by_user_id: str,
        *,
        auto_start: bool = False,
    ) -> UserSpaceRuntimeSession:
        db = await get_db()
        model = self._runtime_session_model(db)
        current = await self._get_active_session_row(workspace_id)
        if current:
            session = self._to_runtime_session(current)
            target_provider_name = self._runtime_provider_name()
            provider_status: dict[str, Any] | None = None
            if session.state in {"starting", "running"} and session.runtime_provider == target_provider_name:
                provider_status = await self._runtime_provider_get_status(
                    session.provider_session_id,
                    max_age_seconds=_RUNTIME_PROVIDER_STATUS_CACHE_TTL_SECONDS,
                    allow_stale_on_error=True,
                )
                if provider_status is not None:
                    if auto_start and self._provider_status_needs_start(provider_status):
                        logger.info(
                            "Runtime provider session for workspace %s is active but devserver is not running; relaunching on start",
                            workspace_id,
                        )
                    else:
                        delta = self._merge_provider_status(session, provider_status)
                        if delta:
                            delta["lastHeartbeatAt"] = utc_now()
                            current = await self._runtime_session_update_row(
                                model,
                                session.id,
                                delta,
                            )
                            refreshed = self._to_runtime_session(current)
                            await self._cache_preview_upstream_session(refreshed)
                            return refreshed
                        await self._cache_preview_upstream_session(session)
                        return session

                if provider_status is None:
                    logger.warning(
                        "Runtime provider session missing for workspace %s; recreating transparently",
                        workspace_id,
                    )

            provider_data = await self._runtime_provider_start_session(
                workspace_id,
                session.leased_by_user_id or leased_by_user_id,
                session.id,
                existing_provider_session_id=(session.provider_session_id if session.runtime_provider == target_provider_name else None),
            )
            delta = self._merge_provider_status(session, provider_data)
            delta.update(
                {
                    "state": delta.get("state", str(provider_data.get("state") or "running")),
                    "runtimeProvider": self._runtime_provider_name(),
                    "providerSessionId": str(provider_data.get("provider_session_id") or session.provider_session_id or ""),
                    "lastHeartbeatAt": utc_now(),
                }
            )
            current = await self._runtime_session_update_row(
                model,
                session.id,
                delta,
            )
            refreshed = self._to_runtime_session(current)
            await self._cache_provider_status(
                refreshed.provider_session_id or "",
                provider_data,
            )
            await self._cache_preview_upstream_session(refreshed)
            return refreshed

        if not auto_start:
            latest = await self._get_latest_session_row(workspace_id)
            if latest:
                latest_session = self._to_runtime_session(latest)
                if latest_session.state in {"stopped", "stopping", "error"}:
                    raise HTTPException(
                        status_code=409,
                        detail=("Runtime session is stopped. Start it from the workspace runtime controls."),
                    )
                raise HTTPException(
                    status_code=503,
                    detail="Runtime session is unavailable",
                )
            logger.info(
                "Runtime session missing for workspace %s; creating new session",
                workspace_id,
            )

        now = utc_now()
        session_id = str(uuid4())
        provider_data = await self._runtime_provider_start_session(
            workspace_id,
            leased_by_user_id,
            session_id,
        )
        try:
            row = await self._runtime_session_create_row(
                model,
                {
                    "id": session_id,
                    "workspaceId": workspace_id,
                    "leasedByUserId": leased_by_user_id,
                    "state": str(provider_data.get("state") or "running"),
                    "runtimeProvider": self._runtime_provider_name(),
                    "providerSessionId": str(provider_data.get("provider_session_id") or f"runtime-{workspace_id[:8]}-{uuid4().hex[:8]}"),
                    "previewInternalUrl": str(provider_data.get("preview_internal_url") or _RUNTIME_PREVIEW_DEFAULT_BASE),
                    "launchFramework": str(provider_data.get("launch_framework") or "") or None,
                    "launchCommand": str(provider_data.get("launch_command") or "") or None,
                    "launchCwd": str(provider_data.get("launch_cwd") or "") or None,
                    "launchPort": self._optional_int(provider_data.get("launch_port")),
                    "createdAt": now,
                    "updatedAt": now,
                    "lastHeartbeatAt": now,
                    "idleExpiresAt": now + timedelta(hours=4),
                    "ttlExpiresAt": now + timedelta(hours=24),
                    "lastError": provider_data.get("last_error"),
                },
            )
        except ForeignKeyViolationError as exc:
            logger.info(
                "Runtime session create race: workspace %s no longer exists",
                workspace_id,
            )
            raise HTTPException(status_code=404, detail="Workspace not found") from exc
        session = self._to_runtime_session(row)
        await self._cache_provider_status(session.provider_session_id or "", provider_data)
        await self._cache_preview_upstream_session(session)
        return session

    async def ensure_workspace_preview_session(
        self,
        workspace_id: str,
        user_id: str,
        *,
        auto_start: bool = False,
    ) -> UserSpaceRuntimeSession:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        session = await self._ensure_session_row(workspace_id, user_id, auto_start=auto_start)
        await self._cache_preview_upstream_session(session)
        return session

    async def ensure_shared_preview_session(
        self,
        workspace_id: str,
    ) -> UserSpaceRuntimeSession:
        db = await get_db()
        workspace = await db.workspace.find_unique(where={"id": workspace_id})
        if not workspace:
            raise HTTPException(status_code=404, detail="Workspace not found")
        owner_user_id = str(getattr(workspace, "ownerUserId", "") or "")
        if not owner_user_id:
            raise HTTPException(status_code=500, detail="Workspace owner unavailable")
        session = await self._ensure_session_row(
            workspace_id,
            owner_user_id,
            auto_start=True,
        )
        await self._cache_preview_upstream_session(session)
        return session

    async def list_workspace_files_internal(
        self,
        workspace_id: str,
        *,
        include_dirs: bool = False,
    ) -> list[UserSpaceFileInfo]:
        mount_specs = await userspace_service.resolve_workspace_mounts_for_runtime(workspace_id)
        payload = await self._runtime_workspace_file_list(
            workspace_id,
            include_dirs=include_dirs,
            workspace_mounts=mount_specs,
            file_authority=await self._manager_file_authority_query(workspace_id),
        )
        files = payload.get("files") or []
        result: list[UserSpaceFileInfo] = []
        for item in files:
            if not isinstance(item, dict):
                continue
            result.append(
                UserSpaceFileInfo(
                    path=str(item.get("path", "") or ""),
                    size_bytes=int(item.get("size_bytes", 0) or 0),
                    updated_at=self._parse_datetime(item.get("updated_at")),
                    entry_type=cast(Any, str(item.get("entry_type", "file") or "file")),
                )
            )
        return result

    async def run_workspace_git_command_internal(
        self,
        workspace_id: str,
        *,
        args: list[str],
        env: dict[str, str] | None = None,
    ) -> tuple[int, bytes, bytes]:
        payload = await self._runtime_workspace_git_command(
            workspace_id,
            args=args,
            env=env,
            file_authority=await self._manager_file_authority_query(workspace_id),
        )
        try:
            raw_rc = payload.get("returncode")
            returncode = int(raw_rc) if raw_rc is not None else 1
        except Exception:
            returncode = 1
        stdout_bytes = base64.b64decode(str(payload.get("stdout_b64", "") or ""))
        stderr_bytes = base64.b64decode(str(payload.get("stderr_b64", "") or ""))
        return returncode, stdout_bytes, stderr_bytes

    async def get_workspace_scm_status_internal(
        self,
        workspace_id: str,
    ) -> dict[str, Any]:
        return await self._runtime_workspace_scm_status(workspace_id)

    @staticmethod
    def _parse_datetime(value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        text = str(value or "").strip()
        if not text:
            return datetime.now(timezone.utc)
        try:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return datetime.now(timezone.utc)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed

    async def issue_workspace_preview_launch(
        self,
        workspace_id: str,
        user_id: str,
        *,
        control_plane_origin: str,
        path: str = "/",
        parent_origin: str | None = None,
        auto_start: bool = False,
    ) -> UserSpacePreviewLaunchResponse:
        session = await self.ensure_workspace_preview_session(
            workspace_id,
            user_id,
            auto_start=auto_start,
        )
        await self._ensure_workspace_preview_bridge_ready(session)
        return await self._build_workspace_preview_launch_response(
            workspace_id=workspace_id,
            subject_user_id=user_id,
            control_plane_origin=control_plane_origin,
            path=self._sanitize_preview_path(path),
            parent_origin=parent_origin,
            mode="workspace",
        )

    async def issue_shared_preview_launch(
        self,
        workspace_id: str,
        *,
        control_plane_origin: str,
        path: str = "/",
        parent_origin: str | None = None,
        share_token: str | None = None,
        owner_username: str | None = None,
        share_slug: str | None = None,
        subject_user_id: str | None = None,
        share_access_mode: str | None = None,
    ) -> UserSpacePreviewLaunchResponse:
        await self.ensure_shared_preview_session(workspace_id)
        mode = "share_token" if share_token else "share_slug"
        return await self._build_workspace_preview_launch_response(
            workspace_id=workspace_id,
            subject_user_id=subject_user_id,
            control_plane_origin=control_plane_origin,
            path=self._sanitize_preview_path(path),
            parent_origin=parent_origin,
            mode=mode,
            share_token=share_token,
            owner_username=owner_username,
            share_slug=share_slug,
            share_access_mode=share_access_mode,
        )

    async def build_workspace_preview_upstream_url(
        self,
        workspace_id: str,
        user_id: str,
        path: str,
        query: str | None = None,
    ) -> str:
        base_url = await self._get_cached_preview_upstream_base_url(workspace_id)
        if not base_url:
            session = await self.ensure_workspace_preview_session(workspace_id, user_id)
            base_url = self._resolve_preview_base_url(session)
        normalized_path = quote((path or "").lstrip("/"), safe="/@._-~")
        upstream = f"{base_url}/{normalized_path}" if normalized_path else f"{base_url}/"
        if query:
            upstream = f"{upstream}?{query}"
        return upstream

    async def build_workspace_pty_upstream_ws_url(
        self,
        workspace_id: str,
        user_id: str,
    ) -> str:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        await self._refresh_runtime_mounts_if_specs_changed(session)
        return await self._runtime_provider_get_pty_ws_url(session.provider_session_id)

    async def build_shared_preview_upstream_url(
        self,
        workspace_id: str,
        path: str,
        query: str | None = None,
    ) -> str:
        base_url = await self._get_cached_preview_upstream_base_url(workspace_id)
        if not base_url:
            session = await self.ensure_shared_preview_session(workspace_id)
            base_url = self._resolve_preview_base_url(session)
        normalized_path = quote((path or "").lstrip("/"), safe="/@._-~")
        upstream = f"{base_url}/{normalized_path}" if normalized_path else f"{base_url}/"
        if query:
            upstream = f"{upstream}?{query}"
        return upstream

    async def build_service_preview_upstream_url(
        self,
        workspace_id: str,
        path: str,
        query: str | None = None,
    ) -> str:
        base_url = await self._get_cached_preview_upstream_base_url(workspace_id)
        if not base_url:
            workspace_lock = await self._get_workspace_service_start_lock(workspace_id)
            async with workspace_lock:
                base_url = await self._get_cached_preview_upstream_base_url(workspace_id)
                if not base_url:
                    session = await self.ensure_service_preview_session(workspace_id)
                    await self._cache_preview_upstream_session(session)
                    base_url = self._resolve_preview_base_url(session)
        normalized_path = quote((path or "").lstrip("/"), safe="/@._-~")
        upstream = f"{base_url}/{normalized_path}" if normalized_path else f"{base_url}/"
        if query:
            upstream = f"{upstream}?{query}"
        return upstream

    async def _audit(
        self,
        workspace_id: str,
        event_type: str,
        *,
        user_id: str | None,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        db = await get_db()
        model = self._runtime_audit_model(db)
        enriched_payload = await userspace_service.enrich_runtime_audit_payload_with_user_fingerprint(
            workspace_id,
            user_id,
            payload,
        )
        normalized_payload = json.loads(json.dumps(enriched_payload, default=str))
        payload_json = prisma_fields.Json(normalized_payload)

        def _build_shapes() -> list[dict[str, Any]]:
            shapes: list[dict[str, Any]] = [
                {
                    "workspaceId": workspace_id,
                    "userId": user_id,
                    "sessionId": session_id,
                    "eventType": event_type,
                    "eventPayload": payload_json,
                },
                {
                    "workspace_id": workspace_id,
                    "user_id": user_id,
                    "session_id": session_id,
                    "event_type": event_type,
                    "event_payload": payload_json,
                },
            ]
            if user_id:
                shapes.append(
                    {
                        "workspace": {"connect": {"id": workspace_id}},
                        "user": {"connect": {"id": user_id}},
                        "sessionId": session_id,
                        "eventType": event_type,
                        "eventPayload": payload_json,
                    }
                )
            return shapes

        try:
            shapes = _build_shapes()
            # Fast path: use cached shape index if we already know which works.
            if self._audit_shape_index is not None:
                idx = self._audit_shape_index
                if idx < len(shapes):
                    try:
                        await model.create(data=shapes[idx])
                        return
                    except Exception:
                        # Cached shape no longer valid; fall through to probe.
                        self._audit_shape_index = None

            for idx, data in enumerate(shapes):
                try:
                    await model.create(data=data)
                    self._audit_shape_index = idx
                    return
                except Exception:
                    continue
            raise RuntimeError("all runtime audit insert shapes failed")
        except Exception as exc:
            logger.debug("Runtime audit insert failed: %s", exc)

    async def get_runtime_session(
        self,
        workspace_id: str,
        user_id: str,
    ) -> UserSpaceRuntimeSessionResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        active = await self._get_active_session_row(workspace_id)
        return UserSpaceRuntimeSessionResponse(
            workspace_id=workspace_id,
            session=self._to_runtime_session(active) if active else None,
        )

    async def start_runtime_session(
        self,
        workspace_id: str,
        user_id: str,
    ) -> UserSpaceRuntimeActionResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")

        session = await self._ensure_session_row(
            workspace_id,
            user_id,
            auto_start=True,
        )
        provider_status = await self._runtime_provider_get_status(
            session.provider_session_id,
            max_age_seconds=_RUNTIME_PROVIDER_STATUS_CACHE_TTL_SECONDS,
            allow_stale_on_error=True,
        )
        await self._invalidate_workspace_runtime_caches(
            workspace_id,
            invalidate_preview_host=True,
        )
        await self._cache_preview_upstream_session(session)
        await self._audit(
            workspace_id,
            "session_start",
            user_id=user_id,
            session_id=session.id,
            payload={"provider_session_id": session.provider_session_id},
        )

        operation_id = None
        operation_phase = None
        operation_started_at = None
        operation_updated_at = None
        if provider_status:
            operation_id = provider_status.get("runtime_operation_id")
            operation_phase = provider_status.get("runtime_operation_phase")
            operation_started_at = provider_status.get("runtime_operation_started_at")
            operation_updated_at = provider_status.get("runtime_operation_updated_at")

        return UserSpaceRuntimeActionResponse(
            workspace_id=workspace_id,
            session_id=session.id,
            state=session.state,
            success=True,
            runtime_operation_id=operation_id,
            runtime_operation_phase=operation_phase,
            runtime_operation_started_at=operation_started_at,
            runtime_operation_updated_at=operation_updated_at,
        )

    async def stop_runtime_session(
        self,
        workspace_id: str,
        user_id: str,
    ) -> UserSpaceRuntimeActionResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        if current_file_authority(workspace_id) is not None:
            raise HTTPException(status_code=409, detail=file_authority_changed_detail())
        async with workspace_lifecycle_lock(workspace_id, data_root=self._file_authority_root()):
            return await self._stop_runtime_session_locked(workspace_id, user_id)

    async def _stop_runtime_session_locked(self, workspace_id: str, user_id: str) -> UserSpaceRuntimeActionResponse:
        active = await self._get_active_session_row(workspace_id)
        if not active:
            raise HTTPException(status_code=404, detail="No active runtime session")

        active_session = self._to_runtime_session(active)
        provider_stop_error: str | None = None
        try:
            await self._runtime_provider_stop_session(active_session.provider_session_id)
        except HTTPException as exc:
            provider_stop_error = str(exc.detail)
            logger.warning(
                "Runtime provider stop failed for workspace %s: %s",
                workspace_id,
                provider_stop_error,
            )

        db = await get_db()
        model = self._runtime_session_model(db)
        row = await self._runtime_session_update_row(
            model,
            active_session.id,
            {
                "state": "stopped",
                "lastHeartbeatAt": utc_now(),
                "lastError": provider_stop_error,
            },
        )
        session = self._to_runtime_session(row)
        await self._invalidate_workspace_runtime_caches(
            workspace_id,
            invalidate_preview_host=True,
        )
        await self._audit(
            workspace_id,
            "session_stop",
            user_id=user_id,
            session_id=session.id,
        )
        return UserSpaceRuntimeActionResponse(
            workspace_id=workspace_id,
            session_id=session.id,
            state=session.state,
            success=True,
        )

    async def _get_devserver_status_authorized(
        self,
        workspace_id: str,
        user_id: str,
        *,
        allow_recovery: bool = True,
    ) -> UserSpaceRuntimeStatusResponse:
        live_data_warning = userspace_service.get_live_data_execution_warning(workspace_id)
        active = await self._get_active_session_row(workspace_id)
        if not active:
            response = UserSpaceRuntimeStatusResponse(
                workspace_id=workspace_id,
                session_state="stopped",
                session_id=None,
                devserver_running=False,
                devserver_port=_RUNTIME_DEVSERVER_PORT,
                runtime_capabilities=None,
                runtime_has_cap_sys_admin=None,
                preview_url=self._build_preview_origin(workspace_id),
                live_data_warning=live_data_warning,
                bridge_status=UserSpaceRuntimeBridgeStatus(
                    state="not_running",
                    detail="Runtime session is not active",
                ),
            )
            if not allow_recovery:
                response.observation = UserSpaceRuntimeObservation(
                    state="not_applicable",
                    devserver_running=False,
                )
            return response

        session = self._to_runtime_session(active)
        if not allow_recovery:
            return await self._get_nonrecovering_devserver_status(
                workspace_id,
                session,
                live_data_warning,
            )

        provider_status_fetch_failed = False
        try:
            provider_status = await self._runtime_provider_get_status(
                session.provider_session_id,
                max_age_seconds=_RUNTIME_PROVIDER_STATUS_CACHE_TTL_SECONDS,
                allow_stale_on_error=True,
            )
        except HTTPException:
            provider_status = None
            provider_status_fetch_failed = True

        if (
            provider_status is None
            and not provider_status_fetch_failed
            and session.runtime_provider == self._runtime_provider_name()
            and session.state in {"starting", "running"}
        ):
            # Re-read the DB row to guard against a concurrent stop_runtime_session
            # that set the state to "stopped" after our initial read.
            fresh_row = await self._get_active_session_row(workspace_id)
            if not fresh_row:
                return UserSpaceRuntimeStatusResponse(
                    workspace_id=workspace_id,
                    session_state="stopped",
                    session_id=session.id,
                    devserver_running=False,
                    devserver_port=_RUNTIME_DEVSERVER_PORT,
                    runtime_capabilities=None,
                    runtime_has_cap_sys_admin=None,
                    preview_url=self._build_preview_origin(workspace_id),
                    live_data_warning=live_data_warning,
                    bridge_status=UserSpaceRuntimeBridgeStatus(
                        state="not_running",
                        current_session_id=session.id,
                        detail="Runtime session is not active",
                    ),
                )
            logger.warning(
                "Runtime provider status missing for workspace %s; auto-recovering session",
                workspace_id,
            )
            provider_status = await self._runtime_provider_start_session(
                workspace_id,
                session.leased_by_user_id or user_id,
                session.id,
                existing_provider_session_id=session.provider_session_id,
            )

        state_for_response = session.state
        launch_framework = session.launch_framework
        launch_command = session.launch_command
        launch_cwd = session.launch_cwd
        launch_port = session.launch_port
        last_error = session.last_error

        if provider_status:
            delta = self._merge_provider_status(session, provider_status)
            # Apply merged values for local use in this method
            state_for_response = cast(
                RuntimeSessionState,
                delta.get("state", session.state),
            )
            launch_framework = delta.get("launchFramework", session.launch_framework)
            launch_command = delta.get("launchCommand", session.launch_command)
            launch_cwd = delta.get("launchCwd", session.launch_cwd)
            launch_port = delta.get("launchPort", session.launch_port)
            last_error = delta.get("lastError", session.last_error)

            if delta:
                # Guard against a concurrent stop overwrite: only persist if the
                # session is still active in DB.
                fresh_check = await self._get_active_session_row(workspace_id)
                if fresh_check and getattr(fresh_check, "id", None) == session.id:
                    delta["lastHeartbeatAt"] = utc_now()
                    db = await get_db()
                    model = self._runtime_session_model(db)
                    updated = await self._runtime_session_update_row(
                        model,
                        session.id,
                        delta,
                    )
                    session = self._to_runtime_session(updated)

        base_url = self._resolve_preview_base_url(session)

        if provider_status and "devserver_running" in provider_status:
            devserver_running = bool(provider_status.get("devserver_running"))
        else:
            devserver_running = state_for_response in {
                "starting",
                "running",
            } and await self._probe_preview_base_url_cached(workspace_id, base_url)

        devserver_port = launch_port or _RUNTIME_DEVSERVER_PORT
        runtime_capabilities: dict[str, Any] | None = None
        runtime_has_cap_sys_admin: bool | None = None
        runtime_operation_id: str | None = None
        runtime_operation_phase: RuntimeOperationPhase | None = None
        runtime_operation_started_at: Any | None = None
        runtime_operation_updated_at: Any | None = None
        allowed_runtime_phases = {
            "queued",
            "provisioning",
            "bootstrapping",
            "deps_install",
            "launching",
            "probing",
            "ready",
            "failed",
            "stopped",
        }
        if provider_status:
            raw_runtime_capabilities = provider_status.get("runtime_capabilities")
            if isinstance(raw_runtime_capabilities, dict):
                runtime_capabilities = raw_runtime_capabilities
                cap_value = raw_runtime_capabilities.get("has_cap_sys_admin")
                if isinstance(cap_value, bool):
                    runtime_has_cap_sys_admin = cap_value
            runtime_operation_id = str(provider_status.get("runtime_operation_id") or "").strip() or None
            phase_value = str(provider_status.get("runtime_operation_phase") or "").strip() or None
            if phase_value in allowed_runtime_phases:
                runtime_operation_phase = cast(RuntimeOperationPhase, phase_value)
            else:
                runtime_operation_phase = None
            runtime_operation_started_at = provider_status.get("runtime_operation_started_at")
            runtime_operation_updated_at = provider_status.get("runtime_operation_updated_at")

        bridge_status = await self._get_runtime_bridge_status_for_session(session, provider_status)

        return UserSpaceRuntimeStatusResponse(
            workspace_id=workspace_id,
            session_state=state_for_response,
            session_id=session.id,
            devserver_running=devserver_running,
            devserver_port=devserver_port,
            launch_framework=launch_framework,
            launch_command=launch_command,
            launch_cwd=launch_cwd,
            runtime_capabilities=runtime_capabilities,
            runtime_has_cap_sys_admin=runtime_has_cap_sys_admin,
            preview_url=self._build_preview_origin(workspace_id),
            last_error=last_error,
            live_data_warning=live_data_warning,
            bridge_status=bridge_status,
            runtime_operation_id=runtime_operation_id,
            runtime_operation_phase=runtime_operation_phase,
            runtime_operation_started_at=runtime_operation_started_at,
            runtime_operation_updated_at=runtime_operation_updated_at,
        )

    async def _get_nonrecovering_devserver_status(
        self,
        workspace_id: str,
        session: UserSpaceRuntimeSession,
        live_data_warning: str | None,
    ) -> UserSpaceRuntimeStatusResponse:
        provider_status: dict[str, Any] | None
        observation: UserSpaceRuntimeObservation
        try:
            provider_status = await self._runtime_provider_get_status(
                session.provider_session_id,
                max_age_seconds=0,
                allow_stale_on_error=False,
            )
        except Exception as exc:
            provider_status = None
            logger.warning(
                "Runtime provider status unavailable for workspace %s (%s)",
                workspace_id,
                type(exc).__name__,
            )
            observation = UserSpaceRuntimeObservation(
                state="unavailable",
                warning="Runtime provider status is unavailable; recorded runtime state is not current evidence.",
            )
        else:
            if provider_status is None:
                observation = UserSpaceRuntimeObservation(
                    state="not_found",
                    warning="Runtime provider session was not found; recorded running state is not current evidence.",
                )
            elif not isinstance(provider_status, dict) or not provider_status:
                provider_status = None
                observation = UserSpaceRuntimeObservation(
                    state="unavailable",
                    warning="Runtime provider status is unavailable; recorded runtime state is not current evidence.",
                )
            else:
                observed_liveness = provider_status.get("devserver_running")
                observation = UserSpaceRuntimeObservation(
                    state="observed",
                    observed_at=utc_now(),
                    provider_updated_at=self._parse_runtime_bridge_datetime(provider_status.get("updated_at")),
                    devserver_running=observed_liveness if isinstance(observed_liveness, bool) else None,
                    warning=(
                        "Runtime provider did not report devserver liveness; recorded running state is not current evidence."
                        if not isinstance(observed_liveness, bool)
                        else None
                    ),
                )

        runtime_capabilities: dict[str, Any] | None = None
        runtime_has_cap_sys_admin: bool | None = None
        runtime_operation_id: str | None = None
        runtime_operation_phase: RuntimeOperationPhase | None = None
        runtime_operation_started_at: Any | None = None
        runtime_operation_updated_at: Any | None = None
        state_for_response = session.state
        launch_framework = session.launch_framework
        launch_command = session.launch_command
        launch_cwd = session.launch_cwd
        launch_port = session.launch_port
        last_error = session.last_error
        if provider_status:
            delta = self._merge_provider_status(session, provider_status)
            state_for_response = cast(RuntimeSessionState, delta.get("state", session.state))
            launch_framework = delta.get("launchFramework", session.launch_framework)
            launch_command = delta.get("launchCommand", session.launch_command)
            launch_cwd = delta.get("launchCwd", session.launch_cwd)
            launch_port = delta.get("launchPort", session.launch_port)
            last_error = delta.get("lastError", session.last_error)
            raw_runtime_capabilities = provider_status.get("runtime_capabilities")
            if isinstance(raw_runtime_capabilities, dict):
                runtime_capabilities = raw_runtime_capabilities
                cap_value = raw_runtime_capabilities.get("has_cap_sys_admin")
                if isinstance(cap_value, bool):
                    runtime_has_cap_sys_admin = cap_value
            runtime_operation_id = str(provider_status.get("runtime_operation_id") or "").strip() or None
            phase_value = str(provider_status.get("runtime_operation_phase") or "").strip() or None
            allowed_runtime_phases = {
                "queued",
                "provisioning",
                "bootstrapping",
                "deps_install",
                "launching",
                "probing",
                "ready",
                "failed",
                "stopped",
            }
            if phase_value in allowed_runtime_phases:
                runtime_operation_phase = cast(RuntimeOperationPhase, phase_value)
            runtime_operation_started_at = self._parse_runtime_bridge_datetime(
                provider_status.get("runtime_operation_started_at"),
            )
            runtime_operation_updated_at = self._parse_runtime_bridge_datetime(
                provider_status.get("runtime_operation_updated_at"),
            )

        bridge_session = session.model_copy(update={"state": state_for_response})
        bridge_status = await self._get_runtime_bridge_status_for_session(bridge_session, provider_status)
        return UserSpaceRuntimeStatusResponse(
            workspace_id=workspace_id,
            session_state=state_for_response,
            session_id=session.id,
            devserver_running=observation.devserver_running is True,
            devserver_port=launch_port or _RUNTIME_DEVSERVER_PORT,
            launch_framework=launch_framework,
            launch_command=launch_command,
            launch_cwd=launch_cwd,
            runtime_capabilities=runtime_capabilities,
            runtime_has_cap_sys_admin=runtime_has_cap_sys_admin,
            preview_url=self._build_preview_origin(workspace_id),
            last_error=last_error,
            live_data_warning=live_data_warning,
            bridge_status=bridge_status,
            runtime_operation_id=runtime_operation_id,
            runtime_operation_phase=runtime_operation_phase,
            runtime_operation_started_at=runtime_operation_started_at,
            runtime_operation_updated_at=runtime_operation_updated_at,
            observation=observation,
            recorded_last_heartbeat_at=session.last_heartbeat_at,
            recorded_idle_expires_at=session.idle_expires_at,
            recorded_ttl_expires_at=session.ttl_expires_at,
        )

    async def get_devserver_status(
        self,
        workspace_id: str,
        user_id: str,
        *,
        allow_recovery: bool = True,
    ) -> UserSpaceRuntimeStatusResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        return await self._get_devserver_status_authorized(
            workspace_id,
            user_id,
            allow_recovery=allow_recovery,
        )

    async def get_workspace_tab_state(
        self,
        workspace_id: str,
        user_id: str,
        *,
        selected_conversation_id: str | None = None,
        include_selected_conversation: bool = True,
        is_admin: bool = False,
    ) -> UserSpaceWorkspaceTabStateResponse:
        await userspace_service.enforce_workspace_role(
            workspace_id,
            user_id,
            "viewer",
            is_admin=is_admin,
        )
        runtime_status, chat_state = await asyncio.gather(
            self._get_devserver_status_authorized(workspace_id, user_id),
            build_workspace_chat_state(
                workspace_id=workspace_id,
                user_id=user_id,
                is_admin=is_admin,
                selected_conversation_id=selected_conversation_id,
                include_selected_conversation=include_selected_conversation,
            ),
        )
        return UserSpaceWorkspaceTabStateResponse(
            workspace_id=workspace_id,
            runtime_status=runtime_status,
            chat_state=chat_state,
        )

    async def restart_devserver(
        self,
        workspace_id: str,
        user_id: str,
    ) -> UserSpaceRuntimeActionResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        if current_file_authority(workspace_id) is not None:
            # The lifecycle lock is non-reentrant; a pinned scope must not stop or restart its runtime.
            raise HTTPException(status_code=409, detail=file_authority_changed_detail())

        # Hold the lifecycle lock only for the stop; start_runtime_session takes it itself.
        async with workspace_lifecycle_lock(workspace_id, data_root=self._file_authority_root()):
            active = await self._get_active_session_row(workspace_id)
            if active:
                active_session = self._to_runtime_session(active)
                provider_stop_error: str | None = None
                try:
                    await self._runtime_provider_stop_session(active_session.provider_session_id)
                except HTTPException as exc:
                    provider_stop_error = str(exc.detail)
                    logger.warning(
                        "Runtime provider stop failed during devserver restart for workspace %s: %s",
                        workspace_id,
                        provider_stop_error,
                    )

                db = await get_db()
                model = self._runtime_session_model(db)
                await self._runtime_session_update_row(
                    model,
                    active_session.id,
                    {
                        "state": "stopped",
                        "lastHeartbeatAt": utc_now(),
                        "lastError": provider_stop_error,
                    },
                )
                await self._invalidate_workspace_runtime_caches(
                    workspace_id,
                    invalidate_preview_host=True,
                )

        start = await self.start_runtime_session(workspace_id, user_id)
        await self._audit(
            workspace_id,
            "devserver_restart",
            user_id=user_id,
            session_id=start.session_id,
        )
        return UserSpaceRuntimeActionResponse(
            workspace_id=start.workspace_id,
            session_id=start.session_id,
            state=start.state,
            success=True,
            runtime_operation_id=start.runtime_operation_id,
            runtime_operation_phase=start.runtime_operation_phase,
            runtime_operation_started_at=start.runtime_operation_started_at,
            runtime_operation_updated_at=start.runtime_operation_updated_at,
        )

    async def refresh_runtime_env_vars(self, workspace_id: str) -> None:
        """Hot-apply workspace environment variable changes to a running session.

        Reads the current env vars from DB, then restarts the devserver with
        the updated environment.  No-op if no active runtime session exists.
        """
        active = await self._get_active_session_row(workspace_id)
        if not active:
            return
        session = self._to_runtime_session(active)
        if session.state not in {"running", "starting"}:
            return
        session = await self._ensure_session_row(
            workspace_id,
            session.leased_by_user_id,
            auto_start=False,
        )
        workspace_env, workspace_env_visibility = await asyncio.gather(
            userspace_service.get_workspace_runtime_environment(workspace_id),
            userspace_service.get_workspace_runtime_environment_visibility(workspace_id),
        )
        workspace_env = self._finalize_workspace_env(workspace_id, session.id, workspace_env)
        workspace_env_visibility = self._strip_runtime_bridge_reserved_env(workspace_env_visibility)
        await self._runtime_provider_restart_devserver(
            session.provider_session_id,
            workspace_env=workspace_env,
            workspace_env_visibility=workspace_env_visibility,
        )
        await self._refresh_bridge_after_env_refresh(session)

    async def _refresh_bridge_after_env_refresh(self, session: UserSpaceRuntimeSession) -> None:
        """Reobserve after an app env refresh without guessing legacy delivery."""
        provider_status = await self._runtime_provider_get_status(
            session.provider_session_id,
            max_age_seconds=0,
            allow_stale_on_error=False,
        )
        status = await self._get_runtime_bridge_status_for_session(
            session,
            provider_status,
            include_last_success=False,
        )
        if status.state == "unavailable":
            raise HTTPException(status_code=503, detail="Runtime bridge provider status is unavailable; retry shortly")
        if status.state in {"missing", "invalid", "session_mismatch"}:
            raise HTTPException(
                status_code=409,
                detail="Runtime bridge metadata cannot be refreshed; perform a full runtime-session restart",
            )
        if self._workspace_preview_bridge_status_needs_recovery(status):
            await self._refresh_file_bridge_credential(session, status)

    async def refresh_runtime_env_vars_for_all_active_workspaces(self) -> None:
        """Best-effort env-var refresh for all active runtime sessions."""
        db = await get_db()
        model = self._runtime_session_model(db)
        rows = await model.find_many(
            where={"state": {"in": ["starting", "running"]}},
            order={"updatedAt": "desc"},
        )
        workspace_ids: set[str] = set()
        for row in rows:
            workspace_id = str(getattr(row, "workspaceId", "") or "").strip()
            if workspace_id:
                workspace_ids.add(workspace_id)

        for workspace_id in workspace_ids:
            try:
                await self.refresh_runtime_env_vars(workspace_id)
            except Exception as exc:
                logger.warning(
                    "Failed to refresh runtime env vars for workspace %s: %s",
                    workspace_id,
                    exc,
                )

    async def list_active_runtime_workspace_targets(self) -> list[tuple[str, str]]:
        """Return active runtime workspace ids with names, sorted for stable batch order."""
        db = await get_db()
        model = self._runtime_session_model(db)
        rows = await model.find_many(
            where={"state": {"in": ["starting", "running"]}},
            order={"updatedAt": "asc"},
        )
        workspace_ids: list[str] = []
        seen_workspace_ids: set[str] = set()
        for row in rows:
            workspace_id = str(getattr(row, "workspaceId", "") or "").strip()
            if not workspace_id or workspace_id in seen_workspace_ids:
                continue
            seen_workspace_ids.add(workspace_id)
            workspace_ids.append(workspace_id)

        if not workspace_ids:
            return []

        workspace_rows = await db.workspace.find_many(
            where={"id": {"in": workspace_ids}},
            order={"name": "asc"},
        )
        names_by_id = {str(getattr(row, "id", "") or "").strip(): str(getattr(row, "name", "") or "").strip() for row in workspace_rows}
        return [(workspace_id, names_by_id.get(workspace_id) or workspace_id) for workspace_id in workspace_ids]

    async def has_active_workspace_session(self, workspace_id: str) -> bool:
        """Whether a starting or running worker is authoritative for files."""
        return await self._get_active_session_row(workspace_id) is not None

    async def has_active_or_stopping_workspace_session(self, workspace_id: str) -> bool:
        """Whether legacy storage source cleanup must defer for a workspace."""
        db = await get_db()
        model = self._runtime_session_model(db)
        rows = await model.find_many(
            where={"workspaceId": workspace_id, "state": {"in": ["starting", "running", "stopping"]}},
        )
        if not rows:
            return False

        now = utc_now()
        provider_name = self._runtime_provider_name()
        active = False
        for row in rows:
            runtime_provider = str(getattr(row, "runtimeProvider", "") or "").strip()
            provider_session_id = str(getattr(row, "providerSessionId", "") or "").strip()
            timestamps = [
                value
                for value in (
                    getattr(row, "updatedAt", None),
                    getattr(row, "lastHeartbeatAt", None),
                )
                if isinstance(value, datetime)
            ]
            if len(timestamps) != 2:
                active = True
            elif (now - max(coerce_utc_datetime(value) for value in timestamps)).total_seconds() < _RUNTIME_GC_SESSION_LIVENESS_GRACE_SECONDS:
                active = True

            if runtime_provider != provider_name or not provider_session_id:
                active = True
                continue
            try:
                provider_status = await asyncio.wait_for(
                    self._runtime_provider_get_status(
                        provider_session_id,
                        max_age_seconds=0,
                        allow_stale_on_error=False,
                    ),
                    timeout=_RUNTIME_GC_SESSION_STATUS_TIMEOUT_SECONDS,
                )
            except Exception:
                active = True
                continue
            if provider_status is not None:
                active = True
        return active

    async def restart_runtime_env_vars_and_wait(
        self,
        workspace_id: str,
        *,
        timeout_seconds: float,
        progress_callback: Callable[[RuntimeOperationPhase | None], None] | None = None,
    ) -> None:
        active = await self._get_active_session_row(workspace_id)
        if active is None:
            raise HTTPException(
                status_code=404,
                detail="Runtime session is no longer active",
            )

        session = self._to_runtime_session(active)
        if session.state not in {"running", "starting"} or not session.provider_session_id:
            raise HTTPException(
                status_code=404,
                detail="Runtime session is no longer active",
            )

        provider_session_id = session.provider_session_id
        await self.refresh_runtime_env_vars(workspace_id)

        deadline = _time.monotonic() + timeout_seconds
        allowed_runtime_phases = {
            "queued",
            "provisioning",
            "bootstrapping",
            "deps_install",
            "launching",
            "probing",
            "ready",
            "failed",
            "stopped",
        }

        while True:
            provider_status = await self._runtime_provider_get_status(
                provider_session_id,
                max_age_seconds=0,
            )
            if provider_status is None:
                raise HTTPException(
                    status_code=404,
                    detail="Runtime session is no longer active",
                )

            phase_value = str(provider_status.get("runtime_operation_phase") or "").strip()
            runtime_operation_phase: RuntimeOperationPhase | None = None
            if phase_value in allowed_runtime_phases:
                runtime_operation_phase = cast(RuntimeOperationPhase, phase_value)

            if progress_callback is not None:
                progress_callback(runtime_operation_phase)

            state = str(provider_status.get("state") or "").strip() or "running"
            last_error = str(provider_status.get("last_error") or "").strip() or None
            devserver_running = bool(provider_status.get("devserver_running"))

            if state == "running" and (runtime_operation_phase in {None, "ready"} or devserver_running):
                return

            if state in {"error", "stopped"} or runtime_operation_phase == "failed":
                raise HTTPException(
                    status_code=502,
                    detail=(last_error or f"Runtime entered {runtime_operation_phase or state} during restart"),
                )

            if _time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=504,
                    detail=(f"Timed out waiting for runtime restart after {int(timeout_seconds)} seconds"),
                )

            await asyncio.sleep(1.0)

    async def _persist_runtime_mount_refresh_result(
        self,
        active_session: UserSpaceRuntimeSession,
        provider_status: dict[str, Any] | None,
    ) -> tuple[
        RuntimeSessionState,
        str | None,
        RuntimeOperationPhase | None,
        datetime | None,
        datetime | None,
    ]:
        if provider_status:
            delta = self._merge_provider_status(active_session, provider_status)
            delta.update(
                {
                    "state": delta.get(
                        "state",
                        str(provider_status.get("state") or active_session.state),
                    ),
                    "lastHeartbeatAt": utc_now(),
                    "lastError": None,
                }
            )
            db = await get_db()
            model = self._runtime_session_model(db)
            await self._runtime_session_update_row(
                model,
                active_session.id,
                delta,
            )
            return (
                cast(
                    RuntimeSessionState,
                    provider_status.get("state") or active_session.state,
                ),
                cast(str | None, provider_status.get("runtime_operation_id")),
                cast(
                    RuntimeOperationPhase | None,
                    provider_status.get("runtime_operation_phase"),
                ),
                cast(
                    datetime | None,
                    provider_status.get("runtime_operation_started_at"),
                ),
                cast(
                    datetime | None,
                    provider_status.get("runtime_operation_updated_at"),
                ),
            )

        return active_session.state, None, None, None, None

    async def refresh_workspace_mount_after_sync(
        self,
        workspace_id: str,
        mount_id: str,
    ) -> str | None:
        active = await self._get_active_session_row(workspace_id)
        if not active:
            return None

        active_session = self._to_runtime_session(active)
        if active_session.state not in {"running", "starting"}:
            return None

        resolved_mounts = await userspace_service.resolve_workspace_mounts_for_runtime(
            workspace_id,
            mount_ids=[mount_id],
        )
        if not resolved_mounts:
            logger.debug(
                "Skipping automatic runtime mount refresh for %s/%s because no runtime mount spec was resolved",
                workspace_id,
                mount_id,
            )
            return None

        try:
            provider_status = await self._runtime_provider_refresh_mounts(
                active_session.provider_session_id,
                resolved_mounts,
            )
            await self._persist_runtime_mount_refresh_result(
                active_session,
                provider_status,
            )
            await self.bump_workspace_generation(workspace_id, "mount_refresh")
            if provider_status is None:
                return "Sync completed, but the active runtime did not report a mount refresh result."
            return None
        except HTTPException as exc:
            detail = str(exc.detail).strip() or "runtime mount refresh failed"
            if self._is_runtime_manager_not_found(exc):
                await self._mark_provider_session_missing(active_session, detail)
                logger.info(
                    "Active runtime provider session disappeared for %s during automatic mount refresh; marked session %s stopped",
                    workspace_id,
                    active_session.id,
                )
                return "Sync completed, but the previous runtime session is no longer active. Start the runtime again to use the refreshed mount."
        except Exception as exc:
            detail = str(exc).strip() or "runtime mount refresh failed"

        logger.warning(
            "Automatic runtime mount refresh failed for %s/%s: %s",
            workspace_id,
            mount_id,
            detail,
        )
        return f"Sync completed, but the active runtime was not refreshed automatically: {detail[:240]}"

    async def refresh_workspace_mount(
        self,
        workspace_id: str,
        user_id: str,
        mount_id: str,
    ) -> UserSpaceRuntimeActionResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")

        active = await self._get_active_session_row(workspace_id)
        if not active:
            raise HTTPException(status_code=409, detail="No active runtime session")

        active_session = self._to_runtime_session(active)
        if active_session.state not in {"running", "starting"}:
            raise HTTPException(status_code=409, detail="Runtime session is not active")

        workspace_mounts = await userspace_service.list_workspace_mounts(
            workspace_id,
            user_id,
        )
        mount = next((item for item in workspace_mounts if item.id == mount_id), None)
        if not mount:
            raise HTTPException(status_code=404, detail="Mount not found")
        if mount.source_type != "ssh":
            raise HTTPException(
                status_code=400,
                detail="Runtime mount refresh is only supported for SFTP-backed mounts",
            )
        if mount.sync_status != "synced":
            raise HTTPException(
                status_code=409,
                detail="Sync the SFTP mount before refreshing the runtime sandbox",
            )

        resolved_mounts = await userspace_service.resolve_workspace_mounts_for_runtime(
            workspace_id,
            mount_ids=[mount_id],
        )
        if not resolved_mounts:
            raise HTTPException(
                status_code=400,
                detail="Mount is not available for runtime refresh",
            )

        provider_status = await self._runtime_provider_refresh_mounts(
            active_session.provider_session_id,
            resolved_mounts,
        )
        (
            state,
            operation_id,
            operation_phase,
            operation_started_at,
            operation_updated_at,
        ) = await self._persist_runtime_mount_refresh_result(
            active_session,
            provider_status,
        )

        await self._audit(
            workspace_id,
            "mount_refresh",
            user_id=user_id,
            session_id=active_session.id,
            payload={"mount_id": mount_id},
        )
        return UserSpaceRuntimeActionResponse(
            workspace_id=workspace_id,
            session_id=active_session.id,
            state=state,
            success=True,
            runtime_operation_id=operation_id,
            runtime_operation_phase=operation_phase,
            runtime_operation_started_at=operation_started_at,
            runtime_operation_updated_at=operation_updated_at,
        )

    async def issue_capability_token(
        self,
        workspace_id: str,
        user_id: str,
        capabilities: list[str],
        session_id: str | None = None,
        ttl_seconds: int = _RUNTIME_CAPABILITY_TTL_SECONDS,
    ) -> UserSpaceCapabilityTokenResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        token_response = self._build_capability_token_response(
            workspace_id,
            user_id,
            capabilities,
            session_id=session_id,
            ttl_seconds=ttl_seconds,
        )
        await self._audit(
            workspace_id,
            "capability_token_issue",
            user_id=user_id,
            session_id=session_id,
            payload={"capabilities": token_response.capabilities},
        )
        return token_response

    def verify_capability_token(
        self,
        token: str,
        workspace_id: str,
        capability: str,
    ) -> dict[str, Any]:
        try:
            claims = jwt.decode(
                token,
                settings.encryption_key,
                algorithms=[settings.jwt_algorithm],
            )
        except JWTError as exc:
            detail = "Invalid workspace authorization token. Refresh the page to reauthorize."
            if exc.__class__.__name__ == "ExpiredSignatureError":
                detail = "Your workspace authorization has expired. Refresh the page to reauthorize."
            raise HTTPException(
                status_code=401,
                detail=detail,
            ) from exc

        if str(claims.get("workspace_id") or "") != workspace_id:
            raise HTTPException(status_code=403, detail="Capability token scope mismatch")

        capabilities = set(claims.get("capabilities") or [])
        if capability not in capabilities:
            raise HTTPException(status_code=403, detail="Capability not granted")

        return claims

    async def _load_file_content(
        self,
        workspace_id: str,
        normalized_path: str,
        user_id: str,
    ) -> str:
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        payload = await self._runtime_provider_read_file(
            session.provider_session_id,
            normalized_path,
        )
        return str(payload.get("content", ""))

    async def _load_collab_disk_content(
        self,
        workspace_id: str,
        normalized_path: str,
        user_id: str,
    ) -> tuple[str, bool, bool]:
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        payload = await self._runtime_provider_read_file(
            session.provider_session_id,
            normalized_path,
        )
        return (
            str(payload.get("content", "")),
            bool(payload.get("exists", False)),
            bool(payload.get("is_utf8_text", False)),
        )

    async def _persist_file_content(
        self,
        workspace_id: str,
        normalized_path: str,
        content: str,
        user_id: str,
    ) -> None:
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        await self._runtime_provider_write_file(
            session.provider_session_id,
            normalized_path,
            content,
        )
        await userspace_service.clear_workspace_changed_file_acknowledgements_for_paths_for_all_users(
            workspace_id,
            [normalized_path],
        )
        await userspace_service.touch_workspace(workspace_id)
        try:
            await workspace_code_index_service.mark_dirty(workspace_id, normalized_path, "upsert")
        except Exception:
            logger.debug(
                "Failed to mark workspace code index dirty for runtime write workspace=%s path=%s",
                workspace_id,
                normalized_path,
                exc_info=True,
            )

    async def _resync_collab_state_from_disk(
        self,
        workspace_id: str,
        normalized_path: str,
        user_id: str,
        *,
        exclude_client: WebSocket | None = None,
    ) -> _CollabDocState | None:
        key = (workspace_id, normalized_path)
        async with self._collab_lock:
            state = self._collab_docs.get(key)
            observed_version = state.version if state is not None else None
            persist_in_flight = state is not None and state.pending_persists > 0
        if state is None:
            return None
        if persist_in_flight:
            return state

        disk_content, exists, is_utf8_text = await self._load_collab_disk_content(
            workspace_id,
            normalized_path,
            user_id,
        )
        if not exists or not is_utf8_text:
            return state
        message: dict[str, Any] | None = None
        recipients: list[WebSocket] = []
        async with self._collab_lock:
            state = self._collab_docs.get(key)
            if state is None:
                return None
            # Collab writes during the disk read make the read ambiguous; only adopt a quiescent external change.
            if state.version == observed_version and state.pending_persists == 0 and disk_content != state.disk_content and disk_content != state.content:
                state.content = disk_content
                state.disk_content = disk_content
                state.version += 1
                message = {
                    "type": "update",
                    "workspace_id": workspace_id,
                    "file_path": normalized_path,
                    "version": state.version,
                    "content": disk_content,
                }
                recipients = [client for client in state.clients if client is not exclude_client]

        if message and recipients:
            payload = json.dumps(message)

            async def _send(client: WebSocket) -> None:
                try:
                    await client.send_text(payload)
                except Exception:
                    pass

            await asyncio.gather(*(_send(client) for client in recipients))

        return state

    async def runtime_fs_read(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
    ) -> UserSpaceFileResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        payload = await self._runtime_provider_read_file(
            session.provider_session_id,
            normalized_path,
        )
        return UserSpaceFileResponse(
            path=normalized_path,
            content=str(payload.get("content", "")),
            artifact_type=None,
            live_data_connections=None,
            live_data_checks=None,
            updated_at=utc_now(),
        )

    async def runtime_fs_write(
        self,
        workspace_id: str,
        file_path: str,
        content: str,
        user_id: str,
    ) -> UserSpaceFileResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        await self._persist_file_content(
            workspace_id,
            normalized_path,
            content,
            user_id,
        )
        await self._audit(
            workspace_id,
            "runtime_fs_write",
            user_id=user_id,
            payload={"file_path": normalized_path},
        )
        return UserSpaceFileResponse(
            path=normalized_path,
            content=content,
            artifact_type=None,
            live_data_connections=None,
            live_data_checks=None,
            updated_at=utc_now(),
        )

    async def runtime_fs_delete(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
    ) -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        await self._runtime_provider_delete_file(session.provider_session_id, normalized_path)
        await userspace_service.touch_workspace(workspace_id)
        try:
            await workspace_code_index_service.mark_dirty(workspace_id, normalized_path, "delete")
        except Exception:
            logger.debug(
                "Failed to mark workspace code index dirty for runtime delete workspace=%s path=%s",
                workspace_id,
                normalized_path,
                exc_info=True,
            )
        await self._audit(
            workspace_id,
            "runtime_fs_delete",
            user_id=user_id,
            payload={"file_path": normalized_path},
        )
        return {"success": True}

    async def get_collab_snapshot(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
    ) -> UserSpaceCollabSnapshotResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        can_edit = True
        try:
            await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        except HTTPException:
            can_edit = False

        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        key = (workspace_id, normalized_path)

        state = await self._resync_collab_state_from_disk(
            workspace_id,
            normalized_path,
            user_id,
        )
        if state is None:
            content = await self._load_file_content(
                workspace_id,
                normalized_path,
                user_id,
            )
            async with self._collab_lock:
                state = self._collab_docs.get(key)
                if state is None:
                    state = _CollabDocState(
                        workspace_id=workspace_id,
                        file_path=normalized_path,
                        content=content,
                        disk_content=content,
                        version=1,
                    )
                    self._collab_docs[key] = state

        return UserSpaceCollabSnapshotResponse(
            workspace_id=workspace_id,
            file_path=normalized_path,
            version=state.version,
            content=state.content,
            read_only=not can_edit,
        )

    async def register_collab_client(
        self,
        workspace_id: str,
        file_path: str,
        websocket: WebSocket,
        user_id: str,
        *,
        skip_disk_resync: bool = False,
    ) -> UserSpaceCollabSnapshotResponse:
        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        key = (workspace_id, normalized_path)
        state = None
        if not skip_disk_resync:
            state = await self._resync_collab_state_from_disk(
                workspace_id,
                normalized_path,
                user_id,
                exclude_client=websocket,
            )
        else:
            async with self._collab_lock:
                state = self._collab_docs.get(key)
        if state is None:
            content = await self._load_file_content(
                workspace_id,
                normalized_path,
                user_id,
            )
            async with self._collab_lock:
                state = self._collab_docs.get(key)
                if state is None:
                    state = _CollabDocState(
                        workspace_id=workspace_id,
                        file_path=normalized_path,
                        content=content,
                        disk_content=content,
                        version=1,
                    )
                    self._collab_docs[key] = state
                state.clients.add(websocket)
        else:
            async with self._collab_lock:
                state = self._collab_docs.get(key)
                if state is None:
                    raise HTTPException(status_code=409, detail="Collaboration state unavailable")
                state.clients.add(websocket)

        return UserSpaceCollabSnapshotResponse(
            workspace_id=workspace_id,
            file_path=normalized_path,
            version=state.version,
            content=state.content,
            read_only=False,
        )

    async def update_collab_presence(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        normalized_path = self._normalize_file_path(file_path)
        key = (workspace_id, normalized_path)
        async with self._collab_lock:
            presence_for_doc = self._collab_presence.setdefault(key, {})
            presence_for_doc[user_id] = {
                "user_id": user_id,
                "cursor": payload.get("cursor"),
                "selection": payload.get("selection"),
                "updated_at": utc_now().isoformat(),
            }
            return list(presence_for_doc.values())

    async def clear_collab_presence(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
    ) -> list[dict[str, Any]]:
        normalized_path = self._normalize_file_path(file_path)
        key = (workspace_id, normalized_path)
        async with self._collab_lock:
            presence_for_doc = self._collab_presence.get(key)
            if not presence_for_doc:
                return []
            presence_for_doc.pop(user_id, None)
            if not presence_for_doc:
                self._collab_presence.pop(key, None)
                return []
            return list(presence_for_doc.values())

    async def get_collab_presence(
        self,
        workspace_id: str,
        file_path: str,
    ) -> list[dict[str, Any]]:
        normalized_path = self._normalize_file_path(file_path)
        key = (workspace_id, normalized_path)
        async with self._collab_lock:
            return list(self._collab_presence.get(key, {}).values())

    async def get_workspace_collab_presence(
        self,
        workspace_id: str,
    ) -> list[dict[str, Any]]:
        """Aggregate collab presence across all open files for a workspace.

        Returns one entry per user_id, preferring the most recently updated
        entry when the same user is viewing multiple files.
        """
        async with self._collab_lock:
            aggregated: dict[str, dict[str, Any]] = {}
            for (ws_id, _file_path), presence_for_doc in self._collab_presence.items():
                if ws_id != workspace_id:
                    continue
                for user_id, entry in presence_for_doc.items():
                    existing = aggregated.get(user_id)
                    if existing is None:
                        aggregated[user_id] = dict(entry)
                        continue
                    if str(entry.get("updated_at") or "") > str(existing.get("updated_at") or ""):
                        aggregated[user_id] = dict(entry)
            return list(aggregated.values())

    async def get_collab_clients(
        self,
        workspace_id: str,
        file_path: str,
    ) -> list[WebSocket]:
        normalized_path = self._normalize_file_path(file_path)
        key = (workspace_id, normalized_path)
        async with self._collab_lock:
            state = self._collab_docs.get(key)
            if not state:
                return []
            return list(state.clients)

    async def unregister_collab_client(
        self,
        workspace_id: str,
        file_path: str,
        websocket: WebSocket,
    ) -> None:
        normalized_path = self._normalize_file_path(file_path)
        key = (workspace_id, normalized_path)
        async with self._collab_lock:
            state = self._collab_docs.get(key)
            if not state:
                return
            state.clients.discard(websocket)

    async def apply_collab_update(
        self,
        workspace_id: str,
        file_path: str,
        content: str,
        user_id: str,
        expected_version: int | None = None,
    ) -> UserSpaceCollabSnapshotResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")

        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        key = (workspace_id, normalized_path)

        async with self._collab_lock:
            state = self._collab_docs.get(key)
        if state is None:
            existing = await self._load_file_content(
                workspace_id,
                normalized_path,
                user_id,
            )
            async with self._collab_lock:
                state = self._collab_docs.get(key)
                if state is None:
                    state = _CollabDocState(
                        workspace_id=workspace_id,
                        file_path=normalized_path,
                        content=existing,
                        disk_content=existing,
                        version=1,
                    )
                    self._collab_docs[key] = state

        async with self._collab_lock:
            state = self._collab_docs.get(key)
            if state is None:
                raise HTTPException(status_code=409, detail="Collaboration state unavailable")
            if expected_version is not None and expected_version != state.version:
                raise RuntimeVersionConflictError(
                    expected_version=expected_version,
                    actual_version=state.version,
                )

            state.content = content
            state.version += 1
            state.pending_persists += 1
            version = state.version
            recipients = list(state.clients)
            persist_state = state

        try:
            await self._persist_file_content(
                workspace_id,
                normalized_path,
                content,
                user_id,
            )
        finally:
            async with self._collab_lock:
                persist_state.pending_persists -= 1
        async with self._collab_lock:
            state = self._collab_docs.get(key)
            if state and state.content == content:
                state.disk_content = content
        await self._store_collab_checkpoint(workspace_id, normalized_path, content, version)
        await self.bump_workspace_generation(workspace_id)
        await self._audit(
            workspace_id,
            "collab_update",
            user_id=user_id,
            payload={
                "file_path": normalized_path,
                "version": version,
                "size_bytes": len(content.encode("utf-8", errors="ignore")),
                "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            },
        )

        message = {
            "type": "update",
            "workspace_id": workspace_id,
            "file_path": normalized_path,
            "version": version,
            "content": content,
        }
        payload = json.dumps(message)

        async def _send(client: WebSocket) -> None:
            try:
                await client.send_text(payload)
            except Exception:
                pass

        if recipients:
            await asyncio.gather(*(_send(client) for client in recipients))

        return UserSpaceCollabSnapshotResponse(
            workspace_id=workspace_id,
            file_path=normalized_path,
            version=version,
            content=content,
            read_only=False,
        )

    async def create_collab_file(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
        content: str = "",
    ) -> UserSpaceCollabSnapshotResponse:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        await self._persist_file_content(
            workspace_id,
            normalized_path,
            content,
            user_id,
        )

        async with self._collab_lock:
            state = _CollabDocState(
                workspace_id=workspace_id,
                file_path=normalized_path,
                content=content,
                disk_content=content,
                version=1,
            )
            self._collab_docs[(workspace_id, normalized_path)] = state

        await self._store_collab_checkpoint(workspace_id, normalized_path, content, 1)
        await self._audit(
            workspace_id,
            "collab_file_create",
            user_id=user_id,
            payload={"file_path": normalized_path},
        )
        return UserSpaceCollabSnapshotResponse(
            workspace_id=workspace_id,
            file_path=normalized_path,
            version=1,
            content=content,
            read_only=False,
        )

    async def rename_collab_file(
        self,
        workspace_id: str,
        old_path: str,
        new_path: str,
        user_id: str,
    ) -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        normalized_old = self._normalize_file_path(old_path)
        normalized_new = self._normalize_file_path(new_path)
        normalized_old = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_old,
        )
        normalized_new = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_new,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        source_payload = await self._runtime_provider_read_file(
            session.provider_session_id,
            normalized_old,
        )
        source_exists = bool(source_payload.get("exists", True))
        if not source_exists:
            raise HTTPException(status_code=404, detail="File not found")

        target_payload = await self._runtime_provider_read_file(
            session.provider_session_id,
            normalized_new,
        )
        target_exists = bool(target_payload.get("exists", False))
        if target_exists:
            raise HTTPException(status_code=409, detail="Target file already exists")

        content = str(source_payload.get("content", ""))
        await self._runtime_provider_write_file(
            session.provider_session_id,
            normalized_new,
            content,
        )
        await self._runtime_provider_delete_file(
            session.provider_session_id,
            normalized_old,
        )

        async with self._collab_lock:
            old_key = (workspace_id, normalized_old)
            new_key = (workspace_id, normalized_new)
            state = self._collab_docs.pop(old_key, None)
            if state:
                state.file_path = normalized_new
                self._collab_docs[new_key] = state
            presence = self._collab_presence.pop(old_key, None)
            if presence:
                self._collab_presence[new_key] = presence

        db = await get_db()
        model = self._collab_doc_model(db)
        row = await model.find_first(where={"workspaceId": workspace_id, "filePath": normalized_old})
        if row:
            await model.update(
                where={"id": row.id},
                data={"filePath": normalized_new, "updatedAt": utc_now()},
            )

        await userspace_service.touch_workspace(workspace_id)
        try:
            await workspace_code_index_service.mark_dirty(workspace_id, normalized_old, "delete")
            await workspace_code_index_service.mark_dirty(workspace_id, normalized_new, "upsert")
        except Exception:
            logger.debug(
                "Failed to mark workspace code index dirty for collab rename workspace=%s old_path=%s new_path=%s",
                workspace_id,
                normalized_old,
                normalized_new,
                exc_info=True,
            )
        await self._audit(
            workspace_id,
            "collab_file_rename",
            user_id=user_id,
            payload={"old_path": normalized_old, "new_path": normalized_new},
        )
        return {"old_path": normalized_old, "new_path": normalized_new, "success": True}

    async def delete_collab_file(
        self,
        workspace_id: str,
        file_path: str,
        user_id: str,
    ) -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        normalized_path = self._normalize_file_path(file_path)
        normalized_path = await userspace_service.ensure_workspace_path_not_in_disabled_mount(
            workspace_id,
            normalized_path,
        )
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        source_payload = await self._runtime_provider_read_file(
            session.provider_session_id,
            normalized_path,
        )
        source_exists = bool(source_payload.get("exists", True))
        if not source_exists:
            raise HTTPException(status_code=404, detail="File not found")
        await self._runtime_provider_delete_file(
            session.provider_session_id,
            normalized_path,
        )

        async with self._collab_lock:
            key = (workspace_id, normalized_path)
            self._collab_docs.pop(key, None)
            self._collab_presence.pop(key, None)

        db = await get_db()
        model = self._collab_doc_model(db)
        await model.delete_many(where={"workspaceId": workspace_id, "filePath": normalized_path})
        await userspace_service.touch_workspace(workspace_id)
        try:
            await workspace_code_index_service.mark_dirty(workspace_id, normalized_path, "delete")
        except Exception:
            logger.debug(
                "Failed to mark workspace code index dirty for collab delete workspace=%s path=%s",
                workspace_id,
                normalized_path,
                exc_info=True,
            )
        await self._audit(
            workspace_id,
            "collab_file_delete",
            user_id=user_id,
            payload={"file_path": normalized_path},
        )
        return {"file_path": normalized_path, "success": True}

    async def capture_workspace_screenshot(
        self,
        workspace_id: str,
        user_id: str,
        path: str = "",
        width: int = 1440,
        height: int = 900,
        full_page: bool = True,
        timeout_ms: int = 25000,
        wait_for_selector: str = "body",
        capture_element: bool = False,
        clip_padding_px: int = 16,
        wait_after_load_ms: int = 1800,
        refresh_before_capture: bool = True,
    ) -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        payload: dict[str, Any] = {
            "path": str(path or ""),
            "width": int(width),
            "height": int(height),
            "full_page": bool(full_page),
            "timeout_ms": int(timeout_ms),
            "wait_for_selector": str(wait_for_selector or ""),
            "capture_element": bool(capture_element),
            "clip_padding_px": int(clip_padding_px),
            "wait_after_load_ms": int(wait_after_load_ms),
            "refresh_before_capture": bool(refresh_before_capture),
        }
        return await self._runtime_provider_capture_screenshot(
            session.provider_session_id,
            payload,
        )

    async def probe_workspace_content(
        self,
        workspace_id: str,
        user_id: str,
        path: str = "",
        timeout_ms: int = 15000,
        wait_after_load_ms: int = 2000,
        inject_mock_context: bool = False,
    ) -> dict[str, Any]:
        """Run a lightweight Playwright content probe against the preview."""
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        payload: dict[str, Any] = {
            "path": str(path or ""),
            "timeout_ms": int(timeout_ms),
            "wait_after_load_ms": int(wait_after_load_ms),
            "inject_mock_context": bool(inject_mock_context),
        }
        return await self._runtime_provider_content_probe(
            session.provider_session_id,
            payload,
        )

    async def browse_workspace_external_url(
        self,
        workspace_id: str,
        user_id: str,
        *,
        url: str,
        timeout_ms: int = 20000,
        wait_after_load_ms: int = 1500,
        extract_links: bool = True,
        max_text_chars: int = 4000,
        max_links: int = 20,
        user_agent: str = "",
    ) -> dict[str, Any]:
        """Browse an external URL through the workspace runtime session.

        Unlike the chat-level browse path, this always goes through the
        caller's active runtime session so it follows the same workspace
        sandbox lifecycle and environment anchoring as other runtime tools.
        """
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        payload: dict[str, Any] = {
            "url": str(url or ""),
            "timeout_ms": int(timeout_ms),
            "wait_after_load_ms": int(wait_after_load_ms),
            "extract_links": bool(extract_links),
            "max_text_chars": int(max_text_chars),
            "max_links": int(max_links),
            "user_agent": str(user_agent or ""),
        }
        return await self._runtime_provider_external_browse(
            session.provider_session_id,
            payload,
        )

    async def call_workspace_mcp_tool(
        self,
        workspace_id: str,
        user_id: str,
        *,
        tool_name: str,
        server_name: str = "playwright",
        arguments: dict[str, Any] | None = None,
        timeout_ms: int = 25000,
    ) -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        return await self._runtime_provider_mcp_tool_call(
            session.provider_session_id,
            {
                "server_name": str(server_name or "playwright"),
                "tool_name": str(tool_name or ""),
                "arguments": arguments or {},
                "timeout_ms": int(timeout_ms),
            },
        )

    async def get_global_mcp_tools(self) -> list[dict[str, Any]]:
        if not self._runtime_manager_enabled():
            return []
        if self._global_mcp_tools_cache and self._cache_entry_is_fresh(self._global_mcp_tools_cache_time, 300):
            return self._global_mcp_tools_cache
        if self._cache_entry_is_fresh(self._global_mcp_tools_last_attempt, 30):
            return self._global_mcp_tools_cache
        self._global_mcp_tools_last_attempt = utc_now()
        try:
            response = await self._runtime_manager_request("GET", "/mcp/tools")
            tools = response.get("tools")
            if isinstance(tools, list):
                self._global_mcp_tools_cache = [t for t in tools if isinstance(t, dict)]
                self._global_mcp_tools_cache_time = utc_now()
        except Exception:
            logger.debug("Global MCP tool discovery failed", exc_info=True)
        return self._global_mcp_tools_cache

    async def list_workspace_mcp_tools(
        self,
        workspace_id: str,
        user_id: str,
    ) -> list[dict[str, Any]]:
        """Discover runtime MCP tools for a workspace.

        Best-effort and non-forcing: it never starts a runtime session just to
        enumerate tools. When no session is active (or discovery fails) it
        returns an empty list so agent construction stays resilient.
        """
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "viewer")
        if not self._runtime_manager_enabled():
            return []
        try:
            row = await self._get_active_session_row(workspace_id)
            provider_session_id = getattr(row, "providerSessionId", None) if row else None
            if not provider_session_id:
                return []
            response = await self._runtime_provider_mcp_tool_list(provider_session_id)
        except Exception:
            logger.debug("Runtime MCP tool discovery failed for workspace %s", workspace_id, exc_info=True)
            return []
        tools = response.get("tools") if isinstance(response, dict) else None
        return [tool for tool in tools if isinstance(tool, dict)] if isinstance(tools, list) else []

    async def exec_workspace_command(
        self,
        workspace_id: str,
        user_id: str,
        command: str,
        timeout_seconds: object = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        """Execute a shell command in the workspace runtime container."""
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        current_settings = await get_app_settings()
        try:
            resolved_timeout_seconds = resolve_userspace_exec_timeout(current_settings, timeout_seconds)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        session = await self.ensure_workspace_preview_session(workspace_id, user_id)
        await self._refresh_runtime_mounts_if_specs_changed(session)
        return await self._runtime_provider_exec_command(
            session.provider_session_id,
            command,
            timeout_seconds=resolved_timeout_seconds,
            cwd=cwd,
        )

    @staticmethod
    def _restart_request_hash(reason: str) -> str:
        return hashlib.sha256(json.dumps({"reason": reason}, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _runtime_operation_payload(row: Any, runtime_status: UserSpaceRuntimeStatusResponse | None = None) -> dict[str, Any]:
        return UserSpaceRuntimeOperation(
            id=str(getattr(row, "id", "")),
            workspace_id=str(getattr(row, "workspaceId", "")),
            state=cast(Any, str(getattr(row, "state", "accepted") or "accepted")),
            operation_id=str(getattr(row, "operationId", "") or "") or None,
            error=str(getattr(row, "error", "") or "") or None,
            runtime_status=runtime_status,
        ).model_dump()

    async def request_app_restart(self, workspace_id: str, user_id: str, idempotency_key: str, reason: str = "") -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        if not 8 <= len(idempotency_key) <= 128:
            raise HTTPException(status_code=400, detail="idempotency_key must be between 8 and 128 characters")
        request_hash = self._restart_request_hash(reason)
        db = await get_db()
        async with db.tx() as tx:
            # The transaction-scoped lock serializes every idempotency and
            # throttle decision across independent control-plane processes.
            await tx.query_raw(
                "SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtextextended($1, 0))",
                f"userspace-runtime-restart:{workspace_id}",
            )
            model = self._runtime_operation_model(tx)
            existing = await model.find_first(where={"workspaceId": workspace_id, "userId": user_id, "idempotencyKey": idempotency_key})
            if existing is not None:
                if str(getattr(existing, "requestHash", "")) != request_hash:
                    raise HTTPException(status_code=409, detail="Idempotency key conflicts with a different restart request")
                return self._runtime_operation_payload(existing)
            latest = await model.find_first(where={"workspaceId": workspace_id}, order={"createdAt": "desc"})
            if latest is not None and (utc_now() - getattr(latest, "createdAt")).total_seconds() < 60:
                raise HTTPException(status_code=429, detail="Workspace restart is throttled")
            active = await self._runtime_session_model(tx).find_first(
                where={"workspaceId": workspace_id, "state": {"in": ["starting", "running"]}},
                order={"updatedAt": "desc"},
            )
            provider_session_id = str(getattr(active, "providerSessionId", "") or "")
            operation = await model.create(
                data={
                    "workspaceId": workspace_id,
                    "userId": user_id,
                    "idempotencyKey": idempotency_key,
                    "requestHash": request_hash,
                    "state": "accepted" if provider_session_id else "failed",
                    "providerSessionId": provider_session_id or None,
                    "error": None if provider_session_id else "Runtime session is not active",
                }
            )
        # Commit the intent and provider-session fence before any manager I/O.
        model = self._runtime_operation_model(db)
        if not provider_session_id:
            return self._runtime_operation_payload(operation)
        try:
            response = await self._runtime_provider_restart_app(provider_session_id, str(operation.id))
        except HTTPException as exc:
            # Intent remains durable; ambiguous mutations are never replayed.
            state = "interrupted" if exc.status_code >= 500 else "failed"
            await model.update_many(
                where={"id": operation.id, "state": "accepted", "providerSessionId": provider_session_id},
                data={"state": state, "error": "Runtime restart dispatch was not confirmed"},
            )
            operation = await model.find_unique(where={"id": operation.id})
            if exc.status_code == 409:
                raise
            return self._runtime_operation_payload(operation)
        provider_operation_id = str(response.get("runtime_operation_id") or "").strip()
        if not provider_operation_id:
            await model.update_many(
                where={"id": operation.id, "state": "accepted", "providerSessionId": provider_session_id},
                data={"state": "interrupted", "error": "Runtime restart dispatch did not return an operation identity"},
            )
        else:
            await model.update_many(
                where={"id": operation.id, "state": "accepted", "providerSessionId": provider_session_id},
                data={"state": "running", "operationId": provider_operation_id, "error": None},
            )
        operation = await model.find_unique(where={"id": operation.id})
        return self._runtime_operation_payload(operation)

    async def get_app_runtime_operation(self, workspace_id: str, user_id: str, operation_id: str) -> dict[str, Any]:
        await userspace_service.enforce_workspace_role(workspace_id, user_id, "editor")
        db = await get_db()
        model = self._runtime_operation_model(db)
        row = await model.find_first(where={"id": operation_id, "workspaceId": workspace_id, "userId": user_id})
        if row is None:
            raise HTTPException(status_code=404, detail="Runtime operation not found")
        if str(getattr(row, "state", "")) == "running":
            provider_session_id = str(getattr(row, "providerSessionId", "") or "")
            expected_operation_id = str(getattr(row, "operationId", "") or "")
            active = await self._get_active_session_row(workspace_id)
            active_provider_session_id = str(getattr(active, "providerSessionId", "") or "")
            provider = await self._runtime_provider_get_status(provider_session_id, max_age_seconds=0) if provider_session_id else None
            matching = bool(
                expected_operation_id
                and active_provider_session_id == provider_session_id
                and provider
                and str(provider.get("runtime_operation_id") or "") == expected_operation_id
            )
            if matching and str((provider or {}).get("runtime_operation_phase") or "") == "ready":
                row = await model.update(where={"id": row.id}, data={"state": "completed"})
            elif matching and str((provider or {}).get("runtime_operation_phase") or "") == "failed":
                row = await model.update(where={"id": row.id}, data={"state": "failed", "error": "Runtime app restart failed"})
            elif not matching:
                row = await model.update(
                    where={"id": row.id}, data={"state": "interrupted", "error": "Runtime restart operation identity or session was not confirmed"}
                )
        return self._runtime_operation_payload(row)

    async def reconcile_stale_runtime_operations(self) -> None:
        """Observe in-flight work after restart; never replay an ambiguous mutation."""
        db = await get_db()
        model = self._runtime_operation_model(db)
        rows = await model.find_many(where={"state": {"in": ["accepted", "running"]}})
        for row in rows or []:
            state = str(getattr(row, "state", "") or "")
            created_at = getattr(row, "createdAt", None)
            if state == "accepted" and created_at is not None and (utc_now() - created_at).total_seconds() < _RUNTIME_RESTART_RECONCILE_ACCEPTED_GRACE_SECONDS:
                continue
            provider_id = str(getattr(row, "providerSessionId", "") or "")
            operation_id = str(getattr(row, "operationId", "") or "")
            try:
                observed = await self._runtime_provider_get_status(provider_id, max_age_seconds=0) if provider_id else None
                active = await self._get_active_session_row(str(getattr(row, "workspaceId", "") or ""))
            except Exception:
                logger.warning("Unable to reconcile runtime restart operation %s", getattr(row, "id", ""), exc_info=True)
                await model.update_many(
                    where={"id": row.id, "state": state},
                    data={"state": "interrupted", "error": "Runtime provider status was unavailable during recovery"},
                )
                continue
            active_provider_id = str(getattr(active, "providerSessionId", "") or "")
            matching = bool(observed and operation_id and active_provider_id == provider_id and str(observed.get("runtime_operation_id") or "") == operation_id)
            phase = str((observed or {}).get("runtime_operation_phase") or "")
            if matching and phase in {"running", "queued", "provisioning", "bootstrapping", "deps_install", "launching", "probing"}:
                continue
            if matching and phase == "ready":
                await model.update_many(where={"id": row.id, "state": state}, data={"state": "completed"})
            elif matching and phase == "failed":
                await model.update_many(where={"id": row.id, "state": state}, data={"state": "failed", "error": "Runtime app restart failed"})
            else:
                await model.update_many(
                    where={"id": row.id, "state": state},
                    data={"state": "interrupted", "error": "Restart dispatch was not confirmed after control-plane recovery"},
                )

    async def _store_collab_checkpoint(
        self,
        workspace_id: str,
        file_path: str,
        content: str,
        version: int,
    ) -> None:
        db = await get_db()
        model = self._collab_doc_model(db)
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        now = utc_now()
        row = await model.find_first(where={"workspaceId": workspace_id, "filePath": file_path})
        payload = {
            "checkpointVersion": version,
            "docStateBase64": encoded,
            "updatedAt": now,
        }
        if row:
            await model.update(where={"id": row.id}, data=payload)
        else:
            await model.create(
                data={
                    "id": str(uuid4()),
                    "workspaceId": workspace_id,
                    "filePath": file_path,
                    "checkpointVersion": version,
                    "docStateBase64": encoded,
                    "createdAt": now,
                    "updatedAt": now,
                }
            )

    async def invalidate_workspace_runtime_state(self, workspace_id: str) -> None:
        if current_file_authority(workspace_id) is not None:
            raise HTTPException(status_code=409, detail=file_authority_changed_detail())
        async with workspace_lifecycle_lock(workspace_id, data_root=self._file_authority_root()):
            await self._invalidate_workspace_runtime_state_locked(workspace_id)

    async def _invalidate_workspace_runtime_state_locked(self, workspace_id: str) -> None:
        async with self._collab_lock:
            keys_to_drop = [key for key in self._collab_docs.keys() if key[0] == workspace_id]
            for key in keys_to_drop:
                self._collab_docs.pop(key, None)
                self._collab_presence.pop(key, None)
        await self._invalidate_workspace_runtime_caches(
            workspace_id,
            invalidate_preview_host=True,
        )
        await self.bump_workspace_generation(workspace_id)

        db = await get_db()
        model = self._runtime_session_model(db)
        sessions = await model.find_many(
            where={
                "workspaceId": workspace_id,
                "state": {"in": ["starting", "running"]},
            },
            order={"updatedAt": "desc"},
        )
        now = utc_now()
        provider_stop_errors: dict[str, str | None] = {}
        for session in sessions:
            raw_provider_session_id = getattr(session, "providerSessionId", None)
            provider_session_id: str = str(raw_provider_session_id).strip() if raw_provider_session_id is not None else ""
            provider_stop_error = provider_stop_errors.get(provider_session_id)
            if provider_session_id and provider_session_id not in provider_stop_errors:
                provider_stop_error = None
                try:
                    await self._runtime_provider_stop_session(provider_session_id)
                    await self._drop_provider_status_cache(provider_session_id)
                except HTTPException as exc:
                    provider_stop_error = str(exc.detail)
                    logger.warning(
                        "Runtime provider stop failed during invalidation for workspace %s: %s",
                        workspace_id,
                        provider_stop_error,
                    )
                provider_stop_errors[provider_session_id] = provider_stop_error

            last_error = _INVALIDATED_RUNTIME_STATE_REASON
            if provider_stop_error:
                last_error = f"{last_error}. Provider stop failed: {provider_stop_error}"
            await model.update(
                where={"id": session.id},
                data={
                    "state": "stopped",
                    "lastHeartbeatAt": now,
                    "lastError": last_error,
                },
            )

    async def track_workspace_runtime_events(self, workspace_id: str) -> None:
        self._runtime_watch_workspaces.add(workspace_id)
        await self._ensure_runtime_watch_task()

    async def _ensure_runtime_watch_task(self) -> None:
        task = self._runtime_watch_task
        if task is not None and not task.done():
            return
        async with self._runtime_watch_task_lock:
            task = self._runtime_watch_task
            if task is not None and not task.done():
                return
            self._runtime_watch_task = asyncio.create_task(
                self._runtime_watch_loop(),
                name="userspace-runtime-watch-loop",
            )

    async def _runtime_watch_loop(self) -> None:
        while True:
            await asyncio.sleep(max(0.25, self._runtime_watch_interval_seconds))
            workspace_ids = list(self._runtime_watch_workspaces)
            if not workspace_ids:
                continue
            for workspace_id in workspace_ids:
                try:
                    await self._emit_runtime_phase_change_if_needed(workspace_id)
                except Exception:
                    logger.debug(
                        "Runtime watch loop poll failed for workspace %s",
                        workspace_id,
                        exc_info=True,
                    )

    async def _runtime_phase_signature(
        self,
        workspace_id: str,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        active = await self._get_active_session_row(workspace_id)
        if not active:
            payload: dict[str, Any] = {
                "runtime": {
                    "workspace_id": workspace_id,
                    "session_id": None,
                    "session_state": "stopped",
                    "devserver_running": False,
                    "runtime_operation_id": None,
                    "runtime_operation_phase": "stopped",
                    "last_error": None,
                }
            }
            return (
                (
                    "stopped",
                    False,
                    None,
                    "stopped",
                    None,
                    None,
                ),
                payload,
            )

        session = self._to_runtime_session(active)
        provider_status: dict[str, Any] | None = None
        last_error: str | None = session.last_error
        try:
            provider_status = await self._runtime_provider_get_status(session.provider_session_id)
        except HTTPException as exc:
            last_error = str(exc.detail)

        state = session.state
        devserver_running = False
        operation_id: str | None = None
        operation_phase: RuntimeOperationPhase | None = None

        if provider_status:
            raw_state = str(provider_status.get("state") or "").strip()
            if raw_state in {"starting", "running", "stopping", "stopped", "error"}:
                state = cast(RuntimeSessionState, raw_state)
            if "devserver_running" in provider_status:
                devserver_running = bool(provider_status.get("devserver_running"))
            operation_id = str(provider_status.get("runtime_operation_id") or "").strip() or None
            raw_phase = str(provider_status.get("runtime_operation_phase") or "").strip() or None
            if raw_phase in {
                "queued",
                "provisioning",
                "bootstrapping",
                "deps_install",
                "launching",
                "probing",
                "ready",
                "failed",
                "stopped",
            }:
                operation_phase = cast(RuntimeOperationPhase, raw_phase)
            last_error = self._resolve_provider_last_error(
                provider_status,
                fallback=last_error,
            )

        if not provider_status:
            devserver_running = state == "running"

        mount_rows: list[Any] = []
        try:
            db = await get_db()
            mount_rows = await db.workspacemount.find_many(
                where={"workspaceId": workspace_id},
                order={"createdAt": "asc"},
            )
        except Exception:
            logger.debug(
                "Failed to load runtime mount rows for workspace %s",
                workspace_id,
                exc_info=True,
            )

        mount_target_paths = [str(getattr(row, "targetPath", "") or "").strip() for row in mount_rows if str(getattr(row, "targetPath", "") or "").strip()]
        mount_content_signature = await userspace_service.get_runtime_mount_content_signature(
            workspace_id,
            mount_target_paths,
        )

        payload = {
            "runtime": {
                "workspace_id": workspace_id,
                "session_id": session.id,
                "session_state": state,
                "devserver_running": devserver_running,
                "runtime_operation_id": operation_id,
                "runtime_operation_phase": operation_phase,
                "last_error": last_error,
                "mount_target_paths": mount_target_paths,
            }
        }
        signature = (
            state,
            devserver_running,
            session.id,
            operation_phase,
            operation_id,
            last_error,
            mount_content_signature,
        )
        return signature, payload

    async def _emit_runtime_phase_change_if_needed(self, workspace_id: str) -> None:
        signature, payload = await self._runtime_phase_signature(workspace_id)
        previous = self._runtime_watch_signatures.get(workspace_id)
        if previous == signature:
            return

        mount_contents_changed = previous is None or previous[-1] != signature[-1]
        self._runtime_watch_signatures[workspace_id] = signature
        if mount_contents_changed:
            await userspace_service.stage_runtime_mounts_into_sync_cache(workspace_id)
            userspace_service.invalidate_file_list_cache(workspace_id)
        event_type = "runtime_mount_contents" if previous and previous[:-1] == signature[:-1] else "runtime_phase"
        await self.bump_workspace_generation(
            workspace_id,
            event_type=event_type,
            payload=payload,
        )

    async def get_workspace_generation(self, workspace_id: str) -> int:
        return self._workspace_generation.get(workspace_id, 0)

    def get_workspace_event_payload(self, workspace_id: str) -> dict[str, Any]:
        generation = self._workspace_generation.get(workspace_id, 0)
        cached = self._workspace_event_payload.get(workspace_id)
        if not cached:
            return {"generation": generation}
        payload = dict(cached)
        payload["generation"] = generation
        return payload

    def _get_workspace_condition(self, workspace_id: str) -> asyncio.Condition:
        cond = self._workspace_events.get(workspace_id)
        if cond is None:
            cond = asyncio.Condition()
            self._workspace_events[workspace_id] = cond
        return cond

    async def bump_workspace_generation(
        self,
        workspace_id: str,
        event_type: str = "update",
        payload: dict[str, Any] | None = None,
    ) -> int:
        """Increment generation counter and wake SSE subscribers."""
        gen = self._workspace_generation.get(workspace_id, 0) + 1
        self._workspace_generation[workspace_id] = gen
        event_payload: dict[str, Any] = {"generation": gen, "event_type": event_type}
        if payload:
            event_payload.update(payload)
        self._workspace_event_payload[workspace_id] = event_payload
        cond = self._get_workspace_condition(workspace_id)
        async with cond:
            cond.notify_all()
        return gen

    async def wait_workspace_generation(
        self,
        workspace_id: str,
        after_generation: int,
        timeout: float = 30.0,
    ) -> int:
        """Block until workspace generation exceeds *after_generation* or timeout."""
        cond = self._get_workspace_condition(workspace_id)
        try:
            async with cond:
                await asyncio.wait_for(
                    cond.wait_for(lambda: self._workspace_generation.get(workspace_id, 0) > after_generation),
                    timeout=timeout,
                )
        except asyncio.TimeoutError:
            pass
        return self._workspace_generation.get(workspace_id, 0)


userspace_runtime_service = UserSpaceRuntimeService()
