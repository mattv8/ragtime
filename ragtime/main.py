"""
RAG API with Tool Calling - OpenAI-Compatible FastAPI Server
=============================================================

Main application entry point.

Usage:
    uvicorn ragtime.main:app --host 0.0.0.0 --port 8000 --reload

    Or run directly:
    python -m ragtime.main
"""

import asyncio
import os
import secrets
import signal
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional, cast
from urllib.parse import quote, urlencode

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Query, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from ragtime import __version__
from ragtime.api import router
from ragtime.api.auth import (
    AUTH_CODE_EXPIRY,
    OAuth2TokenResponse,
    RedirectUriValidationResult,
    _auth_codes,
    _cleanup_expired_auth_codes,
    _normalize_mcp_resource,
    authenticate,
    build_oauth_redirect_url,
    validate_redirect_uri,
)
from ragtime.api.auth import oauth2_revoke as _oauth2_revoke_handler
from ragtime.api.auth import oauth2_token as _oauth2_token_handler
from ragtime.api.auth import router as auth_router
from ragtime.config import settings
from ragtime.content_protection.routes import router as content_protection_router
from ragtime.content_protection.service import ContentProtectionError
from ragtime.desktop_pairing.routes import router as desktop_pairing_router
from ragtime.core.app_settings import get_app_settings, invalidate_settings_cache
from ragtime.core.auth import (
    AuthenticationInvalidatedError,
    canonical_oauth_origin,
    get_browser_matched_origin,
    get_external_origin,
    issue_authenticated_session,
    validate_session_and_fetch_user,
)
from ragtime.core.claude_code_auth import run_claude_code_token_keeper
from ragtime.core.database import connect_db, disconnect_db, get_db
from ragtime.core.faiss_concurrency import faiss_search_coordinator
from ragtime.core.logging import get_logger, redact_agent_access_path, setup_logging
from ragtime.core.maintenance import MaintenanceModeMiddleware, ProcessMaintenanceState
from ragtime.core.mfa import (
    MFA_TRUST_COOKIE_NAME,
    create_pending_mfa_token,
    get_allowed_mfa_methods,
    mfa_needed_for_user,
    resolve_preferred_mfa_method,
    trusted_device_satisfies_mfa,
    user_allowed_enrolled_methods,
    user_has_enabled_totp,
)
from ragtime.core.oauth_grants import cleanup_expired_grants
from ragtime.core.openrouter_credits import start_openrouter_credit_monitor, stop_openrouter_credit_monitor
from ragtime.core.performance import SlowRequestMiddleware
from ragtime.core.rate_limit import LOGIN_RATE_LIMIT, SHARE_AUTH_RATE_LIMIT, OAuthTokenRateLimitMiddleware, limiter
from ragtime.core.runtime_manager_client import close_runtime_manager_client
from ragtime.core.ssl import setup_ssl
from ragtime.git_webhooks.routes import router as git_webhook_router
from ragtime.git_webhooks.service import git_webhook_service
from ragtime.indexer.background_tasks import background_task_service
from ragtime.indexer.chat_attachments import cleanup_expired_chat_attachments
from ragtime.indexer.chunking import shutdown_process_pool
from ragtime.indexer.filesystem_service import filesystem_indexer
from ragtime.indexer.mount_health_monitor import mount_health_monitor
from ragtime.indexer.pdm_service import pdm_indexer
from ragtime.indexer.repository import repository
from ragtime.indexer.resource_governor import resource_governor
from ragtime.indexer.routes import ASSETS_DIR as INDEXER_ASSETS_DIR
from ragtime.indexer.routes import DIST_DIR
from ragtime.indexer.routes import router as indexer_router
from ragtime.indexer.schema_service import schema_indexer
from ragtime.indexer.server_backup_routes import router as server_backup_router
from ragtime.indexer.server_backup_service import server_backup_service
from ragtime.indexer.service import indexer
from ragtime.indexer.tool_health import ToolHealthCheckResult, tool_health_monitor
from ragtime.mcp.config_routes import default_filter_router as mcp_default_filter_router
from ragtime.mcp.config_routes import router as mcp_config_router
from ragtime.mcp.oauth import (
    build_authorization_server_metadata,
    build_interactive_authorization_server_metadata,
    build_interactive_protected_resource_metadata,
    build_protected_resource_metadata,
)
from ragtime.mcp.routes import get_mcp_routes, mcp_lifespan_manager
from ragtime.mcp.routes import router as mcp_router
from ragtime.mcp.server import notify_tools_changed
from ragtime.mcp.user_oauth import McpOAuthError
from ragtime.oauth_redirects import DEFAULT_ALLOWED_ORIGINS, build_allowed_origins
from ragtime.pdm_automation.routes import router as pdm_automation_router
from ragtime.pdm_automation.service import pdm_automation_service
from ragtime.rag import rag
from ragtime.remote_client import router as remote_client_router
from ragtime.remote_client.relay import relay_manager
from ragtime.remote_client.repository import remote_pairing_repository
from ragtime.search.local import close_builtin_embeddings
from ragtime.skills.routes import router as instruction_skills_router
from ragtime.solidworks.artifact_routes import router as solidworks_artifact_router
from ragtime.solidworks.artifacts import cleanup_expired_artifacts
from ragtime.solidworks.host_activity import host_activity
from ragtime.solidworks.host_updater import host_updater
from ragtime.solidworks.routes import router as solidworks_router
from ragtime.userspace.agent_routes import (
    agent_management_router,
    agent_router,
    should_apply_agent_no_store,
)
from ragtime.userspace.development_credentials_routes import router as userspace_development_credentials_router
from ragtime.userspace.development_routes import router as userspace_development_router
from ragtime.userspace.development_skill_pack_routes import router as userspace_development_skill_pack_router
from ragtime.userspace.development_transfer import get_transfer_service
from ragtime.userspace.development_transfer_routes import TransferCORSMiddleware
from ragtime.userspace.development_transfer_routes import router as userspace_development_transfer_router
from ragtime.userspace.external_api_routes import router as userspace_external_api_router
from ragtime.userspace.html_templates import render_share_unlock_prompt_html
from ragtime.userspace.preview_host import PreviewHostDispatchMiddleware
from ragtime.userspace.routes import router as userspace_router
from ragtime.userspace.runtime_routes import (
    _proxy_websocket_request,
    _sanitize_preview_query,
    _to_websocket_url,
)
from ragtime.userspace.runtime_routes import router as userspace_runtime_router
from ragtime.userspace.runtime_service import userspace_runtime_service
from ragtime.userspace.service import userspace_service
from ragtime.userspace.share_auth import (
    clear_share_auth_cookie,
    set_share_auth_cookie,
    share_auth_token_from_request,
)
from ragtime.userspace.sqlite_backup_queue import get_sqlite_backup_queue_service
from ragtime.userspace.sqlite_history import get_sqlite_history_service
from ragtime.userspace.sqlite_history_routes import router as sqlite_history_router
from ragtime.userspace.workspace_code_index_service import workspace_code_index_service

# Import indexer routes (always available now that it's part of ragtime)
# Import MCP routes and transport for HTTP API access
# Load environment variables
load_dotenv()

# Set up logging
setup_logging("rag_api")
logger = get_logger(__name__)


_SHARE_PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
_AUTH_CLEANUP_INTERVAL_SECONDS = 60 * 60
_DEV_VITE_FETCH_TIMEOUT_SECONDS = 2.0


async def _cleanup_expired_auth_records() -> None:
    """Remove expired web sessions and grant families without logging credentials."""
    db = await get_db()
    sessions = await db.session.delete_many(where={"expiresAt": {"lt": datetime.now(timezone.utc)}})
    grants = await cleanup_expired_grants()
    if sessions or grants:
        logger.info("Removed expired auth records: sessions=%d grants=%d", sessions, grants)


async def _auth_cleanup_loop() -> None:
    """Bounded periodic cleanup that exits promptly during application shutdown."""
    while True:
        try:
            await _cleanup_expired_auth_records()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Expired auth record cleanup failed")
        try:
            await get_transfer_service().cleanup_expired()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Expired transfer cleanup failed")
        await asyncio.sleep(_AUTH_CLEANUP_INTERVAL_SECONDS)


async def _remote_draft_gc_loop() -> None:
    """Collect abandoned enrollment drafts without making startup availability depend on GC."""
    while True:
        try:
            await remote_pairing_repository.gc_drafts()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Remote pairing draft cleanup failed")
        await asyncio.sleep(3600)


def _schedule_pid1_sigterm(callback: Any, *args: object) -> None:
    loop = asyncio.get_running_loop()
    loop.call_later(0.1, callback, *args)


def _signal_pid1(kill_fn: Any = os.kill) -> None:
    kill_fn(1, signal.SIGTERM)


def _build_server_restart_signaler(
    app: FastAPI,
    *,
    scheduler: Any = _schedule_pid1_sigterm,
    kill_fn: Any = os.kill,
):
    def _signaler(job_id: str) -> None:
        app.state.server_backup_restart_requested = job_id
        scheduler(_signal_pid1, kill_fn)

    return _signaler


async def _handle_tool_health_change(result: ToolHealthCheckResult) -> None:
    if not result.changed_tool_ids:
        return
    logger.info(
        "Tool heartbeat status changed for %d tool(s); refreshing runtime tools",
        len(result.changed_tool_ids),
    )
    invalidate_settings_cache()
    await rag.refresh_tools()
    notify_tools_changed()


def _oauth_request_context(request: Request) -> str:
    """Return sanitized request context for OAuth diagnostics."""
    headers = request.headers
    fields = {
        "client": request.client.host if request.client else "unknown",
        "user_agent": headers.get("user-agent") or "-",
        "origin": headers.get("origin") or "-",
        "referer": headers.get("referer") or "-",
        "sec_fetch_mode": headers.get("sec-fetch-mode") or "-",
        "sec_fetch_site": headers.get("sec-fetch-site") or "-",
        "query_keys": ",".join(sorted(request.query_params.keys())) or "-",
    }
    return ", ".join(f"{key}={value}" for key, value in fields.items())


def _validate_ssl_certificates() -> None:
    """Validate SSL certificates if HTTPS is enabled."""
    if not settings.enable_https:
        return

    # Run SSL validation - this logs any errors/warnings
    result = setup_ssl(
        cert_file=settings.ssl_cert_file,
        key_file=settings.ssl_key_file,
        auto_generate=False,  # Don't generate - entrypoint.sh handles that
    )

    if result is None:
        logger.warning("SSL validation failed - uvicorn may fail to start with HTTPS. Check the SSL errors above.")


# Global ThreadPoolExecutor for I/O-bound operations
# Used by asyncio.to_thread() for file operations, encoding detection, etc.
_io_thread_pool: ThreadPoolExecutor | None = None


async def _start_indexing(cleanup: AsyncExitStack) -> None:
    """Register shutdown in reverse dependency order before any job can start."""
    await resource_governor.start()
    cleanup.push_async_callback(resource_governor.stop)
    cleanup.push_async_callback(close_builtin_embeddings)
    cleanup.push_async_callback(filesystem_indexer.shutdown)
    cleanup.push_async_callback(schema_indexer.shutdown)
    cleanup.push_async_callback(pdm_indexer.shutdown)
    cleanup.push_async_callback(indexer.shutdown)
    await rag.initialize()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Drain indexing even when initialization or serving raises."""
    async with AsyncExitStack() as cleanup:
        async with _running_services(cleanup):
            yield


@asynccontextmanager
async def _running_services(cleanup: AsyncExitStack):
    global _io_thread_pool

    logger.info(f"Starting RAG API v{__version__}")

    # Configure a shared ThreadPoolExecutor for I/O-bound operations
    # This improves thread reuse and allows concurrent file operations
    cpu_count = os.cpu_count() or 4
    max_io_workers = min(64, cpu_count * 4)  # 4 threads per core, max 64
    _io_thread_pool = ThreadPoolExecutor(max_workers=max_io_workers, thread_name_prefix="ragtime-io-")
    cleanup.callback(_io_thread_pool.shutdown, wait=False)
    # Set as the default executor for asyncio.to_thread() calls
    loop = asyncio.get_event_loop()
    loop.set_default_executor(_io_thread_pool)
    logger.info(f"Initialized I/O thread pool with {max_io_workers} workers")

    # Validate SSL certificates if HTTPS is enabled
    _validate_ssl_certificates()

    # Connect to database
    await connect_db()
    cleanup.push_async_callback(disconnect_db)
    cleanup.push_async_callback(close_runtime_manager_client)
    await get_sqlite_backup_queue_service().start()

    # Seed tool health from persisted test results BEFORE any reader consults
    # tool availability. A process restart pauses live heartbeats; without this
    # warm-start the in-memory cache is empty and default-all workspaces would
    # briefly resolve to zero tools until the first background probe completes.
    await tool_health_monitor.seed_from_persisted_results()

    # Start heartbeat checks before runtime tools are materialized, but do not
    # block API readiness on remote SSH/Docker health probes.
    tool_health_monitor.start(on_change=_handle_tool_health_change)
    mount_health_monitor.start()

    # Initialize RAG components
    # Resource admission must be live before RAG schedules FAISS loads or
    # interrupted indexing jobs resume.
    cleanup.callback(shutdown_process_pool, wait=False, cancel_futures=True, terminate_workers=True)
    cleanup.callback(faiss_search_coordinator.shutdown)
    await _start_indexing(cleanup)

    # Recover any interrupted indexing jobs (survives hot-reloads)
    recovered = await indexer.recover_interrupted_jobs()
    if recovered > 0:
        logger.info(f"Recovered {recovered} interrupted indexing job(s)")

    # Clean up any orphaned filesystem indexing jobs from previous runs
    await filesystem_indexer._cleanup_stale_jobs()

    # Clean up any orphaned schema indexing jobs from previous runs
    await schema_indexer._cleanup_stale_jobs()

    # Clean up any orphaned PDM indexing jobs from previous runs
    await pdm_indexer._cleanup_stale_jobs()

    # Discover orphan indexes (FAISS files without database metadata)
    discovered = await indexer.discover_orphan_indexes()
    if discovered > 0:
        logger.info(f"Discovered {discovered} orphan index(es) on disk")

    # Garbage collect orphaned pgvector embeddings
    gc_results = await repository.cleanup_orphaned_embeddings()
    gc_total = sum(gc_results.values())
    if gc_total > 0:
        logger.info(f"Garbage collected {gc_total} orphaned embedding(s)")

    # Remove expired chat attachment uploads left from previous sessions
    await cleanup_expired_chat_attachments()
    try:
        await get_transfer_service().cleanup_expired()
    except Exception:
        logger.exception("Initial transfer cleanup failed")
    try:
        await cleanup_expired_artifacts()
    except Exception:
        logger.exception("Failed to clean up SolidWorks artifacts")

    await server_backup_service.startup()

    # Start background task service for chat
    await background_task_service.start()
    await userspace_runtime_service.reconcile_stale_runtime_operations()
    start_openrouter_credit_monitor()

    # Backfill userspace Git ignore policy for existing workspaces in the background.
    await userspace_service.cleanup_interrupted_workspace_mount_syncs()
    userspace_service.schedule_startup_git_drift_reconciliation()
    userspace_service.schedule_workspace_sqlite_import_recovery()
    userspace_service.schedule_workspace_mount_watch()
    userspace_service.schedule_workspace_scm_watch()
    await userspace_service.schedule_legacy_object_storage_reconciliation()
    get_sqlite_history_service().start()
    userspace_runtime_service.schedule_runtime_bridge_refresh_watch()
    await workspace_code_index_service.start()
    cleanup.push_async_callback(workspace_code_index_service.stop)
    await git_webhook_service.start()
    cleanup.push_async_callback(git_webhook_service.stop)
    await pdm_automation_service.start()
    cleanup.push_async_callback(pdm_automation_service.stop)
    try:
        await remote_pairing_repository.gc_drafts()
    except Exception:
        logger.exception("Initial remote pairing draft cleanup failed")
    await relay_manager.start()
    host_updater.start()
    # Start cleanup after readiness-critical initialization. It is deliberately
    # independent of startup success and always cancelled before DB teardown.
    auth_cleanup_task = asyncio.create_task(_auth_cleanup_loop(), name="auth-expiry-cleanup")
    remote_draft_gc_task = asyncio.create_task(_remote_draft_gc_loop(), name="remote-draft-gc")
    claude_code_token_keeper_task = asyncio.create_task(run_claude_code_token_keeper(), name="claude-code-token-keeper")
    # Start MCP session manager (enable/disable checked at request time)
    try:
        async with mcp_lifespan_manager():
            yield
    finally:
        auth_cleanup_task.cancel()
        remote_draft_gc_task.cancel()
        claude_code_token_keeper_task.cancel()
        try:
            await auth_cleanup_task
        except asyncio.CancelledError:
            pass
        try:
            await remote_draft_gc_task
        except asyncio.CancelledError:
            pass
        try:
            await claude_code_token_keeper_task
        except asyncio.CancelledError:
            pass

    # Cleanup - cancel the startup Git policy reconciliation task
    await host_updater.stop()
    if not await host_activity.drain(10):
        logger.warning("Timed out waiting for SolidWorks host activity to drain")
    await relay_manager.stop()
    await userspace_service.shutdown_git_drift_reconciliation()
    await userspace_service.shutdown_workspace_mount_watch()
    await userspace_service.shutdown_workspace_scm_watch()
    await userspace_service.shutdown_legacy_object_storage_reconciliation()
    await get_sqlite_history_service().stop()
    await userspace_runtime_service.shutdown_runtime_bridge_refresh_watch()
    await stop_openrouter_credit_monitor()
    await tool_health_monitor.stop()
    await mount_health_monitor.stop()

    # Cleanup - stop background services before disconnecting DB
    await get_sqlite_backup_queue_service().stop()
    await background_task_service.stop()
    await server_backup_service.shutdown()

    logger.info("Shutting down RAG API")


# Create FastAPI app
# Security: the interactive docs and OpenAPI schema enumerate admin-only and
# maintenance routes (tool testing, filesystem browsing, MCP admin, etc.) that
# unauthenticated callers should not be able to inventory. In production the
# docs/schema endpoints are disabled; enable them only when DEBUG_MODE=true.
_docs_enabled = bool(getattr(settings, "debug_mode", False))
app = FastAPI(
    title="Ragtime RAG API",
    description="RAG + Tool Calling API for business intelligence queries",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)
app.state.server_maintenance_state = ProcessMaintenanceState()
server_backup_service.set_process_maintenance_state(app.state.server_maintenance_state)
server_backup_service.set_restart_signaler(_build_server_restart_signaler(app))


# Exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Log validation errors to help debug malformed requests.

    Security: headers and body are only logged in debug mode to avoid leaking
    Authorization tokens, cookies, or other secrets to container logs.
    The response never echoes back the request body.
    """
    redacted_path = redact_agent_access_path(request.url.path)
    logger.error(f"Validation error on {request.method} {redacted_path}: {exc.errors()}")

    if settings.debug_mode:
        # Only log body/headers in debug mode; redact sensitive headers
        try:
            body = await request.body()
            body_str = body.decode("utf-8")[:500]
        except Exception:
            body_str = "<unable to read body>"
        _sensitive_header_keys = {
            "authorization",
            "cookie",
            "x-api-key",
            "proxy-authorization",
            "x-ragtime-transfer-grant",
        }
        safe_headers = {k: ("***" if k.lower() in _sensitive_header_keys else v) for k, v in request.headers.items()}
        logger.debug(f"Request body (debug): {body_str}")
        logger.debug(f"Request headers (debug): {safe_headers}")

    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


@app.exception_handler(ContentProtectionError)
async def content_protection_exception_handler(request: Request, exc: ContentProtectionError):
    """Translate protection failures without exposing candidate or provider data."""
    status_code = 503
    if exc.code in {"content_denied", "operation_completed_response_withheld"}:
        status_code = 403
    elif exc.code == "content_unclassifiable":
        status_code = 422
    elif exc.code == "policy_changed":
        status_code = 409
    return JSONResponse(status_code=status_code, content={"detail": exc.public_detail()})


# CORS middleware
# Note: allow_origins=["*"] with allow_credentials=True is problematic per CORS spec.
# When ALLOWED_ORIGINS is unset, default to loopback origins plus built-in
# trusted web OAuth callback origins; dev clients on arbitrary localhost ports
# are still matched via allow_origin_regex below.
# For production, set ALLOWED_ORIGINS to specific origins like
# "https://ragtime.example.com".
origins = build_allowed_origins(settings.allowed_origins)
if settings.allowed_origins == "*":
    origins = ["*"]
    logger.warning("CORS: ALLOWED_ORIGINS='*' with credentials is permissive. For production, set ALLOWED_ORIGINS to specific trusted origins.")
else:
    if not settings.allowed_origins:
        logger.info(
            "CORS: ALLOWED_ORIGINS unset; defaulting to loopback origins plus "
            "built-in trusted OAuth web origins %s. Set ALLOWED_ORIGINS to an "
            "explicit list for non-loopback deployments.",
            list(DEFAULT_ALLOWED_ORIGINS),
        )
    else:
        logger.info(f"CORS: Allowing origins: {origins}")

app.add_middleware(OAuthTokenRateLimitMiddleware)
app.add_middleware(
    TransferCORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Allow any port on loopback for OAuth callbacks
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
)
app.add_middleware(MaintenanceModeMiddleware, state=app.state.server_maintenance_state)
app.add_middleware(PreviewHostDispatchMiddleware)


@app.middleware("http")
async def _apply_agent_route_no_store(request: Request, call_next):
    is_agent_path = should_apply_agent_no_store(request.url.path)
    try:
        response = await call_next(request)
    except Exception as exc:
        if not is_agent_path:
            raise
        logger.error(
            "Unexpected agent route error for %s %s (%s)",
            request.method,
            redact_agent_access_path(request.url.path),
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
            headers={"Cache-Control": "no-store"},
        )
    if is_agent_path:
        response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(SlowRequestMiddleware, service="ragtime")


# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, cast(Any, _rate_limit_exceeded_handler))

# Include API routes
app.include_router(router)

# Include auth routes
app.include_router(auth_router)

# Include public git webhook routes
app.include_router(git_webhook_router)
app.include_router(pdm_automation_router)

# Include indexer routes
app.include_router(instruction_skills_router)
app.include_router(solidworks_artifact_router)
app.include_router(indexer_router)
app.include_router(solidworks_router)
app.include_router(remote_client_router)
app.include_router(content_protection_router)
app.include_router(server_backup_router)
app.include_router(userspace_router)
app.include_router(sqlite_history_router)
app.include_router(userspace_external_api_router)
app.include_router(userspace_runtime_router)
app.include_router(userspace_development_router)
app.include_router(userspace_development_skill_pack_router)
app.include_router(userspace_development_transfer_router)
app.include_router(userspace_development_credentials_router)
app.include_router(agent_router)  # Public workspace agent surface at /agent/w/{token}
app.include_router(agent_management_router)  # Agent access management under /indexes/userspace
# Mount static files for indexer UI assets at root
# Ensure assets directory exists so static file mount always works
INDEXER_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=INDEXER_ASSETS_DIR), name="indexer_ui_assets")
logger.info("Indexer API enabled at /indexes, UI served at root (/)")

# Include MCP routes (enabled/disabled controlled via database setting)
app.include_router(mcp_router)  # Debug endpoints at /mcp-debug/*
app.include_router(mcp_default_filter_router)  # Default route filters at /mcp-routes/default-filters/*
app.include_router(desktop_pairing_router)
app.include_router(mcp_config_router)  # MCP route configuration at /mcp-routes/*
# Add all MCP routes (default /mcp and custom /mcp/{route_path})
for route in get_mcp_routes():
    app.routes.append(route)
logger.info("MCP routes registered (enable/disable via Settings UI)")


# =============================================================================
# OAuth2 Authorization Code Flow with PKCE (for VS Code MCP)
# =============================================================================

# Simple in-memory storage for dynamically registered clients
# Limited to prevent memory exhaustion attacks
_registered_clients: dict[str, dict] = {}
MAX_REGISTERED_CLIENTS = 1000  # Prevent memory exhaustion


@app.post("/register", include_in_schema=False)
@limiter.limit(LOGIN_RATE_LIMIT)
async def register_client(request: Request):
    """
    OAuth2 Dynamic Client Registration (RFC 7591).

    Allows MCP clients to register themselves and obtain a client_id.
    Rate limited and capped to prevent abuse.
    """

    # Prevent memory exhaustion
    if len(_registered_clients) >= MAX_REGISTERED_CLIENTS:
        # Evict oldest 10% of clients
        to_remove = list(_registered_clients.keys())[: MAX_REGISTERED_CLIENTS // 10]
        for key in to_remove:
            del _registered_clients[key]
        logger.warning(f"OAuth client registry full, evicted {len(to_remove)} oldest clients")

    try:
        body = await request.json()
    except Exception:
        body = {}

    # Generate a unique client_id
    client_id = str(uuid.uuid4())

    # Store client metadata
    client_data = {
        "client_id": client_id,
        "client_name": body.get("client_name", "Unknown Client"),
        "redirect_uris": body.get("redirect_uris", []),
        "grant_types": body.get("grant_types", ["authorization_code"]),
        "response_types": body.get("response_types", ["code"]),
        "token_endpoint_auth_method": "none",  # Public client
    }
    _registered_clients[client_id] = client_data

    logger.info(f"Dynamically registered client: {client_data['client_name']} with id {client_id}")

    # Return registration response per RFC 7591
    return {
        "client_id": client_id,
        "client_id_issued_at": int(__import__("time").time()),
        "client_name": client_data["client_name"],
        "redirect_uris": client_data["redirect_uris"],
        "grant_types": client_data["grant_types"],
        "response_types": client_data["response_types"],
        "token_endpoint_auth_method": "none",
    }


@app.get("/.well-known/oauth-authorization-server", include_in_schema=False)
async def oauth_discovery(request: Request):
    """
    OAuth2 Authorization Server Metadata (RFC 8414).

    Provides OAuth2 discovery for MCP clients (VS Code, JetBrains, CLI tools, etc.)
    to automatically configure authorization endpoints.
    """
    # Use the browser-visible origin so OAuth metadata stays HTTPS-correct
    # when Ragtime runs behind a TLS-terminating reverse proxy.
    base_url = canonical_oauth_origin(request)

    # Security warning: OAuth should use HTTPS in production
    if base_url.startswith("http://") and not settings.debug_mode:
        logger.warning("OAuth metadata served over HTTP. Use HTTPS in production for security.")

    logger.info(f"OAuth authorization server metadata requested from {request.client.host if request.client else 'unknown'}")

    app_settings = await get_app_settings()
    if app_settings.get("mcp_default_route_auth") and app_settings.get("mcp_default_route_auth_method") == "client_credentials":
        return build_authorization_server_metadata(base_url, None)

    return build_interactive_authorization_server_metadata(base_url)


@app.get("/.well-known/oauth-protected-resource", include_in_schema=False)
@app.get("/.well-known/oauth-protected-resource/{path:path}", include_in_schema=False)
async def oauth_protected_resource(request: Request, path: str = ""):
    """
    OAuth2 Protected Resource Metadata (RFC 9728).

    Tells MCP clients which authorization server protects MCP resources.
    Supports both default /mcp route and custom routes like /mcp/my_toolset.

    Examples:
        /.well-known/oauth-protected-resource       -> resource: /mcp
        /.well-known/oauth-protected-resource/mcp   -> resource: /mcp
        /.well-known/oauth-protected-resource/mcp/custom -> resource: /mcp/custom
    """
    # Use the browser-visible origin so protected-resource metadata points
    # clients at the same public HTTPS origin they are already using.
    base_url = canonical_oauth_origin(request)

    normalized_path = (path or "").strip("/")
    route_path: str | None = None
    if normalized_path and normalized_path != "mcp":
        route_path = normalized_path[len("mcp/") :] if normalized_path.startswith("mcp/") else normalized_path

    app_settings = await get_app_settings()
    if route_path is None:
        if app_settings.get("mcp_default_route_auth") and app_settings.get("mcp_default_route_auth_method") == "client_credentials":
            logger.debug("OAuth protected-resource discovery resolved default /mcp route to client_credentials metadata")
            return build_protected_resource_metadata(base_url, None)
    else:
        db = await get_db()
        route = await db.mcprouteconfig.find_unique(where={"routePath": route_path})
        if route and route.enabled and route.requireAuth and (route.authMethod or "password") == "client_credentials":
            logger.debug(
                "OAuth protected-resource discovery resolved custom route /mcp/%s to client_credentials metadata",
                route_path,
            )
            return build_protected_resource_metadata(base_url, route_path)

    # Determine the resource path from the suffix
    # If path is empty or just "mcp", use default /mcp
    # Otherwise, use the full path for custom routes
    if not path or path == "mcp":
        resource_path = "/mcp"
    elif path.startswith("mcp/"):
        resource_path = f"/{path}"
    else:
        resource_path = f"/mcp/{path}"

    return build_interactive_protected_resource_metadata(base_url, route_path)


@app.get("/authorize", include_in_schema=False)
async def authorize_get(
    request: Request,
    client_id: str = Query(..., description="Client identifier"),
    redirect_uri: str = Query(..., description="Redirect URI"),
    response_type: str = Query(..., description="Must be 'code'"),
    code_challenge: str = Query(..., description="PKCE code challenge"),
    code_challenge_method: str = Query("S256", description="PKCE method (must be S256)"),
    state: Optional[str] = Query(None, description="CSRF state parameter"),
    scope: Optional[str] = Query(None, description="Requested OAuth scopes"),
    resource: Optional[str] = Query(None, description="MCP protected resource"),
):
    """
    OAuth2 Authorization Endpoint (RFC 6749) - GET request.

    Initiates the Authorization Code flow with PKCE (RFC 7636).
    Redirects to the web UI for user authentication.

    Supports MCP clients from any IDE (VS Code, JetBrains, Cursor, etc.)
    that implement OAuth2 Authorization Code flow with PKCE.
    """
    logger.info(f"OAuth authorize request: client_id={client_id}, redirect_uri={redirect_uri}")

    # Validate redirect_uri (security: prevent open redirect attacks)
    # Allows loopback callbacks, trusted IDE callback domains, and exact
    # callback URLs listed in OAUTH_TRUSTED_REDIRECT_URIS.
    redirect_validation = validate_redirect_uri(redirect_uri)
    if not redirect_validation.is_valid:
        error_params: list[tuple[str, str]] = [
            ("oauth_error_title", "OAuth Callback Rejected"),
            ("oauth_error_summary", redirect_validation.summary),
        ]
        for step in redirect_validation.next_steps:
            error_params.append(("oauth_next_steps", step))
        return RedirectResponse(
            url=f"/?{urlencode(error_params)}",
            status_code=302,
        )

    if response_type != "code":
        summary = f"Unsupported response_type '{response_type}'. This endpoint only supports OAuth authorization code flows."
        return RedirectResponse(
            url=f"/?{urlencode([('oauth_error_title', 'Unsupported Response Type'), ('oauth_error_summary', summary)])}",
            status_code=302,
        )

    if code_challenge_method != "S256":
        summary = f"Unsupported code_challenge_method '{code_challenge_method}'. This endpoint only supports S256."
        return RedirectResponse(
            url=f"/?{urlencode([('oauth_error_title', 'Unsupported PKCE Method'), ('oauth_error_summary', summary)])}",
            status_code=302,
        )

    # Redirect to frontend with OAuth params preserved
    # The frontend will detect these params and show the OAuth login form
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": response_type,
        "code_challenge": code_challenge,
        "code_challenge_method": code_challenge_method,
    }
    if state:
        params["state"] = state
    if scope is not None:
        params["scope"] = scope
    if resource is not None:
        params["resource"] = resource

    return RedirectResponse(url=f"/?{urlencode(params)}", status_code=302)


@app.post("/authorize", include_in_schema=False)
@limiter.limit(LOGIN_RATE_LIMIT)
async def authorize_post(
    request: Request,
    client_id: str = Form(...),
    redirect_uri: str = Form(...),
    response_type: str = Form(...),
    code_challenge: str = Form(...),
    code_challenge_method: str = Form("S256"),
    state: str = Form(""),
    scope: Optional[str] = Form(None),
    resource: Optional[str] = Form(None),
    username: str = Form(...),
    password: str = Form(...),
):
    """
    OAuth2 Authorization Endpoint - POST request handles login.
    Returns JSON with redirect_url on success (frontend navigates).
    Returns JSON error on failure.

    Rate limited to prevent brute-force attacks on OAuth login.
    """
    # Validate redirect_uri (security: prevent open redirect attacks)
    redirect_validation = validate_redirect_uri(redirect_uri)
    if not redirect_validation.is_valid:
        return JSONResponse(
            status_code=400,
            content=_oauth_redirect_error_payload(redirect_validation),
        )

    try:
        audience = await _normalize_mcp_resource(resource, request)
    except McpOAuthError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.error, "error_description": exc.description})
    except Exception:
        logger.exception("MCP resource normalization failed")
        return JSONResponse(status_code=400, content={"error": "invalid_target", "error_description": "Invalid MCP resource"})

    # Authenticate user
    result = await authenticate(username, password)

    if not result.success or not result.user_id:
        # Return JSON error for frontend to display
        return JSONResponse(status_code=401, content={"error": result.error or "Authentication failed"})

    db = await get_db()
    user = await db.user.find_unique(where={"id": result.user_id})
    if not user:
        return JSONResponse(status_code=401, content={"error": "User not found"})

    auth_methods = ["password"]
    mfa_verified = False
    if await mfa_needed_for_user(user):
        allowed_methods = await get_allowed_mfa_methods()
        enrolled_allowed = await user_allowed_enrolled_methods(user.id)
        if enrolled_allowed and await trusted_device_satisfies_mfa(user.id, request.cookies.get(MFA_TRUST_COOKIE_NAME)):
            auth_methods.append("mfa_trust")
            mfa_verified = True
        elif enrolled_allowed:
            return JSONResponse(
                content={
                    "mfa_required": True,
                    "mfa_methods": enrolled_allowed,
                    "mfa_preferred_method": await resolve_preferred_mfa_method(user, enrolled_allowed),
                    "mfa_challenge_token": create_pending_mfa_token(
                        user_id=result.user_id,
                        username=result.username or result.user_id,
                        role=result.role,
                        purpose="challenge",
                        security_generation=getattr(user, "securityGeneration", 0),
                    ),
                }
            )
        else:
            return JSONResponse(
                content={
                    "mfa_enrollment_required": True,
                    "mfa_enroll_methods": allowed_methods,
                    "mfa_challenge_token": create_pending_mfa_token(
                        user_id=result.user_id,
                        username=result.username or result.user_id,
                        role=result.role,
                        purpose="enroll",
                        security_generation=getattr(user, "securityGeneration", 0),
                    ),
                }
            )

    # Cleanup expired codes
    _cleanup_expired_auth_codes()

    # Generate authorization code
    code = secrets.token_urlsafe(32)

    # Store authorization code with PKCE challenge
    _auth_codes[code] = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "code_challenge": code_challenge,
        "user_id": result.user_id,
        "username": result.username,
        "role": result.role,
        "mfa_verified": mfa_verified,
        "auth_methods": auth_methods,
        "security_generation": getattr(user, "securityGeneration", 0),
        "resource": audience,
        "scope": (scope or "").strip(),
        "expires": time.time() + AUTH_CODE_EXPIRY,
    }

    username = result.username or result.user_id
    logger.info(f"OAuth2 authorization code issued for '{username}'")

    # Build redirect URL with authorization code
    redirect_url = build_oauth_redirect_url(redirect_uri, code, state)

    # Return JSON response - frontend will navigate to redirect_url
    # Cannot use RedirectResponse because fetch would try to follow it
    # and the OAuth callback server doesn't have CORS headers
    response = JSONResponse(content={"redirect_url": redirect_url})

    # Create session for the user (so they stay logged in to Ragtime)
    try:
        await issue_authenticated_session(
            response,
            user_id=result.user_id,
            username=username,
            role=result.role,
            user_agent=request.headers.get("User-Agent"),
            ip_address=request.client.host if request.client else None,
            mfa_verified=mfa_verified,
            auth_methods=auth_methods,
            security_generation=getattr(user, "securityGeneration", 0),
        )
    except AuthenticationInvalidatedError:
        return JSONResponse(status_code=401, content={"error": "Authentication is no longer valid"})

    return response


@app.post("/authorize/session", include_in_schema=False)
async def authorize_with_session(
    request: Request,
    client_id: str = Form(...),
    redirect_uri: str = Form(...),
    response_type: str = Form(...),
    code_challenge: str = Form(...),
    code_challenge_method: str = Form("S256"),
    state: str = Form(""),
    scope: Optional[str] = Form(None),
    resource: Optional[str] = Form(None),
):
    """
    OAuth2 Authorization using existing session.

    For already-authenticated users, this endpoint issues an auth code
    using their session cookie instead of requiring username/password.
    """
    # Validate redirect_uri (security: prevent open redirect attacks)
    redirect_validation = validate_redirect_uri(redirect_uri)
    if not redirect_validation.is_valid:
        return JSONResponse(
            status_code=400,
            content=_oauth_redirect_error_payload(redirect_validation),
        )

    try:
        audience = await _normalize_mcp_resource(resource, request)
    except McpOAuthError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.error, "error_description": exc.description})
    except Exception:
        logger.exception("MCP resource normalization failed")
        return JSONResponse(status_code=400, content={"error": "invalid_target", "error_description": "Invalid MCP resource"})

    # Extract session token from cookie
    session_cookie = request.cookies.get("ragtime_session")
    if not session_cookie:
        return JSONResponse(
            status_code=401,
            content={"error": "Not authenticated", "require_login": True},
        )

    # Validate session
    token_data, user = await validate_session_and_fetch_user(session_cookie)
    if not token_data:
        return JSONResponse(status_code=401, content={"error": "Session expired", "require_login": True})

    if not user:
        return JSONResponse(status_code=401, content={"error": "User not found", "require_login": True})

    # Cleanup expired codes
    _cleanup_expired_auth_codes()

    # Generate authorization code
    code = secrets.token_urlsafe(32)

    # Store authorization code with PKCE challenge
    _auth_codes[code] = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "code_challenge": code_challenge,
        "user_id": user.id,
        "username": user.username,
        "role": user.role,
        "mfa_verified": token_data.mfa_verified,
        "auth_methods": token_data.auth_methods,
        "security_generation": token_data.security_generation,
        "resource": audience,
        "scope": (scope or "").strip(),
        "expires": time.time() + AUTH_CODE_EXPIRY,
    }

    logger.info(
        "OAuth2 authorization code issued for '%s' via session "
        "(client_id=%s, redirect_uri=%s, %s)"
        % (
            user.username,
            client_id,
            redirect_uri,
            _oauth_request_context(request),
        )
    )

    # Build redirect URL with authorization code
    redirect_url = build_oauth_redirect_url(redirect_uri, code, state)

    # Return JSON with redirect URL (frontend will navigate)
    return JSONResponse(status_code=200, content={"redirect_url": redirect_url})


# =============================================================================
# OAuth2 Token Endpoint (RFC 6749 Section 3.2)
# =============================================================================


@app.get("/token", include_in_schema=False)
async def token_endpoint_get(request: Request):
    """Log unexpected browser-style token requests without changing behavior."""
    logger.warning("Unexpected OAuth token GET request received (%s)" % _oauth_request_context(request))
    response = JSONResponse(
        status_code=405,
        content={
            "detail": "Method Not Allowed. OAuth token exchange requires POST.",
        },
    )
    response.headers["Allow"] = "POST"
    return response


@app.post("/token", include_in_schema=False, response_model=OAuth2TokenResponse, response_model_exclude_none=True)
async def token_endpoint(
    request: Request,
    response: Response,
    grant_type: str = Form(...),
    username: Optional[str] = Form(default=None),
    password: Optional[str] = Form(default=None),
    totp_code: Optional[str] = Form(default=None),
    remember_device: bool = Form(default=False),
    code: Optional[str] = Form(default=None),
    code_verifier: Optional[str] = Form(default=None),
    redirect_uri: Optional[str] = Form(default=None),
    client_id: Optional[str] = Form(default=None),
    scope: Optional[str] = Form(default=None),
    resource: Optional[str] = Form(default=None),
    refresh_token: Optional[str] = Form(default=None),
):
    """
    OAuth2 Token Endpoint (RFC 6749 Section 3.2).

    Exchanges authorization codes for access tokens (authorization_code grant)
    or authenticates directly with credentials (password grant).

    Standard endpoint location at /token for OAuth2 client compatibility.
    Also available at /auth/oauth2/token for API consistency.
    """
    if grant_type == "authorization_code":
        logger.info(
            "OAuth2 token exchange requested (client_id=%s, redirect_uri=%s, %s)" % (client_id or "-", redirect_uri or "-", _oauth_request_context(request))
        )

    return await _oauth2_token_handler(
        request=request,
        response=response,
        grant_type=grant_type,
        username=username,
        password=password,
        totp_code=totp_code,
        remember_device=remember_device,
        code=code,
        code_verifier=code_verifier,
        redirect_uri=redirect_uri,
        client_id=client_id,
        scope=scope,
        resource=resource,
        refresh_token=refresh_token,
    )


@app.post("/revoke", include_in_schema=False)
@limiter.limit(LOGIN_RATE_LIMIT)
async def revoke_endpoint(
    request: Request,
    token: str = Form(...),
    client_id: Optional[str] = Form(default=None),
):
    """Compatibility alias for the interactive OAuth revocation endpoint."""
    return await _oauth2_revoke_handler(request=request, token=token, client_id=client_id)


def _share_reserved_roots() -> set[str]:
    return {
        "auth",
        "assets",
        "docs",
        "indexes",
        "mcp",
        "mcp-debug",
        "mcp-routes",
        "openapi.json",
        "redoc",
        "shared",
        "v1",
    }


def _oauth_redirect_error_payload(
    validation: RedirectUriValidationResult,
) -> dict[str, object]:
    error_message = validation.summary
    if validation.next_steps:
        error_message = f"{validation.summary} Next steps: {' '.join(validation.next_steps)}"
    payload: dict[str, object] = {"error": error_message}
    if validation.next_steps:
        payload["next_steps"] = list(validation.next_steps)
    return payload


async def _get_share_unlock_default_theme_pack() -> str:
    try:
        app_settings = await get_app_settings()
    except Exception as exc:
        logger.debug("Failed to load share unlock theme pack: %s", exc)
        return "default"
    return str(app_settings.get("default_theme_pack") or "default").strip() or "default"


async def _render_share_unlock_prompt(
    title: str,
    form_action: str,
    subtitle: str | None = None,
    owner_label: str | None = None,
    error: str | None = None,
    next_target: str | None = None,
) -> str:
    default_theme_pack = await _get_share_unlock_default_theme_pack()
    return render_share_unlock_prompt_html(
        title=title,
        form_action=form_action,
        subtitle=subtitle,
        owner_label=owner_label,
        error=error,
        next_target=next_target,
        default_theme_pack=default_theme_pack,
    )


async def _render_share_password_prompt(
    workspace_name: str | None,
    form_action: str,
    owner_label: str | None = None,
    error: str | None = None,
    next_target: str | None = None,
) -> str:
    return await _render_share_unlock_prompt(
        "Unlock shared workspace",
        form_action,
        workspace_name or "Shared workspace",
        owner_label,
        error,
        next_target,
    )


async def _render_share_token_password_prompt(
    workspace_name: str | None,
    form_action: str,
    error: str | None = None,
    next_target: str | None = None,
) -> str:
    return await _render_share_unlock_prompt(
        "Unlock shared workspace",
        form_action,
        workspace_name or "Shared workspace",
        error=error,
        next_target=next_target,
    )


def _share_slug_authorize_path(owner_username: str, share_slug: str) -> str:
    return f"/{quote(owner_username, safe='')}/{quote(share_slug, safe='')}/authorize"


def _share_token_authorize_path(share_token: str) -> str:
    return f"/shared/{quote(share_token, safe='')}/authorize"


def _share_request_target(request: Request) -> str:
    return request.url.path + (f"?{request.url.query}" if request.url.query else "")


def _normalize_share_next_target(next_target: str | None, fallback: str) -> str:
    candidate = str(next_target or "").strip()
    if not candidate or not candidate.startswith("/") or candidate.startswith("//"):
        return fallback
    return candidate


def _share_cookie_max_age(expires_at: datetime | None) -> int:
    if expires_at is None:
        return 60 * 30
    return max(60, int((expires_at - datetime.now(timezone.utc)).total_seconds()))


def _share_form_value(form: Any, key: str) -> str:
    if form is None:
        return ""
    try:
        value = form.get(key, "")
    except Exception:
        return ""
    return str(value or "").strip()


async def _share_current_user_from_request(request: Request):
    return await _share_current_user_from_token_source(request)


async def _share_current_user_from_websocket(websocket: WebSocket):
    return await _share_current_user_from_token_source(websocket)


async def _share_current_user_from_token_source(source: Request | WebSocket):
    _, user = await validate_session_and_fetch_user(source.cookies.get("ragtime_session"))
    return user


async def _proxy_shared_workspace_websocket(
    websocket: WebSocket,
    *,
    workspace_id: str,
    path: str,
) -> None:
    upstream_url = await userspace_runtime_service.build_shared_preview_upstream_url(
        workspace_id,
        path or "/",
        query=_sanitize_preview_query(websocket.url.query),
    )
    await _proxy_websocket_request(websocket, _to_websocket_url(upstream_url))


async def _shared_chat_shell_response() -> Response:
    vite_port = os.environ.get("RAGTIME_DEV_VITE_PORT", "")
    if len(vite_port) <= 5 and vite_port.isascii() and vite_port.isdecimal() and 1 <= int(vite_port) <= 65535:
        https = settings.enable_https
        scheme = "https" if https else "http"
        try:
            async with (
                asyncio.timeout(_DEV_VITE_FETCH_TIMEOUT_SECONDS),
                httpx.AsyncClient(timeout=_DEV_VITE_FETCH_TIMEOUT_SECONDS, follow_redirects=False, trust_env=False, verify=not https) as client,
            ):
                vite_response = await client.get(
                    f"{scheme}://127.0.0.1:{int(vite_port)}/index.html",
                    headers={"Accept": "*/*"},
                )
            if vite_response.status_code == 200:
                return HTMLResponse(vite_response.content)
        except (httpx.RequestError, TimeoutError) as exc:
            logger.debug("Vite shared chat shell unavailable: %s", exc)
    dist_index = DIST_DIR / "index.html"
    if dist_index.exists():
        return FileResponse(dist_index, media_type="text/html")
    return JSONResponse(
        status_code=503,
        content={"detail": "Frontend build not available for shared conversation"},
    )


def _should_record_public_share_entry(path: str) -> bool:
    return not str(path or "").strip("/")


async def _record_public_share_entry_hit(
    request: Request,
    *,
    route_kind: str,
    path: str,
    target_type: str,
    share_id: str,
    outcome: str,
    current_user: Any | None,
) -> None:
    if not _should_record_public_share_entry(path):
        return
    kwargs: dict[str, Any] = {
        "event_name": f"public_share_{route_kind}_hit",
        "metadata": {"route_kind": route_kind},
    }
    authenticated_user_id = str(getattr(current_user, "id", "") or "") or None
    if authenticated_user_id:
        kwargs["authenticated_user_id"] = authenticated_user_id

    async def _record() -> None:
        try:
            await userspace_service.record_public_share_hit(
                request,
                target_type,
                share_id,
                outcome,
                **kwargs,
            )
        except Exception:
            logger.exception(
                "Failed to record public share analytics hit: route_kind=%s target_type=%s share_id=%s outcome=%s path=%s",
                route_kind,
                target_type,
                share_id,
                outcome,
                request.url.path,
            )

    asyncio.create_task(_record())


async def _shared_launch_redirect_by_slug(
    owner_username: str,
    share_slug: str,
    request: Request,
    path: str,
):
    if owner_username in _share_reserved_roots():
        raise HTTPException(status_code=404, detail="Not found")

    current_user = await _share_current_user_from_request(request)
    share_auth_token = share_auth_token_from_request(
        request.headers,
        request.cookies,
        owner_username=owner_username,
        share_slug=share_slug,
    )
    try:
        target_type, share_record = await userspace_service._resolve_public_share_record_by_slug(
            owner_username,
            share_slug,
            include_owner=True,
            include_conversation=True,
        )
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=404, detail="Not found") from exc
        raise
    workspace_name, owner_display_name = userspace_service._share_prompt_metadata_from_record(share_record)
    share_id = str(getattr(share_record, "id", "") or "")
    if not share_id:
        raise HTTPException(status_code=404, detail="Not found")

    if target_type == "conversation":
        try:
            await userspace_service.authorize_shared_conversation_access_by_slug(
                owner_username,
                share_slug,
                current_user=current_user,
                share_auth_token=share_auth_token,
            )
        except HTTPException as exc:
            detail = str(exc.detail).lower() if isinstance(exc.detail, str) else ""
            is_password_error = exc.status_code == 401 and ("password required" in detail or "invalid password" in detail)
            if is_password_error and request.method == "GET":
                response = HTMLResponse(
                    await _render_share_password_prompt(
                        workspace_name,
                        _share_slug_authorize_path(owner_username, share_slug),
                        owner_display_name or owner_username,
                        "Invalid password" if "invalid password" in detail else None,
                        _share_request_target(request),
                    )
                )
                clear_share_auth_cookie(
                    response,
                    owner_username=owner_username,
                    share_slug=share_slug,
                )
                await _record_public_share_entry_hit(
                    request,
                    route_kind="slug",
                    path=path,
                    target_type=target_type,
                    share_id=share_id,
                    outcome="password_prompt",
                    current_user=current_user,
                )
                return response
            if exc.status_code in {401, 403} and request.method == "GET":
                await _record_public_share_entry_hit(
                    request,
                    route_kind="slug",
                    path=path,
                    target_type=target_type,
                    share_id=share_id,
                    outcome="unauthorized_shell",
                    current_user=current_user,
                )
                return await _shared_chat_shell_response()
            raise
        await _record_public_share_entry_hit(
            request,
            route_kind="slug",
            path=path,
            target_type=target_type,
            share_id=share_id,
            outcome="conversation_shell",
            current_user=current_user,
        )
        return await _shared_chat_shell_response()

    try:
        workspace_id = await userspace_service.resolve_shared_workspace_id_by_slug(
            owner_username,
            share_slug,
            current_user=current_user,
            share_auth_token=share_auth_token,
        )
    except HTTPException as exc:
        detail = str(exc.detail).lower() if isinstance(exc.detail, str) else ""
        is_password_error = exc.status_code == 401 and ("password required" in detail or "invalid password" in detail)
        if is_password_error and request.method == "GET":
            response = HTMLResponse(
                await _render_share_password_prompt(
                    workspace_name,
                    _share_slug_authorize_path(owner_username, share_slug),
                    owner_display_name or owner_username,
                    "Invalid password" if "invalid password" in detail else None,
                    _share_request_target(request),
                )
            )
            clear_share_auth_cookie(
                response,
                owner_username=owner_username,
                share_slug=share_slug,
            )
            await _record_public_share_entry_hit(
                request,
                route_kind="slug",
                path=path,
                target_type=target_type,
                share_id=share_id,
                outcome="password_prompt",
                current_user=current_user,
            )
            return response
        if exc.status_code in {401, 403} and request.method == "GET":
            await _record_public_share_entry_hit(
                request,
                route_kind="slug",
                path=path,
                target_type=target_type,
                share_id=share_id,
                outcome="unauthorized_shell",
                current_user=current_user,
            )
            return await _shared_chat_shell_response()
        raise

    # Redirect to preview origin subdomain.
    # Auth (password, group, etc.) was validated above by resolve_shared_workspace_id_by_slug.
    target_path = f"/{path}" if path else "/"
    query = _sanitize_preview_query(request.url.query)
    current_access_mode, _, _, _ = userspace_service._extract_share_access_state(share_record)
    launch = await userspace_runtime_service.issue_shared_preview_launch(
        workspace_id,
        control_plane_origin=get_external_origin(request),
        path=f"{target_path}?{query}" if query else target_path,
        owner_username=owner_username,
        share_slug=share_slug,
        subject_user_id=str(getattr(current_user, "id", "") or "") or None,
        share_access_mode=current_access_mode,
    )
    await _record_public_share_entry_hit(
        request,
        route_kind="slug",
        path=path,
        target_type=target_type,
        share_id=share_id,
        outcome="redirect",
        current_user=current_user,
    )
    return RedirectResponse(url=launch.preview_url, status_code=302)


async def _shared_launch_redirect_by_token(
    share_token: str,
    request: Request,
    path: str,
):
    current_user = await _share_current_user_from_request(request)
    share_auth_token = share_auth_token_from_request(
        request.headers,
        request.cookies,
        share_token=share_token,
    )
    try:
        target_type, share_record = await userspace_service._resolve_public_share_record_by_token(
            share_token,
            include_owner=True,
            include_conversation=True,
        )
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=404, detail="Not found") from exc
        raise
    workspace_name, _ = userspace_service._share_prompt_metadata_from_record(share_record)
    share_id = str(getattr(share_record, "id", "") or "")
    if not share_id:
        raise HTTPException(status_code=404, detail="Not found")

    if target_type == "conversation":
        try:
            await userspace_service.authorize_shared_conversation_access(
                share_token,
                current_user=current_user,
                share_auth_token=share_auth_token,
            )
        except HTTPException as exc:
            detail = str(exc.detail).lower() if isinstance(exc.detail, str) else ""
            is_password_error = exc.status_code == 401 and ("password required" in detail or "invalid password" in detail)
            if is_password_error and request.method == "GET":
                response = HTMLResponse(
                    await _render_share_token_password_prompt(
                        workspace_name,
                        _share_token_authorize_path(share_token),
                        "Invalid password" if "invalid password" in detail else None,
                        _share_request_target(request),
                    )
                )
                clear_share_auth_cookie(
                    response,
                    share_token=share_token,
                )
                await _record_public_share_entry_hit(
                    request,
                    route_kind="token",
                    path=path,
                    target_type=target_type,
                    share_id=share_id,
                    outcome="password_prompt",
                    current_user=current_user,
                )
                return response
            if exc.status_code in {401, 403} and request.method == "GET":
                await _record_public_share_entry_hit(
                    request,
                    route_kind="token",
                    path=path,
                    target_type=target_type,
                    share_id=share_id,
                    outcome="unauthorized_shell",
                    current_user=current_user,
                )
                return await _shared_chat_shell_response()
            raise
        await _record_public_share_entry_hit(
            request,
            route_kind="token",
            path=path,
            target_type=target_type,
            share_id=share_id,
            outcome="conversation_shell",
            current_user=current_user,
        )
        return await _shared_chat_shell_response()

    try:
        workspace_id = await userspace_service.resolve_shared_workspace_id(
            share_token,
            current_user=current_user,
            share_auth_token=share_auth_token,
        )
    except HTTPException as exc:
        detail = str(exc.detail).lower() if isinstance(exc.detail, str) else ""
        is_password_error = exc.status_code == 401 and ("password required" in detail or "invalid password" in detail)
        if is_password_error and request.method == "GET":
            response = HTMLResponse(
                await _render_share_token_password_prompt(
                    workspace_name,
                    _share_token_authorize_path(share_token),
                    "Invalid password" if "invalid password" in detail else None,
                    _share_request_target(request),
                )
            )
            clear_share_auth_cookie(
                response,
                share_token=share_token,
            )
            await _record_public_share_entry_hit(
                request,
                route_kind="token",
                path=path,
                target_type=target_type,
                share_id=share_id,
                outcome="password_prompt",
                current_user=current_user,
            )
            return response
        if exc.status_code in {401, 403} and request.method == "GET":
            await _record_public_share_entry_hit(
                request,
                route_kind="token",
                path=path,
                target_type=target_type,
                share_id=share_id,
                outcome="unauthorized_shell",
                current_user=current_user,
            )
            return await _shared_chat_shell_response()
        raise

    # Redirect to preview origin subdomain.
    # Auth (password, group, etc.) was validated above by resolve_shared_workspace_id.
    target_path = f"/{path}" if path else "/"
    query = _sanitize_preview_query(request.url.query)
    current_access_mode, _, _, _ = userspace_service._extract_share_access_state(share_record)
    launch = await userspace_runtime_service.issue_shared_preview_launch(
        workspace_id,
        control_plane_origin=get_external_origin(request),
        path=f"{target_path}?{query}" if query else target_path,
        share_token=share_token,
        subject_user_id=str(getattr(current_user, "id", "") or "") or None,
        share_access_mode=current_access_mode,
    )
    await _record_public_share_entry_hit(
        request,
        route_kind="token",
        path=path,
        target_type=target_type,
        share_id=share_id,
        outcome="redirect",
        current_user=current_user,
    )
    return RedirectResponse(url=launch.preview_url, status_code=302)


@app.post(
    "/shared/{share_token}/authorize",
    include_in_schema=False,
)
@limiter.limit(SHARE_AUTH_RATE_LIMIT)
async def userspace_share_token_authorize(share_token: str, request: Request):
    current_user = await _share_current_user_from_request(request)
    workspace_name, _ = await userspace_service.get_share_prompt_metadata_by_token(
        share_token,
    )
    target_type = await userspace_service.resolve_public_share_target_by_token(share_token)
    if target_type == "unknown":
        raise HTTPException(status_code=404, detail="Not found")
    fallback_target = f"/shared/{quote(share_token, safe='')}"
    try:
        form = await request.form()
    except Exception:
        form = None

    share_password = _share_form_value(form, "share_password")
    next_target = _normalize_share_next_target(
        _share_form_value(form, "next"),
        fallback_target,
    )
    if not share_password:
        return HTMLResponse(
            await _render_share_token_password_prompt(
                workspace_name,
                _share_token_authorize_path(share_token),
                "Password is required",
                next_target,
            ),
            status_code=400,
        )

    try:
        if target_type == "conversation":
            authorization = await userspace_service.authorize_shared_conversation_access(
                share_token,
                current_user=current_user,
                password=share_password,
            )
        else:
            authorization = await userspace_service.authorize_shared_workspace_access(
                share_token,
                current_user=current_user,
                password=share_password,
            )
    except HTTPException as exc:
        detail = str(exc.detail) if isinstance(exc.detail, str) else "Invalid password"
        error_response = HTMLResponse(
            await _render_share_token_password_prompt(
                workspace_name,
                _share_token_authorize_path(share_token),
                detail,
                next_target,
            ),
            status_code=exc.status_code,
        )
        clear_share_auth_cookie(error_response, share_token=share_token)
        return error_response

    redirect_response = RedirectResponse(url=next_target, status_code=303)
    if share_auth_token := authorization.get("share_auth_token"):
        set_share_auth_cookie(
            redirect_response,
            share_auth_token,
            max_age=_share_cookie_max_age(authorization.get("expires_at")),
            secure=settings.session_cookie_secure,
            share_token=share_token,
        )
    return redirect_response


@app.api_route(
    "/shared/{share_token}",
    methods=["GET"],
    include_in_schema=False,
)
async def userspace_share_token_path(share_token: str, request: Request):
    return await _shared_launch_redirect_by_token(share_token, request, "")


@app.api_route(
    "/shared/{share_token}/{path:path}",
    methods=_SHARE_PROXY_METHODS,
    include_in_schema=False,
)
async def userspace_share_token_path_with_suffix(
    share_token: str,
    path: str,
    request: Request,
):
    return await _shared_launch_redirect_by_token(share_token, request, path)


@app.post(
    "/{owner_username}/{share_slug}/authorize",
    include_in_schema=False,
)
@limiter.limit(SHARE_AUTH_RATE_LIMIT)
async def userspace_share_slug_authorize(
    owner_username: str,
    share_slug: str,
    request: Request,
):
    if owner_username in _share_reserved_roots():
        raise HTTPException(status_code=404, detail="Not found")

    current_user = await _share_current_user_from_request(request)
    workspace_name, owner_display_name = await userspace_service.get_share_prompt_metadata_by_slug(
        owner_username,
        share_slug,
    )
    target_type = await userspace_service.resolve_public_share_target_by_slug(
        owner_username,
        share_slug,
    )
    if target_type == "unknown":
        raise HTTPException(status_code=404, detail="Not found")
    fallback_target = f"/{quote(owner_username, safe='')}/{quote(share_slug, safe='')}"
    try:
        form = await request.form()
    except Exception:
        form = None

    share_password = _share_form_value(form, "share_password")
    next_target = _normalize_share_next_target(
        _share_form_value(form, "next"),
        fallback_target,
    )
    if not share_password:
        return HTMLResponse(
            await _render_share_password_prompt(
                workspace_name,
                _share_slug_authorize_path(owner_username, share_slug),
                owner_display_name or owner_username,
                "Password is required",
                next_target,
            ),
            status_code=400,
        )

    try:
        if target_type == "conversation":
            authorization = await userspace_service.authorize_shared_conversation_access_by_slug(
                owner_username,
                share_slug,
                current_user=current_user,
                password=share_password,
            )
        else:
            authorization = await userspace_service.authorize_shared_workspace_access_by_slug(
                owner_username,
                share_slug,
                current_user=current_user,
                password=share_password,
            )
    except HTTPException as exc:
        detail = str(exc.detail) if isinstance(exc.detail, str) else "Invalid password"
        error_response = HTMLResponse(
            await _render_share_password_prompt(
                workspace_name,
                _share_slug_authorize_path(owner_username, share_slug),
                owner_display_name or owner_username,
                detail,
                next_target,
            ),
            status_code=exc.status_code,
        )
        clear_share_auth_cookie(
            error_response,
            owner_username=owner_username,
            share_slug=share_slug,
        )
        return error_response

    redirect_response = RedirectResponse(url=next_target, status_code=303)
    if share_auth_token := authorization.get("share_auth_token"):
        set_share_auth_cookie(
            redirect_response,
            share_auth_token,
            max_age=_share_cookie_max_age(authorization.get("expires_at")),
            secure=settings.session_cookie_secure,
            owner_username=owner_username,
            share_slug=share_slug,
        )
    return redirect_response


@app.api_route(
    "/{owner_username}/{share_slug}",
    methods=["GET"],
    include_in_schema=False,
)
async def userspace_share_root_proxy(owner_username: str, share_slug: str, request: Request):
    return await _shared_launch_redirect_by_slug(owner_username, share_slug, request, "")


@app.api_route(
    "/{owner_username}/{share_slug}/{path:path}",
    methods=_SHARE_PROXY_METHODS,
    include_in_schema=False,
)
async def userspace_share_path_proxy(
    owner_username: str,
    share_slug: str,
    path: str,
    request: Request,
):
    return await _shared_launch_redirect_by_slug(owner_username, share_slug, request, path)


@app.websocket(
    "/shared/{share_token}",
)
async def userspace_share_token_websocket_root(share_token: str, websocket: WebSocket):
    current_user = await _share_current_user_from_websocket(websocket)
    share_auth_token = share_auth_token_from_request(
        websocket.headers,
        websocket.cookies,
        share_token=share_token,
    )
    workspace_id = await userspace_service.resolve_shared_workspace_id(
        share_token,
        current_user=current_user,
        share_auth_token=share_auth_token,
    )
    await _proxy_shared_workspace_websocket(
        websocket,
        workspace_id=workspace_id,
        path="",
    )


@app.websocket(
    "/shared/{share_token}/{path:path}",
)
async def userspace_share_token_websocket_path(
    share_token: str,
    path: str,
    websocket: WebSocket,
):
    current_user = await _share_current_user_from_websocket(websocket)
    share_auth_token = share_auth_token_from_request(
        websocket.headers,
        websocket.cookies,
        share_token=share_token,
    )
    workspace_id = await userspace_service.resolve_shared_workspace_id(
        share_token,
        current_user=current_user,
        share_auth_token=share_auth_token,
    )
    await _proxy_shared_workspace_websocket(
        websocket,
        workspace_id=workspace_id,
        path=path,
    )


@app.websocket(
    "/{owner_username}/{share_slug}",
)
async def userspace_share_slug_websocket_root(
    owner_username: str,
    share_slug: str,
    websocket: WebSocket,
):
    if owner_username in _share_reserved_roots():
        await websocket.close(code=4404)
        return
    current_user = await _share_current_user_from_websocket(websocket)
    share_auth_token = share_auth_token_from_request(
        websocket.headers,
        websocket.cookies,
        owner_username=owner_username,
        share_slug=share_slug,
    )
    workspace_id = await userspace_service.resolve_shared_workspace_id_by_slug(
        owner_username,
        share_slug,
        current_user=current_user,
        share_auth_token=share_auth_token,
    )
    await _proxy_shared_workspace_websocket(
        websocket,
        workspace_id=workspace_id,
        path="",
    )


@app.websocket(
    "/{owner_username}/{share_slug}/{path:path}",
)
async def userspace_share_slug_websocket_path(
    owner_username: str,
    share_slug: str,
    path: str,
    websocket: WebSocket,
):
    if owner_username in _share_reserved_roots():
        await websocket.close(code=4404)
        return
    current_user = await _share_current_user_from_websocket(websocket)
    share_auth_token = share_auth_token_from_request(
        websocket.headers,
        websocket.cookies,
        owner_username=owner_username,
        share_slug=share_slug,
    )
    workspace_id = await userspace_service.resolve_shared_workspace_id_by_slug(
        owner_username,
        share_slug,
        current_user=current_user,
        share_auth_token=share_auth_token,
    )
    await _proxy_shared_workspace_websocket(
        websocket,
        workspace_id=workspace_id,
        path=path,
    )


# Root endpoint - serve Indexer UI or API info
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    """Serve the Indexer UI at root, or return API info if UI not available."""
    dist_index = DIST_DIR / "index.html"

    # In production, serve the built React app
    if dist_index.exists():
        return FileResponse(dist_index, media_type="text/html")

    # Fallback to API info
    return JSONResponse(
        {
            "name": "Ragtime RAG API",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug_mode,
    )
