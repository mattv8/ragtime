"""Compose the shared application for the private desktop service."""

import asyncio
import json
import secrets
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict

from ragtime.core.database import db_lifespan, get_db
from ragtime.core.encryption import encryption_key_mismatch_detected
from ragtime.core.generation_policy import generation_context
from ragtime.core.model_providers import LLM_PROVIDER_NAMES
from ragtime.core.profiles import PROFILE_VERSION, LaunchContext, desktop_database_url, desktop_launch
from ragtime.core.security import get_current_user, get_current_user_optional, require_admin
from ragtime.desktop_agent_settings import router as agent_settings_router
from ragtime.desktop_claude_auth import DesktopClaudeAuth
from ragtime.desktop_claude_auth import router as claude_auth_router
from ragtime.desktop_company import paired_servers_router
from ragtime.desktop_connections import Connections
from ragtime.desktop_connections import router as connections_router
from ragtime.desktop_data import recover_openai_profile
from ragtime.desktop_data import router as data_router
from ragtime.desktop_db_types import AuthProvider, User, UserRole
from ragtime.desktop_device_auth import desktop_device_auth_lifetime
from ragtime.desktop_device_auth import router as device_auth_router
from ragtime.desktop_folder_drafts import draft_router
from ragtime.desktop_folders import DesktopFolders
from ragtime.desktop_folders import router as folder_router
from ragtime.desktop_generations import saved_device
from ragtime.desktop_git_sources import DesktopGitSources, git_draft_router, git_router
from ragtime.desktop_mcp import McpConnections
from ragtime.desktop_mcp_routes import McpOperations
from ragtime.desktop_mcp_routes import router as mcp_router
from ragtime.desktop_tools import DesktopTools
from ragtime.desktop_tools import router as tools_router
from ragtime.desktop_transport import DesktopTransport
from ragtime.indexer.background_tasks import background_task_service
from ragtime.indexer.chat_attachments import cleanup_expired_chat_attachments
from ragtime.indexer.repository import repository
from ragtime.indexer.routes import router as indexer_router
from ragtime.rag import rag
from ragtime.skills.routes import router as instruction_skills_router
from ragtime.tools.ragtime_connection import PairedServersManager

if TYPE_CHECKING:
    from ragtime.desktop import ActivationFence
    from ragtime.desktop_storage import DesktopSession

_OWNER_USERNAME = "local:desktop-owner"

_CHAT_ROUTES = frozenset(
    {
        ("GET", "/indexes/conversations"),
        ("POST", "/indexes/conversations"),
        ("GET", "/indexes/conversations/count"),
        ("GET", "/indexes/conversations/summaries"),
        ("POST", "/indexes/conversations/branches/search"),
        ("GET", "/indexes/conversations/{conversation_id}"),
        ("DELETE", "/indexes/conversations/{conversation_id}"),
        ("GET", "/indexes/conversations/{conversation_id}/latest-exchange"),
        ("GET", "/indexes/conversations/{conversation_id}/message-window"),
        ("GET", "/indexes/conversations/{conversation_id}/messages/{message_index}"),
        ("PATCH", "/indexes/conversations/{conversation_id}/title"),
        ("PATCH", "/indexes/conversations/{conversation_id}/model"),
        ("PATCH", "/indexes/conversations/{conversation_id}/tool-output-mode"),
        ("POST", "/indexes/conversations/{conversation_id}/truncate"),
        ("POST", "/indexes/conversations/{conversation_id}/compact"),
        ("PATCH", "/indexes/conversations/{conversation_id}/compaction-marker"),
        ("GET", "/indexes/conversations/{conversation_id}/branches"),
        ("POST", "/indexes/conversations/{conversation_id}/branches"),
        ("GET", "/indexes/conversations/{conversation_id}/branch-points"),
        ("POST", "/indexes/conversations/{conversation_id}/branches/edit-resend"),
        ("POST", "/indexes/conversations/{conversation_id}/branches/switch"),
        ("POST", "/indexes/conversations/{conversation_id}/branches/release"),
        ("DELETE", "/indexes/conversations/{conversation_id}/branches/{branch_id}"),
        ("POST", "/indexes/conversations/{conversation_id}/attachments"),
        ("POST", "/indexes/conversations/{conversation_id}/messages/background"),
        ("GET", "/indexes/conversations/{conversation_id}/queue"),
        ("POST", "/indexes/conversations/{conversation_id}/queue"),
        ("DELETE", "/indexes/conversations/{conversation_id}/queue/{item_id}"),
        ("POST", "/indexes/conversations/{conversation_id}/queue/dispatch"),
        ("GET", "/indexes/conversations/{conversation_id}/task"),
        ("GET", "/indexes/conversations/{conversation_id}/task-state"),
        ("GET", "/indexes/conversations/{conversation_id}/interrupted-task"),
        ("GET", "/indexes/conversations/{conversation_id}/events"),
        ("GET", "/indexes/chat/available-models"),
        ("GET", "/indexes/chat/model-preferences"),
        ("GET", "/indexes/tasks/{task_id}"),
        ("GET", "/indexes/tasks/{task_id}/stream"),
        ("POST", "/indexes/tasks/{task_id}/cancel"),
    }
)

_TOOL_ROUTES = frozenset(
    {
        ("GET", "/indexes/tools"),
        ("POST", "/indexes/tools"),
        ("POST", "/indexes/tools/reorder"),
        ("GET", "/indexes/tools/{tool_id}"),
        ("PUT", "/indexes/tools/{tool_id}"),
        ("DELETE", "/indexes/tools/{tool_id}"),
        ("POST", "/indexes/tools/{tool_id}/toggle"),
        ("POST", "/indexes/tools/import"),
        ("POST", "/indexes/tools/{tool_id}/export"),
        ("POST", "/indexes/tools/{tool_id}/clear-undecryptable-credentials"),
        ("GET", "/indexes/tool-groups"),
        ("POST", "/indexes/tool-groups"),
        ("POST", "/indexes/tool-groups/reorder"),
        ("PUT", "/indexes/tool-groups/{group_id}"),
        ("DELETE", "/indexes/tool-groups/{group_id}"),
        ("POST", "/indexes/tools/test"),
        ("POST", "/indexes/tools/{tool_id}/test"),
        ("GET", "/indexes/tools/heartbeat"),
        ("POST", "/indexes/tools/postgres/discover"),
        ("POST", "/indexes/tools/mysql/discover"),
        ("POST", "/indexes/tools/mssql/discover"),
        ("POST", "/indexes/tools/ssh/generate-keypair"),
        ("POST", "/indexes/filesystem/ssh/browse"),
        ("POST", "/indexes/tools/http-api/openapi/normalize"),
        ("GET", "/indexes/tools/{tool_id}/http-api-edit-config"),
        ("POST", "/indexes/tools/http-api/oauth/discover"),
        ("POST", "/indexes/tools/http-api/oauth/start"),
        ("POST", "/indexes/tools/http-api/oauth/poll"),
    }
)

_SKILL_ROUTES = frozenset(
    {
        ("GET", "/indexes/tools/{tool_id}/skill-proposals"),
        ("GET", "/indexes/tools/{tool_id}/skills"),
        ("POST", "/indexes/tools/{tool_id}/skills"),
        ("PUT", "/indexes/tools/{tool_id}/skills/order"),
        ("POST", "/indexes/tools/{tool_id}/skills/copy"),
        ("PUT", "/indexes/tools/{tool_id}/skills/{skill_id}"),
        ("DELETE", "/indexes/tools/{tool_id}/skills/{skill_id}"),
        ("GET", "/indexes/tools/{tool_id}/skills/builtin"),
        ("GET", "/indexes/skills/summary"),
    }
)


class DesktopAppearance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    theme_pack: str | None = None


class Activation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    launch_id: str


async def _initialize_owner(*, existing: bool = False) -> User:
    db = await get_db()
    if existing:
        owner = await db.user.find_unique(where={"username": _OWNER_USERNAME})
        if owner is None or not await db.appsettings.find_unique(where={"id": "default"}):
            raise RuntimeError("Desktop owner or settings are missing")
    else:
        owner = await db.user.upsert(
            where={"username": _OWNER_USERNAME},
            data={
                "create": {
                    "username": _OWNER_USERNAME,
                    "authProvider": AuthProvider.local,
                    "role": UserRole.user,
                    "displayName": "Local owner",
                    "userspaceGenerationEnabled": False,
                },
                "update": {},
            },
        )
    if owner.authProvider != "local" or owner.role != "user" or owner.passwordHash is not None:
        raise RuntimeError("Invalid desktop owner")
    return owner


def _validate_attachments(profile: Path, owner: str) -> None:
    directory = profile / "data" / "_tmp" / "chat_attachments"
    for entry in directory.glob("*/metadata.json"):
        metadata = json.loads(entry.read_bytes())
        name = metadata["stored_name"]
        if (
            entry.is_symlink()
            or entry.parent.is_symlink()
            or metadata["attachment_id"] != entry.parent.name
            or metadata["user_id"] != owner
            or Path(name).name != name
            or not name.startswith("source.")
        ):
            raise ValueError("Invalid stored attachment")
        file = entry.parent / name
        if file.is_symlink() or not file.is_file() or file.stat().st_size != metadata["size_bytes"]:
            raise ValueError("Missing stored attachment")


async def _validate_candidate(app: FastAPI, context: LaunchContext) -> None:
    state = app.state
    await state.folders.list_folders()
    await repository.list_tool_configs()
    if encryption_key_mismatch_detected():
        raise ValueError("Cannot verify saved tool credentials")
    await asyncio.to_thread(_validate_attachments, context.profile_root, state.desktop_owner.id)
    db = await get_db()
    await db.query_raw("SELECT id, title, jsonb_array_length(messages) FROM conversations ORDER BY updated_at DESC LIMIT 1")
    await db.query_raw("SELECT ordinal, source_hash FROM desktop_folder_chunks LIMIT 1")


async def _start_maintenance(app: FastAPI) -> None:
    if not app.state.maintenance_started:
        await cleanup_expired_chat_attachments()
        await background_task_service.start_chat()
        app.state.maintenance_started = True


async def _owner(request: Request) -> AsyncIterator[User]:
    owner: User | None = getattr(request.app.state, "desktop_owner", None)
    if owner is None:
        raise HTTPException(status_code=503, detail="Desktop storage is not ready")
    tools = request.app.state.desktop_tools
    conversation_id = request.path_params.get("conversation_id")
    if task_id := request.path_params.get("task_id"):
        task = await repository.get_chat_task(task_id)
        if not task:
            raise HTTPException(404, "Task unavailable")
        conversation_id = task.conversation_id
    if conversation_id and not await tools.verify_history(conversation_id):
        raise HTTPException(status_code=403, detail="Reconnect the original account to access this chat")
    request.state.desktop_conversation = conversation_id
    with generation_context("chat", owner.id):
        yield owner


@asynccontextmanager
async def _desktop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(db_lifespan())
        context = desktop_launch()
        if context is None:
            raise RuntimeError("Desktop profile was not initialized")
        # Registers this profile as the only Claude executable resolver before any startup resolution.
        claude = DesktopClaudeAuth(context.profile_root)
        app.state.claude_code_auth = claude
        app.state.folders = DesktopFolders(
            context.profile_root,
            context.payload_root,
            desktop_database_url(),
            protected_roots=app.state.protected_roots,
            original_root=app.state.original_root,
            saved_device=saved_device(app.state.original_root),
        )
        stack.push_async_callback(app.state.folders.close)
        app.state.git_sources = DesktopGitSources(context.profile_root, app.state.folders)
        app.state.folders.attach_git_sources(app.state.git_sources)
        stack.push_async_callback(app.state.git_sources.close)
        # Pushed after the profile store so it stops logins before the store closes; chats stop earlier still.
        stack.push_async_callback(claude.close)
        storage = app.state.storage_session
        app.state.desktop_owner = await _initialize_owner(existing=storage is not None and storage.mode != "first")
        app.state.transfer_lock = asyncio.Lock()
        app.state.active_writers = 0
        app.state.restart_required = False
        app.state.connections = Connections(context.profile_root)
        app.state.desktop_tools = DesktopTools(
            app.state.desktop_owner.id,
            app.state.folders,
            app.state.connections,
            context.profile_root,
            git_sources=app.state.git_sources,
        )
        mcp = McpConnections(context.profile_root)
        stack.callback(mcp.close)
        operations = McpOperations(mcp)
        stack.push_async_callback(operations.close)
        app.state.mcp_operations = operations
        app.state.desktop_tools.mcp = mcp
        await stack.enter_async_context(desktop_device_auth_lifetime(app))
        outbound = await stack.enter_async_context(httpx.AsyncClient(timeout=20, trust_env=False, follow_redirects=False))
        tools = app.state.desktop_tools
        paired_servers = PairedServersManager(
            outbound,
            context.profile_root,
            on_server_changed=tools.on_paired_server_changed,
            on_catalog_reconciled=tools.reconcile_server_choices,
            on_server_writes_revoked=tools.revoke_server_writes,
        )
        tools.paired_servers = paired_servers
        stack.push_async_callback(paired_servers.close)
        await paired_servers.start_background_sync()
        rag.desktop_tools = app.state.desktop_tools
        if sys.platform == "win32":
            from ragtime.solidworks.desktop import DesktopSolidworksService

            engineering = DesktopSolidworksService(context.payload_root, context.profile_root)
            app.state.desktop_tools.engineering = engineering
            stack.push_async_callback(engineering.close)
        settings = await repository.get_settings()
        if settings.llm_provider == "openai_compatible" and settings.openai_compatible_api_key:
            await asyncio.to_thread(recover_openai_profile, desktop_database_url())
        await rag.initialize()
        if storage is not None:
            app.state.connections.list()
            if encryption_key_mismatch_detected():
                raise RuntimeError("Desktop key verification failed")
            if storage.mode == "first":
                await storage.confirm_owner_ready()
        if app.state.pending_activation:
            await _validate_candidate(app, context)
        stack.push_async_callback(background_task_service.stop)
        if not app.state.pending_activation:
            await _start_maintenance(app)
        app.state.quiescing = False
        yield


def _owner_view(owner: User) -> dict[str, str | bool | None]:
    return {
        "id": owner.id,
        "username": "local-owner",
        "display_name": owner.displayName,
        "email": None,
        "role": "user",
        "auth_provider": "local",
        "theme_pack": owner.themePack,
        "chat_enabled_effective": True,
        "userspace_generation_enabled_effective": False,
    }


def _admitted_router(source: APIRouter, expected: frozenset[tuple[str, str]], name: str) -> APIRouter:
    """Copy only the expected routes. Route objects keep the source router's dependencies, such as require_admin."""
    admitted = APIRouter()
    found: set[tuple[str, str]] = set()
    for route in source.routes:
        if not isinstance(route, APIRoute):
            continue
        operations = {(method, route.path) for method in route.methods or ()}
        if operations and operations <= expected:
            found.update(operations)
            admitted.routes.append(route)
    if found != expected:
        raise RuntimeError(f"The desktop {name} route contract has changed")
    return admitted


def _attach_admitted_routes(app: FastAPI) -> None:
    app.include_router(_admitted_router(indexer_router, _CHAT_ROUTES, "chat"))
    app.include_router(_admitted_router(indexer_router, _TOOL_ROUTES, "tool"))
    app.include_router(_admitted_router(instruction_skills_router, _SKILL_ROUTES, "skill"))


def create_desktop_app(
    context: LaunchContext,
    port: int,
    *,
    storage_session: "DesktopSession | None" = None,
    original_root: Path | None = None,
    activation_fence: "ActivationFence | None" = None,
) -> FastAPI:
    if desktop_launch() is not context:
        raise RuntimeError("Desktop application needs the selected launch context")
    from ragtime.desktop_providers import router as provider_router  # inline-import: keep

    app = FastAPI(lifespan=_desktop_lifespan, docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    original = original_root or context.profile_root
    app.state.original_root = original
    roots = {original, context.profile_root, context.payload_root}
    if original.parent.name == "com.ragtime.desktop" or original.parent.name.startswith("com.ragtime.desktop."):
        roots.add(original.parent)
    app.state.protected_roots = tuple(root.resolve() for root in roots)
    app.state.storage_session = storage_session
    app.state.startup_mode = storage_session.mode if storage_session else "ordinary"
    app.state.pending_activation = app.state.startup_mode == "upgrade"
    if app.state.pending_activation and (activation_fence is None or storage_session is None or storage_session.activation_guard != activation_fence.commit):
        raise RuntimeError("An upgrade requires a live native owner")
    app.state.activation_fence = activation_fence
    app.state.maintenance_started = False
    app.state.activation_lock = asyncio.Lock()
    app.state.launch_id = secrets.token_hex(24)
    app.add_middleware(DesktopTransport, port=port, token=context.launch_token)
    app.dependency_overrides[get_current_user] = _owner
    app.dependency_overrides[get_current_user_optional] = _owner
    app.dependency_overrides[require_admin] = _owner

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid desktop request"}, status_code=422)

    @app.get("/health")
    async def health(request: Request) -> dict[str, str]:
        db = await get_db()
        await db.query_raw("SELECT 1")
        return {"status": "healthy" if getattr(request.app.state, "desktop_owner", None) else "initializing"}

    @app.get("/desktop/activity")
    async def activity(request: Request) -> dict:
        state = request.app.state
        return {
            "mode": state.startup_mode,
            "pending": state.pending_activation,
            "launch_id": state.launch_id,
            "transfer": state.transfer_lock.locked(),
            "writers": state.active_writers,
            "chat": bool(background_task_service._running_tasks or background_task_service._detached_completion_handlers),
            "scan": state.folders.scanning,
            "restart": state.restart_required,
            "locked": state.desktop_tools.locked_chats(),
        }

    @app.post("/desktop/activate")
    async def activate(request: Request, acknowledgement: Activation) -> dict:
        state = request.app.state
        async with state.activation_lock:
            if state.quiescing or state.startup_mode != "upgrade" or acknowledgement.launch_id != state.launch_id:
                raise HTTPException(409, "This startup is no longer awaiting confirmation")
            if state.pending_activation:
                if not state.activation_fence.allowed():
                    raise HTTPException(409, "The desktop readiness window closed")
                try:
                    await state.storage_session.activate()
                except TimeoutError:
                    raise HTTPException(409, "The desktop readiness window closed") from None
                state.pending_activation = False
                state.restart_required = True
                try:
                    await _start_maintenance(request.app)
                except Exception:
                    raise HTTPException(503, "Restart Ragtime to complete startup") from None
                state.restart_required = False
            return {"active": True}

    @app.post("/desktop/quiesce")
    @app.post("/desktop/stop")
    async def quiesce(request: Request) -> dict:
        active = await activity(request)
        if active["transfer"] or request.app.state.activation_lock.locked():
            raise HTTPException(423, "Wait for the current data transfer to finish")
        if request.url.path != "/desktop/stop" and any(active[key] for key in ("writers", "chat", "scan")):
            raise HTTPException(409, "Ragtime is still working")
        request.app.state.quiescing = True
        if request.app.state.activation_fence is not None:
            request.app.state.activation_fence.close()
        background_task_service._shutdown = True
        return {"quiescent": True}

    @app.get("/desktop/profile")
    async def profile() -> dict:
        return {
            "version": PROFILE_VERSION,
            "platform": sys.platform,
            "views": ["chat", "indexer", "tools", "settings"],
            "capabilities": ["chat", "attachments", "branches", "folders", "connections", "company", "mcp"],
            "providers": list(LLM_PROVIDER_NAMES),
            "toolModes": ["postgres", "mysql", "mssql", "http", "ssh", "odoo"] + (["solidworks", "pdm"] if sys.platform == "win32" else []),
            "notices": [],
            "defaults": {"themePack": "modern", "webglBackground": False},
        }

    @app.get("/auth/status")
    async def local_status() -> dict:
        return {
            "authenticated": True,
            "ldap_configured": False,
            "local_admin_enabled": False,
            "debug_mode": False,
            "api_key_configured": False,
            "session_cookie_secure": False,
            "allowed_origins_open": False,
            "auth_methods": [],
            "server_name": "Ragtime Desktop",
            "default_theme_pack": "modern",
            "authenticated_webgl_background_enabled": False,
            "chat_enabled": True,
            "userspace_generation_enabled": False,
        }

    @app.get("/auth/me")
    async def current_owner(request: Request) -> dict:
        return _owner_view(request.app.state.desktop_owner)

    @app.patch("/auth/me")
    async def update_owner(request: Request, preferences: DesktopAppearance) -> dict:
        if preferences.theme_pack not in (None, "default", "modern", "serif"):
            raise HTTPException(status_code=422, detail="Unknown theme pack")
        db = await get_db()
        owner = await db.user.update(where={"id": request.app.state.desktop_owner.id}, data={"themePack": preferences.theme_pack})
        if owner is None:
            raise HTTPException(status_code=503, detail="Desktop owner is unavailable")
        request.app.state.desktop_owner = owner
        return _owner_view(owner)

    _attach_admitted_routes(app)
    app.include_router(provider_router)
    # Claude's fixed-path routes come first: the generic device router matches any /{provider} segment.
    app.include_router(claude_auth_router)
    app.include_router(device_auth_router)
    app.include_router(agent_settings_router)
    app.include_router(folder_router)
    app.include_router(draft_router)
    app.include_router(git_router)
    app.include_router(git_draft_router)
    app.include_router(connections_router)
    app.include_router(paired_servers_router)
    app.include_router(mcp_router)
    app.include_router(data_router)
    app.include_router(tools_router)
    if sys.platform == "win32":
        from ragtime.desktop_engineering import router as engineering_router

        app.include_router(engineering_router)
    return app
