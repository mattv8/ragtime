from __future__ import annotations

import asyncio
import json
import secrets
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, List, Literal, Optional

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from ragtime.core.app_settings import get_app_settings
from ragtime.core.auth import get_browser_matched_origin, get_external_origin
from ragtime.core.database import get_db
from ragtime.core.encryption import decrypt_secret
from ragtime.core.git import check_repo_visibility as git_check_visibility
from ragtime.core.git import fetch_branches as git_fetch_branches
from ragtime.core.logging import get_logger
from ragtime.core.security import (
    get_current_user,
    get_current_user_optional,
    require_admin,
)
from ragtime.core.tool_access import ToolAccessLevel, resolve_tool_access
from ragtime.core.userspace_limits import (
    clamp_archive_max_total_size_bytes,
    clamp_userspace_primitive_upload_max_bytes,
    format_userspace_sqlite_import_limit,
)
from ragtime.git_webhooks.models import GitWebhookConfigResponse, GitWebhookDeliveryResponse, GitWebhookEnableResponse, GitWebhookTargetType
from ragtime.git_webhooks.repository import git_webhook_repository
from ragtime.git_webhooks.service import git_webhook_service
from ragtime.indexer.models import (
    CheckRepoVisibilityRequest,
    FetchBranchesRequest,
    FetchBranchesResponse,
    RepoVisibilityResponse,
    SearchMode,
    ToolType,
    WorkspaceCodeIndexJobResponse,
)
from ragtime.indexer.repository import repository
from ragtime.indexer.tool_health import tool_health_monitor
from ragtime.oauth_callback_page import oauth_callback_headers, render_oauth_callback_page, safe_inline_json
from ragtime.userspace import sqlite_inspector as sqlite_inspector_helpers
from ragtime.userspace.cloud_mounts import microsoft_tenant_endpoint_error_message
from ragtime.userspace.models import (
    BrowseCloudMountSourceRequest,
    BrowseUserspaceMountSourceRequest,
    CloudOAuthCallbackRequest,
    CloudOAuthProviderStatus,
    CloudOAuthStartRequest,
    CloudOAuthStartResponse,
    CreateCloudMountSourceDirectoryRequest,
    CreateSnapshotBranchRequest,
    CreateSnapshotRequest,
    CreateUserspaceMountSourceRequest,
    CreateUserSpaceObjectStorageBucketRequest,
    CreateUserUserspaceMountSourceRequest,
    CreateWorkspaceMountRequest,
    CreateWorkspaceRequest,
    CreateWorkspaceShareLinkRequest,
    DeleteGlobalEnvVarResponse,
    DeleteUserspaceMountSourceResponse,
    DeleteUserSpaceObjectStorageBucketResponse,
    DeleteUserSpaceObjectStorageObjectResponse,
    DeleteUserSpaceWorkspaceArchiveExportResponse,
    DeleteWorkspaceEnvVarResponse,
    DeleteWorkspaceMountResponse,
    DuplicateWorkspaceRequest,
    ExecuteComponentRequest,
    ExecuteComponentResponse,
    MountableSource,
    MountSourceAffectedWorkspacesResponse,
    PaginatedWorkspacesResponse,
    PromoteBranchToMainRequest,
    RenameUserSpaceObjectStorageObjectRequest,
    ReplaceUserSpaceIdentityEntitlementPolicyRequest,
    RestoreSnapshotResponse,
    SqliteInspectorAlterTableRequest,
    SqliteInspectorAlterTableResponse,
    SqliteInspectorColumnInfo,
    SqliteInspectorCreateTableRequest,
    SqliteInspectorCreateTableResponse,
    SqliteInspectorDatabaseListResponse,
    SqliteInspectorDatabaseSummary,
    SqliteInspectorDeleteDatabaseResponse,
    SqliteInspectorDropTableResponse,
    SqliteInspectorForeignKeyInfo,
    SqliteInspectorImportDatabaseResponse,
    SqliteInspectorImportTableResponse,
    SqliteInspectorIndexInfo,
    SqliteInspectorInitializeRequest,
    SqliteInspectorInitializeResponse,
    SqliteInspectorRowDeleteRequest,
    SqliteInspectorRowDeleteResponse,
    SqliteInspectorRowMutationRequest,
    SqliteInspectorRowMutationResponse,
    SqliteInspectorRowPage,
    SqliteInspectorRowUpdateRequest,
    SqliteInspectorSqlQueryRequest,
    SqliteInspectorSqlQueryResponse,
    SqliteInspectorTableListResponse,
    SqliteInspectorTableSchema,
    SqliteInspectorTableSchemaResponse,
    SqliteInspectorTableSummary,
    SwitchSnapshotBranchRequest,
    UpdateSnapshotRequest,
    UpdateUserspaceMountSourceRequest,
    UpdateUserSpaceObjectStorageBucketRequest,
    UpdateUserUserspaceMountSourceRequest,
    UpdateWorkspaceMembersRequest,
    UpdateWorkspaceMountRequest,
    UpdateWorkspaceRequest,
    UpdateWorkspaceShareAccessRequest,
    UpdateWorkspaceShareLinkRequest,
    UpdateWorkspaceShareSlugRequest,
    UploadUserSpaceObjectStorageObjectResponse,
    UpsertGlobalEnvVarRequest,
    UpsertWorkspaceAgentGrantRequest,
    UpsertWorkspaceEnvVarRequest,
    UpsertWorkspaceFileRequest,
    UserCloudOAuthAccount,
    UserSpaceAcknowledgeChangedFilePathRequest,
    UserSpaceAvailableTool,
    UserSpaceChangedFileStateResponse,
    UserSpaceCollabPresenceResponse,
    UserSpaceCollabPresenceUser,
    UserSpaceFileInfo,
    UserSpaceFileResponse,
    UserSpaceIdentityEntitlementPolicyResponse,
    UserspaceMountSource,
    UserSpaceObjectStorageConfig,
    UserSpaceObjectStorageListResponse,
    UserSpaceRuntimeRestartBatchTask,
    UserSpaceSharedPreviewResponse,
    UserSpaceSnapshot,
    UserSpaceSnapshotDiffSummaryResponse,
    UserSpaceSnapshotFileDiffResponse,
    UserSpaceSnapshotTimelineResponse,
    UserSpaceWorkspace,
    UserSpaceWorkspaceArchiveExportListResponse,
    UserSpaceWorkspaceArchiveExportRequest,
    UserSpaceWorkspaceArchiveExportTask,
    UserSpaceWorkspaceArchiveImportTask,
    UserSpaceWorkspaceCreateTask,
    UserSpaceWorkspaceDeleteTask,
    UserSpaceWorkspaceDuplicateTask,
    UserSpaceWorkspaceEnvVar,
    UserSpaceWorkspaceScmConnectionRequest,
    UserSpaceWorkspaceScmConnectionResponse,
    UserSpaceWorkspaceScmExportRequest,
    UserSpaceWorkspaceScmImportRequest,
    UserSpaceWorkspaceScmImportTask,
    UserSpaceWorkspaceScmPreviewRequest,
    UserSpaceWorkspaceScmPreviewResponse,
    UserSpaceWorkspaceScmSettingsRequest,
    UserSpaceWorkspaceScmSyncResponse,
    UserSpaceWorkspaceShareLink,
    UserSpaceWorkspaceShareLinkListResponse,
    UserSpaceWorkspaceShareLinkStatus,
    UserSpaceWorkspaceSqliteImportTask,
    WorkspaceAgentGrant,
    WorkspaceMount,
    WorkspaceMountBrowseRequest,
    WorkspaceMountBrowseResponse,
    WorkspaceMountDirectoryEntry,
    WorkspaceMountSyncPreviewRequest,
    WorkspaceMountSyncPreviewResponse,
    WorkspaceMountSyncRequest,
    WorkspaceMountSyncResponse,
    WorkspaceShareSlugAvailabilityResponse,
)
from ragtime.userspace.runtime_service import userspace_runtime_service
from ragtime.userspace.service import userspace_service
from ragtime.userspace.share_auth import share_auth_token_from_request
from ragtime.userspace.workspace_code_index_service import workspace_code_index_service

logger = get_logger(__name__)

_SQL_IMPORT_UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024


def _cloud_oauth_popup_response(
    *,
    message: str,
    event_type: str,
    status_code: int = 200,
    close_window: bool = False,
    event_data: dict[str, Any] | None = None,
) -> HTMLResponse:
    payload_data = {"type": event_type, "message": message}
    if event_data:
        payload_data.update(event_data)
    payload = safe_inline_json(payload_data)
    nonce = secrets.token_urlsafe(16)
    close_js = "window.close();" if close_window else ""
    script = f"<script nonce='{nonce}'>try{{if(window.opener){{window.opener.postMessage({payload},window.location.origin);}}}}catch(e){{}}{close_js}</script>"
    body = render_oauth_callback_page(
        tone="success" if close_window else "error",
        title="Cloud Drive connected - Ragtime" if close_window else "Cloud Drive connection failed - Ragtime",
        status_label="Authorized" if close_window else "Not connected",
        heading="Cloud Drive connected" if close_window else "Cloud Drive connection failed",
        message=message if close_window else "Close this window, then try connecting again in Ragtime.",
        detail="" if close_window else message,
        script=script,
    )
    return HTMLResponse(
        content=body,
        status_code=status_code,
        headers=oauth_callback_headers(script_nonce=nonce),
    )


def _cloud_oauth_provider_error_message(
    error: str,
    error_description: str | None,
) -> str:
    message = error_description or error
    if "AADSTS50194" in message:
        return microsoft_tenant_endpoint_error_message()
    return f"OAuth provider returned {error}: {message}"


async def _stage_upload_file_with_limit(
    file: UploadFile,
    max_bytes: int,
    suffix: str,
    *,
    label: str = "SQL dump",
) -> Path:
    temp_handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_path = Path(temp_handle.name)
    temp_handle.close()
    total_bytes = 0
    try:
        with temp_path.open("wb") as output_handle:
            while True:
                chunk = await file.read(_SQL_IMPORT_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    limit = format_userspace_sqlite_import_limit(max_bytes)
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"{label} exceeds the configured {limit} archive extraction size limit. An administrator can raise this under Settings > Indexing."
                        ),
                    )
                await asyncio.to_thread(output_handle.write, chunk)
        return temp_path
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


router = APIRouter(prefix="/indexes/userspace", tags=["User Space"])

# The storage admin router deliberately shares the existing User Space prefix.
from ragtime.userspace.object_storage.admin_routes import router as object_storage_admin_router

router.include_router(object_storage_admin_router)

_USERSPACE_SURFACE_HEADER = "X-Ragtime-Userspace-Surface"
_USERSPACE_TREE_MOUNTS_HEADER = "X-Ragtime-Userspace-Tree-Includes-Mounts"


def _subdomain_share_disabled_reason(
    *,
    has_share_link: bool,
) -> str | None:
    if not has_share_link:
        return "Create a share link first"
    return None


def _apply_share_link_variants(
    payload: Any,
    *,
    base_url: str,
    access_mode: str | None = None,
    has_share_link: bool | None = None,
) -> Any:
    share_token = str(getattr(payload, "share_token", "") or "").strip() or None
    share_url = str(getattr(payload, "share_url", "") or "").strip() or None
    workspace_id = str(getattr(payload, "workspace_id", "") or "").strip()
    resolved_has_password = bool(getattr(payload, "has_password", False))
    resolved_access_mode = str(access_mode or getattr(payload, "share_access_mode", "token") or "token").strip() or "token"
    resolved_has_share_link = (bool(getattr(payload, "has_share_link", True)) if has_share_link is None else has_share_link) and bool(share_token)
    subdomain_share_enabled = resolved_has_share_link
    subdomain_share_url = None
    if subdomain_share_enabled and workspace_id:
        subdomain_share_url = (
            userspace_runtime_service.get_preview_origin(
                workspace_id,
                control_plane_origin=base_url,
            ).rstrip("/")
            + "/"
        )
    anonymous_share_url = None
    if share_token:
        anonymous_share_url = userspace_service.build_workspace_anonymous_share_url(
            share_token,
            base_url=base_url,
        )
    return payload.model_copy(
        update={
            "share_url": share_url,
            "anonymous_share_url": anonymous_share_url,
            "subdomain_share_url": subdomain_share_url,
            "subdomain_share_enabled": subdomain_share_enabled,
            "subdomain_share_disabled_reason": _subdomain_share_disabled_reason(
                has_share_link=resolved_has_share_link,
            ),
        }
    )


async def _normalize_selected_tool_ids(
    selected_tool_ids: list[str] | None,
) -> list[str] | None:
    if selected_tool_ids is None:
        return None

    enabled_tool_ids = set(await repository.list_enabled_tool_ids())

    normalized: list[str] = []
    seen: set[str] = set()
    for tool_id in selected_tool_ids:
        if tool_id not in enabled_tool_ids or tool_id in seen:
            continue
        normalized.append(tool_id)
        seen.add(tool_id)
    return normalized


def _strongest_tool_access_level(*levels: ToolAccessLevel) -> ToolAccessLevel:
    if "read_write" in levels:
        return "read_write"
    if "read" in levels:
        return "read"
    return "deny"


async def _resolve_userspace_tool_access_levels(
    tool_ids: list[str],
    *,
    user: Any,
    surface: Literal["chat", "workspace"] | None,
) -> dict[str, ToolAccessLevel]:
    if surface not in {"chat", "workspace"}:
        surface = None
    if getattr(user, "role", "") == "admin":
        return {tool_id: "read_write" for tool_id in tool_ids}
    if surface is not None:
        return await resolve_tool_access(
            user_id=user.id,
            is_admin=False,
            surface=surface,
            tool_config_ids=tool_ids,
        )

    chat_access, workspace_access = await asyncio.gather(
        resolve_tool_access(
            user_id=user.id,
            is_admin=False,
            surface="chat",
            tool_config_ids=tool_ids,
        ),
        resolve_tool_access(
            user_id=user.id,
            is_admin=False,
            surface="workspace",
            tool_config_ids=tool_ids,
        ),
    )
    return {
        tool_id: _strongest_tool_access_level(
            chat_access.get(tool_id, "deny"),
            workspace_access.get(tool_id, "deny"),
        )
        for tool_id in tool_ids
    }


@router.get("/tools", response_model=list[UserSpaceAvailableTool])
async def list_userspace_tools(
    surface: Literal["chat", "workspace"] | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    tool_configs = await repository.list_tool_configs(enabled_only=True)
    access_by_tool_id = await _resolve_userspace_tool_access_levels(
        [str(getattr(tool, "id", "") or "") for tool in tool_configs if getattr(tool, "id", None)],
        user=user,
        surface=surface,
    )
    results: list[UserSpaceAvailableTool] = []
    for tool in tool_configs:
        # Filesystem indexes are background services, not user-facing tools
        if tool.tool_type == ToolType.FILESYSTEM_INDEXER:
            continue
        tool_id = tool.id
        if not tool_id:
            continue
        access_level = access_by_tool_id.get(tool_id, "deny")
        if access_level == "deny":
            continue
        available = tool_health_monitor.is_tool_healthy(tool_id)
        results.append(
            UserSpaceAvailableTool(
                id=tool_id,
                name=tool.name,
                tool_type=tool.tool_type.value,
                access_level=access_level,
                description=tool.description,
                allow_write=tool.allow_write,
                group_id=tool.group_id,
                group_name=tool.group_name,
                available=available,
                disabled_reason=(None if available else tool_health_monitor.get_unavailable_reason(tool_id)),
            )
        )
    return results


@router.get("/tool-groups")
async def list_userspace_tool_groups(user: Any = Depends(get_current_user)):
    tool_configs = await repository.list_tool_configs(enabled_only=True)
    access_by_tool_id = await _resolve_userspace_tool_access_levels(
        [str(getattr(tool, "id", "") or "") for tool in tool_configs if getattr(tool, "id", None)],
        user=user,
        surface=None,
    )
    visible_group_ids = {
        str(getattr(tool, "group_id", "") or "")
        for tool in tool_configs
        if access_by_tool_id.get(str(getattr(tool, "id", "") or ""), "deny") != "deny"
        and getattr(tool, "tool_type", None) != ToolType.FILESYSTEM_INDEXER
        and getattr(tool, "group_id", None)
    }
    groups = await repository.list_tool_groups()
    return [(g.model_dump() if hasattr(g, "model_dump") else dict(vars(g))) for g in groups if g.id in visible_group_ids]


@router.get("/workspaces", response_model=PaginatedWorkspacesResponse)
async def list_workspaces(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    include_all: bool = Query(default=False),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin" and include_all
    return await userspace_service.list_workspaces(user.id, offset=offset, limit=limit, is_admin=is_admin)


@router.post("/workspaces", response_model=UserSpaceWorkspace)
async def create_workspace(
    request: CreateWorkspaceRequest,
    user: Any = Depends(get_current_user),
):
    request.selected_tool_ids = await _normalize_selected_tool_ids(request.selected_tool_ids)
    # selected_tool_group_ids are validated in service layer
    return await userspace_service.create_workspace(request, user.id)


@router.post(
    "/workspaces/create-task",
    response_model=UserSpaceWorkspaceCreateTask,
    status_code=202,
)
async def queue_workspace_create_task(
    request: CreateWorkspaceRequest,
    user: Any = Depends(get_current_user),
):
    request.selected_tool_ids = await _normalize_selected_tool_ids(request.selected_tool_ids)
    return await userspace_service.enqueue_workspace_create_task(request, user.id)


@router.get(
    "/workspace-create-tasks/{task_id}",
    response_model=UserSpaceWorkspaceCreateTask,
)
async def get_workspace_create_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_create_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.post(
    "/workspaces/{workspace_id}/duplicate-task",
    response_model=UserSpaceWorkspaceDuplicateTask,
    status_code=202,
)
async def queue_workspace_duplicate_task(
    workspace_id: str,
    request: DuplicateWorkspaceRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.enqueue_workspace_duplicate_task(
        workspace_id,
        request,
        user.id,
    )


@router.get(
    "/workspace-duplicate-tasks/{task_id}",
    response_model=UserSpaceWorkspaceDuplicateTask,
)
async def get_workspace_duplicate_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_duplicate_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.post(
    "/workspaces/{workspace_id}/archive/export-task",
    response_model=UserSpaceWorkspaceArchiveExportTask,
    status_code=202,
)
async def queue_workspace_archive_export_task(
    workspace_id: str,
    request: UserSpaceWorkspaceArchiveExportRequest,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.enqueue_workspace_archive_export_task(
        workspace_id,
        request,
        user.id,
        is_admin=is_admin,
    )


@router.get(
    "/workspace-archive-export-tasks/{task_id}",
    response_model=UserSpaceWorkspaceArchiveExportTask,
)
async def get_workspace_archive_export_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_archive_export_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.get("/workspace-archive-export-tasks/{task_id}/download")
async def download_workspace_archive_export_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    archive_path, archive_file_name = await userspace_service.get_workspace_archive_export_download(
        task_id,
        user.id,
        is_admin=is_admin,
    )
    return FileResponse(path=archive_path, filename=archive_file_name)


@router.head("/workspace-archive-export-tasks/{task_id}/download")
async def head_download_workspace_archive_export_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    archive_path, archive_file_name = await userspace_service.get_workspace_archive_export_download(
        task_id,
        user.id,
        is_admin=is_admin,
    )
    return FileResponse(path=archive_path, filename=archive_file_name)


@router.get(
    "/workspaces/{workspace_id}/archive-exports",
    response_model=UserSpaceWorkspaceArchiveExportListResponse,
)
async def list_workspace_archive_exports(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.list_workspace_archive_exports(
        workspace_id,
        user.id,
        is_admin=is_admin,
    )


@router.delete(
    "/workspace-archive-export-tasks/{task_id}",
    response_model=DeleteUserSpaceWorkspaceArchiveExportResponse,
)
async def delete_workspace_archive_export_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.delete_workspace_archive_export_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.post(
    "/workspaces/{workspace_id}/archive/import-task",
    response_model=UserSpaceWorkspaceArchiveImportTask,
    status_code=202,
)
async def queue_workspace_archive_import_task(
    workspace_id: str,
    archive_file: UploadFile = File(...),
    include_snapshots: bool = Form(default=False),
    include_chat_history: bool = Form(default=False),
    user: Any = Depends(get_current_user),
):
    suffix = ".zip"
    normalized_file_name = str(archive_file.filename or "workspace-export.zip")
    lowered_file_name = normalized_file_name.lower()
    if lowered_file_name.endswith(".tar.gz") or lowered_file_name.endswith(".tgz"):
        suffix = ".tar.gz"
    max_archive_bytes = clamp_archive_max_total_size_bytes((await get_app_settings()).get("archive_max_total_size_bytes"))
    try:
        temp_path = await _stage_upload_file_with_limit(
            archive_file,
            max_archive_bytes,
            suffix,
            label="Workspace archive",
        )
    finally:
        await archive_file.close()

    try:
        is_admin = user.role == "admin"
        return await userspace_service.enqueue_workspace_archive_import_task(
            workspace_id,
            user.id,
            temp_path,
            normalized_file_name,
            include_snapshots=include_snapshots,
            include_chat_history=include_chat_history,
            is_admin=is_admin,
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


@router.get(
    "/workspace-archive-import-tasks/{task_id}",
    response_model=UserSpaceWorkspaceArchiveImportTask,
)
async def get_workspace_archive_import_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_archive_import_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/preview-import-task",
    response_model=UserSpaceWorkspaceScmImportTask,
    status_code=202,
)
async def queue_workspace_scm_preview_import_task(
    workspace_id: str,
    request: UserSpaceWorkspaceScmPreviewRequest,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.enqueue_workspace_scm_preview_import_task(
        workspace_id,
        user.id,
        request,
        is_admin=is_admin,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/import-task",
    response_model=UserSpaceWorkspaceScmImportTask,
    status_code=202,
)
async def queue_workspace_scm_import_task(
    workspace_id: str,
    request: UserSpaceWorkspaceScmImportRequest,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.enqueue_workspace_scm_import_task(
        workspace_id,
        user.id,
        request,
        is_admin=is_admin,
    )


@router.get(
    "/workspace-scm-import-tasks/{task_id}",
    response_model=UserSpaceWorkspaceScmImportTask,
)
async def get_workspace_scm_import_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_scm_import_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.get("/workspaces/{workspace_id}", response_model=UserSpaceWorkspace)
async def get_workspace(workspace_id: str, user: Any = Depends(get_current_user)):
    return await userspace_service.get_workspace(workspace_id, user.id)


@router.get(
    "/workspaces/{workspace_id}/collab/presence",
    response_model=UserSpaceCollabPresenceResponse,
)
async def get_workspace_collab_presence(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    # Enforce access to the workspace (any viewer role is sufficient).
    await userspace_service.get_workspace(workspace_id, user.id)

    presence_entries = await userspace_runtime_service.get_workspace_collab_presence(workspace_id)

    user_ids = [str(entry.get("user_id") or "") for entry in presence_entries]
    user_ids = [uid for uid in user_ids if uid]

    user_lookup: dict[str, Any] = {}
    if user_ids:
        db = await get_db()
        try:
            rows = await db.user.find_many(where={"id": {"in": user_ids}})
        except Exception:
            rows = []
        for row in rows:
            user_lookup[str(getattr(row, "id", "") or "")] = row

    users: list[UserSpaceCollabPresenceUser] = []
    for entry in presence_entries:
        uid = str(entry.get("user_id") or "")
        if not uid:
            continue
        presence_user = user_lookup.get(uid)
        username = str(getattr(presence_user, "username", "") or "") if presence_user else None
        display_name = str(getattr(presence_user, "displayName", "") or "") if presence_user else None
        users.append(
            UserSpaceCollabPresenceUser(
                user_id=uid,
                username=username or None,
                display_name=display_name or None,
                updated_at=str(entry.get("updated_at") or "") or None,
            )
        )

    return UserSpaceCollabPresenceResponse(workspace_id=workspace_id, users=users)


@router.get(
    "/workspaces/{workspace_id}/scm",
    response_model=UserSpaceWorkspaceScmConnectionResponse,
)
async def get_workspace_scm_connection(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.get_workspace_scm_connection(workspace_id, user.id)


@router.put(
    "/workspaces/{workspace_id}/scm",
    response_model=UserSpaceWorkspaceScmConnectionResponse,
)
async def update_workspace_scm_connection(
    workspace_id: str,
    request: UserSpaceWorkspaceScmConnectionRequest,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.update_workspace_scm_connection(
        workspace_id,
        user.id,
        request,
        is_admin=is_admin,
    )


@router.delete(
    "/workspaces/{workspace_id}/scm",
    response_model=UserSpaceWorkspaceScmConnectionResponse,
)
async def disconnect_workspace_scm_connection(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.disconnect_workspace_scm_connection(
        workspace_id,
        user.id,
    )


@router.patch(
    "/workspaces/{workspace_id}/scm/settings",
    response_model=UserSpaceWorkspaceScmConnectionResponse,
)
async def update_workspace_scm_settings(
    workspace_id: str,
    request: UserSpaceWorkspaceScmSettingsRequest,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    scm = await userspace_service.update_workspace_scm_settings(
        workspace_id,
        user.id,
        request,
        is_admin=is_admin,
    )
    return UserSpaceWorkspaceScmConnectionResponse(
        workspace_id=workspace_id,
        scm=scm,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/preview-sync",
    response_model=UserSpaceWorkspaceScmPreviewResponse,
)
async def preview_workspace_scm_sync(
    workspace_id: str,
    request: UserSpaceWorkspaceScmPreviewRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.preview_workspace_scm_sync(
        workspace_id,
        user.id,
        request,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/preview-import",
    response_model=UserSpaceWorkspaceScmPreviewResponse,
)
async def preview_workspace_scm_import(
    workspace_id: str,
    request: UserSpaceWorkspaceScmPreviewRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.preview_workspace_scm_import(
        workspace_id,
        user.id,
        request,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/import",
    response_model=UserSpaceWorkspaceScmSyncResponse,
)
async def import_workspace_from_scm(
    workspace_id: str,
    request: UserSpaceWorkspaceScmImportRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.import_workspace_from_scm(
        workspace_id,
        user.id,
        request,
    )
    await userspace_runtime_service.invalidate_workspace_runtime_state(workspace_id)
    return result


@router.post(
    "/workspaces/{workspace_id}/scm/preview-export",
    response_model=UserSpaceWorkspaceScmPreviewResponse,
)
async def preview_workspace_scm_export(
    workspace_id: str,
    request: UserSpaceWorkspaceScmPreviewRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.preview_workspace_scm_export(
        workspace_id,
        user.id,
        request,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/export",
    response_model=UserSpaceWorkspaceScmSyncResponse,
)
async def export_workspace_to_scm(
    workspace_id: str,
    request: UserSpaceWorkspaceScmExportRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.export_workspace_to_scm(
        workspace_id,
        user.id,
        request,
    )
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "scm_export")
    return result


@router.put("/workspaces/{workspace_id}", response_model=UserSpaceWorkspace)
async def update_workspace(
    workspace_id: str,
    request: UpdateWorkspaceRequest,
    user: Any = Depends(get_current_user),
):
    request.selected_tool_ids = await _normalize_selected_tool_ids(request.selected_tool_ids)
    is_admin = user.role == "admin"
    result = await userspace_service.update_workspace(workspace_id, request, user.id, is_admin=is_admin)
    if is_admin and result.owner_user_id != user.id:
        logger.info(
            "Admin '%s' updated workspace '%s' (owner: %s)",
            user.username,
            workspace_id,
            result.owner_user_id,
        )
    return result


@router.get(
    "/workspaces/{workspace_id}/identity-entitlements",
    response_model=UserSpaceIdentityEntitlementPolicyResponse,
)
async def get_workspace_identity_entitlements(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_identity_entitlement_policy(
        workspace_id,
        user.id,
        is_admin=is_admin,
        include_available_groups=True,
    )


@router.put(
    "/workspaces/{workspace_id}/identity-entitlements",
    response_model=UserSpaceIdentityEntitlementPolicyResponse,
)
async def replace_workspace_identity_entitlements(
    workspace_id: str,
    request: ReplaceUserSpaceIdentityEntitlementPolicyRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.replace_workspace_identity_entitlement_policy(
        workspace_id,
        user.id,
        request,
        is_admin=user.role == "admin",
    )


@router.post(
    "/workspaces/{workspace_id}/scm/check-visibility",
    response_model=RepoVisibilityResponse,
)
async def check_workspace_scm_repo_visibility(
    workspace_id: str,
    request: CheckRepoVisibilityRequest,
    user: Any = Depends(get_current_user),
):
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "editor")
    db = await get_db()
    workspace_record = await db.workspace.find_unique(where={"id": workspace_id})
    stored_token = None
    encrypted = getattr(workspace_record, "scmToken", None) if workspace_record else None
    if encrypted:
        stored_token = decrypt_secret(encrypted)

    result = await git_check_visibility(
        url=request.git_url,
        stored_token=stored_token,
    )
    return RepoVisibilityResponse(
        visibility=result.visibility.value,
        has_stored_token=result.has_stored_token,
        needs_token=result.needs_token,
        message=result.message,
    )


@router.post(
    "/workspaces/{workspace_id}/scm/fetch-branches",
    response_model=FetchBranchesResponse,
)
async def fetch_workspace_scm_branches(
    workspace_id: str,
    request: FetchBranchesRequest,
    user: Any = Depends(get_current_user),
):
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "editor")
    db = await get_db()
    workspace_record = await db.workspace.find_unique(where={"id": workspace_id})
    token = request.git_token
    if not token and workspace_record and getattr(workspace_record, "scmToken", None):
        token = decrypt_secret(getattr(workspace_record, "scmToken"))

    branches, error = await git_fetch_branches(
        url=request.git_url,
        token=token,
    )
    if error:
        needs_token = "private" in error.lower() or "token" in error.lower()
        return FetchBranchesResponse(
            branches=[],
            error=error,
            needs_token=needs_token,
        )

    return FetchBranchesResponse(
        branches=branches,
        error=None,
        needs_token=False,
    )


@router.get(
    "/workspaces/{workspace_id}/scm/webhook",
    response_model=GitWebhookConfigResponse,
)
async def get_workspace_scm_webhook(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
) -> GitWebhookConfigResponse:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    return await git_webhook_repository.get_workspace_config(workspace_id, get_external_origin(request))


async def _ensure_workspace_scm_webhook_eligible(workspace_id: str) -> None:
    db = await get_db()
    workspace_record = await db.workspace.find_unique(where={"id": workspace_id})
    if workspace_record is None:
        return
    if not str(getattr(workspace_record, "scmGitUrl", "") or "").strip():
        raise HTTPException(status_code=409, detail="Connect this workspace to an SCM Git remote before enabling webhooks.")
    if getattr(workspace_record, "scmRemoteRole", None) != "upstream":
        raise HTTPException(status_code=409, detail="Workspace webhooks are only available for upstream SCM remotes.")


@router.post(
    "/workspaces/{workspace_id}/scm/webhook",
    response_model=GitWebhookEnableResponse,
    response_model_exclude_none=True,
)
async def enable_workspace_scm_webhook(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
) -> GitWebhookEnableResponse:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    await _ensure_workspace_scm_webhook_eligible(workspace_id)
    return await git_webhook_repository.enable_workspace(workspace_id, get_external_origin(request))


@router.post(
    "/workspaces/{workspace_id}/scm/webhook/rotate",
    response_model=GitWebhookEnableResponse,
    response_model_exclude_none=True,
)
async def rotate_workspace_scm_webhook_secret(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
) -> GitWebhookEnableResponse:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    await _ensure_workspace_scm_webhook_eligible(workspace_id)
    return await git_webhook_repository.rotate_workspace_secret(workspace_id, get_external_origin(request))


@router.post(
    "/workspaces/{workspace_id}/scm/webhook/pause",
    response_model=GitWebhookConfigResponse,
)
async def pause_workspace_scm_webhook(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
) -> GitWebhookConfigResponse:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    await _ensure_workspace_scm_webhook_eligible(workspace_id)
    return await git_webhook_repository.pause_workspace(workspace_id, get_external_origin(request))


@router.post(
    "/workspaces/{workspace_id}/scm/webhook/resume",
    response_model=GitWebhookConfigResponse,
)
async def resume_workspace_scm_webhook(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
) -> GitWebhookConfigResponse:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    await _ensure_workspace_scm_webhook_eligible(workspace_id)
    response = await git_webhook_repository.resume_workspace(workspace_id, get_external_origin(request))
    target = await git_webhook_repository.resolve_workspace_target(workspace_id)
    if target is not None:
        git_webhook_service.schedule_target(target)
    return response


@router.delete("/workspaces/{workspace_id}/scm/webhook")
async def disable_workspace_scm_webhook(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
) -> dict[str, str]:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    target = await git_webhook_repository.resolve_workspace_target(workspace_id)
    await git_webhook_repository.disable_workspace(workspace_id)
    if target is not None:
        git_webhook_service.disable_target(target)
    return {"status": "disabled"}


@router.get(
    "/workspaces/{workspace_id}/scm/webhook/deliveries",
    response_model=list[GitWebhookDeliveryResponse],
)
async def list_workspace_scm_webhook_deliveries(
    workspace_id: str,
    limit: int = Query(default=20, ge=1, le=50),
    user: Any = Depends(get_current_user),
) -> list[GitWebhookDeliveryResponse]:
    is_admin = user.role == "admin"
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner", is_admin=is_admin)
    target_id = await git_webhook_repository.get_workspace_target_id(workspace_id)
    if target_id is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return await git_webhook_repository.list_deliveries(GitWebhookTargetType.WORKSPACE_SCM, target_id, limit=limit)


@router.post(
    "/workspaces/{workspace_id}/delete-task",
    response_model=UserSpaceWorkspaceDeleteTask,
    status_code=202,
)
async def queue_workspace_delete_task(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.enqueue_workspace_delete_task(
        workspace_id,
        user.id,
        is_admin=is_admin,
    )


@router.get(
    "/workspace-delete-tasks/{task_id}",
    response_model=UserSpaceWorkspaceDeleteTask,
)
async def get_workspace_delete_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_delete_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.put("/workspaces/{workspace_id}/members", response_model=UserSpaceWorkspace)
async def update_workspace_members(
    workspace_id: str,
    request: UpdateWorkspaceMembersRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.update_workspace_members(workspace_id, request, user.id)


@router.get(
    "/workspaces/{workspace_id}/agent-grants",
    response_model=list[WorkspaceAgentGrant],
)
async def list_workspace_agent_grants(
    workspace_id: str,
    direction: str = Query("source", pattern="^(source|target)$"),
    user: Any = Depends(get_current_user),
):
    """List active cross-workspace agent grants for this workspace."""
    return await userspace_service.list_workspace_agent_grants(
        workspace_id,
        user.id,
        direction="target" if direction == "target" else "source",
        is_admin=user.role == "admin",
    )


@router.put(
    "/workspaces/{workspace_id}/agent-grants",
    response_model=WorkspaceAgentGrant,
)
async def upsert_workspace_agent_grant(
    workspace_id: str,
    request: UpsertWorkspaceAgentGrantRequest,
    user: Any = Depends(get_current_user),
):
    """Grant the agent in this (source) workspace access to a target workspace."""
    return await userspace_service.upsert_workspace_agent_grant(
        workspace_id,
        request,
        user.id,
        is_admin=user.role == "admin",
    )


@router.delete(
    "/workspaces/{workspace_id}/agent-grants/{target_workspace_id}",
    response_model=dict,
)
async def revoke_workspace_agent_grant(
    workspace_id: str,
    target_workspace_id: str,
    user: Any = Depends(get_current_user),
):
    revoked = await userspace_service.revoke_workspace_agent_grant(
        workspace_id,
        target_workspace_id,
        user.id,
        is_admin=user.role == "admin",
    )
    return {
        "source_workspace_id": workspace_id,
        "target_workspace_id": target_workspace_id,
        "revoked": revoked,
    }


@router.get(
    "/workspaces/{workspace_id}/env-vars",
    response_model=list[UserSpaceWorkspaceEnvVar],
)
async def list_workspace_env_vars(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.list_workspace_env_vars(workspace_id, user.id)


@router.put(
    "/workspaces/{workspace_id}/env-vars",
    response_model=UserSpaceWorkspaceEnvVar,
)
async def upsert_workspace_env_var(
    workspace_id: str,
    request: UpsertWorkspaceEnvVarRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.upsert_workspace_env_var(
        workspace_id,
        user.id,
        request,
    )
    await userspace_runtime_service.refresh_runtime_env_vars(workspace_id)
    return result


@router.delete(
    "/workspaces/{workspace_id}/env-vars/{env_key}",
    response_model=DeleteWorkspaceEnvVarResponse,
)
async def delete_workspace_env_var(
    workspace_id: str,
    env_key: str,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.delete_workspace_env_var(
        workspace_id,
        user.id,
        env_key,
    )
    await userspace_runtime_service.refresh_runtime_env_vars(workspace_id)
    return result


@router.get(
    "/admin/env-vars",
    response_model=list[UserSpaceWorkspaceEnvVar],
)
async def list_global_env_vars(
    _user: Any = Depends(require_admin),
):
    return await userspace_service.list_global_env_vars()


@router.put(
    "/admin/env-vars",
    response_model=UserSpaceWorkspaceEnvVar,
)
async def upsert_global_env_var(
    request: UpsertGlobalEnvVarRequest,
    user: Any = Depends(require_admin),
):
    return await userspace_service.upsert_global_env_var(user.id, request)


@router.delete(
    "/admin/env-vars/{env_key}",
    response_model=DeleteGlobalEnvVarResponse,
)
async def delete_global_env_var(
    env_key: str,
    user: Any = Depends(require_admin),
):
    return await userspace_service.delete_global_env_var(user.id, env_key)


@router.get(
    "/admin/runtime-restart-task",
    response_model=UserSpaceRuntimeRestartBatchTask,
)
async def get_latest_runtime_restart_task(
    _user: Any = Depends(require_admin),
):
    return await userspace_service.get_latest_runtime_restart_batch_task()


@router.post(
    "/admin/runtime-restart-task",
    response_model=UserSpaceRuntimeRestartBatchTask,
    status_code=202,
)
async def enqueue_runtime_restart_task(
    user: Any = Depends(require_admin),
):
    return await userspace_service.enqueue_runtime_restart_batch_task(user.id)


@router.get(
    "/admin/runtime-restart-task/{task_id}",
    response_model=UserSpaceRuntimeRestartBatchTask,
)
async def get_runtime_restart_task(
    task_id: str,
    _user: Any = Depends(require_admin),
):
    return await userspace_service.get_runtime_restart_batch_task(task_id)


@router.get(
    "/workspaces/{workspace_id}/object-storage",
    response_model=UserSpaceObjectStorageConfig,
)
async def get_workspace_object_storage_config(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.get_workspace_object_storage_config(
        workspace_id,
        user.id,
    )


@router.post(
    "/workspaces/{workspace_id}/object-storage/buckets",
    response_model=UserSpaceObjectStorageConfig,
)
async def create_workspace_object_storage_bucket(
    workspace_id: str,
    request: CreateUserSpaceObjectStorageBucketRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.create_workspace_object_storage_bucket(
        workspace_id,
        user.id,
        request,
    )
    await userspace_runtime_service.refresh_runtime_env_vars(workspace_id)
    return result


@router.put(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}",
    response_model=UserSpaceObjectStorageConfig,
)
async def update_workspace_object_storage_bucket(
    workspace_id: str,
    bucket_name: str,
    request: UpdateUserSpaceObjectStorageBucketRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.update_workspace_object_storage_bucket(
        workspace_id,
        user.id,
        bucket_name,
        request,
    )
    await userspace_runtime_service.refresh_runtime_env_vars(workspace_id)
    return result


@router.delete(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}",
    response_model=DeleteUserSpaceObjectStorageBucketResponse,
)
async def delete_workspace_object_storage_bucket(
    workspace_id: str,
    bucket_name: str,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.delete_workspace_object_storage_bucket(
        workspace_id,
        user.id,
        bucket_name,
    )
    await userspace_runtime_service.refresh_runtime_env_vars(workspace_id)
    return result


# ── Object Storage Explorer (browse/upload/download/delete/rename) ────


@router.get(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}/objects",
    response_model=UserSpaceObjectStorageListResponse,
)
async def list_workspace_object_storage_objects(
    workspace_id: str,
    bucket_name: str,
    prefix: str = Query(default=""),
    continuation_token: str | None = Query(default=None),
    max_keys: int = Query(default=100, ge=1, le=1000),
    user: Any = Depends(get_current_user),
):
    return await userspace_service.list_workspace_object_storage_objects(
        workspace_id,
        user.id,
        bucket_name,
        prefix=prefix,
        continuation_token=continuation_token,
        max_keys=max_keys,
    )


@router.post(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}/objects/upload",
    response_model=UploadUserSpaceObjectStorageObjectResponse,
)
async def upload_workspace_object_storage_object(
    workspace_id: str,
    bucket_name: str,
    file: UploadFile = File(...),
    prefix: str = Form(default=""),
    user: Any = Depends(get_current_user),
):
    await userspace_service.enforce_workspace_role(workspace_id, user.id, "owner")
    max_bytes = clamp_userspace_primitive_upload_max_bytes((await get_app_settings()).get("userspace_primitive_upload_max_bytes"))
    raw_name = Path(str(file.filename or "")).name.strip() or "upload"
    if raw_name in {".", ".."}:
        raw_name = "upload"

    total_bytes = 0
    with tempfile.TemporaryFile() as staged:
        try:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded object exceeds the configured upload size limit ({max_bytes:,} bytes).",
                    )
                staged.write(chunk)
        finally:
            await file.close()
        normalized_prefix = userspace_service._normalize_object_storage_prefix(prefix)
        object_key = f"{normalized_prefix}/{raw_name}" if normalized_prefix else raw_name
        staged.seek(0)

        return await userspace_service.upload_workspace_object_storage_file(
            workspace_id,
            user.id,
            bucket_name,
            object_key,
            staged,
            content_type=file.content_type or None,
        )


@router.get(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}/objects/{object_key:path}/download",
)
async def download_workspace_object_storage_object(
    workspace_id: str,
    bucket_name: str,
    object_key: str,
    request: Request,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.download_workspace_object_storage_object(
        workspace_id,
        user.id,
        bucket_name,
        object_key,
        headers=dict(request.headers),
    )


@router.patch(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}/objects/{object_key:path}",
    response_model=UploadUserSpaceObjectStorageObjectResponse,
)
async def rename_workspace_object_storage_object(
    workspace_id: str,
    bucket_name: str,
    object_key: str,
    request: RenameUserSpaceObjectStorageObjectRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.rename_workspace_object_storage_object(
        workspace_id,
        user.id,
        bucket_name,
        object_key,
        request,
    )


@router.delete(
    "/workspaces/{workspace_id}/object-storage/buckets/{bucket_name}/objects/{object_key:path}",
    response_model=DeleteUserSpaceObjectStorageObjectResponse,
)
async def delete_workspace_object_storage_object(
    workspace_id: str,
    bucket_name: str,
    object_key: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.delete_workspace_object_storage_object(
        workspace_id,
        user.id,
        bucket_name,
        object_key,
    )


# ── Workspace Mounts ─────────────────────────────────────────────────


@router.get("/mount-sources", response_model=list[UserspaceMountSource])
async def list_userspace_mount_sources(_user: Any = Depends(require_admin)):
    return await userspace_service.list_userspace_mount_sources()


@router.post("/mount-sources", response_model=UserspaceMountSource)
async def create_userspace_mount_source(
    request: CreateUserspaceMountSourceRequest,
    user: Any = Depends(require_admin),
):
    return await userspace_service.create_userspace_mount_source(request, user_id=user.id)


@router.put("/mount-sources/{mount_source_id}", response_model=UserspaceMountSource)
async def update_userspace_mount_source(
    mount_source_id: str,
    request: UpdateUserspaceMountSourceRequest,
    user: Any = Depends(require_admin),
):
    return await userspace_service.update_userspace_mount_source(
        mount_source_id,
        request,
        user_id=user.id,
    )


@router.get(
    "/mount-sources/{mount_source_id}/affected-workspaces",
    response_model=MountSourceAffectedWorkspacesResponse,
)
async def get_mount_source_affected_workspaces(
    mount_source_id: str,
    _user: Any = Depends(require_admin),
):
    return await userspace_service.get_mount_source_affected_workspaces(
        mount_source_id,
    )


@router.delete(
    "/mount-sources/{mount_source_id}",
    response_model=DeleteUserspaceMountSourceResponse,
)
async def delete_userspace_mount_source(
    mount_source_id: str,
    _user: Any = Depends(require_admin),
):
    return await userspace_service.delete_userspace_mount_source(mount_source_id)


@router.post(
    "/mount-sources/{mount_source_id}/browse",
    response_model=WorkspaceMountBrowseResponse,
)
async def browse_userspace_mount_source(
    mount_source_id: str,
    request: BrowseUserspaceMountSourceRequest,
    _user: Any = Depends(require_admin),
):
    return await userspace_service.browse_userspace_mount_source(
        mount_source_id,
        request,
    )


@router.post(
    "/mount-sources/{mount_source_id}/directory",
    response_model=WorkspaceMountDirectoryEntry,
)
async def create_userspace_mount_source_directory(
    mount_source_id: str,
    request: BrowseUserspaceMountSourceRequest,
    _user: Any = Depends(require_admin),
):
    return await userspace_service.create_userspace_mount_source_directory(
        mount_source_id,
        request,
    )


@router.post(
    "/tool-configs/{tool_config_id}/browse",
    response_model=WorkspaceMountBrowseResponse,
)
async def browse_tool_config(
    tool_config_id: str,
    request: BrowseUserspaceMountSourceRequest,
    _user: Any = Depends(require_admin),
):
    """Browse the filesystem of a tool config directly (before a mount source is saved)."""
    return await userspace_service.browse_tool_config(
        tool_config_id,
        request,
    )


@router.post(
    "/cloud-mount-sources/browse",
    response_model=WorkspaceMountBrowseResponse,
)
async def browse_cloud_mount_source(
    request: BrowseCloudMountSourceRequest,
    user: Any = Depends(require_admin),
):
    """Browse a cloud mount source directly before the global source is saved."""
    return await userspace_service.browse_cloud_mount_source(
        user.id,
        request,
    )


@router.post(
    "/cloud-mount-sources/directory",
    response_model=WorkspaceMountDirectoryEntry,
)
async def create_cloud_mount_source_directory(
    request: CreateCloudMountSourceDirectoryRequest,
    user: Any = Depends(require_admin),
):
    """Create a cloud mount source directory before the global source is saved."""
    return await userspace_service.create_cloud_mount_source_directory(
        user.id,
        request,
    )


@router.get(
    "/cloud-oauth/providers",
    response_model=list[CloudOAuthProviderStatus],
)
async def get_cloud_oauth_provider_status(user: Any = Depends(get_current_user)):
    _ = user
    return await userspace_service.get_cloud_oauth_provider_status()


@router.get(
    "/cloud-oauth/accounts",
    response_model=list[UserCloudOAuthAccount],
)
async def list_user_cloud_oauth_accounts(user: Any = Depends(get_current_user)):
    return await userspace_service.list_user_cloud_oauth_accounts(user.id)


@router.post(
    "/cloud-oauth/start",
    response_model=CloudOAuthStartResponse,
)
async def start_user_cloud_oauth(
    request: CloudOAuthStartRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.start_user_cloud_oauth(user.id, request)


@router.post(
    "/cloud-oauth/callback",
    response_model=UserCloudOAuthAccount,
)
async def complete_user_cloud_oauth(
    request: CloudOAuthCallbackRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.complete_user_cloud_oauth(user.id, request)


@router.get(
    "/cloud-oauth/callback",
    response_class=HTMLResponse,
)
async def complete_user_cloud_oauth_browser_callback(
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
    error_description: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    if error:
        return _cloud_oauth_popup_response(
            message=_cloud_oauth_provider_error_message(error, error_description),
            event_type="ragtime-cloud-oauth-error",
            status_code=400,
        )
    if not code or not state:
        return _cloud_oauth_popup_response(
            message=(
                "The OAuth provider returned to Ragtime without an authorization code. "
                "Check that the app registration redirect URI exactly matches this callback URL, "
                "then try connecting again."
            ),
            event_type="ragtime-cloud-oauth-error",
            status_code=400,
        )
    try:
        account = await userspace_service.complete_user_cloud_oauth_browser_callback(
            user.id,
            code=code,
            state=state,
        )
    except HTTPException as exc:
        detail = exc.detail if exc.detail is not None else "Cloud OAuth failed"
        return _cloud_oauth_popup_response(
            message=str(detail),
            event_type="ragtime-cloud-oauth-error",
            status_code=exc.status_code,
        )
    label = account.account_email or account.account_name or account.provider
    return _cloud_oauth_popup_response(
        message=f"Connected {label}. You can close this window.",
        event_type="ragtime-cloud-oauth-complete",
        event_data={"account_id": account.id, "provider": account.provider},
        close_window=True,
    )


@router.delete(
    "/cloud-oauth/accounts/{account_id}",
    response_model=DeleteUserspaceMountSourceResponse,
)
async def disconnect_user_cloud_oauth(
    account_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.disconnect_user_cloud_oauth(user.id, account_id)


@router.get(
    "/user-mount-sources",
    response_model=list[UserspaceMountSource],
)
async def list_user_userspace_mount_sources(user: Any = Depends(get_current_user)):
    return await userspace_service.list_user_userspace_mount_sources(user.id)


@router.post(
    "/user-mount-sources",
    response_model=UserspaceMountSource,
)
async def create_user_userspace_mount_source(
    request: CreateUserUserspaceMountSourceRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.create_user_userspace_mount_source(user.id, request)


@router.put(
    "/user-mount-sources/{mount_source_id}",
    response_model=UserspaceMountSource,
)
async def update_user_userspace_mount_source(
    mount_source_id: str,
    request: UpdateUserUserspaceMountSourceRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.update_user_userspace_mount_source(
        user.id,
        mount_source_id,
        request,
    )


@router.delete(
    "/user-mount-sources/{mount_source_id}",
    response_model=DeleteUserspaceMountSourceResponse,
)
async def delete_user_userspace_mount_source(
    mount_source_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.delete_user_userspace_mount_source(
        user.id,
        mount_source_id,
    )


@router.post(
    "/user-mount-sources/{mount_source_id}/browse",
    response_model=WorkspaceMountBrowseResponse,
)
async def browse_user_userspace_mount_source(
    mount_source_id: str,
    request: BrowseUserspaceMountSourceRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.browse_user_userspace_mount_source(
        user.id,
        mount_source_id,
        request,
    )


@router.get(
    "/workspaces/{workspace_id}/mounts",
    response_model=list[WorkspaceMount],
)
async def list_workspace_mounts(
    workspace_id: str,
    response: Response,
    user: Any = Depends(get_current_user),
):
    response.headers[_USERSPACE_SURFACE_HEADER] = "mount-config"
    return await userspace_service.list_workspace_mounts(workspace_id, user.id, is_admin=user.role == "admin")


@router.get(
    "/workspaces/{workspace_id}/mountable-sources",
    response_model=list[MountableSource],
)
async def list_mountable_sources(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.list_mountable_sources(workspace_id, user.id)


@router.post(
    "/workspaces/{workspace_id}/mounts/browse",
    response_model=WorkspaceMountBrowseResponse,
)
async def browse_workspace_mount_source(
    workspace_id: str,
    request: WorkspaceMountBrowseRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.browse_workspace_mount_source(
        workspace_id,
        user.id,
        request,
    )


@router.post(
    "/workspaces/{workspace_id}/mounts",
    response_model=WorkspaceMount,
)
async def create_workspace_mount(
    workspace_id: str,
    request: CreateWorkspaceMountRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.create_workspace_mount(workspace_id, user.id, request)
    await userspace_runtime_service.bump_workspace_generation(
        workspace_id,
        "mount_create",
    )
    return result


@router.put(
    "/workspaces/{workspace_id}/mounts/{mount_id}",
    response_model=WorkspaceMount,
)
async def update_workspace_mount(
    workspace_id: str,
    mount_id: str,
    request: UpdateWorkspaceMountRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.update_workspace_mount(
        workspace_id,
        user.id,
        mount_id,
        request,
    )
    await userspace_runtime_service.bump_workspace_generation(
        workspace_id,
        "mount_update",
    )
    return result


@router.delete(
    "/workspaces/{workspace_id}/mounts/{mount_id}",
    response_model=DeleteWorkspaceMountResponse,
)
async def delete_workspace_mount(
    workspace_id: str,
    mount_id: str,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.delete_workspace_mount(workspace_id, user.id, mount_id)
    await userspace_runtime_service.bump_workspace_generation(
        workspace_id,
        "mount_delete",
    )
    return result


@router.post(
    "/workspaces/{workspace_id}/mounts/{mount_id}/sync-preview",
    response_model=WorkspaceMountSyncPreviewResponse,
)
async def preview_workspace_mount_sync(
    workspace_id: str,
    mount_id: str,
    request: WorkspaceMountSyncPreviewRequest | None = None,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.preview_workspace_mount_sync(
        workspace_id,
        user.id,
        mount_id,
        request,
    )


@router.post(
    "/workspaces/{workspace_id}/mounts/{mount_id}/sync",
    response_model=WorkspaceMountSyncResponse,
)
async def sync_workspace_mount(
    workspace_id: str,
    mount_id: str,
    request: WorkspaceMountSyncRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.sync_workspace_mount(
        workspace_id,
        user.id,
        mount_id,
        request,
    )
    return result


@router.get("/workspaces/{workspace_id}/files", response_model=list[UserSpaceFileInfo])
async def list_workspace_files(
    workspace_id: str,
    response: Response,
    include_dirs: bool = False,
    user: Any = Depends(get_current_user),
):
    response.headers[_USERSPACE_SURFACE_HEADER] = "workspace-tree"
    response.headers[_USERSPACE_TREE_MOUNTS_HEADER] = "true"
    result = await userspace_service.list_workspace_files(
        workspace_id,
        user.id,
        include_dirs=include_dirs,
    )
    return result


@router.put(
    "/workspaces/{workspace_id}/files/{file_path:path}",
    response_model=UserSpaceFileResponse,
)
async def upsert_workspace_file(
    workspace_id: str,
    file_path: str,
    request: UpsertWorkspaceFileRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.upsert_workspace_file(workspace_id, file_path, request, user.id)
    userspace_service.invalidate_file_list_cache(workspace_id)
    await userspace_service.schedule_workspace_mount_sync_for_workspace_path(
        workspace_id,
        file_path,
    )
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "file_upsert")
    return result


@router.get(
    "/workspaces/{workspace_id}/files/{file_path:path}",
    response_model=UserSpaceFileResponse,
)
async def get_workspace_file(
    workspace_id: str,
    file_path: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.get_workspace_file(workspace_id, file_path, user.id)


@router.delete("/workspaces/{workspace_id}/files/{file_path:path}")
async def delete_workspace_file(
    workspace_id: str,
    file_path: str,
    user: Any = Depends(get_current_user),
):
    await userspace_service.delete_workspace_file(workspace_id, file_path, user.id)
    userspace_service.invalidate_file_list_cache(workspace_id)
    await userspace_service.schedule_workspace_mount_sync_for_workspace_path(
        workspace_id,
        file_path,
    )
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "file_delete")
    return {"success": True}


@router.get(
    "/workspaces/{workspace_id}/changed-file-state",
    response_model=UserSpaceChangedFileStateResponse,
)
async def get_workspace_changed_file_state(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    changed_file_paths = await userspace_service.list_workspace_changed_file_paths(
        workspace_id,
        user.id,
    )
    acknowledged_changed_file_paths = await userspace_service.list_workspace_changed_file_acknowledgements(
        workspace_id,
        user.id,
    )
    generation = await userspace_runtime_service.get_workspace_generation(workspace_id)
    return UserSpaceChangedFileStateResponse(
        workspace_id=workspace_id,
        generation=generation,
        changed_file_paths=changed_file_paths,
        acknowledged_changed_file_paths=acknowledged_changed_file_paths,
    )


@router.post(
    "/workspaces/{workspace_id}/changed-file-acknowledgements",
    response_model=UserSpaceChangedFileStateResponse,
)
async def acknowledge_workspace_changed_file_path(
    workspace_id: str,
    request: UserSpaceAcknowledgeChangedFilePathRequest,
    user: Any = Depends(get_current_user),
):
    acknowledged_changed_file_paths = await userspace_service.acknowledge_workspace_changed_file_path(
        workspace_id,
        user.id,
        request.path,
    )
    changed_file_paths = await userspace_service.list_workspace_changed_file_paths(
        workspace_id,
        user.id,
    )
    generation = await userspace_runtime_service.get_workspace_generation(workspace_id)
    return UserSpaceChangedFileStateResponse(
        workspace_id=workspace_id,
        generation=generation,
        changed_file_paths=changed_file_paths,
        acknowledged_changed_file_paths=acknowledged_changed_file_paths,
    )


@router.delete(
    "/workspaces/{workspace_id}/changed-file-acknowledgements",
    response_model=UserSpaceChangedFileStateResponse,
)
async def clear_workspace_changed_file_acknowledgements(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    acknowledged_changed_file_paths = await userspace_service.clear_workspace_changed_file_acknowledgements(
        workspace_id,
        user.id,
    )
    changed_file_paths = await userspace_service.list_workspace_changed_file_paths(
        workspace_id,
        user.id,
    )
    generation = await userspace_runtime_service.get_workspace_generation(workspace_id)
    return UserSpaceChangedFileStateResponse(
        workspace_id=workspace_id,
        generation=generation,
        changed_file_paths=changed_file_paths,
        acknowledged_changed_file_paths=acknowledged_changed_file_paths,
    )


@router.delete(
    "/workspaces/{workspace_id}/changed-file-acknowledgements/{file_path:path}",
    response_model=UserSpaceChangedFileStateResponse,
)
async def clear_workspace_changed_file_acknowledgement(
    workspace_id: str,
    file_path: str,
    user: Any = Depends(get_current_user),
):
    acknowledged_changed_file_paths = await userspace_service.clear_workspace_changed_file_acknowledgements(
        workspace_id,
        user.id,
        relative_path=file_path,
    )
    changed_file_paths = await userspace_service.list_workspace_changed_file_paths(
        workspace_id,
        user.id,
    )
    generation = await userspace_runtime_service.get_workspace_generation(workspace_id)
    return UserSpaceChangedFileStateResponse(
        workspace_id=workspace_id,
        generation=generation,
        changed_file_paths=changed_file_paths,
        acknowledged_changed_file_paths=acknowledged_changed_file_paths,
    )


@router.post(
    "/workspaces/{workspace_id}/execute-component",
    response_model=ExecuteComponentResponse,
)
async def execute_component(
    workspace_id: str,
    request: ExecuteComponentRequest,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.execute_component(workspace_id, request, user.id)


@router.post(
    "/workspaces/{workspace_id}/exec",
)
async def exec_workspace_command(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
):
    body = await request.json()
    command = (body.get("command") or "").strip()
    if not command:
        raise HTTPException(status_code=400, detail="command is required")
    # Preserve omission/null so the service applies the current administrator
    # default and validates explicit values through the shared policy.
    timeout_seconds = body.get("timeout_seconds")
    cwd = (body.get("cwd") or "").strip() or None
    result = await userspace_runtime_service.exec_workspace_command(
        workspace_id=workspace_id,
        user_id=user.id,
        command=command,
        timeout_seconds=timeout_seconds,
        cwd=cwd,
    )
    return result


@router.get(
    "/workspaces/{workspace_id}/share-links",
    response_model=UserSpaceWorkspaceShareLinkListResponse,
)
async def list_workspace_share_links(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(request)
    response = await userspace_service.list_workspace_share_links(
        workspace_id,
        user.id,
        base_url=base_url,
    )
    return response.model_copy(
        update={
            "links": [_apply_share_link_variants(link, base_url=base_url) for link in response.links],
        }
    )


@router.get("/workspaces/{workspace_id}/share-links/events")
async def stream_workspace_share_link_events(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(request)

    async def list_share_links() -> Any:
        response = await userspace_service.list_workspace_share_links(
            workspace_id,
            user.id,
            base_url=base_url,
        )
        return response.model_copy(
            update={
                "links": [_apply_share_link_variants(link, base_url=base_url) for link in response.links],
            }
        )

    initial_payload = await list_share_links()

    async def event_stream() -> AsyncIterator[str]:
        last_payload: str | None = None
        payload = initial_payload
        first_iteration = True
        while True:
            if await request.is_disconnected():
                break
            try:
                if not first_iteration:
                    payload = await list_share_links()
                else:
                    first_iteration = False
                payload_json = json.dumps(payload.model_dump(mode="json"))
                if payload_json != last_payload:
                    last_payload = payload_json
                    yield f"event: share_links\ndata: {payload_json}\n\n"
                else:
                    yield ": keepalive\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
            await asyncio.sleep(5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post(
    "/workspaces/{workspace_id}/share-links",
    response_model=UserSpaceWorkspaceShareLink,
)
async def create_workspace_share_link(
    workspace_id: str,
    request: Request,
    body: CreateWorkspaceShareLinkRequest = Body(default_factory=CreateWorkspaceShareLinkRequest),
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(request)
    link = await userspace_service.create_workspace_share_link(
        workspace_id,
        user.id,
        base_url=base_url,
        label=body.label,
    )
    return _apply_share_link_variants(
        link,
        base_url=base_url,
        access_mode="token",
        has_share_link=True,
    )


@router.get(
    "/workspaces/{workspace_id}/share-link",
    response_model=UserSpaceWorkspaceShareLinkStatus,
)
async def get_workspace_share_link(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(request)
    status = await userspace_service.get_workspace_share_link_status(
        workspace_id,
        user.id,
        base_url=base_url,
    )
    return _apply_share_link_variants(status, base_url=base_url)


@router.delete(
    "/workspaces/{workspace_id}/share-links/{share_id}",
    status_code=204,
)
async def delete_workspace_share_link(
    workspace_id: str,
    share_id: str,
    user: Any = Depends(get_current_user),
):
    await userspace_service.delete_workspace_share_link(
        workspace_id,
        share_id,
        user.id,
    )
    return Response(status_code=204)


@router.put(
    "/workspaces/{workspace_id}/share-links/{share_id}",
    response_model=UserSpaceWorkspaceShareLinkStatus,
)
async def update_workspace_share_link_label(
    workspace_id: str,
    share_id: str,
    body: UpdateWorkspaceShareLinkRequest,
    base_request: Request,
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(base_request)
    status = await userspace_service.update_workspace_share_link_label(
        workspace_id,
        share_id,
        body.label,
        user.id,
        base_url=base_url,
    )
    return _apply_share_link_variants(status, base_url=base_url)


@router.put(
    "/workspaces/{workspace_id}/share-links/{share_id}/access",
    response_model=UserSpaceWorkspaceShareLinkStatus,
)
async def update_workspace_share_access(
    workspace_id: str,
    share_id: str,
    request: UpdateWorkspaceShareAccessRequest,
    base_request: Request,
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(base_request)
    status = await userspace_service.update_workspace_share_access(
        workspace_id,
        share_id,
        request,
        user.id,
        base_url=base_url,
    )
    return _apply_share_link_variants(status, base_url=base_url)


@router.put(
    "/workspaces/{workspace_id}/share-links/{share_id}/slug",
    response_model=UserSpaceWorkspaceShareLinkStatus,
)
async def update_workspace_share_slug(
    workspace_id: str,
    share_id: str,
    request: UpdateWorkspaceShareSlugRequest,
    base_request: Request,
    user: Any = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(base_request)
    status = await userspace_service.update_workspace_share_slug(
        workspace_id,
        share_id,
        request.slug,
        user.id,
        base_url=base_url,
    )
    return _apply_share_link_variants(status, base_url=base_url)


@router.get(
    "/workspaces/{workspace_id}/share-links/availability",
    response_model=WorkspaceShareSlugAvailabilityResponse,
)
async def check_workspace_share_slug_availability(
    workspace_id: str,
    slug: str = Query(min_length=1, max_length=120),
    share_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    return await userspace_service.check_workspace_share_slug_availability(
        workspace_id,
        share_id,
        slug,
        user.id,
    )


@router.get(
    "/shared/{share_token}",
    response_model=UserSpaceSharedPreviewResponse,
)
async def get_shared_preview(
    share_token: str,
    request: Request,
    user: Any | None = Depends(get_current_user_optional),
):
    return await userspace_service.get_shared_preview(
        share_token,
        current_user=user,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            share_token=share_token,
        ),
    )


@router.get(
    "/shared/{owner_username}/{share_slug}",
    response_model=UserSpaceSharedPreviewResponse,
)
async def get_shared_preview_by_slug(
    owner_username: str,
    share_slug: str,
    request: Request,
    user: Any | None = Depends(get_current_user_optional),
):
    return await userspace_service.get_shared_preview_by_slug(
        owner_username,
        share_slug,
        current_user=user,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            owner_username=owner_username,
            share_slug=share_slug,
        ),
    )


@router.post(
    "/shared/{share_token}/execute-component",
    response_model=ExecuteComponentResponse,
)
async def execute_shared_component(
    share_token: str,
    request: ExecuteComponentRequest,
    http_request: Request,
    user: Any | None = Depends(get_current_user_optional),
):
    return await userspace_service.execute_shared_component(
        share_token,
        request,
        current_user=user,
        share_auth_token=share_auth_token_from_request(
            http_request.headers,
            http_request.cookies,
            share_token=share_token,
        ),
    )


@router.post(
    "/shared/{owner_username}/{share_slug}/execute-component",
    response_model=ExecuteComponentResponse,
)
async def execute_shared_component_by_slug(
    owner_username: str,
    share_slug: str,
    request: ExecuteComponentRequest,
    http_request: Request,
    user: Any | None = Depends(get_current_user_optional),
):
    return await userspace_service.execute_shared_component_by_slug(
        owner_username,
        share_slug,
        request,
        current_user=user,
        share_auth_token=share_auth_token_from_request(
            http_request.headers,
            http_request.cookies,
            owner_username=owner_username,
            share_slug=share_slug,
        ),
    )


@router.get("/workspaces/{workspace_id}/snapshots", response_model=list[UserSpaceSnapshot])
async def list_snapshots(workspace_id: str, user: Any = Depends(get_current_user)):
    return await userspace_service.list_snapshots(workspace_id, user.id)


@router.get(
    "/workspaces/{workspace_id}/snapshots/timeline",
    response_model=UserSpaceSnapshotTimelineResponse,
)
async def get_snapshot_timeline(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.get_snapshot_timeline(workspace_id, user.id)


@router.get(
    "/workspaces/{workspace_id}/snapshots/{snapshot_id}/diff-summary",
    response_model=UserSpaceSnapshotDiffSummaryResponse,
)
async def get_snapshot_diff_summary(
    workspace_id: str,
    snapshot_id: str,
    user: Any = Depends(get_current_user),
):
    return await userspace_service.get_snapshot_diff_summary(
        workspace_id,
        snapshot_id,
        user.id,
    )


@router.get(
    "/workspaces/{workspace_id}/snapshots/{snapshot_id}/file-diff",
    response_model=UserSpaceSnapshotFileDiffResponse,
)
async def get_snapshot_file_diff(
    workspace_id: str,
    snapshot_id: str,
    file_path: str = Query(min_length=1),
    user: Any = Depends(get_current_user),
):
    return await userspace_service.get_snapshot_file_diff(
        workspace_id,
        snapshot_id,
        file_path,
        user.id,
    )


@router.post("/workspaces/{workspace_id}/snapshots", response_model=UserSpaceSnapshot)
async def create_snapshot(
    workspace_id: str,
    request: CreateSnapshotRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.create_snapshot(workspace_id, user.id, request.message)
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "snapshot")

    # Per-message snapshot link: anchor the new snapshot to the latest message
    # in the active conversation when one was supplied. "Latest only" semantics
    # are enforced by upsert on (conversation_id, message_id).
    if request.conversation_id:
        try:
            conv = await repository.get_conversation(request.conversation_id)
            if conv and (conv.workspace_id or "") == workspace_id and conv.messages:
                last_msg = conv.messages[-1]
                if last_msg.message_id:
                    # User-side anchor includes the message; assistant-side anchor
                    # excludes the assistant reply ("before assistant reply").
                    keep_count = len(conv.messages) if last_msg.role == "user" else len(conv.messages) - 1
                    if keep_count >= 0:
                        await repository.upsert_message_snapshot_link(
                            conversation_id=conv.id,
                            workspace_id=workspace_id,
                            message_id=last_msg.message_id,
                            snapshot_id=result.id,
                            restore_message_count=keep_count,
                        )
        except Exception:
            # Link creation is best-effort; never block snapshot creation on it.
            pass

    return result


@router.post(
    "/workspaces/{workspace_id}/snapshots/{snapshot_id}/restore",
    response_model=RestoreSnapshotResponse,
)
async def restore_snapshot(
    workspace_id: str,
    snapshot_id: str,
    user: Any = Depends(get_current_user),
):
    snapshot = await userspace_service.restore_snapshot(
        workspace_id,
        snapshot_id,
        user.id,
    )
    await userspace_runtime_service.invalidate_workspace_runtime_state(workspace_id)
    timeline = await userspace_service.get_snapshot_timeline(workspace_id, user.id)
    return RestoreSnapshotResponse(
        restored_snapshot_id=snapshot.id,
        file_count=snapshot.file_count,
        current_branch_id=snapshot.branch_id,
        has_previous=timeline.has_previous,
        has_next=timeline.has_next,
    )


@router.patch(
    "/workspaces/{workspace_id}/snapshots/{snapshot_id}",
    response_model=UserSpaceSnapshot,
)
async def update_snapshot(
    workspace_id: str,
    snapshot_id: str,
    request: UpdateSnapshotRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.update_snapshot(
        workspace_id,
        snapshot_id,
        request,
        user.id,
    )
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "snapshot")
    return result


@router.post(
    "/workspaces/{workspace_id}/snapshots/previous",
    response_model=RestoreSnapshotResponse,
)
async def restore_previous_snapshot(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    snapshot = await userspace_service.navigate_snapshot_previous(workspace_id, user.id)
    await userspace_runtime_service.invalidate_workspace_runtime_state(workspace_id)
    timeline = await userspace_service.get_snapshot_timeline(workspace_id, user.id)
    return RestoreSnapshotResponse(
        restored_snapshot_id=snapshot.id,
        file_count=snapshot.file_count,
        current_branch_id=snapshot.branch_id,
        has_previous=timeline.has_previous,
        has_next=timeline.has_next,
    )


@router.post(
    "/workspaces/{workspace_id}/snapshots/next",
    response_model=RestoreSnapshotResponse,
)
async def restore_next_snapshot(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    snapshot = await userspace_service.navigate_snapshot_next(workspace_id, user.id)
    await userspace_runtime_service.invalidate_workspace_runtime_state(workspace_id)
    timeline = await userspace_service.get_snapshot_timeline(workspace_id, user.id)
    return RestoreSnapshotResponse(
        restored_snapshot_id=snapshot.id,
        file_count=snapshot.file_count,
        current_branch_id=snapshot.branch_id,
        has_previous=timeline.has_previous,
        has_next=timeline.has_next,
    )


@router.post(
    "/workspaces/{workspace_id}/snapshots/switch-branch",
    response_model=UserSpaceSnapshotTimelineResponse,
)
async def switch_snapshot_branch(
    workspace_id: str,
    request: SwitchSnapshotBranchRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.switch_snapshot_branch(workspace_id, request, user.id)
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "snapshot")
    return result


@router.post(
    "/workspaces/{workspace_id}/snapshots/create-branch",
    response_model=UserSpaceSnapshotTimelineResponse,
)
async def create_snapshot_branch(
    workspace_id: str,
    request: CreateSnapshotBranchRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.create_snapshot_branch(workspace_id, user.id, name=request.name)
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "snapshot")
    return result


@router.post(
    "/workspaces/{workspace_id}/snapshots/promote-branch",
    response_model=UserSpaceSnapshotTimelineResponse,
)
async def promote_branch_to_main(
    workspace_id: str,
    request: PromoteBranchToMainRequest,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.promote_branch_to_main(workspace_id, request.branch_id, user.id)
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "snapshot")
    return result


@router.delete(
    "/workspaces/{workspace_id}/snapshots/{snapshot_id}",
    response_model=UserSpaceSnapshotTimelineResponse,
)
async def delete_snapshot(
    workspace_id: str,
    snapshot_id: str,
    user: Any = Depends(get_current_user),
):
    result = await userspace_service.delete_snapshot(workspace_id, snapshot_id, user.id)
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "snapshot")
    return result


@router.post(
    "/workspaces/{workspace_id}/sqlite-import-task",
    response_model=UserSpaceWorkspaceSqliteImportTask,
    status_code=202,
)
async def queue_sqlite_import_task(
    workspace_id: str,
    file: UploadFile = File(
        ...,
        description="SQL dump file (.sql, .dump, .pg, .pgsql)",
    ),
    user: Any = Depends(get_current_user),
):
    filename = file.filename or "upload.sql"
    allowed_extensions = {".sql", ".dump", ".pg", ".pgsql", ".mysql"}
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(f"Unsupported file extension '{ext}'. Accepted: {', '.join(sorted(allowed_extensions))}"),
        )
    settings = await repository.get_settings()
    max_import_size_bytes = settings.userspace_sqlite_import_max_bytes
    try:
        temp_path = await _stage_upload_file_with_limit(file, max_import_size_bytes, ext)
    finally:
        await file.close()
    try:
        is_admin = user.role == "admin"
        return await userspace_service.enqueue_workspace_sqlite_import_task(
            workspace_id,
            user.id,
            temp_path,
            filename,
            is_admin=is_admin,
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


@router.post(
    "/workspaces/{workspace_id}/sqlite-import",
    response_model=UserSpaceWorkspaceSqliteImportTask,
    status_code=202,
)
async def import_sql_to_workspace_sqlite(
    workspace_id: str,
    file: UploadFile = File(
        ...,
        description="SQL dump file (.sql, .dump, .pg, .pgsql)",
    ),
    user: Any = Depends(get_current_user),
):
    return await queue_sqlite_import_task(workspace_id, file, user)


@router.get(
    "/workspace-sqlite-import-tasks/{task_id}",
    response_model=UserSpaceWorkspaceSqliteImportTask,
)
async def get_workspace_sqlite_import_task(
    task_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_workspace_sqlite_import_task(
        task_id,
        user.id,
        is_admin=is_admin,
    )


@router.get(
    "/workspaces/{workspace_id}/sqlite-import-task",
    response_model=UserSpaceWorkspaceSqliteImportTask | None,
)
async def get_latest_workspace_sqlite_import_task(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await userspace_service.get_latest_workspace_sqlite_import_task(
        workspace_id,
        user.id,
        is_admin=is_admin,
    )


# ---------------------------------------------------------------------------
# SQLite Inspector endpoints
# ---------------------------------------------------------------------------


def _resolved_sqlite_owner_workspace_id(workspace_id: str, owner_workspace_id: str | None) -> str:
    candidate = str(owner_workspace_id or "").strip()
    if not candidate or candidate == workspace_id:
        return workspace_id
    return candidate


def _serialize_inspector_table(
    summary: sqlite_inspector_helpers.TableSummary,
) -> SqliteInspectorTableSummary:
    return SqliteInspectorTableSummary(
        name=summary.name,
        type=summary.type,
        row_count=summary.row_count,
    )


def _serialize_inspector_column(
    column: sqlite_inspector_helpers.ColumnInfo,
) -> SqliteInspectorColumnInfo:
    return SqliteInspectorColumnInfo(
        name=column.name,
        type=column.type,
        not_null=column.not_null,
        primary_key=column.primary_key,
        primary_key_position=column.primary_key_position,
        default_value=column.default_value,
    )


def _serialize_inspector_schema(
    schema: sqlite_inspector_helpers.TableSchema,
) -> SqliteInspectorTableSchema:
    return SqliteInspectorTableSchema(
        name=schema.name,
        type=schema.type,
        columns=[_serialize_inspector_column(c) for c in schema.columns],
        indexes=[
            SqliteInspectorIndexInfo(
                name=idx.name,
                unique=idx.unique,
                origin=idx.origin,
                columns=list(idx.columns),
            )
            for idx in schema.indexes
        ],
        foreign_keys=[
            SqliteInspectorForeignKeyInfo(
                id=fk.id,
                seq=fk.seq,
                from_column=fk.from_column,
                to_table=fk.to_table,
                to_column=fk.to_column,
                on_update=fk.on_update,
                on_delete=fk.on_delete,
            )
            for fk in schema.foreign_keys
        ],
        sql=schema.sql,
    )


def _column_specs_to_definitions(
    column_specs: list[Any],
) -> list[sqlite_inspector_helpers.ColumnDefinition]:
    return [_column_spec_to_definition(spec) for spec in column_specs]


def _column_spec_to_definition(
    spec: Any,
) -> sqlite_inspector_helpers.ColumnDefinition:
    return sqlite_inspector_helpers.ColumnDefinition(
        name=spec.name,
        type=spec.type,
        not_null=spec.not_null,
        primary_key=spec.primary_key,
        default_value=spec.default_value,
    )


def _alteration_specs_to_definitions(
    alterations: list[Any],
) -> list[sqlite_inspector_helpers.TableAlteration]:
    return [
        sqlite_inspector_helpers.TableAlteration(
            op=step.op,
            new_table_name=step.new_table_name,
            column=_column_spec_to_definition(step.column) if step.column is not None else None,
            column_name=step.column_name,
            new_column_name=step.new_column_name,
        )
        for step in alterations
    ]


async def _snapshot_after_sqlite_mutation(
    workspace_id: str,
    user_id: str,
    label: str,
) -> None:
    snapshot = await userspace_service.create_snapshot(
        workspace_id,
        user_id,
        f"SQLite: {label}",
        auto_sync_to_scm=False,
    )
    await userspace_runtime_service.bump_workspace_generation(workspace_id, "sqlite-snapshot")
    logger.info(
        "Created SQLite inspector mutation snapshot %s for workspace %s (%s)",
        snapshot.id,
        workspace_id,
        label,
    )


async def _sqlite_database_list_payload(
    workspace_id: str,
    user_id: str,
    *,
    is_admin: bool = False,
) -> SqliteInspectorDatabaseListResponse:
    databases, total_bytes, mode = await userspace_service.list_sqlite_databases(
        workspace_id,
        user_id,
        is_admin=is_admin,
    )
    return SqliteInspectorDatabaseListResponse(
        workspace_id=workspace_id,
        databases=databases,
        total_bytes=total_bytes,
        default_database_name=sqlite_inspector_helpers.DEFAULT_DATABASE_NAME,
        persistence_mode=("exclude" if mode == "exclude" else "include"),
    )


@router.get(
    "/workspaces/{workspace_id}/sqlite/databases",
    response_model=SqliteInspectorDatabaseListResponse,
)
async def list_workspace_sqlite_databases(
    workspace_id: str,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    return await _sqlite_database_list_payload(
        workspace_id,
        user.id,
        is_admin=is_admin,
    )


@router.get("/workspaces/{workspace_id}/sqlite/databases/events")
async def stream_workspace_sqlite_database_events(
    workspace_id: str,
    request: Request,
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"

    async def event_stream() -> AsyncIterator[str]:
        last_payload: str | None = None
        while True:
            if await request.is_disconnected():
                break
            try:
                payload = await _sqlite_database_list_payload(
                    workspace_id,
                    user.id,
                    is_admin=is_admin,
                )
                payload_json = json.dumps(payload.model_dump(mode="json"))
                if payload_json != last_payload:
                    last_payload = payload_json
                    yield f"event: databases\ndata: {payload_json}\n\n"
                else:
                    yield ": keepalive\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
            await asyncio.sleep(8)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post(
    "/workspaces/{workspace_id}/sqlite/databases",
    response_model=SqliteInspectorInitializeResponse,
    status_code=201,
)
async def initialize_workspace_sqlite_database(
    workspace_id: str,
    request: SqliteInspectorInitializeRequest = Body(default_factory=SqliteInspectorInitializeRequest),
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    summary, promoted = await userspace_service.initialize_sqlite_database(
        workspace_id,
        user.id,
        database_name=request.database_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"initialize database {summary.name}",
    )
    return SqliteInspectorInitializeResponse(
        workspace_id=workspace_id,
        database=summary,
        mode_promoted=promoted,
        persistence_mode=summary.persistence_mode,
    )


@router.delete(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}",
    response_model=SqliteInspectorDeleteDatabaseResponse,
)
async def delete_workspace_sqlite_database(
    workspace_id: str,
    database_name: str,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    await userspace_service.delete_sqlite_database(
        workspace_id,
        user.id,
        database_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"delete database {database_name}",
    )
    return SqliteInspectorDeleteDatabaseResponse(
        workspace_id=workspace_id,
        database_name=database_name,
    )


@router.get("/workspaces/{workspace_id}/sqlite/databases/{database_name}/export")
async def export_workspace_sqlite_database(
    workspace_id: str,
    database_name: str,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    copy_path = await userspace_service.export_sqlite_database(
        workspace_id,
        user.id,
        database_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    return FileResponse(
        path=copy_path,
        filename=database_name,
        media_type="application/vnd.sqlite3",
        background=BackgroundTask(lambda: Path(copy_path).unlink(missing_ok=True)),
    )


@router.post(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/import",
    response_model=SqliteInspectorImportDatabaseResponse,
)
async def import_workspace_sqlite_database(
    workspace_id: str,
    database_name: str,
    database_file: UploadFile = File(...),
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(database_file.filename or database_name).suffix or ".sqlite3") as tmp:
        shutil.copyfileobj(database_file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        summary, promoted = await userspace_service.import_sqlite_database(
            workspace_id,
            user.id,
            database_name,
            tmp_path,
            owner_workspace_id=owner_workspace_id,
            is_admin=is_admin,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"import database {summary.name}",
    )
    return SqliteInspectorImportDatabaseResponse(
        workspace_id=workspace_id,
        database=summary,
        mode_promoted=promoted,
    )


@router.get(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables",
    response_model=SqliteInspectorTableListResponse,
)
async def list_workspace_sqlite_tables(
    workspace_id: str,
    database_name: str,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    summary, tables = await userspace_service.list_sqlite_tables(
        workspace_id,
        user.id,
        database_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    return SqliteInspectorTableListResponse(
        workspace_id=workspace_id,
        database=summary,
        tables=[_serialize_inspector_table(t) for t in tables],
        persistence_mode=summary.persistence_mode,
        mode_promoted=False,
    )


@router.post(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables",
    response_model=SqliteInspectorCreateTableResponse,
    status_code=201,
)
async def create_workspace_sqlite_table(
    workspace_id: str,
    database_name: str,
    request: SqliteInspectorCreateTableRequest,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    summary, promoted = await userspace_service.create_sqlite_table(
        workspace_id,
        user.id,
        database_name,
        request.name,
        _column_specs_to_definitions(request.columns),
        without_rowid=request.without_rowid,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"create table {request.name}",
    )
    return SqliteInspectorCreateTableResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        table=_serialize_inspector_table(summary),
        mode_promoted=promoted,
    )


@router.get(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/schema",
    response_model=SqliteInspectorTableSchemaResponse,
)
async def get_workspace_sqlite_table_schema(
    workspace_id: str,
    database_name: str,
    table_name: str,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    schema = await userspace_service.get_sqlite_table_schema(
        workspace_id,
        user.id,
        database_name,
        table_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    return SqliteInspectorTableSchemaResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        schema=_serialize_inspector_schema(schema),
    )


@router.patch(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/schema",
    response_model=SqliteInspectorAlterTableResponse,
)
async def alter_workspace_sqlite_table(
    workspace_id: str,
    database_name: str,
    table_name: str,
    request: SqliteInspectorAlterTableRequest,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    alterations = _alteration_specs_to_definitions(request.alterations)
    schema, promoted = await userspace_service.alter_sqlite_table(
        workspace_id,
        user.id,
        database_name,
        table_name,
        alterations,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"alter table {table_name}",
    )
    return SqliteInspectorAlterTableResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        schema=_serialize_inspector_schema(schema),
        mode_promoted=promoted,
    )


@router.delete(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}",
    response_model=SqliteInspectorDropTableResponse,
)
async def drop_workspace_sqlite_table(
    workspace_id: str,
    database_name: str,
    table_name: str,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    promoted = await userspace_service.drop_sqlite_table(
        workspace_id,
        user.id,
        database_name,
        table_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"drop table {table_name}",
    )
    return SqliteInspectorDropTableResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        table_name=table_name,
        mode_promoted=promoted,
    )


@router.get("/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/export")
async def export_workspace_sqlite_table(
    workspace_id: str,
    database_name: str,
    table_name: str,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    csv_text = await userspace_service.export_sqlite_table_csv(
        workspace_id,
        user.id,
        database_name,
        table_name,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    safe_name = sqlite_inspector_helpers.validate_identifier(table_name, kind="Table name")
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.csv"'},
    )


@router.post(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/import",
    response_model=SqliteInspectorImportTableResponse,
)
async def import_workspace_sqlite_table(
    workspace_id: str,
    database_name: str,
    table_name: str,
    csv_file: UploadFile = File(...),
    replace: bool = Form(default=False),
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    csv_bytes = await csv_file.read()
    try:
        csv_text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV file must be UTF-8 encoded") from exc
    summary, promoted = await userspace_service.import_sqlite_table_csv(
        workspace_id,
        user.id,
        database_name,
        table_name,
        csv_text,
        replace=replace,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"import table {table_name}",
    )
    return SqliteInspectorImportTableResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        table=_serialize_inspector_table(summary),
        mode_promoted=promoted,
    )


@router.get(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/rows",
    response_model=SqliteInspectorRowPage,
)
async def list_workspace_sqlite_rows(
    workspace_id: str,
    database_name: str,
    table_name: str,
    limit: int = Query(default=sqlite_inspector_helpers.DEFAULT_ROW_PAGE_SIZE, ge=1, le=sqlite_inspector_helpers.MAX_ROW_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    order_by: str | None = Query(default=None, max_length=64),
    order_direction: str = Query(default="asc"),
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    page = await userspace_service.list_sqlite_rows(
        workspace_id,
        user.id,
        database_name,
        table_name,
        limit=limit,
        offset=offset,
        order_by=order_by,
        order_direction=order_direction,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    return SqliteInspectorRowPage(
        workspace_id=workspace_id,
        database_name=database_name,
        table_name=table_name,
        columns=[_serialize_inspector_column(c) for c in page.columns],
        rows=page.rows,
        total=page.total,
        limit=page.limit,
        offset=page.offset,
        elapsed_ms=page.elapsed_ms,
    )


@router.post(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/rows",
    response_model=SqliteInspectorRowMutationResponse,
    status_code=201,
)
async def insert_workspace_sqlite_row(
    workspace_id: str,
    database_name: str,
    table_name: str,
    request: SqliteInspectorRowMutationRequest,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    row, promoted = await userspace_service.insert_sqlite_row(
        workspace_id,
        user.id,
        database_name,
        table_name,
        request.values,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"insert row in {table_name}",
    )
    return SqliteInspectorRowMutationResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        table_name=table_name,
        row=row,
        mode_promoted=promoted,
    )


@router.patch(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/rows",
    response_model=SqliteInspectorRowMutationResponse,
)
async def update_workspace_sqlite_row(
    workspace_id: str,
    database_name: str,
    table_name: str,
    request: SqliteInspectorRowUpdateRequest,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    row, promoted = await userspace_service.update_sqlite_row(
        workspace_id,
        user.id,
        database_name,
        table_name,
        request.row_key,
        request.values,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"update row in {table_name}",
    )
    return SqliteInspectorRowMutationResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        table_name=table_name,
        row=row,
        mode_promoted=promoted,
    )


@router.delete(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/tables/{table_name}/rows",
    response_model=SqliteInspectorRowDeleteResponse,
)
async def delete_workspace_sqlite_row(
    workspace_id: str,
    database_name: str,
    table_name: str,
    request: SqliteInspectorRowDeleteRequest,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    promoted = await userspace_service.delete_sqlite_row(
        workspace_id,
        user.id,
        database_name,
        table_name,
        request.row_key,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    await _snapshot_after_sqlite_mutation(
        _resolved_sqlite_owner_workspace_id(workspace_id, owner_workspace_id),
        user.id,
        f"delete row from {table_name}",
    )
    return SqliteInspectorRowDeleteResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        table_name=table_name,
        mode_promoted=promoted,
    )


@router.post(
    "/workspaces/{workspace_id}/sqlite/databases/{database_name}/query",
    response_model=SqliteInspectorSqlQueryResponse,
)
async def query_workspace_sqlite_database(
    workspace_id: str,
    database_name: str,
    request: SqliteInspectorSqlQueryRequest,
    owner_workspace_id: str | None = Query(default=None),
    user: Any = Depends(get_current_user),
):
    is_admin = user.role == "admin"
    result = await userspace_service.execute_sqlite_readonly_query(
        workspace_id,
        user.id,
        database_name,
        request.sql,
        max_rows=request.max_rows,
        owner_workspace_id=owner_workspace_id,
        is_admin=is_admin,
    )
    return SqliteInspectorSqlQueryResponse(
        workspace_id=workspace_id,
        database_name=database_name,
        columns=result.columns,
        rows=result.rows,
        row_count=result.row_count,
        truncated=result.truncated,
    )


# -----------------------------------------------------------------------------
# Admin: Hidden User Space code indexes
# -----------------------------------------------------------------------------


class WorkspaceCodeIndexAdminItem(BaseModel):
    """Admin-visible summary of one workspace code index."""

    workspace_id: str = Field(description="Workspace identifier")
    workspace_name: str = Field(description="Workspace display name")
    index_name: str = Field(description="Internal pgvector index name")
    search_mode: SearchMode | None = Field(default=None, description="Published search mode, or null for a legacy or unbuilt index")
    status: str = Field(description="Current index status")
    file_count: int = Field(description="Number of indexed files")
    chunk_count: int = Field(description="Number of indexed chunks")
    symbol_count: int = Field(description="Number of extracted symbols")
    dirty_path_count: int = Field(description="Number of pending dirty paths")
    last_indexed_at: Optional[datetime] = Field(default=None, description="Last successful indexing timestamp")
    last_reconciled_at: Optional[datetime] = Field(default=None, description="Last reconciliation timestamp")
    last_error: Optional[str] = Field(default=None, description="Most recent error message")
    created_at: datetime = Field(description="State row creation timestamp")
    updated_at: datetime = Field(description="State row last update timestamp")


class WorkspaceCodeIndexAdoption(BaseModel):
    """Explicitly replace a workspace index's search policy during a full rebuild."""

    search_mode: SearchMode
    adopt_search_settings: Literal[True]


class WorkspaceCodeIndexAdminActionResponse(BaseModel):
    """Response from a code index admin action."""

    workspace_id: str
    success: bool


class WorkspaceCodeIndexReconcileResponse(BaseModel):
    """Response from a manual reconcile-now request."""

    scheduled_count: int = Field(description="Number of workspaces scheduled for reconciliation")


@router.get(
    "/code-indexes",
    response_model=List[WorkspaceCodeIndexAdminItem],
    tags=["User Space Code Indexes"],
)
async def list_workspace_code_indexes(_user: Any = Depends(require_admin)):
    """List all hidden workspace code index states. Admin only."""
    db = await get_db()
    rows = await db.query_raw(
        """
        SELECT
            s.workspace_id,
            w.name AS workspace_name,
            s.index_name,
            active.policy->>'mode' AS search_mode,
            s.status,
            s.file_count,
            s.chunk_count,
            s.symbol_count,
            COUNT(d.id)::int AS dirty_path_count,
            s.last_indexed_at,
            s.last_reconciled_at,
            s.last_error,
            s.created_at,
            s.updated_at
        FROM workspace_code_index_states s
        JOIN workspaces w ON w.id = s.workspace_id
        LEFT JOIN native_search_scopes active ON active.source = 'userspace'
            AND active.index_id = s.workspace_id AND active.generation IS NOT NULL
        LEFT JOIN workspace_code_index_dirty_paths d ON d.workspace_id = s.workspace_id
        GROUP BY
            s.workspace_id,
            w.name,
            s.index_name,
            active.policy->>'mode',
            s.status,
            s.file_count,
            s.chunk_count,
            s.symbol_count,
            s.last_indexed_at,
            s.last_reconciled_at,
            s.last_error,
            s.created_at,
            s.updated_at
        ORDER BY s.updated_at DESC
        """
    )
    return [WorkspaceCodeIndexAdminItem(**row) for row in rows]


@router.get(
    "/code-indexes/jobs",
    response_model=List[WorkspaceCodeIndexJobResponse],
    tags=["User Space Code Indexes"],
)
async def list_workspace_code_index_jobs(
    limit: int = Query(default=200, ge=1, le=1000),
    _user: Any = Depends(require_admin),
):
    """List recent hidden workspace code indexing jobs. Admin only."""
    db = await get_db()
    rows = await db.query_raw(
        f"""
        SELECT
            j.id,
            j.workspace_id,
            w.name AS workspace_name,
            j.index_name,
            j.status,
            j.phase,
            j.total_files,
            j.processed_files,
            j.total_chunks,
            j.processed_chunks,
            j.current_file,
            j.error_message,
            j.created_at,
            j.started_at,
            j.completed_at,
            j.waiting_for_job_id,
            j.cancel_requested
        FROM workspace_code_index_jobs j
        JOIN workspaces w ON w.id = j.workspace_id
        ORDER BY j.created_at DESC
        LIMIT {limit}
        """
    )
    return [WorkspaceCodeIndexJobResponse(**row) for row in rows]


@router.post(
    "/code-indexes/jobs/{job_id}/cancel",
    tags=["User Space Code Indexes"],
)
async def cancel_workspace_code_index_job(
    job_id: str,
    _user: Any = Depends(require_admin),
):
    """Cancel a pending or indexing workspace code index job. Admin only."""
    cancelled = await workspace_code_index_service.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(status_code=400, detail="Job cannot be cancelled")
    return {"job_id": job_id, "success": True}


@router.post(
    "/code-indexes/{workspace_id}/reindex",
    response_model=WorkspaceCodeIndexAdminActionResponse,
    tags=["User Space Code Indexes"],
)
async def reindex_workspace_code_index(
    workspace_id: str,
    request: WorkspaceCodeIndexAdoption | None = None,
    _user: Any = Depends(require_admin),
):
    """Queue a full rebuild, preserving the current search policy unless explicitly replaced."""
    if request is None:
        await workspace_code_index_service.mark_dirty(workspace_id, operation="reindex")
    else:
        await workspace_code_index_service.mark_dirty(workspace_id, operation="reindex", search_mode=request.search_mode, adopt_search_settings=True)
    return WorkspaceCodeIndexAdminActionResponse(workspace_id=workspace_id, success=True)


@router.delete(
    "/code-indexes/{workspace_id}",
    response_model=WorkspaceCodeIndexAdminActionResponse,
    tags=["User Space Code Indexes"],
)
async def delete_workspace_code_index_admin(
    workspace_id: str,
    _user: Any = Depends(require_admin),
):
    """Delete a hidden workspace code index and all related state. Admin only."""
    await workspace_code_index_service.delete_workspace_index(workspace_id)
    return WorkspaceCodeIndexAdminActionResponse(workspace_id=workspace_id, success=True)


@router.post(
    "/code-indexes/reconcile-now",
    response_model=WorkspaceCodeIndexReconcileResponse,
    tags=["User Space Code Indexes"],
)
async def reconcile_workspace_code_indexes_now(_user: Any = Depends(require_admin)):
    """Schedule reconciliation for all persisted dirty code index rows plus missing baselines. Admin only."""
    scheduled = await workspace_code_index_service.reconcile_stale_workspaces(include_missing=True)
    return WorkspaceCodeIndexReconcileResponse(scheduled_count=len(scheduled))
