"""
Indexer API routes.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import importlib
import io
import json
import math
import os
import posixpath
import re
import secrets
import selectors
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import types
import uuid
import zipfile
from collections import defaultdict
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, AsyncIterator, Awaitable, Callable, Coroutine, Dict, List, Literal, Optional, cast
from urllib.parse import urlsplit

import anyio
import httpx
import psycopg2  # type: ignore[import-untyped]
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
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from psycopg2 import extensions as pg_extensions  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ragtime.chat_runtime.payloads import (
    build_chat_diagnostic_command_payload,
    build_chat_diagnostic_rejection_payload,
    normalize_chat_diagnostic_timeout_seconds,
    resolve_chat_diagnostic_conversation_id,
)
from ragtime.chat_runtime.presets import CHAT_DIAGNOSTIC_BUILTIN_TOOL_IDS, CHAT_DIAGNOSTIC_COMMAND_TOOL_ID, CHAT_LEGACY_BUILTIN_TOOL_ID_ALIASES
from ragtime.chat_runtime.service import chat_runtime_service
from ragtime.config.settings import settings
from ragtime.content_protection.hosted import (
    authorize_history,
    authorize_inbound,
)
from ragtime.content_protection.hosted import (
    bind_context as bind_content_protection_context,
)
from ragtime.content_protection.hosted import (
    hosted_context as content_protection_context,
)
from ragtime.content_protection.models import ContentProtectionError
from ragtime.core import llama_cpp, lmstudio, omlx, openrouter
from ragtime.core.app_settings import _apply_runtime_setting_hooks, invalidate_settings_cache
from ragtime.core.auth import get_browser_matched_origin, get_external_origin
from ragtime.core.claude_code import (
    ANTHROPIC_API_BASE,
    CLAUDE_CODE_AUTH_SESSION_TTL_SECONDS,
    CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE,
    ClaudeCodeLoginSession,
    build_claude_code_oauth_headers,
    complete_claude_code_login,
    get_claude_code_oauth_token,
    get_claude_code_status,
    start_claude_code_login,
)
from ragtime.core.claude_code_auth import REQUEST_PATH_WAIT_SECONDS, ClaudeCodeTokenState, ensure_claude_code_token_fresh
from ragtime.core.container_capabilities import get_container_capabilities
from ragtime.core.copilot_api import COPILOT_DEFAULT_BASE_URL, build_copilot_headers
from ragtime.core.copilot_auth import (
    ensure_copilot_token_fresh,
    exchange_github_token_for_copilot_token,
    is_copilot_token_refresh_in_progress,
)
from ragtime.core.database import InstrumentedPrisma as Prisma
from ragtime.core.database import get_db
from ragtime.core.datetimes import utc_now
from ragtime.core.docker_ssh import docker_ssh_config_from_dict, execute_docker_command_on_remote_host
from ragtime.core.embedding_models import (
    OPENAI_EMBEDDING_PRIORITY,
    get_embedding_models,
)
from ragtime.core.encryption import (
    PASSWORD_EXPORT_KDF_ALGORITHM,
    PASSWORD_EXPORT_KDF_ITERATIONS,
    InvalidToken,
    decrypt_secret,
    decrypt_with_password,
    encrypt_with_password,
    encryption_key_mismatch_detected,
)
from ragtime.core.encryption_health import recheck_encryption_key_health
from ragtime.core.event_bus import task_event_bus
from ragtime.core.generation_policy import GenerationSurface, generation_context, require_chat_generation, require_userspace_generation
from ragtime.core.git import GIT_AUTH_FAILURE_MESSAGE, GIT_REPOSITORY_ACCESS_FAILURE_MESSAGE
from ragtime.core.git import check_repo_visibility as git_check_visibility
from ragtime.core.git import fetch_branches as git_fetch_branches
from ragtime.core.logging import get_logger
from ragtime.core.model_limits import (
    MODEL_FAMILY_PATTERNS,
    clean_model_display_name,
    clean_model_variant_label,
    compose_model_display_label,
    ensure_model_metadata_loaded,
    format_model_display_label,
    get_context_limit,
    get_model_freshness_rank,
    get_output_limit,
    is_embedding_only_model,
    register_model_image_input_capability,
    register_model_reasoning_capabilities,
    register_model_supported_endpoints,
    register_openrouter_model_limits,
    requires_responses_api,
    resolve_model_family_label,
    resolve_model_provider_label,
    supports_embeddings,
    supports_function_calling,
    supports_image_input,
    supports_reasoning,
    supports_reasoning_effort,
    supports_responses_api,
    update_model_function_calling,
    update_model_limit,
    update_model_output_limit,
)
from ragtime.core.model_providers import (
    EMBEDDING_PROVIDER_NAMES,
    LLM_PROVIDER_NAMES,
    LOCAL_LLM_PROVIDER_NAMES,
    MODEL_PROVIDERS,
    get_provider,
    get_provider_label,
    normalize_provider_name,
    providers_equivalent,
    providers_same,
    resolve_model_family_from_metadata,
    resolve_provider_api_key,
    resolve_provider_base_url,
)
from ragtime.core.ocr_target import OcrTargetError, resolve_ocr_base_url, resolve_ocr_target
from ragtime.core.ollama import (
    extract_capabilities,
    extract_effective_context_length,
    get_model_details,
    is_embedding_capable,
    is_reachable,
    list_models,
)
from ragtime.core.ollama import list_models as ollama_list_models
from ragtime.core.openai_codex_auth import (
    OPENAI_CODEX_CLIENT_ID,
    OPENAI_CODEX_DEFAULT_BASE_URL,
    OPENAI_CODEX_ISSUER,
    OPENAI_CODEX_MODELS_CLIENT_VERSION,
    OPENAI_CODEX_MODELS_ENDPOINT,
    ensure_openai_codex_token_fresh,
    extract_openai_codex_account_id,
)
from ragtime.core.openai_compatible import (
    CompatibleProviderError,
    list_catalog_providers,
    normalize_base_url,
)
from ragtime.core.openai_compatible import (
    get_model as get_compatible_model,
)
from ragtime.core.openai_compatible import list_embedding_models as list_compatible_embedding_models
from ragtime.core.openai_compatible import (
    list_models as list_compatible_models,
)
from ragtime.core.openrouter_credits import get_openrouter_credit_status
from ragtime.core.performance import timed_operation, track_operation
from ragtime.core.profiles import desktop_launch
from ragtime.core.scheduling import normalize_timezone_name
from ragtime.core.security import (
    get_current_user,
    get_current_user_optional,
    require_admin,
)
from ragtime.core.sql_utils import (
    MssqlConnectionError,
    MysqlConnectionError,
    mssql_connect,
    mysql_connect,
    normalize_mssql_error_message,
)
from ragtime.core.ssh import (
    SSHConfig,
    SSHTunnel,
    WorkerAbortController,
    _resolve_host_addresses_cancellable,
    build_ssh_tunnel_config,
    execute_ssh_command,
    run_abortable_worker,
    ssh_tunnel_config_from_dict,
    test_ssh_connection,
)
from ragtime.core.tokenization import count_tokens
from ragtime.core.tool_access import ensure_tool_access_policy, filter_tool_ids_by_access
from ragtime.core.tool_timeouts import http_tool_call, resolve_http_tool_timeout
from ragtime.core.type_coercion import coerce_int_metadata, coerce_positive_int_metadata
from ragtime.core.usage_accounting import (
    _estimate_input_tokens,
    _estimate_output_tokens,
    bind_usage_attempt_task,
    create_usage_attempt,
    finalize_usage_attempt,
)
from ragtime.core.user_identity import normalize_user_identity
from ragtime.core.userspace_preview_sandbox import (
    USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS,
    USERSPACE_PREVIEW_SANDBOX_FLAG_OPTIONS,
)
from ragtime.core.vision_models import list_provider_vision_models, list_vision_models
from ragtime.core.visualization_tools import HTML_COMPONENT_TOOL_NAME, VisualizationToolType, visualization_tool_name_for_type
from ragtime.desktop_db_types import Json, WorkspaceRole
from ragtime.desktop_db_types import Prisma as DatabaseClient
from ragtime.git_webhooks.models import GitWebhookConfigResponse, GitWebhookDeliveryResponse, GitWebhookEnableResponse, GitWebhookTargetType
from ragtime.git_webhooks.repository import git_webhook_repository
from ragtime.http_api.models import (
    HttpApiAuthMode,
    HttpApiConnectionConfig,
    OpenApiCatalog,
    merge_http_api_secret_updates,
)
from ragtime.http_api.oauth import OAuthCredentialUpdate, http_api_oauth_manager
from ragtime.http_api.openapi import normalize_openapi_source
from ragtime.http_api.security import HttpApiSecurityError
from ragtime.http_api.service import HttpApiConfigurationError, http_api_broker
from ragtime.indexer.background_tasks import (
    _find_compaction_split_index,
    background_task_service,
    parse_message_content,
    rebuild_tool_messages_from_events,
    register_successful_chat_completion_handler,
)
from ragtime.indexer.chat_attachments import CHAT_ATTACHMENT_SOURCE, resolve_chat_attachment, store_chat_attachment_upload
from ragtime.indexer.chat_events import append_reasoning_event, finalize_reasoning_block
from ragtime.indexer.conversation_reads import get_conversation_read_metadata
from ragtime.indexer.conversation_tool_options import (
    load_conversation_tool_options as _load_conversation_tool_options,
)
from ragtime.indexer.conversation_tool_options import (
    normalize_conversation_tool_options,
)
from ragtime.indexer.denial_notices import persist_chat_denial
from ragtime.indexer.export_service import (
    content_disposition,
    content_source,
    create_export_spec,
    live_table_source,
    load_export_spec,
    render_export,
    table_source,
    verify_token,
)
from ragtime.indexer.faiss_refresh import FolderBusyError, reserve_folder_names
from ragtime.indexer.faiss_serialization import FaissSerializationError, safe_load_faiss
from ragtime.indexer.file_utils import get_directory_size_bytes
from ragtime.indexer.live_visualizations import (
    LiveVisualizationRefreshError,
    build_component_request_from_visualization,
    render_edited_html_component,
    render_refreshed_visualization,
)
from ragtime.indexer.models import (
    AnalyzeIndexRequest,
    AppSettings,
    ChatAttachmentUploadResponse,
    ChatMessage,
    ChatQueuedMessageResponse,
    ChatQueueResponse,
    ChatTaskResponse,
    ChatTaskStatus,
    CheckRepoVisibilityRequest,
    CompactConversationRequest,
    ConfigurationWarning,
    Conversation,
    ConversationBranch,
    ConversationBranchKind,
    ConversationBranchPointInfo,
    ConversationBranchSummary,
    ConversationCountResponse,
    ConversationMessageWindow,
    ConversationResponse,
    ConversationShareAccessMode,
    ConversationShareLink,
    ConversationShareLinkListResponse,
    ConversationShareLinkStatus,
    ConversationShareRole,
    ConversationShareSlugAvailabilityResponse,
    ConversationSummaryResponse,
    ConversationWindowEntry,
    CreateConversationBranchRequest,
    CreateConversationExportRequest,
    CreateConversationExportResponse,
    CreateConversationRequest,
    CreateConversationShareLinkRequest,
    CreateIndexRequest,
    CreateToolConfigRequest,
    CreateToolGroupRequest,
    DatabaseDiscoverOption,
    EmbeddingStatus,
    FetchBranchesRequest,
    FetchBranchesResponse,
    FilesystemAnalysisJobResponse,
    FilesystemConnectionConfig,
    FilesystemIndexJobResponse,
    IndexAnalysisResult,
    IndexConfig,
    IndexInfo,
    IndexJobResponse,
    IndexResourceStatus,
    IndexStatus,
    InfluxdbDiscoverRequest,
    InfluxdbDiscoverResponse,
    ListVisualizationBranchesResponse,
    MessageSnapshotRestoreResponse,
    ModelPreferenceRequest,
    ModelPreferenceResponse,
    MountHealthStatus,
    MssqlDiscoverRequest,
    MssqlDiscoverResponse,
    MysqlDiscoverRequest,
    MysqlDiscoverResponse,
    OcrMode,
    OcrProvider,
    PdmDiscoverRequest,
    PdmDiscoverResponse,
    PdmIndexJobResponse,
    PostgresDiscoverRequest,
    PostgresDiscoverResponse,
    ProviderPromptDebugListResponse,
    ProviderPromptDebugRecord,
    PublicShareTargetResponse,
    QueueMessageRequest,
    ReceivedConversationShare,
    RefreshLiveVisualizationRequest,
    RefreshLiveVisualizationResponse,
    ReorderToolGroupsRequest,
    ReorderToolsRequest,
    RepoVisibilityResponse,
    RetryVisualizationRequest,
    RetryVisualizationResponse,
    SchemaIndexJobResponse,
    SearchMode,
    SendMessageRequest,
    SharedConversationResponse,
    SolidworksConnectionConfig,
    SwitchConversationBranchRequest,
    SwitchVisualizationBranchRequest,
    SwitchVisualizationBranchResponse,
    ToolAccessPolicyResponse,
    ToolAccessPolicyUpdateRequest,
    ToolConfig,
    ToolGroup,
    ToolTestRequest,
    ToolType,
    TriggerFilesystemIndexRequest,
    TriggerPdmIndexRequest,
    TriggerSchemaIndexRequest,
    UpdateConversationCompactionRequest,
    UpdateConversationShareAccessRequest,
    UpdateConversationShareLinkRequest,
    UpdateHtmlComponentRequest,
    UpdateSettingsRequest,
    UpdateToolConfigRequest,
    UpdateToolGroupRequest,
    UserSpacePreviewSandboxFlagOptionResponse,
    UserSpacePreviewSettingsResponse,
    VectorStoreType,
    WorkspaceChatStateResponse,
)
from ragtime.indexer.mount_health_monitor import mount_health_monitor
from ragtime.indexer.pdm_service import pdm_indexer
from ragtime.indexer.repository import (
    FILESYSTEM_ANALYSIS_DRAFT,
    ConversationBranchMutationError,
    ConversationWindowStaleError,
    _estimate_conversation_tokens,
    _resolve_default_conversation_model,
    public_index_config_snapshot,
    repository,
    schema_or_pdm_index_source,
)
from ragtime.indexer.resource_governor import resource_governor
from ragtime.indexer.schema_service import SCHEMA_INDEXER_CAPABLE_TYPES, schema_indexer
from ragtime.indexer.title_generation import schedule_title_generation
from ragtime.indexer.tool_health import tool_health_monitor
from ragtime.indexer.tool_runtime_fields import with_runtime_fields
from ragtime.indexer.tool_selection import intersect_tool_ids, require_valid_tool_selection_mode, resolve_effective_tool_ids
from ragtime.indexer.utils import safe_tool_name
from ragtime.indexer.vector_backends import FAISS_INDEX_BASE_PATH, get_faiss_backend
from ragtime.indexer.vector_utils import count_faiss_docstore_stats
from ragtime.indexer.visualization_retry import (
    VisualizationRetryContext,
    retry_visualization_with_repair,
)
from ragtime.indexer.workspace_state import build_workspace_chat_state, summary_to_conversation_response
from ragtime.rag import rag
from ragtime.remote_client.removal import execute_windows_cleanup, is_windows_pairing_tool, validate_cleanup_request
from ragtime.remote_client.repository import remote_pairing_repository
from ragtime.search import local as local_embeddings
from ragtime.search import ownership
from ragtime.search.contracts import SearchScope
from ragtime.search.job_intent import JobIntentError
from ragtime.search.storage import SearchStore
from ragtime.skills import repository as instruction_skill_repository
from ragtime.skills.models import CreateInstructionSkill
from ragtime.solidworks.linking import MAX_LINKED_PDM_TOOLS, links_of
from ragtime.solidworks.service import solidworks_service
from ragtime.tools.influxdb import test_influxdb_connection
from ragtime.tools.mssql import test_mssql_connection
from ragtime.tools.mysql import test_mysql_connection
from ragtime.userspace.live_data import normalize_live_data_connection
from ragtime.userspace.models import ExecuteComponentRequest
from ragtime.userspace.share_auth import share_auth_token_from_request

# Resolve the workspace singletons after the RAG package has loaded its prompts.
from ragtime.core.server_services import userspace_runtime_service, userspace_service  # isort: skip

if TYPE_CHECKING:
    from prisma.models import User

if TYPE_CHECKING or desktop_launch() is None:
    from ragtime.git_webhooks.service import git_webhook_service
    from ragtime.indexer.filesystem_service import filesystem_indexer
    from ragtime.indexer.service import UPLOAD_TMP_DIR, indexer

logger = get_logger(__name__)


def notify_tools_changed() -> None:
    if desktop_launch() is not None:
        invalidate_settings_cache()
        return
    from ragtime.mcp.server import notify_tools_changed as notify_server_tools_changed  # inline-import: keep

    notify_server_tools_changed()


TOOL_CONFIG_INT_FIELDS = [
    "port",
    "ssh_tunnel_port",
    "ssh_port",
    "chunk_size",
    "chunk_overlap",
    "max_file_size_mb",
    "max_total_files",
    "schema_index_interval_hours",
    "schema_index_start_minute",
    "reindex_interval_hours",
    "reindex_start_minute",
]


def _sanitize_tool_connection_int_fields(connection_config: dict[str, Any]) -> dict[str, Any]:
    """Coerce numeric connection config fields that may arrive from forms as strings."""
    sanitized = dict(connection_config)
    for field in TOOL_CONFIG_INT_FIELDS:
        if field in sanitized:
            try:
                sanitized[field] = int(sanitized[field])
            except (ValueError, TypeError):
                pass
    return sanitized


def _discovery_ssh_tunnel_config_dict(
    request: PostgresDiscoverRequest | MssqlDiscoverRequest | MysqlDiscoverRequest | InfluxdbDiscoverRequest | PdmDiscoverRequest,
    *,
    host: str,
    port: int,
) -> dict[str, str | int | None]:
    return {
        "host": host,
        "port": port,
        "ssh_tunnel_host": request.ssh_tunnel_host,
        "ssh_tunnel_port": request.ssh_tunnel_port,
        "ssh_tunnel_user": request.ssh_tunnel_user,
        "ssh_tunnel_password": request.ssh_tunnel_password,
        "ssh_tunnel_key_path": request.ssh_tunnel_key_path,
        "ssh_tunnel_key_content": request.ssh_tunnel_key_content,
        "ssh_tunnel_key_passphrase": request.ssh_tunnel_key_passphrase,
    }


def _get_model_preferences_module() -> Any:
    return importlib.import_module("ragtime.indexer.model_preferences")


def _format_validation_error(exc: Exception) -> str:
    if not isinstance(exc, ValidationError):
        return str(exc) or "Invalid configuration"
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "input"
        message = str(error.get("msg", "Invalid value"))
        parts.append(f"{location}: {message}")
    return "; ".join(parts) or "Invalid configuration"


def _parse_solidworks_connection_config(config: dict[str, Any]) -> dict[str, Any]:
    config = {key: value for key, value in config.items() if key not in {"pdm_link", "pdm_link_name", "pdm_links_meta"}}
    links = links_of(config)
    if "pdm_links" not in config and not links and config.get("pdm_approved_folders"):
        raise HTTPException(status_code=400, detail="Approved folders need a linked PDM tool.")
    if len(links) > MAX_LINKED_PDM_TOOLS:
        raise HTTPException(status_code=400, detail="Too many linked PDM tools.")
    ids = [link["pdm_tool_id"] for link in links]
    if len(ids) != len(set(ids)):
        raise HTTPException(status_code=400, detail="Duplicate linked PDM tool.")
    try:
        parsed = SolidworksConnectionConfig.model_validate(config).model_dump()
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid SolidWorks configuration: {_format_validation_error(exc)}") from exc
    return {**{k: v for k, v in config.items() if k not in {"pdm_tool_id", "pdm_approved_folders", "pdm_allow_write"}}, **parsed}


async def _validate_solidworks_pdm_link(config: dict[str, Any]) -> None:
    links = links_of(config)
    if not links and "pdm_links" not in config and config.get("pdm_approved_folders"):
        raise HTTPException(status_code=400, detail="Approved folders need a linked PDM tool.")
    if len(links) > MAX_LINKED_PDM_TOOLS:
        raise HTTPException(status_code=400, detail="Too many linked PDM tools.")
    ids: set[str] = set()
    databases: set[str] = set()
    for entry in links:
        tool_id = entry["pdm_tool_id"]
        if tool_id in ids:
            raise HTTPException(status_code=400, detail="Duplicate linked PDM tool.")
        ids.add(tool_id)
        tool = await repository.get_tool_config(tool_id)
        if tool is None or tool.tool_type != ToolType.SOLIDWORKS_PDM:
            raise HTTPException(status_code=400, detail="The linked PDM tool does not exist.")
        database = str((tool.connection_config or {}).get("database") or "").strip().casefold()
        if database in databases:
            raise HTTPException(status_code=400, detail="Cannot link multiple PDM tools for the same vault database.")
        databases.add(database)


def _with_pdm_link(config: ToolConfig, tools: list[ToolConfig]) -> ToolConfig:
    if config.tool_type != ToolType.SOLIDWORKS:
        return config
    summary_links = []
    for entry in links_of(config.model_dump()):
        tool_id = entry["pdm_tool_id"]
        linked = next((tool for tool in tools if tool.id == tool_id and tool.tool_type == ToolType.SOLIDWORKS_PDM), None)
        pdm_conn = (linked.connection_config or {}) if linked else {}
        summary_links.append(
            {
                "tool_id": tool_id,
                "tool_name": linked.name if linked else None,
                "database": pdm_conn.get("database") if linked else None,
                "sql_user": pdm_conn.get("user") if linked else None,
                "enabled": linked.enabled if linked else False,
                "exists": linked is not None,
                "allow_write": bool(entry.get("allow_write", False)),
                "approved_folders": list(entry.get("approved_folders") or []),
            }
        )
    link = {key: summary_links[0][key] for key in ("tool_id", "tool_name", "enabled", "exists")} if len(summary_links) == 1 else None
    return config.model_copy(update={"pdm_link": link, "pdm_links": summary_links})


async def _validate_vision_ocr_target(config: IndexConfig) -> None:
    """Reject vision jobs without a resolvable provider/model target."""
    if config.ocr_mode is not OcrMode.VISION:
        return
    app_settings = await repository.get_settings()
    resolve_ocr_target(app_settings, config)


def _job_to_response(job: Any, include_vector_store_type: bool = False) -> IndexJobResponse:
    """Convert an indexer job object to an IndexJobResponse."""
    response_data = {
        "id": job.id,
        "name": job.name,
        "status": job.status,
        "phase": job.phase,
        "progress_percent": job.progress_percent,
        "clone_progress": job.clone_progress,
        "total_files": job.total_files,
        "processed_files": job.processed_files,
        "total_chunks": job.total_chunks,
        "processed_chunks": job.processed_chunks,
        "error_message": job.error_message,
        "warnings": job.warnings,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }
    if include_vector_store_type and hasattr(job, "config") and job.config:
        response_data["vector_store_type"] = job.config.vector_store_type
    return IndexJobResponse(**response_data)


def _parse_http_api_connection_config(connection_config: dict[str, Any]) -> dict[str, Any]:
    try:
        return HttpApiConnectionConfig(**connection_config).model_dump()
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid HTTP API configuration: {_format_validation_error(exc)}") from exc


def _merge_http_api_connection_config(existing_config: dict[str, Any], incoming_config: dict[str, Any]) -> dict[str, Any]:
    try:
        merged_config = merge_http_api_secret_updates(existing_config, incoming_config)
        return HttpApiConnectionConfig(**merged_config).model_dump()
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid HTTP API configuration: {_format_validation_error(exc)}") from exc


def _sanitize_http_api_error_message(exc: Exception, *, fallback: str) -> str:
    if isinstance(exc, ValidationError):
        return _format_validation_error(exc)
    if isinstance(exc, HttpApiConfigurationError):
        # HttpApiConfigurationError messages must remain fixed and value-free.
        return str(exc)
    if isinstance(exc, HttpApiSecurityError):
        return str(exc)
    if isinstance(exc, httpx.HTTPError):
        return fallback
    if isinstance(exc, ValueError):
        message = str(exc)
        lowered = message.lower()
        if any(marker in lowered for marker in ("token", "password", "authorization", "raw_openapi_document", "openapi:")):
            return fallback
        return message
    return fallback


# GitHub Copilot OAuth device flow
# We must use VSCode's Client ID to get user subscribed models
GITHUB_COPILOT_CLIENT_ID = os.getenv("GITHUB_COPILOT_CLIENT_ID", "Iv1.b507a08c87ecfe98")
GITHUB_MODELS_CATALOG_URL = "https://models.github.ai/catalog/models"
MODELS_DEV_API_URL = "https://models.dev/api.json"
OAUTH_POLLING_SAFETY_MARGIN_SECONDS = 3

# In-memory pending OAuth device requests (request_id -> request state)
_copilot_device_requests: dict[str, dict[str, Any]] = {}
_openai_codex_device_requests: dict[str, dict[str, Any]] = {}
_claude_code_login_sessions: dict[str, ClaudeCodeLoginSession] = {}

router = APIRouter(prefix="/indexes", tags=["Indexer"])

# Path to static files - React build lives under frontend/dist
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
DIST_DIR = FRONTEND_DIR / "dist"
ASSETS_DIR = DIST_DIR / "assets"


async def _cleanup_expired_claude_code_login_sessions() -> None:
    """Remove expired Claude Code auth sessions and stop their waiting CLI processes."""
    now = asyncio.get_running_loop().time()
    expired = [request_id for request_id, session in _claude_code_login_sessions.items() if session.expires_at <= now]
    for request_id in expired:
        session = _claude_code_login_sessions.pop(request_id, None)
        if session and session.process.returncode is None:
            session.process.kill()
            await session.process.wait()


# Check if running in development mode
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"

# Cache for SSH credential validation results (tool_id -> (timestamp, result))
# This allows the heartbeat to return cached deep-check results
_ssh_credential_cache: dict[str, tuple[float, ToolTestResponse]] = {}
_SSH_CREDENTIAL_CACHE_TTL = 15.0  # seconds

# Short-lived cache for external model discovery endpoints used by settings/chat
# model selectors. This avoids repeated high-latency calls during UI refreshes.
_MODEL_DISCOVERY_CACHE_TTL_SECONDS = float(os.getenv("MODEL_DISCOVERY_CACHE_TTL_SECONDS", "30"))
_model_discovery_cache: dict[str, tuple[float, "LLMModelsResponse"]] = {}
_model_discovery_inflight: dict[str, asyncio.Task["LLMModelsResponse"]] = {}
_model_discovery_lock = asyncio.Lock()

# Short-lived aggregate cache for /chat/available-models. Keyed by app_settings
# updated_at so normal settings saves invalidate immediately. Single-slot because
# only one global settings row exists; dedupe is best-effort across key changes.
_AVAILABLE_MODELS_CACHE_TTL_SECONDS = float(os.getenv("AVAILABLE_MODELS_CACHE_TTL_SECONDS", "30"))
_available_models_cache: Optional[tuple[float, str, AvailableModelsResponse]] = None
_available_models_inflight: Optional[tuple[str, asyncio.Task[AvailableModelsResponse]]] = None
_available_models_lock = asyncio.Lock()


def _resolve_github_auth_mode(
    settings: AppSettings,
    requested_mode: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve GitHub auth mode and enforce PAT/OAuth exclusivity."""
    pat_token = (settings.github_models_api_token or "").strip()
    oauth_access = (settings.github_copilot_access_token or "").strip()
    oauth_refresh = (settings.github_copilot_refresh_token or "").strip()
    has_pat = bool(pat_token)
    has_oauth = bool(oauth_access or oauth_refresh)

    mode = (requested_mode or "").strip().lower()
    if mode:
        if mode not in {"oauth", "pat"}:
            return None, "Invalid auth_mode. Supported values: oauth, pat."
        return mode, None

    if has_pat and has_oauth:
        return (
            None,
            "Both GitHub PAT and Copilot OAuth credentials are configured. Choose one authentication mode and clear the other.",
        )

    return ("pat" if has_pat else "oauth"), None


def _copilot_token_fingerprint(token: str) -> str:
    """Build a non-sensitive token fingerprint for cache keying."""
    token = token.strip()
    return f"len={len(token)}:tail={token[-8:] if token else ''}"


async def _get_or_fetch_model_discovery(
    cache_key: str,
    fetcher: Callable[[], Coroutine[Any, Any, "LLMModelsResponse"]],
    *,
    force_refresh: bool = False,
) -> "LLMModelsResponse":
    """Return cached model discovery result or dedupe concurrent refreshes."""
    now = time.monotonic()

    async with _model_discovery_lock:
        cached = None if force_refresh else _model_discovery_cache.get(cache_key)
        if cached and (now - cached[0]) < _MODEL_DISCOVERY_CACHE_TTL_SECONDS:
            return cached[1].model_copy(deep=True)

        inflight = _model_discovery_inflight.get(cache_key)
        if inflight is None:
            inflight = asyncio.create_task(fetcher())
            _model_discovery_inflight[cache_key] = inflight

    try:
        result = await inflight
    finally:
        async with _model_discovery_lock:
            current = _model_discovery_inflight.get(cache_key)
            if current is inflight:
                _model_discovery_inflight.pop(cache_key, None)

    if result.success:
        async with _model_discovery_lock:
            _model_discovery_cache[cache_key] = (
                time.monotonic(),
                result.model_copy(deep=True),
            )

    return result


def _available_models_cache_key(app_settings: Any) -> str:
    updated_at = getattr(app_settings, "updated_at", None)
    return updated_at.isoformat() if updated_at else ""


def _is_available_models_response_cacheable(response: AvailableModelsResponse) -> bool:
    # Never cache transient/incomplete states: empty catalogs, in-progress
    # discovery, or in-progress Copilot token refresh. Frontend polls those.
    return bool(response.models) and not response.models_loading and not response.copilot_refresh_in_progress


async def _get_or_build_available_models(
    cache_key: str,
    builder: Callable[[], Coroutine[Any, Any, AvailableModelsResponse]],
    current_cache_key: Optional[Callable[[], str]] = None,
) -> AvailableModelsResponse:
    """Return cached aggregate response or dedupe concurrent builders."""
    global _available_models_cache, _available_models_inflight

    now = time.monotonic()

    async with _available_models_lock:
        cached = _available_models_cache
        if cached is not None:
            stored_at, stored_key, response = cached
            if stored_key == cache_key and (now - stored_at) < _AVAILABLE_MODELS_CACHE_TTL_SECONDS:
                with track_operation("available_models.cache.hit"):
                    return response.model_copy(deep=True)
            if stored_key == cache_key:
                with track_operation("available_models.cache.expired"):
                    pass

        if _available_models_inflight is not None:
            inflight_key, inflight_task = _available_models_inflight
            if inflight_key == cache_key:
                with track_operation("available_models.cache.joined_inflight"):
                    task = inflight_task
            else:
                with track_operation("available_models.cache.miss"):
                    task = asyncio.create_task(builder())
                    _available_models_inflight = (cache_key, task)
        else:
            with track_operation("available_models.cache.miss"):
                task = asyncio.create_task(builder())
                _available_models_inflight = (cache_key, task)

    try:
        with track_operation("available_models.cache.wait"):
            result = await task
    finally:
        async with _available_models_lock:
            cur = _available_models_inflight
            if cur is not None and cur[1] is task:
                _available_models_inflight = None

    if _is_available_models_response_cacheable(result):
        store_key = current_cache_key() if current_cache_key is not None else cache_key
        async with _available_models_lock:
            # Single-slot, last completed cacheable build wins. Reads still
            # require an exact key match, so stale-key entries only cause misses.
            _available_models_cache = (
                time.monotonic(),
                store_key,
                result.model_copy(deep=True),
            )

    return result.model_copy(deep=True)


@router.get("", response_model=List[IndexInfo])
async def list_indexes(_user: User = Depends(require_admin)):
    """List document indexes and their published search modes. Admin only."""
    indexes = await indexer.list_indexes()
    if indexes:
        store = SearchStore(await get_db())
        for index in indexes:
            active = await store.active(SearchScope(index.source_type, index.name))
            index.search_mode = cast(SearchMode, active.policy.mode) if active else None
    return indexes


@router.get("/resources", response_model=IndexResourceStatus)
async def get_index_resource_status(_user: User = Depends(require_admin)) -> IndexResourceStatus:
    """Return the governor's cached resource snapshot. Admin only."""
    return IndexResourceStatus.model_validate(resource_governor.snapshot())


@router.post("/analyze", response_model=IndexAnalysisResult)
async def analyze_repository(
    request: AnalyzeIndexRequest,
    _user: User = Depends(require_admin),
):
    """
    Analyze a git repository before indexing.

    Performs a shallow clone and scans files to provide:
    - Total file count, size, and estimated chunks
    - Breakdown by file extension
    - Suggested exclusion patterns
    - Warnings about potential issues (large files, binaries, etc.)

    Use this to preview index size and tune configuration before creating an index.
    """
    try:
        return await indexer.analyze_git_repository(request)
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}") from e


@router.post("/upload/analyze", response_model=IndexAnalysisResult)
async def analyze_upload(
    file: UploadFile = File(
        ...,
        description="Archive file to analyze (.zip, .tar, .tar.gz, .tar.bz2)",
    ),
    file_patterns: str = Form(
        default="",
        description="Comma-separated glob patterns for files to include (e.g. **/*.py, **/*.md)",
    ),
    exclude_patterns: str = Form(
        default="",
        description="Comma-separated glob patterns to exclude (e.g. **/node_modules/**, **/__pycache__/**)",
    ),
    chunk_size: int = Form(default=1000, ge=100, le=4000),
    chunk_overlap: int = Form(default=200, ge=0, le=1000),
    max_file_size_kb: int = Form(default=500, ge=10, le=10000),
    search_mode: Annotated[SearchMode | None, Form()] = None,
    ocr_mode: str = Form(
        default="disabled",
        description="OCR mode: 'disabled', 'tesseract', 'vision', or legacy 'ollama'",
    ),
    ocr_provider: Optional[str] = Form(
        default=None,
        description="Provider for semantic vision OCR.",
    ),
    ocr_vision_model: Optional[str] = Form(
        default=None,
        description="Vision-capable model for OCR (e.g., 'gpt-4o')",
    ),
    _user: User = Depends(require_admin),
):
    """
    Analyze an uploaded archive before indexing.

    Extracts and scans files to provide:
    - Total file count, size, and estimated chunks
    - Breakdown by file extension
    - Suggested exclusion patterns
    - Warnings about potential issues (large files, binaries, etc.)

    Use this to preview index size and tune configuration before creating an index.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    filename_lower = file.filename.lower()
    if not any(filename_lower.endswith(ext) for ext in SUPPORTED_ARCHIVE_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Supported formats: {', '.join(SUPPORTED_ARCHIVE_EXTENSIONS)}",
        )

    try:
        # Parse patterns, defaulting file_patterns to **/* if empty
        parsed_file_patterns = [p.strip() for p in file_patterns.split(",") if p.strip()]
        if not parsed_file_patterns:
            parsed_file_patterns = ["**/*"]
        parsed_exclude_patterns = [p.strip() for p in exclude_patterns.split(",") if p.strip()]

        return await indexer.analyze_upload(
            search_mode=search_mode,
            file=file.file,
            filename=file.filename,
            file_patterns=parsed_file_patterns,
            exclude_patterns=parsed_exclude_patterns,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_file_size_kb=max_file_size_kb,
            ocr_mode=ocr_mode,
            ocr_provider=ocr_provider,
            ocr_vision_model=ocr_vision_model,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Upload analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}") from e


@router.post("/check-visibility", response_model=RepoVisibilityResponse)
async def check_repo_visibility(
    request: CheckRepoVisibilityRequest,
    _user: User = Depends(require_admin),
):
    """
    Check if a Git repository is publicly accessible.

    This is used to determine whether a token is needed for re-indexing.
    If an index_name is provided, checks if a stored token exists and is valid.

    Returns:
    - visibility: 'public', 'private', 'not_found', or 'error'
    - has_stored_token: True if a valid token is stored
    - needs_token: True if user needs to provide a token
    - message: Human-readable status message
    """
    # Get stored token if index_name provided
    stored_token = None
    if request.index_name:
        try:
            metadata = await repository.get_index_metadata(request.index_name)
            source = getattr(metadata, "source", None) if metadata else None
            encrypted_token = (
                getattr(metadata, "gitToken", None) if isinstance(source, str) and source.rstrip("/") == request.git_url.strip().rstrip("/") else None
            )
            stored_token = decrypt_secret(encrypted_token) if encrypted_token else None
        except Exception:
            pass  # No stored token available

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


@router.post("/fetch-branches", response_model=FetchBranchesResponse)
async def fetch_branches(
    request: FetchBranchesRequest,
    _user: User = Depends(require_admin),
):
    """
    Fetch branches from a Git repository.

    Uses stored token from an existing index if available, otherwise uses provided token.
    """
    # Try to get stored token from existing index if index_name provided
    candidate_supplied = "git_token" in request.model_fields_set
    token = (request.git_token.strip() or None) if request.git_token else None
    if not candidate_supplied and not token and request.index_name:
        try:
            metadata = await repository.get_index_metadata(request.index_name)
            source = getattr(metadata, "source", None) if metadata else None
            encrypted_token = (
                getattr(metadata, "gitToken", None) if isinstance(source, str) and source.rstrip("/") == request.git_url.strip().rstrip("/") else None
            )
            token = decrypt_secret(encrypted_token) if encrypted_token else None
        except Exception:
            pass  # No stored token available

    branches, error = await git_fetch_branches(
        url=request.git_url,
        token=token,
    )

    if error:
        needs_token = error in {GIT_AUTH_FAILURE_MESSAGE, GIT_REPOSITORY_ACCESS_FAILURE_MESSAGE}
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


@router.get("/{name}/webhook", response_model=GitWebhookConfigResponse)
async def get_index_webhook(name: str, request: Request, _user: Any = Depends(require_admin)) -> GitWebhookConfigResponse:
    return await git_webhook_repository.get_index_config(name, get_external_origin(request))


async def _ensure_git_index_webhook_eligible(name: str) -> None:
    metadata = await repository.get_index_metadata(name)
    if metadata is None:
        return
    if getattr(metadata, "sourceType", None) != "git":
        raise HTTPException(status_code=400, detail="Git webhooks can only be enabled for Git indexes.")
    if not str(getattr(metadata, "source", "") or "").strip():
        raise HTTPException(status_code=400, detail="Git webhook target is missing a Git source URL.")


@router.post("/{name}/webhook", response_model=GitWebhookEnableResponse, response_model_exclude_none=True)
async def enable_index_webhook(name: str, request: Request, _user: Any = Depends(require_admin)) -> GitWebhookEnableResponse:
    await _ensure_git_index_webhook_eligible(name)
    return await git_webhook_repository.enable_index(name, get_external_origin(request))


@router.post("/{name}/webhook/rotate", response_model=GitWebhookEnableResponse, response_model_exclude_none=True)
async def rotate_index_webhook_secret(name: str, request: Request, _user: Any = Depends(require_admin)) -> GitWebhookEnableResponse:
    await _ensure_git_index_webhook_eligible(name)
    return await git_webhook_repository.rotate_index_secret(name, get_external_origin(request))


@router.post("/{name}/webhook/pause", response_model=GitWebhookConfigResponse)
async def pause_index_webhook(name: str, request: Request, _user: Any = Depends(require_admin)) -> GitWebhookConfigResponse:
    await _ensure_git_index_webhook_eligible(name)
    return await git_webhook_repository.pause_index(name, get_external_origin(request))


@router.post("/{name}/webhook/resume", response_model=GitWebhookConfigResponse)
async def resume_index_webhook(name: str, request: Request, _user: Any = Depends(require_admin)) -> GitWebhookConfigResponse:
    await _ensure_git_index_webhook_eligible(name)
    response = await git_webhook_repository.resume_index(name, get_external_origin(request))
    target = await git_webhook_repository.resolve_index_target(name)
    if target is not None:
        git_webhook_service.schedule_target(target)
    return response


@router.delete("/{name}/webhook")
async def disable_index_webhook(name: str, request: Request, _user: Any = Depends(require_admin)) -> dict[str, str]:
    target = await git_webhook_repository.resolve_index_target(name)
    await git_webhook_repository.disable_index(name)
    if target is not None:
        git_webhook_service.disable_target(target)
    return {"status": "disabled"}


@router.get("/{name}/webhook/deliveries", response_model=list[GitWebhookDeliveryResponse])
async def list_index_webhook_deliveries(
    name: str,
    limit: int = Query(default=20, ge=1, le=50),
    _user: Any = Depends(require_admin),
) -> list[GitWebhookDeliveryResponse]:
    target_id = await git_webhook_repository.get_index_target_id(name)
    if target_id is None:
        raise HTTPException(status_code=404, detail="Index not found")
    return await git_webhook_repository.list_deliveries(GitWebhookTargetType.GIT_INDEX, target_id, limit=limit)


@router.get("/jobs", response_model=List[IndexJobResponse])
async def list_jobs(_user: User = Depends(require_admin)):
    """List all indexing jobs. Admin only."""
    jobs = await indexer.list_jobs()
    return [_job_to_response(job) for job in jobs]


@router.get("/jobs/{job_id}", response_model=IndexJobResponse)
async def get_job(job_id: str, _user: User = Depends(require_admin)):
    """Get status of an indexing job. Admin only."""
    job = await indexer.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return _job_to_response(job)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, _user: User = Depends(require_admin)):
    """Cancel a pending or processing job. Admin only."""
    job = await indexer.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status not in [IndexStatus.PENDING, IndexStatus.PROCESSING]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot cancel job with status '{job.status.value}'",
        )

    await indexer.cancel_job(job_id)
    return {"message": f"Job '{job_id}' cancelled successfully"}


# Supported archive extensions
SUPPORTED_ARCHIVE_EXTENSIONS = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")


@router.post("/upload", response_model=IndexJobResponse)
async def upload_and_index(
    file: UploadFile = File(
        ...,
        description="Archive file containing source code (.zip, .tar, .tar.gz, .tar.bz2)",
    ),
    name: str = Form(..., description="Name for the index"),
    description: str = Form(
        default="",
        description="Description for AI context - helps the model understand what this index contains",
    ),
    file_patterns: str = Form(
        default="",
        description="Comma-separated glob patterns for files to include (e.g. **/*.py, **/*.md)",
    ),
    exclude_patterns: str = Form(
        default="",
        description="Comma-separated glob patterns to exclude (e.g. **/node_modules/**, **/__pycache__/**)",
    ),
    chunk_size: int = Form(default=1000, ge=100, le=4000),
    chunk_overlap: int = Form(default=200, ge=0, le=1000),
    ocr_mode: str = Form(
        default="disabled",
        description="OCR mode: 'disabled', 'tesseract', 'vision', or legacy 'ollama'",
    ),
    ocr_provider: Optional[str] = Form(
        default=None,
        description="Provider for semantic vision OCR.",
    ),
    ocr_vision_model: Optional[str] = Form(
        default=None,
        description="Vision-capable model for OCR (e.g., 'gpt-4o')",
    ),
    vector_store_type: str = Form(
        default="faiss",
        description="Vector store backend: 'faiss' (in-memory, default) or 'pgvector' (PostgreSQL)",
    ),
    search_mode: Annotated[SearchMode | None, Form()] = None,
    adopt_search_settings: Annotated[bool, Form()] = False,
    _user: User = Depends(require_admin),
    _: None = Query(default=None, include_in_schema=False),
):
    """
    Upload an archive file and create a vector index from it. Admin only.

    Supported formats: .zip, .tar, .tar.gz, .tar.bz2
    The archive should contain source code files. Large codebases are supported.
    Processing happens in the background - check /jobs/{id} for status.
    """
    if adopt_search_settings and search_mode is None:
        raise HTTPException(status_code=422, detail="Adopting search settings requires search_mode")
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    filename_lower = file.filename.lower()
    if not any(filename_lower.endswith(ext) for ext in SUPPORTED_ARCHIVE_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Supported formats: {', '.join(SUPPORTED_ARCHIVE_EXTENSIONS)}",
        )

    # Parse patterns, defaulting file_patterns to **/* if empty
    parsed_file_patterns = [p.strip() for p in file_patterns.split(",") if p.strip()]
    if not parsed_file_patterns:
        parsed_file_patterns = ["**/*"]
    parsed_exclude_patterns = [p.strip() for p in exclude_patterns.split(",") if p.strip()]

    config = IndexConfig(
        name=name,
        description=description,
        file_patterns=parsed_file_patterns,
        exclude_patterns=parsed_exclude_patterns,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        ocr_mode=OcrMode(ocr_mode),
        ocr_provider=OcrProvider(ocr_provider) if ocr_provider else None,
        ocr_vision_model=ocr_vision_model,
        vector_store_type=VectorStoreType(vector_store_type),
        search_mode=search_mode,
        adopt_search_settings=adopt_search_settings,
    )

    try:
        await _validate_vision_ocr_target(config)
        job = await indexer.create_index_from_upload(file.file, file.filename, config)
        return _job_to_response(job, include_vector_store_type=True)
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OcrTargetError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Failed to start indexing job")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/git", response_model=IndexJobResponse)
async def index_from_git(
    request: CreateIndexRequest,
    _user: User = Depends(require_admin),
    _: None = Query(default=None, include_in_schema=False),
):
    """
    Create a vector index from a git repository. Admin only.

    Clones the repository and indexes the source files.
    Processing happens in the background - check /jobs/{id} for status.
    """
    if not request.git_url:
        raise HTTPException(status_code=400, detail="git_url is required")

    config = request.config or IndexConfig(name=request.name)
    config.name = request.name  # Ensure name is set
    if request.search_mode is not None:
        config.search_mode = request.search_mode
    if config.adopt_search_settings:
        raise HTTPException(status_code=422, detail="Use the reindex endpoint to adopt search settings")

    try:
        await _validate_vision_ocr_target(config)
        job = await indexer.create_index_from_git(
            git_url=request.git_url,
            branch=request.git_branch,
            config=config,
            git_token=request.git_token,
        )
        return _job_to_response(job, include_vector_store_type=True)
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OcrTargetError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Failed to start git indexing job")
        raise HTTPException(status_code=500, detail=str(e)) from e


class ReindexGitRequest(BaseModel):
    """Request to re-index from git (pull latest changes)."""

    search_mode: SearchMode | None = None
    adopt_search_settings: bool = False
    git_token: Optional[str] = Field(
        default=None,
        description="GitHub/GitLab Personal Access Token for private repos (uses stored token if not provided)",
    )


@router.post("/{name}/reindex", response_model=IndexJobResponse)
async def reindex_from_git(
    name: str,
    request: ReindexGitRequest = Body(default=ReindexGitRequest()),
    _user: User = Depends(require_admin),
    _: None = Query(default=None, include_in_schema=False),
):
    """
    Re-index an existing git-based index by pulling latest changes. Admin only.

    This endpoint fetches the latest changes from the git repository and
    re-creates the index using its configured vector store backend (FAISS or pgvector).
    Only works for indexes created from git repos.
    For private repos, uses the stored token unless a new one is provided.
    """
    if request.adopt_search_settings != (request.search_mode is not None):
        raise HTTPException(status_code=422, detail="A mode change requires both search_mode and adopt_search_settings")
    # Get existing index metadata
    metadata = await repository.get_index_metadata(name)
    if not metadata:
        raise HTTPException(status_code=404, detail="Index not found")

    if metadata.sourceType != "git":
        raise HTTPException(
            status_code=400,
            detail="Re-indexing only supported for git-based indexes. Upload-based indexes must be re-uploaded.",
        )

    if not metadata.source:
        raise HTTPException(
            status_code=400,
            detail="Git URL not found in index metadata. Cannot re-index.",
        )

    # Use provided token, or fall back to stored token (decrypt if encrypted)
    replacement_token = request.git_token.strip() if request.git_token and request.git_token.strip() else None
    if replacement_token:
        _branches, validation_error = await git_fetch_branches(metadata.source, replacement_token)
        if validation_error:
            raise HTTPException(status_code=400, detail=validation_error)

    encrypted_token = getattr(metadata, "gitToken", None)
    stored_token = decrypt_secret(encrypted_token) if encrypted_token else None
    git_token = replacement_token or stored_token

    # Get config from snapshot or use defaults
    config_snapshot = getattr(metadata, "configSnapshot", None)
    config_data: dict[str, Any] = config_snapshot if isinstance(config_snapshot, dict) else {}

    # Handle legacy enable_ocr field and convert to ocr_mode
    ocr_mode_str = config_data.get("ocr_mode", "disabled")
    if ocr_mode_str == "disabled" and config_data.get("enable_ocr", False):
        ocr_mode_str = "tesseract"  # Legacy compatibility

    backend = getattr(metadata, "vectorStoreType", None)
    config = IndexConfig(
        name=name,
        description=metadata.description or "",
        search_mode=request.search_mode or config_data.get("search_mode"),
        adopt_search_settings=request.adopt_search_settings,
        vector_store_type=VectorStoreType(backend if isinstance(backend, str) else config_data.get("vector_store_type", "faiss")),
        file_patterns=config_data.get("file_patterns", ["**/*"]),
        exclude_patterns=config_data.get("exclude_patterns", ["**/test/**", "**/tests/**", "**/__pycache__/**"]),
        chunk_size=config_data.get("chunk_size", 1000),
        chunk_overlap=config_data.get("chunk_overlap", 200),
        max_file_size_kb=config_data.get("max_file_size_kb", 500),
        ocr_mode=OcrMode(ocr_mode_str),
        ocr_provider=(OcrProvider(config_data["ocr_provider"]) if config_data.get("ocr_provider") else None),
        ocr_vision_model=config_data.get("ocr_vision_model"),
        git_clone_timeout_minutes=config_data.get("git_clone_timeout_minutes", 5),
        git_history_depth=config_data.get("git_history_depth", 1),
        reindex_interval_hours=config_data.get("reindex_interval_hours", 0),
        reindex_start_minute=config_data.get("reindex_start_minute"),
        reindex_timezone=config_data.get("reindex_timezone"),
    )

    try:
        await _validate_vision_ocr_target(config)
        job = await indexer.create_index_from_git(
            git_url=metadata.source,
            branch=(getattr(metadata, "gitBranch", None) or "main"),
            config=config,
            git_token=git_token,
        )
        return _job_to_response(job)
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OcrTargetError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Failed to start re-indexing job")
        raise HTTPException(status_code=500, detail=str(e)) from e


class RetryJobRequest(BaseModel):
    """Request to retry a failed job."""

    git_token: Optional[str] = Field(
        default=None,
        description="GitHub/GitLab Personal Access Token (uses stored token if not provided)",
    )


@router.post("/jobs/{job_id}/retry", response_model=IndexJobResponse)
async def retry_failed_job(
    job_id: str,
    request: RetryJobRequest = Body(default=RetryJobRequest()),
    _user: User = Depends(require_admin),
    _: None = Query(default=None, include_in_schema=False),
):
    """
    Retry a failed or stuck indexing job. Admin only.

    This creates a new job using the same settings as the failed job.
    For private repos, uses the stored token unless a new one is provided.
    """
    # Get the failed job
    failed_job = await repository.get_job(job_id)
    if not failed_job:
        raise HTTPException(status_code=404, detail="Job not found")

    if failed_job.status not in [IndexStatus.FAILED, IndexStatus.PROCESSING]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot retry job with status '{failed_job.status}'. Only failed or stuck jobs can be retried.",
        )

    # Validate explicit replacement before it can replace credentials in the
    # newly-created retry job. Stored-token retries continue to rely on the
    # actual Git operation.
    replacement_token = request.git_token.strip() if request.git_token and request.git_token.strip() else None
    if replacement_token and failed_job.source_type == "git" and failed_job.git_url:
        _branches, validation_error = await git_fetch_branches(failed_job.git_url, replacement_token)
        if validation_error:
            raise HTTPException(status_code=400, detail=validation_error)
    git_token = replacement_token or failed_job.git_token

    if failed_job.source_type == "git":
        if not failed_job.git_url:
            raise HTTPException(status_code=400, detail="Git URL not found in job. Cannot retry.")

        try:
            config = await indexer.restore_retry_job_config(failed_job)
            await _validate_vision_ocr_target(config)
            new_job = await indexer.create_index_from_git(
                git_url=failed_job.git_url,
                branch=failed_job.git_branch,
                config=config,
                git_token=git_token,
            )
            return _job_to_response(new_job)
        except ownership.IndexOwnershipError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (OcrTargetError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.exception("Failed to retry indexing job")
            raise HTTPException(status_code=500, detail=str(e)) from e
    elif failed_job.source_type == "upload":
        try:
            # A retry creates a new job. An in-place resume keeps its frozen target.
            config = await indexer.restore_retry_job_config(failed_job)
            await _validate_vision_ocr_target(config)
            new_job = await indexer.retry_upload_job(failed_job)
            return _job_to_response(new_job)
        except ownership.IndexOwnershipError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.exception("Failed to retry upload job")
            raise HTTPException(status_code=500, detail=str(e)) from e
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown source type: {failed_job.source_type}",
        )


@router.delete("/{name}")
async def delete_index(name: str, _user: User = Depends(require_admin)):
    """Delete an index by name. Admin only."""
    if await repository.get_active_job_for_index(name):
        raise HTTPException(status_code=409, detail="Cannot delete an index with a queued or running job.")
    # Delete files and metadata
    try:
        deleted = await indexer.delete_index(name)
        if not deleted:
            metadata = await repository.get_index_metadata(name)
            if metadata is not None and metadata.sourceType == "unknown":
                deleted = await repository.delete_index_metadata(name)
                if deleted and name not in (".", "..") and Path(name).name == name:
                    await indexer._remove_index_directory(indexer.index_base_path / name)
            if not deleted and await ownership.index_owner(await get_db(), name):
                raise HTTPException(status_code=409, detail="The name belongs to another index.")
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if deleted:
        # Remove from memory
        rag.unload_index(name)

        # Invalidate caches
        invalidate_settings_cache()

        # Rebuild agent with updated tools (without full reinit to avoid interrupting background tasks)
        try:
            await rag.rebuild_agent()
        except Exception as e:
            logger.warning(f"Failed to rebuild agent after delete: {e}")

        # Notify MCP clients about tool changes
        try:
            notify_tools_changed()
        except Exception as e:
            logger.warning(f"Failed to notify MCP about delete: {e}")

        return {"message": f"Index '{name}' deleted successfully"}

    raise HTTPException(status_code=404, detail="Index not found")


class ToggleIndexRequest(BaseModel):
    """Request to toggle index enabled status."""

    enabled: bool = Field(description="Whether the index is enabled for RAG context")


class UpdateIndexDescriptionRequest(BaseModel):
    """Request to update index description."""

    description: str = Field(description="Description for AI context")


class UpdateIndexWeightRequest(BaseModel):
    """Request to update index search weight."""

    weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Relative search weight used when aggregate_search is enabled",
    )


@router.patch("/{name}/toggle")
async def toggle_index(
    name: str,
    request: ToggleIndexRequest,
    _user: User = Depends(require_admin),
):
    """Enable or disable an index for RAG context. Admin only."""
    success = await repository.set_index_enabled(name, request.enabled)
    if not success:
        raise HTTPException(status_code=404, detail="Index not found")

    if not request.enabled:
        rag.unload_index(name)
        try:
            await rag.rebuild_agent()
        except Exception as e:
            logger.warning(f"Failed to rebuild agent after disabling index {name}: {e}")

    if request.enabled:
        try:
            await rag.initialize()
        except Exception as e:
            logger.warning(f"Failed to reinitialize RAG after enabling index {name}: {e}")

    return {
        "message": f"Index '{name}' {'enabled' if request.enabled else 'disabled'}",
        "enabled": request.enabled,
    }


@router.patch("/{name}/description")
async def update_index_description(
    name: str,
    request: UpdateIndexDescriptionRequest,
    _user: User = Depends(require_admin),
):
    """Update an index's description for AI context. Admin only."""
    success = await repository.update_index_description(name, request.description)
    if not success:
        raise HTTPException(status_code=404, detail="Index not found")
    return {
        "message": f"Description updated for '{name}'",
        "description": request.description,
    }


@router.patch("/{name}/weight")
async def update_index_weight(
    name: str,
    request: UpdateIndexWeightRequest,
    _user: User = Depends(require_admin),
):
    """Update an index's search weight. Admin only.

    Weight affects result prioritization when aggregate_search is enabled:
    - 1.0 = default/equal weighting
    - >1.0 = higher priority (more results from this index shown first)
    - <1.0 = lower priority
    - 0.0 = effectively excluded from weighted results (still searched, but deprioritized)
    """
    success = await repository.update_index_weight(name, request.weight)
    if not success:
        raise HTTPException(status_code=404, detail="Index not found")
    return {
        "message": f"Search weight updated for '{name}'",
        "weight": request.weight,
    }


class UpdateIndexConfigRequest(BaseModel):
    """Request to update index configuration for next re-index."""

    git_branch: Optional[str] = Field(default=None, description="Git branch to use for re-indexing")
    git_token: Optional[str] = Field(default=None, description="Git token to store for future re-indexing")
    file_patterns: Optional[List[str]] = Field(default=None, description="Glob patterns for files to include")
    exclude_patterns: Optional[List[str]] = Field(default=None, description="Glob patterns for files to exclude")
    chunk_size: Optional[int] = Field(default=None, ge=100, le=4000, description="Chunk size for text splitting")
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000, description="Chunk overlap for text splitting")
    max_file_size_kb: Optional[int] = Field(default=None, ge=10, le=10000, description="Maximum file size in KB")
    ocr_mode: Optional[str] = Field(
        default=None,
        description="OCR mode: 'disabled', 'tesseract', 'vision', or legacy 'ollama'",
    )
    ocr_provider: Optional[str] = Field(
        default=None,
        description="Provider for semantic vision OCR.",
    )
    ocr_vision_model: Optional[str] = Field(
        default=None,
        description="Vision-capable model for OCR (e.g., 'gpt-4o')",
    )
    git_clone_timeout_minutes: Optional[int] = Field(
        default=None,
        ge=1,
        le=480,
        description="Git clone timeout in minutes (shallow clone)",
    )
    git_history_depth: Optional[int] = Field(
        default=None,
        ge=0,
        description="Git history depth. 0=full history, 1=shallow (latest only), N=last N commits",
    )
    reindex_interval_hours: Optional[int] = Field(
        default=None,
        ge=0,
        le=8760,
        description="Hours between automatic pull & re-index (0 = manual only)",
    )
    reindex_start_minute: Optional[int] = Field(
        default=None,
        ge=0,
        le=1439,
        description="Optional local minutes-after-midnight anchor for automatic pull & re-index.",
    )
    reindex_timezone: Optional[str] = Field(
        default=None,
        description="IANA timezone used with reindex_start_minute.",
    )


@router.patch("/{name}/config")
async def update_index_config(
    name: str,
    request: UpdateIndexConfigRequest,
    _user: User = Depends(require_admin),
):
    """Update an index's configuration for the next re-index. Admin only.

    This updates the stored config snapshot that will be used when
    "Pull & Re-index" is triggered. Only works for git-based indexes.
    """
    # Get existing metadata
    metadata = await repository.get_index_metadata(name)
    if not metadata:
        raise HTTPException(status_code=404, detail="Index not found")

    if metadata.sourceType != "git":
        raise HTTPException(
            status_code=400,
            detail="Config updates only supported for git-based indexes",
        )

    if (
        request.reindex_interval_hours is not None
        and request.reindex_interval_hours > 0
        and getattr(metadata, "webhookId", None)
        and getattr(metadata, "webhookSecret", None)
    ):
        raise HTTPException(
            status_code=409,
            detail="Disable webhook delivery before enabling scheduled re-indexing.",
        )

    # Merge with existing config snapshot
    existing_snapshot = getattr(metadata, "configSnapshot", None)
    existing_config: dict[str, Any] = copy.deepcopy(existing_snapshot) if isinstance(existing_snapshot, dict) else {}
    if str(existing_config.get("ocr_mode") or "").strip().lower() == "ollama":
        existing_config["ocr_mode"] = OcrMode.VISION.value
        if "ocr_provider" not in existing_config:
            existing_config["ocr_provider"] = OcrProvider.OLLAMA.value
    clear_git_token = "git_token" in request.model_fields_set and not (request.git_token or "").strip()
    replacement_token = request.git_token.strip() if request.git_token and request.git_token.strip() else None

    if replacement_token:
        if not metadata.source:
            raise HTTPException(status_code=400, detail="Git URL not found in index metadata. Cannot validate replacement token.")
        _, validation_error = await git_fetch_branches(metadata.source, replacement_token)
        if validation_error:
            raise HTTPException(status_code=400, detail=validation_error)

    if (
        clear_git_token
        and existing_config.get("_analyze_only_git_token") is True
        and (getattr(metadata, "documentCount", 0) or 0) == 0
        and (getattr(metadata, "chunkCount", 0) or 0) == 0
        and await repository.count_jobs(name) == 0
    ):
        try:
            await repository.delete_index_metadata(name)
        except ownership.IndexOwnershipError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "message": f"Cleared analyze-only git metadata for '{name}'",
            "git_branch": getattr(metadata, "gitBranch", None),
            "config_snapshot": public_index_config_snapshot(existing_config),
        }

    # Apply editable updates while preserving server-owned provenance keys
    snapshot_updates: dict[str, Any] = {}
    if request.file_patterns is not None:
        snapshot_updates["file_patterns"] = request.file_patterns
    if request.exclude_patterns is not None:
        snapshot_updates["exclude_patterns"] = request.exclude_patterns
    if request.chunk_size is not None:
        snapshot_updates["chunk_size"] = request.chunk_size
    if request.chunk_overlap is not None:
        snapshot_updates["chunk_overlap"] = request.chunk_overlap
    if request.max_file_size_kb is not None:
        snapshot_updates["max_file_size_kb"] = request.max_file_size_kb
    if request.ocr_mode is not None:
        snapshot_updates["ocr_mode"] = request.ocr_mode
    if "ocr_provider" in request.model_fields_set:
        snapshot_updates["ocr_provider"] = normalize_provider_name(request.ocr_provider) if request.ocr_provider else None
    if "ocr_vision_model" in request.model_fields_set:
        snapshot_updates["ocr_vision_model"] = request.ocr_vision_model or None
    if request.git_clone_timeout_minutes is not None:
        snapshot_updates["git_clone_timeout_minutes"] = request.git_clone_timeout_minutes
    if request.git_history_depth is not None:
        snapshot_updates["git_history_depth"] = request.git_history_depth
    if request.reindex_interval_hours is not None:
        snapshot_updates["reindex_interval_hours"] = request.reindex_interval_hours
    if "reindex_start_minute" in request.model_fields_set:
        snapshot_updates["reindex_start_minute"] = request.reindex_start_minute
    if "reindex_timezone" in request.model_fields_set:
        snapshot_updates["reindex_timezone"] = request.reindex_timezone

    new_config = copy.deepcopy(existing_config)
    new_config.update(snapshot_updates)

    if str(new_config.get("ocr_mode") or "").strip().lower() == OcrMode.VISION.value:
        try:
            resolve_ocr_target(await repository.get_settings(), new_config)
        except OcrTargetError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    snapshot_changed = bool(snapshot_updates) or new_config != (existing_snapshot if isinstance(existing_snapshot, dict) else {})
    try:
        success = await repository.update_index_config(
            name=name,
            git_branch=request.git_branch,
            config_snapshot=new_config if snapshot_changed else None,
            git_token=replacement_token,
            clear_git_token=clear_git_token,
        )
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not success:
        raise HTTPException(status_code=500, detail="Failed to update config")

    return {
        "message": f"Config updated for '{name}'",
        "git_branch": request.git_branch or getattr(metadata, "gitBranch", None),
        "config_snapshot": public_index_config_snapshot(new_config),
    }


class RenameIndexRequest(BaseModel):
    """Request to rename an index."""

    new_name: str = Field(
        min_length=1,
        max_length=100,
        description="New name for the index (will be converted to safe identifier)",
    )


class RenameIndexResponse(BaseModel):
    """Response from renaming an index."""

    old_name: str
    new_name: str  # Safe tool name (lowercase, alphanumeric with underscores)
    display_name: str  # Human-readable name (original user input)
    message: str


@router.patch("/{name}/rename", response_model=RenameIndexResponse)
async def rename_index(
    name: str,
    request: RenameIndexRequest,
    _user: User = Depends(require_admin),
):
    """Rename a git-based index. Admin only.

    This renames both the database record and the FAISS index directory on disk.
    The MCP server will automatically pick up the new name.

    The user-provided name is automatically converted to a safe identifier using
    safe_tool_name (lowercase, alphanumeric with underscores).
    """
    # Convert user input to safe tool name
    raw_name = request.new_name.strip()
    if not raw_name:
        raise HTTPException(status_code=400, detail="New name cannot be empty")

    new_name = safe_tool_name(raw_name)
    if not new_name:
        raise HTTPException(
            status_code=400,
            detail="Name must contain at least one alphanumeric character",
        )

    # Check if names are the same
    if name == new_name:
        return RenameIndexResponse(
            old_name=name,
            new_name=new_name,
            display_name=request.new_name.strip(),
            message="Name unchanged",
        )

    # Get existing metadata
    metadata = await repository.get_index_metadata(name)
    if not metadata:
        raise HTTPException(status_code=404, detail="Index not found")

    # Check for active indexing jobs - block rename to prevent duplicate indexes
    active_job = await repository.get_active_job_for_index(name)
    if active_job:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot rename index while an indexing job is in progress. "
                f"Job '{active_job.id}' (status: {active_job.status.value}) would create "
                f"a duplicate index with the old name '{name}' when it completes. "
                f"Please wait for the job to finish or cancel it first."
            ),
        )

    # Check if new name already exists
    existing = await repository.get_index_metadata(new_name)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"An index named '{new_name}' already exists",
        )

    try:
        success = await repository.rename_index(name, new_name, display_name=raw_name, index_root=indexer.index_base_path, owner_id=metadata.id)
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not success:
        raise HTTPException(status_code=500, detail="Failed to rename index in database")

    # Invalidate caches so MCP and RAG pick up the new name
    invalidate_settings_cache()

    # Rename the index in memory (update dict key, reuse loaded FAISS data)
    # This avoids reloading from disk and prevents interrupting background tasks
    rag.rename_index(name, new_name)

    # Rebuild agent with updated tools (without full reinit to avoid interrupting background tasks)
    try:
        await rag.rebuild_agent()
    except Exception as e:
        logger.warning(f"Failed to rebuild agent after rename: {e}")

    # Notify MCP clients about tool changes
    try:
        notify_tools_changed()  # This is a sync function that schedules an async notify
    except Exception as e:
        logger.warning(f"Failed to notify MCP about rename: {e}")

    logger.info(f"Successfully renamed index '{name}' to '{new_name}' (display: '{raw_name}')")

    return RenameIndexResponse(
        old_name=name,
        new_name=new_name,
        display_name=raw_name,
        message=f"Index renamed from '{name}' to '{new_name}'",
    )


@router.get("/{name}/download")
async def download_index(name: str, _user: User = Depends(require_admin)):
    """Download FAISS index files as a zip archive. Admin only.

    Returns a zip file containing the index.faiss, index.pkl, and a
    metadata.json file with the index description, source, branch, and
    configuration snapshot so it can be restored on import.
    """
    # Validate index name (prevent path traversal)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid index name")

    # Resolve once through artifact metadata so both exported files are from
    # the active immutable generation. Legacy root-level indexes remain valid.
    try:
        metadata = await repository.get_index_metadata(name)
        from ragtime.indexer.faiss_artifacts import resolve_document_artifact_path

        index_path = resolve_document_artifact_path(
            indexer.index_base_path / name,
            getattr(metadata, "path", None) if metadata is not None else None,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid index name") from exc

    # Validate the index exists
    if not index_path.exists():
        raise HTTPException(status_code=404, detail=f"Index '{name}' not found")

    # Check that required files exist
    faiss_file = index_path / "index.faiss"
    pkl_file = index_path / "index.pkl"

    if not faiss_file.exists() or not pkl_file.exists():
        raise HTTPException(
            status_code=400,
            detail="Index files incomplete - index.faiss or index.pkl not found",
        )

    # Build metadata payload (best-effort; metadata is missing for orphan
    # indexes or before any metadata has been written)
    metadata_payload: dict[str, Any] = {
        "name": name,
        "format_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        meta = metadata
        if meta is not None:
            metadata_payload.update(
                {
                    "display_name": getattr(meta, "displayName", None),
                    "description": getattr(meta, "description", "") or "",
                    "source_type": getattr(meta, "sourceType", "upload"),
                    "source": getattr(meta, "source", None),
                    "git_branch": getattr(meta, "gitBranch", None),
                    "vector_store_type": getattr(meta, "vectorStoreType", None) or "faiss",
                    "ocr_mode": getattr(meta, "ocrMode", None) or "disabled",
                    "ocr_provider": getattr(meta, "ocrProvider", None),
                    "ocr_vision_model": getattr(meta, "ocrVisionModel", None),
                    "config_snapshot": getattr(meta, "configSnapshot", None),
                }
            )
    except Exception as meta_err:
        # Never fail the download because of metadata lookup issues
        logger.warning(f"Could not load metadata for download of '{name}': {meta_err}")

    # Create zip file in memory (can be large, run in thread)
    def _create_zip() -> io.BytesIO:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(faiss_file, arcname=f"{name}/index.faiss")
            zf.write(pkl_file, arcname=f"{name}/index.pkl")
            zf.writestr(f"{name}/metadata.json", json.dumps(metadata_payload, indent=2, default=str))
        buf.seek(0)
        return buf

    zip_buffer = await asyncio.to_thread(_create_zip)

    return StreamingResponse(
        iter([zip_buffer.getvalue()]),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={name}_index.zip"},
    )


@router.get("/filesystem/{name}/download")
async def download_filesystem_faiss_index(name: str, _user: User = Depends(require_admin)):
    """Download filesystem FAISS index files as a zip archive. Admin only.

    Returns a zip file containing the index.faiss, index.pkl, and a
    metadata.json file for the filesystem index that uses FAISS as its
    vector store. The metadata.json allows re-import on a different host.
    """
    # Validate index name (prevent path traversal)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid index name")

    # Get index path
    index_path = FAISS_INDEX_BASE_PATH / name

    # Ensure the resolved path is within FAISS_INDEX_BASE_PATH (defense in depth)
    try:
        index_path = index_path.resolve()
        if not str(index_path).startswith(str(FAISS_INDEX_BASE_PATH.resolve())):
            raise HTTPException(status_code=400, detail="Invalid index path")
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid index name") from exc

    # Validate the index exists
    if not index_path.exists():
        raise HTTPException(status_code=404, detail=f"Filesystem FAISS index '{name}' not found")

    # Check that required files exist
    faiss_file = index_path / "index.faiss"
    pkl_file = index_path / "index.pkl"

    if not faiss_file.exists() or not pkl_file.exists():
        raise HTTPException(
            status_code=400,
            detail="Index files incomplete - index.faiss or index.pkl not found",
        )

    # Build a minimal metadata payload for filesystem indexes
    metadata_payload: dict[str, Any] = {
        "name": name,
        "format_version": 1,
        "source_type": "filesystem",
        "vector_store_type": "faiss",
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }

    # Create zip file in memory (can be large, run in thread)
    def _create_zip() -> io.BytesIO:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(faiss_file, arcname=f"{name}/index.faiss")
            zf.write(pkl_file, arcname=f"{name}/index.pkl")
            zf.writestr(f"{name}/metadata.json", json.dumps(metadata_payload, indent=2, default=str))
        buf.seek(0)
        return buf

    zip_buffer = await asyncio.to_thread(_create_zip)

    return StreamingResponse(
        iter([zip_buffer.getvalue()]),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=filesystem_{name}_index.zip"},
    )


# -----------------------------------------------------------------------------
# FAISS Index Import (re-create index from an exported zip)
# -----------------------------------------------------------------------------


class ImportFaissIndexResponse(BaseModel):
    """Response from importing a FAISS index zip."""

    name: str
    display_name: Optional[str] = None
    description: str
    document_count: int
    chunk_count: int
    size_bytes: int
    source_type: str
    vector_store_type: str
    message: str
    loaded: bool
    load_error: Optional[str] = None


@router.post("/import-faiss", response_model=ImportFaissIndexResponse)
async def import_faiss_index(
    file: UploadFile = File(
        ...,
        description=(
            "Zip archive produced by the FAISS download endpoint (contains index.faiss, index.pkl, metadata.json). "
            "The native FAISS parser runs in-process without a sandbox, so import only artifacts from trusted sources."
        ),
    ),
    name: Optional[str] = Form(
        default=None,
        description="Optional override for the new index name. Defaults to the name embedded in metadata.json.",
    ),
    description: Optional[str] = Form(
        default=None,
        description="Optional description override. Defaults to the description in metadata.json.",
    ),
    overwrite: bool = Form(
        default=False,
        description="If true, replace an existing index with the same name. If false, returns 409 when the name is taken.",
    ),
    _user: User = Depends(require_admin),
):
    """Import a trusted previously-exported FAISS index zip. Admin only.

    The zip is expected to contain ``index.faiss``, ``index.pkl``, and an
    optional ``metadata.json`` produced by the download endpoint. Safe metadata
    deserialization does not sandbox the in-process native ``faiss.read_index``
    parser, so this endpoint accepts native artifacts from trusted sources only.
    The import:

    1. Extracts the archive into ``<index_base_path>/<name>/``.
    2. Reads ``metadata.json`` (if present) to restore the description, source,
       branch, and config_snapshot.
    3. Computes document/chunk counts and disk size from the restored files.
    4. Persists an ``index_metadata`` row so the index becomes searchable.
    5. Hot-loads the FAISS index into the running RAG components.
    """
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Imported file must be a .zip archive")

    # Stream the upload to a temporary file so we can read the embedded
    # metadata.json before fully unpacking. The tmp file lives next to the
    # upload tmp dir and is cleaned up even on failure.
    tmp_dir = UPLOAD_TMP_DIR / f"faiss_import_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tmp_dir / "upload.zip"
    staging_path: Path | None = None
    backup_path: Path | None = None

    try:

        def _write_upload() -> None:
            with open(zip_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

        await asyncio.to_thread(_write_upload)

        # Validate that the zip is well-formed before unpacking anything
        if not zipfile.is_zipfile(zip_path):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid zip archive")

        with zipfile.ZipFile(zip_path, "r") as zf:
            # Look for index.faiss and index.pkl (in any nested subfolder)
            names = zf.namelist()
            faiss_members = [n for n in names if n.endswith("index.faiss")]
            pkl_members = [n for n in names if n.endswith("index.pkl")]
            if not faiss_members or not pkl_members:
                raise HTTPException(
                    status_code=400,
                    detail="Archive is missing required index.faiss or index.pkl files",
                )

            # Read metadata.json (optional) for restoring description/source/etc.
            metadata_payload: dict[str, Any] = {}
            metadata_members = [n for n in names if n.endswith("metadata.json")]
            for member in metadata_members:
                try:
                    metadata_payload = json.loads(zf.read(member).decode("utf-8"))
                    break
                except Exception as meta_err:
                    logger.warning(f"Failed to parse metadata.json in import zip: {meta_err}")
                    metadata_payload = {}

        # Determine the final index name. Override wins, then metadata.json, then filename.
        raw_name: Optional[str] = name
        if not raw_name:
            raw_name = metadata_payload.get("name")
        if not raw_name:
            # Fall back to the zip filename (strip extension)
            raw_name = file.filename.rsplit(".", 1)[0]

        safe_name = safe_tool_name(raw_name)
        if not safe_name:
            raise HTTPException(status_code=400, detail="Could not derive a valid index name from upload")

        target_path = indexer.index_base_path / safe_name

        # Reject if a conflicting index exists and the user did not ask to overwrite
        if target_path.exists() and not overwrite:
            raise HTTPException(
                status_code=409,
                detail=(f"Index '{safe_name}' already exists at {target_path}. Delete it first or retry with overwrite=true."),
            )

        # Reject if metadata already exists in DB and overwrite is false
        existing_meta = await repository.get_index_metadata(safe_name)
        if existing_meta is not None and not overwrite:
            raise HTTPException(
                status_code=409,
                detail=(f"Index '{safe_name}' already has metadata. Delete it first or retry with overwrite=true."),
            )

        # Extract the archive, stripping any top-level directory so files
        # land directly under a private staging directory. The download zip always uses
        # ``{name}/`` as a prefix, so we strip that prefix when present.
        #
        # Security: every extracted member is validated to prevent zip-slip
        # attacks. Members that are directories, metadata envelopes, or that
        # resolve outside target_path are silently skipped. Only the two
        # expected FAISS data files (index.faiss, index.pkl) are accepted.
        _ALLOWED_BASENAMES: frozenset[str] = frozenset({"index.faiss", "index.pkl"})
        # This must share a filesystem with the target so publication is an
        # atomic directory rename rather than a cross-device copy.
        staging_path = indexer.index_base_path / f".{safe_name}.import-{uuid.uuid4().hex}"

        def _extract_zip() -> None:
            resolved_target = staging_path.resolve()
            staging_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    # Skip directory entries
                    if member.endswith("/"):
                        continue
                    # metadata.json is the transport envelope - skip it. The
                    # metadata is parsed above and persisted via the DB, not
                    # by extracting the file into the index directory.
                    if member.endswith("metadata.json"):
                        continue
                    # Normalise path using posixpath to avoid platform-specific
                    # separator issues; zip members always use forward slashes.
                    parts = member.split("/")
                    if len(parts) > 1 and parts[0]:
                        # Drop the first segment (the index name prefix from the zip)
                        relative = "/".join(parts[1:])
                    else:
                        relative = member

                    # --- Zip-slip containment checks ---
                    # 1. Reject empty, absolute, or drive-rooted paths.
                    if not relative:
                        logger.warning(f"FAISS import: skipping empty member path in '{member}'")
                        continue
                    if posixpath.isabs(relative):
                        logger.warning(f"FAISS import: skipping absolute member path '{member}'")
                        continue
                    # Drive-rooted paths on Windows (e.g. "C:/...")
                    if len(relative) >= 2 and relative[1] == ":":
                        logger.warning(f"FAISS import: skipping drive-rooted member path '{member}'")
                        continue
                    # 2. Reject dot or dotdot components anywhere in the path.
                    path_parts = relative.replace("\\", "/").split("/")
                    if any(p in (".", "..") for p in path_parts):
                        logger.warning(f"FAISS import: skipping traversal member path '{member}'")
                        continue
                    # 3. Restrict to the two known FAISS data file basenames.
                    basename = path_parts[-1]
                    if basename not in _ALLOWED_BASENAMES:
                        logger.warning(f"FAISS import: skipping unexpected member '{member}' (basename '{basename}' not in allowed set)")
                        continue
                    # 4. Resolve destination and confirm it stays under target_path.
                    dest_file = staging_path / relative
                    try:
                        resolved_dest = dest_file.resolve()
                    except Exception as resolve_err:
                        logger.warning(f"FAISS import: could not resolve destination for '{member}': {resolve_err}")
                        continue
                    if not str(resolved_dest).startswith(str(resolved_target) + os.sep) and resolved_dest != resolved_target:
                        logger.warning(f"FAISS import: skipping member '{member}' — resolved path '{resolved_dest}' escapes target '{resolved_target}'")
                        continue
                    dest_file.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(dest_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        await asyncio.to_thread(_extract_zip)

        # Verify the extracted files are present
        faiss_file = staging_path / "index.faiss"
        pkl_file = staging_path / "index.pkl"
        if not faiss_file.exists() or not pkl_file.exists():
            raise HTTPException(
                status_code=400,
                detail="Extracted archive is missing index.faiss or index.pkl",
            )

        # Validate the complete staged artifact before touching any existing
        # index. Metadata is safely rebuilt, then the native FAISS parser and
        # its vector-count consistency are checked in-process.
        def _validate_staged_artifact() -> tuple[int, int]:
            store = safe_load_faiss(staging_path, embeddings=None)
            return count_faiss_docstore_stats((store.docstore, store.index_to_docstore_id))

        try:
            doc_count, chunk_count = await asyncio.to_thread(_validate_staged_artifact)
        except FaissSerializationError as exc:
            raise HTTPException(status_code=400, detail="Unsafe or malformed FAISS artifact") from exc
        size_bytes = await asyncio.to_thread(get_directory_size_bytes, staging_path)

        # Pull restored values from metadata.json (overridable by form fields)
        description_value = description if description is not None else metadata_payload.get("description", "") or ""
        display_name_value = metadata_payload.get("display_name")
        source_type = "git" if metadata_payload.get("source_type") == "git" and metadata_payload.get("source") else "upload"
        source_value = metadata_payload.get("source")
        git_branch_value = metadata_payload.get("git_branch") if source_type == "git" else None
        config_snapshot = metadata_payload.get("config_snapshot")
        # Filesystem-imported zips carry an empty config snapshot; replace
        # with a minimal stub so the UI shows reasonable defaults
        if not config_snapshot:
            config_snapshot = {
                "file_patterns": ["**/*"],
                "exclude_patterns": [],
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "max_file_size_kb": 500,
                "ocr_mode": metadata_payload.get("ocr_mode", "disabled"),
                "ocr_provider": metadata_payload.get("ocr_provider"),
                "ocr_vision_model": metadata_payload.get("ocr_vision_model"),
            }

        backup_path = indexer.index_base_path / f".{safe_name}.import-backup-{uuid.uuid4().hex}"
        published = False
        try:
            async with (await get_db()).tx() as tx:
                await ownership.lock_index_names(tx, safe_name, getattr(existing_meta, "displayName", None) or safe_name, display_name_value or safe_name)
                current = await tx.indexmetadata.find_unique(where={"name": safe_name})
                if (current.id if current else None) != (existing_meta.id if existing_meta else None):
                    raise ownership.IndexOwnershipError("The destination changed during import.")
                if target_path.is_symlink() or get_faiss_backend()._artifact_root(safe_name).exists():
                    raise ownership.IndexOwnershipError("The destination belongs to another storage owner.")
                if current:
                    await ownership.check_index_owner(tx, safe_name, current.sourceType, owner_id=current.id, require_idle=True)
                    if (
                        not overwrite
                        or current.sourceType not in ("git", "upload")
                        or current.vectorStoreType != "faiss"
                        or await SearchStore(tx).active(SearchScope(current.sourceType, safe_name))
                        or await tx.filesystemembedding.find_first(where={"indexName": safe_name})
                    ):
                        raise ownership.IndexOwnershipError("Only legacy FAISS documents can be replaced by import.")
                    await ownership.retire_index_grants(tx, safe_name)
                    await tx.indexmetadata.delete(where={"name": safe_name})
                elif target_path.exists():
                    raise ownership.IndexOwnershipError("Cannot verify ownership of the existing files.")
                await ownership.reserve_index_name(tx, safe_name)
                if display_name_value and safe_tool_name(display_name_value) != safe_name:
                    await ownership.reserve_index_name(tx, safe_tool_name(display_name_value))
                await repository.upsert_index_metadata(
                    name=safe_name,
                    path=str(target_path),
                    document_count=doc_count,
                    chunk_count=chunk_count,
                    size_bytes=size_bytes,
                    source_type=source_type,
                    source=source_value,
                    config_snapshot=config_snapshot,
                    description=description_value,
                    git_branch=git_branch_value,
                    display_name=display_name_value,
                    tx=tx,
                )
                if target_path.exists():
                    os.replace(target_path, backup_path)
                os.replace(staging_path, target_path)
                published = True
        except BaseException:
            if published:
                os.replace(target_path, staging_path)
            if backup_path.exists():
                os.replace(backup_path, target_path)
            raise
        if existing_meta is not None:
            rag.unload_index(safe_name)

        # Hot-load into the running RAG components so it is searchable immediately.
        # Disk persistence succeeded above even if the in-memory load cannot.
        loaded = False
        load_error: Optional[str] = None
        try:
            loaded = await rag.load_faiss_index_from_metadata(safe_name)
        except Exception as load_err:
            logger.exception(f"FAISS import: hot-load failed for '{safe_name}': {load_err}")

        if not loaded:
            index_details = rag.loading_status.get("index_details", [])
            load_error = next(
                (details.get("error") for details in index_details if details.get("name") == safe_name and details.get("error")),
                None,
            )
            if not load_error:
                load_error = (
                    "The index could not be loaded for search. Check the embedding configuration and index status, then retry loading or re-index if needed."
                )

        logger.info(f"Imported FAISS index '{safe_name}': {doc_count} chunks, {size_bytes} bytes, source_type={source_type}")

        return ImportFaissIndexResponse(
            name=safe_name,
            display_name=display_name_value,
            description=description_value,
            document_count=doc_count,
            chunk_count=chunk_count,
            size_bytes=size_bytes,
            source_type=source_type,
            vector_store_type=metadata_payload.get("vector_store_type") or "faiss",
            message=(
                f"Imported FAISS index '{safe_name}' with {chunk_count} chunks. It is now available for search."
                if loaded
                else f"Imported FAISS index '{safe_name}' with {chunk_count} chunks. It was saved but unavailable for search."
            ),
            loaded=loaded,
            load_error=load_error,
        )
    except ownership.IndexOwnershipError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        # Best-effort cleanup of the upload tmp dir
        try:
            if zip_path.exists():
                zip_path.unlink()
            if tmp_dir.exists():
                await asyncio.to_thread(shutil.rmtree, tmp_dir, True)
            if staging_path is not None and staging_path.exists():
                await asyncio.to_thread(shutil.rmtree, staging_path, True)
            if backup_path is not None and backup_path.exists() and target_path.exists():
                await asyncio.to_thread(shutil.rmtree, backup_path, True)
        except Exception as cleanup_err:
            logger.warning(f"Failed to clean up FAISS import tmp dir {tmp_dir}: {cleanup_err}")


# -----------------------------------------------------------------------------
# Settings Endpoints (Admin only)
# -----------------------------------------------------------------------------


class GetSettingsResponse(BaseModel):
    """Response from get settings including configuration warnings."""

    settings: AppSettings
    configuration_warnings: List[ConfigurationWarning] = Field(
        default_factory=list,
        description="Warnings about potentially suboptimal configuration",
    )


@router.get("/settings", response_model=GetSettingsResponse, tags=["Settings"])
async def get_settings(_user: User = Depends(require_admin)):
    """Get current application settings with configuration warnings. Admin only."""
    settings = await repository.get_settings()

    # Get total chunk count for ivfflat tuning warnings
    chunk_count = 0
    try:
        indexes = await repository.list_index_metadata()
        chunk_count = sum(int(getattr(idx, "chunkCount", 0) or 0) for idx in indexes)
    except Exception:
        pass

    if encryption_key_mismatch_detected():
        await recheck_encryption_key_health()

    warnings = await settings.get_configuration_warnings(chunk_count=chunk_count)

    return GetSettingsResponse(settings=settings, configuration_warnings=warnings)


@router.get(
    "/settings/userspace-preview",
    response_model=UserSpacePreviewSettingsResponse,
    tags=["Settings"],
)
async def get_userspace_preview_settings():
    """Get public User Space preview sandbox settings."""

    settings = await repository.get_settings()
    return UserSpacePreviewSettingsResponse(
        userspace_preview_sandbox_flags=settings.userspace_preview_sandbox_flags,
        userspace_preview_sandbox_default_flags=list(USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS),
        userspace_preview_sandbox_flag_options=[UserSpacePreviewSandboxFlagOptionResponse(**option) for option in USERSPACE_PREVIEW_SANDBOX_FLAG_OPTIONS],
        userspace_sqlite_import_max_bytes=settings.userspace_sqlite_import_max_bytes,
        userspace_primitive_upload_max_bytes=settings.userspace_primitive_upload_max_bytes,
        userspace_primitive_archive_max_entries=settings.userspace_primitive_archive_max_entries,
    )


class UpdateSettingsResponse(BaseModel):
    """Response from settings update including embedding warnings."""

    settings: AppSettings
    embedding_warning: Optional[str] = None


@router.put("/settings", response_model=UpdateSettingsResponse, tags=["Settings"])
async def update_settings(request: UpdateSettingsRequest, _user: User = Depends(require_admin)):
    """Update application settings. Search defaults apply only to new indexes."""
    updates = request.model_dump(exclude_unset=True)

    if updates.get("default_ocr_provider"):
        updates["default_ocr_provider"] = normalize_provider_name(getattr(updates["default_ocr_provider"], "value", updates["default_ocr_provider"]))

    if "server_name" in updates:
        normalized_server_name = str(updates.get("server_name") or "").strip()
        if not normalized_server_name:
            raise HTTPException(status_code=400, detail="Server name cannot be empty")
        updates["server_name"] = normalized_server_name

    if "default_chat_model" in updates:
        default_chat_model = updates.get("default_chat_model")
        if default_chat_model is None:
            updates["default_chat_model"] = None
        else:
            normalized_default_chat_model = str(default_chat_model).strip()
            updates["default_chat_model"] = normalized_default_chat_model or None

    if "userspace_build_model" in updates:
        builder_model = str(updates["userspace_build_model"] or "").strip()
        updates["userspace_build_model"] = await _validate_and_canonicalize_model_preference_identifier(builder_model) if builder_model else None

    # Enforce mutually-exclusive GitHub auth modes (PAT vs Copilot OAuth).
    current_settings = await repository.get_settings()
    ocr_setting_fields = {"default_ocr_mode", "default_ocr_provider", "default_ocr_vision_model"}
    if ocr_setting_fields.intersection(updates):
        merged_ocr_settings = current_settings.model_copy(update=updates)
        try:
            resolve_ocr_target(merged_ocr_settings)
        except OcrTargetError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    timeout_setting_fields = {
        "userspace_exec_timeout_default_seconds",
        "userspace_exec_timeout_max_seconds",
    }
    if timeout_setting_fields.intersection(updates):
        timeout_default = updates.get("userspace_exec_timeout_default_seconds")
        timeout_maximum = updates.get("userspace_exec_timeout_max_seconds")
        merged_default = current_settings.userspace_exec_timeout_default_seconds if timeout_default is None else timeout_default
        merged_maximum = current_settings.userspace_exec_timeout_max_seconds if timeout_maximum is None else timeout_maximum
        if merged_default > merged_maximum:
            raise HTTPException(
                status_code=400,
                detail="Default command timeout must not exceed maximum command timeout",
            )
    pat_candidate = str(
        updates.get(
            "github_models_api_token",
            current_settings.github_models_api_token,
        )
        or ""
    ).strip()
    oauth_access_candidate = str(
        updates.get(
            "github_copilot_access_token",
            current_settings.github_copilot_access_token,
        )
        or ""
    ).strip()
    oauth_refresh_candidate = str(
        updates.get(
            "github_copilot_refresh_token",
            current_settings.github_copilot_refresh_token,
        )
        or ""
    ).strip()
    if pat_candidate and (oauth_access_candidate or oauth_refresh_candidate):
        raise HTTPException(
            status_code=400,
            detail=("GitHub authentication must use exactly one mode: PAT or OAuth. Clear one credential set before saving."),
        )

    result = await repository.update_settings(updates)

    embedding_warning = None
    if (
        result.search_mode == "hybrid"
        and result.has_embedding_config_changed()
        and current_settings.get_embedding_config_hash() != result.get_embedding_config_hash()
    ):
        embedding_warning = "Existing indexes keep their search settings. Rebuild an index explicitly to adopt the new defaults."

    invalidate_settings_cache()
    resource_setting_fields = {
        "indexing_memory_budget_mb",
        "chunking_max_workers",
        "chunking_max_batch_size",
        "sequential_index_loading",
    }
    search_defaults = {"search_mode", "embedding_provider", "embedding_model", "embedding_dimensions"}
    indexing_fields = resource_setting_fields | search_defaults | ocr_setting_fields | {"ocr_concurrency_limit", "openrouter_api_key"}
    if set(updates).issubset(resource_setting_fields):
        # Policy changes wake future admissions without replacing active pools
        # or reloading current indexes.
        _apply_runtime_setting_hooks(result.model_dump())
    elif search_defaults.intersection(updates) and all(
        key in indexing_fields or key.startswith(("ollama_", "llama_cpp_", "lmstudio_", "omlx_", "openai_compatible_")) for key in updates
    ):
        # Refresh cached policy without warming providers or reloading existing indexes.
        _apply_runtime_setting_hooks(result.model_dump())
        await rag.refresh_tools()
    else:
        await rag.initialize()

    # Notify MCP clients that tools may have changed (e.g., aggregate_search toggle)
    notify_tools_changed()

    return UpdateSettingsResponse(settings=result, embedding_warning=embedding_warning)


@router.get("/settings/openrouter-credits", tags=["Settings"])
async def get_openrouter_credits(_user: User = Depends(require_admin)) -> dict[str, Any]:
    """Return the admin-only, redacted OpenRouter credit-monitor snapshot."""
    return await get_openrouter_credit_status()


@router.get("/system/mount-health", response_model=MountHealthStatus, tags=["Settings"])
async def get_mount_health(user: User = Depends(get_current_user)) -> MountHealthStatus:
    """Return the cached mount-health snapshot without probing mounts."""
    status = mount_health_monitor.snapshot()
    if user.role == "admin":
        return status
    return MountHealthStatus(status=status.status, checked_at=status.checked_at, runtime_checked=False, problems=[])


@router.post("/system/mount-health/recheck", response_model=MountHealthStatus, tags=["Settings"])
async def recheck_mount_health(_user: User = Depends(require_admin)) -> MountHealthStatus:
    """Run an immediate mount-health check for an administrator."""
    return await mount_health_monitor.recheck()


@router.get("/settings/embedding-status", response_model=EmbeddingStatus, tags=["Settings"])
async def get_embedding_status(_user: User = Depends(require_admin)):
    """Read local runtime state without starting an embedding provider."""
    return await _embedding_status(await repository.get_settings())


@router.post("/settings/embedding-status/retry", response_model=EmbeddingStatus, tags=["Settings"])
async def retry_embedding_status(_user: User = Depends(require_admin)):
    """Warm up the built-in model only when enabled in saved settings."""
    return await _embedding_status(await repository.get_settings(), retry=True)


async def _embedding_status(settings: AppSettings, *, retry: bool = False) -> EmbeddingStatus:
    runtime: dict[str, Any] = {"state": "disabled"}
    builtin = settings.embedding_provider == local_embeddings.BUILTIN_PROVIDER
    if settings.search_mode == "hybrid" and builtin:
        try:
            runtime = await local_embeddings.retry_builtin_embeddings() if retry else local_embeddings.builtin_embedding_status()
        except Exception:
            runtime = {"state": "unavailable", "message": "The built-in embedding model is unavailable."}

    has_mismatch = settings.search_mode == "hybrid" and settings.has_embedding_config_changed()
    return EmbeddingStatus(
        current_provider=settings.embedding_provider,
        current_model=local_embeddings.BUILTIN_MODEL if builtin else settings.embedding_model,
        current_config_hash=settings.get_embedding_config_hash(),
        stored_config_hash=settings.embedding_config_hash,
        stored_dimension=settings.embedding_dimension,
        has_mismatch=has_mismatch,
        requires_reindex=has_mismatch,
        state=runtime["state"],
        device=runtime.get("device"),
        message=runtime.get("message"),
    )


# -----------------------------------------------------------------------------
# Tool Configuration Endpoints (Admin only)
# -----------------------------------------------------------------------------


class SSHKeyPairResponse(BaseModel):
    """Response containing generated SSH keypair."""

    private_key: str
    public_key: str
    fingerprint: str


class ToolTestResponse(BaseModel):
    """Response from a tool connection test."""

    success: bool
    message: str
    details: Optional[dict] = None


class HttpApiOpenApiNormalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_url: Optional[str] = Field(default=None, description="Remote OpenAPI URL to fetch and normalize")
    document: Optional[str] = Field(default=None, description="Inline OpenAPI JSON or YAML document")
    document_name: Optional[str] = Field(default=None, description="Optional source filename for inline OpenAPI documents")


class HttpApiOpenApiNormalizeResponse(BaseModel):
    openapi_source_url: str = Field(default="", description="Original OpenAPI URL when normalized from a URL source")
    openapi_source_name: str = Field(default="", description="Uploaded or provided source name")
    openapi_source_hash: str = Field(default="", description="Stable SHA-256 hash of the normalized source document")
    openapi_catalog: OpenApiCatalog = Field(description="Normalized OpenAPI catalog")


@router.post("/tools/http-api/openapi/normalize", response_model=HttpApiOpenApiNormalizeResponse, tags=["Tools"])
async def normalize_http_api_openapi(
    request: HttpApiOpenApiNormalizeRequest,
    _user: User = Depends(require_admin),
) -> HttpApiOpenApiNormalizeResponse:
    spec_url = str(request.spec_url or "").strip()
    document = request.document
    has_url = bool(spec_url)
    has_document = bool((document or "").strip())
    if has_url == has_document:
        raise HTTPException(status_code=400, detail="Provide exactly one of spec_url or document.")

    try:
        if has_url:
            document = await http_api_broker.fetch_openapi_document(spec_url)
            catalog, metadata = normalize_openapi_source(spec_url=spec_url, document=document)
        else:
            catalog, metadata = normalize_openapi_source(document=document, document_name=request.document_name)
    except (HttpApiSecurityError, ValidationError, ValueError, httpx.HTTPError) as exc:
        raise HTTPException(
            status_code=400,
            detail=_sanitize_http_api_error_message(exc, fallback="OpenAPI source could not be normalized."),
        ) from exc

    return HttpApiOpenApiNormalizeResponse(openapi_catalog=catalog, **metadata)


def _search_source(tool_type: ToolType) -> str | None:
    if tool_type.value in SCHEMA_INDEXER_CAPABLE_TYPES:
        return "schema"
    if tool_type == ToolType.FILESYSTEM_INDEXER:
        return "filesystem"
    if tool_type == ToolType.SOLIDWORKS_PDM:
        return "pdm"
    return None


async def _with_published_search_mode(tool: ToolConfig) -> ToolConfig:
    source = _search_source(tool.tool_type)
    if not source or not tool.id:
        return tool
    active = await SearchStore(await get_db()).active(SearchScope(source, tool.id))
    if not active:
        return tool
    return tool.model_copy(update={"connection_config": {**tool.connection_config, "search_mode": active.policy.mode}})


def _sanitize_new_search_settings(config: dict[str, Any]) -> None:
    config.pop("adopt_search_settings", None)
    if config.get("search_mode") not in (None, "hybrid", "text"):
        raise HTTPException(status_code=422, detail="Invalid search_mode")


async def _preserve_tool_search_settings(tool: ToolConfig, updates: dict[str, Any]) -> None:
    source = _search_source(tool.tool_type)
    if not source:
        return
    incoming = updates["connection_config"]
    _sanitize_new_search_settings(incoming)
    saved = tool.connection_config
    first_schema = (
        source == "schema"
        and incoming.get("schema_index_enabled")
        and not saved.get("schema_index_enabled")
        and not saved.get("last_schema_indexed_at")
        and not saved.get("schema_hash")
    )
    activating_draft = (
        source == "filesystem" and updates.get("enabled") is True and not tool.enabled and not saved.get("last_indexed_at") and saved.get("index_name")
    )
    if (first_schema or activating_draft) and tool.id and incoming.get("search_mode"):
        db = await get_db()
        active = await SearchStore(db).active(SearchScope(source, tool.id))
        if active:
            incoming["search_mode"] = active.policy.mode
            return
        if first_schema or not await db.filesystemfilemetadata.find_first(where={"indexName": saved["index_name"]}):
            return
    incoming.pop("search_mode", None)
    if "search_mode" in saved:
        incoming["search_mode"] = saved["search_mode"]


@router.get("/tools", response_model=List[ToolConfig], tags=["Tools"])
async def list_tool_configs(enabled_only: bool = False, _user: User = Depends(require_admin)):
    """List all tool configurations. Admin only."""
    tools = await repository.list_tool_configs()
    return [with_runtime_fields(_with_pdm_link(await _with_published_search_mode(tool), tools)) for tool in tools if not enabled_only or tool.enabled]


# =========================================================================
# Tool Groups
# =========================================================================


@router.get("/tool-groups", response_model=List[ToolGroup], tags=["Tool Groups"])
async def list_tool_groups(_user: User = Depends(require_admin)):
    """List all tool groups. Admin only."""
    return await repository.list_tool_groups()


@router.post("/tool-groups", response_model=ToolGroup, tags=["Tool Groups"])
async def create_tool_group(request: CreateToolGroupRequest, _user: User = Depends(require_admin)):
    """Create a tool group. Admin only."""
    return await repository.create_tool_group(
        name=request.name,
        description=request.description,
        sort_order=request.sort_order,
    )


@router.post("/tool-groups/reorder", tags=["Tool Groups"])
async def reorder_tool_groups(request: ReorderToolGroupsRequest, _user: User = Depends(require_admin)):
    """Bulk-update the display order of all tool groups. Admin only."""
    try:
        await repository.reorder_tool_groups(request.group_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": "Tool groups reordered"}


@router.put("/tool-groups/{group_id}", response_model=ToolGroup, tags=["Tool Groups"])
async def update_tool_group(
    group_id: str,
    request: UpdateToolGroupRequest,
    _user: User = Depends(require_admin),
):
    """Update a tool group. Admin only."""
    updates = request.model_dump(exclude_unset=True)
    result = await repository.update_tool_group(group_id, updates)
    if result is None:
        raise HTTPException(status_code=404, detail="Tool group not found")
    return result


@router.delete("/tool-groups/{group_id}", tags=["Tool Groups"])
async def delete_tool_group(group_id: str, _user: User = Depends(require_admin)):
    """Delete a tool group. Tools in it become ungrouped. Admin only."""
    success = await repository.delete_tool_group(group_id)
    if not success:
        raise HTTPException(status_code=404, detail="Tool group not found")
    return {"message": "Tool group deleted"}


@router.post("/tools/reorder", tags=["Tools"])
async def reorder_tool_configs(request: ReorderToolsRequest, _user: User = Depends(require_admin)):
    """Bulk-update sort_order for tool configs to reflect a new display order. Admin only."""
    try:
        await repository.reorder_tool_configs(request.tool_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": "Tools reordered"}


class HttpApiOAuthDiscoverRequest(BaseModel):
    issuer_url: str = Field(description="OAuth issuer URL")


class HttpApiOAuthStartRequest(BaseModel):
    connection_config: dict[str, Any] = Field(description="Unsaved HTTP API connection configuration")
    tool_id: Optional[str] = Field(default=None, description="Existing tool being reconnected")


class HttpApiOAuthPollRequest(BaseModel):
    session_id: str = Field(description="Temporary OAuth session identifier")


def _http_api_oauth_callback_url(request: Request) -> str:
    configured = str(getattr(settings, "external_base_url", "") or "").strip().rstrip("/")
    origin = configured or str(request.base_url).rstrip("/")
    return f"{origin}/indexes/tools/http-api/oauth/callback"


def _oauth_result_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, BaseModel):
        payload = result.model_dump(mode="json")
    elif isinstance(result, dict):
        payload = dict(result)
    else:
        payload = {key: value for key, value in vars(result).items() if not key.startswith("_")}
    for key in ("device_code", "access_token", "refresh_token", "client_secret", "error_description", "provider_error"):
        payload.pop(key, None)
    if "retry_after" in payload:
        payload["retry_after_seconds"] = payload.pop("retry_after")
    return payload


def _oauth_credentials_payload(credentials: Any) -> dict[str, Any]:
    if not isinstance(credentials, OAuthCredentialUpdate):
        raise TypeError("OAuth manager returned an invalid credential update")
    return credentials.as_config()


async def _merge_http_api_oauth_session(
    connection_config: dict[str, Any],
    *,
    owner_id: str,
) -> tuple[dict[str, Any], Optional[str]]:
    session_id = connection_config.pop("oauth_session_id", None)
    if not session_id or connection_config.get("auth_mode") != HttpApiAuthMode.OAUTH2.value:
        return connection_config, None
    try:
        credentials = await http_api_oauth_manager.peek_credentials(owner_id, str(session_id))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="OAuth session is invalid or expired") from exc
    connection_config.update(_oauth_credentials_payload(credentials))
    return connection_config, str(session_id)


def _validate_pdm_schedule(connection_config: dict[str, Any]) -> dict[str, Any]:
    """Validate only PDM automation keys; leave arbitrary connection fields intact."""
    result = dict(connection_config)
    try:
        interval = int(result.get("reindex_interval_hours", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="PDM reindex interval must be an integer") from exc
    if not 0 <= interval <= 8760:
        raise HTTPException(status_code=422, detail="PDM reindex interval must be between 0 and 8760 hours")
    result["reindex_interval_hours"] = interval
    if interval == 0:
        result["reindex_start_minute"] = None
        result["reindex_timezone"] = None
        return result
    minute = result.get("reindex_start_minute")
    if minute is not None and (isinstance(minute, bool) or not str(minute).strip().isdigit() or not 0 <= int(minute) <= 1439):
        raise HTTPException(status_code=422, detail="PDM schedule start minute must be between 0 and 1439")
    result["reindex_start_minute"] = int(minute) if minute is not None else None
    timezone_name = result.get("reindex_timezone")
    normalized_timezone = normalize_timezone_name(timezone_name)
    if timezone_name not in (None, "") and normalized_timezone is None:
        raise HTTPException(status_code=422, detail="PDM schedule timezone must be a valid IANA timezone")
    result["reindex_timezone"] = normalized_timezone
    return result


@router.post("/tools/http-api/oauth/discover", tags=["Tools"])
async def discover_http_api_oauth(request: HttpApiOAuthDiscoverRequest, _user: User = Depends(require_admin)) -> dict[str, Any]:
    try:
        result = await http_api_oauth_manager.discover(request.issuer_url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="OAuth discovery failed") from exc
    return _oauth_result_payload(result)


@router.post("/tools/http-api/oauth/start", tags=["Tools"])
async def start_http_api_oauth(
    request: HttpApiOAuthStartRequest,
    http_request: Request,
    _user: User = Depends(require_admin),
) -> dict[str, Any]:
    config_data = dict(request.connection_config)
    config_data.pop("oauth_session_id", None)
    try:
        if request.tool_id:
            existing = await repository.get_tool_config(request.tool_id)
            if existing is None or existing.tool_type != ToolType.HTTP_API:
                raise HTTPException(status_code=404, detail="Tool configuration not found")
            config_data = _merge_http_api_connection_config(existing.connection_config or {}, config_data)
        config = HttpApiConnectionConfig(**config_data)
        callback_url = _http_api_oauth_callback_url(http_request)
        result = await http_api_oauth_manager.start(str(_user.id), config, callback_url)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to start OAuth connection") from exc
    payload = _oauth_result_payload(result)
    payload["callback_url"] = callback_url
    return payload


@router.post("/tools/http-api/oauth/poll", tags=["Tools"])
async def poll_http_api_oauth(request: HttpApiOAuthPollRequest, _user: User = Depends(require_admin)) -> dict[str, Any]:
    try:
        result = await http_api_oauth_manager.poll(str(_user.id), request.session_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="OAuth session is invalid or expired") from exc
    return _oauth_result_payload(result)


@router.get("/tools/http-api/oauth/callback", response_class=HTMLResponse, include_in_schema=False)
async def http_api_oauth_callback(
    state: Optional[str] = Query(default=None),
    code: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
) -> HTMLResponse:
    connected = False
    if state:
        try:
            result = await http_api_oauth_manager.complete_authorization_code(state, code, error)
            connected = str(getattr(result, "status", result.get("status") if isinstance(result, dict) else "")) == "connected"
        except Exception:
            connected = False
    nonce = secrets.token_urlsafe(16)
    message = "OAuth connection completed. You may close this window." if connected else "OAuth connection could not be completed. You may close this window."
    body = (
        "<!doctype html><html><head><meta charset='utf-8'><title>OAuth</title></head>"
        f"<body><p>{message}</p><script nonce='{nonce}'>window.close();</script></body></html>"
    )
    headers = {
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'none'; base-uri 'none'",
        "Cache-Control": "no-store",
    }
    return HTMLResponse(content=body, headers=headers)


def _is_filesystem_draft(tool: ToolConfig) -> bool:
    return tool.tool_type == ToolType.FILESYSTEM_INDEXER and tool.connection_config.get(FILESYSTEM_ANALYSIS_DRAFT) is True


def _require_saved_filesystem_tool(tool: ToolConfig) -> None:
    if _is_filesystem_draft(tool):
        raise HTTPException(status_code=409, detail="Save the filesystem tool before managing its index.")


async def _check_filesystem_draft_names(names: set[str], tool_id: str | None) -> None:
    if not all(names):
        raise HTTPException(status_code=422, detail="A filesystem index name must contain letters or numbers.")
    db = await get_db()
    # list_tool_configs also performs FAISS health updates; analysis must be read-only.
    rows = await db.query_raw("SELECT id, name, connection_config->>'index_name' AS index_name FROM tool_configs WHERE tool_type = 'filesystem_indexer'")
    claimed = {safe_tool_name(row[key]) for row in rows if row["id"] != tool_id for key in ("name", "index_name")}
    backend = get_faiss_backend()
    for name in names:
        if (
            name in claimed
            or backend._get_index_path(name).exists()
            or backend._artifact_root(name).exists()
            or await repository.get_index_metadata(name)
            or await repository.get_active_job_for_index(name)
            or await db.filesystemfilemetadata.find_first(where={"indexName": name})
            or await db.filesystemembedding.find_first(where={"indexName": name})
        ):
            raise HTTPException(status_code=409, detail=f"An index named '{name}' already exists")


async def _update_filesystem_draft(tool: ToolConfig, updates: dict[str, Any]) -> ToolConfig:
    if not tool.id:
        raise HTTPException(status_code=404, detail="Tool configuration not found")
    name = safe_tool_name(updates.get("name") or tool.name)
    incoming = updates.get("connection_config") or {}
    _sanitize_new_search_settings(incoming)
    previous = tool.connection_config.get("index_name")
    index_name = safe_tool_name(incoming.get("index_name") or (name if updates.get("name") else previous) or name)
    activating = updates.get("enabled") is True
    incoming.update({"index_name": index_name, FILESYSTEM_ANALYSIS_DRAFT: not activating})
    updates["connection_config"] = incoming
    with _reserve_faiss_folders(previous, name, index_name):
        await _check_filesystem_draft_names({name, index_name}, tool.id)
        # A draft has no index to move. Never rename rows or artifacts by its old name.
        saved = await repository.save_filesystem_tool(tool, updates)
    if saved is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")
    invalidate_settings_cache()
    if activating:
        notify_tools_changed()
        await rag.refresh_tools()
    return saved


@router.post("/tools", response_model=ToolConfig, tags=["Tools"])
async def create_tool_config(request: CreateToolConfigRequest, _user: User = Depends(require_admin)):
    """Create a new tool configuration. Admin only."""
    connection_config = _sanitize_tool_connection_int_fields(request.connection_config)
    if _search_source(request.tool_type):
        _sanitize_new_search_settings(connection_config)
    oauth_session_id: Optional[str] = None
    if request.tool_type == ToolType.HTTP_API:
        connection_config, oauth_session_id = await _merge_http_api_oauth_session(
            connection_config,
            owner_id=str(getattr(_user, "id", "")),
        )
        connection_config = _parse_http_api_connection_config(connection_config)
    elif request.tool_type == ToolType.SOLIDWORKS_PDM:
        connection_config = _validate_pdm_schedule(connection_config)
    elif request.tool_type == ToolType.SOLIDWORKS:
        if "pdm_links" not in connection_config:
            connection_config["pdm_allow_write"] = request.allow_write
        connection_config = _parse_solidworks_connection_config(connection_config)
        await _validate_solidworks_pdm_link(connection_config)

    # For filesystem indexers, ensure index_name is sanitized for safe filesystem/DB usage
    if request.tool_type == ToolType.FILESYSTEM_INDEXER:
        connection_config.pop(FILESYSTEM_ANALYSIS_DRAFT, None)
        if not request.enabled and request.skip_indexing:
            connection_config[FILESYSTEM_ANALYSIS_DRAFT] = True
        # Sanitize the index_name to prevent issues with spaces/special chars
        raw_index_name = connection_config.get("index_name", request.name)
        sanitized_index_name = safe_tool_name(raw_index_name or request.name)
        connection_config["index_name"] = sanitized_index_name

        vector_store = connection_config.get("vector_store_type", "pgvector")
        if vector_store == "faiss" and not connection_config.get(FILESYSTEM_ANALYSIS_DRAFT):
            # Check if a document index with this name already exists
            from ragtime.indexer.vector_backends import FAISS_INDEX_BASE_PATH

            index_path = FAISS_INDEX_BASE_PATH / sanitized_index_name
            if index_path.exists():
                raise HTTPException(
                    status_code=409,
                    detail=f"An index named '{sanitized_index_name}' already exists",
                )

    config = ToolConfig(
        name=request.name,
        tool_type=request.tool_type,
        enabled=request.enabled,
        description=request.description,
        connection_config=connection_config,
        max_results=request.max_results,
        timeout_max_seconds=request.timeout_max_seconds,
        allow_write=request.allow_write,
        group_id=request.group_id,
    )
    with _reserve_faiss_folders(connection_config.get("index_name") if config.tool_type == ToolType.FILESYSTEM_INDEXER else None):
        if _is_filesystem_draft(config):
            await _check_filesystem_draft_names({safe_tool_name(config.name), connection_config["index_name"]}, None)
        result = await repository.create_tool_config(config)
    if result.id:
        await ensure_tool_access_policy(result.id)
    if _is_filesystem_draft(config):
        invalidate_settings_cache()
        return result

    if oauth_session_id:
        await http_api_oauth_manager.consume(str(_user.id), oauth_session_id)

    # Reinitialize RAG agent to make the new tool available immediately
    invalidate_settings_cache()
    await rag.initialize()

    # Notify MCP clients that tools have changed
    notify_tools_changed()

    # Auto-start indexing for filesystem_indexer tools (unless skip_indexing requested)
    if request.tool_type == ToolType.FILESYSTEM_INDEXER and not request.skip_indexing:
        try:
            if not result.id:
                raise ValueError("Created filesystem tool is missing an id")
            # Use the sanitized connection_config
            fs_config = FilesystemConnectionConfig(**connection_config)
            await filesystem_indexer.trigger_index(
                tool_config_id=result.id,
                config=fs_config,
                full_reindex=True,
            )
            logger.info(f"Auto-started indexing for new filesystem tool: {result.name}")
        except Exception as e:
            # Log error but don't fail the tool creation
            logger.warning(f"Failed to auto-start indexing for {result.name}: {e}")

    return result


# Heartbeat models - must be defined before the route
class HeartbeatStatus(BaseModel):
    """Heartbeat status for a single tool."""

    tool_id: str
    alive: bool
    latency_ms: float | None = None
    error: str | None = None
    checked_at: str


class HeartbeatResponse(BaseModel):
    """Response from batch heartbeat check."""

    statuses: dict[str, HeartbeatStatus]


def _heartbeat_status_payload(status) -> dict[str, Any]:
    available = bool(status.alive)
    return {
        "tool_id": status.tool_id,
        "alive": status.alive,
        "available": available,
        "latency_ms": status.latency_ms,
        "error": status.error,
        "reason": None if available else status.error,
        "checked_at": status.checked_at_iso(),
    }


@router.get("/tools/heartbeat", response_model=HeartbeatResponse, tags=["Tools"])
async def check_tool_heartbeats(refresh: bool = Query(default=False), _user: User = Depends(require_admin)):
    """
    Return heartbeat status for all enabled tools. Admin only.

    By default this returns the shared cached background status so old polling
    clients do not pile up remote SSH/Docker probes. Pass refresh=true for an
    explicit admin-triggered check.
    """
    statuses_source = (await tool_health_monitor.check_once()).statuses if refresh else tool_health_monitor.get_statuses()
    statuses = {
        tool_id: HeartbeatStatus(
            tool_id=status.tool_id,
            alive=status.alive,
            latency_ms=status.latency_ms,
            error=status.error,
            checked_at=status.checked_at_iso(),
        )
        for tool_id, status in statuses_source.items()
    }

    return HeartbeatResponse(statuses=statuses)


@router.get("/tools/health/events", tags=["Tools"])
async def stream_tool_health_events(_user: User = Depends(get_current_user)):
    """Stream tool health snapshots and status changes for chat tool selectors."""

    async def event_generator():
        queue = await tool_health_monitor.subscribe()
        try:
            snapshot_statuses = tool_health_monitor.get_statuses()
            if snapshot_statuses:
                payload = {
                    "type": "snapshot",
                    "changed_tool_ids": list(snapshot_statuses.keys()),
                    "statuses": {tool_id: _heartbeat_status_payload(status) for tool_id, status in snapshot_statuses.items()},
                }
                yield f"event: snapshot\ndata: {json.dumps(payload)}\n\n"

            while True:
                try:
                    result = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue

                changed_tool_ids = result.changed_tool_ids or set(result.statuses.keys())
                statuses = {tool_id: _heartbeat_status_payload(status) for tool_id, status in result.statuses.items() if tool_id in changed_tool_ids}
                if not statuses:
                    continue
                payload = {
                    "type": "delta",
                    "changed_tool_ids": list(statuses.keys()),
                    "statuses": statuses,
                }
                yield f"event: delta\ndata: {json.dumps(payload)}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            await tool_health_monitor.unsubscribe(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _get_http_api_tool_edit_connection_config(config: ToolConfig) -> dict[str, Any]:
    connection_config = copy.deepcopy(config.connection_config or {})
    connection_config.pop("oauth_access_token", None)
    connection_config.pop("oauth_refresh_token", None)
    return connection_config


@router.get("/tools/{tool_id}/http-api-edit-config", tags=["Tools"])
async def get_http_api_tool_edit_config(
    tool_id: str,
    _user: User = Depends(require_admin),
) -> JSONResponse:
    config = await repository.get_tool_config(tool_id)
    if config is None or config.tool_type != ToolType.HTTP_API:
        raise HTTPException(status_code=404, detail="HTTP API tool configuration not found")

    return JSONResponse(
        {"connection_config": _get_http_api_tool_edit_connection_config(config)},
        headers={"Cache-Control": "no-store"},
    )


@router.get("/tools/{tool_id}", response_model=ToolConfig, tags=["Tools"])
async def get_tool_config(tool_id: str, _user: User = Depends(require_admin)):
    """Get a specific tool configuration. Admin only."""
    config = await repository.get_tool_config(tool_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")
    if config.tool_type == ToolType.SOLIDWORKS:
        config = _with_pdm_link(config, await repository.list_tool_configs())
    return with_runtime_fields(await _with_published_search_mode(config))


@contextlib.contextmanager
def _reserve_faiss_folders(*names: str | None) -> Iterator[None]:
    try:
        with reserve_folder_names(*names):
            yield
    except (FolderBusyError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.put("/tools/{tool_id}", response_model=ToolConfig, tags=["Tools"])
async def update_tool_config(tool_id: str, request: UpdateToolConfigRequest, _user: User = Depends(require_admin)):
    """Update an existing tool configuration. Admin only.

    If the name is changed, this also updates all associated index names in
    embedding tables (schema_embeddings, pdm_embeddings, filesystem_embeddings, etc.)
    to maintain consistency.
    """
    updates = request.model_dump(exclude_unset=True)
    oauth_session_id: Optional[str] = None

    # Sanitize connection_config if present
    if "connection_config" in updates and isinstance(updates["connection_config"], dict):
        updates["connection_config"] = _sanitize_tool_connection_int_fields(updates["connection_config"])
        raw_session_id = updates["connection_config"].pop("oauth_session_id", None)
        oauth_session_id = str(raw_session_id) if raw_session_id else None

    # Capture the current config to detect changes (e.g., schema indexing enablement)
    original_config = await repository.get_tool_config(tool_id)
    if original_config is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if _is_filesystem_draft(original_config):
        return await _update_filesystem_draft(original_config, updates)
    if isinstance(updates.get("connection_config"), dict):
        if original_config.tool_type == ToolType.FILESYSTEM_INDEXER:
            updates["connection_config"].pop(FILESYSTEM_ANALYSIS_DRAFT, None)
        await _preserve_tool_search_settings(original_config, updates)
        if (
            original_config.tool_type == ToolType.FILESYSTEM_INDEXER
            and original_config.connection_config.get(FILESYSTEM_ANALYSIS_DRAFT) is False
            and original_config.enabled
            and updates.get("enabled") is True
        ):
            # A lost Save response can leave the wizard replaying activation.
            # Never let an old request reassign a tool that now owns an index.
            incoming = updates["connection_config"]
            if "index_name" in incoming:
                incoming["index_name"] = safe_tool_name(incoming["index_name"])
                if incoming["index_name"] != original_config.connection_config.get("index_name"):
                    raise HTTPException(status_code=409, detail="The filesystem index name has changed. Reopen the tool before saving.")
            if all(original_config.connection_config.get(key) == value for key, value in incoming.items()) and all(
                getattr(original_config, key) == value for key, value in updates.items() if key != "connection_config"
            ):
                return original_config

    if original_config.tool_type == ToolType.HTTP_API and isinstance(updates.get("connection_config"), dict):
        updates["connection_config"] = _merge_http_api_connection_config(
            original_config.connection_config or {},
            updates["connection_config"],
        )
        if oauth_session_id:
            if updates["connection_config"].get("auth_mode") != HttpApiAuthMode.OAUTH2.value:
                oauth_session_id = None
            else:
                try:
                    credentials = await http_api_oauth_manager.peek_credentials(str(_user.id), oauth_session_id)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail="OAuth session is invalid or expired") from exc
                updates["connection_config"].update(_oauth_credentials_payload(credentials))
    elif original_config.tool_type == ToolType.SOLIDWORKS_PDM and isinstance(updates.get("connection_config"), dict):
        incoming = updates["connection_config"]
        if "database" in incoming:
            raw_db = incoming["database"]
            if not isinstance(raw_db, str) or not raw_db.strip():
                raise HTTPException(status_code=400, detail="PDM database must be a non-empty string.")
            new_db = raw_db.strip()
            incoming["database"] = new_db
        else:
            new_db = ""
        old_db = str((original_config.connection_config or {}).get("database") or "").strip()
        if "database" in incoming and new_db.casefold() != old_db.casefold():
            tools = await repository.list_tool_configs()
            pdm_tools = {tool.id: tool for tool in tools if tool.tool_type == ToolType.SOLIDWORKS_PDM}
            for sw in tools:
                if sw.tool_type != ToolType.SOLIDWORKS:
                    continue
                ids = {link["pdm_tool_id"] for link in links_of(sw.model_dump())}
                if tool_id not in ids:
                    continue
                for other_id in ids - {tool_id}:
                    other = pdm_tools.get(other_id)
                    other_db = (other.connection_config or {}).get("database") if other else None
                    if isinstance(other_db, str) and other_db.strip().casefold() == new_db.casefold():
                        raise HTTPException(
                            status_code=400,
                            detail=f"Cannot change database to '{new_db}': SolidWorks tool '{sw.name}' already links another PDM tool for that vault.",
                        )
        updates["connection_config"] = _validate_pdm_schedule({**(original_config.connection_config or {}), **updates["connection_config"]})
    elif original_config.tool_type == ToolType.SOLIDWORKS and isinstance(updates.get("connection_config"), dict):
        incoming = dict(updates["connection_config"])
        links_changed = any(key in incoming for key in ("pdm_links", "pdm_tool_id", "pdm_approved_folders"))
        for field in ("password", "key_content", "key_passphrase"):
            if incoming.get(field) in (None, "", "********"):
                incoming.pop(field, None)
        existing_links = links_of(original_config.model_dump())
        legacy_keys = {"pdm_tool_id", "pdm_approved_folders", "pdm_allow_write"}
        base = {k: v for k, v in (original_config.connection_config or {}).items() if k not in legacy_keys}
        if "pdm_links" not in incoming and ({"pdm_tool_id", "pdm_approved_folders"} & incoming.keys()):
            if len(existing_links) > 1:
                raise HTTPException(status_code=409, detail="This tool links multiple PDM vaults; update pdm_links instead of legacy pdm_tool_id.")
            previous = existing_links[0] if existing_links else {}
            new_id = incoming.get("pdm_tool_id", previous.get("pdm_tool_id"))
            folders = incoming.get("pdm_approved_folders", previous.get("approved_folders", []))
            if new_id and new_id != previous.get("pdm_tool_id") and "pdm_approved_folders" not in incoming:
                folders = []
            if not new_id and folders:
                raise HTTPException(status_code=400, detail="Approved folders need a linked PDM tool.")
            incoming["pdm_links"] = (
                [
                    {
                        "pdm_tool_id": new_id,
                        "approved_folders": folders,
                        "allow_write": previous.get("allow_write", updates.get("allow_write", original_config.allow_write)),
                    }
                ]
                if new_id
                else []
            )
        elif "pdm_links" not in incoming:
            incoming["pdm_links"] = existing_links
        incoming = {k: v for k, v in incoming.items() if k not in legacy_keys}
        updates["connection_config"] = _parse_solidworks_connection_config({**base, **incoming})
        await _validate_solidworks_pdm_link(updates["connection_config"])
        if not links_changed:
            updates["connection_config"].pop("pdm_links", None)

    config: Optional[ToolConfig]
    if original_config.tool_type == ToolType.FILESYSTEM_INDEXER and ("name" in updates or "index_name" in (updates.get("connection_config") or {})):
        old_index_name = original_config.connection_config.get("index_name")
        new_index_name = safe_tool_name((updates.get("connection_config") or {}).get("index_name") or updates.get("name") or old_index_name)
        with _reserve_faiss_folders(old_index_name, new_index_name):
            if new_index_name != old_index_name:
                backend = get_faiss_backend()
                if backend._get_index_path(new_index_name).exists() or backend._artifact_root(new_index_name).exists():
                    raise HTTPException(status_code=409, detail="An index already owns the destination files.")
            config = await repository.save_filesystem_tool(original_config, updates)
            if old_index_name and old_index_name != new_index_name:
                rag.rename_index(old_index_name, new_index_name)
    elif "name" in updates and updates["name"] is not None:
        new_name = updates.pop("name")
        if new_name != original_config.name:
            try:
                config, update_counts = await repository.rename_tool_config(tool_id, new_name)
            except ownership.IndexOwnershipError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            if config is None:
                raise HTTPException(status_code=500, detail="Failed to rename tool configuration")
            total_updates = sum(update_counts.values())
            if total_updates > 0:
                logger.info(f"Tool rename updated {total_updates} embedding records: {update_counts}")
            if updates:
                config = await repository.update_tool_config(tool_id, updates)
                if config is None:
                    raise HTTPException(status_code=404, detail="Tool configuration not found")
        else:
            # Name unchanged, just apply other updates
            config = await repository.update_tool_config(tool_id, updates)
            if config is None:
                raise HTTPException(status_code=404, detail="Tool configuration not found")
    else:
        config = await repository.update_tool_config(tool_id, updates)
        if config is None:
            raise HTTPException(status_code=404, detail="Tool configuration not found")

    if oauth_session_id:
        await http_api_oauth_manager.consume(str(_user.id), oauth_session_id)

    # Make MCP observe persisted tool changes before the slower RAG rebuild.
    invalidate_settings_cache()
    notify_tools_changed()

    # Reinitialize RAG agent to pick up the tool changes
    await rag.initialize()

    # Auto-trigger schema indexing when it is newly enabled on supported tools
    try:
        prev_enabled = bool((original_config.connection_config or {}).get("schema_index_enabled", False))
        new_enabled = bool((config.connection_config or {}).get("schema_index_enabled", False))
        if config.tool_type.value in SCHEMA_INDEXER_CAPABLE_TYPES and new_enabled and not prev_enabled:
            await schema_indexer.trigger_index(
                tool_config_id=tool_id,
                tool_type=config.tool_type.value,
                connection_config=config.connection_config or {},
                full_reindex=True,
                tool_name=safe_tool_name(config.name) or None,
            )
            logger.info("Auto-triggered schema indexing after enabling on tool %s", tool_id)
    except Exception:
        logger.exception("Failed to auto-trigger schema indexing after update")

    return config


@router.delete("/tools/{tool_id}", tags=["Tools"])
async def delete_tool_config(
    tool_id: str,
    request: Request,
    ssh_cleanup: Literal["disable_ssh", "pairing_only"] | None = Query(default=None),
    confirm_machine_wide: bool | None = Query(default=None),
    _user: User = Depends(require_admin),
):
    """
    Delete a tool configuration. Admin only.

    Cleans up associated data:
    - For filesystem indexer tools: embeddings, file metadata, and unmounts shares
    - For postgres/mssql tools: schema embeddings
    - For SolidWorks PDM tools: PDM embeddings and document metadata
    - For Odoo tools: disconnects from Docker network if no other tools use it
    """
    # Get the tool config before deleting to check for cleanup
    tool = await repository.get_tool_config(tool_id)
    if tool is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    try:
        cleanup_mode = validate_cleanup_request(ssh_cleanup, confirm_machine_wide)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    connection_config = tool.connection_config or {}
    is_windows_pairing = is_windows_pairing_tool(tool.tool_type, connection_config)
    if cleanup_mode is not None and not is_windows_pairing:
        raise HTTPException(status_code=400, detail="ssh_cleanup is only available for verified Windows pairings")
    cleanup = None
    if cleanup_mode is not None:
        pairing = await remote_pairing_repository.get(str(connection_config["pairing_id"]))
        pairing_status = str(getattr(pairing.get("status"), "value", pairing.get("status"))) if pairing else ""
        if pairing is None or str(pairing["toolId"]) != tool_id or pairing_status != "paired":
            raise HTTPException(status_code=400, detail="ssh_cleanup is only available for verified Windows pairings")
        cleanup = await execute_windows_cleanup(
            connection_config,
            str(connection_config["pairing_id"]),
            cleanup_mode,
            confirm_machine_wide is True,
            server_url=get_external_origin(request),
        )

    tool_name = safe_tool_name(tool.name)

    # Check if this is an Odoo tool with a docker network
    docker_network = None
    if tool.tool_type == "odoo_shell" and tool.connection_config:
        docker_network = tool.connection_config.get("docker_network")

    indexed_source = schema_or_pdm_index_source(tool.tool_type)
    index_name = connection_config.get("index_name") if tool.tool_type == ToolType.FILESYSTEM_INDEXER and not _is_filesystem_draft(tool) else None
    vector_store_type_str = connection_config.get("vector_store_type")
    # An unspecified backend makes delete_index clean up both stores.
    with _reserve_faiss_folders(index_name if not vector_store_type_str or vector_store_type_str == VectorStoreType.FAISS else None):
        if tool.tool_type == ToolType.FILESYSTEM_INDEXER:
            vector_store_type = VectorStoreType(vector_store_type_str) if index_name and vector_store_type_str else None
            async with repository.filesystem_write(tool) as tx:
                if index_name:
                    await filesystem_indexer.delete_index(
                        index_name,
                        vector_store_type=vector_store_type,
                        tool_config_id=tool_id,
                        tx=tx,
                        delete_files=False,
                    )
                await ownership.retire_index_grants(tx, connection_config["index_name"], safe_tool_name(tool.name))
                if not await repository.delete_tool_config(tool_id, tx=tx):
                    raise HTTPException(status_code=409, detail="The filesystem tool changed during deletion.")
            if index_name:
                try:
                    await filesystem_indexer.delete_index_files(index_name, vector_store_type=vector_store_type)
                except OSError as exc:
                    logger.warning("Failed to delete FAISS files for tool %s (%s): %s", tool_id, index_name, exc)
            success = True
        elif indexed_source is not None:
            prefix, source = indexed_source
            slug_index_name = f"{prefix}_{tool_name}" if tool_name else None
            id_index_name = f"{prefix}_{tool_id}"
            index_names = sorted({n for n in (slug_index_name, id_index_name) if n})
            check_name = slug_index_name or id_index_name
            async with (await get_db()).tx(timeout=timedelta(seconds=60)) as tx:
                await ownership.lock_index_names(tx, *index_names)
                current = await tx.toolconfig.find_unique(where={"id": tool_id})
                if current is None:
                    success = False
                else:
                    if safe_tool_name(current.name) != tool_name:
                        raise ownership.IndexOwnershipError("The tool changed during deletion.")
                    await ownership.check_index_owner(tx, check_name, source, owner_id=tool_id, require_idle=True)
                    await ownership.retire_index_grants(tx, *index_names)
                    await SearchStore(tx).delete(SearchScope(source, tool_id))
                    if source == "schema":
                        for idx_name in index_names:
                            await tx.execute_raw("DELETE FROM schema_embeddings WHERE index_name = $1", idx_name)
                        await tx.schemaindexjob.delete_many(where={"toolConfigId": tool_id})
                    else:
                        for idx_name in index_names:
                            await tx.execute_raw("DELETE FROM pdm_embeddings WHERE index_name = $1", idx_name)
                            await tx.execute_raw("DELETE FROM pdm_document_metadata WHERE index_name = $1", idx_name)
                            await tx.execute_raw("DELETE FROM pdm_document_state WHERE index_name = $1", idx_name)
                        await tx.pdmindexjob.delete_many(where={"toolConfigId": tool_id})
                    if not await repository.delete_tool_config(tool_id, tx=tx):
                        raise HTTPException(status_code=409, detail="The tool changed during deletion.")
                    success = True
        else:
            success = await repository.delete_tool_config(tool_id)
        if not success:
            if cleanup is not None:
                raise HTTPException(status_code=404, detail={"message": "Tool configuration not found", "cleanup": cleanup.as_dict()})
            raise HTTPException(status_code=404, detail="Tool configuration not found")

        # Cleanup: unmount filesystem for filesystem indexer tools
        if tool.tool_type == "filesystem_indexer":
            try:
                await filesystem_indexer.unmount_tool(tool_id)
            except Exception as e:
                logger.warning(f"Failed to unmount filesystem for tool {tool_id}: {e}")

    # Cleanup: disconnect from network if no other tools need it
    if docker_network:
        # Check if any other odoo_shell tools use this network
        all_tools = await repository.list_tool_configs()
        network_still_needed = any(
            t.tool_type == "odoo_shell" and t.connection_config.get("docker_network") == docker_network and t.id != tool_id for t in all_tools
        )

        if not network_still_needed:
            # Disconnect from the network
            try:
                await disconnect_from_network(docker_network)
                logger.info(f"Disconnected from network '{docker_network}' after tool deletion")
            except Exception as e:
                logger.warning(f"Failed to disconnect from network '{docker_network}': {e}")

    # Reinitialize RAG agent to remove the deleted tool
    invalidate_settings_cache()
    await rag.initialize()

    # Notify MCP clients that tools have changed
    notify_tools_changed()

    response: dict[str, Any] = {"message": "Tool configuration deleted"}
    if cleanup is not None:
        response["cleanup"] = cleanup.as_dict()
    return response


@router.post("/tools/{tool_id}/toggle", tags=["Tools"])
async def toggle_tool_config(tool_id: str, enabled: bool, _user: User = Depends(require_admin)):
    """Toggle a tool's enabled status. Admin only."""
    if enabled:
        tool = await repository.get_tool_config(tool_id)
        if tool:
            _require_saved_filesystem_tool(tool)
    config = await repository.update_tool_config(tool_id, {"enabled": enabled})
    if config is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    # Invalidate cache and reinitialize RAG agent to pick up the change
    invalidate_settings_cache()
    await rag.initialize()

    # Notify MCP clients that tools have changed
    notify_tools_changed()

    return config


# -----------------------------------------------------------------------------
# Tool Config Export / Import
# -----------------------------------------------------------------------------


class ToolExportRequest(BaseModel):
    """Request to export a tool configuration as a password-encrypted file."""

    password: str = Field(
        min_length=1,
        description="Password used to derive the encryption key for the exported payload. Route-level policy enforces strength.",
    )


def validate_export_password_strength(password: str, settings: AppSettings) -> None:
    """Validate that ``password`` meets the configured export password policy.

    Raises:
        HTTPException: 400 if the password violates the current policy.
    """
    min_length = max(settings.export_password_min_length, 1)
    if len(password) < min_length:
        raise HTTPException(
            status_code=400,
            detail=f"Export password must be at least {min_length} characters",
        )

    if settings.export_password_require_uppercase and not any(c.isupper() for c in password):
        raise HTTPException(
            status_code=400,
            detail="Export password must contain at least one uppercase letter",
        )

    if settings.export_password_require_lowercase and not any(c.islower() for c in password):
        raise HTTPException(
            status_code=400,
            detail="Export password must contain at least one lowercase letter",
        )

    if settings.export_password_require_number and not any(c.isdigit() for c in password):
        raise HTTPException(
            status_code=400,
            detail="Export password must contain at least one number",
        )

    if settings.export_password_require_special and not re.search(r"[^A-Za-z0-9]", password):
        raise HTTPException(
            status_code=400,
            detail="Export password must contain at least one special character",
        )


class ToolImportRequest(BaseModel):
    """Request to import a tool configuration from an encrypted export file."""

    password: str = Field(min_length=1, description="Password used to decrypt the exported payload")
    file_content: str = Field(min_length=1, description="JSON export file contents")


_TOOL_EXPORT_FORMAT = "ragtime-tool-config"
_TOOL_EXPORT_VERSION = 1
_TOOL_EXPORTABLE_FIELDS = {
    "name",
    "tool_type",
    "description",
    "connection_config",
    "max_results",
    "timeout_max_seconds",
    "allow_write",
}


def _validate_tool_export_envelope(envelope: dict[str, Any]) -> None:
    """Validate the export envelope format, version, and KDF parameters."""
    if envelope.get("format") != _TOOL_EXPORT_FORMAT:
        raise ValueError(f"Unsupported export format: {envelope.get('format')!r}")

    if envelope.get("version") != _TOOL_EXPORT_VERSION:
        raise ValueError(f"Unsupported export version: {envelope.get('version')!r}")

    kdf = envelope.get("kdf")
    if not isinstance(kdf, dict):
        raise ValueError("Missing KDF metadata")

    if kdf.get("algorithm") != PASSWORD_EXPORT_KDF_ALGORITHM:
        raise ValueError(f"Unsupported KDF algorithm: {kdf.get('algorithm')!r}")

    if kdf.get("iterations") != PASSWORD_EXPORT_KDF_ITERATIONS:
        raise ValueError(f"Unsupported KDF iteration count: {kdf.get('iterations')!r}")

    if not isinstance(kdf.get("salt"), str) or not kdf["salt"]:
        raise ValueError("Missing or invalid KDF salt")

    if not isinstance(envelope.get("payload"), str) or not envelope["payload"]:
        raise ValueError("Missing or invalid encrypted payload")


def _build_tool_export_envelope(config: ToolConfig, password: str, skills: list[dict] | None = None) -> dict[str, Any]:
    """Build the password-encrypted export envelope for a tool configuration."""
    payload_data = {field: getattr(config, field) for field in _TOOL_EXPORTABLE_FIELDS}
    payload_data["tool_type"] = config.tool_type.value
    if skills:
        payload_data["skills"] = skills
    payload_json = json.dumps(payload_data, ensure_ascii=False, sort_keys=True)
    salt, token = encrypt_with_password(payload_json, password)
    return {
        "format": _TOOL_EXPORT_FORMAT,
        "version": _TOOL_EXPORT_VERSION,
        "kdf": {
            "algorithm": PASSWORD_EXPORT_KDF_ALGORITHM,
            "iterations": PASSWORD_EXPORT_KDF_ITERATIONS,
            "salt": salt,
        },
        "tool_hint": {
            "name": config.name,
            "tool_type": config.tool_type.value,
        },
        "payload": token,
    }


def _deduplicate_tool_name(name: str, existing_names: set[str]) -> str:
    """Return a unique tool name, appending 'Copy', 'Copy 2', etc. if needed."""
    if name not in existing_names:
        return name

    counter = 2
    candidate = f"{name} Copy"
    while candidate in existing_names:
        candidate = f"{name} Copy {counter}"
        counter += 1
    return candidate


async def _maybe_disable_imported_tool(config: ToolConfig) -> ToolConfig:
    """Ensure an imported tool is disabled after creation."""
    if not config.enabled:
        return config

    updated = await repository.update_tool_config(config.id, {"enabled": False}) if config.id else None
    return updated if updated is not None else config


def _prepare_imported_filesystem_config(imported_name: str, connection_config: dict[str, Any]) -> dict[str, Any]:
    """Prepare filesystem-indexer config with a safe, import-specific index name."""
    prepared = dict(connection_config)
    prepared.pop(FILESYSTEM_ANALYSIS_DRAFT, None)
    sanitized_index_name = safe_tool_name(imported_name)
    prepared["index_name"] = sanitized_index_name

    if prepared.get("vector_store_type", "pgvector") == "faiss":
        from ragtime.indexer.vector_backends import FAISS_INDEX_BASE_PATH

        index_path = FAISS_INDEX_BASE_PATH / sanitized_index_name
        if index_path.exists():
            raise HTTPException(
                status_code=409,
                detail=f"An index named '{sanitized_index_name}' already exists",
            )

    return prepared


@router.post("/tools/import", response_model=ToolConfig)
async def import_tool_config(
    request: ToolImportRequest,
    _user: User = Depends(require_admin),
) -> ToolConfig:
    """
    Import a tool configuration from an encrypted export file.

    The imported tool is always created disabled and its name will be
    deduplicated if it collides with an existing tool.
    """
    try:
        envelope = json.loads(request.file_content)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid export file JSON: {exc}") from exc

    if not isinstance(envelope, dict):
        raise HTTPException(status_code=400, detail="Invalid export file: expected JSON object")

    try:
        _validate_tool_export_envelope(envelope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        decrypted = decrypt_with_password(
            envelope["payload"],
            request.password,
            envelope["kdf"]["salt"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Decryption failed: {exc}") from exc
    except InvalidToken as exc:
        raise HTTPException(status_code=400, detail="Incorrect password or corrupted export file") from exc

    try:
        payload = json.loads(decrypted)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Decrypted payload is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Decrypted payload is not a JSON object")

    try:
        raw_instruction_skills = payload.get("skills", [])
        if not isinstance(raw_instruction_skills, list):
            raise ValueError("skills must be a list")
        imported_instruction_skills = [CreateInstructionSkill.model_validate(item) for item in raw_instruction_skills]
        instruction_skill_repository.validate_instruction_skills(imported_instruction_skills, "tool")
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid imported instruction skills: {exc}") from exc

    missing = _TOOL_EXPORTABLE_FIELDS - set(payload.keys())
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required tool fields: {', '.join(sorted(missing))}")

    try:
        tool_type = ToolType(payload["tool_type"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported tool type: {payload['tool_type']!r}") from exc

    if not isinstance(payload.get("connection_config") or {}, dict):
        raise HTTPException(status_code=400, detail="Invalid connection_config: expected JSON object")

    connection_config = _sanitize_tool_connection_int_fields(payload.get("connection_config") or {})
    if tool_type == ToolType.HTTP_API:
        connection_config = _parse_http_api_connection_config(connection_config)
    elif tool_type == ToolType.SOLIDWORKS:
        connection_config = _parse_solidworks_connection_config(connection_config)
    existing_tools = await repository.list_tool_configs()
    if tool_type == ToolType.SOLIDWORKS:
        valid_tools = {tool.id: tool for tool in existing_tools if tool.tool_type == ToolType.SOLIDWORKS_PDM}
        seen_databases: set[str] = set()
        imported_links = []
        for link in connection_config["pdm_links"]:
            linked = valid_tools.get(link["pdm_tool_id"])
            if not linked:
                continue
            raw_database = (linked.connection_config or {}).get("database")
            if not isinstance(raw_database, str) or not raw_database.strip():
                continue
            database = raw_database.strip().casefold()
            if database in seen_databases:
                continue
            seen_databases.add(database)
            if not bool(payload.get("allow_write", False)):
                link["allow_write"] = False
            imported_links.append(link)
        connection_config["pdm_links"] = imported_links
        connection_config = _parse_solidworks_connection_config(connection_config)
    existing_names = {tool.name for tool in existing_tools}
    imported_name = _deduplicate_tool_name(str(payload["name"]), existing_names)

    if tool_type == ToolType.FILESYSTEM_INDEXER:
        connection_config = _prepare_imported_filesystem_config(imported_name, connection_config)
        connection_config.pop("last_indexed_at", None)
    elif tool_type.value in SCHEMA_INDEXER_CAPABLE_TYPES:
        # Imported tools do not carry over indexes, so copied freshness state
        # must not suppress the first scheduled or manual incremental index.
        connection_config.pop("last_schema_indexed_at", None)
        connection_config.pop("schema_hash", None)

    try:
        config = ToolConfig(
            name=imported_name,
            tool_type=tool_type,
            description=payload.get("description", ""),
            connection_config=connection_config,
            max_results=int(payload.get("max_results", 100)),
            timeout_max_seconds=int(payload.get("timeout_max_seconds", 300)),
            allow_write=bool(payload.get("allow_write", False)),
            enabled=False,
        )
    except (TypeError, ValueError, ValidationError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid imported tool config: {exc}") from exc

    with _reserve_faiss_folders(connection_config.get("index_name") if tool_type == ToolType.FILESYSTEM_INDEXER else None):
        result = await repository.create_tool_config(config)
    if imported_instruction_skills:
        try:
            if not result.id:
                raise ValueError("Imported tool has no ID")
            await instruction_skill_repository.create_instruction_skills("tool", result.id, imported_instruction_skills)
        except Exception as exc:
            try:
                deleted = bool(result.id and await repository.delete_tool_config(result.id))
            except Exception:
                logger.exception("Failed to delete tool after instruction skill import failure")
                deleted = False
            detail = (
                "Failed to import instruction skills; imported tool was deleted"
                if deleted
                else "Failed to import instruction skills; unable to delete imported tool"
            )
            raise HTTPException(status_code=500, detail=detail) from exc
    if result.id:
        await ensure_tool_access_policy(result.id)

    # create_tool_config may default enabled to True; force disabled for imports
    result = await _maybe_disable_imported_tool(result)

    invalidate_settings_cache()
    notify_tools_changed()
    await rag.initialize()

    return result


@router.get("/tools/{tool_id}/access", response_model=ToolAccessPolicyResponse, tags=["Tools"])
async def get_tool_access_policy(tool_id: str, _user: User = Depends(require_admin)) -> ToolAccessPolicyResponse:
    """Return the admin-facing ACL policy for one tool."""
    return await repository.get_tool_access_policy(tool_id)


@router.put("/tools/{tool_id}/access", response_model=ToolAccessPolicyResponse, tags=["Tools"])
async def update_tool_access_policy(
    tool_id: str,
    request: ToolAccessPolicyUpdateRequest,
    _user: User = Depends(require_admin),
) -> ToolAccessPolicyResponse:
    """Replace all admin ACL rows and defaults for one tool."""
    return await repository.replace_tool_access_policy(tool_id, request)


@router.post("/tools/{tool_id}/export")
async def export_tool_config(
    tool_id: str,
    request: ToolExportRequest,
    _user: User = Depends(require_admin),
) -> Response:
    """
    Export a single tool configuration as a password-encrypted JSON file.

    The returned file can be imported back via POST /indexes/tools/import using
    the same password.
    """
    config = await repository.get_tool_config(tool_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")
    if config.undecryptable_fields:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot export tool '{config.name}' because the following credentials cannot be decrypted "
                f"with the current server encryption key: {', '.join(config.undecryptable_fields)}. "
                f"Clear the broken credentials via POST /indexes/tools/{tool_id}/clear-undecryptable-credentials "
                "and re-enter them before exporting."
            ),
        )

    settings = await repository.get_settings()
    validate_export_password_strength(request.password, settings)

    instruction_skills = await instruction_skill_repository.list_instruction_skills("tool", tool_id)
    exported_instruction_skills = [item.model_dump(include={"name", "description", "content", "mode", "enabled", "sort_order"}) for item in instruction_skills]
    envelope = _build_tool_export_envelope(config, request.password, exported_instruction_skills)
    filename_base = safe_tool_name(config.name) or "tool-config"
    content_disposition = f'attachment; filename="{filename_base}.json"'

    return Response(
        content=json.dumps(envelope, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": content_disposition},
    )


@router.post("/tools/{tool_id}/clear-undecryptable-credentials", response_model=ToolConfig, tags=["Tools"])
async def clear_tool_undecryptable_credentials(tool_id: str, _user: User = Depends(require_admin)) -> ToolConfig:
    """Clear only undecryptable credential fields for a single tool config.

    Encrypted connection credentials that cannot be decrypted with the active
    server key are removed from the stored raw JSON; decryptable secrets and
    non-secret fields are preserved. The caller can then re-enter the cleared
    credentials via the tool update flow.
    """
    config = await repository.clear_tool_undecryptable_credentials(tool_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    await recheck_encryption_key_health()
    invalidate_settings_cache()
    notify_tools_changed()
    await rag.initialize()

    return config


@router.post("/tools/test", response_model=ToolTestResponse, tags=["Tools"])
async def test_tool_connection(request: ToolTestRequest, _user: User = Depends(require_admin)):
    """
    Test a tool connection without saving. Admin only.
    Used during the wizard to validate connection settings.
    """
    tool_type = request.tool_type
    config = request.connection_config

    if tool_type == ToolType.POSTGRES:
        return await _test_postgres_connection(config)
    elif tool_type == ToolType.MSSQL:
        return await _test_mssql_connection(config)
    elif tool_type == ToolType.MYSQL:
        return await _test_mysql_connection(config)
    elif tool_type == ToolType.INFLUXDB:
        return await _test_influxdb_connection(config)
    elif tool_type == ToolType.ODOO_SHELL:
        return await _test_odoo_connection(config)
    elif tool_type in {ToolType.SSH_SHELL, ToolType.WINDOWS_SHELL}:
        return await _test_ssh_connection({**config, "shell": "powershell" if tool_type == ToolType.WINDOWS_SHELL else "posix"})
    elif tool_type == ToolType.FILESYSTEM_INDEXER:
        return await _test_filesystem_connection(config)
    elif tool_type == ToolType.SOLIDWORKS_PDM:
        return await _test_pdm_connection(config)
    elif tool_type == ToolType.SOLIDWORKS:
        return await _test_solidworks_connection({"connection_config": config, "timeout_max_seconds": 100})
    elif tool_type == ToolType.HTTP_API:
        return await _test_http_api_connection(config)
    else:
        return ToolTestResponse(success=False, message=f"Unknown tool type: {tool_type}")


async def _test_solidworks_connection(config: dict) -> ToolTestResponse:
    success, message, details = await solidworks_service.test_connection(config)
    return ToolTestResponse(success=success, message=message, details=details)


async def _test_http_api_connection(config: dict) -> ToolTestResponse:
    try:
        parsed_config = HttpApiConnectionConfig(**config)
        if parsed_config.auth_mode == HttpApiAuthMode.HEADERS:
            result = await http_api_broker.validate_connectivity(parsed_config)
        else:
            result = await http_api_broker.validate_configuration(
                parsed_config,
                perform_login=(parsed_config.auth_mode in {HttpApiAuthMode.LOGIN_EXCHANGE, HttpApiAuthMode.TOKEN_EXCHANGE}),
            )
        return ToolTestResponse(success=result.success, message=result.message, details=result.details)
    except Exception as exc:
        return ToolTestResponse(
            success=False,
            message=_sanitize_http_api_error_message(exc, fallback="HTTP API configuration could not be validated."),
        )


async def _test_filesystem_connection(config: dict) -> ToolTestResponse:
    """Test filesystem path accessibility."""
    try:
        fs_config = FilesystemConnectionConfig(**config)
        result = await filesystem_indexer.validate_path_access(fs_config)

        if result["success"]:
            return ToolTestResponse(
                success=True,
                message=result["message"],
                details={
                    "file_count": result.get("file_count", 0),
                    "sample_files": result.get("sample_files", []),
                },
            )
        else:
            return ToolTestResponse(success=False, message=result["message"])
    except Exception as e:
        return ToolTestResponse(success=False, message=f"Configuration error: {str(e)}")


async def _test_pdm_connection(config: dict) -> ToolTestResponse:
    """Test SolidWorks PDM database connection."""

    host = config.get("host", "")
    port = config.get("port", 1433)
    user = config.get("user", "")
    password = config.get("password", "")
    database = config.get("database", "")

    if not all([host, user, password, database]):
        return ToolTestResponse(success=False, message="Missing required connection parameters")

    def test_connection() -> tuple[bool, str, dict | None]:
        try:
            with mssql_connect(
                host=host,
                port=port,
                user=user,
                password=password,
                database=database,
                login_timeout=10,
                timeout=10,
            ) as conn:
                cursor = conn.cursor()

                # Test query to count SolidWorks documents
                cursor.execute("""
                    SELECT COUNT(*) as doc_count FROM Documents
                    WHERE Filename LIKE '%.SLDPRT' OR Filename LIKE '%.SLDASM' OR Filename LIKE '%.SLDDRW'
                """)
                result = cursor.fetchone()
                doc_count = 0
                if isinstance(result, dict):
                    doc_count = int(result.get("doc_count", 0))
                elif result:
                    doc_count = int(result[0])

                return (
                    True,
                    f"Connected successfully. Found {doc_count} SolidWorks documents.",
                    {"document_count": doc_count},
                )

        except MssqlConnectionError as e:
            return False, str(e), None
        except Exception as e:
            return False, f"Connection error: {str(e)}", None

    try:
        success, message, details = await asyncio.to_thread(test_connection)
        return ToolTestResponse(success=success, message=message, details=details)
    except asyncio.TimeoutError:
        return ToolTestResponse(success=False, message="Connection timed out")
    except Exception as e:
        return ToolTestResponse(success=False, message=f"Error: {str(e)}")


@router.post("/tools/postgres/discover", response_model=PostgresDiscoverResponse, tags=["Tools"])
async def discover_postgres_databases(request: PostgresDiscoverRequest, _user: User = Depends(require_admin)):
    """
    Discover available databases on a PostgreSQL server. Admin only.
    Connects to the server and lists all accessible databases.
    Supports SSH tunnel for remote database access.
    """
    tunnel = None
    try:
        # Determine host and port (may be overridden by SSH tunnel)
        connect_host = request.host
        connect_port = request.port

        # Set up SSH tunnel if enabled
        if request.ssh_tunnel_enabled:
            tunnel_config_dict = _discovery_ssh_tunnel_config_dict(request, host=request.host, port=request.port)
            tunnel_config = ssh_tunnel_config_from_dict(tunnel_config_dict, default_remote_port=5432)
            tunnel = SSHTunnel(tunnel_config)
            tunnel.start()
            # Connect through the tunnel's local port
            connect_host = "127.0.0.1"
            connect_port = tunnel.local_port
            logger.info(f"SSH tunnel established for PostgreSQL discovery: localhost:{connect_port}")

        # Connect to 'postgres' system database to list all databases
        cmd = [
            "psql",
            "-h",
            connect_host,
            "-p",
            str(connect_port),
            "-U",
            request.user,
            "-d",
            "postgres",  # Connect to system database
            "-t",  # Tuples only (no headers/footers)
            "-A",  # Unaligned output
            "-F",
            "\t",  # Tab-separated output for reliable parsing
            "-c",
            (
                "SELECT datname, datallowconn, "
                "has_database_privilege(current_user, datname, 'CONNECT') "
                "FROM pg_database "
                "WHERE datistemplate = false "
                "ORDER BY datname;"
            ),
        ]
        env = {"PGPASSWORD": request.password}

        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env),
            timeout=15.0,
        )
        _stdout, stderr = await process.communicate()

        if process.returncode == 0:
            # Parse database rows and compute per-db access.
            output = _stdout.decode("utf-8", errors="replace").strip()
            database_options: list[DatabaseDiscoverOption] = []
            for line in output.split("\n"):
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if not parts:
                    continue

                name = parts[0].strip()
                if not name:
                    continue

                allow_conn = True
                has_connect = True
                if len(parts) > 1:
                    allow_conn = parts[1].strip().lower() in {"t", "true", "1"}
                if len(parts) > 2:
                    has_connect = parts[2].strip().lower() in {"t", "true", "1"}

                accessible = allow_conn and has_connect
                if not allow_conn:
                    access_error = "Database is configured to disallow new connections"
                elif not has_connect:
                    access_error = "User lacks CONNECT privilege on this database"
                else:
                    access_error = None

                database_options.append(
                    DatabaseDiscoverOption(
                        name=name,
                        accessible=accessible,
                        access_error=access_error,
                    )
                )

            databases = [db.name for db in database_options if db.accessible]
            return PostgresDiscoverResponse(
                success=True,
                databases=databases,
                database_options=database_options,
            )
        else:
            error = stderr.decode("utf-8", errors="replace").strip()
            return PostgresDiscoverResponse(
                success=False,
                databases=[],
                database_options=[],
                error=f"Connection failed: {error}",
            )

    except asyncio.TimeoutError:
        return PostgresDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error="Connection timed out after 15 seconds",
        )
    except FileNotFoundError:
        return PostgresDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error="psql command not found",
        )
    except Exception as e:
        error_msg = str(e)
        if "Authentication" in error_msg:
            error_msg = f"SSH tunnel authentication failed: {error_msg}"
        return PostgresDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error=f"Discovery failed: {error_msg}",
        )
    finally:
        if tunnel:
            tunnel.stop()


@router.post("/tools/mssql/discover", response_model=MssqlDiscoverResponse, tags=["Tools"])
async def discover_mssql_databases(request: MssqlDiscoverRequest, _user: User = Depends(require_admin)):
    """
    Discover available databases on an MSSQL server. Admin only.
    Connects to the server and lists all accessible databases.
    Supports SSH tunnel for remote database access.
    """
    tunnel = None

    def discover_databases(connect_host: str, connect_port: int) -> tuple[bool, list[DatabaseDiscoverOption], str | None]:
        try:
            with mssql_connect(
                host=connect_host,
                port=connect_port,
                user=request.user,
                password=request.password,
                database="master",  # Connect to master to list databases
                login_timeout=10,
                timeout=15,
            ) as conn:
                cursor = conn.cursor()

                # Discover databases and whether this login can access each one.
                cursor.execute("""
                    SELECT
                        name,
                        CASE WHEN HAS_DBACCESS(name) = 1 THEN 1 ELSE 0 END AS has_access
                    FROM sys.databases
                    WHERE database_id > 4  -- Exclude system databases
                    ORDER BY name
                    """)
                rows = cursor.fetchall() or []
                database_options: list[DatabaseDiscoverOption] = []
                for row in rows:
                    if isinstance(row, dict):
                        name = row.get("name")
                        has_access = row.get("has_access")
                    elif row and len(row) > 0:
                        name = row[0]
                        has_access = row[1] if len(row) > 1 else 1
                    else:
                        name = None
                        has_access = 0
                    if name:
                        accessible = int(has_access or 0) == 1
                        database_options.append(
                            DatabaseDiscoverOption(
                                name=str(name),
                                accessible=accessible,
                                access_error=("Login does not have access to this database" if not accessible else None),
                            )
                        )
                return True, database_options, None

        except MssqlConnectionError as e:
            return (
                False,
                [],
                normalize_mssql_error_message(str(e), database="master"),
            )
        except Exception as e:
            return (
                False,
                [],
                normalize_mssql_error_message(str(e), database="master"),
            )

    try:
        # Determine host and port (may be overridden by SSH tunnel)
        connect_host = request.host
        connect_port = request.port

        # Set up SSH tunnel if enabled
        if request.ssh_tunnel_enabled:
            tunnel_config_dict = _discovery_ssh_tunnel_config_dict(request, host=request.host, port=request.port)
            tunnel_config = ssh_tunnel_config_from_dict(tunnel_config_dict, default_remote_port=1433)
            tunnel = SSHTunnel(tunnel_config)
            tunnel.start()
            connect_host = "127.0.0.1"
            connect_port = tunnel.local_port
            logger.info(f"SSH tunnel established for MSSQL discovery: localhost:{connect_port}")

        success, database_options, error = await asyncio.to_thread(discover_databases, connect_host, connect_port)
        accessible_databases = [d.name for d in database_options if d.accessible]
        return MssqlDiscoverResponse(
            success=success,
            databases=accessible_databases,
            database_options=database_options,
            error=error,
        )
    except asyncio.TimeoutError:
        return MssqlDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error="Connection timed out",
        )
    except Exception as e:
        error_msg = str(e)
        if "Authentication" in error_msg:
            error_msg = f"SSH tunnel authentication failed: {error_msg}"
        return MssqlDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error=f"Discovery failed: {error_msg}",
        )
    finally:
        if tunnel:
            tunnel.stop()


@router.post("/tools/mysql/discover", response_model=MysqlDiscoverResponse, tags=["Tools"])
async def discover_mysql_databases(request: MysqlDiscoverRequest, _user: User = Depends(require_admin)):
    """
    Discover available databases on a MySQL/MariaDB server. Admin only.
    Connects to the server and lists all accessible databases.
    Supports direct connections, Docker containers, and SSH tunnels.
    """
    tunnel = None

    def discover_databases(connect_host: str, connect_port: int) -> tuple[bool, list[DatabaseDiscoverOption], str | None]:
        try:
            direct_user = request.user or ""
            direct_password = request.password or ""

            def mysql_access_error(err: Exception | str) -> str:
                msg = str(err).strip()
                lower = msg.lower()
                if "access denied" in lower:
                    return "Login does not have access to this database"
                if "unknown database" in lower:
                    return "Database not found"
                return msg or "Connection failed"

            # Handle Docker container mode
            if request.container:
                container = request.container

                # Get credentials from container environment
                def get_env_var(var_name: str) -> str | None:
                    try:
                        result = subprocess.run(
                            ["docker", "exec", container, "printenv", var_name],
                            capture_output=True,
                            text=True,
                            timeout=10,
                            check=False,
                        )
                        return result.stdout.strip() if result.returncode == 0 else None
                    except Exception:
                        return None

                # Try MYSQL_USER, fallback to root
                user = get_env_var("MYSQL_USER") or "root"
                # Try MYSQL_PASSWORD for regular user, MYSQL_ROOT_PASSWORD for root
                if user == "root":
                    password = get_env_var("MYSQL_ROOT_PASSWORD") or ""
                else:
                    password = get_env_var("MYSQL_PASSWORD") or ""

                # Execute mysql command inside container to list databases
                result = subprocess.run(
                    [
                        "docker",
                        "exec",
                        container,
                        "mysql",
                        f"-u{user}",
                        f"-p{password}",
                        "-N",
                        "-e",
                        "SHOW DATABASES",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )

                if result.returncode != 0:
                    return False, [], f"MySQL command failed: {result.stderr}"

                # Parse database list, excluding system databases
                system_dbs = {
                    "information_schema",
                    "mysql",
                    "performance_schema",
                    "sys",
                }
                databases = [db.strip() for db in result.stdout.strip().split("\n") if db.strip() and db.strip().lower() not in system_dbs]
                container_database_options: list[DatabaseDiscoverOption] = []
                for db in databases:
                    check_result = subprocess.run(
                        [
                            "docker",
                            "exec",
                            container,
                            "mysql",
                            f"-u{user}",
                            f"-p{password}",
                            "-D",
                            db,
                            "-N",
                            "-e",
                            "SELECT 1",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    if check_result.returncode == 0:
                        container_database_options.append(DatabaseDiscoverOption(name=db, accessible=True))
                    else:
                        err_text = (check_result.stderr or check_result.stdout or "").strip()
                        container_database_options.append(
                            DatabaseDiscoverOption(
                                name=db,
                                accessible=False,
                                access_error=mysql_access_error(err_text),
                            )
                        )

                return True, container_database_options, None

            # Direct connection mode (or through SSH tunnel)
            try:
                with mysql_connect(
                    host=connect_host,
                    port=connect_port,
                    user=direct_user,
                    password=direct_password,
                    database="information_schema",  # Connect to information_schema to list databases
                    connect_timeout=15,
                ) as conn:
                    cursor = conn.cursor()

                    # Query for non-system databases
                    cursor.execute("""
                        SELECT SCHEMA_NAME FROM information_schema.SCHEMATA
                        WHERE SCHEMA_NAME NOT IN ('information_schema', 'mysql', 'performance_schema', 'sys')
                        ORDER BY SCHEMA_NAME
                        """)
                    rows = cursor.fetchall() or []
                    db_list: list[str] = []
                    for row in rows:
                        if not row:
                            continue

                        name = None
                        if isinstance(row, dict):
                            name = row.get("SCHEMA_NAME")
                            if name is None and row:
                                # Fallback to first value in dict
                                name = next(iter(row.values()), None)
                        elif isinstance(row, (list, tuple)):
                            if len(row) > 0:
                                name = row[0]
                        else:
                            # Fallback: try attribute or str
                            try:
                                name = row[0]  # type: ignore[index]
                            except Exception:
                                name = str(row)

                        if name:
                            db_list.append(str(name))

                    direct_database_options: list[DatabaseDiscoverOption] = []
                    for db_name in db_list:
                        try:
                            with mysql_connect(
                                host=connect_host,
                                port=connect_port,
                                user=direct_user,
                                password=direct_password,
                                database=db_name,
                                connect_timeout=10,
                            ):
                                pass
                            direct_database_options.append(DatabaseDiscoverOption(name=db_name, accessible=True))
                        except Exception as check_error:
                            direct_database_options.append(
                                DatabaseDiscoverOption(
                                    name=db_name,
                                    accessible=False,
                                    access_error=mysql_access_error(check_error),
                                )
                            )

                    return True, direct_database_options, None
            except Exception as e:
                # Fallback: if global discovery fails, try connecting to the specific database if provided
                if request.database:
                    try:
                        with mysql_connect(
                            host=connect_host,
                            port=connect_port,
                            user=direct_user,
                            password=direct_password,
                            database=request.database,
                            connect_timeout=10,
                        ):
                            pass
                        return (
                            True,
                            [
                                DatabaseDiscoverOption(
                                    name=request.database,
                                    accessible=True,
                                )
                            ],
                            None,
                        )
                    except Exception as fallback_error:
                        # Prefer the fallback error message if it is more descriptive
                        if str(fallback_error):
                            e = fallback_error

                # Log the discovery failure for visibility in container logs
                logger.error(
                    "MySQL discovery failed",
                    exc_info=e,
                    extra={
                        "host": connect_host,
                        "port": connect_port,
                        "user": request.user,
                        "database": request.database,
                        "ssh_tunnel": bool(request.ssh_tunnel_enabled),
                    },
                )

                error_msg = str(e) or "Unknown error"
                if getattr(e, "args", None):
                    arg_parts = [str(a) for a in e.args if str(a)]
                    if arg_parts:
                        error_msg = " | ".join(arg_parts)

                return False, [], f"Connection error: {error_msg}"

        except MysqlConnectionError as e:
            return False, [], str(e)
        except Exception as e:
            error_msg = str(e) or "Unknown error"
            if getattr(e, "args", None):
                arg_parts = [str(a) for a in e.args if str(a)]
                if arg_parts:
                    error_msg = " | ".join(arg_parts)
            # Log the outer exception to help diagnose opaque UI errors
            logger.error(
                "MySQL discovery encountered an unexpected error",
                exc_info=e,
                extra={
                    "host": connect_host,
                    "port": connect_port,
                    "user": request.user,
                    "database": request.database,
                    "ssh_tunnel": bool(request.ssh_tunnel_enabled),
                },
            )
            return False, [], f"Connection error: {error_msg}"

    try:
        # Determine host and port (may be overridden by SSH tunnel)
        connect_host = request.host or "127.0.0.1"
        connect_port = request.port

        # Set up SSH tunnel if enabled
        if request.ssh_tunnel_enabled:
            tunnel_config_dict = _discovery_ssh_tunnel_config_dict(request, host=request.host or "127.0.0.1", port=request.port)
            tunnel_config = ssh_tunnel_config_from_dict(tunnel_config_dict, default_remote_port=3306)
            tunnel = SSHTunnel(tunnel_config)
            tunnel.start()
            connect_host = "127.0.0.1"
            connect_port = tunnel.local_port
            logger.info(f"SSH tunnel established for MySQL discovery: localhost:{connect_port}")

        success, database_options, error = await asyncio.to_thread(discover_databases, connect_host, connect_port)
        databases = [db.name for db in database_options if db.accessible]
        return MysqlDiscoverResponse(
            success=success,
            databases=databases,
            database_options=database_options,
            error=error,
        )
    except asyncio.TimeoutError:
        return MysqlDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error="Connection timed out",
        )
    except Exception as e:
        error_msg = str(e)
        if "Authentication" in error_msg:
            error_msg = f"SSH tunnel authentication failed: {error_msg}"
        return MysqlDiscoverResponse(
            success=False,
            databases=[],
            database_options=[],
            error=f"Discovery failed: {error_msg}",
        )
    finally:
        if tunnel:
            tunnel.stop()


@router.post(
    "/tools/influxdb/discover",
    response_model=InfluxdbDiscoverResponse,
    tags=["Tools"],
)
async def discover_influxdb_buckets(request: InfluxdbDiscoverRequest, _user: User = Depends(require_admin)):
    """
    Discover available buckets on an InfluxDB server. Admin only.
    Supports direct connections and SSH tunnels.
    """
    tunnel = None

    def discover_buckets(effective_url: str) -> tuple[bool, list[str], str | None]:
        try:
            from influxdb_client import InfluxDBClient  # type: ignore[import-untyped]
        except ImportError:
            return False, [], "influxdb-client package not installed"

        if not request.org:
            return (
                False,
                [],
                "Organization is required to discover buckets. Enter the org name and try again.",
            )

        client = None
        try:
            client = InfluxDBClient(
                url=effective_url,
                token=request.token,
                org=request.org,
                timeout=15000,
            )
            # Prefer the Flux buckets() query over the management API
            # because read-only tokens typically cannot call the management
            # endpoint but CAN run Flux queries.
            try:
                tables = client.query_api().query("buckets()", org=request.org)
                buckets = sorted({r.values.get("name", "") for t in tables for r in t.records if r.values.get("name")})
                return True, buckets, None
            except Exception:
                pass

            # Fallback: management API (requires broader permissions)
            buckets_response = client.buckets_api().find_buckets(org=request.org)
            buckets = sorted({b.name for b in (buckets_response.buckets or []) if b.name})
            return True, buckets, None

        except Exception as e:
            err = str(e)
            if "401" in err or "unauthorized" in err.lower():
                return (
                    False,
                    [],
                    "Token authentication failed — check the token and organization name",
                )
            if "not found" in err.lower() or "organization" in err.lower():
                return (
                    False,
                    [],
                    f"Organization '{request.org}' not found on this InfluxDB server",
                )
            return False, [], err
        finally:
            if client:
                try:
                    client.close()
                except Exception:
                    pass

    try:
        if not request.host:
            return InfluxdbDiscoverResponse(
                success=False,
                buckets=[],
                database_options=[],
                error="Host is required",
            )
        if not request.token:
            return InfluxdbDiscoverResponse(
                success=False,
                buckets=[],
                database_options=[],
                error="Token is required",
            )
        if not request.org:
            return InfluxdbDiscoverResponse(
                success=False,
                buckets=[],
                database_options=[],
                error="Organization is required",
            )

        host = request.host
        port = request.port
        scheme = "https" if request.use_https else "http"
        effective_url = f"{scheme}://{host}:{port}"

        if request.ssh_tunnel_enabled:
            tunnel_config_dict = _discovery_ssh_tunnel_config_dict(request, host=host, port=port)
            tunnel_config = ssh_tunnel_config_from_dict(tunnel_config_dict, default_remote_port=port)
            tunnel = SSHTunnel(tunnel_config)
            tunnel.start()
            effective_url = f"{scheme}://127.0.0.1:{tunnel.local_port}"
            logger.info(f"SSH tunnel established for InfluxDB discovery: localhost:{tunnel.local_port}")

        success, buckets, error = await asyncio.to_thread(discover_buckets, effective_url)
        options = [DatabaseDiscoverOption(name=name, accessible=True, access_error=None) for name in buckets]

        return InfluxdbDiscoverResponse(
            success=success,
            buckets=buckets,
            database_options=options,
            error=error,
        )
    except Exception as e:
        error_msg = str(e)
        if "Authentication" in error_msg:
            error_msg = f"SSH tunnel authentication failed: {error_msg}"
        return InfluxdbDiscoverResponse(
            success=False,
            buckets=[],
            database_options=[],
            error=f"Discovery failed: {error_msg}",
        )
    finally:
        if tunnel:
            tunnel.stop()


@router.post("/tools/pdm/discover", response_model=PdmDiscoverResponse, tags=["Tools"])
async def discover_pdm_schema(request: PdmDiscoverRequest, _user: User = Depends(require_admin)):
    """
    Discover PDM schema metadata from a SolidWorks PDM database. Admin only.
    Returns available file extensions and variable names.
    Supports SSH tunnel connections for remote database access.
    """
    tunnel = None
    try:
        # Set up connection parameters
        connect_host = request.host
        connect_port = request.port

        # Start SSH tunnel if enabled
        if request.ssh_tunnel_enabled:
            tunnel_config_dict = _discovery_ssh_tunnel_config_dict(request, host=request.host, port=request.port)
            tunnel_config = ssh_tunnel_config_from_dict(
                tunnel_config_dict,
                default_remote_port=1433,  # MSSQL default port
            )
            tunnel = SSHTunnel(tunnel_config)
            tunnel.start()
            connect_host = "127.0.0.1"
            connect_port = tunnel.local_port

        def discover_schema(host: str, port: int) -> tuple[bool, list[str], list[str], int, str | None]:
            """Returns (success, file_extensions, variable_names, doc_count, error)."""
            try:
                with mssql_connect(
                    host=host,
                    port=port,
                    user=request.user,
                    password=request.password,
                    database=request.database,
                    login_timeout=10,
                    timeout=30,
                ) as conn:
                    cursor = conn.cursor()

                    # Get distinct file extensions from Documents table
                    # Use RIGHT() with CHARINDEX on reversed string to get extension from end
                    # Filter out configuration markers containing angle brackets
                    cursor.execute("""
                        SELECT DISTINCT
                            UPPER(RIGHT(Filename, CHARINDEX('.', REVERSE(Filename)))) AS Extension
                        FROM Documents
                        WHERE Filename LIKE '%.%'
                            AND Deleted = 0
                            AND CHARINDEX('.', REVERSE(Filename)) > 1
                            AND CHARINDEX('.', REVERSE(Filename)) <= 10
                            AND Filename NOT LIKE '%<%'
                        ORDER BY Extension
                        """)
                    ext_rows = cursor.fetchall() or []
                    extensions = []
                    for row in ext_rows:
                        ext_value = None
                        if isinstance(row, dict):
                            ext_value = row.get("Extension")
                        elif row and len(row) > 0:
                            ext_value = row[0]
                        if ext_value:
                            extensions.append(str(ext_value))

                    # Get all variable names from Variable table
                    # Filter out GUID-like names (patterns like {xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx})
                    cursor.execute("""
                        SELECT VariableName FROM Variable
                        WHERE VariableName NOT LIKE '{________-____-____-____-____________}'
                            AND VariableName NOT LIKE '{%-%-%-%-%}'
                        ORDER BY VariableName
                        """)
                    var_rows = cursor.fetchall() or []
                    variables = []
                    for row in var_rows:
                        var_value = None
                        if isinstance(row, dict):
                            var_value = row.get("VariableName")
                        elif row and len(row) > 0:
                            var_value = row[0]
                        if var_value:
                            variables.append(str(var_value))

                    # Get total document count
                    cursor.execute("SELECT COUNT(*) as cnt FROM Documents WHERE Deleted = 0")
                    result = cursor.fetchone()
                    if isinstance(result, dict):
                        doc_count = int(result.get("cnt", 0))
                    elif result:
                        doc_count = int(result[0])
                    else:
                        doc_count = 0

                    return True, extensions, variables, doc_count, None

            except MssqlConnectionError as e:
                return False, [], [], 0, str(e)
            except Exception as e:
                return False, [], [], 0, f"Connection error: {str(e)}"

        success, extensions, variables, doc_count, error = await asyncio.to_thread(discover_schema, connect_host, connect_port)
        return PdmDiscoverResponse(
            success=success,
            file_extensions=extensions,
            variable_names=variables,
            document_count=doc_count,
            error=error,
        )
    except asyncio.TimeoutError:
        return PdmDiscoverResponse(success=False, error="Connection timed out")
    except Exception as e:
        error_msg = str(e)
        if "Authentication" in error_msg:
            error_msg = f"SSH tunnel authentication failed: {error_msg}"
        return PdmDiscoverResponse(success=False, error=f"Discovery failed: {error_msg}")
    finally:
        if tunnel:
            tunnel.stop()


@router.post("/tools/ssh/generate-keypair", response_model=SSHKeyPairResponse, tags=["Tools"])
async def generate_ssh_keypair(comment: str = "ragtime", passphrase: str = "", _user: User = Depends(require_admin)):
    """
    Generate a new SSH keypair for use with remote connections. Admin only.
    Returns private key, public key, and fingerprint.
    The private key should be stored in the tool's connection config.
    The public key should be added to the remote server's authorized_keys.

    Args:
        comment: Comment for the key (appears in public key)
        passphrase: Optional passphrase to encrypt the private key
    """

    def _generate_keypair() -> tuple[str, str, str]:
        """Generate keypair in thread to avoid blocking event loop."""
        with tempfile.TemporaryDirectory() as tmpdir:
            key_path = os.path.join(tmpdir, "id_rsa")

            # Generate RSA keypair using ssh-keygen
            process = subprocess.run(
                [
                    "ssh-keygen",
                    "-t",
                    "rsa",
                    "-b",
                    "4096",
                    "-f",
                    key_path,
                    "-N",
                    passphrase,
                    "-C",
                    comment,
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )

            if process.returncode != 0:
                raise RuntimeError(f"Failed to generate keypair: {process.stderr}")

            # Read the generated keys
            with open(key_path, "r", encoding="utf-8") as f:
                private_key = f.read()
            with open(f"{key_path}.pub", "r", encoding="utf-8") as f:
                public_key = f.read().strip()

            # Get fingerprint
            fp_process = subprocess.run(
                ["ssh-keygen", "-lf", key_path],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            fingerprint = fp_process.stdout.strip() if fp_process.returncode == 0 else "unknown"

            return private_key, public_key, fingerprint

    try:
        # Run keypair generation in thread to avoid blocking event loop
        private_key, public_key, fingerprint = await asyncio.to_thread(_generate_keypair)
        return SSHKeyPairResponse(private_key=private_key, public_key=public_key, fingerprint=fingerprint)

    except subprocess.TimeoutExpired as e:
        raise HTTPException(status_code=500, detail="Key generation timed out") from e
    except Exception as e:
        logger.exception("Failed to generate SSH keypair")
        raise HTTPException(status_code=500, detail=str(e)) from e


# =============================================================================
# Filesystem Indexer Routes (must be before {tool_id} routes)
# =============================================================================


class FilesystemTestResponse(BaseModel):
    """Response from filesystem path test."""

    success: bool
    message: str
    file_count: Optional[int] = None
    sample_files: Optional[List[str]] = None


@router.post(
    "/tools/filesystem/test",
    response_model=FilesystemTestResponse,
    tags=["Filesystem Indexer"],
)
async def test_filesystem_path(config: FilesystemConnectionConfig, _user: User = Depends(require_admin)):
    """
    Test filesystem path accessibility. Admin only.

    Validates that the configured path is accessible and counts matching files.
    Used during the wizard to validate configuration.
    """
    result = await filesystem_indexer.validate_path_access(config)
    return FilesystemTestResponse(
        success=result["success"],
        message=result["message"],
        file_count=result.get("file_count"),
        sample_files=result.get("sample_files"),
    )


@router.post("/tools/{tool_id}/test", response_model=ToolTestResponse, tags=["Tools"])
async def test_saved_tool_connection(tool_id: str, _user: User = Depends(require_admin)):
    """Test the connection for a saved tool configuration."""
    config = await repository.get_tool_config(tool_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    # Test the connection
    if config.tool_type == ToolType.SOLIDWORKS:
        result = await _test_solidworks_connection(config.model_dump())
    else:
        result = await test_tool_connection(ToolTestRequest(tool_type=config.tool_type, connection_config=config.connection_config))

    # Update shared health state and persisted last-test fields.
    health_result = await tool_health_monitor.record_tool_test_result(
        tool_id,
        success=result.success,
        message=result.message,
    )
    if result.success or health_result.changed_tool_ids:
        invalidate_settings_cache()
        await rag.refresh_tools()
        notify_tools_changed()

    return result


async def _heartbeat_check(tool_type, config: dict) -> ToolTestResponse:
    """
    Quick heartbeat check for a tool connection.
    Uses minimal queries/commands to verify connectivity.
    """
    # Normalize tool_type to string value (handle enum or string)
    if hasattr(tool_type, "value"):
        tool_type_str = tool_type.value
    else:
        tool_type_str = str(tool_type)

    if tool_type_str == "postgres":
        return await _heartbeat_postgres(config)
    elif tool_type_str == "mysql":
        return await _heartbeat_mysql(config)
    elif tool_type_str == "mssql":
        return await _heartbeat_mssql(config)
    elif tool_type_str == "influxdb":
        return await _heartbeat_influxdb(config)
    elif tool_type_str == "odoo_shell":
        return await _heartbeat_odoo(config)
    elif tool_type_str in {"ssh_shell", "windows_shell", "solidworks"}:
        return await _heartbeat_ssh({**config, "shell": "powershell" if tool_type_str != "ssh_shell" else "posix"})
    elif tool_type_str == "filesystem_indexer":
        return await _heartbeat_filesystem(config)
    elif tool_type_str == "solidworks_pdm":
        return await _heartbeat_pdm(config)
    elif tool_type_str == "http_api":
        return await _heartbeat_http_api(config)
    else:
        return ToolTestResponse(success=False, message=f"Unknown tool type: {tool_type_str}")


async def _heartbeat_http_api(config: dict) -> ToolTestResponse:
    try:
        parsed_config = HttpApiConnectionConfig(**config)
        result = await http_api_broker.validate_configuration(parsed_config, perform_login=False)
        return ToolTestResponse(success=result.success, message=result.message, details=result.details)
    except Exception as exc:
        return ToolTestResponse(
            success=False,
            message=_sanitize_http_api_error_message(exc, fallback="HTTP API heartbeat failed."),
        )


def _start_ssh_tunnel_if_enabled(
    config: dict,
    host: str,
    port: int,
    *,
    total_timeout: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    on_client_created: Optional[Callable[[Any], None]] = None,
) -> tuple[Optional["SSHTunnel"], str, int]:
    """Start SSH tunnel if enabled and return (tunnel, host, port)."""
    tunnel_cfg_dict = build_ssh_tunnel_config(config, host, port)
    if not tunnel_cfg_dict:
        return None, host, port

    tunnel_config = ssh_tunnel_config_from_dict(tunnel_cfg_dict, default_remote_port=port)
    if total_timeout is not None:
        bounded_timeout = max(0.1, total_timeout)
        tunnel_config.timeout = max(1, min(tunnel_config.timeout, math.ceil(bounded_timeout)))
        tunnel_config.total_timeout = bounded_timeout
    tunnel = SSHTunnel(tunnel_config)
    if cancel_event is not None or on_client_created is not None:
        tunnel.start(cancel_event=cancel_event, on_client_created=on_client_created)
    else:
        tunnel.start()
    return tunnel, "127.0.0.1", tunnel.local_port


_POSTGRES_HEARTBEAT_TIMEOUT_SECONDS = 5.0
_POSTGRES_HEARTBEAT_TUNNEL_TIMEOUT_SECONDS = 10.0
_POSTGRES_HEARTBEAT_POLL_SLICE_SECONDS = 0.1


def _wait_psycopg2_async(conn: Any, deadline: float, cancel_event: Optional[threading.Event] = None) -> None:
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise TimeoutError("PostgreSQL heartbeat cancelled")
        if deadline - time.monotonic() <= 0:
            raise TimeoutError("PostgreSQL heartbeat timed out")
        state = conn.poll()
        if state == pg_extensions.POLL_OK:
            if cancel_event is not None and cancel_event.is_set():
                raise TimeoutError("PostgreSQL heartbeat cancelled")
            if deadline - time.monotonic() <= 0:
                raise TimeoutError("PostgreSQL heartbeat timed out")
            return
        if state == pg_extensions.POLL_READ:
            events = selectors.EVENT_READ
        elif state == pg_extensions.POLL_WRITE:
            events = selectors.EVENT_WRITE
        else:
            raise RuntimeError(f"Unexpected psycopg2 poll state: {state}")
        with selectors.DefaultSelector() as selector:
            selector.register(conn.fileno(), events)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise TimeoutError("PostgreSQL heartbeat cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("PostgreSQL heartbeat timed out")
                if selector.select(min(remaining, _POSTGRES_HEARTBEAT_POLL_SLICE_SECONDS)):
                    break


def _resolve_postgres_host_entry(
    host_entry: str, connect_port: int, *, deadline: float, cancel_event: Optional[threading.Event]
) -> list[tuple[str, Optional[str]]]:
    if host_entry.startswith(("/", "@")):
        return [(host_entry, None)]
    addresses = _resolve_host_addresses_cancellable(host_entry, connect_port, deadline=deadline, cancel_event=cancel_event)
    seen_ips: set[str] = set()
    targets: list[tuple[str, Optional[str]]] = []
    for _family, _socktype, _proto, _canon, sockaddr in addresses:
        resolved_ip = str(sockaddr[0])
        if resolved_ip not in seen_ips:
            seen_ips.add(resolved_ip)
            targets.append((host_entry, resolved_ip))
    return targets


def _heartbeat_postgres_direct_sync(
    config: dict,
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
    *,
    timeout_seconds: float = _POSTGRES_HEARTBEAT_TIMEOUT_SECONDS,
    abort_controller: Optional[WorkerAbortController] = None,
) -> ToolTestResponse:
    tunnel: Optional["SSHTunnel"] = None
    conn = None
    try:
        deadline = time.monotonic() + timeout_seconds
        cancel_event = abort_controller.cancel_event if abort_controller is not None else None
        if cancel_event is not None and cancel_event.is_set():
            raise TimeoutError("PostgreSQL heartbeat cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("PostgreSQL heartbeat timed out")
        on_client_created = (lambda client: abort_controller.register(client.close)) if abort_controller is not None else None
        tunnel, connect_host, connect_port = _start_ssh_tunnel_if_enabled(
            config, host, port, total_timeout=remaining, cancel_event=cancel_event, on_client_created=on_client_created
        )
        host_entries = [part.strip() for part in connect_host.split(",") if part.strip()]
        if not host_entries:
            raise ValueError("No PostgreSQL host configured")
        last_error: Optional[Exception] = None
        for host_entry in host_entries:
            if cancel_event is not None and cancel_event.is_set():
                raise TimeoutError("PostgreSQL heartbeat cancelled")
            if deadline - time.monotonic() <= 0:
                raise TimeoutError("PostgreSQL heartbeat timed out")
            try:
                targets = _resolve_postgres_host_entry(host_entry, connect_port, deadline=deadline, cancel_event=cancel_event)
            except TimeoutError:
                raise
            except OSError as exc:
                last_error = exc
                continue
            if not targets:
                last_error = ConnectionError(f"Unable to resolve PostgreSQL host: {host_entry}")
                continue
            for target_host, resolved_ip in targets:
                if cancel_event is not None and cancel_event.is_set():
                    raise TimeoutError("PostgreSQL heartbeat cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("PostgreSQL heartbeat timed out")
                connect_kwargs: dict[str, Any] = {
                    "host": target_host,
                    "port": connect_port,
                    "connect_timeout": max(1, math.ceil(remaining)),
                    "async_": 1,
                }
                if resolved_ip is not None:
                    connect_kwargs["hostaddr"] = resolved_ip
                if user:
                    connect_kwargs["user"] = user
                if password:
                    connect_kwargs["password"] = password
                if database:
                    connect_kwargs["dbname"] = database
                try:
                    conn = psycopg2.connect(**connect_kwargs)
                    _wait_psycopg2_async(conn, deadline, cancel_event)
                    cursor = conn.cursor()
                    try:
                        cursor.execute("SELECT 1")
                        _wait_psycopg2_async(conn, deadline, cancel_event)
                        cursor.fetchone()
                    finally:
                        cursor.close()
                    return ToolTestResponse(success=True, message="OK")
                except (TimeoutError, asyncio.CancelledError):
                    raise
                except Exception as exc:
                    if conn is not None:
                        with contextlib.suppress(Exception):
                            conn.close()
                        conn = None
                    last_error = exc
        if last_error is not None:
            raise last_error
        raise ConnectionError(f"Unable to resolve PostgreSQL host: {connect_host}")
    except Exception as e:
        return ToolTestResponse(success=False, message=(str(e).strip() or "PostgreSQL heartbeat failed")[:100])
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if tunnel is not None:
            try:
                tunnel.stop()
            except Exception:
                pass


async def _heartbeat_postgres(config: dict) -> ToolTestResponse:
    """Quick PostgreSQL heartbeat check."""
    host = config.get("host", "")
    port = coerce_int_metadata(config.get("port", 5432), default=5432)
    user = config.get("user", "")
    password = config.get("password", "")
    database = config.get("database", "")
    container = config.get("container", "")
    docker_ssh_config = docker_ssh_config_from_dict(config, timeout=10)

    try:
        if container:
            cmd = [
                "docker",
                "exec",
                "-i",
                container,
                "bash",
                "-c",
                'PGPASSWORD="${POSTGRES_PASSWORD}" psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" -c "SELECT 1;"',
            ]
            if docker_ssh_config:
                result = await _run_remote_docker_command(docker_ssh_config, cmd, timeout=10.0)
                if result.success:
                    return ToolTestResponse(success=True, message="OK")
                error = (result.stderr or result.stdout).strip()
                return ToolTestResponse(success=False, message=(error or "Remote Docker PostgreSQL heartbeat failed")[:100])
            env = None
        elif host or config.get("ssh_tunnel_enabled", False):
            timeout_seconds = _POSTGRES_HEARTBEAT_TUNNEL_TIMEOUT_SECONDS if config.get("ssh_tunnel_enabled", False) else _POSTGRES_HEARTBEAT_TIMEOUT_SECONDS
            abort_controller = WorkerAbortController()
            return await run_abortable_worker(
                functools.partial(
                    _heartbeat_postgres_direct_sync,
                    config,
                    host or "127.0.0.1",
                    port,
                    user,
                    password,
                    database,
                    timeout_seconds=timeout_seconds,
                    abort_controller=abort_controller,
                ),
                abort_controller,
            )
        else:
            return ToolTestResponse(success=False, message="No connection configured")

        process = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        _stdout, stderr = await process.communicate()

        return ToolTestResponse(
            success=process.returncode == 0,
            message=("OK" if process.returncode == 0 else stderr.decode("utf-8", errors="replace").strip()[:100]),
        )
    except Exception as e:
        return ToolTestResponse(success=False, message=str(e)[:100])


async def _heartbeat_mysql(config: dict) -> ToolTestResponse:
    """Quick MySQL/MariaDB heartbeat check."""
    host = config.get("host", "")
    port = coerce_int_metadata(config.get("port", 3306), default=3306)
    user = config.get("user", "")
    password = config.get("password", "")
    database = config.get("database", "")
    container = config.get("container", "")
    docker_network = config.get("docker_network", "")

    if not host and not container:
        return ToolTestResponse(success=False, message="MySQL not configured")

    if container:
        docker_ssh_config = docker_ssh_config_from_dict(config, timeout=10)
        if docker_ssh_config:
            user_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_USER"],
                timeout=10.0,
            )
            root_password_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_ROOT_PASSWORD"],
                timeout=10.0,
            )
            password_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_PASSWORD"],
                timeout=10.0,
            )
            database_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_DATABASE"],
                timeout=10.0,
            )
            db_user = user_result.stdout.strip() if user_result.success and user_result.stdout.strip() else "root"
            db_password = root_password_result.stdout.strip() if db_user == "root" else password_result.stdout.strip()
            db_name = database or (database_result.stdout.strip() if database_result.success else "")

            cmd = ["docker", "exec", container, "mysql", f"-u{db_user}", f"-p{db_password}", "-N", "-e", "SELECT 1"]
            if db_name:
                cmd.append(db_name)

            result = await _run_remote_docker_command(docker_ssh_config, cmd, timeout=10.0)
            if result.success:
                return ToolTestResponse(success=True, message="OK")
            error = (result.stderr or result.stdout).strip()
            return ToolTestResponse(success=False, message=(error or "Remote Docker MySQL heartbeat failed")[:100])

        ssh_tunnel_config = None
    else:
        ssh_tunnel_config = build_ssh_tunnel_config(config, host, port)

    success, message, _ = await test_mysql_connection(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        container=container,
        docker_network=docker_network,
        ssh_tunnel_config=ssh_tunnel_config,
        timeout=5,
    )

    return ToolTestResponse(
        success=success,
        message=message[:100] if message else "OK",
    )


async def _heartbeat_mssql(config: dict) -> ToolTestResponse:
    """Quick MSSQL heartbeat check."""
    host = config.get("host", "")
    port = coerce_int_metadata(config.get("port", 1433), default=1433)
    user = config.get("user", "")
    password = config.get("password", "")
    database = config.get("database", "")

    if not host or not user or not database:
        return ToolTestResponse(success=False, message="MSSQL not configured")

    ssh_tunnel_config = build_ssh_tunnel_config(config, host, port)

    success, message, _ = await test_mssql_connection(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        ssh_tunnel_config=ssh_tunnel_config,
        timeout=5,
    )

    return ToolTestResponse(
        success=success,
        message="OK" if success else message[:100],
    )


async def _heartbeat_influxdb(config: dict) -> ToolTestResponse:
    """Quick InfluxDB heartbeat check."""
    host = config.get("host", "")
    port = coerce_int_metadata(config.get("port", 8086), default=8086)
    use_https = bool(config.get("use_https", False))
    token = config.get("token", "")
    org = config.get("org", "")
    bucket = config.get("bucket", "")

    if not host or not token or not org:
        return ToolTestResponse(success=False, message="InfluxDB not configured")

    ssh_tunnel_config = build_ssh_tunnel_config(config, host, port)

    success, message, _ = await test_influxdb_connection(
        host=host,
        port=port,
        use_https=use_https,
        token=token,
        org=org,
        bucket=bucket,
        timeout=5,
        ssh_tunnel_config=ssh_tunnel_config,
    )

    return ToolTestResponse(
        success=success,
        message="OK" if success else message[:100],
    )


async def _heartbeat_odoo(config: dict) -> ToolTestResponse:
    """Quick Odoo container/SSH heartbeat check."""
    mode = config.get("mode", "docker")

    if mode == "ssh":
        # SSH mode - use socket-level check (non-blocking, avoids paramiko thread issues)
        ssh_host = config.get("ssh_host", "")
        ssh_port = config.get("ssh_port", 22)
        ssh_user = config.get("ssh_user", "")

        if not ssh_host or not ssh_user:
            return ToolTestResponse(success=False, message="SSH not configured")

        try:
            # Use asyncio socket to check if SSH port is reachable
            reader, writer = await asyncio.wait_for(asyncio.open_connection(ssh_host, ssh_port), timeout=3.0)

            # Read SSH banner to verify it's actually an SSH server
            banner = await asyncio.wait_for(reader.readline(), timeout=2.0)
            writer.close()
            await writer.wait_closed()

            if banner and b"SSH" in banner:
                return ToolTestResponse(success=True, message="OK")
            else:
                return ToolTestResponse(
                    success=False,
                    message=f"Not an SSH server: {banner.decode('utf-8', errors='replace')[:50]}",
                )

        except asyncio.TimeoutError:
            return ToolTestResponse(success=False, message="Connection timeout")
        except ConnectionRefusedError:
            return ToolTestResponse(success=False, message="Connection refused")
        except OSError as e:
            return ToolTestResponse(success=False, message=str(e)[:100])
    else:
        # Docker mode - check container is running
        container = config.get("container", "")
        docker_ssh_config = docker_ssh_config_from_dict(config, timeout=10)
        if not container:
            return ToolTestResponse(success=False, message="No container configured")

        try:
            if docker_ssh_config:
                result = await _run_remote_docker_command(
                    docker_ssh_config,
                    ["docker", "inspect", "-f", "{{.State.Running}}", container],
                    timeout=10.0,
                )
                if not result.success:
                    error = (result.stderr or result.stdout).strip()
                    return ToolTestResponse(success=False, message=(error or "Remote Docker container not accessible")[:100])
                return ToolTestResponse(
                    success=result.stdout.strip().lower() == "true",
                    message="OK" if result.stdout.strip().lower() == "true" else "Container not running",
                )

            cmd = ["docker", "exec", "-i", container, "echo", "OK"]
            process = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            _stdout, stderr = await process.communicate()

            return ToolTestResponse(
                success=process.returncode == 0,
                message=("OK" if process.returncode == 0 else stderr.decode("utf-8", errors="replace").strip()[:100]),
            )
        except Exception as e:
            return ToolTestResponse(success=False, message=str(e)[:100])


def _get_ssh_cache_key(config: dict) -> str:
    """Generate a cache key that keeps relay-backed pairings isolated."""
    host = config.get("host", "")
    port = config.get("port", 22)
    user = config.get("user", "")
    return f"{host}:{port}:{user}:{config.get('transport', '')}:{config.get('pairing_id', '')}:{config.get('shell', '')}"


async def _deep_ssh_credential_check(config: dict) -> ToolTestResponse:
    """
    Perform a full SSH credential validation using Paramiko.

    This is slower but verifies that credentials are correct.
    Results are cached for 15 seconds to avoid repeated checks.
    """
    host = config.get("host", "")
    port = config.get("port", 22)
    user = config.get("user", "")
    key_path = config.get("key_path")
    key_content = config.get("key_content")
    key_passphrase = config.get("key_passphrase")
    password = config.get("password")

    if not host or not user:
        return ToolTestResponse(success=False, message="SSH not configured")

    ssh_config = SSHConfig(
        host=host,
        port=port,
        user=user,
        password=password if password else None,
        key_path=key_path if key_path else None,
        key_content=key_content if key_content else None,
        key_passphrase=key_passphrase if key_passphrase else None,
        timeout=10,  # Shorter timeout for heartbeat check
        total_timeout=10.0,
        shell=config.get("shell", "posix"),
        host_keys=config.get("host_keys"),
        pairing_id=config.get("pairing_id"),
        transport=config.get("transport"),
    )

    try:
        abort_controller = WorkerAbortController()
        result = await run_abortable_worker(
            lambda: test_ssh_connection(
                ssh_config, cancel_event=abort_controller.cancel_event, on_client_created=lambda client: abort_controller.register(client.close)
            ),
            abort_controller,
        )

        if result.success:
            return ToolTestResponse(success=True, message="OK")
        else:
            error_msg = result.stderr or result.stdout or "Authentication failed"
            # Truncate for heartbeat display
            return ToolTestResponse(
                success=False,
                message=error_msg[:80] if len(error_msg) > 80 else error_msg,
            )

    except Exception as e:
        return ToolTestResponse(success=False, message=f"SSH error: {str(e)[:60]}")


async def _heartbeat_ssh(config: dict) -> ToolTestResponse:
    """
    SSH heartbeat check with credential validation.

    Uses cached credential check results (refreshed every 15 seconds) to avoid
    repeated SSH authentication work while still validating that credentials are
    correct. This intentionally mirrors the manual SSH test instead of using a
    separate socket/banner precheck, which can produce false timeouts under load.
    """
    host = config.get("host", "")
    port = config.get("port", 22)
    user = config.get("user", "")

    if not host or not user:
        return ToolTestResponse(success=False, message="SSH not configured")

    cache_key = _get_ssh_cache_key(config)
    current_time = time.time()

    # Check if we have a valid cached result
    if cache_key in _ssh_credential_cache:
        cached_time, cached_result = _ssh_credential_cache[cache_key]
        cache_age = current_time - cached_time

        if cache_age < _SSH_CREDENTIAL_CACHE_TTL:
            # Return cached result
            return cached_result

    check_task = asyncio.create_task(_deep_ssh_credential_check(config))
    try:
        result = await asyncio.wait_for(asyncio.shield(check_task), timeout=12.0)
        _ssh_credential_cache[cache_key] = (current_time, result)
        return result
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        check_task.cancel()
        cancelled = isinstance(exc, asyncio.CancelledError)
        while not check_task.done():
            try:
                await asyncio.shield(check_task)
            except asyncio.CancelledError:
                if not check_task.done():
                    cancelled = True
            except Exception:
                break
        if cancelled:
            raise asyncio.CancelledError
        result = ToolTestResponse(success=False, message="Credential check timeout")
        _ssh_credential_cache[cache_key] = (current_time, result)
        return result


async def _heartbeat_filesystem(config: dict) -> ToolTestResponse:
    """Quick filesystem indexer heartbeat check - verify base path is accessible."""
    base_path = config.get("base_path", "")

    if not base_path:
        return ToolTestResponse(success=False, message="Filesystem path not configured")

    def _check_fs() -> ToolTestResponse:
        path = Path(base_path)
        if not path.exists():
            return ToolTestResponse(success=False, message=f"Path does not exist: {base_path}")
        if not path.is_dir():
            return ToolTestResponse(success=False, message=f"Path is not a directory: {base_path}")
        try:
            entries = list(path.iterdir())[:5]
            return ToolTestResponse(success=True, message=f"OK - {len(entries)} entries accessible")
        except PermissionError:
            return ToolTestResponse(success=False, message=f"Permission denied: {base_path}")
        except Exception as e:
            return ToolTestResponse(success=False, message=str(e)[:100])

    return await asyncio.to_thread(_check_fs)


def _heartbeat_pdm_sync(
    config: dict, host: str, port: int, user: str, password: str, database: str, *, timeout_seconds: float, abort_controller: WorkerAbortController
) -> ToolTestResponse:
    deadline = time.monotonic() + timeout_seconds
    tunnel: Optional["SSHTunnel"] = None
    try:
        tunnel, connect_host, connect_port = _start_ssh_tunnel_if_enabled(
            config,
            host,
            port,
            total_timeout=max(0.0, deadline - time.monotonic()),
            cancel_event=abort_controller.cancel_event,
            on_client_created=lambda client: abort_controller.register(client.close),
        )
        remaining = deadline - time.monotonic()
        if abort_controller.cancel_event.is_set() or remaining <= 0:
            raise TimeoutError("PDM heartbeat timed out")
        with mssql_connect(
            host=connect_host,
            port=connect_port,
            user=user,
            password=password,
            database=database,
            login_timeout=max(1, math.ceil(remaining)),
            timeout=max(1, math.ceil(remaining)),
            as_dict=False,
        ) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            return ToolTestResponse(success=True, message="OK")
    finally:
        if tunnel:
            tunnel.stop()


async def _heartbeat_pdm(config: dict) -> ToolTestResponse:
    """Quick SolidWorks PDM database heartbeat check."""

    host = config.get("host", "")
    port = coerce_int_metadata(config.get("port", 1433), default=1433)
    user = config.get("user", "")
    password = config.get("password", "")
    database = config.get("database", "")

    if not all([host, user, password, database]):
        return ToolTestResponse(success=False, message="PDM connection not configured")

    timeout_seconds = 10.0 if config.get("ssh_tunnel_enabled", False) else 6.0
    abort_controller = WorkerAbortController()
    try:
        return await run_abortable_worker(
            functools.partial(
                _heartbeat_pdm_sync, config, host, port, user, password, database, timeout_seconds=timeout_seconds, abort_controller=abort_controller
            ),
            abort_controller,
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        return ToolTestResponse(success=False, message="Connection timed out")
    except Exception as e:
        return ToolTestResponse(success=False, message=str(e)[:80])


async def _test_postgres_connection(config: dict) -> ToolTestResponse:
    """Test PostgreSQL connection. Supports direct, Docker container, and SSH tunnel modes."""
    host = config.get("host", "")
    port = config.get("port", 5432)
    user = config.get("user", "")
    password = config.get("password", "")
    database = config.get("database", "")
    container = config.get("container", "")
    ssh_tunnel_enabled = config.get("ssh_tunnel_enabled", False)

    try:
        if container:
            # Docker container test. Container mode takes precedence over any
            # stale SSH tunnel flags left in the config.
            docker_ssh_config = docker_ssh_config_from_dict(config, timeout=30)
            cmd = [
                "docker",
                "exec",
                "-i",
                container,
                "bash",
                "-c",
                'PGPASSWORD="${POSTGRES_PASSWORD}" psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" -c "SELECT 1;"',
            ]
            if docker_ssh_config:
                result = await _run_remote_docker_command(docker_ssh_config, cmd, timeout=35.0)
                if result.success:
                    return ToolTestResponse(
                        success=True,
                        message="PostgreSQL connection successful (remote Docker)",
                        details={"host": container, "database": database, "mode": "docker_ssh"},
                    )
                error = (result.stderr or result.stdout).strip()
                return ToolTestResponse(success=False, message=f"Connection failed: {error}")
            env = None
        elif ssh_tunnel_enabled:
            # SSH tunnel mode - requires psycopg2
            ssh_tunnel_host = config.get("ssh_tunnel_host", "")
            ssh_tunnel_user = config.get("ssh_tunnel_user", "")

            if not ssh_tunnel_host:
                return ToolTestResponse(success=False, message="SSH tunnel host is required")
            if not ssh_tunnel_user:
                return ToolTestResponse(success=False, message="SSH tunnel user is required")
            if not user or not password:
                return ToolTestResponse(success=False, message="Database username and password are required")
            if not database:
                return ToolTestResponse(success=False, message="Database is required")

            # Build SSH tunnel config - host/port represent the remote endpoint
            ssh_tunnel_config_dict = {
                "ssh_tunnel_enabled": True,
                "ssh_tunnel_host": ssh_tunnel_host,
                "ssh_tunnel_port": config.get("ssh_tunnel_port", 22),
                "ssh_tunnel_user": ssh_tunnel_user,
                "ssh_tunnel_password": config.get("ssh_tunnel_password", ""),
                "ssh_tunnel_key_path": config.get("ssh_tunnel_key_path", ""),
                "ssh_tunnel_key_content": config.get("ssh_tunnel_key_content", ""),
                "ssh_tunnel_key_passphrase": config.get("ssh_tunnel_key_passphrase", ""),
                "host": host or "127.0.0.1",  # Remote endpoint from SSH server's perspective
                "port": port,
            }

            def do_tunnel_test() -> ToolTestResponse:
                try:
                    import psycopg2  # type: ignore[import-untyped]
                except ImportError:
                    return ToolTestResponse(
                        success=False,
                        message="psycopg2 package not installed. Install with: pip install psycopg2-binary",
                    )

                tunnel = None
                conn = None
                try:
                    tunnel_cfg = ssh_tunnel_config_from_dict(ssh_tunnel_config_dict, default_remote_port=5432)
                    if not tunnel_cfg:
                        return ToolTestResponse(success=False, message="Invalid SSH tunnel configuration")

                    tunnel = SSHTunnel(tunnel_cfg)
                    local_port = tunnel.start()

                    conn = psycopg2.connect(
                        host="127.0.0.1",
                        port=local_port,
                        user=user,
                        password=password,
                        dbname=database,
                        connect_timeout=30,
                    )
                    cursor = conn.cursor()
                    cursor.execute("SELECT version()")
                    version = cursor.fetchone()
                    cursor.close()

                    return ToolTestResponse(
                        success=True,
                        message="PostgreSQL connection successful (via SSH tunnel)",
                        details={
                            "mode": "ssh_tunnel",
                            "ssh_host": ssh_tunnel_host,
                            "database": database,
                            "version": (version[0].split(",")[0] if version else "Unknown"),
                        },
                    )
                except Exception as e:
                    error_str = str(e)
                    if "password authentication failed" in error_str:
                        return ToolTestResponse(
                            success=False,
                            message="Authentication failed - check username and password",
                        )
                    if "does not exist" in error_str:
                        return ToolTestResponse(
                            success=False,
                            message=f"Database '{database}' does not exist",
                        )
                    return ToolTestResponse(success=False, message=f"Connection failed: {error_str}")
                finally:
                    if conn:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    if tunnel:
                        try:
                            tunnel.stop()
                        except Exception:
                            pass

            return await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, do_tunnel_test),
                timeout=35.0,
            )

        elif host:
            # Direct connection test
            cmd = [
                "psql",
                "-h",
                host,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                database,
                "-c",
                "SELECT 1;",
            ]
            env = {"PGPASSWORD": password}
        else:
            return ToolTestResponse(
                success=False,
                message="Either host, container, or SSH tunnel must be specified",
            )

        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env),
            timeout=10.0,
        )
        _stdout, stderr = await process.communicate()

        if process.returncode == 0:
            return ToolTestResponse(
                success=True,
                message="PostgreSQL connection successful",
                details={"host": host or container, "database": database},
            )
        else:
            error = stderr.decode("utf-8", errors="replace").strip()
            return ToolTestResponse(success=False, message=f"Connection failed: {error}")

    except asyncio.TimeoutError:
        return ToolTestResponse(success=False, message="Connection timed out after 10 seconds")
    except FileNotFoundError:
        return ToolTestResponse(success=False, message="Required command (psql or docker) not found")
    except Exception as e:
        return ToolTestResponse(success=False, message=f"Connection test failed: {str(e)}")


async def _test_mssql_connection(config: dict) -> ToolTestResponse:
    """Test MSSQL/SQL Server connection. Supports direct and SSH tunnel modes."""
    ssh_tunnel_enabled = config.get("ssh_tunnel_enabled", False)

    if ssh_tunnel_enabled:
        # SSH tunnel mode
        ssh_tunnel_host = config.get("ssh_tunnel_host", "")
        ssh_tunnel_user = config.get("ssh_tunnel_user", "")
        user = config.get("user", "")
        password = config.get("password", "")
        database = config.get("database", "")
        host = config.get("host", "127.0.0.1")  # Remote endpoint from SSH server
        port = config.get("port", 1433)

        if not ssh_tunnel_host:
            return ToolTestResponse(success=False, message="SSH tunnel host is required")
        if not ssh_tunnel_user:
            return ToolTestResponse(success=False, message="SSH tunnel user is required")
        if not user or not password:
            return ToolTestResponse(success=False, message="Database username and password are required")
        if not database:
            return ToolTestResponse(success=False, message="Database is required")

        # Build SSH tunnel config - host/port represent the remote endpoint
        ssh_tunnel_config = {
            "ssh_tunnel_enabled": True,
            "ssh_tunnel_host": ssh_tunnel_host,
            "ssh_tunnel_port": config.get("ssh_tunnel_port", 22),
            "ssh_tunnel_user": ssh_tunnel_user,
            "ssh_tunnel_password": config.get("ssh_tunnel_password", ""),
            "ssh_tunnel_key_path": config.get("ssh_tunnel_key_path", ""),
            "ssh_tunnel_key_content": config.get("ssh_tunnel_key_content", ""),
            "ssh_tunnel_key_passphrase": config.get("ssh_tunnel_key_passphrase", ""),
            "host": host,  # Remote endpoint from SSH server's perspective
            "port": port,
        }

        success, message, details = await test_mssql_connection(
            user=user,
            password=password,
            database=database,
            timeout=30,
            ssh_tunnel_config=ssh_tunnel_config,
        )
    else:
        # Direct connection mode
        host = config.get("host", "")
        port = config.get("port", 1433)
        user = config.get("user", "")
        password = config.get("password", "")
        database = config.get("database", "")

        if not host:
            return ToolTestResponse(success=False, message="Host is required")
        if not user or not password:
            return ToolTestResponse(success=False, message="Username and password are required")
        if not database:
            return ToolTestResponse(success=False, message="Database is required")

        success, message, details = await test_mssql_connection(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            timeout=10,
        )

    return ToolTestResponse(success=success, message=message, details=details)


async def _test_mysql_connection(config: dict) -> ToolTestResponse:
    """Test MySQL/MariaDB connection. Supports direct, Docker container, and SSH tunnel modes."""
    container = config.get("container", "")
    ssh_tunnel_enabled = config.get("ssh_tunnel_enabled", False)

    if container:
        # Docker container mode
        docker_network = config.get("docker_network", "")
        database = config.get("database", "")
        docker_ssh_config = docker_ssh_config_from_dict(config, timeout=30)

        if not database:
            return ToolTestResponse(success=False, message="Database is required")

        if docker_ssh_config:
            user_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_USER"],
                timeout=10.0,
            )
            root_password_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_ROOT_PASSWORD"],
                timeout=10.0,
            )
            password_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "printenv", "MYSQL_PASSWORD"],
                timeout=10.0,
            )
            db_user = user_result.stdout.strip() if user_result.success and user_result.stdout.strip() else "root"
            db_password = root_password_result.stdout.strip() if db_user == "root" else password_result.stdout.strip()

            test_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", container, "mysql", f"-u{db_user}", f"-p{db_password}", "-N", "-e", "SELECT VERSION()", database],
                timeout=35.0,
            )
            if test_result.success:
                return ToolTestResponse(
                    success=True,
                    message=f"Connected to {database} in remote container {container}",
                    details={
                        "version": test_result.stdout.strip() or "Unknown",
                        "database": database,
                        "container": container,
                        "docker_network": docker_network,
                        "mode": "docker_ssh",
                    },
                )
            error = (test_result.stderr or test_result.stdout).strip()
            return ToolTestResponse(success=False, message=f"Connection failed: {error}")

        success, message, details = await test_mysql_connection(
            container=container,
            docker_network=docker_network,
            database=database,
            timeout=30,
        )
    elif ssh_tunnel_enabled:
        # SSH tunnel mode
        ssh_tunnel_host = config.get("ssh_tunnel_host", "")
        ssh_tunnel_user = config.get("ssh_tunnel_user", "")
        user = config.get("user", "")
        password = config.get("password", "")
        database = config.get("database", "")
        host = config.get("host", "127.0.0.1")  # Remote endpoint from SSH server
        port = config.get("port", 3306)

        if not ssh_tunnel_host:
            return ToolTestResponse(success=False, message="SSH tunnel host is required")
        if not ssh_tunnel_user:
            return ToolTestResponse(success=False, message="SSH tunnel user is required")
        if not user or not password:
            return ToolTestResponse(success=False, message="Database username and password are required")
        if not database:
            return ToolTestResponse(success=False, message="Database is required")

        # Build SSH tunnel config - host/port represent the remote endpoint
        ssh_tunnel_config = {
            "ssh_tunnel_enabled": True,
            "ssh_tunnel_host": ssh_tunnel_host,
            "ssh_tunnel_port": config.get("ssh_tunnel_port", 22),
            "ssh_tunnel_user": ssh_tunnel_user,
            "ssh_tunnel_password": config.get("ssh_tunnel_password", ""),
            "ssh_tunnel_key_path": config.get("ssh_tunnel_key_path", ""),
            "ssh_tunnel_key_content": config.get("ssh_tunnel_key_content", ""),
            "ssh_tunnel_key_passphrase": config.get("ssh_tunnel_key_passphrase", ""),
            "host": host,  # Remote endpoint from SSH server's perspective
            "port": port,
        }

        success, message, details = await test_mysql_connection(
            user=user,
            password=password,
            database=database,
            timeout=30,
            ssh_tunnel_config=ssh_tunnel_config,
        )
    else:
        # Direct connection mode
        host = config.get("host", "")
        port = config.get("port", 3306)
        user = config.get("user", "")
        password = config.get("password", "")
        database = config.get("database", "")

        if not host:
            return ToolTestResponse(success=False, message="Host is required")
        if not user or not password:
            return ToolTestResponse(success=False, message="Username and password are required")
        if not database:
            return ToolTestResponse(success=False, message="Database is required")

        success, message, details = await test_mysql_connection(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            timeout=10,
        )

    return ToolTestResponse(success=success, message=message, details=details)


async def _test_influxdb_connection(config: dict) -> ToolTestResponse:
    """Test InfluxDB connection. Supports direct and SSH tunnel modes."""
    host = config.get("host", "")
    port = coerce_int_metadata(config.get("port", 8086), default=8086)
    use_https = bool(config.get("use_https", False))
    token = config.get("token", "")
    org = config.get("org", "")
    bucket = config.get("bucket", "")
    ssh_tunnel_enabled = config.get("ssh_tunnel_enabled", False)

    if not host:
        return ToolTestResponse(success=False, message="Host is required")
    if not token:
        return ToolTestResponse(success=False, message="Token is required")
    if not org:
        return ToolTestResponse(success=False, message="Organization is required")

    ssh_tunnel_config = None
    if ssh_tunnel_enabled:
        ssh_tunnel_host = config.get("ssh_tunnel_host", "")
        ssh_tunnel_user = config.get("ssh_tunnel_user", "")
        if not ssh_tunnel_host:
            return ToolTestResponse(success=False, message="SSH tunnel host is required")
        if not ssh_tunnel_user:
            return ToolTestResponse(success=False, message="SSH tunnel user is required")

        ssh_tunnel_config = {
            "ssh_tunnel_enabled": True,
            "ssh_tunnel_host": ssh_tunnel_host,
            "ssh_tunnel_port": coerce_int_metadata(config.get("ssh_tunnel_port", 22), default=22),
            "ssh_tunnel_user": ssh_tunnel_user,
            "ssh_tunnel_password": config.get("ssh_tunnel_password", ""),
            "ssh_tunnel_key_path": config.get("ssh_tunnel_key_path", ""),
            "ssh_tunnel_key_content": config.get("ssh_tunnel_key_content", ""),
            "ssh_tunnel_key_passphrase": config.get("ssh_tunnel_key_passphrase", ""),
            "host": host,
            "port": port,
        }

    success, message, details = await test_influxdb_connection(
        host=host,
        port=port,
        use_https=use_https,
        token=token,
        org=org,
        bucket=bucket,
        timeout=10,
        ssh_tunnel_config=ssh_tunnel_config,
    )

    return ToolTestResponse(success=success, message=message, details=details)


async def _test_odoo_connection(config: dict) -> ToolTestResponse:
    """Test Odoo shell connection (Docker or SSH mode)."""
    mode = config.get("mode", "docker")

    if mode == "ssh":
        return await _test_odoo_ssh_connection(config)
    else:
        return await _test_odoo_docker_connection(config)


async def _test_odoo_ssh_connection(config: dict) -> ToolTestResponse:
    """Test Odoo shell connection via SSH using Paramiko."""

    ssh_host = config.get("ssh_host", "")
    ssh_port = config.get("ssh_port", 22)
    ssh_user = config.get("ssh_user", "")
    ssh_key_path = config.get("ssh_key_path", "")
    ssh_key_content = config.get("ssh_key_content", "")
    ssh_key_passphrase = config.get("ssh_key_passphrase", "")
    ssh_password = config.get("ssh_password", "")
    database = config.get("database", "odoo")
    config_path = config.get("config_path", "")
    odoo_bin_path = config.get("odoo_bin_path", "odoo-bin")
    working_directory = config.get("working_directory", "")
    run_as_user = config.get("run_as_user", "")

    if not ssh_host or not ssh_user:
        return ToolTestResponse(success=False, message="SSH host and user are required")

    # Build SSH config
    ssh_config = SSHConfig(
        host=ssh_host,
        port=ssh_port,
        user=ssh_user,
        password=ssh_password if ssh_password else None,
        key_path=ssh_key_path if ssh_key_path else None,
        key_content=ssh_key_content if ssh_key_content else None,
        key_passphrase=ssh_key_passphrase if ssh_key_passphrase else None,
        timeout=30,
    )

    try:
        # First test basic SSH connectivity
        loop = asyncio.get_event_loop()
        ssh_result = await loop.run_in_executor(None, lambda: test_ssh_connection(ssh_config))

        if not ssh_result.success:
            return ToolTestResponse(
                success=False,
                message=f"SSH connection failed: {ssh_result.stderr or ssh_result.stdout}",
            )

        version_cmd_parts = shlex.split(odoo_bin_path) + ["--version"]
        version_cmd = shlex.join(version_cmd_parts)
        if run_as_user:
            version_cmd = f"sudo -u {shlex.quote(run_as_user)} {version_cmd}"
        if working_directory:
            version_cmd = f"cd {shlex.quote(working_directory)} && {version_cmd}"

        version_result = await loop.run_in_executor(None, lambda: execute_ssh_command(ssh_config, version_cmd))
        if version_result.success:
            version = version_result.stdout.strip() or "unknown"
            return ToolTestResponse(
                success=True,
                message=f"Odoo command accessible via SSH: {version}",
                details={"host": ssh_host, "database": database, "version": version, "mode": "ssh"},
            )

        executable = shlex.split(odoo_bin_path)[0] if shlex.split(odoo_bin_path) else "odoo-bin"
        which_cmd = f"command -v {shlex.quote(executable)}"
        if run_as_user:
            which_cmd = f"sudo -u {shlex.quote(run_as_user)} {which_cmd}"
        if working_directory:
            which_cmd = f"cd {shlex.quote(working_directory)} && {which_cmd}"
        which_result = await loop.run_in_executor(None, lambda: execute_ssh_command(ssh_config, which_cmd))

        if which_result.success:
            return ToolTestResponse(
                success=True,
                message="Odoo command accessible via SSH",
                details={"host": ssh_host, "database": database, "version": "detected (custom wrapper)", "mode": "ssh"},
            )

        output = version_result.output or which_result.output
        output_snippet = output[-500:] if len(output) > 500 else output
        return ToolTestResponse(
            success=False,
            message="Odoo command not found via SSH",
            details={"output_tail": output_snippet},
        )

    except Exception as e:
        return ToolTestResponse(success=False, message=f"SSH test failed: {str(e)}")


async def _test_odoo_docker_connection(config: dict) -> ToolTestResponse:
    """Test Odoo shell connection via Docker."""
    container = config.get("container", "")
    database = config.get("database", "odoo")
    config_path = config.get("config_path", "")
    docker_network = config.get("docker_network", "")
    docker_ssh_config = docker_ssh_config_from_dict(config, timeout=120)

    if not container:
        return ToolTestResponse(success=False, message="Container name is required")

    try:
        if docker_ssh_config:
            inspect_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "inspect", "-f", "{{.State.Running}}", container],
                timeout=15.0,
            )
            if not inspect_result.success:
                return ToolTestResponse(success=False, message=f"Container '{container}' not found or not accessible on remote host")
            if inspect_result.stdout.strip().lower() != "true":
                return ToolTestResponse(success=False, message=f"Container '{container}' is not running")

            version = "unknown"
            version_result = await _run_remote_docker_command(
                docker_ssh_config,
                ["docker", "exec", "-i", container, "odoo", "--version"],
                timeout=15.0,
            )
            if version_result.success:
                version = version_result.stdout.strip()
            else:
                which_result = await _run_remote_docker_command(
                    docker_ssh_config,
                    ["docker", "exec", "-i", container, "which", "odoo"],
                    timeout=10.0,
                )
                if not which_result.success:
                    return ToolTestResponse(success=False, message="Odoo command not found in remote container")
                version = "detected (custom wrapper)"

            return ToolTestResponse(
                success=True,
                message=f"Odoo command accessible on remote Docker host: {version}",
                details={
                    "container": container,
                    "database": database,
                    "version": version,
                    "docker_network": docker_network,
                    "mode": "docker_ssh",
                },
            )

        # Test if container is running
        cmd = ["docker", "inspect", "-f", "{{.State.Running}}", container]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
            timeout=10.0,
        )
        stdout, _stderr = await process.communicate()

        if process.returncode != 0:
            return ToolTestResponse(
                success=False,
                message=f"Container '{container}' not found or not accessible",
            )

        is_running = stdout.decode().strip().lower() == "true"
        if not is_running:
            return ToolTestResponse(success=False, message=f"Container '{container}' is not running")

        # Get Odoo version - try multiple approaches
        version = "unknown"

        # Try direct odoo --version (works for standard Odoo)
        cmd = ["docker", "exec", "-i", container, "odoo", "--version"]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
            timeout=10.0,
        )
        stdout, _stderr = await process.communicate()

        if process.returncode == 0:
            version = stdout.decode().strip()
        else:
            # Try alternative: check if odoo shell command exists
            cmd = ["docker", "exec", "-i", container, "which", "odoo"]
            process = await asyncio.wait_for(
                asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
                timeout=5.0,
            )
            stdout, _ = await process.communicate()

            if process.returncode != 0:
                return ToolTestResponse(success=False, message="Odoo command not found in container")
            # odoo exists, but --version not supported (custom wrapper)
            version = "detected (custom wrapper)"

        return ToolTestResponse(
            success=True,
            message=f"Odoo command accessible: {version}",
            details={
                "container": container,
                "database": database,
                "version": version,
                "docker_network": docker_network,
                "mode": "docker",
            },
        )

    except asyncio.TimeoutError:
        return ToolTestResponse(
            success=False,
            message="Connection timed out",
        )
    except FileNotFoundError:
        return ToolTestResponse(success=False, message="Docker command not found")
    except Exception as e:
        return ToolTestResponse(success=False, message=f"Connection test failed: {str(e)}")


async def _test_ssh_connection(config: dict) -> ToolTestResponse:
    """Test SSH shell connection using Paramiko."""

    host = config.get("host", "")
    port = config.get("port", 22)
    user = config.get("user", "")
    key_path = config.get("key_path")
    key_content = config.get("key_content")
    key_passphrase = config.get("key_passphrase")
    password = config.get("password")

    if not host or not user:
        return ToolTestResponse(success=False, message="Host and user are required")

    ssh_config = SSHConfig(
        host=host,
        port=port,
        user=user,
        password=password if password else None,
        key_path=key_path if key_path else None,
        key_content=key_content if key_content else None,
        key_passphrase=key_passphrase if key_passphrase else None,
        timeout=15,
        shell=config.get("shell", "posix"),
        host_keys=config.get("host_keys"),
        pairing_id=config.get("pairing_id"),
        transport=config.get("transport"),
    )

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: test_ssh_connection(ssh_config))

        if result.success:
            return ToolTestResponse(
                success=True,
                message="SSH connection successful",
                details={"host": host, "user": user, "port": port},
            )
        else:
            return ToolTestResponse(
                success=False,
                message=f"SSH connection failed: {result.stderr or result.stdout}",
            )

    except Exception as e:
        return ToolTestResponse(success=False, message=f"SSH test failed: {str(e)}")


# -----------------------------------------------------------------------------
# Docker Discovery (Networks and Containers)
# -----------------------------------------------------------------------------


class DockerNetwork(BaseModel):
    """Information about a Docker network."""

    name: str
    driver: str
    scope: str
    containers: List[str] = []


class DockerContainer(BaseModel):
    """Information about a Docker container."""

    name: str
    image: str
    status: str
    networks: List[str] = []
    has_odoo: bool = False


class DockerDiscoveryResponse(BaseModel):
    """Response from Docker discovery."""

    success: bool
    message: str
    networks: List[DockerNetwork] = []
    containers: List[DockerContainer] = []
    current_network: Optional[str] = None
    current_container: Optional[str] = None


class DockerDiscoverRequest(BaseModel):
    """Optional SSH target for Docker discovery."""

    docker_ssh_host: Optional[str] = None
    docker_ssh_port: Optional[int] = 22
    docker_ssh_user: Optional[str] = None
    docker_ssh_password: Optional[str] = None
    docker_ssh_key_path: Optional[str] = None
    docker_ssh_key_content: Optional[str] = None
    docker_ssh_key_passphrase: Optional[str] = None


async def _run_remote_docker_command(
    ssh_config: SSHConfig,
    command: list[str],
    timeout: float = 10.0,
    input_data: str | None = None,
):
    """Run a Docker command on a remote host without blocking the event loop."""
    bounded_timeout = min(ssh_config.total_timeout, timeout) if ssh_config.total_timeout and ssh_config.total_timeout > 0 else timeout
    bounded_config = replace(ssh_config, total_timeout=bounded_timeout)
    abort_controller = WorkerAbortController()
    return await run_abortable_worker(
        lambda: execute_docker_command_on_remote_host(
            bounded_config,
            command,
            input_data=input_data,
            cancel_event=abort_controller.cancel_event,
            on_client_created=lambda client: abort_controller.register(client.close),
        ),
        abort_controller,
        timeout=timeout,
    )


async def _discover_remote_docker_resources(request: DockerDiscoverRequest) -> DockerDiscoveryResponse:
    """Discover Docker resources on a remote host over SSH."""
    ssh_config = docker_ssh_config_from_dict(request.model_dump(exclude_none=True), timeout=15)
    if not ssh_config:
        return DockerDiscoveryResponse(success=False, message="Remote Docker SSH host and user are required")

    networks: list[DockerNetwork] = []
    containers_by_name: dict[str, DockerContainer] = {}
    container_parse_errors = 0

    async def inspect_container(container_name: str) -> DockerContainer | None:
        inspect_result = await _run_remote_docker_command(
            ssh_config,
            [
                "docker",
                "inspect",
                "-f",
                "{{.Name}}|{{.Config.Image}}|{{.State.Status}}|{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
                container_name,
            ],
            timeout=10.0,
        )
        if not inspect_result.success:
            return None
        name, image, status, network_text = (inspect_result.stdout.strip().split("|", 3) + ["", "", "", ""])[:4]
        normalized_name = name.strip().lstrip("/") or container_name
        container_networks = network_text.strip().split()
        has_odoo = False
        if "odoo" in image.lower() or "odoo" in normalized_name.lower():
            has_odoo = True
        return DockerContainer(
            name=normalized_name,
            image=image.strip(),
            status=status.strip(),
            networks=container_networks,
            has_odoo=has_odoo,
        )

    try:
        # Verify Docker is callable before returning an empty discovery result.
        version_result = await _run_remote_docker_command(ssh_config, ["docker", "version", "--format", "{{.Server.Version}}"], timeout=20.0)
        if not version_result.success:
            message = version_result.stderr or version_result.stdout or "Docker command failed on remote host"
            return DockerDiscoveryResponse(success=False, message=message.strip())

        networks_result = await _run_remote_docker_command(
            ssh_config,
            ["docker", "network", "ls", "--format", "{{json .}}"],
            timeout=15.0,
        )
        if not networks_result.success:
            message = networks_result.stderr or networks_result.stdout or "Docker network discovery failed on remote host"
            return DockerDiscoveryResponse(success=False, message=message.strip())

        for line in networks_result.stdout.strip().split("\n"):
            if not line:
                continue
            try:
                net = json.loads(line)
            except json.JSONDecodeError:
                continue
            if net.get("Name") not in ["bridge", "host", "none"]:
                networks.append(
                    DockerNetwork(
                        name=net.get("Name", ""),
                        driver=net.get("Driver", ""),
                        scope=net.get("Scope", ""),
                    )
                )

        containers_result = await _run_remote_docker_command(
            ssh_config,
            ["docker", "ps", "--format", "{{json .}}"],
            timeout=15.0,
        )
        if not containers_result.success:
            message = containers_result.stderr or containers_result.stdout or "Docker container discovery failed on remote host"
            return DockerDiscoveryResponse(success=False, message=message.strip())

        for line in containers_result.stdout.strip().split("\n"):
            if not line:
                continue
            try:
                cont = json.loads(line)
            except json.JSONDecodeError:
                container_parse_errors += 1
                continue

            container_name = cont.get("Names", "")
            inspected = await inspect_container(container_name)
            if inspected:
                # Preserve the friendlier Status text from `docker ps` when available.
                inspected.status = cont.get("Status", inspected.status)
                inspected.image = cont.get("Image", inspected.image)
                if "odoo" in inspected.image.lower() or "odoo" in inspected.name.lower():
                    inspected.has_odoo = True
                containers_by_name[inspected.name] = inspected

        for network in networks:
            network_result = await _run_remote_docker_command(
                ssh_config,
                ["docker", "network", "inspect", network.name, "--format", "{{json .Containers}}"],
                timeout=10.0,
            )
            if not network_result.success or not network_result.stdout.strip():
                continue
            try:
                attached_containers = json.loads(network_result.stdout.strip()) or {}
            except json.JSONDecodeError:
                continue
            for attached in attached_containers.values():
                if not isinstance(attached, dict):
                    continue
                attached_name = str(attached.get("Name") or "")
                if not attached_name or attached_name in containers_by_name:
                    continue
                inspected = await inspect_container(attached_name)
                if inspected:
                    containers_by_name[inspected.name] = inspected

        containers = list(containers_by_name.values())
        for network in networks:
            network.containers = [c.name for c in containers if network.name in c.networks]

        parse_note = f" ({container_parse_errors} docker ps row(s) could not be parsed)" if container_parse_errors else ""
        return DockerDiscoveryResponse(
            success=True,
            message=f"Found {len(networks)} networks and {len(containers)} containers on remote Docker host{parse_note}",
            networks=networks,
            containers=containers,
            current_network=None,
            current_container=None,
        )
    except asyncio.TimeoutError:
        return DockerDiscoveryResponse(success=False, message="Remote Docker discovery timed out")
    except Exception as e:
        return DockerDiscoveryResponse(success=False, message=f"Remote Docker discovery failed: {str(e)}")


@router.post("/docker/discover", response_model=DockerDiscoveryResponse, tags=["Tools"])
async def discover_docker_resources_with_options(
    request: DockerDiscoverRequest | None = Body(default=None),
    _user: User = Depends(require_admin),
):
    """Discover local Docker resources, or remote Docker resources via SSH."""
    if request and request.docker_ssh_host:
        return await _discover_remote_docker_resources(request)
    return await discover_docker_resources(_user)


@router.get("/docker/discover", response_model=DockerDiscoveryResponse, tags=["Tools"])
async def discover_docker_resources(_user: User = Depends(require_admin)):
    """
    Discover Docker networks and containers for tool configuration.

    Returns available networks, running containers, and which containers have Odoo.
    Also detects the current ragtime container's network.
    """
    networks = []
    containers = []
    current_network = None
    current_container = None

    try:
        # Get our own container name by querying Docker
        hostname = os.environ.get("HOSTNAME", "")
        if hostname:
            # The hostname in Docker is typically the container ID
            # Get the actual container name from the ID
            cmd = ["docker", "inspect", "-f", "{{.Name}}", hostname]
            process = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, _ = await process.communicate()
            if process.returncode == 0:
                # Remove leading slash from container name
                current_container = stdout.decode().strip().lstrip("/")

        # Get networks
        cmd = ["docker", "network", "ls", "--format", "{{json .}}"]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
            timeout=10.0,
        )
        stdout, _ = await process.communicate()

        if process.returncode == 0:
            for line in stdout.decode().strip().split("\n"):
                if line:
                    try:
                        net = json.loads(line)
                        # Skip default networks
                        if net.get("Name") not in ["bridge", "host", "none"]:
                            networks.append(
                                DockerNetwork(
                                    name=net.get("Name", ""),
                                    driver=net.get("Driver", ""),
                                    scope=net.get("Scope", ""),
                                )
                            )
                    except json.JSONDecodeError:
                        continue

        # Get running containers
        cmd = ["docker", "ps", "--format", "{{json .}}"]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
            timeout=10.0,
        )
        stdout, _ = await process.communicate()

        if process.returncode == 0:
            for line in stdout.decode().strip().split("\n"):
                if line:
                    try:
                        cont = json.loads(line)
                        container_name = cont.get("Names", "")

                        # Get networks for this container
                        net_cmd = [
                            "docker",
                            "inspect",
                            "-f",
                            "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
                            container_name,
                        ]
                        net_process = await asyncio.create_subprocess_exec(*net_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        net_stdout, _ = await net_process.communicate()
                        container_networks = net_stdout.decode().strip().split() if net_process.returncode == 0 else []

                        # Check if this is the ragtime container
                        if current_container and container_name == current_container:
                            current_network = container_networks[0] if container_networks else None

                        # Check if container has Odoo (simple version check)
                        has_odoo = False
                        if "odoo" in cont.get("Image", "").lower() or "odoo" in container_name.lower():
                            try:
                                ver_cmd = [
                                    "docker",
                                    "exec",
                                    "-i",
                                    container_name,
                                    "odoo",
                                    "--version",
                                ]
                                ver_process = await asyncio.wait_for(
                                    asyncio.create_subprocess_exec(
                                        *ver_cmd,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,
                                    ),
                                    timeout=5.0,
                                )
                                await ver_process.communicate()
                                has_odoo = ver_process.returncode == 0
                            except Exception:
                                has_odoo = True  # Assume it's Odoo based on name

                        containers.append(
                            DockerContainer(
                                name=container_name,
                                image=cont.get("Image", ""),
                                status=cont.get("Status", ""),
                                networks=container_networks,
                                has_odoo=has_odoo,
                            )
                        )
                    except json.JSONDecodeError:
                        continue

        # Add container names to networks
        for network in networks:
            network.containers = [c.name for c in containers if network.name in c.networks]

        return DockerDiscoveryResponse(
            success=True,
            message=f"Found {len(networks)} networks and {len(containers)} containers",
            networks=networks,
            containers=containers,
            current_network=current_network,
            current_container=current_container,
        )

    except asyncio.TimeoutError:
        return DockerDiscoveryResponse(success=False, message="Docker discovery timed out")
    except FileNotFoundError:
        return DockerDiscoveryResponse(success=False, message="Docker command not found")
    except Exception as e:
        return DockerDiscoveryResponse(success=False, message=f"Docker discovery failed: {str(e)}")


@router.post("/docker/connect-network", tags=["Tools"])
async def connect_to_network(network_name: str, _user: User = Depends(require_admin)):
    """
    Connect the ragtime container to a Docker network.

    This enables container-to-container communication with services on that network.
    """
    # Get current container name
    container_name = os.environ.get("HOSTNAME", "ragtime-dev")

    try:
        # Check if already connected
        cmd = [
            "docker",
            "inspect",
            "-f",
            "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
            container_name,
        ]
        process = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, _ = await process.communicate()

        current_networks = stdout.decode().strip().split() if process.returncode == 0 else []

        if network_name in current_networks:
            return {
                "success": True,
                "message": f"Already connected to network '{network_name}'",
            }

        # Connect to the network
        cmd = ["docker", "network", "connect", network_name, container_name]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
            timeout=10.0,
        )
        _, stderr = await process.communicate()

        if process.returncode == 0:
            return {
                "success": True,
                "message": f"Connected to network '{network_name}'",
            }
        else:
            error = stderr.decode().strip()
            return {"success": False, "message": f"Failed to connect: {error}"}

    except asyncio.TimeoutError:
        return {"success": False, "message": "Network connection timed out"}
    except Exception as e:
        return {"success": False, "message": str(e)}


@router.post("/docker/disconnect-network", tags=["Tools"])
async def disconnect_from_network(network_name: str, _user: User = Depends(require_admin)):
    """
    Disconnect the ragtime container from a Docker network.

    Used for cleanup when removing tools that required network access.
    """
    # Get current container name
    container_name = os.environ.get("HOSTNAME", "ragtime-dev")

    # Don't disconnect from default networks
    protected_networks = ["ragtime_default", "bridge", "host", "none"]
    if network_name in protected_networks:
        return {
            "success": True,
            "message": f"Network '{network_name}' is protected, skipping disconnect",
        }

    try:
        # Check if connected
        cmd = [
            "docker",
            "inspect",
            "-f",
            "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
            container_name,
        ]
        process = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, _ = await process.communicate()

        current_networks = stdout.decode().strip().split() if process.returncode == 0 else []

        if network_name not in current_networks:
            return {
                "success": True,
                "message": f"Not connected to network '{network_name}'",
            }

        # Disconnect from the network
        cmd = ["docker", "network", "disconnect", network_name, container_name]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE),
            timeout=10.0,
        )
        _, stderr = await process.communicate()

        if process.returncode == 0:
            return {
                "success": True,
                "message": f"Disconnected from network '{network_name}'",
            }
        else:
            error = stderr.decode().strip()
            return {"success": False, "message": f"Failed to disconnect: {error}"}

    except asyncio.TimeoutError:
        return {"success": False, "message": "Network disconnection timed out"}
    except Exception as e:
        return {"success": False, "message": str(e)}


# -----------------------------------------------------------------------------
# Container Capabilities Detection
# -----------------------------------------------------------------------------


class ContainerCapabilitiesResponse(BaseModel):
    """Response from container capabilities check."""

    privileged: bool = Field(description="Whether the container is running in privileged mode")
    has_sys_admin: bool = Field(description="Whether the container has CAP_SYS_ADMIN capability")
    can_mount: bool = Field(description="Whether the container can perform mount operations (SMB/NFS)")
    message: str = Field(description="Human-readable explanation of the capabilities status")


def _check_container_capabilities() -> ContainerCapabilitiesResponse:
    """
    Check if the container has sufficient privileges for mounting filesystems.

    This checks for either privileged mode or CAP_SYS_ADMIN capability by:
    1. Reading /proc/self/status for capability flags
    2. Checking if we can read the raw effective capabilities bitmask

    CAP_SYS_ADMIN (bit 21) is required for mount operations.
    In privileged mode, all capabilities are granted.
    """
    caps = get_container_capabilities()
    privileged = caps.privileged
    has_sys_admin = caps.has_sys_admin

    can_mount = privileged or has_sys_admin

    if privileged:
        message = "Container is running in privileged mode. SMB/NFS mounts are available."
    elif has_sys_admin:
        message = "Container has CAP_SYS_ADMIN capability. SMB/NFS mounts are available."
    else:
        message = (
            "Container lacks mount privileges. To enable SMB/NFS mounting, "
            "uncomment 'privileged: true' and 'cap_add: SYS_ADMIN' in docker-compose.yml "
            "and restart the container."
        )

    return ContainerCapabilitiesResponse(
        privileged=privileged,
        has_sys_admin=has_sys_admin,
        can_mount=can_mount,
        message=message,
    )


@router.get(
    "/filesystem/capabilities",
    response_model=ContainerCapabilitiesResponse,
    tags=["Filesystem Indexer"],
)
async def check_container_capabilities(_user: User = Depends(require_admin)):
    """
    Check if the container has sufficient privileges for mounting SMB/NFS filesystems.

    Returns whether the container is running in privileged mode or has CAP_SYS_ADMIN,
    which are required for mounting network filesystems inside the container.

    This endpoint helps the UI determine whether to show SMB/NFS options in the
    filesystem indexer wizard.
    """
    return _check_container_capabilities()


# -----------------------------------------------------------------------------
# Host Filesystem Browser (for volume mount discovery)
# -----------------------------------------------------------------------------


class MountInfo(BaseModel):
    """Information about a mounted volume."""

    container_path: str
    host_path: str
    read_only: bool
    mount_type: str  # bind, volume, or tmpfs


class DirectoryEntry(BaseModel):
    """Entry in a directory listing."""

    name: str
    path: str
    is_dir: bool
    size: Optional[int] = None


class BrowseResponse(BaseModel):
    """Response from directory browsing."""

    path: str
    entries: List[DirectoryEntry]
    error: Optional[str] = None


class SSHBrowseRequest(BaseModel):
    """Request to browse remote SSH filesystem."""

    host: str = ""
    user: str = ""
    port: int = 22
    password: Optional[str] = None
    key_path: Optional[str] = None
    key_content: Optional[str] = None
    key_passphrase: Optional[str] = None
    path: str = "/"
    shell: Literal["posix", "powershell"] = "posix"
    host_keys: list[str] | None = None
    pairing_id: str | None = None
    transport: Literal["direct", "tunnel"] | None = None


async def _ssh_browse_config(request: SSHBrowseRequest) -> SSHConfig:
    """Build browse credentials, hydrating paired keys only from server storage."""
    if not request.pairing_id:
        return SSHConfig(
            host=request.host,
            user=request.user,
            port=request.port,
            password=request.password,
            key_path=request.key_path,
            key_content=request.key_content,
            key_passphrase=request.key_passphrase,
            shell=request.shell,
            host_keys=request.host_keys,
            transport=request.transport,
        )

    pairing = await remote_pairing_repository.get(request.pairing_id)
    if not pairing or str(getattr(pairing.get("status"), "value", pairing.get("status"))) != "paired":
        raise ValueError("Remote pairing is unavailable")
    tool = await repository.get_tool_config(str(pairing.get("toolId") or ""))
    connection = dict(tool.connection_config) if tool else {}
    if connection.get("pairing_id") != request.pairing_id or not connection.get("key_content"):
        raise ValueError("Remote pairing credentials are unavailable")
    return SSHConfig(
        host=str(connection.get("host") or ""),
        user=str(connection.get("user") or ""),
        port=coerce_int_metadata(connection.get("port", 22), default=22),
        key_content=str(connection["key_content"]),
        key_passphrase=str(connection["key_passphrase"]) if connection.get("key_passphrase") else None,
        password=str(connection["password"]) if connection.get("password") else None,
        shell=str(connection.get("shell") or "posix"),  # type: ignore[arg-type]
        host_keys=list(connection.get("host_keys") or []),
        pairing_id=request.pairing_id,
        transport=str(connection.get("transport")) if connection.get("transport") else None,  # type: ignore[arg-type]
    )


def _powershell_path_from_browser_path(path: str) -> str:
    """Convert browser-safe Windows paths such as ``/C:/Users`` to native paths."""
    normalized = (path or "/").strip()
    if "\x00" in normalized:
        raise ValueError("Path contains a null byte")
    if normalized == "/":
        return ""
    if normalized.startswith("//"):
        return "\\\\" + normalized[2:].replace("/", "\\")
    if not re.fullmatch(r"/[A-Za-z]:(?:/[^\\:*?\"<>|]*)*/*", normalized):
        raise ValueError("Windows paths must use /C:/... or //server/share notation")
    native = normalized[1:].replace("/", "\\")
    return f"{native}\\" if re.fullmatch(r"[A-Za-z]:", native) else native


def _browser_path_from_powershell_path(path: str) -> str:
    """Convert a native Windows path to the stable browser representation."""
    if path.startswith("\\\\"):
        return "//" + path[2:].replace("\\", "/")
    return "/" + path.replace("\\", "/")


async def _browse_powershell_ssh_filesystem(config: SSHConfig, path: str) -> BrowseResponse:
    """Browse a Windows host over SSH with structured PowerShell JSON output."""
    try:
        native_path = _powershell_path_from_browser_path(path)
    except ValueError as exc:
        return BrowseResponse(path=path, entries=[], error=str(exc))

    escaped_path = re.sub(r"['\u2018\u2019\u201a\u201b]", lambda match: match.group(0) * 2, native_path)
    if not native_path:
        command = "$ErrorActionPreference='Stop'; @((Get-PSDrive -PSProvider FileSystem | ForEach-Object { [pscustomobject]@{ name=$_.Name; path=$_.Root; is_dir=$true; size=$null } })) | ConvertTo-Json -Compress"
    else:
        command = (
            "$ErrorActionPreference='Stop'; "
            f"@((Get-ChildItem -LiteralPath '{escaped_path}' -Force | ForEach-Object {{ "
            "[pscustomobject]@{ name=$_.Name; path=$_.FullName; is_dir=[bool]$_.PSIsContainer; size=if ($_.PSIsContainer) { $null } else { [int64]$_.Length } } "
            "})) | ConvertTo-Json -Compress"
        )
    try:
        result = await asyncio.to_thread(execute_ssh_command, config, command)
    except Exception as exc:
        return BrowseResponse(path=path, entries=[], error=str(exc))
    if not result.success:
        return BrowseResponse(path=path, entries=[], error=result.stderr or result.stdout or "Failed to list directory")
    try:
        raw_entries = json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        return BrowseResponse(path=path, entries=[], error="Windows host returned invalid directory data")
    if isinstance(raw_entries, dict):
        raw_entries = [raw_entries]
    if not isinstance(raw_entries, list):
        return BrowseResponse(path=path, entries=[], error="Windows host returned invalid directory data")
    entries = [
        DirectoryEntry(
            name=str(entry.get("name") or ""),
            path=_browser_path_from_powershell_path(str(entry.get("path") or "")),
            is_dir=bool(entry.get("is_dir")),
            size=entry.get("size") if isinstance(entry.get("size"), int) else None,
        )
        for entry in raw_entries
        if isinstance(entry, dict) and str(entry.get("name") or "") and str(entry.get("path") or "")
    ]
    entries.sort(key=lambda entry: (not entry.is_dir, entry.name.lower()))
    return BrowseResponse(path=path, entries=entries)


class MountDiscoveryResponse(BaseModel):
    """Response from mount discovery."""

    mounts: List[MountInfo]
    suggested_paths: List[str]
    docker_compose_example: str


@router.get(
    "/filesystem/mounts",
    response_model=MountDiscoveryResponse,
    tags=["Filesystem Indexer"],
)
async def discover_mounts(
    context: str = Query(
        "indexing",
        description=(
            "Which container's mounts to discover. 'indexing' inspects the ragtime "
            "container (filesystem indexer source paths); 'userspace_mount' inspects "
            "the runtime container (paths bind-mounted into userspace sandboxes)."
        ),
    ),
    _user: User = Depends(require_admin),
):
    """
    Discover current volume mounts in the container.

    Returns mounted paths and example docker-compose configuration for adding new mounts.
    """
    context_normalized = (context or "indexing").strip().lower()
    if context_normalized not in {"indexing", "userspace_mount"}:
        context_normalized = "indexing"
    mounts = []

    target_hostnames: list[str]
    if context_normalized == "userspace_mount":
        # Runtime container is the authoritative mount target for userspace
        # live-bind mounts. Try common container names; production uses
        # "runtime" and the dev compose stack uses "runtime-dev".
        target_hostnames = [
            os.environ.get("RUNTIME_CONTAINER_NAME", "").strip(),
            "runtime",
            "runtime-dev",
        ]
        target_hostnames = [name for name in target_hostnames if name]
    else:
        target_hostnames = [os.environ.get("HOSTNAME", "")]
        target_hostnames = [name for name in target_hostnames if name]

    inspected_container: str | None = None

    try:
        for hostname in target_hostnames:
            cmd = ["docker", "inspect", "-f", "{{json .Mounts}}", hostname]
            process = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, _stderr = await process.communicate()
            if process.returncode != 0:
                continue
            import json

            try:
                mount_data = json.loads(stdout.decode().strip() or "[]")
            except json.JSONDecodeError:
                continue
            inspected_container = hostname
            for m in mount_data:
                mounts.append(
                    MountInfo(
                        container_path=m.get("Destination", ""),
                        host_path=m.get("Source", ""),
                        read_only=m.get("RW", True) is False,
                        mount_type=m.get("Type", "bind"),
                    )
                )
            if mounts:
                break
    except Exception as e:
        logger.warning(f"Failed to inspect mounts: {e}")

    # Fall back to /proc/mounts only when inspecting the local container.
    if not mounts and context_normalized == "indexing":
        try:
            with open("/proc/mounts", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4 and parts[1].startswith("/mnt"):
                        mounts.append(
                            MountInfo(
                                container_path=parts[1],
                                host_path=parts[0],
                                read_only="ro" in parts[3],
                                mount_type=("bind" if parts[0].startswith("/") else "unknown"),
                            )
                        )
        except Exception:
            pass

    # Suggested paths to mount (common document locations)
    suggested_paths = [
        "/mnt/documents",
        "/mnt/data",
        "/mnt/files",
        "/mnt/shared",
    ]

    if context_normalized == "userspace_mount":
        target_container = inspected_container or "runtime"
        docker_compose_example = f"""# User Space live mounts: add the volume to the runtime service only.
# (The ragtime container does NOT need the mount for User Space workspaces.)
services:
  {target_container}:
    volumes:
      # Example: expose shared accounting files to User Space sandboxes
      - /path/to/your/documents:/mnt/documents:ro

      # Windows example (WSL path)
      - /mnt/c/Users/YourName/Documents:/mnt/documents:ro

      # Linux/Mac example
      - ~/Documents:/mnt/documents:ro

# Then restart the runtime container:
# docker compose -f docker/docker-compose.dev.yml restart {target_container}"""
    else:
        docker_compose_example = """# Filesystem indexer source: add the volume to the ragtime service.
# (Also add the same mount to the runtime service if any User Space workspaces
# will use this mount source for live bind-mounts.)
services:
  ragtime:
    volumes:
      # Example: Mount your Documents folder
      - /path/to/your/documents:/mnt/documents:ro

      # Windows example (WSL path)
      - /mnt/c/Users/YourName/Documents:/mnt/documents:ro

      # Linux/Mac example
      - ~/Documents:/mnt/documents:ro

# Then restart the container:
# docker compose -f docker/docker-compose.dev.yml restart ragtime"""

    return MountDiscoveryResponse(
        mounts=mounts,
        suggested_paths=suggested_paths,
        docker_compose_example=docker_compose_example,
    )


@router.post("/filesystem/ssh/browse", response_model=BrowseResponse, tags=["Filesystem Indexer"])
async def browse_ssh_filesystem(request: SSHBrowseRequest, _: User = Depends(require_admin)):
    """
    Browse a remote directory path via SSH.
    """
    try:
        config = await _ssh_browse_config(request)
    except ValueError as exc:
        return BrowseResponse(path=request.path, entries=[], error=str(exc))

    if config.shell == "powershell":
        return await _browse_powershell_ssh_filesystem(config, request.path)

    # Use ls -p1a to list files (append / to dirs, one per line, all files)
    # ls -p appends / indicator to directories
    # -1 forces one entry per line
    # -a includes hidden files
    path = request.path
    # Quote the path to handle spaces and special chars
    quoted_path = shlex.quote(path)

    # We list the contents OF the directory, not the directory itself if it is one
    # If path is a file, ls might return it.
    # To ensure we are listing directory content, we assume path is a dir.

    cmd = f"ls -p1a {quoted_path}"

    # Execute SSH command
    try:
        # We need to make sure we don't hang if it prompts for anything (SSHConfig handles timeouts)
        result = await asyncio.to_thread(execute_ssh_command, config, cmd)
    except Exception as e:
        return BrowseResponse(
            path=path,
            entries=[],
            error=str(e),
        )

    if not result.success:
        # Check if it's "No such file or directory" or "Not a directory"
        error_msg = result.stderr or result.stdout or "Failed to list directory"
        return BrowseResponse(
            path=path,
            entries=[],
            error=error_msg,
        )

    entries = []
    # Parse output
    for line in result.stdout.splitlines():
        name = line.strip()
        # Skip current/parent dir markers from -a
        if name in (".", "./", "..", "../"):
            continue

        if not name:
            continue

        is_dir = name.endswith("/")

        # Only show directories
        if not is_dir:
            continue

        clean_name = name.rstrip("/")

        # Construct full path safely
        # We assume unix remote
        if path.endswith("/"):
            full_path = f"{path}{clean_name}"
        else:
            full_path = f"{path}/{clean_name}"

        entries.append(DirectoryEntry(name=clean_name, path=full_path, is_dir=is_dir, size=None))

    # Sort: directories first, then files, ignoring case
    entries.sort(key=lambda x: (not x.is_dir, x.name.lower()))

    return BrowseResponse(path=path, entries=entries)


@router.get("/filesystem/browse", response_model=BrowseResponse, tags=["Filesystem Indexer"])
async def browse_filesystem(path: str = "/mnt", _: User = Depends(require_admin)):
    """
    Browse a directory path in the container.

    Used to explore mounted volumes and select paths for indexing.
    Only allows browsing under /mnt or other mounted paths for security.
    """
    # Security: only allow browsing under /mnt or specific safe prefixes
    allowed_prefixes = ["/mnt", "/data", "/shared"]
    path_obj = Path(path).resolve()

    if not any(str(path_obj).startswith(prefix) for prefix in allowed_prefixes):
        return BrowseResponse(
            path=path,
            entries=[],
            error=f"Access denied. Only paths under {', '.join(allowed_prefixes)} are browsable.",
        )

    def _browse() -> BrowseResponse:
        if not path_obj.exists():
            return BrowseResponse(
                path=path,
                entries=[],
                error=f"Path does not exist: {path}",
            )

        if not path_obj.is_dir():
            return BrowseResponse(
                path=path,
                entries=[],
                error=f"Not a directory: {path}",
            )

        try:
            entries = []
            for entry in sorted(path_obj.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
                try:
                    entries.append(
                        DirectoryEntry(
                            name=entry.name,
                            path=str(entry),
                            is_dir=entry.is_dir(),
                            size=entry.stat().st_size if entry.is_file() else None,
                        )
                    )
                except (PermissionError, OSError):
                    continue

            return BrowseResponse(path=str(path_obj), entries=entries)

        except PermissionError:
            return BrowseResponse(
                path=path,
                entries=[],
                error=f"Permission denied: {path}",
            )
        except Exception as e:
            return BrowseResponse(
                path=path,
                entries=[],
                error=str(e),
            )

    return await asyncio.to_thread(_browse)


# -----------------------------------------------------------------------------
# NFS/SMB Discovery Endpoints (Admin only)
# -----------------------------------------------------------------------------


class NFSExport(BaseModel):
    """NFS export entry."""

    export_path: str
    allowed_hosts: str = ""


class NFSDiscoveryResponse(BaseModel):
    """Response from NFS export discovery."""

    success: bool
    exports: list[NFSExport] = []
    error: str | None = None


class SMBShare(BaseModel):
    """SMB share entry."""

    name: str
    share_type: str = "Disk"
    comment: str = ""


class SMBDiscoveryResponse(BaseModel):
    """Response from SMB share discovery."""

    success: bool
    shares: list[SMBShare] = []
    error: str | None = None


@router.get(
    "/filesystem/nfs/discover",
    response_model=NFSDiscoveryResponse,
    tags=["Filesystem Indexer"],
)
async def discover_nfs_exports(
    host: str,
    _: User = Depends(require_admin),
):
    """
    Discover NFS exports from a remote server.

    Uses showmount to list available exports on the target NFS server.
    """
    if not host:
        return NFSDiscoveryResponse(success=False, error="Host is required")

    try:
        # Use showmount to list exports
        cmd = ["showmount", "-e", host, "--no-headers"]
        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(
                *cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ),
            timeout=10.0,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=10.0)
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            return NFSDiscoveryResponse(success=False, error=f"Connection timeout to {host}")

        if process.returncode != 0:
            error_msg = stderr.decode("utf-8", errors="replace").strip()
            if "command not found" in error_msg.lower():
                return NFSDiscoveryResponse(
                    success=False,
                    error="NFS tools not installed. Install nfs-common package.",
                )
            return NFSDiscoveryResponse(success=False, error=error_msg or "Failed to connect")

        exports = []
        for line in stdout.decode("utf-8").strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split()
            if parts:
                export_path = parts[0]
                allowed_hosts = " ".join(parts[1:]) if len(parts) > 1 else "*"
                exports.append(NFSExport(export_path=export_path, allowed_hosts=allowed_hosts))

        return NFSDiscoveryResponse(success=True, exports=exports)

    except asyncio.TimeoutError:
        return NFSDiscoveryResponse(success=False, error=f"Connection timeout to {host}")
    except Exception as e:
        return NFSDiscoveryResponse(success=False, error=str(e))


@router.get(
    "/filesystem/smb/discover",
    response_model=SMBDiscoveryResponse,
    tags=["Filesystem Indexer"],
)
async def discover_smb_shares(
    host: str,
    user: str = "",
    password: str = "",
    domain: str = "",
    _: User = Depends(require_admin),
):
    """
    Discover SMB/CIFS shares from a remote server using pysmb.
    """
    if not host:
        return SMBDiscoveryResponse(success=False, error="Host is required")

    def _discover_smb() -> SMBDiscoveryResponse:
        try:
            smb_module = importlib.import_module("smb.SMBConnection")  # pyright: ignore[reportMissingImports]
            SMBConnection = getattr(smb_module, "SMBConnection")

            # Resolve hostname to IP
            try:
                server_ip = socket.gethostbyname(host)
            except socket.gaierror:
                return SMBDiscoveryResponse(success=False, error=f"Cannot resolve hostname: {host}")

            # Create SMB connection
            conn = SMBConnection(
                user or "guest",
                password or "",
                "ragtime",  # client machine name
                host,  # server name
                domain=domain or "",
                use_ntlm_v2=True,
                is_direct_tcp=True,
            )

            try:
                connected = conn.connect(server_ip, 445, timeout=10)
                if not connected:
                    return SMBDiscoveryResponse(success=False, error="Failed to connect to SMB server")
            except Exception as e:
                return SMBDiscoveryResponse(success=False, error=f"Connection failed: {e}")

            try:
                share_list = conn.listShares()
                shares = []
                for s in share_list:
                    # Skip system shares (ending with $)
                    if s.name.endswith("$"):
                        continue
                    shares.append(
                        SMBShare(
                            name=s.name,
                            share_type="Disk" if s.type == 0 else "Other",
                            comment=s.comments or "",
                        )
                    )
                return SMBDiscoveryResponse(success=True, shares=shares)
            except Exception as e:
                return SMBDiscoveryResponse(success=False, error=str(e))
            finally:
                conn.close()

        except ImportError:
            return SMBDiscoveryResponse(success=False, error="pysmb not installed")
        except Exception as e:
            return SMBDiscoveryResponse(success=False, error=str(e))

    try:
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, _discover_smb),
            timeout=15.0,
        )
    except asyncio.TimeoutError:
        return SMBDiscoveryResponse(success=False, error=f"Connection timeout to {host}")


@router.get(
    "/filesystem/nfs/browse",
    response_model=BrowseResponse,
    tags=["Filesystem Indexer"],
)
async def browse_nfs_export(
    host: str,
    export_path: str,
    path: str = "",
    _: User = Depends(require_admin),
):
    """
    Browse an NFS export using nfs-ls (userspace, no mount required).
    """
    if not host or not export_path:
        return BrowseResponse(path=path, entries=[], error="Host and export path are required")

    try:
        # Build NFS URL: nfs://host/export/path
        browse_path = path.lstrip("/") if path else ""
        nfs_url = f"nfs://{host}{export_path}"
        if browse_path:
            nfs_url = f"{nfs_url}/{browse_path}"

        # Use userspace nfs-ls (libnfs-utils); -l is not supported, so rely on trailing slash for dirs
        cmd = ["nfs-ls", nfs_url]

        process = await asyncio.wait_for(
            asyncio.create_subprocess_exec(
                *cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ),
            timeout=15.0,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=15.0)
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            return BrowseResponse(path=path, entries=[], error=f"Timeout connecting to {host}")

        if process.returncode != 0:
            error_msg = stderr.decode("utf-8", errors="replace").strip()
            if "command not found" in error_msg.lower():
                return BrowseResponse(
                    path=path,
                    entries=[],
                    error="nfs-ls not installed. Install libnfs-utils package.",
                )
            if "usage:" in error_msg.lower():
                return BrowseResponse(
                    path=path,
                    entries=[],
                    error="Browse failed: nfs-ls usage error (ensure export/path exists)",
                )
            if "mnt3err_acces" in error_msg.lower() or "permission denied" in error_msg.lower():
                return BrowseResponse(
                    path=path,
                    entries=[],
                    error="Access denied to NFS export. Allow this client in the export or adjust permissions.",
                )
            if "no such file" in error_msg.lower():
                return BrowseResponse(
                    path=path,
                    entries=[],
                    error="Export or path not found on NFS server.",
                )
            return BrowseResponse(path=path, entries=[], error=error_msg or "Browse failed")

        entries = []
        for line in stdout.decode("utf-8", errors="replace").split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            name = parts[-1] if parts else line
            if name in (".", ".."):
                continue

            # Detect directory from permission bits (first column like ls -l)
            is_dir = parts[0].startswith("d") if parts and parts[0] else name.endswith("/")
            clean_name = name.rstrip("/")
            entry_path = f"{path}/{clean_name}".lstrip("/") if path else clean_name
            entries.append(
                DirectoryEntry(
                    name=clean_name,
                    path=entry_path,
                    is_dir=is_dir,
                    size=None,
                )
            )

        entries.sort(key=lambda e: (not e.is_dir, e.name.lower()))
        return BrowseResponse(path=path or "/", entries=entries)

    except asyncio.TimeoutError:
        return BrowseResponse(path=path, entries=[], error=f"Timeout connecting to {host}")
    except Exception as e:
        return BrowseResponse(path=path, entries=[], error=str(e))


@router.get(
    "/filesystem/smb/browse",
    response_model=BrowseResponse,
    tags=["Filesystem Indexer"],
)
async def browse_smb_share(
    host: str,
    share: str,
    path: str = "",
    user: str = "",
    password: str = "",
    domain: str = "",
    _: User = Depends(require_admin),
):
    """
    Browse an SMB share using pysmb (userspace, no mount required).
    """
    if not host or not share:
        return BrowseResponse(path=path, entries=[], error="Host and share are required")

    def _browse_smb() -> BrowseResponse:
        try:
            smb_module = importlib.import_module("smb.SMBConnection")  # pyright: ignore[reportMissingImports]
            SMBConnection = getattr(smb_module, "SMBConnection")

            # Resolve hostname to IP for SMB
            try:
                server_ip = socket.gethostbyname(host)
            except socket.gaierror:
                return BrowseResponse(path=path, entries=[], error=f"Cannot resolve hostname: {host}")

            # Create SMB connection
            conn = SMBConnection(
                user or "guest",
                password or "",
                "ragtime",  # client machine name
                host,  # server name
                domain=domain or "",
                use_ntlm_v2=True,
                is_direct_tcp=True,
            )

            try:
                connected = conn.connect(server_ip, 445, timeout=10)
                if not connected:
                    return BrowseResponse(path=path, entries=[], error="Failed to connect to SMB server")
            except Exception as e:
                return BrowseResponse(path=path, entries=[], error=f"Connection failed: {e}")

            try:
                # List directory contents
                browse_path = path.lstrip("/") if path else ""
                file_list = conn.listPath(share, browse_path or "/")

                entries = []
                for f in file_list:
                    if f.filename in (".", ".."):
                        continue
                    entry_path = f"{path}/{f.filename}".lstrip("/") if path else f.filename
                    entries.append(
                        DirectoryEntry(
                            name=f.filename,
                            path=entry_path,
                            is_dir=f.isDirectory,
                            size=f.file_size if not f.isDirectory else None,
                        )
                    )

                # Sort: directories first, then by name
                entries.sort(key=lambda e: (not e.is_dir, e.name.lower()))
                return BrowseResponse(path=path or "/", entries=entries)

            except Exception as e:
                error_msg = str(e)
                if "STATUS_ACCESS_DENIED" in error_msg:
                    return BrowseResponse(path=path, entries=[], error="Access denied - check credentials")
                return BrowseResponse(path=path, entries=[], error=error_msg)
            finally:
                conn.close()

        except ImportError:
            return BrowseResponse(path=path, entries=[], error="pysmb not installed")
        except Exception as e:
            return BrowseResponse(path=path, entries=[], error=str(e))

    try:
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, _browse_smb),
            timeout=15.0,
        )
    except asyncio.TimeoutError:
        return BrowseResponse(path=path, entries=[], error=f"Timeout connecting to {host}")


# -----------------------------------------------------------------------------
# Filesystem Indexer Endpoints (Admin only)
# -----------------------------------------------------------------------------


class FilesystemIndexStatsResponse(BaseModel):
    """Statistics for a filesystem index."""

    index_name: str
    embedding_count: int
    file_count: int
    last_indexed: Optional[str] = None
    chunk_count: Optional[int] = None
    estimated_memory_mb: Optional[float] = None
    pgvector_size_mb: Optional[float] = None
    vector_store_type: Optional[str] = None
    pgvector_count: Optional[int] = None
    faiss_count: Optional[int] = None


@router.post(
    "/tools/{tool_id}/filesystem/analyze",
    response_model=FilesystemAnalysisJobResponse,
    tags=["Filesystem Indexer"],
)
async def start_filesystem_analysis(
    tool_id: str,
    _user: User = Depends(require_admin),
):
    """
    Start filesystem analysis for a tool. Admin only.

    Analyzes the filesystem to estimate index size, suggest exclusions,
    and identify potential issues before indexing. Returns a job ID
    that can be polled for progress and results.
    """
    # Get the tool config
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if tool_config.tool_type != ToolType.FILESYSTEM_INDEXER:
        raise HTTPException(
            status_code=400,
            detail=f"Tool type must be 'filesystem_indexer', got '{tool_config.tool_type.value}'",
        )

    # Parse connection config
    try:
        fs_config = FilesystemConnectionConfig(**tool_config.connection_config)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid filesystem configuration: {str(e)}") from e
    try:
        resolve_ocr_target(await repository.get_settings(), fs_config)
    except OcrTargetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Start analysis
    job = await filesystem_indexer.start_analysis(
        tool_config_id=tool_id,
        config=fs_config,
    )

    return FilesystemAnalysisJobResponse(
        id=job.id,
        tool_config_id=job.tool_config_id,
        status=job.status,
        progress_percent=job.progress_percent,
        files_scanned=job.files_scanned,
        dirs_scanned=job.dirs_scanned,
        total_dirs_to_scan=job.total_dirs_to_scan,
        current_directory=job.current_directory,
        error_message=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
        result=None,
    )


@router.get(
    "/tools/{tool_id}/filesystem/analyze/{job_id}",
    response_model=FilesystemAnalysisJobResponse,
    tags=["Filesystem Indexer"],
)
async def get_filesystem_analysis_status(
    tool_id: str,
    job_id: str,
    _user: User = Depends(require_admin),
):
    """
    Get filesystem analysis job status and results. Admin only.

    Poll this endpoint to track analysis progress. When status is 'completed',
    the result field will contain the full analysis.
    """
    result = await filesystem_indexer.get_analysis_job(job_id)

    if not result:
        raise HTTPException(status_code=404, detail="Analysis job not found")

    job, analysis_result = result

    # Verify tool_id matches
    if job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Analysis job not found for this tool")

    return FilesystemAnalysisJobResponse(
        id=job.id,
        tool_config_id=job.tool_config_id,
        status=job.status,
        progress_percent=job.progress_percent,
        files_scanned=job.files_scanned,
        dirs_scanned=job.dirs_scanned,
        total_dirs_to_scan=job.total_dirs_to_scan,
        current_directory=job.current_directory,
        error_message=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
        result=analysis_result,
    )


@router.post(
    "/tools/{tool_id}/filesystem/index",
    response_model=FilesystemIndexJobResponse,
    tags=["Filesystem Indexer"],
)
async def trigger_filesystem_index(
    tool_id: str,
    request: TriggerFilesystemIndexRequest = Body(default=TriggerFilesystemIndexRequest()),
    _user: User = Depends(require_admin),
    _: None = Query(default=None, include_in_schema=False),
):
    """
    Trigger filesystem indexing for a tool. Admin only.

    Starts a background job to index files from the configured path.
    Uses incremental indexing by default (skips unchanged files).
    """
    logger.info(f"trigger_filesystem_index: full_reindex={request.full_reindex}")

    # Get the tool config
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if tool_config.tool_type != ToolType.FILESYSTEM_INDEXER:
        raise HTTPException(
            status_code=400,
            detail=f"Tool type must be 'filesystem_indexer', got '{tool_config.tool_type.value}'",
        )

    _require_saved_filesystem_tool(tool_config)
    # Parse connection config
    try:
        fs_config = FilesystemConnectionConfig(**tool_config.connection_config)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid filesystem configuration: {str(e)}") from e

    try:
        resolve_ocr_target(await repository.get_settings(), fs_config)
    except OcrTargetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Start indexing
    try:
        job = await filesystem_indexer.trigger_index(
            tool_config_id=tool_id,
            config=fs_config,
            full_reindex=request.full_reindex,
            search_mode=request.search_mode,
            adopt_search_settings=request.adopt_search_settings,
        )
    except (JobIntentError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return FilesystemIndexJobResponse(
        id=job.id,
        tool_config_id=job.tool_config_id,
        status=job.status,
        index_name=job.index_name,
        progress_percent=job.progress_percent,
        total_files=job.total_files,
        processed_files=job.processed_files,
        skipped_files=job.skipped_files,
        total_chunks=job.total_chunks,
        processed_chunks=job.processed_chunks,
        error_message=job.error_message,
        warnings=job.warnings,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


@router.get(
    "/tools/{tool_id}/filesystem/jobs",
    response_model=List[FilesystemIndexJobResponse],
    tags=["Filesystem Indexer"],
)
async def list_filesystem_index_jobs(tool_id: str, _user: User = Depends(require_admin)):
    """List filesystem indexing jobs for a tool. Admin only."""
    jobs = await filesystem_indexer.list_jobs(tool_config_id=tool_id)
    return [
        FilesystemIndexJobResponse(
            id=job.id,
            tool_config_id=job.tool_config_id,
            status=job.status,
            index_name=job.index_name,
            progress_percent=job.progress_percent,
            total_files=job.total_files,
            processed_files=job.processed_files,
            skipped_files=job.skipped_files,
            total_chunks=job.total_chunks,
            processed_chunks=job.processed_chunks,
            error_message=job.error_message,
            warnings=job.warnings,
            files_scanned=job.files_scanned,
            dirs_scanned=job.dirs_scanned,
            current_directory=job.current_directory,
            cancel_requested=job.cancel_requested,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )
        for job in jobs
    ]


@router.post("/tools/{tool_id}/filesystem/jobs/{job_id}/cancel", tags=["Filesystem Indexer"])
async def cancel_filesystem_index_job(tool_id: str, job_id: str, _user: User = Depends(require_admin)):
    """
    Cancel an active filesystem indexing job. Admin only.

    The job will be marked as cancelled and stop processing after the current file.
    """
    # Verify tool exists
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if tool_config.tool_type != ToolType.FILESYSTEM_INDEXER:
        raise HTTPException(
            status_code=400,
            detail=f"Tool type must be 'filesystem_indexer', got '{tool_config.tool_type.value}'",
        )

    # Request cancellation
    cancelled = await filesystem_indexer.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(status_code=400, detail="Job not found or past the cancellation cutoff")

    return {"success": True, "message": "Cancellation requested"}


@router.post(
    "/tools/{tool_id}/filesystem/jobs/{job_id}/retry",
    response_model=FilesystemIndexJobResponse,
    tags=["Filesystem Indexer"],
)
async def retry_filesystem_index_job(tool_id: str, job_id: str, _user: User = Depends(require_admin)):
    """
    Retry a failed or cancelled filesystem job with its original action. Admin only.

    Older or stale jobs need a manual refresh or a deliberate full rebuild.
    External embeddings may incur provider charges.
    """
    # Verify tool exists
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if tool_config.tool_type != ToolType.FILESYSTEM_INDEXER:
        raise HTTPException(
            status_code=400,
            detail=f"Tool type must be 'filesystem_indexer', got '{tool_config.tool_type.value}'",
        )

    _require_saved_filesystem_tool(tool_config)
    original = await filesystem_indexer.get_job(job_id)
    if original is None or original.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")
    if original.status not in ("failed", "cancelled"):
        raise HTTPException(status_code=400, detail="Cannot retry job (not failed/cancelled)")
    try:
        fs_config = FilesystemConnectionConfig(**tool_config.connection_config)
        resolve_ocr_target(await repository.get_settings(), fs_config)
    except (OcrTargetError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Retry the job
    try:
        new_job = await filesystem_indexer.retry_job(job_id)
    except (JobIntentError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not new_job:
        raise HTTPException(
            status_code=400,
            detail="Job not found or not in a retryable state (must be failed or cancelled)",
        )

    return FilesystemIndexJobResponse(
        id=new_job.id,
        tool_config_id=new_job.tool_config_id,
        status=new_job.status,
        index_name=new_job.index_name,
        progress_percent=new_job.progress_percent,
        total_files=new_job.total_files,
        processed_files=new_job.processed_files,
        skipped_files=new_job.skipped_files,
        total_chunks=new_job.total_chunks,
        processed_chunks=new_job.processed_chunks,
        error_message=new_job.error_message,
        warnings=new_job.warnings,
        created_at=new_job.created_at,
        started_at=new_job.started_at,
        completed_at=new_job.completed_at,
    )


@router.get(
    "/tools/{tool_id}/filesystem/stats",
    response_model=FilesystemIndexStatsResponse,
    tags=["Filesystem Indexer"],
)
async def get_filesystem_index_stats(tool_id: str, _user: User = Depends(require_admin)):
    """Get statistics for a filesystem index. Admin only."""
    # Get the tool config
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if tool_config.tool_type != ToolType.FILESYSTEM_INDEXER:
        raise HTTPException(
            status_code=400,
            detail=f"Tool type must be 'filesystem_indexer', got '{tool_config.tool_type.value}'",
        )

    # Parse connection config for index name
    try:
        fs_config = FilesystemConnectionConfig(**tool_config.connection_config)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid filesystem configuration: {str(e)}") from e

    stats = await filesystem_indexer.get_index_stats(fs_config.index_name, fs_config.vector_store_type)
    return FilesystemIndexStatsResponse(
        index_name=stats["index_name"],
        embedding_count=stats["embedding_count"],
        file_count=stats["file_count"],
        last_indexed=(stats["last_indexed"].isoformat() if stats["last_indexed"] else None),
        chunk_count=stats.get("chunk_count"),
        estimated_memory_mb=stats.get("estimated_memory_mb"),
        pgvector_size_mb=stats.get("pgvector_size_mb"),
        vector_store_type=stats.get("vector_store_type"),
        pgvector_count=stats.get("pgvector_count"),
        faiss_count=stats.get("faiss_count"),
    )


@router.delete("/tools/{tool_id}/filesystem/index", tags=["Filesystem Indexer"])
async def delete_filesystem_index(tool_id: str, _user: User = Depends(require_admin)):
    """Delete all embeddings for a filesystem index. Admin only."""
    # Get the tool config
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    if tool_config.tool_type != ToolType.FILESYSTEM_INDEXER:
        raise HTTPException(
            status_code=400,
            detail=f"Tool type must be 'filesystem_indexer', got '{tool_config.tool_type.value}'",
        )

    _require_saved_filesystem_tool(tool_config)
    # Parse connection config for index name
    try:
        fs_config = FilesystemConnectionConfig(**tool_config.connection_config)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid filesystem configuration: {str(e)}") from e

    with _reserve_faiss_folders(fs_config.index_name if fs_config.vector_store_type == VectorStoreType.FAISS else None):
        deleted_count = await filesystem_indexer.delete_index(fs_config.index_name, vector_store_type=fs_config.vector_store_type, tool_config_id=tool_id)
    return {
        "success": True,
        "message": f"Deleted {deleted_count} embeddings from index '{fs_config.index_name}'",
    }


@router.get("/filesystem/pgvector-status", tags=["Filesystem Indexer"])
async def check_pgvector_status(_user: User = Depends(require_admin)):
    """Check if pgvector extension is installed. Admin only."""
    is_available = await filesystem_indexer.ensure_pgvector_extension()
    return {
        "available": is_available,
        "message": ("pgvector extension is installed" if is_available else "pgvector extension not available"),
    }


@router.post("/garbage-collect", tags=["Admin"])
async def run_garbage_collection(_user: User = Depends(require_admin)):
    """
    Manually trigger garbage collection for orphaned embeddings. Admin only.

    Removes embeddings from pgvector tables that no longer have a corresponding
    tool configuration. This can happen when:
    - Tool configs were deleted before the embedding cleanup was added
    - The server crashed during a tool deletion

    This runs automatically at startup, but can also be triggered manually.
    """
    gc_results = await repository.cleanup_orphaned_embeddings(preserve_staging=True)
    gc_total = sum(gc_results.values())
    return {
        "success": True,
        "total_deleted": gc_total,
        "details": gc_results,
        "message": (f"Garbage collected {gc_total} orphaned embedding(s)" if gc_total > 0 else "No orphaned embeddings found"),
    }


# -----------------------------------------------------------------------------
# Ollama Connection Testing
# -----------------------------------------------------------------------------


class OllamaTestRequest(BaseModel):
    """Request to test Ollama connection."""

    protocol: str = Field(default="http", description="Protocol: 'http' or 'https'")
    host: str = Field(default="localhost", description="Ollama server hostname or IP")
    port: int = Field(default=11434, ge=1, le=65535, description="Ollama server port")
    embeddings_only: bool = Field(
        default=False,
        description="If True, only return models capable of generating embeddings",
    )


class OllamaModel(BaseModel):
    """Information about an available Ollama model."""

    name: str
    modified_at: Optional[str] = None
    size: Optional[int] = None
    dimensions: Optional[int] = None
    is_embedding_model: bool = False


class OllamaTestResponse(BaseModel):
    """Response from Ollama connection test."""

    success: bool
    message: str
    models: List[OllamaModel] = []
    base_url: str = ""


@router.post("/ollama/test", response_model=OllamaTestResponse, tags=["Settings"])
async def test_ollama_connection(request: OllamaTestRequest, _user: User = Depends(require_admin)):
    """
    Test connection to an Ollama server and retrieve available models.

    When embeddings_only=True, filters to only return models capable of
    generating embeddings (detected via embedding_length in model metadata).

    Queries Ollama's /api/show endpoint to get accurate dimension info.
    """
    base_url = f"{request.protocol}://{request.host}:{request.port}"

    try:
        ollama_models = await list_models(
            base_url=base_url,
            embeddings_only=request.embeddings_only,
            include_dimensions=True,
        )

        models = [
            OllamaModel(
                name=m.name,
                modified_at=m.modified_at,
                size=m.size,
                dimensions=m.dimensions,
                is_embedding_model=m.is_embedding_model,
            )
            for m in ollama_models
        ]

        filter_msg = " embedding" if request.embeddings_only else ""
        return OllamaTestResponse(
            success=True,
            message=f"Connected successfully. Found {len(models)}{filter_msg} model(s).",
            models=models,
            base_url=base_url,
        )

    except httpx.ConnectError:
        return OllamaTestResponse(
            success=False,
            message=f"Cannot connect to Ollama server at {base_url}. Is Ollama running?",
            base_url=base_url,
        )
    except httpx.TimeoutException:
        return OllamaTestResponse(
            success=False,
            message=f"Connection to {base_url} timed out.",
            base_url=base_url,
        )
    except httpx.HTTPStatusError as e:
        return OllamaTestResponse(
            success=False,
            message=f"HTTP error: {e.response.status_code}",
            base_url=base_url,
        )
    except Exception as e:
        return OllamaTestResponse(success=False, message=f"Connection failed: {str(e)}", base_url=base_url)


# -----------------------------------------------------------------------------
# Ollama Vision Models
# -----------------------------------------------------------------------------


class OllamaVisionModel(BaseModel):
    """Information about an available Ollama vision model."""

    name: str
    modified_at: Optional[str] = None
    size: Optional[int] = None
    family: Optional[str] = None
    parameter_size: Optional[str] = None
    capabilities: Optional[List[str]] = None


class OllamaVisionModelsRequest(BaseModel):
    """Request to list vision-capable Ollama models."""

    protocol: str = Field(default="http", description="Protocol: 'http' or 'https'")
    host: str = Field(default="localhost", description="Ollama server hostname or IP")
    port: int = Field(default=11434, ge=1, le=65535, description="Ollama server port")


class OllamaVisionModelsResponse(BaseModel):
    """Response with available vision models."""

    success: bool
    message: str
    models: List[OllamaVisionModel] = []
    base_url: str = ""


class VisionModelsRequest(BaseModel):
    """Request to list vision-capable models for a provider."""

    provider: str = Field(
        default="ollama",
        description="OCR provider: 'ollama', 'openai', 'omlx', 'lmstudio', or 'llama_cpp'.",
    )
    protocol: Optional[str] = Field(default=None, description="Protocol override")
    host: Optional[str] = Field(default=None, description="Provider host override")
    port: Optional[int] = Field(default=None, ge=1, le=65535)
    base_url: Optional[str] = Field(default=None, description="Provider base URL override")
    api_key: Optional[str] = Field(default=None, description="Provider API key override")
    candidate_models: List[str] = Field(
        default_factory=list,
        description="Optional model IDs retained for compatibility; vision listing uses provider/catalog metadata only.",
    )


class VisionModel(BaseModel):
    """Information about an available vision OCR model."""

    name: str
    provider: str
    modified_at: Optional[str] = None
    size: Optional[int] = None
    family: Optional[str] = None
    parameter_size: Optional[str] = None
    capabilities: Optional[List[str]] = None
    context_limit: Optional[int] = None
    loaded: Optional[bool] = None


class VisionModelsResponse(BaseModel):
    """Response with provider vision models."""

    success: bool
    message: str
    models: List[VisionModel] = []
    provider: str = ""
    base_url: str = ""


def _provider_api_key_from_settings(settings: AppSettings, provider: str) -> str | None:
    return resolve_provider_api_key(settings, provider, "llm")


async def _fetch_subscription_vision_candidates(provider: str, settings: AppSettings, api_key: str | None) -> LLMModelsResponse | None:
    """Fetch subscription provider catalogs before metadata-only vision filtering."""
    if provider == "anthropic":
        return await _fetch_anthropic_models(str(api_key or "").strip())
    if provider == "claude_code":
        return await _fetch_claude_code_models()
    if provider == "openai_codex":
        return await _fetch_openai_codex_models(settings)
    return None


async def _catalog_image_model_ids(provider: str, models: list[Any]) -> set[str]:
    """Return authenticated catalog model IDs explicitly or reliably known to accept images."""
    image_capabilities = {"image", "images", "image_input", "vision"}
    no_image_capabilities = {"no_image", "no_image_input", "text_only"}
    available_image_model_ids: set[str] = set()
    for model in models:
        model_id = str(getattr(model, "id", "") or "").strip()
        if not model_id:
            continue
        capabilities = {str(capability).strip().lower() for capability in getattr(model, "capabilities", None) or []}
        if provider == "openai_codex":
            if "image" in capabilities:
                available_image_model_ids.add(model_id)
            continue
        if capabilities & no_image_capabilities:
            continue
        if capabilities & image_capabilities or await supports_image_input(model_id):
            available_image_model_ids.add(model_id)
            continue
        # Anthropic's authenticated model catalog does not consistently expose
        # modality flags. Its listed current Claude models support image input.
        if provider in {"anthropic", "claude_code"}:
            available_image_model_ids.add(model_id)
    return available_image_model_ids


def _vision_models_from_infos(provider: str, infos: list[Any]) -> list[VisionModel]:
    return [
        VisionModel(
            name=info.name,
            provider=getattr(info, "provider", provider),
            modified_at=getattr(info, "modified_at", None),
            size=getattr(info, "size", None),
            family=getattr(info, "family", None),
            parameter_size=getattr(info, "parameter_size", None),
            capabilities=getattr(info, "capabilities", None),
            context_limit=getattr(info, "context_limit", None),
            loaded=getattr(info, "loaded", None),
        )
        for info in infos
    ]


@router.post(
    "/vision-models",
    response_model=VisionModelsResponse,
    tags=["Settings"],
)
async def get_provider_vision_models(request: VisionModelsRequest, _user: User = Depends(require_admin)):
    """List vision-capable OCR models using provider or catalog metadata."""
    app_settings = await repository.get_settings()
    provider = normalize_provider_name(request.provider)
    provider_info = get_provider(provider)
    if provider_info is None or not provider_info.supports_vision_ocr:
        return VisionModelsResponse(
            success=False,
            message=f"Provider '{request.provider}' does not support vision OCR.",
            provider=provider,
        )

    base_url = (request.base_url or "").strip()
    parsed_base_url = urlsplit(base_url) if base_url else None
    if parsed_base_url and (parsed_base_url.username or parsed_base_url.password or parsed_base_url.query or parsed_base_url.fragment):
        return VisionModelsResponse(
            success=False,
            message="OCR endpoint must not contain credentials, query parameters, or fragments",
            provider=provider,
        )
    has_endpoint_override = bool(base_url or request.protocol or request.host or request.port)
    if not base_url and request.protocol and request.host and request.port:
        base_url = f"{request.protocol}://{request.host}:{request.port}"
    if not base_url:
        try:
            base_url = resolve_ocr_base_url(app_settings, provider) or ""
        except OcrTargetError as exc:
            return VisionModelsResponse(success=False, message=str(exc), provider=provider)

    api_key = str(request.api_key or "").strip() or (None if has_endpoint_override else _provider_api_key_from_settings(app_settings, provider))
    candidate_models = list(request.candidate_models)
    available_image_model_ids: set[str] | None = None

    try:
        catalog = await _fetch_subscription_vision_candidates(provider, app_settings, api_key)
        if catalog is not None:
            if not catalog.success:
                return VisionModelsResponse(success=False, message=catalog.message, provider=provider, base_url=base_url)
            candidate_models = []
            available_image_model_ids = await _catalog_image_model_ids(provider, catalog.models)
        infos = await list_provider_vision_models(
            provider,
            base_url=base_url,
            api_key=api_key,
            candidate_models=candidate_models,
            available_image_model_ids=available_image_model_ids,
        )
        models = _vision_models_from_infos(provider, infos)
        return VisionModelsResponse(
            success=True,
            message=f"Found {len(models)} vision-capable model(s).",
            models=models,
            provider=provider,
            base_url=base_url,
        )
    except httpx.ConnectError:
        return VisionModelsResponse(
            success=False,
            message=f"Cannot connect to {provider} at {base_url}.",
            provider=provider,
            base_url=base_url,
        )
    except httpx.TimeoutException:
        return VisionModelsResponse(
            success=False,
            message=f"Connection to {base_url} timed out.",
            provider=provider,
            base_url=base_url,
        )
    except httpx.HTTPStatusError as e:
        if provider == "openai" and e.response.status_code == 401:
            message = "Invalid OpenAI API key. Please check your OpenAI API key."
        else:
            message = f"{provider} model metadata request failed: HTTP {e.response.status_code}."
        return VisionModelsResponse(
            success=False,
            message=message,
            provider=provider,
            base_url=base_url,
        )
    except Exception as e:
        return VisionModelsResponse(
            success=False,
            message=f"Failed to list vision models: {str(e)}",
            provider=provider,
            base_url=base_url,
        )


@router.post(
    "/ollama/vision-models",
    response_model=OllamaVisionModelsResponse,
    tags=["Settings"],
)
async def get_ollama_vision_models(request: OllamaVisionModelsRequest, _user: User = Depends(require_admin)):
    """
    List vision-capable models from an Ollama server.

    Queries Ollama's /api/show endpoint for each model and returns those
    with "vision" in their capabilities array.
    """
    base_url = f"{request.protocol}://{request.host}:{request.port}"

    try:
        vision_models = await list_vision_models(base_url=base_url)

        models = [
            OllamaVisionModel(
                name=m.name,
                modified_at=m.modified_at,
                size=m.size,
                family=m.family,
                parameter_size=m.parameter_size,
                capabilities=m.capabilities,
            )
            for m in vision_models
        ]

        return OllamaVisionModelsResponse(
            success=True,
            message=f"Found {len(models)} vision-capable model(s).",
            models=models,
            base_url=base_url,
        )

    except httpx.ConnectError:
        return OllamaVisionModelsResponse(
            success=False,
            message=f"Cannot connect to Ollama server at {base_url}. Is Ollama running?",
            base_url=base_url,
        )
    except httpx.TimeoutException:
        return OllamaVisionModelsResponse(
            success=False,
            message=f"Connection to {base_url} timed out.",
            base_url=base_url,
        )
    except Exception as e:
        return OllamaVisionModelsResponse(
            success=False,
            message=f"Failed to list vision models: {str(e)}",
            base_url=base_url,
        )


# -----------------------------------------------------------------------------
# Embedding Model Fetching
# -----------------------------------------------------------------------------


class EmbeddingModelsRequest(BaseModel):
    """Request to fetch available embedding models from a provider."""

    provider: str = Field(
        ...,
        description="Embedding provider: 'openai', 'openai_codex', 'openrouter', 'llama_cpp', 'lmstudio', or 'omlx'",
    )
    api_key: str = Field(default="", description="API key for the provider")
    base_url: str = Field(default="", description="Base URL for local providers")
    model: str = Field(default="", description="Optional selected model to probe")


class EmbeddingModel(BaseModel):
    """Information about an available embedding model."""

    id: str
    name: str
    dimensions: Optional[int] = None
    context_limit: Optional[int] = None
    loaded: Optional[bool] = None
    loaded_instances: Optional[List[dict[str, Any]]] = None
    state: Optional[str] = None
    architecture: Optional[str] = None
    quantization: Optional[str] = None
    format: Optional[str] = None


class EmbeddingModelsResponse(BaseModel):
    """Response from embedding models fetch."""

    success: bool
    message: str
    models: List[EmbeddingModel] = []
    default_model: Optional[str] = None


# OpenAI embedding models - prioritized list (metadata from models.dev)
# These are the recommended models for most use cases
OPENAI_DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


@router.post("/embedding/models", response_model=EmbeddingModelsResponse, tags=["Settings"])
async def fetch_embedding_models(request: EmbeddingModelsRequest, _user: User = Depends(require_admin)):
    """
    Fetch available embedding models from a provider given a valid API key.

    Uses models.dev metadata to identify embedding-capable models.
    Supports OpenAI and local llama.cpp embedding servers.
    """
    normalized_provider = normalize_provider_name(request.provider)
    if normalized_provider == "openai":
        return await _fetch_openai_embedding_models(request.api_key)

    if normalized_provider == "openai_codex":
        settings = await repository.get_settings()
        return await _fetch_openai_codex_embedding_models(settings)

    if normalized_provider == "openrouter":
        settings = await repository.get_settings()
        api_key = str(request.api_key or resolve_provider_api_key(settings, normalized_provider, "embedding") or "").strip()
        return await _fetch_openrouter_embedding_models(api_key)

    if normalized_provider == "openai_compatible":
        settings = await repository.get_settings()
        try:
            requested_url = normalize_base_url(request.base_url or settings.openai_compatible_base_url)
            saved_url = normalize_base_url(settings.openai_compatible_base_url) if settings.openai_compatible_base_url else ""
        except (CompatibleProviderError, ValueError) as exc:
            return EmbeddingModelsResponse(success=False, message=str(exc))
        api_key = (
            request.api_key
            if "api_key" in request.model_fields_set
            else (settings.openai_compatible_api_key if requested_url and requested_url == saved_url else "")
        )
        try:
            discovered = await list_compatible_embedding_models(requested_url, api_key=api_key, selected_model=request.model)
        except CompatibleProviderError as exc:
            return EmbeddingModelsResponse(success=False, message=str(exc))
        models = [_to_embedding_model(model) for model in discovered]
        return EmbeddingModelsResponse(
            success=True,
            message=f"Found {len(models)} OpenAI-compatible embedding model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )

    if normalized_provider in {"llama_cpp", "lmstudio", "omlx"}:
        settings = await repository.get_settings()
        base_url = resolve_provider_base_url(
            settings,
            normalized_provider,
            "embedding",
            override=request.base_url,
        )
        return await _fetch_local_embedding_models(
            normalized_provider,
            base_url,
            selected_model=request.model,
            api_key=(
                str(request.api_key or settings.lmstudio_api_key or "") or None
                if normalized_provider == "lmstudio"
                else (str(request.api_key or settings.omlx_api_key or "") or None if normalized_provider == "omlx" else None)
            ),
        )

    return EmbeddingModelsResponse(
        success=False,
        message=f"Unknown or unsupported embedding provider: {request.provider}. Supported: {', '.join(EMBEDDING_PROVIDER_NAMES)}",
    )


def _to_embedding_model(model: Any) -> EmbeddingModel:
    """Map provider-specific model metadata to the shared API model shape."""
    return EmbeddingModel(
        id=model.id,
        name=model.name,
        dimensions=getattr(model, "dimensions", None),
        context_limit=getattr(model, "context_limit", None),
        loaded=getattr(model, "loaded", None),
        loaded_instances=getattr(model, "loaded_instances", None),
        state=getattr(model, "state", None),
        architecture=getattr(model, "architecture", None),
        quantization=getattr(model, "quantization", None),
        format=getattr(model, "format", None),
    )


async def _fetch_local_embedding_models(
    provider: str,
    base_url: str,
    *,
    selected_model: str = "",
    api_key: str | None = None,
) -> EmbeddingModelsResponse:
    """Fetch embedding models from local OpenAI-compatible providers."""
    normalized_provider = normalize_provider_name(provider)
    provider_info = get_provider(normalized_provider)
    label = provider_info.label if provider_info else provider
    try:
        discovered: list[Any]
        if normalized_provider == "llama_cpp":
            normalized_base_url = llama_cpp.normalize_base_url(
                base_url,
                llama_cpp.DEFAULT_EMBEDDING_BASE_URL,
            )
            discovered = cast(
                list[Any],
                await llama_cpp.list_embedding_models(
                    normalized_base_url,
                    selected_model=selected_model,
                ),
            )
        elif normalized_provider == "lmstudio":
            normalized_base_url = lmstudio.normalize_base_url(
                base_url,
                lmstudio.DEFAULT_BASE_URL,
            )
            discovered = cast(
                list[Any],
                await lmstudio.list_embedding_models(
                    normalized_base_url,
                    selected_model=selected_model,
                    api_key=api_key,
                ),
            )
        elif normalized_provider == "omlx":
            normalized_base_url = omlx.normalize_base_url(
                base_url,
                omlx.DEFAULT_BASE_URL,
            )
            discovered = cast(
                list[Any],
                await omlx.list_embedding_models(
                    normalized_base_url,
                    selected_model=selected_model,
                    api_key=api_key,
                ),
            )
        else:
            return EmbeddingModelsResponse(
                success=False,
                message=f"Unsupported local embedding provider: {provider}",
            )

        models = [_to_embedding_model(model) for model in discovered]
        return EmbeddingModelsResponse(
            success=True,
            message=f"Found {len(models)} {label} embedding model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )
    except Exception as e:
        return EmbeddingModelsResponse(
            success=False,
            message=f"Failed to fetch {label} embedding models: {str(e)}",
        )


async def _fetch_lmstudio_embedding_models(
    base_url: str,
    *,
    selected_model: str = "",
) -> EmbeddingModelsResponse:
    """Fetch embedding models from LM Studio native metadata."""
    return await _fetch_local_embedding_models("lmstudio", base_url, selected_model=selected_model)


async def _fetch_llama_cpp_embedding_models(
    base_url: str,
    *,
    selected_model: str = "",
) -> EmbeddingModelsResponse:
    """Fetch/probe embedding models from a llama.cpp server."""
    return await _fetch_local_embedding_models("llama_cpp", base_url, selected_model=selected_model)


async def _fetch_openai_embedding_models(api_key: str) -> EmbeddingModelsResponse:
    """
    Fetch available embedding models from OpenAI API.

    Uses models.dev metadata to identify which models are
    embedding models and to get metadata like output dimensions.
    """
    try:
        # Get embedding model metadata from models.dev (cached)
        models_dev_embedding_models = await get_embedding_models()

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            response.raise_for_status()

            data = response.json()
            models = []

            # Filter for embedding models using models.dev data
            for model in data.get("data", []):
                model_id = model.get("id", "")

                # Check if models.dev knows this is an embedding model
                model_info = models_dev_embedding_models.get(model_id)
                if model_info and model_info.provider == "openai":
                    models.append(
                        EmbeddingModel(
                            id=model_id,
                            name=model_id,
                            dimensions=model_info.output_vector_size,
                        )
                    )
                # Fallback: also include models with "embedding" in the name
                # (covers new models not yet in models.dev)
                elif "embedding" in model_id.lower() and model_id not in [m.id for m in models]:
                    models.append(EmbeddingModel(id=model_id, name=model_id, dimensions=None))

            # Sort: priority models first, then alphabetically
            def sort_key(m: EmbeddingModel) -> tuple:
                try:
                    priority_idx = OPENAI_EMBEDDING_PRIORITY.index(m.id)
                except ValueError:
                    priority_idx = 999
                return (priority_idx, m.id)

            models.sort(key=sort_key)

            return EmbeddingModelsResponse(
                success=True,
                message=f"Found {len(models)} embedding model(s) (validated against models.dev metadata).",
                models=models,
                default_model=(
                    OPENAI_DEFAULT_EMBEDDING_MODEL if any(m.id == OPENAI_DEFAULT_EMBEDDING_MODEL for m in models) else (models[0].id if models else None)
                ),
            )

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 401:
            return EmbeddingModelsResponse(
                success=False,
                message="Invalid API key. Please check your OpenAI API key.",
            )
        return EmbeddingModelsResponse(success=False, message=f"OpenAI API error: {e.response.status_code}")
    except httpx.TimeoutException:
        return EmbeddingModelsResponse(success=False, message="Request to OpenAI timed out.")
    except Exception as e:
        return EmbeddingModelsResponse(success=False, message=f"Failed to fetch OpenAI embedding models: {str(e)}")


async def _fetch_openai_codex_embedding_models(settings: Any) -> EmbeddingModelsResponse:
    """Fetch Codex-backed embedding models through the capability-probed endpoint."""
    token = await ensure_openai_codex_token_fresh(settings=settings, repository=repository)
    if not token:
        return EmbeddingModelsResponse(success=False, message="OpenAI Codex is not authenticated.")

    account_id = str(getattr(settings, "openai_codex_account_id", "") or "").strip()
    headers = {"Authorization": f"Bearer {token}"}
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id

    candidates = [
        EmbeddingModel(id="text-embedding-3-small", name="text-embedding-3-small", dimensions=1536),
        EmbeddingModel(id="text-embedding-3-large", name="text-embedding-3-large", dimensions=3072),
    ]
    models: list[EmbeddingModel] = []
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            for candidate in candidates:
                response = await client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers=headers,
                    json={"model": candidate.id, "input": "test"},
                )
                if response.status_code == 200:
                    models.append(candidate)

        return EmbeddingModelsResponse(
            success=True,
            message=f"Found {len(models)} OpenAI Codex embedding model(s).",
            models=models,
            default_model=OPENAI_DEFAULT_EMBEDDING_MODEL if any(m.id == OPENAI_DEFAULT_EMBEDDING_MODEL for m in models) else None,
        )
    except httpx.TimeoutException:
        return EmbeddingModelsResponse(success=False, message="Request to OpenAI Codex embeddings timed out.")
    except Exception as e:
        return EmbeddingModelsResponse(success=False, message=f"Failed to fetch OpenAI Codex embedding models: {str(e)}")


async def _fetch_openrouter_embedding_models(api_key: str) -> EmbeddingModelsResponse:
    """Fetch OpenRouter embedding models using explicit catalog capabilities."""
    if not api_key:
        return EmbeddingModelsResponse(success=False, message="OpenRouter is not configured")

    try:
        rows = await openrouter.list_embedding_models(api_key, timeout=15.0)
        models_dev_embedding_models = await get_embedding_models()
        models: list[EmbeddingModel] = []
        for row in rows:
            if not openrouter.supports_embeddings(row):
                continue

            model_id = openrouter.model_id(row)
            if not model_id:
                continue

            model_info = models_dev_embedding_models.get(model_id)
            if model_info is None and "/" in model_id:
                _provider, _separator, short_id = model_id.partition("/")
                model_info = models_dev_embedding_models.get(short_id)

            dimensions = openrouter.embedding_dimensions(row)
            context_limit = openrouter.context_limit(row)
            if model_info is not None:
                dimensions = dimensions or model_info.output_vector_size
                context_limit = context_limit or model_info.max_input_tokens

            models.append(
                EmbeddingModel(
                    id=model_id,
                    name=openrouter.model_name(row),
                    dimensions=dimensions,
                    context_limit=context_limit,
                )
            )

        models.sort(key=lambda model: (model.name.lower(), model.id.lower()))
        return EmbeddingModelsResponse(
            success=True,
            message=f"Found {len(models)} OpenRouter embedding model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 401:
            return EmbeddingModelsResponse(
                success=False,
                message="Invalid API key. Please check your OpenRouter API key.",
            )
        return EmbeddingModelsResponse(success=False, message=f"OpenRouter API error: {e.response.status_code}")
    except httpx.TimeoutException:
        return EmbeddingModelsResponse(success=False, message="Request to OpenRouter timed out.")
    except Exception as e:
        return EmbeddingModelsResponse(success=False, message=f"Failed to fetch OpenRouter embedding models: {str(e)}")


# -----------------------------------------------------------------------------
# LLM Provider Model Fetching
# -----------------------------------------------------------------------------


class LLMModelsRequest(BaseModel):
    """Request to fetch available models from an LLM provider."""

    provider: str = Field(
        ...,
        description="LLM provider identifier, including 'openai_compatible' for a configurable Chat Completions API.",
    )
    api_key: str = Field(default="", description="API key/token for the provider")
    auth_mode: Optional[str] = Field(
        default=None,
        description="Auth mode for github_copilot: 'oauth' (Copilot token) or 'pat' (GitHub PAT).",
    )
    include_directory_models: bool = Field(
        default=False,
        description="Include models from models.dev directory to show known Copilot models.",
    )
    include_anthropic_models: bool = Field(
        default=False,
        description="Include Anthropic/Claude models from directory results.",
    )
    include_google_models: bool = Field(
        default=False,
        description="Include Google/Gemini models from directory results.",
    )
    base_url: str = Field(default="", description="Provider base URL; for OpenAI-compatible services include the complete API path prefix.")
    provider_name: Optional[str] = Field(default=None, max_length=80, description="Optional display name for the OpenAI-compatible provider preview")
    catalog_provider: str = Field(default="", description="Optional exact models.dev catalog provider for OpenAI-compatible preview")
    model_limits: Optional[dict[str, Any]] = Field(default=None, description="Optional per-model limits for OpenAI-compatible preview")

    @field_validator("provider_name", mode="before")
    @classmethod
    def normalize_provider_name(cls, value: str | None) -> str | None:
        return str(value or "").strip() if value is not None else None


class LLMModel(BaseModel):
    """Information about an available LLM model."""

    id: str
    name: str
    created: Optional[int] = None
    group: Optional[str] = None
    model_provider: Optional[str] = None
    model_provider_label: Optional[str] = None
    model_family: Optional[str] = None
    display_name: Optional[str] = None
    selector_label: Optional[str] = None
    host_provider_label: Optional[str] = None
    model_variant: Optional[str] = None
    freshness_rank: Optional[int] = None
    is_latest: bool = False
    max_output_tokens: Optional[int] = None
    context_limit: Optional[int] = None
    context_limit_source: Optional[str] = None
    output_limit_source: Optional[str] = None
    tool_call_supported: Optional[bool] = None
    capabilities: Optional[List[str]] = None
    supported_endpoints: Optional[List[str]] = None
    reasoning_supported: Optional[bool] = None
    thinking_budget_supported: Optional[bool] = None
    effort_levels: Optional[List[str]] = None
    loaded: Optional[bool] = None
    loaded_instances: Optional[List[dict[str, Any]]] = None
    state: Optional[str] = None
    architecture: Optional[str] = None
    quantization: Optional[str] = None
    format: Optional[str] = None


class LLMModelsResponse(BaseModel):
    """Response from LLM models fetch."""

    success: bool
    message: str
    models: List[LLMModel] = []
    default_model: Optional[str] = None


class AvailableModel(BaseModel):
    """A model available for chat."""

    id: str
    name: str
    provider: str  # 'openai' or 'anthropic'
    context_limit: Optional[int] = 8192  # Max context window tokens
    max_output_tokens: Optional[int] = None  # Max output tokens for this model
    context_limit_source: Optional[str] = None
    output_limit_source: Optional[str] = None
    tool_call_supported: Optional[bool] = None
    group: Optional[str] = None  # Model group for UI organization
    model_provider: Optional[str] = None  # Model publisher/provider key
    model_provider_label: Optional[str] = None  # Human label for model publisher/provider
    model_family: Optional[str] = None  # Model family for hierarchical UI organization
    display_name: Optional[str] = None  # Provider/family-stripped display label
    selector_label: Optional[str] = None  # Full backend-composed selector label
    host_provider_label: Optional[str] = None  # Human label for the serving host/provider
    model_variant: Optional[str] = None  # Compact variant label for selector grouping
    freshness_rank: Optional[int] = None  # Comparable release/freshness rank
    is_latest: bool = False  # Whether this is the latest version in its group
    created: Optional[int] = None
    capabilities: Optional[List[str]] = None
    supported_endpoints: Optional[List[str]] = None
    reasoning_supported: Optional[bool] = None
    thinking_budget_supported: Optional[bool] = None
    effort_levels: Optional[List[str]] = None
    loaded: Optional[bool] = None
    loaded_instances: Optional[List[dict[str, Any]]] = None
    state: Optional[str] = None
    architecture: Optional[str] = None
    quantization: Optional[str] = None
    format: Optional[str] = None


class ProviderModelState(BaseModel):
    """Readiness details for a specific model provider."""

    provider: str
    configured: bool = False
    connected: bool = False
    loading: bool = False
    available: bool = False
    error: Optional[str] = None


class AvailableModelsResponse(BaseModel):
    """Response with all available models from configured providers."""

    models: List[AvailableModel] = []
    default_model: Optional[str] = None
    automatic_default_model: Optional[str] = None
    current_model: Optional[str] = None  # Currently selected model in settings
    discovered_model_identifiers: List[str] = []  # Unfiltered provider-scoped identifiers from live discovery
    allowed_models: List[str] = []  # List of allowed model IDs (for settings UI)
    allowed_openapi_models: List[str] = []  # Separately curated OpenAPI model list
    models_loading: bool = False
    copilot_refresh_in_progress: bool = False
    provider_states: List[ProviderModelState] = []


# Sensible default models for each provider
OPENAI_DEFAULT_MODEL = ""
ANTHROPIC_DEFAULT_MODEL = ""


def _providers_equivalent(selected: str, actual: str) -> bool:
    """Check provider equivalence, treating github_models/github_copilot as aliases.

    Also treats openai as equivalent to github_copilot/github_models because
    GitHub Copilot proxies OpenAI models, so a model registered in
    allowedChatModels as 'openai::gpt-5.x-codex' should still match when the
    model is served by the github_copilot provider.
    """
    return providers_equivalent(selected, actual)


def _providers_same(selected: str, actual: str) -> bool:
    """Check whether providers are the same after canonical alias normalization."""
    return providers_same(selected, actual)


def _normalize_provider_alias(provider: Optional[str]) -> str:
    return normalize_provider_name(provider)


def _model_publisher_key(model_id: str) -> Optional[str]:
    raw = str(model_id or "").strip().lstrip("~")
    if "/" not in raw:
        return None
    publisher, _, _short_id = raw.partition("/")
    normalized = publisher.strip().lower().replace("-", "_")
    return normalized or None


def _enrich_model_metadata(
    model: LLMModel | AvailableModel,
    provider: str,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Attach provider/family/display metadata used by selectors."""
    provider_label = resolve_model_provider_label(
        model.id,
        model.name,
        provider=provider,
        metadata=metadata,
    )
    family_label = resolve_model_family_label(
        model.id,
        model.name,
        provider=provider,
        metadata=metadata,
    )

    if not provider_label and provider in LOCAL_LLM_PROVIDER_NAMES and family_label:
        provider_label = family_label

    if provider_label:
        model.model_provider_label = provider_label
    if not model.model_provider:
        model.model_provider = _model_publisher_key(model.id) or (provider_label.lower().replace(" ", "_") if provider_label else None)
    if family_label:
        model.model_family = family_label
        model.group = family_label
    elif model.group:
        model.model_family = model.group

    model.freshness_rank = get_model_freshness_rank(
        model.id,
        model.created,
        name=model.name,
        metadata=metadata,
    )
    model.display_name = format_model_display_label(
        model.name,
        model_id=model.id,
        provider_label=model.model_provider_label,
        family_label=model.model_family or model.group,
    )
    model.model_variant = clean_model_variant_label(
        model.name,
        model_id=model.id,
        provider_label=model.model_provider_label,
        family_label=model.model_family or model.group,
    )
    _set_model_selector_labels(model, provider)


def _set_model_selector_labels(
    model: LLMModel | AvailableModel,
    provider: str,
) -> None:
    """Attach backend-composed labels consumed directly by model selectors."""
    model.host_provider_label = get_provider_label(provider)
    model.selector_label = compose_model_display_label(
        model_id=model.id,
        provider_label=model.model_provider_label,
        family_label=model.model_family or model.group,
        display_name=model.display_name,
        fallback_name=model.name,
    )


def _openai_compatible_provider_label(provider_name: str | None) -> str:
    """Return the display-only host label for generic OpenAI-compatible rows."""
    return str(provider_name or "").strip() or "OpenAI-compatible"


def _set_openai_compatible_selector_labels(
    model: LLMModel | AvailableModel,
    provider_name: str | None,
) -> None:
    """Label generic rows without deriving a model maker or changing their ID."""
    host_label = _openai_compatible_provider_label(provider_name)
    model.group = model.group or host_label
    model.host_provider_label = host_label
    model.selector_label = f"{model.display_name or model.name or model.id} ({host_label})"


async def _is_model_discovery_loading() -> bool:
    """Return whether any provider model-discovery task is currently in flight."""
    async with _model_discovery_lock:
        return any(not task.done() for task in _model_discovery_inflight.values())


def _parse_model_identifier(value: str) -> tuple[Optional[str], str]:
    """Parse model identifier into (provider, model_id), supporting provider::model format."""
    raw = (value or "").strip()
    if not raw:
        return None, ""
    if "::" in raw:
        provider, _, model_id = raw.partition("::")
        provider = normalize_provider_name(provider)
        model_id = model_id.strip()
        if provider in LLM_PROVIDER_NAMES and model_id:
            return provider, model_id
    return None, raw


def _normalize_conversation_model_provider(provider: Optional[str]) -> str:
    """Normalize and validate provider input for persisted conversation models."""
    normalized_provider = normalize_provider_name(provider)
    if normalized_provider and normalized_provider not in LLM_PROVIDER_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"provider must be one of: {', '.join(LLM_PROVIDER_NAMES)}",
        )
    return normalized_provider


def _build_scoped_model_identifier(model: AvailableModel) -> str:
    """Build provider-scoped model identifier for durable persistence."""
    return f"{model.provider}::{model.id}"


def _build_discovered_model_identifiers(models: List[AvailableModel]) -> List[str]:
    """Build de-duplicated provider-scoped identifiers from discovered models."""
    return list(dict.fromkeys(_build_scoped_model_identifier(model) for model in models))


def _split_scoped_model_identifier(identifier: str) -> tuple[Optional[str], str]:
    """Split provider-scoped identifiers while tolerating legacy bare model IDs."""
    raw = str(identifier or "").strip()
    if not raw:
        return None, ""
    if "::" not in raw:
        return None, raw
    provider, _, model_id = raw.partition("::")
    provider = normalize_provider_name(provider)
    model_id = model_id.strip()
    if not provider or not model_id:
        return None, raw
    return provider, model_id


def _prune_stale_allowed_models(
    allowed_models: List[str],
    discovered_model_identifiers: List[str],
    refreshed_providers: set[str],
) -> tuple[List[str], List[str]]:
    """Drop provider-scoped allowlist entries removed from successfully refreshed providers."""
    discovered_by_provider: dict[str, list[set[str]]] = defaultdict(list)
    for identifier in discovered_model_identifiers:
        provider, model_id = _split_scoped_model_identifier(identifier)
        if provider and model_id:
            discovered_by_provider[provider].append({variant.casefold() for variant in _model_id_variants(model_id)})

    reconciled: List[str] = []
    removed: List[str] = []
    seen: set[str] = set()

    for value in allowed_models:
        candidate = str(value or "").strip()
        if not candidate:
            continue
        folded = candidate.casefold()
        if folded in seen:
            continue
        seen.add(folded)

        provider, model_id = _split_scoped_model_identifier(candidate)
        if provider and provider in refreshed_providers:
            candidate_variants = {variant.casefold() for variant in _model_id_variants(model_id)}
            if not any(candidate_variants.intersection(discovered_variants) for discovered_variants in discovered_by_provider.get(provider, [])):
                removed.append(candidate)
                continue

        reconciled.append(candidate)

    return reconciled, removed


async def _reconcile_allowed_models_with_discovery(
    app_settings: AppSettings,
    *,
    settings_attr: str,
    update_key: str,
    label: str,
    discovered_model_identifiers: List[str],
    refreshed_providers: set[str],
) -> List[str]:
    """Persist allowlist cleanup after a successful provider refresh pass."""
    allowed_models = [str(value).strip() for value in (getattr(app_settings, settings_attr, None) or []) if str(value).strip()]
    if not allowed_models or not refreshed_providers:
        return allowed_models

    reconciled, removed = _prune_stale_allowed_models(
        allowed_models,
        discovered_model_identifiers,
        refreshed_providers,
    )
    if not removed:
        return allowed_models

    try:
        updated_settings = await repository.update_settings({update_key: reconciled})
        setattr(app_settings, settings_attr, reconciled)
        app_settings.updated_at = updated_settings.updated_at
        invalidate_settings_cache()
        logger.info(
            "Pruned %d stale %s model allowlist entr%s: %s",
            len(removed),
            label,
            "y" if len(removed) == 1 else "ies",
            removed,
        )
        return reconciled
    except Exception as exc:
        logger.warning("Failed to persist stale allowlist cleanup: %s", exc)
        return allowed_models


def _model_id_variants(model_id: str) -> set[str]:
    """Return comparable model ID variants for publisher-prefixed IDs."""
    raw = str(model_id or "").strip().lstrip("/")
    if not raw:
        return set()
    variants = {raw}
    if "/" in raw:
        variants.add(raw.split("/", 1)[1])
    return variants


def _find_available_model_for_identifier(models: List[AvailableModel], identifier: Optional[str]) -> Optional[AvailableModel]:
    """Find a model from available models by bare or provider-scoped identifier."""
    provider, model_id = _parse_model_identifier(identifier or "")
    if not model_id:
        return None

    if provider:
        for model in models:
            if model.id == model_id and _providers_same(provider, model.provider):
                return model
        return None

    for model in models:
        if model.id == model_id:
            return model
    return None


def _apply_allowed_model_filter(models: List[AvailableModel], allowed_models: List[str]) -> List[AvailableModel]:
    """Filter by allowlist unless stale entries would hide every discovered model."""
    allowed = [str(value).strip() for value in (allowed_models or []) if str(value).strip()]
    if not allowed or not models:
        return models

    filtered = [model for model in models if _identifier_in_allowed_models(_build_scoped_model_identifier(model), allowed)]
    if filtered:
        return filtered

    logger.warning(
        "Ignoring stale chat model allowlist because it excludes all %d discovered model(s): %s",
        len(models),
        allowed,
    )
    return models


async def _resolve_available_default_conversation_model(settings: AppSettings) -> Optional[str]:
    """Resolve a provider-scoped fallback model from the live available-model catalog."""
    response = await _build_available_models_response(settings)
    if not response.models:
        return None

    for candidate in (response.default_model, response.automatic_default_model, response.current_model):
        match = _find_available_model_for_identifier(response.models, candidate)
        if match:
            return _build_scoped_model_identifier(match)

    return _build_scoped_model_identifier(response.models[0])


def _is_authoritative_provider_state(state: Optional[ProviderModelState]) -> bool:
    return bool(state and state.configured and state.connected and not state.loading and not state.error)


def _build_model_availability_snapshot(response: AvailableModelsResponse) -> Any:
    model_preferences = _get_model_preferences_module()
    authoritative_providers = frozenset(
        normalized_provider
        for state in response.provider_states
        for normalized_provider in [normalize_provider_name(state.provider)]
        if normalized_provider and _is_authoritative_provider_state(state)
    )
    return model_preferences.ModelAvailabilitySnapshot(
        available_model_ids=frozenset(_build_discovered_model_identifiers(response.models)),
        authoritative_providers=authoritative_providers,
    )


async def _build_chat_model_preferences_response(
    *,
    user_id: str,
    workspace_id: Optional[str],
    app_settings: Optional[AppSettings],
) -> ModelPreferenceResponse:
    model_preferences = _get_model_preferences_module()
    user_default = await model_preferences.get_user_default_model(user_id)
    workspace_default = None
    if workspace_id:
        workspace_default = await model_preferences.get_workspace_user_default_model(user_id, workspace_id)
    effective_default = await model_preferences.resolve_new_conversation_model(
        app_settings,
        user_id=user_id,
        workspace_id=workspace_id,
    )
    return ModelPreferenceResponse(
        user_default_chat_model=user_default,
        workspace_id=workspace_id,
        workspace_default_chat_model=workspace_default,
        global_default_chat_model=_resolve_default_conversation_model(app_settings),
        effective_default_chat_model=effective_default,
    )


async def _validate_and_canonicalize_model_preference_identifier(identifier: str) -> str:
    response = await get_available_chat_models()
    if response.models_loading or not response.models:
        raise HTTPException(status_code=503, detail="Chat model discovery is still loading. Retry once models are available.")

    states_by_provider = {normalize_provider_name(state.provider): state for state in response.provider_states if normalize_provider_name(state.provider)}
    match = _find_available_model_for_identifier(response.models, identifier)
    if match is not None:
        match_provider = normalize_provider_name(match.provider)
        if not _is_authoritative_provider_state(states_by_provider.get(match_provider)):
            raise HTTPException(status_code=503, detail="Chat model discovery is not authoritative for the selected provider.")
        return _build_scoped_model_identifier(match)

    provider, _model_id = _parse_model_identifier(identifier)
    if provider:
        if not _is_authoritative_provider_state(states_by_provider.get(provider)):
            raise HTTPException(status_code=503, detail="Chat model discovery is not authoritative for the selected provider.")
        raise HTTPException(status_code=400, detail="Selected model is not available in Chat Models.")

    if any(state.configured and not _is_authoritative_provider_state(state) for state in states_by_provider.values()):
        raise HTTPException(status_code=503, detail="Chat model discovery is not authoritative enough to validate that model.")
    raise HTTPException(status_code=400, detail="Selected model is not available in Chat Models.")


async def _clear_matching_personal_defaults_if_needed(
    *,
    user_id: Optional[str],
    workspace_id: Optional[str],
    stored_model: str,
) -> None:
    if not user_id:
        return
    model_preferences = _get_model_preferences_module()
    await model_preferences.clear_matching_personal_defaults(user_id, workspace_id, stored_model)


async def _resolve_owner_fallback_model(
    settings: AppSettings,
    *,
    user_id: Optional[str],
    workspace_id: Optional[str],
) -> Optional[str]:
    if not user_id:
        return await _resolve_available_default_conversation_model(settings)
    available = await get_available_chat_models()
    model_preferences = _get_model_preferences_module()
    return await model_preferences.resolve_new_conversation_model(
        settings,
        user_id=user_id,
        workspace_id=workspace_id,
        availability=_build_model_availability_snapshot(available),
    )


def _find_discovered_model(models: List[LLMModel], model_id: str) -> Optional[LLMModel]:
    """Find a discovered model by exact id, tolerating normalized GitHub prefixes."""
    requested = str(model_id or "").strip().lstrip("/")
    if not requested:
        return None

    for model in models:
        candidate = str(model.id or "").strip().lstrip("/")
        if candidate == requested:
            return model
        if "/" in candidate and candidate.split("/", 1)[1] == requested:
            return model

    return None


def _resolve_ollama_chat_base_url(settings: AppSettings) -> str:
    """Resolve the effective Ollama base URL used for chat model discovery."""
    return resolve_provider_base_url(settings, "ollama", "llm")


def _resolve_llama_cpp_chat_base_url(settings: AppSettings) -> str:
    """Resolve the effective llama.cpp base URL used for chat model discovery."""
    return resolve_provider_base_url(settings, "llama_cpp", "llm")


def _resolve_lmstudio_chat_base_url(settings: AppSettings) -> str:
    """Resolve the effective LM Studio base URL used for chat model discovery."""
    return resolve_provider_base_url(settings, "lmstudio", "llm")


def _resolve_omlx_chat_base_url(settings: AppSettings) -> str:
    """Resolve the effective oMLX base URL used for chat model discovery."""
    return resolve_provider_base_url(settings, "omlx", "llm")


def _openrouter_is_chat_model(row: dict[str, Any]) -> bool:
    return openrouter.supports_chat(row)


async def _fetch_openrouter_models(api_key: str) -> LLMModelsResponse:
    """Fetch chat-capable models from OpenRouter."""
    try:
        await ensure_model_metadata_loaded()
        models: list[LLMModel] = []
        for row in await openrouter.list_models(api_key):
            if not isinstance(row, dict) or not _openrouter_is_chat_model(row):
                continue

            model_id = openrouter.model_id(row)
            if not model_id:
                continue

            model_name = openrouter.model_name(row)
            supported_parameters = openrouter.supported_parameters(row)
            (
                capabilities,
                _supported_endpoints,
                reasoning_supported,
                thinking_budget_supported,
                effort_levels,
            ) = _extract_provider_capability_metadata(row)
            if any(parameter in supported_parameters for parameter in ("reasoning", "reasoning_effort", "include_reasoning")):
                reasoning_supported = True
                if "reasoning" not in capabilities:
                    capabilities.append("reasoning")
            if "thinking_budget" in supported_parameters:
                thinking_budget_supported = True
                if "thinking_budget" not in capabilities:
                    capabilities.append("thinking_budget")

            context_limit, max_output_tokens = register_openrouter_model_limits(row)
            family_group = resolve_model_family_label(
                model_id,
                model_name,
                provider="openrouter",
                metadata=row,
            ) or resolve_model_family_from_metadata("openrouter", row)
            tokenizer = openrouter.tokenizer(row)

            register_model_supported_endpoints(model_id, ["/chat/completions"])
            if reasoning_supported or thinking_budget_supported:
                register_model_reasoning_capabilities(
                    model_id,
                    reasoning_supported=bool(reasoning_supported),
                    reasoning_effort_supported=bool(effort_levels or "reasoning_effort" in capabilities),
                    thinking_budget_supported=bool(thinking_budget_supported),
                )

            model = LLMModel(
                id=model_id,
                name=model_name,
                created=openrouter.created(row),
                group=family_group,
                max_output_tokens=max_output_tokens,
                context_limit=context_limit,
                capabilities=capabilities or None,
                supported_endpoints=["/chat/completions"],
                reasoning_supported=reasoning_supported,
                thinking_budget_supported=thinking_budget_supported,
                effort_levels=effort_levels or None,
                architecture=tokenizer,
            )
            _enrich_model_metadata(model, "openrouter", row)
            models.append(model)

        models = _group_models(models, "openrouter")
        models.sort(
            key=lambda m: (m.group or "", m.is_latest, m.context_limit or 0, m.id),
            reverse=True,
        )

        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} OpenRouter chat model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 401:
            return LLMModelsResponse(
                success=False,
                message="Invalid API key. Please check your OpenRouter API key.",
            )
        return LLMModelsResponse(success=False, message=f"OpenRouter API error: {e.response.status_code}")
    except httpx.TimeoutException:
        return LLMModelsResponse(success=False, message="Request to OpenRouter timed out.")
    except Exception as e:
        return LLMModelsResponse(success=False, message=f"Failed to fetch OpenRouter models: {str(e)}")


async def _fetch_github_provider_models(
    *,
    provider: str,
    settings: AppSettings,
    api_key: str = "",
    auth_mode: Optional[str] = None,
    include_directory_models: bool = False,
    include_anthropic_models: bool = False,
    include_google_models: bool = False,
    force_refresh: bool = False,
) -> LLMModelsResponse:
    """Fetch GitHub-backed models using the same PAT/OAuth flow across routes."""
    normalized_provider = provider.strip().lower()
    resolved_auth_mode, auth_error = _resolve_github_auth_mode(settings, auth_mode)
    if auth_error:
        return LLMModelsResponse(success=False, message=auth_error)
    assert resolved_auth_mode is not None

    token_override = str(api_key or "").strip()
    result: LLMModelsResponse

    if resolved_auth_mode == "pat":
        token = token_override or str(settings.github_models_api_token or "").strip()
        if not token:
            return LLMModelsResponse(
                success=False,
                message="GitHub Copilot PAT mode requires a token. Paste a fine-grained PAT with Models:read.",
            )
        result = await _fetch_github_models_catalog(token)
    else:
        token = token_override
        base_url = COPILOT_DEFAULT_BASE_URL
        refresh_token = ""
        if not token:
            token = str(settings.github_copilot_access_token or "").strip()
            base_url = settings.github_copilot_base_url or COPILOT_DEFAULT_BASE_URL
            refresh_token = str(settings.github_copilot_refresh_token or "").strip()

        if not token_override:
            refreshed = await ensure_copilot_token_fresh()
            if refreshed:
                token = refreshed

        if not token:
            return LLMModelsResponse(
                success=False,
                message="GitHub Copilot is not connected. Use OAuth connect in LLM settings first.",
            )

        result = await _fetch_github_copilot_models(
            token,
            base_url,
            force_refresh=force_refresh,
        )
        if not result.success:
            auth_failed = "authorization failed" in (result.message or "").lower()
            if refresh_token and auth_failed and not token_override:
                try:
                    exchanged_token, exchanged_expires_at = await exchange_github_token_for_copilot_token(refresh_token)
                    await repository.update_settings(
                        {
                            "github_copilot_access_token": exchanged_token,
                            "github_copilot_token_expires_at": exchanged_expires_at,
                        }
                    )
                    invalidate_settings_cache()
                    result = await _fetch_github_copilot_models(
                        exchanged_token,
                        base_url,
                        force_refresh=force_refresh,
                    )
                except Exception as exchange_error:
                    logger.warning(
                        "Failed to refresh Copilot bearer token from OAuth token: %s",
                        exchange_error,
                    )

    if include_directory_models and normalized_provider in {
        "github_copilot",
        "github_models",
    }:
        directory_result = await _fetch_copilot_directory_models(
            include_anthropic=include_anthropic_models,
            include_google=include_google_models,
        )
        result = _merge_llm_model_results(result, directory_result)

    return result


async def _fetch_llm_models_for_provider(
    provider: str,
    *,
    settings: AppSettings,
    api_key: str | None = None,
    auth_mode: Optional[str] = None,
    base_url: str = "",
    include_directory_models: bool = False,
    include_anthropic_models: bool = False,
    include_google_models: bool = False,
    force_refresh: bool = False,
    raise_on_unconfigured: bool = False,
) -> LLMModelsResponse | None:
    """Fetch LLM models for a provider using one shared dispatch point."""
    normalized_provider = normalize_provider_name(provider)
    if normalized_provider == "openai_compatible":
        try:
            configured_url = getattr(settings, "openai_compatible_base_url", "") or ""
            requested_url = base_url or configured_url
            if not str(requested_url).strip():
                if raise_on_unconfigured:
                    raise HTTPException(status_code=400, detail="OpenAI-compatible provider is not configured")
                return LLMModelsResponse(success=False, message="OpenAI-compatible provider is not configured")
            normalized_url = normalize_base_url(requested_url)
            saved_url = normalize_base_url(configured_url) if str(configured_url).strip() else ""
            if api_key is None and normalized_url == saved_url:
                resolved_api_key = getattr(settings, "openai_compatible_api_key", "") or ""
            else:
                resolved_api_key = api_key or ""
            models = await list_compatible_models(
                normalized_url,
                api_key=resolved_api_key,
                catalog_provider=getattr(settings, "openai_compatible_catalog_provider", "") or "",
                model_limits=getattr(settings, "openai_compatible_model_limits", {}) or {},
                force_refresh=force_refresh,
            )
        except CompatibleProviderError as exc:
            return LLMModelsResponse(success=False, message=str(exc))
        response_models = [
            LLMModel(
                id=model.id,
                name=model.name,
                context_limit=model.context_limit,
                max_output_tokens=model.max_output_tokens,
                context_limit_source=model.context_limit_source,
                output_limit_source=model.output_limit_source,
                tool_call_supported=model.tool_call_supported,
                supported_endpoints=["/chat/completions"],
            )
            for model in models
        ]
        for model in response_models:
            _set_openai_compatible_selector_labels(model, getattr(settings, "openai_compatible_provider_name", ""))
        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} model(s).",
            models=response_models,
            default_model=models[0].id if models else None,
        )
    provider_info = get_provider(normalized_provider)
    if provider_info is None or not provider_info.supports_llm:
        return None

    if normalized_provider == "openai":
        token = str(api_key or settings.openai_api_key or "").strip()
        if not token:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="OpenAI is not configured")
            return LLMModelsResponse(success=False, message="OpenAI is not configured")
        return await _fetch_openai_models(token)

    if normalized_provider == "openai_codex":
        token = await ensure_openai_codex_token_fresh(settings=settings, repository=repository)
        if not token:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="OpenAI Codex is not connected")
            return LLMModelsResponse(success=False, message="OpenAI Codex is not connected")
        return await _fetch_openai_codex_models(settings)

    if normalized_provider == "anthropic":
        token = str(api_key or settings.anthropic_api_key or "").strip()
        if not token:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="Anthropic is not configured")
            return LLMModelsResponse(success=False, message="Anthropic is not configured")
        return await _fetch_anthropic_models(token)

    if normalized_provider == "claude_code":
        status = await get_claude_code_status()
        if not status.available:
            message = status.error or "Claude Code CLI is not authenticated. Run claude login or provide CLAUDE_CODE_OAUTH_TOKEN."
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail=message)
            return LLMModelsResponse(success=False, message=message)
        return await _fetch_claude_code_models()

    if normalized_provider == "openrouter":
        token = str(api_key or resolve_provider_api_key(settings, normalized_provider, "llm") or "").strip()
        if not token:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="OpenRouter is not configured")
            return LLMModelsResponse(success=False, message="OpenRouter is not configured")
        return await _fetch_openrouter_models(token)

    if normalized_provider == "ollama":
        resolved_base_url = resolve_provider_base_url(settings, normalized_provider, "llm", override=base_url)
        if not resolved_base_url:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="Ollama is not configured")
            return LLMModelsResponse(success=False, message="Ollama is not configured")
        return await _fetch_ollama_llm_models(resolved_base_url)

    if normalized_provider == "llama_cpp":
        resolved_base_url = resolve_provider_base_url(settings, normalized_provider, "llm", override=base_url)
        if not resolved_base_url:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="llama.cpp is not configured")
            return LLMModelsResponse(success=False, message="llama.cpp is not configured")
        return await _fetch_llama_cpp_llm_models(resolved_base_url)

    if normalized_provider == "lmstudio":
        resolved_base_url = resolve_provider_base_url(settings, normalized_provider, "llm", override=base_url)
        if not resolved_base_url:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="LM Studio is not configured")
            return LLMModelsResponse(success=False, message="LM Studio is not configured")
        return await _fetch_lmstudio_llm_models(
            resolved_base_url,
            api_key=str(api_key or settings.lmstudio_api_key or "") or None,
        )

    if normalized_provider == "omlx":
        resolved_base_url = resolve_provider_base_url(settings, normalized_provider, "llm", override=base_url)
        if not resolved_base_url:
            if raise_on_unconfigured:
                raise HTTPException(status_code=400, detail="oMLX is not configured")
            return LLMModelsResponse(success=False, message="oMLX is not configured")
        return await _fetch_omlx_llm_models(
            resolved_base_url,
            api_key=str(api_key or settings.omlx_api_key or "") or None,
        )

    if normalized_provider == "github_copilot":
        return await _fetch_github_provider_models(
            provider=provider,
            settings=settings,
            api_key=api_key or "",
            auth_mode=auth_mode,
            include_directory_models=include_directory_models,
            include_anthropic_models=include_anthropic_models,
            include_google_models=include_google_models,
            force_refresh=force_refresh,
        )

    return None


async def _fetch_llm_models_for_provider_safe(
    provider: str,
    *,
    settings: AppSettings,
    api_key: str | None = None,
    auth_mode: Optional[str] = None,
    base_url: str = "",
    include_directory_models: bool = False,
    include_anthropic_models: bool = False,
    include_google_models: bool = False,
    force_refresh: bool = False,
    raise_on_unconfigured: bool = False,
) -> LLMModelsResponse:
    """Fetch LLM models for a provider, ensuring LLMModelsResponse is always returned."""
    result = await _fetch_llm_models_for_provider(
        provider,
        settings=settings,
        api_key=api_key,
        auth_mode=auth_mode,
        base_url=base_url,
        include_directory_models=include_directory_models,
        include_anthropic_models=include_anthropic_models,
        include_google_models=include_google_models,
        force_refresh=force_refresh,
        raise_on_unconfigured=raise_on_unconfigured,
    )
    return result or LLMModelsResponse(success=False, message="No response from provider")


async def _safe_fetch_llm_models_task(
    provider: str,
    fetch: Awaitable[LLMModelsResponse],
    *,
    none_on_error: bool = False,
) -> tuple[str, LLMModelsResponse | None]:
    """Run a provider model fetch with consistent logging/error shaping."""
    normalized_provider = normalize_provider_name(provider)
    provider_label = get_provider(normalized_provider) or get_provider(provider)
    label = provider_label.label if provider_label else provider
    operation_provider = normalized_provider if normalized_provider in MODEL_PROVIDERS else "other"
    try:
        with track_operation(f"model_discovery.provider_fetch.{operation_provider}"):
            return (normalized_provider, await fetch)
    except Exception as e:
        logger.warning("Failed to fetch %s models: %s", label, e)
        if none_on_error:
            return (normalized_provider, None)
        return (
            normalized_provider,
            LLMModelsResponse(
                success=False,
                message=f"Failed to fetch {label} models: {str(e)}",
            ),
        )


async def _validate_conversation_model_selection(
    *,
    provider: str,
    model_id: str,
    include_directory_models: bool = False,
    force_refresh: bool = False,
    settings: Any = None,
) -> None:
    """Force-refresh provider discovery before accepting a picker model change."""
    if settings is None:
        settings = await repository.get_settings()
    if not settings:
        raise HTTPException(
            status_code=503,
            detail="Application settings are unavailable",
        )

    normalized_provider = normalize_provider_name(provider)
    normalized_model = model_id.strip().lstrip("/")
    if desktop_launch() is not None:
        # Desktop setup verified this model; the chat request reports key, quota and connection failures.
        if (
            normalized_provider not in ("openai", "anthropic", "ollama", "openai_compatible")
            or settings.default_chat_model != f"{normalized_provider}::{normalized_model}"
        ):
            raise HTTPException(status_code=400, detail={"code": "model_unavailable", "message": "Choose this model in Settings > AI provider first."})
        return
    result = await _fetch_llm_models_for_provider(
        normalized_provider,
        settings=settings,
        include_directory_models=include_directory_models,
        include_anthropic_models=True,
        include_google_models=True,
        force_refresh=force_refresh,
        raise_on_unconfigured=True,
    )

    if result is None:
        return

    if not result.success:
        raise HTTPException(
            status_code=503,
            detail=result.message or "Failed to refresh provider models",
        )

    if _find_discovered_model(result.models, normalized_model) is None:
        raise HTTPException(
            status_code=400,
            detail="Selected model is no longer available from the configured provider.",
        )


async def _validate_conversation_model_before_send(
    stored_model: str,
    *,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> str:
    """Verify the current conversation model still exists, or return a live default fallback."""
    provider, model_id = _parse_model_identifier(stored_model)
    if not model_id:
        return stored_model

    settings = await repository.get_settings()
    if not settings:
        raise HTTPException(
            status_code=503,
            detail="Application settings are unavailable",
        )

    if not provider:
        provider = str(getattr(settings, "llm_provider", "openai") or "openai").strip().lower()

    normalized_provider = normalize_provider_name(provider)
    if desktop_launch() is not None:
        # An older chat continues with the saved model, never the provider it started with.
        if not settings.default_chat_model:
            raise HTTPException(status_code=400, detail={"code": "model_unavailable", "message": "Choose this model in Settings > AI provider first."})
        return settings.default_chat_model
    allowed_models = [str(value).strip() for value in (getattr(settings, "allowed_chat_models", None) or []) if str(value).strip()]
    if allowed_models and not _identifier_in_allowed_models(f"{normalized_provider}::{model_id}", allowed_models):
        fallback_model = await _resolve_owner_fallback_model(
            settings,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        if fallback_model:
            logger.info(
                "Falling back conversation model from unavailable %s to %s",
                stored_model,
                fallback_model,
            )
            await _clear_matching_personal_defaults_if_needed(
                user_id=user_id,
                workspace_id=workspace_id,
                stored_model=stored_model,
            )
            return fallback_model
        raise HTTPException(
            status_code=400,
            detail="Selected model has been removed from Chat Models. Select another model to continue.",
        )

    try:
        await _validate_conversation_model_selection(
            provider=normalized_provider,
            model_id=model_id,
            include_directory_models=False,
            force_refresh=(normalized_provider == "github_copilot"),
            settings=settings,
        )
    except HTTPException as exc:
        if exc.status_code != 400:
            raise
        fallback_model = await _resolve_owner_fallback_model(
            settings,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        if fallback_model and fallback_model != f"{normalized_provider}::{model_id}":
            logger.info(
                "Falling back conversation model from unavailable %s to %s",
                stored_model,
                fallback_model,
            )
            await _clear_matching_personal_defaults_if_needed(
                user_id=user_id,
                workspace_id=workspace_id,
                stored_model=stored_model,
            )
            return fallback_model
        raise

    return stored_model


def _generation_failure_message(error: Exception) -> str:
    """Return user-facing text for a generation failure event."""
    detail = getattr(error, "detail", None)
    if desktop_launch() is not None:
        if isinstance(error, HTTPException) and isinstance(detail, dict) and detail.get("code") == "model_unavailable":
            return "Choose this model in Settings > AI provider first."
        return "The request could not be completed. Please try again."
    if detail:
        return str(detail)
    text = str(error).strip()
    return text or "Generation failed."


async def _persist_generation_failure_message(conversation_id: str, error: Exception) -> None:
    """Persist a visible assistant error event without adding it to LLM history."""
    message = _generation_failure_message(error)
    try:
        await repository.add_message(
            conversation_id,
            "assistant",
            "",
            events=[{"type": "error", "content": message}],
        )
    except Exception:
        logger.exception("Failed to persist generation failure message")


async def _validate_generation_ready_after_user_message(
    conversation_id: str,
    stored_model: str,
    *,
    user_id: Optional[str] = None,
    caller_user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    persist_failure: bool = True,
) -> str:
    """Validate generation readiness after the submitted user message is saved."""
    try:
        require_generation = require_userspace_generation if workspace_id else require_chat_generation
        await require_generation(caller_user_id, user_id)
        if not rag.is_ready:
            raise HTTPException(status_code=503, detail="RAG service initializing, please retry")
        return await _validate_conversation_model_before_send(
            stored_model,
            user_id=user_id,
            workspace_id=workspace_id,
        )
    except Exception as exc:
        if persist_failure:
            await _persist_generation_failure_message(conversation_id, exc)
        raise


async def _apply_validated_conversation_model(
    conversation_id: str,
    conv: Conversation,
    resolved_model: str,
) -> Conversation:
    if not resolved_model or resolved_model == conv.model:
        return conv

    updated = await repository.update_conversation_model(conversation_id, resolved_model)
    if not updated:
        raise HTTPException(status_code=500, detail="Failed to update conversation model fallback")
    return updated


async def _create_background_chat_task_after_user_message(
    *,
    conversation_id: str,
    user_message: str,
    user: User,
    conv: Conversation,
    blocked_tool_names: Optional[set[str]],
    workspace_context: Optional[dict[str, Any]],
    current_time_context: Optional[dict[str, Any]] = None,
    ui_theme_context: Optional[dict[str, Any]] = None,
    disabled_builtin_tool_ids: Optional[set[str]] = None,
    existing_task_id: Optional[str] = None,
    execution_policy: Optional[dict[str, Any]] = None,
    protection_surface: str = "chat",
    desktop_grant: str | None = None,
) -> Any:
    """Create a background chat task, persisting failed-generation state on errors."""
    try:
        current_user_context = _build_current_user_prompt_context(user)
        if desktop_launch() is not None:
            if not rag.desktop_tools.can_dispatch(conversation_id, desktop_grant):
                raise HTTPException(409, "Desktop access changed before this task could start.")
            current_user_context["desktop_grant"] = desktop_grant
        input_est = _estimate_input_tokens(user_message)
        attempt_id = await create_usage_attempt(
            user_id=user.id,
            request_source="ui",
            provider=conv.model or "",
            model=conv.model or "",
            conversation_id=conversation_id,
            input_tokens=input_est,
        )

        dispatch_ready = asyncio.Event() if existing_task_id and desktop_launch() is not None else None
        if existing_task_id:
            if desktop_launch() is not None and background_task_service._shutdown:
                raise asyncio.CancelledError
            if desktop_launch() is not None and not rag.desktop_tools.can_dispatch(conversation_id, desktop_grant):
                raise HTTPException(409, "Desktop access changed before this task could start.")
            task_id = background_task_service.start_task(
                conversation_id,
                user_message,
                existing_task_id=existing_task_id,
                dispatch_ready=dispatch_ready,
                blocked_tool_names=blocked_tool_names,
                workspace_context=workspace_context,
                current_time_context=current_time_context,
                ui_theme_context=ui_theme_context,
                current_user_context=current_user_context,
                disabled_builtin_tool_ids=disabled_builtin_tool_ids,
                usage_attempt_id=attempt_id,
                execution_policy=execution_policy,
                protection_surface=protection_surface,
            )
        else:
            task_id = await background_task_service.start_task_async(
                conversation_id,
                user_message,
                blocked_tool_names=blocked_tool_names,
                workspace_context=workspace_context,
                current_time_context=current_time_context,
                ui_theme_context=ui_theme_context,
                current_user_context=current_user_context,
                disabled_builtin_tool_ids=disabled_builtin_tool_ids,
                usage_attempt_id=attempt_id,
                execution_policy=execution_policy,
                protection_surface=protection_surface,
            )
        task = await repository.get_chat_task(task_id)
        if not task:
            raise HTTPException(status_code=500, detail="Failed to create background task")
        if dispatch_ready is not None:
            if background_task_service._shutdown:
                raise asyncio.CancelledError
            if not rag.desktop_tools.can_dispatch(conversation_id, desktop_grant):
                raise HTTPException(409, "Desktop access changed before this task could start.")
            dispatch_ready.set()
        return task
    except Exception as exc:
        await _persist_generation_failure_message(conversation_id, exc)
        raise


def _identifier_in_allowed_models(identifier: str, allowed_models: List[str]) -> bool:
    """Check whether a candidate identifier matches any allowed model entry."""
    if not identifier:
        return False

    candidate_provider, candidate_model_id = _parse_model_identifier(identifier)
    candidate_ids = _model_id_variants(candidate_model_id)
    if not candidate_ids:
        return False

    for allowed in allowed_models:
        allowed_provider, allowed_model_id = _parse_model_identifier(allowed)
        if not candidate_ids.intersection(_model_id_variants(allowed_model_id)):
            continue
        if allowed_provider is None or candidate_provider is None:
            return True
        if _providers_equivalent(allowed_provider, candidate_provider):
            return True

    return False


def _normalize_github_domain(url_or_domain: str) -> str:
    """Normalize enterprise URL/domain to plain host."""
    value = (url_or_domain or "").strip()
    if not value:
        return ""
    value = re.sub(r"^https?://", "", value, flags=re.IGNORECASE)
    return value.rstrip("/")


def _copilot_base_url_for_domain(domain: str) -> str:
    """Resolve Copilot API base URL for github.com vs enterprise domains."""
    normalized = _normalize_github_domain(domain)
    if not normalized or normalized == "github.com":
        return COPILOT_DEFAULT_BASE_URL
    return f"https://copilot-api.{normalized}"


# Re-export for backward compatibility within this module.
_exchange_github_token_for_copilot_token = exchange_github_token_for_copilot_token


class CopilotDeviceStartRequest(BaseModel):
    """Request to begin GitHub Copilot OAuth device flow."""

    deployment_type: str = Field(
        default="github.com",
        description="GitHub deployment type: 'github.com' or 'enterprise'.",
    )
    enterprise_url: Optional[str] = Field(
        default=None,
        description="GitHub Enterprise URL/domain (required when deployment_type='enterprise').",
    )


class CopilotDeviceStartResponse(BaseModel):
    """Response for GitHub Copilot OAuth device flow start."""

    success: bool
    request_id: str
    verification_uri: str
    verification_uri_complete: Optional[str] = None
    user_code: str
    interval: int
    expires_in: int
    deployment_type: str
    enterprise_url: Optional[str] = None


class CopilotDevicePollRequest(BaseModel):
    """Request to poll GitHub Copilot OAuth device flow status."""

    request_id: str


class CopilotDevicePollResponse(BaseModel):
    """Response for polling GitHub Copilot OAuth device flow status."""

    success: bool
    status: str
    message: str
    retry_after_seconds: Optional[int] = None


class CopilotAuthStatusResponse(BaseModel):
    """Current GitHub Copilot auth status."""

    connected: bool
    deployment_type: str
    enterprise_url: Optional[str] = None
    base_url: str
    token_expires_at: Optional[datetime] = None


class OpenAICodexDeviceStartRequest(BaseModel):
    """Request to begin OpenAI Codex OAuth device flow."""

    deployment_type: str = Field(default="openai.com")
    enterprise_url: Optional[str] = None


class OpenAICodexDeviceStartResponse(BaseModel):
    """Response for OpenAI Codex OAuth device flow start."""

    success: bool
    request_id: str
    verification_uri: str
    verification_uri_complete: Optional[str] = None
    user_code: str
    interval: int
    expires_in: int
    deployment_type: str = "openai.com"
    enterprise_url: Optional[str] = None


class OpenAICodexDevicePollRequest(BaseModel):
    """Request to poll OpenAI Codex OAuth device flow status."""

    request_id: str


class OpenAICodexDevicePollResponse(BaseModel):
    """Response for polling OpenAI Codex OAuth device flow status."""

    success: bool
    status: str
    message: str
    retry_after_seconds: Optional[int] = None


class OpenAICodexAuthStatusResponse(BaseModel):
    """Current OpenAI Codex auth status."""

    connected: bool
    deployment_type: str = "openai.com"
    enterprise_url: Optional[str] = None
    base_url: str = OPENAI_CODEX_DEFAULT_BASE_URL
    token_expires_at: Optional[datetime] = None


class ClaudeCodeAuthStatusResponse(BaseModel):
    """Current Claude Code CLI/auth status."""

    connected: bool
    installed: bool
    command: Optional[str] = None
    version: Optional[str] = None
    has_oauth_token: bool = False
    has_cli_auth: bool = False
    auth_method: Optional[str] = None
    subscription_type: Optional[str] = None
    error: Optional[str] = None


class ClaudeCodeAuthStartResponse(BaseModel):
    """Response for starting Claude Code CLI auth."""

    success: bool
    request_id: str
    authorization_url: str
    state: Optional[str] = None
    expires_in: int = CLAUDE_CODE_AUTH_SESSION_TTL_SECONDS
    message: str


class ClaudeCodeAuthCompleteRequest(BaseModel):
    """Request to finish Claude Code CLI auth."""

    request_id: str
    code: str


class ClaudeCodeAuthCancelRequest(BaseModel):
    """Request to cancel Claude Code CLI auth."""

    request_id: str


class ClaudeCodeAuthCompleteResponse(BaseModel):
    """Response for completing Claude Code CLI auth."""

    success: bool
    status: str
    message: str


@router.post(
    "/github-copilot/device/start",
    response_model=CopilotDeviceStartResponse,
    tags=["Settings"],
)
async def start_copilot_device_flow(
    request: CopilotDeviceStartRequest,
    _user: User = Depends(require_admin),
):
    """Start GitHub Copilot OAuth device flow and return verification code."""
    deployment_type = (request.deployment_type or "github.com").strip().lower()
    if deployment_type not in {"github.com", "enterprise"}:
        raise HTTPException(
            status_code=400,
            detail="deployment_type must be 'github.com' or 'enterprise'",
        )

    domain = "github.com"
    enterprise_url = None
    if deployment_type == "enterprise":
        domain = _normalize_github_domain(request.enterprise_url or "")
        if not domain:
            raise HTTPException(
                status_code=400,
                detail="enterprise_url is required for enterprise deployment",
            )
        enterprise_url = domain

    device_code_url = f"https://{domain}/login/device/code"

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            headers = {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "ragtime",
            }

            # GitHub OAuth Apps do not always accept `models:read` in device flow.
            # Try broader scope first, then gracefully fall back to read:user.
            response = await client.post(
                device_code_url,
                headers=headers,
                json={
                    "client_id": GITHUB_COPILOT_CLIENT_ID,
                    "scope": "read:user models:read",
                },
            )
            if response.status_code == 400:
                logger.warning("GitHub device flow rejected models:read scope; retrying with read:user")
                response = await client.post(
                    device_code_url,
                    headers=headers,
                    json={
                        "client_id": GITHUB_COPILOT_CLIENT_ID,
                        "scope": "read:user",
                    },
                )
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub device flow request failed ({e.response.status_code})",
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to start GitHub device flow: {str(e)}",
        ) from e

    request_id = secrets.token_urlsafe(24)
    interval = max(int(data.get("interval", 5)), 1)
    expires_in = max(int(data.get("expires_in", 900)), 60)
    _copilot_device_requests[request_id] = {
        "device_code": data.get("device_code", ""),
        "domain": domain,
        "deployment_type": deployment_type,
        "enterprise_url": enterprise_url,
        "interval": interval,
        "expires_at": datetime.now(timezone.utc) + timedelta(seconds=expires_in),
    }

    return CopilotDeviceStartResponse(
        success=True,
        request_id=request_id,
        verification_uri=data.get("verification_uri", "https://github.com/login/device"),
        verification_uri_complete=data.get("verification_uri_complete"),
        user_code=data.get("user_code", ""),
        interval=interval,
        expires_in=expires_in,
        deployment_type=deployment_type,
        enterprise_url=enterprise_url,
    )


@router.post(
    "/github-copilot/device/poll",
    response_model=CopilotDevicePollResponse,
    tags=["Settings"],
)
async def poll_copilot_device_flow(
    request: CopilotDevicePollRequest,
    _user: User = Depends(require_admin),
):
    """Poll GitHub Copilot OAuth device flow and persist token on success."""
    state = _copilot_device_requests.get(request.request_id)
    if not state:
        raise HTTPException(status_code=404, detail="Device authorization request not found")

    now = datetime.now(timezone.utc)
    if now >= state["expires_at"]:
        _copilot_device_requests.pop(request.request_id, None)
        return CopilotDevicePollResponse(
            success=False,
            status="expired",
            message="Device authorization code expired. Start again.",
        )

    access_token_url = f"https://{state['domain']}/login/oauth/access_token"

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                access_token_url,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": "ragtime",
                },
                json={
                    "client_id": GITHUB_COPILOT_CLIENT_ID,
                    "device_code": state["device_code"],
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
            )
            if not response.is_success:
                return CopilotDevicePollResponse(
                    success=False,
                    status="failed",
                    message=f"GitHub OAuth token request failed ({response.status_code}).",
                )
            data = response.json()
    except Exception as e:
        return CopilotDevicePollResponse(
            success=False,
            status="failed",
            message=f"GitHub OAuth polling failed: {str(e)}",
        )

    access_token = data.get("access_token")
    if access_token:
        oauth_expires_in = data.get("expires_in")
        oauth_expires_at = None
        if isinstance(oauth_expires_in, (int, float)) and int(oauth_expires_in) > 0:
            oauth_expires_at = datetime.now(timezone.utc) + timedelta(seconds=int(oauth_expires_in))

        # Capture the OAuth refresh_token (ghr_*) if present.  GitHub Apps
        # with token expiration enabled return this alongside the access_token.
        # It can be used to obtain a new ghu_* after the original expires.
        oauth_refresh_token = (data.get("refresh_token") or "").strip()

        # Prefer Copilot bearer tokens for model/chat APIs.
        # Keep the raw OAuth token in refresh_token so we can re-exchange later.
        copilot_access_token = access_token
        copilot_expires_at = oauth_expires_at
        try:
            exchanged_token, exchanged_expires_at = await _exchange_github_token_for_copilot_token(access_token)
            copilot_access_token = exchanged_token
            copilot_expires_at = exchanged_expires_at or oauth_expires_at
        except Exception as exchange_error:
            logger.warning(
                "GitHub->Copilot token exchange failed; using OAuth token directly: %s",
                exchange_error,
            )

        base_url = _copilot_base_url_for_domain(state["domain"])
        settings_update: dict = {
            "github_copilot_access_token": copilot_access_token,
            # Keep OAuth token for future exchange refresh attempts.
            "github_copilot_refresh_token": access_token,
            "github_copilot_token_expires_at": copilot_expires_at,
            "github_copilot_enterprise_url": state.get("enterprise_url"),
            "github_copilot_base_url": base_url,
        }
        if oauth_refresh_token:
            settings_update["github_copilot_oauth_refresh_token"] = oauth_refresh_token
        await repository.update_settings(settings_update)
        invalidate_settings_cache()
        _copilot_device_requests.pop(request.request_id, None)
        return CopilotDevicePollResponse(
            success=True,
            status="connected",
            message="GitHub Copilot connected successfully.",
        )

    oauth_error = data.get("error")
    if oauth_error == "authorization_pending":
        retry_after = max(
            int(state.get("interval", 5)) + OAUTH_POLLING_SAFETY_MARGIN_SECONDS,
            1,
        )
        return CopilotDevicePollResponse(
            success=True,
            status="pending",
            message="Waiting for authorization in browser...",
            retry_after_seconds=retry_after,
        )

    if oauth_error == "slow_down":
        new_interval = int(data.get("interval") or state.get("interval", 5)) + 5
        state["interval"] = max(new_interval, 1)
        retry_after = state["interval"] + OAUTH_POLLING_SAFETY_MARGIN_SECONDS
        return CopilotDevicePollResponse(
            success=True,
            status="pending",
            message="GitHub requested slower polling; retrying...",
            retry_after_seconds=retry_after,
        )

    if oauth_error:
        _copilot_device_requests.pop(request.request_id, None)
        return CopilotDevicePollResponse(
            success=False,
            status="failed",
            message=f"GitHub OAuth failed: {oauth_error}",
        )

    return CopilotDevicePollResponse(
        success=False,
        status="failed",
        message="GitHub OAuth did not return a token.",
    )


@router.get(
    "/github-copilot/auth/status",
    response_model=CopilotAuthStatusResponse,
    tags=["Settings"],
)
async def get_copilot_auth_status(_user: User = Depends(require_admin)):
    """Get current GitHub Copilot auth status from settings."""
    app_settings = await repository.get_settings()
    connected = bool((app_settings.github_copilot_access_token or "").strip())
    enterprise_url = app_settings.github_copilot_enterprise_url or None
    deployment_type = "enterprise" if enterprise_url else "github.com"
    return CopilotAuthStatusResponse(
        connected=connected,
        deployment_type=deployment_type,
        enterprise_url=enterprise_url,
        base_url=app_settings.github_copilot_base_url or COPILOT_DEFAULT_BASE_URL,
        token_expires_at=app_settings.github_copilot_token_expires_at,
    )


@router.post(
    "/openai-codex/device/start",
    response_model=OpenAICodexDeviceStartResponse,
    tags=["Settings"],
)
async def start_openai_codex_device_flow(
    _request: OpenAICodexDeviceStartRequest,
    _user: User = Depends(require_admin),
):
    """Start OpenAI Codex OAuth device flow and return verification code."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{OPENAI_CODEX_ISSUER}/api/accounts/deviceauth/usercode",
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "ragtime",
                },
                json={"client_id": OPENAI_CODEX_CLIENT_ID},
            )
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI Codex device flow request failed ({e.response.status_code})",
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to start OpenAI Codex device flow: {str(e)}",
        ) from e

    request_id = secrets.token_urlsafe(24)
    interval = max(int(data.get("interval") or 5), 1)
    expires_in = max(int(data.get("expires_in") or data.get("expiresIn") or 900), 60)
    user_code = str(data.get("user_code") or data.get("userCode") or "").strip()
    _openai_codex_device_requests[request_id] = {
        "device_auth_id": data.get("device_auth_id") or data.get("deviceAuthId") or "",
        "user_code": user_code,
        "interval": interval,
        "expires_at": datetime.now(timezone.utc) + timedelta(seconds=expires_in),
    }

    verification_uri = f"{OPENAI_CODEX_ISSUER}/codex/device"
    return OpenAICodexDeviceStartResponse(
        success=True,
        request_id=request_id,
        verification_uri=verification_uri,
        verification_uri_complete=verification_uri,
        user_code=user_code,
        interval=interval,
        expires_in=expires_in,
    )


@router.post(
    "/openai-codex/device/poll",
    response_model=OpenAICodexDevicePollResponse,
    tags=["Settings"],
)
async def poll_openai_codex_device_flow(
    request: OpenAICodexDevicePollRequest,
    _user: User = Depends(require_admin),
):
    """Poll OpenAI Codex OAuth device flow and persist tokens on success."""
    state = _openai_codex_device_requests.get(request.request_id)
    if not state:
        raise HTTPException(status_code=404, detail="Device authorization request not found")

    now = datetime.now(timezone.utc)
    if now >= state["expires_at"]:
        _openai_codex_device_requests.pop(request.request_id, None)
        return OpenAICodexDevicePollResponse(success=False, status="expired", message="Device authorization code expired. Start again.")

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_probe = await client.post(
                f"{OPENAI_CODEX_ISSUER}/api/accounts/deviceauth/token",
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "ragtime",
                },
                json={
                    "device_auth_id": state["device_auth_id"],
                    "user_code": state["user_code"],
                },
            )

            if token_probe.status_code in {403, 404}:
                retry_after = int(state.get("interval", 5)) + OAUTH_POLLING_SAFETY_MARGIN_SECONDS
                return OpenAICodexDevicePollResponse(
                    success=True,
                    status="pending",
                    message="Waiting for authorization in browser...",
                    retry_after_seconds=retry_after,
                )
            if not token_probe.is_success:
                _openai_codex_device_requests.pop(request.request_id, None)
                return OpenAICodexDevicePollResponse(
                    success=False,
                    status="failed",
                    message=f"OpenAI Codex OAuth polling failed ({token_probe.status_code}).",
                )

            probe_data = token_probe.json()
            authorization_code = str(probe_data.get("authorization_code") or "").strip()
            code_verifier = str(probe_data.get("code_verifier") or "").strip()
            if not authorization_code or not code_verifier:
                return OpenAICodexDevicePollResponse(success=False, status="failed", message="OpenAI Codex OAuth response was incomplete.")

            token_response = await client.post(
                f"{OPENAI_CODEX_ISSUER}/oauth/token",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                data={
                    "grant_type": "authorization_code",
                    "code": authorization_code,
                    "redirect_uri": f"{OPENAI_CODEX_ISSUER}/deviceauth/callback",
                    "client_id": OPENAI_CODEX_CLIENT_ID,
                    "code_verifier": code_verifier,
                },
            )
            token_response.raise_for_status()
            tokens = token_response.json()
    except httpx.HTTPStatusError as e:
        _openai_codex_device_requests.pop(request.request_id, None)
        return OpenAICodexDevicePollResponse(success=False, status="failed", message=f"OpenAI Codex token exchange failed ({e.response.status_code}).")
    except Exception as e:
        return OpenAICodexDevicePollResponse(success=False, status="failed", message=f"OpenAI Codex OAuth polling failed: {str(e)}")

    access_token = str(tokens.get("access_token") or "").strip()
    refresh_token = str(tokens.get("refresh_token") or "").strip()
    if not access_token or not refresh_token:
        return OpenAICodexDevicePollResponse(success=False, status="failed", message="OpenAI Codex OAuth did not return usable tokens.")

    expires_in = int(tokens.get("expires_in") or 3600)
    try:
        await repository.update_settings(
            {
                "openai_codex_access_token": access_token,
                "openai_codex_refresh_token": refresh_token,
                "openai_codex_token_expires_at": datetime.now(timezone.utc) + timedelta(seconds=max(expires_in, 60)),
                "openai_codex_account_id": extract_openai_codex_account_id(tokens),
                "openai_codex_base_url": OPENAI_CODEX_DEFAULT_BASE_URL,
            }
        )
    except Exception as e:
        logger.exception("Failed to persist OpenAI Codex OAuth tokens")
        _openai_codex_device_requests.pop(request.request_id, None)
        return OpenAICodexDevicePollResponse(
            success=False,
            status="failed",
            message="OpenAI Codex OAuth succeeded, but Ragtime could not save the connection. Please try connecting again.",
        )
    invalidate_settings_cache()
    _openai_codex_device_requests.pop(request.request_id, None)
    return OpenAICodexDevicePollResponse(success=True, status="connected", message="OpenAI Codex connected successfully.")


@router.get(
    "/openai-codex/auth/status",
    response_model=OpenAICodexAuthStatusResponse,
    tags=["Settings"],
)
async def get_openai_codex_auth_status(_user: User = Depends(require_admin)):
    """Get current OpenAI Codex auth status from settings."""
    app_settings = await repository.get_settings()
    connected = bool((app_settings.openai_codex_access_token or "").strip() or (app_settings.openai_codex_refresh_token or "").strip())
    return OpenAICodexAuthStatusResponse(
        connected=connected,
        base_url=app_settings.openai_codex_base_url or OPENAI_CODEX_DEFAULT_BASE_URL,
        token_expires_at=app_settings.openai_codex_token_expires_at,
    )


@router.get(
    "/claude-code/auth/status",
    response_model=ClaudeCodeAuthStatusResponse,
    tags=["Settings"],
)
async def get_claude_code_auth_status(_user: User = Depends(require_admin)):
    """Get current Claude Code CLI/auth readiness from the container environment."""
    status = await get_claude_code_status()
    return ClaudeCodeAuthStatusResponse(
        connected=status.available,
        installed=status.installed,
        command=status.command,
        version=status.version,
        has_oauth_token=status.has_oauth_token,
        has_cli_auth=status.has_cli_auth,
        auth_method=status.auth_method,
        subscription_type=status.subscription_type,
        error=status.error,
    )


@router.post(
    "/claude-code/auth/start",
    response_model=ClaudeCodeAuthStartResponse,
    tags=["Settings"],
)
async def start_claude_code_auth(_user: User = Depends(require_admin)):
    """Start Claude Code CLI auth and return the browser authorization URL."""
    await _cleanup_expired_claude_code_login_sessions()
    try:
        login, session = await start_claude_code_login()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    request_id = secrets.token_urlsafe(24)
    _claude_code_login_sessions[request_id] = session
    return ClaudeCodeAuthStartResponse(
        success=True,
        request_id=request_id,
        authorization_url=login.authorization_url,
        state=login.state,
        expires_in=login.expires_in,
        message="Claude Code authorization started. Complete sign-in in the browser, then paste the final callback URL or code.",
    )


@router.post(
    "/claude-code/auth/complete",
    response_model=ClaudeCodeAuthCompleteResponse,
    tags=["Settings"],
)
async def complete_claude_code_auth(request: ClaudeCodeAuthCompleteRequest, _user: User = Depends(require_admin)):
    """Finish Claude Code CLI auth by sending the OAuth code to the waiting CLI."""
    await _cleanup_expired_claude_code_login_sessions()
    session = _claude_code_login_sessions.pop(request.request_id, None)
    if not session:
        return ClaudeCodeAuthCompleteResponse(
            success=False,
            status="expired",
            message="Claude Code authorization session expired or server reloaded. Start authorization again.",
        )
    try:
        await complete_claude_code_login(session, request.code)
    except ValueError as exc:
        _claude_code_login_sessions[request.request_id] = session
        return ClaudeCodeAuthCompleteResponse(success=False, status="pending", message=str(exc))
    except TimeoutError:
        return ClaudeCodeAuthCompleteResponse(success=False, status="failed", message="Claude Code authorization timed out. Start authorization again.")
    except RuntimeError as exc:
        return ClaudeCodeAuthCompleteResponse(success=False, status="failed", message=str(exc))

    status = await get_claude_code_status()
    if not status.available:
        return ClaudeCodeAuthCompleteResponse(
            success=False,
            status="failed",
            message=status.error or "Claude Code login completed, but Ragtime could not verify the CLI auth status.",
        )
    invalidate_settings_cache()
    return ClaudeCodeAuthCompleteResponse(success=True, status="connected", message="Claude Code connected successfully.")


@router.post(
    "/claude-code/auth/cancel",
    response_model=ClaudeCodeAuthCompleteResponse,
    tags=["Settings"],
)
async def cancel_claude_code_auth(request: ClaudeCodeAuthCancelRequest, _user: User = Depends(require_admin)):
    """Cancel a pending Claude Code CLI auth process."""
    session = _claude_code_login_sessions.pop(request.request_id, None)
    if session and session.process.returncode is None:
        session.process.kill()
        await session.process.wait()
    return ClaudeCodeAuthCompleteResponse(success=True, status="failed", message="Claude Code authorization cancelled.")


@router.post("/github-copilot/auth/clear", tags=["Settings"])
async def clear_copilot_auth(_user: User = Depends(require_admin)):
    """Clear stored GitHub Copilot auth credentials."""
    await repository.update_settings(
        {
            "github_copilot_access_token": "",
            "github_copilot_refresh_token": "",
            "github_copilot_oauth_refresh_token": "",
            "github_copilot_token_expires_at": None,
            "github_copilot_enterprise_url": "",
            "github_copilot_base_url": COPILOT_DEFAULT_BASE_URL,
        }
    )
    invalidate_settings_cache()
    return {"success": True, "message": "GitHub Copilot credentials cleared."}


@router.post("/openai-codex/auth/clear", tags=["Settings"])
async def clear_openai_codex_auth(_user: User = Depends(require_admin)):
    """Clear stored OpenAI Codex auth credentials."""
    await repository.update_settings(
        {
            "openai_codex_access_token": "",
            "openai_codex_refresh_token": "",
            "openai_codex_token_expires_at": None,
            "openai_codex_account_id": "",
            "openai_codex_base_url": OPENAI_CODEX_DEFAULT_BASE_URL,
        }
    )
    invalidate_settings_cache()
    return {"success": True, "message": "OpenAI Codex credentials cleared."}


def _group_models(models: List[LLMModel], provider: str) -> List[LLMModel]:
    """
    Group models into families and identify the latest version.
    Does NOT remove dated versions, but marks grouping metadata.
    """
    # Use the same logic as _assign_model_groups but for LLMModel
    for model in models:
        model.is_latest = False
        _enrich_model_metadata(model, provider)
        if model.group:
            continue
        mid = model.id.lower()
        provider_patterns = cast(
            list[tuple[str, Optional[str]]],
            MODEL_FAMILY_PATTERNS.get(provider, []),
        )
        found_group = False

        for pattern, group_name in provider_patterns:
            match = re.search(pattern, mid)
            if match:
                if group_name:
                    model.group = group_name
                elif match.lastindex:
                    model.group = _derive_group_label(
                        provider,
                        model.id.lower(),
                        match,
                    )
                found_group = True
                break

        if not found_group:
            model.group = f"Other {provider.title()}"
        if not model.model_family and model.group:
            model.model_family = model.group
        _set_model_selector_labels(model, provider)

    _mark_latest_models(models, provider)

    return models


def _derive_group_label(provider: str, model_id: str, match: re.Match[str]) -> str:
    """Build a group label from regex captures for dynamic family patterns."""
    capture = match.group(1)

    if provider in {"openai", "openai_codex", "github_copilot", "github_models", "openrouter"} and "gpt-" in model_id:
        return f"GPT-{capture}"

    if "claude-" in model_id and (match.lastindex or 0) >= 2:
        family = match.group(1)
        major = match.group(2)
        return f"Claude {family.title()} {major}"

    if "gemini-" in model_id:
        return f"Gemini {capture}"

    if provider == "ollama":
        return capture.title()

    return capture


def _latest_group_key(
    model: LLMModel | AvailableModel,
    fallback_provider: str,
) -> tuple[str, str, str]:
    model_provider = model.model_provider or (model.model_provider_label.lower().replace(" ", "_") if model.model_provider_label else "")
    host_provider = str(getattr(model, "provider", None) or fallback_provider)
    return (
        host_provider,
        model_provider,
        model.model_family or model.group or "",
    )


def _mark_latest_models(
    models: List[LLMModel] | List[AvailableModel],
    fallback_provider: str,
) -> None:
    grouped = defaultdict(list)
    for model in models:
        grouped[_latest_group_key(model, fallback_provider)].append(model)

    for group_models in grouped.values():
        candidates = [model for model in group_models if isinstance(model.freshness_rank, int)]
        if not candidates:
            continue

        candidates.sort(
            key=lambda model: (model.freshness_rank or 0, model.id.lower()),
            reverse=True,
        )
        if len(candidates) > 1 and candidates[0].freshness_rank == candidates[1].freshness_rank:
            continue
        candidates[0].is_latest = True


def _merge_model_metadata(primary: LLMModel, extra: LLMModel) -> LLMModel:
    """Merge duplicate model records while keeping the primary source authoritative."""
    merged = primary.model_copy(deep=True)

    if merged.created is None:
        merged.created = extra.created
    if merged.max_output_tokens is None:
        merged.max_output_tokens = extra.max_output_tokens
    if merged.context_limit is None:
        merged.context_limit = extra.context_limit
    if not merged.group:
        merged.group = extra.group
    if not merged.model_provider:
        merged.model_provider = extra.model_provider
    if not merged.model_provider_label:
        merged.model_provider_label = extra.model_provider_label
    if not merged.model_family:
        merged.model_family = extra.model_family
    if not merged.display_name:
        merged.display_name = extra.display_name
    if not merged.selector_label:
        merged.selector_label = extra.selector_label
    if not merged.host_provider_label:
        merged.host_provider_label = extra.host_provider_label
    if not merged.model_variant:
        merged.model_variant = extra.model_variant
    if merged.freshness_rank is None:
        merged.freshness_rank = extra.freshness_rank
    if not merged.name:
        merged.name = extra.name
    if not merged.capabilities:
        merged.capabilities = extra.capabilities
    if not merged.supported_endpoints:
        merged.supported_endpoints = extra.supported_endpoints
    if merged.reasoning_supported is None:
        merged.reasoning_supported = extra.reasoning_supported
    if merged.thinking_budget_supported is None:
        merged.thinking_budget_supported = extra.thinking_budget_supported
    if not merged.effort_levels:
        merged.effort_levels = extra.effort_levels

    return merged


def _assign_model_groups(models: List[AvailableModel]) -> List[AvailableModel]:
    """Assign UI group labels to models for better organization."""
    for model in models:
        model.is_latest = False
        if model.provider == "openai_compatible":
            model.group = model.group or _openai_compatible_provider_label(model.host_provider_label)
            _set_openai_compatible_selector_labels(model, model.host_provider_label)
            continue
        _enrich_model_metadata(model, model.provider)
        if model.group:
            continue
        mid = model.id.lower()
        provider_patterns = cast(
            list[tuple[str, Optional[str]]],
            MODEL_FAMILY_PATTERNS.get(model.provider, []),
        )
        found_group = False

        for pattern, group_name in provider_patterns:
            match = re.search(pattern, mid)
            if match:
                if group_name:
                    model.group = group_name
                elif match.lastindex:
                    model.group = _derive_group_label(
                        model.provider,
                        model.id.lower(),
                        match,
                    )
                found_group = True
                break

        if not found_group:
            model.group = f"Other {model.provider.title()}"
        if not model.model_family and model.group:
            model.model_family = model.group
        _set_model_selector_labels(model, model.provider)

    _mark_latest_models(models, "")

    return models


def _generic_available_model(model: LLMModel, provider_name: str | None = None) -> AvailableModel:
    """Preserve generic discovery metadata without legacy model-ID inference."""
    available = AvailableModel(
        id=model.id,
        name=model.name,
        provider="openai_compatible",
        context_limit=model.context_limit,
        max_output_tokens=model.max_output_tokens,
        context_limit_source=model.context_limit_source,
        output_limit_source=model.output_limit_source,
        tool_call_supported=model.tool_call_supported,
        group=model.group,
        model_provider=model.model_provider,
        model_provider_label=model.model_provider_label,
        model_family=model.model_family,
        display_name=model.display_name,
        selector_label=model.selector_label,
        host_provider_label=model.host_provider_label,
        model_variant=model.model_variant,
        freshness_rank=model.freshness_rank,
        created=model.created,
        capabilities=model.capabilities,
        supported_endpoints=model.supported_endpoints or ["/chat/completions"],
        reasoning_supported=model.reasoning_supported,
        thinking_budget_supported=model.thinking_budget_supported,
        effort_levels=model.effort_levels,
    )
    _set_openai_compatible_selector_labels(available, provider_name if provider_name is not None else model.host_provider_label)
    available.group = available.group or available.host_provider_label
    return available


@router.post("/llm/models", response_model=LLMModelsResponse, tags=["Settings"])
async def fetch_llm_models(request: LLMModelsRequest, _user: User = Depends(require_admin)):
    """
    Fetch available models from an LLM provider given a valid API key.

    Queries the provider's API and returns a list of available chat/completion models.
    """
    settings = await repository.get_settings()
    if normalize_provider_name(request.provider) == "openai_compatible":
        try:
            requested_url = normalize_base_url(request.base_url or settings.openai_compatible_base_url)
            saved_url = normalize_base_url(settings.openai_compatible_base_url) if settings.openai_compatible_base_url else ""
        except (CompatibleProviderError, ValueError) as exc:
            return LLMModelsResponse(success=False, message=str(exc))
        api_key = (
            request.api_key
            if "api_key" in request.model_fields_set
            else (settings.openai_compatible_api_key if requested_url and requested_url == saved_url else "")
        )
        try:
            models = await list_compatible_models(
                requested_url,
                api_key=api_key,
                catalog_provider=request.catalog_provider,
                model_limits=request.model_limits,
                force_refresh=True,
            )
        except CompatibleProviderError as exc:
            return LLMModelsResponse(success=False, message=str(exc))
        response_models = [
            LLMModel(
                id=model.id,
                name=model.name,
                context_limit=model.context_limit,
                max_output_tokens=model.max_output_tokens,
                context_limit_source=model.context_limit_source,
                output_limit_source=model.output_limit_source,
                tool_call_supported=model.tool_call_supported,
                supported_endpoints=["/chat/completions"],
            )
            for model in models
        ]
        provider_name = request.provider_name if request.provider_name is not None else getattr(settings, "openai_compatible_provider_name", "")
        for model in response_models:
            _set_openai_compatible_selector_labels(model, provider_name)
        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} model(s).",
            models=response_models,
            default_model=models[0].id if models else None,
        )
    result = await _fetch_llm_models_for_provider(
        request.provider,
        settings=settings,
        api_key=request.api_key,
        auth_mode=request.auth_mode,
        base_url=request.base_url,
        include_directory_models=request.include_directory_models,
        include_anthropic_models=request.include_anthropic_models,
        include_google_models=request.include_google_models,
    )
    if result is not None:
        if result.success:
            await ensure_model_metadata_loaded()
            result.models = _group_models(
                result.models,
                normalize_provider_name(request.provider),
            )
        return result
    return LLMModelsResponse(
        success=False,
        message=f"Unknown provider: {request.provider}. Supported: {', '.join(LLM_PROVIDER_NAMES)}",
    )


@router.get("/llm/model-catalog-providers", tags=["Settings"])
async def get_model_catalog_providers(_user: User = Depends(require_admin)) -> list[dict[str, str]]:
    """List the current models.dev providers usable as explicit catalog references."""
    return await list_catalog_providers()


def _merge_llm_model_results(primary: LLMModelsResponse, extra: LLMModelsResponse) -> LLMModelsResponse:
    """Merge model results by id while keeping primary metadata precedence."""
    if not primary.success and extra.success:
        return extra
    if primary.success and not extra.success:
        return primary
    if not primary.success and not extra.success:
        return primary

    merged: dict[str, LLMModel] = {m.id: m.model_copy(deep=True) for m in primary.models}
    for model in extra.models:
        existing = merged.get(model.id)
        if existing is None:
            merged[model.id] = model.model_copy(deep=True)
            continue
        merged[model.id] = _merge_model_metadata(existing, model)

    models = list(merged.values())
    models = _group_models(models, "github_copilot")
    models.sort(
        key=lambda m: (m.group or "", m.is_latest, m.created or 0, m.name.lower()),
        reverse=True,
    )

    return LLMModelsResponse(
        success=True,
        message=f"Found {len(models)} model(s).",
        models=models,
        default_model=primary.default_model or (models[0].id if models else None),
    )


async def _fetch_copilot_directory_models(
    include_anthropic: bool = False,
    include_google: bool = False,
) -> LLMModelsResponse:
    """Fetch known GitHub Copilot models from models.dev directory."""
    cache_key = f"copilot-directory:anthropic={int(include_anthropic)}:google={int(include_google)}"

    async def _fetch_uncached() -> LLMModelsResponse:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(
                    MODELS_DEV_API_URL,
                    headers={
                        "Accept": "application/json",
                        "User-Agent": "ragtime",
                    },
                )
                response.raise_for_status()

            payload = response.json()
            provider_payload = payload.get("github-copilot", {}) if isinstance(payload, dict) else {}
            models_obj = provider_payload.get("models", {}) if isinstance(provider_payload, dict) else {}
            if not isinstance(models_obj, dict):
                return LLMModelsResponse(
                    success=False,
                    message="models.dev github-copilot payload was malformed.",
                )

            models: list[LLMModel] = []
            for model_key, row in models_obj.items():
                if not isinstance(row, dict):
                    continue
                model_id = str(row.get("id") or model_key or "").strip()
                model_id = re.sub(r"/+", "/", model_id).lstrip("/")
                if not model_id:
                    continue

                model_id_l = model_id.lower()
                if not include_anthropic and ("claude" in model_id_l or "anthropic" in model_id_l):
                    continue
                if not include_google and ("gemini" in model_id_l or "google" in model_id_l):
                    continue

                output_modalities = row.get("modalities", {}).get("output")
                if isinstance(output_modalities, list) and output_modalities:
                    text_outputs = {str(x).lower() for x in output_modalities}
                    if "text" not in text_outputs:
                        continue

                output_limit = None
                if isinstance(row.get("limit"), dict):
                    limit_out = row.get("limit", {}).get("output")
                    if isinstance(limit_out, int):
                        output_limit = limit_out

                model = LLMModel(
                    id=model_id,
                    name=str(row.get("name") or model_id),
                    max_output_tokens=output_limit,
                )
                _enrich_model_metadata(model, "github_copilot", row)
                models.append(model)

            if not models:
                return LLMModelsResponse(
                    success=False,
                    message="No matching directory models found for the selected filters.",
                )

            models = _group_models(models, "github_copilot")
            models.sort(
                key=lambda m: (
                    m.group or "",
                    m.is_latest,
                    m.created or 0,
                    m.name.lower(),
                ),
                reverse=True,
            )
            return LLMModelsResponse(
                success=True,
                message=f"Found {len(models)} known Copilot model(s) from models.dev.",
                models=models,
                default_model=models[0].id if models else None,
            )
        except Exception as e:
            return LLMModelsResponse(
                success=False,
                message=f"Failed to fetch models.dev directory: {str(e)}",
            )

    return await _get_or_fetch_model_discovery(cache_key, _fetch_uncached)


async def _fetch_openai_models(api_key: str) -> LLMModelsResponse:
    """Fetch available models from OpenAI API."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            response.raise_for_status()

            data = response.json()
            models = []
            # Load fallback metadata before registering live provider limits so
            # a first cache load cannot replace the provider-reported values.
            await ensure_model_metadata_loaded()

            # Filter for chat-capable models using LiteLLM's function calling support
            for model in data.get("data", []):
                model_id = model.get("id", "")
                (
                    capabilities,
                    supported_endpoints,
                    reasoning_supported,
                    thinking_budget_supported,
                    effort_levels,
                ) = _extract_provider_capability_metadata(model)
                if supported_endpoints:
                    register_model_supported_endpoints(model_id, supported_endpoints)
                if reasoning_supported or thinking_budget_supported:
                    register_model_reasoning_capabilities(
                        model_id,
                        reasoning_supported=bool(reasoning_supported),
                        reasoning_effort_supported=bool(effort_levels or "reasoning_effort" in capabilities),
                        thinking_budget_supported=bool(thinking_budget_supported),
                    )
                if not reasoning_supported:
                    reasoning_supported = await supports_reasoning(model_id)
                if not effort_levels and await supports_reasoning_effort(model_id):
                    effort_levels = ["high"]
                if not supported_endpoints and reasoning_supported:
                    supported_endpoints = ["/responses"]
                    register_model_supported_endpoints(model_id, supported_endpoints)
                # Include GPT models suitable for chat (exclude embeddings, whisper, tts, dall-e, etc.)
                if model_id.startswith("gpt-") and not any(x in model_id for x in ["instruct", "vision", "realtime", "audio", "tts"]):
                    if supported_endpoints:
                        if not any(endpoint in {"/chat/completions", "chat/completions", "/responses", "responses"} for endpoint in supported_endpoints):
                            continue
                    elif not await supports_function_calling(model_id):
                        continue

                    output_limit = _extract_output_limit_from_model_row(model)
                    context_limit = _extract_context_limit_from_model_row(model)
                    if output_limit is not None:
                        update_model_output_limit(model_id, output_limit)
                    else:
                        output_limit = await get_output_limit(model_id)
                    if context_limit is not None:
                        update_model_limit(model_id, context_limit)
                    else:
                        context_limit = await get_context_limit(model_id)
                    models.append(
                        LLMModel(
                            id=model_id,
                            name=model_id,
                            created=model.get("created"),
                            context_limit=context_limit,
                            max_output_tokens=output_limit,
                            capabilities=capabilities or None,
                            supported_endpoints=supported_endpoints or None,
                            reasoning_supported=reasoning_supported,
                            thinking_budget_supported=thinking_budget_supported,
                            effort_levels=effort_levels or None,
                        )
                    )

            # Curate models to remove dated duplicates
            models = _group_models(models, "openai")

            # Sort: priority models first, then alphabetically
            # Priority sorting is now handled by is_latest flag for UI
            # Here we just ensure deterministic order or created time
            models.sort(key=lambda m: (m.group or "", m.is_latest, m.created or 0), reverse=True)

            return LLMModelsResponse(
                success=True,
                message=f"Found {len(models)} chat model(s).",
                models=models,
                default_model=(
                    OPENAI_DEFAULT_MODEL if OPENAI_DEFAULT_MODEL and any(m.id == OPENAI_DEFAULT_MODEL for m in models) else (models[0].id if models else None)
                ),
            )

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 401:
            return LLMModelsResponse(
                success=False,
                message="Invalid API key. Please check your OpenAI API key.",
            )
        return LLMModelsResponse(success=False, message=f"OpenAI API error: {e.response.status_code}")
    except httpx.TimeoutException:
        return LLMModelsResponse(success=False, message="Request to OpenAI timed out.")
    except Exception as e:
        return LLMModelsResponse(success=False, message=f"Failed to fetch OpenAI models: {str(e)}")


async def _fetch_openai_codex_models(settings: Any) -> LLMModelsResponse:
    """Fetch the live Codex subscription catalog."""
    token = await ensure_openai_codex_token_fresh(settings=settings, repository=repository)
    if not token:
        return LLMModelsResponse(
            success=False,
            message="OpenAI Codex is not authenticated. Connect OpenAI Codex to fetch subscription models.",
        )

    account_id = str(getattr(settings, "openai_codex_account_id", "") or "").strip()
    headers = {"Authorization": f"Bearer {token}"}
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id

    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            response = await client.get(
                OPENAI_CODEX_MODELS_ENDPOINT,
                params={"client_version": OPENAI_CODEX_MODELS_CLIENT_VERSION},
                headers=headers,
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("OpenAI Codex live model fetch failed: %s", e)
        return LLMModelsResponse(success=False, message=f"Failed to fetch OpenAI Codex models: {str(e)}")

    raw_models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(raw_models, list):
        return LLMModelsResponse(success=False, message="OpenAI Codex model response did not include a models list.")

    # Load fallback metadata before registering live provider limits so a first
    # cache load cannot replace the provider-reported values.
    await ensure_model_metadata_loaded()
    models: list[LLMModel] = []
    for raw_model in raw_models:
        if not isinstance(raw_model, dict):
            continue
        model_id = str(raw_model.get("slug") or "").strip()
        if not model_id:
            continue
        register_model_supported_endpoints(model_id, ["/responses"])
        register_model_reasoning_capabilities(
            model_id,
            reasoning_supported=True,
            reasoning_effort_supported=True,
        )
        output_limit = coerce_positive_int_metadata(raw_model.get("max_output_tokens")) or await get_output_limit(model_id)
        context_limit = (
            coerce_positive_int_metadata(raw_model.get("max_context_window"))
            or coerce_positive_int_metadata(raw_model.get("context_window"))
            or await get_context_limit(model_id)
        )
        if output_limit is not None:
            update_model_output_limit(model_id, output_limit)
        if context_limit is not None:
            update_model_limit(model_id, context_limit)
        capabilities = ["reasoning", "reasoning_effort"]
        input_modalities = raw_model.get("input_modalities")
        if isinstance(input_modalities, list) and any(str(value).strip().lower() == "image" for value in input_modalities):
            capabilities.append("image")
        if bool(raw_model.get("support_verbosity")):
            capabilities.append("verbosity")
        models.append(
            LLMModel(
                id=model_id,
                name=model_id,
                context_limit=context_limit,
                max_output_tokens=output_limit,
                capabilities=capabilities,
                supported_endpoints=["/responses"],
                reasoning_supported=True,
                effort_levels=["high"],
            )
        )

    if not models:
        return LLMModelsResponse(success=False, message="OpenAI Codex returned no chat models.")

    models = _group_models(models, "openai_codex")
    return LLMModelsResponse(
        success=True,
        message=f"Found {len(models)} OpenAI Codex model(s).",
        models=models,
        default_model=models[0].id if models else None,
    )


async def _fetch_claude_code_models() -> LLMModelsResponse:
    """Return the Claude Code subscription model catalog.

    Mirrors how OpenAI/OpenRouter models are fetched: query the provider's live
    ``/v1/models`` endpoint with the configured credential. The Claude Code
    subscription token authenticates against the same Anthropic endpoint used
    for API-key auth, but with a Bearer token plus the OAuth beta header. This
    returns exactly the models the subscription serves (Opus, Sonnet, Haiku, and
    any newly released Claude models) without a hand-curated list.

    """
    try:
        token_state = await ensure_claude_code_token_fresh(REQUEST_PATH_WAIT_SECONDS)
    except Exception:
        logger.warning("Claude Code token refresh check failed; continuing with the stored login", exc_info=True)
        token_state = ClaudeCodeTokenState.TRANSIENT
    if token_state is ClaudeCodeTokenState.EXPIRED:
        return LLMModelsResponse(success=False, message=CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE)

    token = await get_claude_code_oauth_token()
    if not token:
        if token_state is ClaudeCodeTokenState.TRANSIENT:
            return LLMModelsResponse(
                success=False,
                message="Claude Code token refresh is temporarily failing; it will retry shortly.",
            )
        return LLMModelsResponse(
            success=False,
            message="Claude Code is not authenticated. Run Claude Code login to fetch subscription models.",
        )

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                f"{ANTHROPIC_API_BASE}/v1/models",
                headers=build_claude_code_oauth_headers(token),
            )
            response.raise_for_status()
            models = await _build_anthropic_models_from_payload(response.json(), "claude_code")
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("Claude Code live model fetch failed: %s", e)
        return LLMModelsResponse(success=False, message=f"Failed to fetch Claude Code models: {str(e)}")

    if not models:
        return LLMModelsResponse(success=False, message="Claude Code returned no chat models.")

    return LLMModelsResponse(
        success=True,
        message=f"Found {len(models)} Claude Code model(s).",
        models=models,
        default_model=models[0].id if models else None,
    )


async def _build_anthropic_models_from_payload(data: dict[str, Any], provider: str) -> list[LLMModel]:
    """Build grouped LLMModel rows from an Anthropic /v1/models payload."""
    models: list[LLMModel] = []
    # Load fallback metadata before registering live provider limits so a first
    # cache load cannot replace the provider-reported values.
    await ensure_model_metadata_loaded()
    for model in data.get("data", []):
        model_id = model.get("id", "")
        if not model_id:
            continue
        display_name = model.get("display_name", model_id)
        (
            capabilities,
            supported_endpoints,
            reasoning_supported,
            thinking_budget_supported,
            effort_levels,
        ) = _extract_provider_capability_metadata(model)

        if supported_endpoints:
            register_model_supported_endpoints(model_id, supported_endpoints)
        if reasoning_supported or thinking_budget_supported:
            register_model_reasoning_capabilities(
                model_id,
                reasoning_supported=bool(reasoning_supported),
                reasoning_effort_supported=bool(effort_levels or "reasoning_effort" in capabilities),
                thinking_budget_supported=bool(thinking_budget_supported),
            )
        # All Claude models support function calling (chat capable)
        output_limit = coerce_positive_int_metadata(model.get("max_tokens")) or _extract_output_limit_from_model_row(model)
        context_limit = _extract_context_limit_from_model_row(model)
        if output_limit is not None:
            update_model_output_limit(model_id, output_limit)
        else:
            output_limit = await get_output_limit(model_id)
        if context_limit is not None:
            update_model_limit(model_id, context_limit)
        else:
            context_limit = await get_context_limit(model_id)
        models.append(
            LLMModel(
                id=model_id,
                name=display_name,
                created=None,
                context_limit=context_limit,
                max_output_tokens=output_limit,
                capabilities=capabilities or None,
                supported_endpoints=supported_endpoints or None,
                reasoning_supported=reasoning_supported,
                thinking_budget_supported=thinking_budget_supported,
                effort_levels=effort_levels or None,
            )
        )

    # Curate models to remove dated duplicates and sort alphabetically.
    models = _group_models(models, provider)
    models.sort(key=lambda m: (m.group or "", m.is_latest, m.id), reverse=True)
    return models


async def _fetch_anthropic_models(api_key: str) -> LLMModelsResponse:
    """Fetch available models from Anthropic API."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                f"{ANTHROPIC_API_BASE}/v1/models",
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            )
            response.raise_for_status()

            models = await _build_anthropic_models_from_payload(response.json(), "anthropic")

            return LLMModelsResponse(
                success=True,
                message=f"Found {len(models)} model(s).",
                models=models,
                default_model=(
                    ANTHROPIC_DEFAULT_MODEL
                    if ANTHROPIC_DEFAULT_MODEL and any(m.id == ANTHROPIC_DEFAULT_MODEL for m in models)
                    else (models[0].id if models else None)
                ),
            )

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 401:
            return LLMModelsResponse(
                success=False,
                message="Invalid API key. Please check your Anthropic API key.",
            )
        return LLMModelsResponse(success=False, message=f"Anthropic API error: {e.response.status_code}")
    except httpx.TimeoutException:
        return LLMModelsResponse(success=False, message="Request to Anthropic timed out.")
    except Exception as e:
        return LLMModelsResponse(success=False, message=f"Failed to fetch Anthropic models: {str(e)}")


async def _fetch_ollama_llm_models(base_url: str) -> LLMModelsResponse:
    """Fetch available models from Ollama server for LLM use."""
    try:
        # Check reachability first
        reachable, error_msg = await is_reachable(base_url)
        if not reachable:
            return LLMModelsResponse(
                success=False,
                message=error_msg or f"Cannot connect to Ollama server at {base_url}.",
            )

        # List all models (not just embedding models, since this is for LLM)
        ollama_models = await ollama_list_models(base_url, embeddings_only=False, include_dimensions=False)

        models = [LLMModel(id=m.name, name=m.name) for m in ollama_models]

        # Fetch details for each model to get context window and filter embeddings
        # We allow this to be "best effort" - if details fail, we just don't update limit
        embedding_model_ids: set[str] = set()
        try:
            # Create a client for reuse
            async with httpx.AsyncClient(timeout=10.0) as client:
                tasks = []
                for m in models:
                    # Mark as supporting function calling
                    update_model_function_calling(m.id, True)
                    tasks.append(get_model_details(m.id, base_url, client))

                # Run all detail fetches concurrently
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for idx, details in enumerate(results):
                    if isinstance(details, dict) and details:
                        capabilities = extract_capabilities(details)
                        models[idx].capabilities = capabilities or None
                        models[idx].reasoning_supported = True if "thinking" in capabilities else None
                        # Filter out embedding-only models (nomic-embed-text, etc.)
                        if is_embedding_capable(details, models[idx].id):
                            embedding_model_ids.add(models[idx].id)
                            continue

                        # Extract context length from Ollama API
                        # (architecture-agnostic via extract_effective_context_length)
                        ctx_len = extract_effective_context_length(details)

                        if ctx_len:
                            update_model_limit(models[idx].id, ctx_len)
                            models[idx].max_output_tokens = ctx_len
                            models[idx].context_limit = ctx_len
        except Exception as e:
            logger.warning(f"Failed to fetch Ollama model details: {e}")

        # Remove embedding-only models from the list
        if embedding_model_ids:
            models = [m for m in models if m.id not in embedding_model_ids]
            logger.debug(f"Filtered out {len(embedding_model_ids)} embedding-only Ollama model(s): {embedding_model_ids}")

        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )

    except Exception as e:
        return LLMModelsResponse(
            success=False,
            message=f"Failed to fetch Ollama models: {str(e)}",
        )


async def _fetch_llama_cpp_llm_models(base_url: str) -> LLMModelsResponse:
    """Fetch available chat models from a llama.cpp server."""
    try:
        normalized_base_url = llama_cpp.normalize_base_url(
            base_url,
            llama_cpp.DEFAULT_CHAT_BASE_URL,
        )
        discovered = await llama_cpp.list_chat_models(normalized_base_url)
        models = [
            LLMModel(
                id=model.id,
                name=model.name,
                created=model.created,
                context_limit=model.context_limit,
                max_output_tokens=model.context_limit,
                capabilities=model.capabilities,
                supported_endpoints=model.supported_endpoints,
            )
            for model in discovered
        ]
        for model in models:
            update_model_function_calling(model.id, True)
            if model.context_limit:
                update_model_limit(model.id, model.context_limit)
        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} llama.cpp model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )
    except Exception as e:
        return LLMModelsResponse(
            success=False,
            message=f"Failed to fetch llama.cpp models: {str(e)}",
        )


async def _fetch_lmstudio_llm_models(base_url: str, api_key: str | None = None) -> LLMModelsResponse:
    """Fetch available chat models from LM Studio native metadata."""
    try:
        normalized_base_url = lmstudio.normalize_base_url(
            base_url,
            lmstudio.DEFAULT_BASE_URL,
        )
        discovered = await lmstudio.list_chat_models(normalized_base_url, api_key=api_key)
        models = [
            LLMModel(
                id=model.id,
                name=model.name,
                context_limit=model.context_limit,
                max_output_tokens=model.context_limit,
                capabilities=model.capabilities,
                supported_endpoints=model.supported_endpoints,
                loaded=model.loaded,
                loaded_instances=model.loaded_instances,
                state=model.state,
                architecture=model.architecture,
                quantization=model.quantization,
                format=model.format,
            )
            for model in discovered
        ]
        for model in models:
            update_model_function_calling(model.id, True)
            if model.context_limit:
                update_model_limit(model.id, model.context_limit)
        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} LM Studio model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )
    except Exception as e:
        return LLMModelsResponse(
            success=False,
            message=f"Failed to fetch LM Studio models: {str(e)}",
        )


async def _fetch_omlx_llm_models(base_url: str, api_key: str | None = None) -> LLMModelsResponse:
    """Fetch available chat models from oMLX OpenAI-compatible metadata."""
    try:
        normalized_base_url = omlx.normalize_base_url(
            base_url,
            omlx.DEFAULT_BASE_URL,
        )
        discovered = await omlx.list_chat_models(normalized_base_url, api_key=api_key)
        models = [
            LLMModel(
                id=model.id,
                name=model.name,
                context_limit=model.context_limit,
                max_output_tokens=model.context_limit,
                capabilities=model.capabilities,
                supported_endpoints=model.supported_endpoints,
            )
            for model in discovered
        ]
        for model in models:
            update_model_function_calling(model.id, True)
            if model.context_limit:
                update_model_limit(model.id, model.context_limit)
        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} oMLX model(s).",
            models=models,
            default_model=models[0].id if models else None,
        )
    except Exception as e:
        return LLMModelsResponse(
            success=False,
            message=f"Failed to fetch oMLX models: {str(e)}",
        )


class LmStudioModelLoadRequest(BaseModel):
    """Request to load an LM Studio model through the native API."""

    base_url: str = Field(default="", description="LM Studio base URL")
    model: str = Field(..., description="LM Studio model key to load")
    context_length: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional context length to use when loading the model",
    )


class LmStudioModelUnloadRequest(BaseModel):
    """Request to unload an LM Studio model instance."""

    base_url: str = Field(default="", description="LM Studio base URL")
    instance_id: str = Field(default="", description="Loaded LM Studio instance id")
    model: str = Field(
        default="",
        description="Optional model key; the first loaded instance is used when instance_id is omitted",
    )


class LmStudioModelActionResponse(BaseModel):
    """Response for LM Studio load/unload actions."""

    success: bool
    message: str
    data: Optional[dict[str, Any]] = None


def _extract_lmstudio_instance_id(instance: dict[str, Any]) -> str:
    for key in ("instance_id", "identifier", "id", "model_identifier"):
        value = str(instance.get(key) or "").strip()
        if value:
            return value
    return ""


@router.post(
    "/lmstudio/models/load",
    response_model=LmStudioModelActionResponse,
    tags=["Settings"],
)
async def load_lmstudio_model(
    request: LmStudioModelLoadRequest,
    _user: User = Depends(require_admin),
):
    """Load an LM Studio model using the native model-management API."""
    base_url = lmstudio.normalize_base_url(request.base_url, lmstudio.DEFAULT_BASE_URL)
    settings = await repository.get_settings()
    api_key = str(settings.lmstudio_api_key or "") or None
    try:
        data = await lmstudio.load_model(
            base_url,
            request.model,
            context_length=request.context_length,
            api_key=api_key,
        )
        return LmStudioModelActionResponse(
            success=True,
            message=f"LM Studio model '{request.model}' load requested.",
            data=data,
        )
    except Exception as e:
        return LmStudioModelActionResponse(
            success=False,
            message=f"Failed to load LM Studio model: {str(e)}",
        )


@router.post(
    "/lmstudio/models/unload",
    response_model=LmStudioModelActionResponse,
    tags=["Settings"],
)
async def unload_lmstudio_model(
    request: LmStudioModelUnloadRequest,
    _user: User = Depends(require_admin),
):
    """Unload LM Studio model instance(s) using the native API.

    If ``instance_id`` is provided, unload that single instance. Otherwise unload
    every currently-loaded instance for the given model so the UI's load/unload
    toggle reflects reality after one click (LM Studio can have multiple
    instances of the same model loaded simultaneously).
    """
    base_url = lmstudio.normalize_base_url(request.base_url, lmstudio.DEFAULT_BASE_URL)
    settings = await repository.get_settings()
    api_key = str(settings.lmstudio_api_key or "") or None
    explicit_instance_id = request.instance_id.strip()
    target_model = request.model.strip()

    instance_ids: list[str] = []
    if explicit_instance_id:
        instance_ids = [explicit_instance_id]
    elif target_model:
        try:
            for model in await lmstudio.list_native_models(base_url, api_key=api_key):
                if model.id != target_model:
                    continue
                for instance in model.loaded_instances:
                    candidate = _extract_lmstudio_instance_id(instance)
                    if candidate:
                        instance_ids.append(candidate)
                break
        except Exception as e:
            return LmStudioModelActionResponse(
                success=False,
                message=f"Failed to inspect loaded LM Studio models: {str(e)}",
            )

    if not instance_ids:
        return LmStudioModelActionResponse(
            success=False,
            message="LM Studio unload requires a loaded instance id.",
        )

    unloaded: list[str] = []
    last_data: dict[str, Any] = {}
    try:
        for inst_id in instance_ids:
            last_data = await lmstudio.unload_model(base_url, inst_id, api_key=api_key)
            unloaded.append(inst_id)
    except Exception as e:
        return LmStudioModelActionResponse(
            success=False,
            message=(f"Failed to unload LM Studio model after unloading {len(unloaded)} of {len(instance_ids)} instance(s): {str(e)}"),
            data={"unloaded": unloaded},
        )

    summary = (
        f"LM Studio instance '{unloaded[0]}' unload requested."
        if len(unloaded) == 1
        else f"Unloaded {len(unloaded)} LM Studio instance(s): {', '.join(unloaded)}."
    )
    return LmStudioModelActionResponse(
        success=True,
        message=summary,
        data={"unloaded": unloaded, "last": last_data},
    )


def _extract_context_limit_from_model_row(row: dict[str, Any]) -> int | None:
    """Extract context-window token limit from provider model metadata payloads."""

    context_window_keys = [
        "context_limit",
        "context_window",
        "context_window_tokens",
        "context_length",
        "max_context_tokens",
        "max_context_window_tokens",
    ]

    input_budget_keys = [
        "max_input_tokens",
        "max_prompt_tokens",
        "input_tokens",
    ]

    capabilities_obj = row.get("capabilities")
    if isinstance(capabilities_obj, dict):
        capabilities_limits = capabilities_obj.get("limits")
        if isinstance(capabilities_limits, dict):
            for key in context_window_keys:
                parsed = coerce_positive_int_metadata(capabilities_limits.get(key))
                if parsed is not None:
                    return parsed
            for key in input_budget_keys:
                parsed = coerce_positive_int_metadata(capabilities_limits.get(key))
                if parsed is not None:
                    return parsed

    limits_obj = row.get("limits")
    if isinstance(limits_obj, dict):
        for key in context_window_keys:
            parsed = coerce_positive_int_metadata(limits_obj.get(key))
            if parsed is not None:
                return parsed
        for key in input_budget_keys:
            parsed = coerce_positive_int_metadata(limits_obj.get(key))
            if parsed is not None:
                return parsed

    for key in context_window_keys:
        parsed = coerce_positive_int_metadata(row.get(key))
        if parsed is not None:
            return parsed

    for key in input_budget_keys:
        parsed = coerce_positive_int_metadata(row.get(key))
        if parsed is not None:
            return parsed

    return None


def _extract_output_limit_from_model_row(row: dict[str, Any]) -> int | None:
    """Extract output-token limit from provider model metadata payloads."""

    keys = ["max_output_tokens", "output_tokens"]

    capabilities_obj = row.get("capabilities")
    if isinstance(capabilities_obj, dict):
        capabilities_limits = capabilities_obj.get("limits")
        if isinstance(capabilities_limits, dict):
            for key in keys:
                parsed = coerce_positive_int_metadata(capabilities_limits.get(key))
                if parsed is not None:
                    return parsed

    limits_obj = row.get("limits")
    if isinstance(limits_obj, dict):
        for key in keys:
            parsed = coerce_positive_int_metadata(limits_obj.get(key))
            if parsed is not None:
                return parsed

    for key in keys:
        parsed = coerce_positive_int_metadata(row.get(key))
        if parsed is not None:
            return parsed

    return None


def _extract_provider_capability_metadata(
    row: dict[str, Any],
) -> tuple[list[str], list[str], bool | None, bool | None, list[str]]:
    """Extract normalized capability metadata from provider model payloads."""

    capabilities_out: list[str] = []
    supported_endpoints_out: list[str] = []
    reasoning_supported: bool | None = None
    thinking_budget_supported: bool | None = None
    effort_levels: list[str] = []
    model_id = str(row.get("id") or row.get("name") or row.get("model") or "").strip()
    image_input_supported = False

    supported_endpoints_out = openrouter.supported_endpoints_list(row)
    if openrouter.input_modalities(row) & openrouter.VISION_INPUT_TOKENS:
        image_input_supported = True

    capabilities_obj = row.get("capabilities")
    if isinstance(capabilities_obj, list):
        capabilities_out = [str(item).lower() for item in capabilities_obj]
        if "reasoning" in capabilities_out or "reasoning_effort" in capabilities_out:
            reasoning_supported = True
        if "thinking_budget" in capabilities_out:
            thinking_budget_supported = True
    elif isinstance(capabilities_obj, dict):
        supports_obj = capabilities_obj.get("supports")
        if isinstance(supports_obj, list):
            capabilities_out = [str(flag).lower() for flag in supports_obj]
        elif isinstance(supports_obj, dict):
            capabilities_out = [str(flag).lower() for flag, enabled in supports_obj.items() if enabled]
            reasoning_effort_value = supports_obj.get("reasoning_effort")
            if isinstance(reasoning_effort_value, list):
                effort_levels.extend(str(level).lower() for level in reasoning_effort_value if level)

        thinking_obj = capabilities_obj.get("thinking")
        if isinstance(thinking_obj, dict):
            if thinking_obj.get("supported") is True:
                reasoning_supported = True

            thinking_types = thinking_obj.get("types")
            if isinstance(thinking_types, dict):
                enabled_obj = thinking_types.get("enabled")
                if isinstance(enabled_obj, dict) and enabled_obj.get("supported") is True:
                    thinking_budget_supported = True
                elif enabled_obj is True:
                    thinking_budget_supported = True

        effort_obj = capabilities_obj.get("effort")
        if isinstance(effort_obj, dict):
            if effort_obj.get("supported") is True:
                reasoning_supported = True
            for key, value in effort_obj.items():
                if key == "supported":
                    continue
                if isinstance(value, dict) and value.get("supported") is True:
                    effort_levels.append(str(key).lower())
                elif value is True:
                    effort_levels.append(str(key).lower())

        if capabilities_out:
            if "reasoning" in capabilities_out or "reasoning_effort" in capabilities_out:
                reasoning_supported = True
            if "thinking_budget" in capabilities_out:
                thinking_budget_supported = True

    effort_levels = [level for level in effort_levels if level]
    if effort_levels:
        reasoning_supported = True
    if image_input_supported:
        if "image_input" not in capabilities_out:
            capabilities_out.append("image_input")
        if model_id:
            register_model_image_input_capability(model_id, True)

    return (
        capabilities_out,
        supported_endpoints_out,
        reasoning_supported,
        thinking_budget_supported,
        effort_levels,
    )


def _is_selectable_provider_model(row: dict[str, Any]) -> bool:
    """Return whether a provider model row should be shown to users."""
    if row.get("model_picker_enabled") is False:
        return False

    capabilities = row.get("capabilities")
    if isinstance(capabilities, dict):
        model_type = str(capabilities.get("type") or "").strip().lower()
        if model_type and model_type not in {"chat", "completion"}:
            return False

    return True


async def _fetch_github_copilot_models(
    access_token: str,
    base_url: str = COPILOT_DEFAULT_BASE_URL,
    *,
    force_refresh: bool = False,
) -> LLMModelsResponse:
    """Fetch available models from GitHub Copilot API."""
    normalized_base = (base_url or COPILOT_DEFAULT_BASE_URL).rstrip("/")
    cache_key = f"copilot-models:base={normalized_base}:token={_copilot_token_fingerprint(access_token)}"

    def _normalize_model_id(raw_id: str) -> str:
        model_id = raw_id.strip()
        model_id = re.sub(r"/+", "/", model_id)
        if "/" in model_id:
            # GitHub Models catalog uses publisher-prefixed IDs like
            # "openai/gpt-4.1". Copilot/OpenAI-compatible chat APIs use
            # the model slug itself.
            model_id = model_id.split("/", 1)[1]
        # Some catalog payloads may include double-slash forms like
        # "anthropic//claude-haiku-4.5"; ensure we never surface "/model".
        model_id = model_id.lstrip("/")
        return model_id

    def _extract_model_rows(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, dict):
            data = payload.get("data", payload)
            if isinstance(data, list):
                return [row for row in data if isinstance(row, dict)]
            return []
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        return []

    async def _fetch_uncached() -> LLMModelsResponse:
        endpoint_specs: list[tuple[str, dict[str, str]]] = [
            (
                f"{normalized_base}/models",
                build_copilot_headers(access_token=access_token),
            ),
        ]

        models_by_id: dict[str, LLMModel] = {}
        successful_sources = 0
        last_error: Optional[str] = None

        for url, headers in endpoint_specs:
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.get(
                        url,
                        headers=headers,
                    )

                    if response.status_code in (401, 403):
                        return LLMModelsResponse(
                            success=False,
                            message="GitHub Copilot authorization failed. Please reconnect GitHub Copilot.",
                        )
                    if response.status_code == 404:
                        last_error = f"Endpoint not found at {url}"
                        continue

                    response.raise_for_status()
                    payload = response.json()
                    rows = _extract_model_rows(payload)
                    if not rows:
                        continue

                    successful_sources += 1
                    for row in rows:
                        if not _is_selectable_provider_model(row):
                            continue

                        raw_id = str(row.get("id", "")).strip()
                        if not raw_id:
                            continue

                        model_id = _normalize_model_id(raw_id)
                        if not model_id:
                            continue

                        # Skip obvious non-chat models.
                        if "embedding" in model_id.lower():
                            continue
                        output_modalities = row.get("supported_output_modalities")
                        if isinstance(output_modalities, list) and output_modalities:
                            if "text" not in [str(m).lower() for m in output_modalities]:
                                continue

                        model_name = str(row.get("name") or model_id)
                        output_limit = _extract_output_limit_from_model_row(row)
                        context_limit = _extract_context_limit_from_model_row(row)
                        if not isinstance(output_limit, int):
                            output_limit = await get_output_limit(model_id)
                        else:
                            update_model_output_limit(model_id, output_limit)
                        if isinstance(context_limit, int):
                            update_model_limit(model_id, context_limit)
                        else:
                            context_limit = await get_context_limit(model_id)

                        existing = models_by_id.get(model_id)
                        created = row.get("created") if isinstance(row.get("created"), int) else None
                        (
                            capabilities,
                            supported_endpoints,
                            reasoning_supported,
                            thinking_budget_supported,
                            effort_levels,
                        ) = _extract_provider_capability_metadata(row)
                        candidate = LLMModel(
                            id=model_id,
                            name=model_name,
                            created=created,
                            max_output_tokens=output_limit,
                            context_limit=context_limit,
                            capabilities=capabilities or None,
                            supported_endpoints=supported_endpoints or None,
                            reasoning_supported=reasoning_supported,
                            thinking_budget_supported=thinking_budget_supported,
                            effort_levels=effort_levels or None,
                        )

                        # Cache supported API endpoints so the LLM builder
                        # knows when to use the Responses API.
                        if supported_endpoints:
                            register_model_supported_endpoints(model_id, supported_endpoints)

                        # Cache reasoning capability hints from Copilot model metadata.
                        if reasoning_supported or thinking_budget_supported:
                            register_model_reasoning_capabilities(
                                model_id,
                                reasoning_supported=bool(reasoning_supported),
                                reasoning_effort_supported=bool(effort_levels or "reasoning_effort" in capabilities),
                                thinking_budget_supported=bool(thinking_budget_supported),
                            )

                        # Prefer entries that include richer token limit metadata.
                        if existing is None:
                            models_by_id[model_id] = candidate
                        elif existing.max_output_tokens is None and candidate.max_output_tokens is not None:
                            models_by_id[model_id] = candidate
            except Exception as e:
                last_error = str(e)

        if models_by_id and successful_sources > 0:
            models = _group_models(list(models_by_id.values()), "github_copilot")
            models.sort(
                key=lambda m: (
                    m.group or "",
                    m.is_latest,
                    m.created or 0,
                    m.name.lower(),
                ),
                reverse=True,
            )
            return LLMModelsResponse(
                success=True,
                message=f"Found {len(models)} model(s) from {successful_sources} source(s).",
                models=models,
                default_model=models[0].id if models else None,
            )

        return LLMModelsResponse(
            success=False,
            message=f"Failed to fetch GitHub Copilot models: {last_error or 'unknown error'}",
        )

    return await _get_or_fetch_model_discovery(
        cache_key,
        _fetch_uncached,
        force_refresh=force_refresh,
    )


async def _fetch_github_models_catalog(github_token: str) -> LLMModelsResponse:
    """Fetch available models from GitHub Models catalog."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                GITHUB_MODELS_CATALOG_URL,
                headers={
                    "Authorization": f"Bearer {github_token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "ragtime",
                },
            )

        if response.status_code in (401, 403):
            return LLMModelsResponse(
                success=False,
                message="GitHub Models authorization failed. Reconnect GitHub auth and ensure model access is enabled.",
            )

        response.raise_for_status()
        payload = response.json()
        rows = payload if isinstance(payload, list) else []

        models: list[LLMModel] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if not _is_selectable_provider_model(row):
                continue

            model_id = str(row.get("id", "")).strip()
            model_id = re.sub(r"/+", "/", model_id).lstrip("/")
            if not model_id:
                continue
            if "embedding" in model_id.lower():
                continue

            output_modalities = row.get("supported_output_modalities")
            if isinstance(output_modalities, list) and output_modalities:
                if "text" not in [str(m).lower() for m in output_modalities]:
                    continue

            (
                capabilities,
                supported_endpoints,
                reasoning_supported,
                thinking_budget_supported,
                effort_levels,
            ) = _extract_provider_capability_metadata(row)

            if supported_endpoints:
                register_model_supported_endpoints(model_id, supported_endpoints)
            if reasoning_supported or thinking_budget_supported:
                register_model_reasoning_capabilities(
                    model_id,
                    reasoning_supported=bool(reasoning_supported),
                    reasoning_effort_supported=bool(effort_levels or "reasoning_effort" in capabilities),
                    thinking_budget_supported=bool(thinking_budget_supported),
                )

            model_name = str(row.get("name") or model_id)
            output_limit = _extract_output_limit_from_model_row(row)
            context_limit = _extract_context_limit_from_model_row(row)
            if not isinstance(output_limit, int):
                short_id = model_id.split("/", 1)[1] if "/" in model_id else model_id
                output_limit = await get_output_limit(short_id)
            else:
                short_id = model_id.split("/", 1)[1] if "/" in model_id else model_id
                update_model_output_limit(short_id, output_limit)
            short_id = model_id.split("/", 1)[1] if "/" in model_id else model_id
            if isinstance(context_limit, int):
                update_model_limit(short_id, context_limit)
            else:
                context_limit = await get_context_limit(short_id)

            models.append(
                LLMModel(
                    id=model_id,
                    name=model_name,
                    created=(row.get("created") if isinstance(row.get("created"), int) else None),
                    max_output_tokens=output_limit,
                    context_limit=context_limit,
                    capabilities=capabilities or None,
                    supported_endpoints=supported_endpoints or None,
                    reasoning_supported=reasoning_supported,
                    thinking_budget_supported=thinking_budget_supported,
                    effort_levels=effort_levels or None,
                )
            )

        if not models:
            return LLMModelsResponse(
                success=False,
                message="GitHub Models catalog returned no chat-capable models for this account.",
            )

        models = _group_models(models, "github_models")
        models.sort(
            key=lambda m: (m.group or "", m.is_latest, m.created or 0, m.name.lower()),
            reverse=True,
        )
        return LLMModelsResponse(
            success=True,
            message=f"Found {len(models)} model(s) from GitHub Models catalog.",
            models=models,
            default_model=models[0].id if models else None,
        )
    except httpx.HTTPStatusError as e:
        return LLMModelsResponse(
            success=False,
            message=f"GitHub Models API error: {e.response.status_code}",
        )
    except Exception as e:
        return LLMModelsResponse(
            success=False,
            message=f"Failed to fetch GitHub Models catalog: {str(e)}",
        )


# =============================================================================
# Conversation/Chat Endpoints
# =============================================================================


@router.get("/chat/available-models", response_model=AvailableModelsResponse, tags=["Chat"])
async def get_available_chat_models() -> AvailableModelsResponse:
    """
    Get all available models from configured LLM providers.

    Returns models from configured providers (OpenAI, Anthropic, OpenRouter, Ollama, GitHub Copilot).
    Provider fetches run in parallel to avoid blocking the event loop when one provider is slow.
    """
    if desktop_launch() is not None:
        from ragtime.desktop_providers import desktop_available_models

        return await desktop_available_models()

    # Kick off Copilot refresh in the background to avoid blocking model
    # discovery when another request is already refreshing.
    with track_operation("available_models.copilot_preflight"):
        await ensure_copilot_token_fresh(mode="background")

    with track_operation("available_models.settings"):
        app_settings = await repository.get_settings()
    if not app_settings:
        return AvailableModelsResponse(
            copilot_refresh_in_progress=is_copilot_token_refresh_in_progress(),
            models_loading=await _is_model_discovery_loading(),
        )

    cache_key = _available_models_cache_key(app_settings)
    if not cache_key:
        with track_operation("available_models.cache.empty_key"):
            return await _build_available_models_response(app_settings)
    if not bool(getattr(app_settings, "available_models_cache_enabled", True)):
        with track_operation("available_models.cache.disabled"):
            return await _build_available_models_response(app_settings)
    return await _get_or_build_available_models(
        cache_key,
        lambda: _build_available_models_response(app_settings),
        lambda: _available_models_cache_key(app_settings),
    )


@router.get("/chat/model-preferences", response_model=ModelPreferenceResponse, tags=["Chat"])
async def get_chat_model_preferences(
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    if workspace_id:
        await _assert_workspace_access(workspace_id, user, "viewer")
    app_settings = await repository.get_settings()
    return await _build_chat_model_preferences_response(
        user_id=user.id,
        workspace_id=workspace_id,
        app_settings=app_settings,
    )


@router.put("/chat/model-preferences", response_model=ModelPreferenceResponse, tags=["Chat"])
async def put_chat_model_preferences(
    request: ModelPreferenceRequest,
    user: User = Depends(get_current_user),
):
    if request.workspace_id:
        await _assert_workspace_access(request.workspace_id, user, "viewer")

    model_preferences = _get_model_preferences_module()
    canonical_model = None
    if request.default_chat_model is not None:
        canonical_model = await _validate_and_canonicalize_model_preference_identifier(request.default_chat_model)

    if request.workspace_id:
        await model_preferences.set_workspace_user_default_model(user.id, request.workspace_id, canonical_model)
    else:
        await model_preferences.set_user_default_model(user.id, canonical_model)

    app_settings = await repository.get_settings()
    return await _build_chat_model_preferences_response(
        user_id=user.id,
        workspace_id=request.workspace_id,
        app_settings=app_settings,
    )


@timed_operation("available_models.build")
async def _build_available_models_response(app_settings: AppSettings) -> AvailableModelsResponse:
    all_models: List[AvailableModel] = []
    default_model = None
    provider_states: dict[str, ProviderModelState] = {
        "openai": ProviderModelState(provider="openai"),
        "openai_codex": ProviderModelState(provider="openai_codex"),
        "anthropic": ProviderModelState(provider="anthropic"),
        "claude_code": ProviderModelState(provider="claude_code"),
        "openrouter": ProviderModelState(provider="openrouter"),
        "ollama": ProviderModelState(provider="ollama"),
        "llama_cpp": ProviderModelState(provider="llama_cpp"),
        "lmstudio": ProviderModelState(provider="lmstudio"),
        "omlx": ProviderModelState(provider="omlx"),
        "github_copilot": ProviderModelState(provider="github_copilot"),
        "openai_compatible": ProviderModelState(provider="openai_compatible"),
    }

    # --- Build parallel fetch tasks for each configured provider ---
    tasks: list[asyncio.Task] = []

    if app_settings.openai_api_key and len(app_settings.openai_api_key) > 10:
        provider_states["openai"].configured = True
        provider_states["openai"].connected = True
        tasks.append(asyncio.create_task(_safe_fetch_llm_models_task("openai", _fetch_openai_models(app_settings.openai_api_key))))

    openai_codex_token = (app_settings.openai_codex_access_token or "").strip()
    openai_codex_refresh = (app_settings.openai_codex_refresh_token or "").strip()
    if openai_codex_token or openai_codex_refresh:
        provider_states["openai_codex"].configured = True
        provider_states["openai_codex"].connected = bool(openai_codex_token or openai_codex_refresh)
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "openai_codex",
                    _fetch_openai_codex_models(app_settings),
                )
            )
        )

    if app_settings.anthropic_api_key and len(app_settings.anthropic_api_key) > 10:
        provider_states["anthropic"].configured = True
        provider_states["anthropic"].connected = True
        tasks.append(asyncio.create_task(_safe_fetch_llm_models_task("anthropic", _fetch_anthropic_models(app_settings.anthropic_api_key))))

    if (app_settings.openai_compatible_base_url or "").strip():
        provider_states["openai_compatible"].configured = True
        provider_states["openai_compatible"].connected = True
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "openai_compatible",
                    _fetch_llm_models_for_provider_safe("openai_compatible", settings=app_settings),
                )
            )
        )

    openrouter_api_key = resolve_provider_api_key(app_settings, "openrouter", "llm") or ""
    if openrouter_api_key and len(openrouter_api_key) > 10:
        provider_states["openrouter"].configured = True
        provider_states["openrouter"].connected = True
        tasks.append(asyncio.create_task(_safe_fetch_llm_models_task("openrouter", _fetch_openrouter_models(openrouter_api_key))))

    ollama_url = getattr(app_settings, "llm_ollama_base_url", "") or ""
    if not ollama_url or ollama_url == "http://localhost:11434":
        ollama_url = getattr(app_settings, "ollama_base_url", "") or ""
    if ollama_url:
        provider_states["ollama"].configured = True
        provider_states["ollama"].connected = True
        tasks.append(asyncio.create_task(_safe_fetch_llm_models_task("ollama", _fetch_ollama_llm_models(ollama_url))))

    llama_cpp_url = _resolve_llama_cpp_chat_base_url(app_settings)
    if llama_cpp_url:
        provider_states["llama_cpp"].configured = True
        provider_states["llama_cpp"].connected = True
        tasks.append(asyncio.create_task(_safe_fetch_llm_models_task("llama_cpp", _fetch_llama_cpp_llm_models(llama_cpp_url))))

    lmstudio_url = _resolve_lmstudio_chat_base_url(app_settings)
    if lmstudio_url:
        provider_states["lmstudio"].configured = True
        provider_states["lmstudio"].connected = True
        _lmstudio_api_key = str(getattr(app_settings, "lmstudio_api_key", "") or "") or None
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "lmstudio",
                    _fetch_lmstudio_llm_models(lmstudio_url, api_key=_lmstudio_api_key),
                )
            )
        )

    with track_operation("available_models.claude_code_status"):
        claude_code_status = await get_claude_code_status()
    provider_states["claude_code"].configured = claude_code_status.installed or claude_code_status.has_oauth_token
    provider_states["claude_code"].connected = claude_code_status.available
    if claude_code_status.available:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "claude_code",
                    _fetch_claude_code_models(),
                )
            )
        )
    elif provider_states["claude_code"].configured:
        provider_states["claude_code"].error = (
            claude_code_status.error or "Claude Code CLI is not authenticated. Run claude login or provide CLAUDE_CODE_OAUTH_TOKEN."
        )

    omlx_url = _resolve_omlx_chat_base_url(app_settings)
    if omlx_url:
        provider_states["omlx"].configured = True
        provider_states["omlx"].connected = True
        _omlx_api_key = str(getattr(app_settings, "omlx_api_key", "") or "") or None
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "omlx",
                    _fetch_omlx_llm_models(omlx_url, api_key=_omlx_api_key),
                )
            )
        )

    github_models_token = (app_settings.github_models_api_token or "").strip()
    github_copilot_token = (app_settings.github_copilot_access_token or "").strip()
    github_refresh_token = (app_settings.github_copilot_refresh_token or "").strip()
    github_auth_mode, github_auth_error = _resolve_github_auth_mode(app_settings)
    provider_states["github_copilot"].loading = is_copilot_token_refresh_in_progress()
    if github_auth_error:
        provider_states["github_copilot"].configured = bool(github_models_token or github_copilot_token or github_refresh_token)
        provider_states["github_copilot"].connected = False
        provider_states["github_copilot"].error = github_auth_error
        logger.warning("Skipping GitHub model discovery: %s", github_auth_error)
    elif github_auth_mode == "pat" and github_models_token:
        provider_states["github_copilot"].configured = True
        provider_states["github_copilot"].connected = True
        tasks.append(asyncio.create_task(_safe_fetch_llm_models_task("github_copilot", _fetch_github_models_catalog(github_models_token))))
    elif github_auth_mode == "oauth" and (github_copilot_token or github_refresh_token):
        provider_states["github_copilot"].configured = True
        provider_states["github_copilot"].connected = bool(github_copilot_token and len(github_copilot_token) > 10)
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "github_copilot",
                    _fetch_github_provider_models(
                        provider="github_copilot",
                        settings=app_settings,
                        include_directory_models=True,
                        include_anthropic_models=True,
                        include_google_models=True,
                    ),
                )
            )
        )

    # --- Await all provider fetches in parallel ---
    results: list[tuple[str, LLMModelsResponse]] = []
    successful_discovery_providers: set[str] = set()
    if tasks:
        with track_operation("available_models.provider_gather"):
            results = await asyncio.gather(*tasks)

    # --- Process results in stable order ---
    for provider_key, result in results:
        normalized_provider = _normalize_provider_alias(provider_key)
        state = provider_states.get(normalized_provider)

        if not result.success:
            if state:
                state.available = False
                state.error = state.error or result.message
                if any(code in (result.message or "") for code in ["401", "403"]):
                    state.connected = False
            continue

        successful_discovery_providers.add(normalized_provider)

        if state:
            state.available = bool(result.models)
            state.error = None if state.available else result.message
            if state.configured:
                state.connected = True

        for m in result.models:
            if provider_key == "openai_compatible":
                all_models.append(_generic_available_model(m))
                continue
            if provider_key == "github_copilot":
                # For PAT-mode catalog models, strip publisher prefix for context lookup
                context_model_id = m.id.split("/", 1)[1] if github_auth_mode == "pat" and "/" in m.id else m.id
            else:
                context_model_id = m.id

            resolved_supported_endpoints = m.supported_endpoints
            if not resolved_supported_endpoints:
                if await requires_responses_api(context_model_id):
                    resolved_supported_endpoints = ["/responses"]
                elif await supports_responses_api(context_model_id):
                    resolved_supported_endpoints = [
                        "/chat/completions",
                        "/responses",
                    ]

            all_models.append(
                # Prefer provider-reported limits when available.
                # For Ollama, the model detail endpoint remains the source of truth.
                # For other providers, fall back to shared model-limits lookup.
                AvailableModel(
                    id=m.id,
                    name=m.name,
                    provider=provider_key,
                    context_limit=(
                        m.context_limit or 8192
                        if provider_key in LOCAL_LLM_PROVIDER_NAMES
                        else (m.context_limit if isinstance(m.context_limit, int) and m.context_limit > 0 else await get_context_limit(context_model_id))
                    ),
                    max_output_tokens=m.max_output_tokens,
                    context_limit_source=m.context_limit_source,
                    output_limit_source=m.output_limit_source,
                    tool_call_supported=m.tool_call_supported,
                    group=m.group,
                    model_provider=m.model_provider,
                    model_provider_label=m.model_provider_label,
                    model_family=m.model_family,
                    display_name=m.display_name,
                    selector_label=m.selector_label,
                    host_provider_label=m.host_provider_label,
                    model_variant=m.model_variant,
                    freshness_rank=m.freshness_rank,
                    created=m.created,
                    capabilities=m.capabilities,
                    supported_endpoints=resolved_supported_endpoints,
                    reasoning_supported=m.reasoning_supported,
                    thinking_budget_supported=m.thinking_budget_supported,
                    effort_levels=m.effort_levels,
                    loaded=m.loaded,
                    loaded_instances=m.loaded_instances,
                    state=m.state,
                    architecture=m.architecture,
                    quantization=m.quantization,
                    format=m.format,
                )
            )
        if not default_model and result.default_model:
            default_model = result.default_model

    # Use current configured LLM model as automatic default when available.
    current_model = (app_settings.llm_model or "").strip() or None
    current_model_match = _find_available_model_for_identifier(all_models, current_model)
    if current_model_match:
        default_model = current_model_match.id

    discovered_model_identifiers = _build_discovered_model_identifiers(all_models)

    allowed_models = await _reconcile_allowed_models_with_discovery(
        app_settings,
        settings_attr="allowed_chat_models",
        update_key="allowed_chat_models",
        label="chat",
        discovered_model_identifiers=discovered_model_identifiers,
        refreshed_providers=successful_discovery_providers,
    )

    allowed_openapi_models = await _reconcile_allowed_models_with_discovery(
        app_settings,
        settings_attr="allowed_openapi_models",
        update_key="allowed_openapi_models",
        label="OpenAPI",
        discovered_model_identifiers=discovered_model_identifiers,
        refreshed_providers=successful_discovery_providers,
    )

    # Filter by allowed models if specified.
    # Supports legacy model IDs and provider-scoped keys: provider::model_id.
    if allowed_models:
        all_models = _apply_allowed_model_filter(all_models, allowed_models)

    # Assign groups to models for UI organization
    await ensure_model_metadata_loaded()
    all_models = _assign_model_groups(all_models)

    automatic_default_match = _find_available_model_for_identifier(all_models, default_model)
    if automatic_default_match is None and all_models:
        automatic_default_match = all_models[0]

    manual_default_identifier = str(getattr(app_settings, "default_chat_model", "") or "").strip() or None
    manual_default_match = _find_available_model_for_identifier(all_models, manual_default_identifier)

    effective_default_match = manual_default_match or automatic_default_match

    models_loading = await _is_model_discovery_loading()
    copilot_refresh_in_progress = is_copilot_token_refresh_in_progress()
    if copilot_refresh_in_progress and provider_states["github_copilot"].configured:
        provider_states["github_copilot"].loading = True
        if not provider_states["github_copilot"].connected:
            provider_states["github_copilot"].error = provider_states["github_copilot"].error or "Refreshing GitHub Copilot credentials."

    # When a configured provider never fetched (e.g. temporary auth mismatch),
    # keep availability false and attach a stable generic message.
    for state in provider_states.values():
        if state.configured and not state.available and not state.loading and not state.error:
            state.error = "No models available from provider."

    return AvailableModelsResponse(
        models=all_models,
        default_model=effective_default_match.id if effective_default_match else None,
        automatic_default_model=(_build_scoped_model_identifier(automatic_default_match) if automatic_default_match else None),
        current_model=current_model,
        discovered_model_identifiers=discovered_model_identifiers,
        allowed_models=allowed_models,
        allowed_openapi_models=allowed_openapi_models,
        models_loading=models_loading,
        copilot_refresh_in_progress=copilot_refresh_in_progress,
        provider_states=list(provider_states.values()),
    )


@router.get("/chat/all-models", response_model=AvailableModelsResponse, tags=["Chat"])
async def get_all_chat_models(_user: User = Depends(require_admin)):
    """
    Get ALL available models from configured LLM providers (unfiltered).

    Used by the settings UI to show all models for selection.
    Provider fetches run in parallel.
    """
    # Kick off Copilot refresh in the background to avoid blocking model
    # discovery when another request is already refreshing.
    await ensure_copilot_token_fresh(mode="background")

    app_settings = await repository.get_settings()
    if not app_settings:
        return AvailableModelsResponse()

    all_models: List[AvailableModel] = []

    # --- Build parallel fetch tasks for each configured provider ---
    tasks: list[asyncio.Task] = []

    if app_settings.openai_api_key and len(app_settings.openai_api_key) > 10:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "openai",
                    _fetch_openai_models(app_settings.openai_api_key),
                    none_on_error=True,
                )
            )
        )

    if (app_settings.openai_codex_access_token or "").strip() or (app_settings.openai_codex_refresh_token or "").strip():
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "openai_codex",
                    _fetch_openai_codex_models(app_settings),
                    none_on_error=True,
                )
            )
        )

    if app_settings.anthropic_api_key and len(app_settings.anthropic_api_key) > 10:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "anthropic",
                    _fetch_anthropic_models(app_settings.anthropic_api_key),
                    none_on_error=True,
                )
            )
        )

    if (app_settings.openai_compatible_base_url or "").strip():
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "openai_compatible",
                    _fetch_llm_models_for_provider_safe("openai_compatible", settings=app_settings),
                    none_on_error=True,
                )
            )
        )

    claude_code_status = await get_claude_code_status()
    if claude_code_status.available:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "claude_code",
                    _fetch_claude_code_models(),
                    none_on_error=True,
                )
            )
        )

    openrouter_api_key = resolve_provider_api_key(app_settings, "openrouter", "llm") or ""
    if openrouter_api_key and len(openrouter_api_key) > 10:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "openrouter",
                    _fetch_openrouter_models(openrouter_api_key),
                    none_on_error=True,
                )
            )
        )

    ollama_url = getattr(app_settings, "llm_ollama_base_url", "") or ""
    if not ollama_url or ollama_url == "http://localhost:11434":
        ollama_url = getattr(app_settings, "ollama_base_url", "") or ""
    if ollama_url:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "ollama",
                    _fetch_ollama_llm_models(ollama_url),
                    none_on_error=True,
                )
            )
        )

    llama_cpp_url = _resolve_llama_cpp_chat_base_url(app_settings)
    if llama_cpp_url:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "llama_cpp",
                    _fetch_llama_cpp_llm_models(llama_cpp_url),
                    none_on_error=True,
                )
            )
        )

    lmstudio_url = _resolve_lmstudio_chat_base_url(app_settings)
    if lmstudio_url:
        _lmstudio_api_key = str(getattr(app_settings, "lmstudio_api_key", "") or "") or None
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "lmstudio",
                    _fetch_lmstudio_llm_models(lmstudio_url, api_key=_lmstudio_api_key),
                    none_on_error=True,
                )
            )
        )

    omlx_url = _resolve_omlx_chat_base_url(app_settings)
    if omlx_url:
        _omlx_api_key = str(getattr(app_settings, "omlx_api_key", "") or "") or None
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "omlx",
                    _fetch_omlx_llm_models(omlx_url, api_key=_omlx_api_key),
                    none_on_error=True,
                )
            )
        )

    github_models_token = (app_settings.github_models_api_token or "").strip()
    github_copilot_token = (app_settings.github_copilot_access_token or "").strip()
    github_auth_mode, github_auth_error = _resolve_github_auth_mode(app_settings)
    if github_auth_error:
        logger.warning("Skipping GitHub model discovery: %s", github_auth_error)
    elif github_auth_mode == "pat" and github_models_token:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "github_copilot",
                    _fetch_github_models_catalog(github_models_token),
                    none_on_error=True,
                )
            )
        )
    elif github_auth_mode == "oauth" and github_copilot_token and len(github_copilot_token) > 10:
        tasks.append(
            asyncio.create_task(
                _safe_fetch_llm_models_task(
                    "github_copilot",
                    _fetch_github_provider_models(
                        provider="github_copilot",
                        settings=app_settings,
                        include_directory_models=True,
                        include_anthropic_models=True,
                        include_google_models=True,
                    ),
                    none_on_error=True,
                )
            )
        )

    # --- Await all provider fetches in parallel ---
    results: list[tuple[str, LLMModelsResponse | None]] = []
    successful_discovery_providers: set[str] = set()
    if tasks:
        results = await asyncio.gather(*tasks)

    # --- Process results ---
    for provider_key, result in results:
        if not result or not result.success:
            continue

        successful_discovery_providers.add(_normalize_provider_alias(provider_key))

        for m in result.models:
            if provider_key == "openai_compatible":
                all_models.append(_generic_available_model(m))
                continue
            if provider_key == "github_copilot":
                context_model_id = m.id.split("/", 1)[1] if github_auth_mode == "pat" and "/" in m.id else m.id
            else:
                context_model_id = m.id

            resolved_supported_endpoints = m.supported_endpoints
            if not resolved_supported_endpoints:
                if await requires_responses_api(context_model_id):
                    resolved_supported_endpoints = ["/responses"]
                elif await supports_responses_api(context_model_id):
                    resolved_supported_endpoints = [
                        "/chat/completions",
                        "/responses",
                    ]

            all_models.append(
                AvailableModel(
                    id=m.id,
                    name=m.name,
                    provider=provider_key,
                    context_limit=(
                        m.context_limit or 8192
                        if provider_key in LOCAL_LLM_PROVIDER_NAMES
                        else (m.context_limit if isinstance(m.context_limit, int) and m.context_limit > 0 else await get_context_limit(context_model_id))
                    ),
                    max_output_tokens=m.max_output_tokens,
                    context_limit_source=m.context_limit_source,
                    output_limit_source=m.output_limit_source,
                    tool_call_supported=m.tool_call_supported,
                    group=m.group,
                    model_provider=m.model_provider,
                    model_provider_label=m.model_provider_label,
                    model_family=m.model_family,
                    display_name=m.display_name,
                    selector_label=m.selector_label,
                    host_provider_label=m.host_provider_label,
                    model_variant=m.model_variant,
                    freshness_rank=m.freshness_rank,
                    created=m.created,
                    capabilities=m.capabilities,
                    supported_endpoints=resolved_supported_endpoints,
                    reasoning_supported=m.reasoning_supported,
                    thinking_budget_supported=m.thinking_budget_supported,
                    effort_levels=m.effort_levels,
                    loaded=m.loaded,
                    loaded_instances=m.loaded_instances,
                    state=m.state,
                    architecture=m.architecture,
                    quantization=m.quantization,
                    format=m.format,
                )
            )

    discovered_model_identifiers = _build_discovered_model_identifiers(all_models)

    allowed_models = await _reconcile_allowed_models_with_discovery(
        app_settings,
        settings_attr="allowed_chat_models",
        update_key="allowed_chat_models",
        label="chat",
        discovered_model_identifiers=discovered_model_identifiers,
        refreshed_providers=successful_discovery_providers,
    )

    allowed_openapi_models = await _reconcile_allowed_models_with_discovery(
        app_settings,
        settings_attr="allowed_openapi_models",
        update_key="allowed_openapi_models",
        label="OpenAPI",
        discovered_model_identifiers=discovered_model_identifiers,
        refreshed_providers=successful_discovery_providers,
    )

    # Assign groups to models for UI organization
    await ensure_model_metadata_loaded()
    all_models = _assign_model_groups(all_models)

    return AvailableModelsResponse(
        models=all_models,
        default_model=app_settings.llm_model,
        current_model=app_settings.llm_model,
        discovered_model_identifiers=discovered_model_identifiers,
        allowed_models=allowed_models,
        allowed_openapi_models=allowed_openapi_models,
    )


def _to_conversation_response(conv: Conversation) -> ConversationResponse:
    return ConversationResponse(
        id=conv.id,
        title=conv.title,
        model=conv.model,
        user_id=conv.user_id,
        workspace_id=conv.workspace_id,
        username=conv.username,
        display_name=conv.display_name,
        messages=conv.messages,
        total_tokens=conv.total_tokens,
        active_task_id=conv.active_task_id,
        active_branch_id=conv.active_branch_id,
        last_denial_message_id=next(
            (
                message.message_id
                for message in reversed(conv.messages)
                if any(event.get("type") == "content_protection_denial" for event in (message.events or []))
            ),
            None,
        ),
        disabled_builtin_tool_ids=_normalize_disabled_builtin_tool_ids(conv.disabled_builtin_tool_ids),
        subagents_enabled=conv.subagents_enabled,
        parent_conversation_id=conv.parent_conversation_id,
        subagent_role=conv.subagent_role,
        subagent_index=conv.subagent_index,
        subagent_conversation_ids=conv.subagent_conversation_ids,
        is_subagent=bool(conv.parent_conversation_id),
        read_only=bool(conv.parent_conversation_id),
        tool_selection_mode=conv.tool_selection_mode,
        tool_output_mode=conv.tool_output_mode,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


def _compaction_system_content(summary: str) -> str:
    return (
        "Earlier conversation history has been compacted. Use this continuity summary as the authoritative context "
        "for messages before this point, then continue with the uncompressed messages that follow.\n\n"
        f"{summary}"
    )


COMPACTION_POST_COMPACT_TARGET_PERCENT = 90


def _chat_message_token_payload(message: ChatMessage) -> dict[str, Any]:
    try:
        return message.model_dump(mode="json")
    except AttributeError:
        return dict(message)  # type: ignore[arg-type]


def _estimate_post_compaction_tokens(
    messages: list[ChatMessage],
    split_index: int,
    *,
    summary_token_reserve: int,
) -> int:
    summary_placeholder = "summary " * max(1, summary_token_reserve)
    token_messages = [
        {"role": "compaction", "content": summary_placeholder},
        *[_chat_message_token_payload(message) for message in messages[split_index:]],
    ]
    return _estimate_conversation_tokens(token_messages)


async def _find_compaction_split_index_for_context(
    messages: list[ChatMessage],
    preferred_keep_recent_pairs: int,
    *,
    model: str,
    desktop_view: Any = None,
) -> tuple[int, list[ChatMessage]]:
    provider, model_id = _parse_model_identifier(model)
    if desktop_launch() is not None:
        from ragtime import desktop_models  # inline-import: keep

        view = desktop_view or await desktop_models.snapshot(rag)
        settings = view._app_settings or {}
        provider = provider or settings.get("llm_provider")
        if not provider or settings.get("default_chat_model") != f"{provider}::{model_id}":
            raise HTTPException(400, {"code": "model_unavailable", "message": "Select a model in Settings > AI provider."})
        try:
            context_limit = await view._resolve_chat_context_limit(provider, model_id)
        except Exception as exc:
            code, message = desktop_models.safe_failure(exc)
            desktop_models.log_failure(exc, code)
            raise HTTPException(503, {"code": code, "message": message}) from None
    else:
        context_limit = await rag._resolve_chat_context_limit(provider, model_id or model)
    target_tokens = max(1, int(context_limit * (COMPACTION_POST_COMPACT_TARGET_PERCENT / 100)))
    summary_token_reserve = min(4096, max(1200, int(context_limit * 0.02)))
    max_keep_recent_pairs = max(0, int(preferred_keep_recent_pairs))
    best_viable: tuple[int, list[ChatMessage]] | None = None

    for keep_recent_pairs in range(max_keep_recent_pairs, -1, -1):
        split_index, messages_to_summarize = _find_compaction_split_index(messages, keep_recent_pairs)
        if len(messages_to_summarize) < 2:
            continue
        best_viable = (split_index, messages_to_summarize)
        if (
            _estimate_post_compaction_tokens(
                messages,
                split_index,
                summary_token_reserve=summary_token_reserve,
            )
            <= target_tokens
        ):
            return split_index, messages_to_summarize

    return best_viable if best_viable is not None else (len(messages), [])


async def _build_chat_history_for_conversation(
    messages: list[ChatMessage],
    *,
    conversation_id: str,
    user_id: Optional[str],
    workspace_id: Optional[str],
    model_id: str,
) -> list[BaseMessage]:
    chat_history: list[BaseMessage] = []
    for msg_idx, msg in enumerate(messages):
        if msg.role == "compaction":
            chat_history = [SystemMessage(content=_compaction_system_content(msg.content))]
        elif msg.role == "user":
            parsed_content = parse_message_content(msg.content)
            if not isinstance(parsed_content, str):
                parsed_content, _ = await rag.preprocess_message_content_async(
                    parsed_content,
                    conversation_id=conversation_id,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    model_id=model_id,
                )
            chat_history.append(HumanMessage(content=parsed_content))
        elif msg.role == "assistant":
            if any(event.get("type") == "content_protection_denial" for event in (msg.events or [])):
                continue
            if msg.events:
                chat_history.extend(rebuild_tool_messages_from_events(msg.events, msg_idx))
            elif msg.content and msg.content.strip():
                chat_history.append(AIMessage(content=msg.content))
    return chat_history


def _conversation_protection_context(
    *,
    user_id: str | None,
    owner_user_id: str | None,
    workspace_id: str | None = None,
    shared: bool = False,
) -> Any:
    """Create the protection scope from the actual conversation endpoint."""
    return content_protection_context(
        user_id=user_id,
        owner_user_id=owner_user_id,
        surface="shared_chat" if shared else ("workspace_chat" if workspace_id else "chat"),
        public=shared and user_id is None,
    )


@timed_operation("conversation.authorize_release")
async def _authorize_conversation_release(
    candidate: Any,
    *,
    user: User | None,
    owner_user_id: str | None,
    public: bool = False,
) -> None:
    """Authorize exactly the transcript/debug/search payload about to leave a route."""
    dump = getattr(candidate, "model_dump", None)
    if callable(dump):
        candidate = dump(mode="python")
    context = content_protection_context(
        user_id=getattr(user, "id", None),
        owner_user_id=owner_user_id,
        surface="shared_chat" if public else "chat",
        public=public,
    )
    with bind_content_protection_context(context):
        await authorize_history(candidate, context=context)


async def _to_shared_conversation_response(
    conv: Conversation,
    share_record: Any,
    authorization: Any,
    current_user: User | None,
) -> SharedConversationResponse:
    owner_user = getattr(share_record, "ownerUser", None)
    owner_username, owner_display_name = normalize_user_identity(
        str(getattr(owner_user, "username", "") or ""),
        str(getattr(owner_user, "displayName", "") or ""),
        lowercase_username=True,
    )

    # Apply server-side message scope slicing if the share record specifies one.
    # The frontend cannot bypass this because the scope is bound to the share
    # record (and therefore to the share token / slug).
    scope_anchor_raw = getattr(share_record, "scopeAnchorMessageIdx", None)
    scope_direction = getattr(share_record, "scopeDirection", None)
    scope_anchor: int | None = None
    try:
        if scope_anchor_raw is not None:
            scope_anchor = int(scope_anchor_raw)
    except (TypeError, ValueError):
        scope_anchor = None
    if scope_anchor is not None and scope_direction in ("forward", "backward") and conv.messages:
        anchor = max(0, min(scope_anchor, len(conv.messages) - 1))
        if scope_direction == "forward":
            sliced = conv.messages[anchor:]
        else:
            sliced = conv.messages[: anchor + 1]
        # Construct a copy of the conversation with sliced messages so the
        # scope is enforced at the API boundary.
        try:
            conv = conv.model_copy(update={"messages": sliced})
        except AttributeError:
            # Fallback for non-pydantic mock objects in tests.
            conv.messages = sliced  # type: ignore[attr-defined]

    # Best-effort context limit lookup so the public view can render an
    # accurate ContextUsagePie without exposing the model registry.
    context_limit: int | None = None
    raw_model = (getattr(conv, "model", "") or "").strip()
    if raw_model:
        model_provider = ""
        if "::" in raw_model:
            model_provider, _, model_id = raw_model.partition("::")
        else:
            model_id = raw_model
        model_id = model_id.strip()
        if model_id:
            try:
                if normalize_provider_name(model_provider) == "openai_compatible":
                    compatible_settings = await repository.get_settings()
                    context_limit = (await get_compatible_model(compatible_settings, model_id)).context_limit
                else:
                    context_limit = await get_context_limit(model_id)
            except Exception:  # pragma: no cover - defensive
                context_limit = None

    # Public shared chat needs the current active task's streaming state so the
    # UI can paint incremental assistant output between persisted messages.
    # Avoid including it for scoped shares because those links intentionally
    # expose only the persisted slice bound to the share record.
    active_task = None
    if scope_anchor is None:
        try:
            active_task = await repository.get_active_task_for_conversation(conv.id)
        except Exception:  # pragma: no cover - defensive
            active_task = None

    current_user_member_role = None
    if current_user is not None:
        if getattr(conv, "user_id", None) == current_user.id:
            current_user_member_role = "owner"
        else:
            current_user_member_role = await _get_conversation_member_role(
                conv.id,
                current_user.id,
            )

    await _authorize_conversation_release(
        conv,
        user=current_user,
        owner_user_id=getattr(conv, "user_id", None),
        public=current_user is None,
    )

    return SharedConversationResponse(
        conversation=_to_conversation_response(conv),
        active_task=_to_chat_task_response(active_task) if active_task else None,
        owner_username=owner_username,
        owner_display_name=owner_display_name,
        share_access_mode=_conversation_share_access_mode(getattr(share_record, "shareAccessMode", "token")),
        granted_role=_conversation_share_role(authorization.get("granted_role")),
        can_edit=bool(authorization.get("can_edit")),
        is_authenticated=current_user is not None,
        current_user_member_role=_conversation_member_role(current_user_member_role),
        context_limit=context_limit,
        scope_anchor_message_idx=scope_anchor,
        scope_direction=(scope_direction if scope_direction in ("forward", "backward") else None),
    )


async def _shared_conversation_request_actor(
    conv: Conversation,
    share_record: Any,
    current_user: User | None,
) -> Any:
    if current_user is not None:
        return current_user

    fallback_user_id = str(getattr(share_record, "ownerUserId", "") or getattr(conv, "user_id", "") or "").strip()
    if not fallback_user_id:
        raise HTTPException(
            status_code=500,
            detail="Shared conversation owner not found",
        )

    return types.SimpleNamespace(
        id=fallback_user_id,
        username="",
        displayName="",
        role="user",
        anonymous_shared_actor=True,
    )


async def _filter_chat_visible_tool_ids(*, user: User, tool_ids: list[str]) -> list[str]:
    if not tool_ids:
        return []
    return await filter_tool_ids_by_access(
        user_id=user.id,
        is_admin=user.role == "admin",
        surface="chat",
        tool_config_ids=tool_ids,
    )


async def _filter_workspace_owner_visible_tool_ids(workspace: Any, tool_ids: list[str]) -> list[str]:
    if not tool_ids:
        return []
    return list(await userspace_service.filter_tool_ids_for_workspace_owner(workspace, tool_ids))


def _dedupe_normalized_ids(values: list[str]) -> list[str]:
    normalized_ids: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = str(value or "").strip()
        if normalized and normalized not in seen:
            normalized_ids.append(normalized)
            seen.add(normalized)
    return normalized_ids


async def _resolve_acl_visible_tool_ids(
    *,
    tool_selection_mode: str,
    selected_tool_ids: list[str],
    selected_tool_group_ids: list[str],
    user: User,
    workspace: Any | None = None,
) -> list[str]:
    resolved_tool_ids = await resolve_effective_tool_ids(
        tool_selection_mode=tool_selection_mode,
        selected_tool_ids=selected_tool_ids,
        selected_tool_group_ids=selected_tool_group_ids,
        list_healthy_enabled_tool_ids=repository.list_healthy_enabled_tool_ids,
        get_tool_ids_for_groups=repository.get_tool_ids_for_groups,
    )
    visible_tool_ids = await _filter_chat_visible_tool_ids(user=user, tool_ids=resolved_tool_ids)
    if workspace is not None:
        workspace_visible_tool_ids = await _filter_workspace_owner_visible_tool_ids(workspace, resolved_tool_ids)
        visible_tool_ids = intersect_tool_ids(visible_tool_ids, workspace_visible_tool_ids)
    return visible_tool_ids


async def _resolve_acl_visible_tool_selection(
    *,
    tool_selection_mode: str,
    selected_tool_ids: list[str],
    selected_tool_group_ids: list[str],
    user: User,
    workspace: Any | None = None,
) -> tuple[list[str], list[str], list[str]]:
    normalized_tool_ids = _dedupe_normalized_ids(selected_tool_ids)
    normalized_group_ids = _dedupe_normalized_ids(selected_tool_group_ids)

    effective_visible_tool_ids = await _resolve_acl_visible_tool_ids(
        tool_selection_mode=tool_selection_mode,
        selected_tool_ids=normalized_tool_ids,
        selected_tool_group_ids=normalized_group_ids,
        user=user,
        workspace=workspace,
    )
    if tool_selection_mode == "default_all":
        return [], [], effective_visible_tool_ids

    visible_tool_ids = await _resolve_acl_visible_tool_ids(
        tool_selection_mode="custom",
        selected_tool_ids=normalized_tool_ids,
        selected_tool_group_ids=[],
        user=user,
        workspace=workspace,
    )
    visible_group_ids: list[str] = []
    for group_id in normalized_group_ids:
        group_visible_tool_ids = await _resolve_acl_visible_tool_ids(
            tool_selection_mode="custom",
            selected_tool_ids=[],
            selected_tool_group_ids=[group_id],
            user=user,
            workspace=workspace,
        )
        if group_visible_tool_ids:
            visible_group_ids.append(group_id)

    return visible_tool_ids, visible_group_ids, effective_visible_tool_ids


async def _get_conversation_member_role(
    conversation_id: str,
    user_id: str | None,
) -> str | None:
    if not user_id:
        return None
    db = await repository._get_db()
    member = await db.conversationmember.find_first(where={"conversationId": conversation_id, "userId": user_id})
    return str(getattr(member, "role", "") or "") or None


def _conversation_share_access_mode(value: object) -> ConversationShareAccessMode:
    mode = str(value or "token")
    allowed = {"token", "password", "authenticated_users", "selected_users", "ldap_groups"}
    return cast(ConversationShareAccessMode, mode if mode in allowed else "token")


def _conversation_share_role(value: object) -> ConversationShareRole:
    role = str(value or "viewer")
    return cast(ConversationShareRole, role if role in {"viewer", "editor"} else "viewer")


async def _persist_content_protection_denial(
    conversation_id: str,
    error: ContentProtectionError,
    *,
    suppress_if_task_active: bool = False,
) -> None:
    """Keep the original protection outcome when durable notice storage is unavailable."""
    try:
        if suppress_if_task_active:
            await persist_chat_denial(conversation_id, error, suppress_if_task_active=True)
        else:
            await persist_chat_denial(conversation_id, error)
    except Exception:
        logger.warning("Could not persist content-protection denial for conversation %s", conversation_id)


def _conversation_member_role(value: object) -> Literal["owner", "editor", "viewer"] | None:
    role = str(value or "")
    return cast(Literal["owner", "editor", "viewer"], role) if role in {"owner", "editor", "viewer"} else None


async def _add_or_update_conversation_member(
    db: DatabaseClient,
    conversation_id: str,
    user_id: str,
    role: str,
) -> str:
    role = role if role in {"owner", "editor", "viewer"} else "viewer"
    workspace_role = WorkspaceRole(role)
    existing = await db.conversationmember.find_first(where={"conversationId": conversation_id, "userId": user_id})
    if existing:
        existing_role = str(getattr(existing, "role", "") or "")
        if existing_role == "owner":
            return "owner"
        if existing_role == role or (existing_role == "editor" and role == "viewer"):
            return existing_role or role
        updated = await db.conversationmember.update(
            where={"id": existing.id},
            data={"role": workspace_role},
        )
        return str(getattr(updated, "role", role) or role)

    created = await db.conversationmember.create(data={"conversationId": conversation_id, "userId": user_id, "role": workspace_role})
    return str(getattr(created, "role", role) or role)


async def _send_message_to_loaded_conversation(
    conv: Conversation,
    request: SendMessageRequest,
    user: User,
    *,
    workspace_id: Optional[str],
    blocked_tool_names: Optional[set[str]] = None,
    workspace_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    conversation_id = conv.id
    protection_surface = "workspace_chat" if workspace_id else "chat"
    if blocked_tool_names is None:
        _, blocked_tool_names, workspace_context = await _resolve_workspace_runtime_scope(
            conv,
            user,
            workspace_id,
            _workspace_chat_required_role(workspace_id),
        )

    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    # The HTTP route is the first persistence boundary.  Background-task
    # checks remain necessary for queued/internal callers, but must not be the
    # first chance to reject a request accepted here.
    context = _conversation_protection_context(
        user_id=user.id,
        owner_user_id=conv.user_id,
        workspace_id=workspace_id,
    )
    try:
        with bind_content_protection_context(context):
            await authorize_inbound(user_message, context=context)
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    try:
        with bind_content_protection_context(context):
            updated_conversation = await repository.add_message(
                conversation_id,
                "user",
                user_message,
            )
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    if updated_conversation is None:
        raise HTTPException(status_code=500, detail="Failed to add user message")
    conv = updated_conversation

    resolved_model = await _validate_generation_ready_after_user_message(
        conversation_id,
        conv.model,
        user_id=conv.user_id,
        caller_user_id=user.id,
        workspace_id=conv.workspace_id,
    )
    conv = await _apply_validated_conversation_model(conversation_id, conv, resolved_model)
    schedule_title_generation(conversation_id, user_message, user_id=user.id, protection_surface=protection_surface)

    generation_surface: GenerationSurface = "userspace" if conv.workspace_id else "chat"
    with generation_context(generation_surface, user.id, conv.user_id):
        chat_history = await _build_chat_history_for_conversation(
            conv.messages[:-1],
            conversation_id=conversation_id,
            user_id=user.id,
            workspace_id=conv.workspace_id,
            model_id=conv.model,
        )

        current_user_message = parse_message_content(user_message)
        if not isinstance(current_user_message, str):
            current_user_message, _ = await rag.preprocess_message_content_async(
                current_user_message,
                conversation_id=conversation_id,
                user_id=user.id,
                owner_user_id=conv.user_id,
                workspace_id=conv.workspace_id,
                model_id=conv.model,
            )

        input_est = _estimate_input_tokens(user_message, chat_history)
        attempt_id = await create_usage_attempt(
            user_id=user.id,
            request_source="ui",
            provider=conv.model or "",
            model=conv.model or "",
            conversation_id=conversation_id,
            input_tokens=input_est,
        )
        current_time_context = _build_current_time_prompt_context(request)
        ui_theme_context = _build_ui_theme_prompt_context(request)
        try:
            current_user_context = _build_current_user_prompt_context(user)
            answer = await rag.process_query(
                current_user_message,
                chat_history,
                blocked_tool_names=blocked_tool_names,
                workspace_context=workspace_context,
                conversation_model=conv.model,
                conversation_id=conversation_id,
                user_id=user.id,
                owner_user_id=conv.user_id,
                current_user_context=current_user_context,
                current_time_context=current_time_context,
                ui_theme_context=ui_theme_context,
                message_index=len(conv.messages),
                disabled_builtin_tool_ids=set(conv.disabled_builtin_tool_ids),
                protection_surface=protection_surface,
            )
            output_est = _estimate_output_tokens(answer)
            await finalize_usage_attempt(
                attempt_id,
                status="completed",
                output_tokens=output_est,
                input_tokens=input_est,
            )
        except ContentProtectionError as error:
            await finalize_usage_attempt(attempt_id, status="failed", failure_reason=error.code)
            await _persist_content_protection_denial(conversation_id, error)
            raise
        except Exception as e:
            logger.exception("Error processing message")
            await finalize_usage_attempt(
                attempt_id,
                status="failed",
                failure_reason=str(e),
            )
            answer = f"Error: {str(e)}"

    try:
        with bind_content_protection_context(context):
            updated_conversation = await repository.add_message(
                conversation_id,
                "assistant",
                answer,
            )
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    if updated_conversation is None:
        raise HTTPException(status_code=500, detail="Failed to add assistant message")
    conv = updated_conversation

    return {
        "message": ChatMessage(
            role="assistant",
            content=answer,
            timestamp=conv.messages[-1].timestamp,
        ),
        "conversation": _to_conversation_response(conv),
    }


async def _send_background_message_to_loaded_conversation(
    conv: Conversation,
    request: SendMessageRequest,
    user: User,
    *,
    workspace_id: Optional[str],
    blocked_tool_names: Optional[set[str]] = None,
    workspace_context: Optional[dict[str, Any]] = None,
    execution_policy: Optional[dict[str, Any]] = None,
    protection_surface: str | None = None,
    protection_context: Any | None = None,
) -> dict[str, Any]:
    conversation_id = conv.id
    protection_surface = protection_surface or ("workspace_chat" if workspace_id else "chat")
    if blocked_tool_names is None:
        _, blocked_tool_names, workspace_context = await _resolve_workspace_runtime_scope(
            conv,
            user,
            workspace_id,
            _workspace_chat_required_role(workspace_id),
        )

    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    existing_task = await repository.get_active_task_for_conversation(conversation_id)
    if existing_task:
        return {
            "message": ChatMessage(
                role="user",
                content=user_message,
                timestamp=existing_task.created_at,
            ),
            "conversation": _to_conversation_response(conv),
            "task": _to_chat_task_response(existing_task),
        }

    context = protection_context or _conversation_protection_context(
        user_id=user.id,
        owner_user_id=conv.user_id,
        workspace_id=workspace_id,
        shared=protection_surface == "shared_chat",
    )
    try:
        with bind_content_protection_context(context):
            await authorize_inbound(user_message, context=context)
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    try:
        with bind_content_protection_context(context):
            updated_conversation = await repository.add_message(
                conversation_id,
                "user",
                user_message,
            )
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    if updated_conversation is None:
        raise HTTPException(status_code=500, detail="Failed to add user message")
    conv = updated_conversation

    resolved_model = await _validate_generation_ready_after_user_message(
        conversation_id,
        conv.model,
        user_id=conv.user_id,
        caller_user_id=user.id,
        workspace_id=conv.workspace_id,
    )
    conv = await _apply_validated_conversation_model(conversation_id, conv, resolved_model)
    schedule_title_generation(conversation_id, user_message, user_id=user.id, protection_surface=protection_surface)
    current_time_context = _build_current_time_prompt_context(request)
    ui_theme_context = _build_ui_theme_prompt_context(request)

    task = await _create_background_chat_task_after_user_message(
        conversation_id=conversation_id,
        user_message=user_message,
        user=user,
        conv=conv,
        blocked_tool_names=blocked_tool_names,
        workspace_context=workspace_context,
        current_time_context=current_time_context,
        ui_theme_context=ui_theme_context,
        disabled_builtin_tool_ids=set(conv.disabled_builtin_tool_ids),
        execution_policy=execution_policy,
        protection_surface=protection_surface,
    )

    return {
        "message": ChatMessage(
            role="user",
            content=user_message,
            timestamp=conv.messages[-1].timestamp,
        ),
        "conversation": _to_conversation_response(conv),
        "task": _to_chat_task_response(task),
    }


async def _link_assistant_snapshot_tool_calls(
    conv: Optional[Conversation],
    workspace_id: Optional[str],
) -> None:
    """Best-effort wrapper around
    :meth:`ChatRepository.link_assistant_snapshot_tool_calls` that swallows
    errors so chat persistence is never blocked by link bookkeeping.
    """
    try:
        await repository.link_assistant_snapshot_tool_calls(conv, workspace_id)
    except Exception as e:
        logger.warning(f"Failed to link agent-created snapshot to assistant message: {e}")


class WorkspaceConversationStateResponse(BaseModel):
    conversations: List[ConversationResponse] = Field(
        default_factory=list,
        description="Conversation summaries for a workspace.",
    )
    interrupted_conversation_ids: List[str] = Field(
        default_factory=list,
        description="Conversation IDs that currently have interrupted tasks.",
    )


class ConversationTaskStateResponse(BaseModel):
    active_task: Optional[ChatTaskResponse] = Field(
        default=None,
        description="Current pending or running task for the conversation, if any.",
    )
    interrupted_task: Optional[ChatTaskResponse] = Field(
        default=None,
        description="Most recent interrupted task for the conversation when there is no active task.",
    )


def _parse_conversation_time_filter(
    value: Optional[str],
    field: str,
) -> Optional[datetime]:
    if value is None or value == "":
        return None
    try:
        cleaned = value.replace("Z", "+00:00") if value.endswith("Z") else value
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ISO-8601 timestamp for '{field}': {value}",
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _validate_conversation_cursor_pair(cursor_updated_at: Optional[datetime], cursor_id: Optional[str]) -> None:
    if cursor_updated_at is None and cursor_id:
        raise HTTPException(
            status_code=400,
            detail="cursor_id requires cursor_updated_at",
        )
    if cursor_updated_at is not None and not cursor_id:
        raise HTTPException(
            status_code=400,
            detail="cursor_updated_at requires cursor_id",
        )


def _validate_received_share_cursor_pair(cursor_created_at: Optional[datetime], cursor_id: Optional[str]) -> None:
    if cursor_created_at is None and cursor_id:
        raise HTTPException(status_code=400, detail="cursor_id requires cursor_created_at")
    if cursor_created_at is not None and not cursor_id:
        raise HTTPException(status_code=400, detail="cursor_created_at requires cursor_id")


class WorkspaceConversationStateSummaryRequest(BaseModel):
    workspace_ids: List[str] = Field(
        default_factory=list,
        description="Workspace IDs to summarize.",
    )


class WorkspaceConversationStateSummaryItem(BaseModel):
    workspace_id: str = Field(description="Workspace ID.")
    has_live_task: bool = Field(
        default=False,
        description="True when any conversation has a live task and is not interrupted.",
    )
    has_interrupted_task: bool = Field(
        default=False,
        description="True when any conversation has an interrupted task.",
    )


class WorkspaceConversationSearchRequest(BaseModel):
    workspace_ids: List[str] = Field(
        default_factory=list,
        description="Workspace IDs to search within.",
    )
    query: str = Field(
        default="",
        max_length=200,
        description="Search query to match against workspace chat titles and visible text.",
    )


class WorkspaceConversationSearchMatch(BaseModel):
    workspace_id: str = Field(description="Workspace ID containing a matching chat.")
    conversation_id: str = Field(description="Conversation ID containing the match.")
    conversation_title: str = Field(description="Conversation title for the matching chat.")
    snippet: Optional[str] = Field(default=None, description="Short visible-text snippet around the match when available.")


class WorkspaceConversationSearchResponse(BaseModel):
    matches: List[WorkspaceConversationSearchMatch] = Field(
        default_factory=list,
        description="Workspace chat matches grouped client-side by workspace.",
    )


class ConversationBranchSearchRequest(BaseModel):
    conversation_ids: List[str] = Field(
        default_factory=list,
        description="Conversation IDs to search branch-preserved messages within.",
    )
    query: str = Field(
        default="",
        max_length=200,
        description="Search query to match against branch-preserved visible text.",
    )


class ConversationBranchSearchMatch(BaseModel):
    conversation_id: str = Field(description="Conversation ID containing a branch-origin match.")
    branch_id: str = Field(description="Branch ID containing the matching preserved message.")
    branch_kind: Optional[Literal["edit", "delete", "replay"]] = Field(
        default=None,
        description="Branch operation kind when available.",
    )
    branch_point_index: int = Field(description="0-based branch point index.")
    snippet: Optional[str] = Field(default=None, description="Short visible-text snippet around the branch match.")
    preserved_messages: List[dict[str, Any]] = Field(
        default_factory=list,
        description="Preserved branch messages for local, non-persistent search preview.",
    )


class ConversationBranchSearchResponse(BaseModel):
    matches: List[ConversationBranchSearchMatch] = Field(
        default_factory=list,
        description="Branch-origin conversation matches grouped client-side by conversation.",
    )


def _message_content_visible_text(content: object) -> str:
    parsed = parse_message_content(content) if isinstance(content, str) else content
    if isinstance(parsed, str):
        return parsed
    if isinstance(parsed, list):
        parts: list[str] = []
        for part in parsed:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _coerce_visible_search_messages(messages: object) -> list[object]:
    if isinstance(messages, list):
        return messages
    if isinstance(messages, tuple):
        return list(messages)
    if isinstance(messages, str):
        stripped = messages.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except Exception:
            return []
        if isinstance(parsed, list):
            return parsed
    return []


def _conversation_visible_search_text(messages: object) -> str:
    normalized_messages = _coerce_visible_search_messages(messages)
    if not normalized_messages:
        return ""

    parts: list[str] = []
    for message in normalized_messages:
        if not isinstance(message, dict):
            continue
        content_text = _message_content_visible_text(message.get("content"))
        if content_text:
            parts.append(content_text)
        events = message.get("events")
        if isinstance(events, list):
            for event in events:
                if not isinstance(event, dict) or event.get("type") == "tool":
                    continue
                content = event.get("content") or event.get("reasoning") or event.get("error")
                if isinstance(content, str) and content:
                    parts.append(content)
    return "\n".join(parts)


def _search_snippet(text: str, query: str, radius: int = 80) -> Optional[str]:
    needle = query.strip().lower()
    if not needle:
        return None
    normalized = text.lower()
    index = normalized.find(needle)
    if index < 0:
        return None
    start = max(0, index - radius)
    end = min(len(text), index + len(needle) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].replace(chr(10), ' ').strip()}{suffix}"


class UpdateConversationShareSlugRequest(BaseModel):
    slug: str = Field(min_length=1, max_length=120)


@router.get(
    "/conversations/workspace/{workspace_id}/chat-state",
    response_model=WorkspaceChatStateResponse,
)
async def get_workspace_chat_state(
    workspace_id: str,
    selected_conversation_id: Optional[str] = None,
    include_selected_conversation: bool = True,
    user: User = Depends(get_current_user),
):
    """Return workspace conversations plus selected conversation task state."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    return await build_workspace_chat_state(
        workspace_id=workspace_id,
        user_id=user.id,
        is_admin=(user.role == "admin"),
        selected_conversation_id=selected_conversation_id,
        include_selected_conversation=include_selected_conversation,
    )


def _to_chat_task_response(task: Any) -> ChatTaskResponse:
    return ChatTaskResponse(
        id=task.id,
        conversation_id=task.conversation_id,
        status=task.status,
        user_message=task.user_message,
        streaming_state=task.streaming_state,
        response_content=task.response_content,
        execution_policy=getattr(task, "execution_policy", None),
        termination_reason=getattr(task, "termination_reason", None),
        outcome_summary=getattr(task, "outcome_summary", None),
        error_message=task.error_message,
        created_at=task.created_at,
        started_at=task.started_at,
        completed_at=task.completed_at,
        last_update_at=task.last_update_at,
    )


async def _assert_workspace_access(workspace_id: Optional[str], user: User, required_role: str) -> None:
    if not workspace_id:
        return
    if desktop_launch() is not None:
        raise HTTPException(status_code=400, detail="Workspace requests are unavailable on desktop")
    await userspace_service.enforce_workspace_role(workspace_id, user.id, required_role, is_admin=user.role == "admin")


def _workspace_chat_required_role(workspace_id: Optional[str]) -> str:
    return "viewer" if workspace_id else "editor"


def _assert_conversation_mutable(conv: Any) -> None:
    if getattr(conv, "parent_conversation_id", None) or getattr(conv, "parentConversationId", None):
        raise HTTPException(status_code=403, detail="Subagent conversations are read-only")


async def _resolve_selected_tool_ids_for_request(
    conversation: Conversation,
    user: User,
    workspace_id: Optional[str],
    required_role: str,
) -> tuple[Optional[str], set[str], Optional[dict[str, Any]]]:
    requested_workspace_id = (workspace_id or "").strip() or None
    conversation_workspace_id = (conversation.workspace_id or "").strip() or None

    if requested_workspace_id and conversation_workspace_id and requested_workspace_id != conversation_workspace_id:
        raise HTTPException(
            status_code=400,
            detail="workspace_id does not match the conversation workspace",
        )

    effective_workspace_id = requested_workspace_id or conversation_workspace_id

    db = await get_db()
    conversation_tool_selections = await db.conversationtoolselection.find_many(where={"conversationId": conversation.id})
    conversation_group_selections = await db.conversationtoolgroupselection.find_many(where={"conversationId": conversation.id})
    conversation_selected_tool_ids = [s.toolConfigId for s in conversation_tool_selections]
    conversation_selected_group_ids = [s.toolGroupId for s in conversation_group_selections]

    conversation_tool_selection_mode = require_valid_tool_selection_mode(
        getattr(conversation, "tool_selection_mode", "") or getattr(conversation, "toolSelectionMode", "") or ""
    )
    selected_tool_ids = await resolve_effective_tool_ids(
        tool_selection_mode=conversation_tool_selection_mode,
        selected_tool_ids=conversation_selected_tool_ids,
        selected_tool_group_ids=conversation_selected_group_ids,
        list_healthy_enabled_tool_ids=repository.list_healthy_enabled_tool_ids,
        get_tool_ids_for_groups=repository.get_tool_ids_for_groups,
    )
    selected_tool_ids = await _filter_chat_visible_tool_ids(user=user, tool_ids=selected_tool_ids)

    workspace_context = None
    if effective_workspace_id:
        is_admin = user.role == "admin"
        workspace = await userspace_service.enforce_workspace_role(
            effective_workspace_id,
            user.id,
            required_role,
            is_admin=is_admin,
        )
        workspace_tool_ids = await resolve_effective_tool_ids(
            tool_selection_mode=getattr(workspace, "tool_selection_mode", ""),
            selected_tool_ids=getattr(workspace, "selected_tool_ids", []),
            selected_tool_group_ids=getattr(workspace, "selected_tool_group_ids", []),
            list_healthy_enabled_tool_ids=repository.list_healthy_enabled_tool_ids,
            get_tool_ids_for_groups=repository.get_tool_ids_for_groups,
        )
        workspace_tool_ids = await _filter_workspace_owner_visible_tool_ids(workspace, workspace_tool_ids)
        selected_tool_ids = intersect_tool_ids(selected_tool_ids, workspace_tool_ids)
        # Resolve any cross-workspace agent grants originating from this workspace
        # so userspace tools can target other workspaces the user has explicitly
        # granted access to. Stored as JSON-friendly mapping for downstream use.
        accessible_modes = await userspace_service.get_active_cross_workspace_grant_modes(effective_workspace_id)
        accessible_modes_for_user = {}
        for target_workspace_id, access_mode in accessible_modes.items():
            normalized_access_mode = str(getattr(access_mode, "value", access_mode) or "read")
            required_target_role = "editor" if normalized_access_mode == "read_write" else "viewer"
            try:
                await userspace_service.enforce_workspace_role(
                    target_workspace_id,
                    user.id,
                    required_target_role,
                    is_admin=is_admin,
                )
            except HTTPException as exc:
                if exc.status_code not in {403, 404}:
                    raise
                logger.info(
                    "Skipping cross-workspace grant from %s to %s for user %s: %s",
                    effective_workspace_id,
                    target_workspace_id,
                    user.id,
                    exc.detail,
                )
                continue
            accessible_modes_for_user[target_workspace_id] = access_mode
        workspace_context = {
            "workspace_id": effective_workspace_id,
            "user_id": user.id,
            "is_admin": is_admin,
            "accessible_workspace_modes": accessible_modes_for_user,
        }

    return effective_workspace_id, set(selected_tool_ids), workspace_context


def _build_current_user_prompt_context(
    user: User,
) -> dict[str, Any]:
    """Build authenticated user identity for prompt personalization."""

    normalized_username, normalized_display_name = normalize_user_identity(
        str(user.username or ""),
        str(user.displayName or ""),
    )

    return {
        "user_id": str(user.id or "").strip(),
        "username": normalized_username,
        "display_name": normalized_display_name or "",
        "is_admin": user.role == "admin",
        "authenticated_actor": not getattr(user, "anonymous_shared_actor", False),
    }


def _build_current_time_prompt_context(
    request: SendMessageRequest,
    *,
    server_received_at: datetime | None = None,
) -> dict[str, Any]:
    """Build request-scoped time context for prompt reminder injection."""

    context: dict[str, Any] = {
        "server_received_at": server_received_at or utc_now(),
    }
    client_clock = getattr(request, "client_clock", None)
    if client_clock is not None:
        context["client_clock"] = client_clock.model_dump(exclude_none=True)
    return context


def _build_ui_theme_prompt_context(request: Any) -> dict[str, Any] | None:
    """Build request-scoped browser theme context for inline HTML component guidance."""
    ui_theme = getattr(request, "ui_theme", None)
    if ui_theme is None:
        return None
    return ui_theme.model_dump(exclude_none=True)


def _normalize_disabled_builtin_tool_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    allowed_ids = set(CHAT_DIAGNOSTIC_BUILTIN_TOOL_IDS)
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item in CHAT_LEGACY_BUILTIN_TOOL_ID_ALIASES:
            for alias_id in CHAT_LEGACY_BUILTIN_TOOL_ID_ALIASES[item]:
                if alias_id not in seen:
                    normalized.append(alias_id)
                    seen.add(alias_id)
            continue
        if item not in allowed_ids or item in seen:
            continue
        normalized.append(item)
        seen.add(item)
    return normalized


async def _resolve_workspace_runtime_scope(
    conversation: Conversation,
    user: User,
    workspace_id: Optional[str],
    required_role: str,
) -> tuple[Optional[str], Optional[set[str]], Optional[dict[str, Any]]]:
    effective_workspace_id, selected_tool_ids, workspace_context = await _resolve_selected_tool_ids_for_request(
        conversation,
        user,
        workspace_id,
        required_role,
    )
    # An empty selection means no system tools are available for this request.
    if not selected_tool_ids:
        blocked_tool_names = rag.get_blocked_config_tool_names([])
        logger.debug(
            "Conversation tool scope resolved: conversation=%s workspace=%s selected_count=0 blocked_config_tools=%s",
            getattr(conversation, "id", ""),
            effective_workspace_id,
            sorted(blocked_tool_names),
        )
        return effective_workspace_id, blocked_tool_names, workspace_context

    # Get blocked tool names (tools NOT in selected set)
    blocked_tool_names = rag.get_blocked_config_tool_names(list(selected_tool_ids))
    logger.debug(
        "Conversation tool scope resolved: conversation=%s workspace=%s selected_count=%d blocked_config_tools=%s",
        getattr(conversation, "id", ""),
        effective_workspace_id,
        len(selected_tool_ids),
        sorted(blocked_tool_names),
    )

    return effective_workspace_id, blocked_tool_names, workspace_context


@router.get("/conversations/shared-with-me", response_model=List[ReceivedConversationShare])
async def list_received_conversation_shares(
    response: Response,
    limit: int = Query(default=50, ge=1, le=200),
    cursor_created_at: Optional[str] = None,
    cursor_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Return selected-user personal chat shares addressed to the authenticated user."""
    cursor_created_at_dt = _parse_conversation_time_filter(cursor_created_at, "cursor_created_at")
    _validate_received_share_cursor_pair(cursor_created_at_dt, cursor_id)
    shares = await repository.list_received_conversation_shares(
        user.id,
        limit=limit,
        cursor_created_at=cursor_created_at_dt,
        cursor_id=cursor_id,
    )
    # Routing IDs and tokens are intentionally excluded: content protection
    # should inspect only the human-readable metadata this route displays.
    await _authorize_conversation_release(
        [
            {
                "title": share.title,
                "label": share.label,
                "owner_username": share.owner_username,
                "owner_display_name": share.owner_display_name,
            }
            for share in shares
        ],
        user=user,
        owner_user_id=None,
    )
    response.headers["Cache-Control"] = "no-store"
    return shares


@router.get("/conversations", response_model=List[ConversationResponse])
async def list_conversations(
    workspace_id: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: Optional[int] = Query(default=None, ge=1, le=200),
    cursor_updated_at: Optional[str] = None,
    cursor_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """List chat conversations for the current user.

    Optional ``since`` / ``until`` ISO-8601 timestamps filter on
    ``updated_at``. ``since`` is inclusive (>=); ``until`` is exclusive (<).
    """
    await _assert_workspace_access(workspace_id, user, "viewer")
    # Admins can see all, regular users only see their own
    is_admin = user.role == "admin"

    since_dt = _parse_conversation_time_filter(since, "since")
    until_dt = _parse_conversation_time_filter(until, "until")
    cursor_updated_at_dt = _parse_conversation_time_filter(cursor_updated_at, "cursor_updated_at")
    _validate_conversation_cursor_pair(cursor_updated_at_dt, cursor_id)

    convs = await repository.list_conversations(
        user_id=user.id,
        include_all=is_admin,
        workspace_id=workspace_id,
        since=since_dt,
        until=until_dt,
        limit=limit,
        cursor_updated_at=cursor_updated_at_dt,
        cursor_id=cursor_id,
        **({"excluded_ids": rag.desktop_tools.locked_chats()} if desktop_launch() is not None else {}),
    )
    if desktop_launch() is not None:
        convs = [row for row in convs if rag.desktop_tools.can_open(row.id)]
    for conversation in convs:
        await _authorize_conversation_release(conversation, user=user, owner_user_id=conversation.user_id)
    return [_to_conversation_response(c) for c in convs]


@router.get("/conversations/summaries", response_model=List[ConversationSummaryResponse])
async def list_conversation_summaries(
    workspace_id: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: Optional[int] = Query(default=None, ge=1, le=200),
    cursor_updated_at: Optional[str] = None,
    cursor_id: Optional[str] = None,
    owner_scope: Literal["all", "self", "others"] = "all",
    user: User = Depends(get_current_user),
):
    """List lightweight conversation rows without message payloads."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    cursor_updated_at_dt = _parse_conversation_time_filter(cursor_updated_at, "cursor_updated_at")
    _validate_conversation_cursor_pair(cursor_updated_at_dt, cursor_id)
    summaries = await repository.list_conversation_summaries(
        user_id=user.id,
        include_all=user.role == "admin",
        workspace_id=workspace_id,
        since=_parse_conversation_time_filter(since, "since"),
        until=_parse_conversation_time_filter(until, "until"),
        limit=limit,
        cursor_updated_at=cursor_updated_at_dt,
        cursor_id=cursor_id,
        owner_scope=owner_scope,
        **({"excluded_ids": rag.desktop_tools.locked_chats()} if desktop_launch() is not None else {}),
    )
    if desktop_launch() is not None:
        summaries = [row for row in summaries if rag.desktop_tools.can_open(row.id)]
    await _authorize_conversation_release(summaries, user=user, owner_user_id=None)
    return summaries


@router.get("/conversations/count", response_model=ConversationCountResponse)
async def count_conversations(
    workspace_id: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Return the number of conversations matching the current filter set."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    return ConversationCountResponse(
        count=await repository.count_conversations(
            user_id=user.id,
            include_all=user.role == "admin",
            workspace_id=workspace_id,
            since=_parse_conversation_time_filter(since, "since"),
            until=_parse_conversation_time_filter(until, "until"),
            **({"excluded_ids": rag.desktop_tools.locked_chats()} if desktop_launch() is not None else {}),
        )
    )


@router.get(
    "/conversations/workspace/{workspace_id}/conversation-state",
    response_model=WorkspaceConversationStateResponse,
)
async def get_workspace_conversation_state(
    workspace_id: str,
    user: User = Depends(get_current_user),
):
    """Return combined workspace conversation summaries and interrupted-task IDs."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    is_admin = user.role == "admin"
    summaries = await repository.list_conversation_summaries(
        user_id=user.id,
        include_all=is_admin,
        workspace_id=workspace_id,
    )
    interrupted_conversation_ids = await repository.get_interrupted_conversation_ids_for_workspace(workspace_id)
    return WorkspaceConversationStateResponse(
        conversations=[summary_to_conversation_response(s) for s in summaries],
        interrupted_conversation_ids=interrupted_conversation_ids,
    )


async def _build_workspaces_conversation_state_summary(
    request: WorkspaceConversationStateSummaryRequest,
    user: User,
) -> list[WorkspaceConversationStateSummaryItem]:
    """Shared batched implementation for workspace live/interrupted summaries."""
    workspace_ids = [wid.strip() for wid in request.workspace_ids if wid and wid.strip()]
    if not workspace_ids:
        return []

    deduped_workspace_ids = list(dict.fromkeys(workspace_ids))
    is_admin = user.role == "admin"

    if not is_admin:
        await asyncio.gather(*(_assert_workspace_access(workspace_id, user, "viewer") for workspace_id in deduped_workspace_ids))

    live_workspace_ids, interrupted_workspace_ids = await repository.get_workspace_task_state_summary(deduped_workspace_ids)

    return [
        WorkspaceConversationStateSummaryItem(
            workspace_id=workspace_id,
            has_live_task=workspace_id in live_workspace_ids,
            has_interrupted_task=workspace_id in interrupted_workspace_ids,
        )
        for workspace_id in deduped_workspace_ids
    ]


@router.post(
    "/conversations/workspaces/state-summary",
    response_model=List[WorkspaceConversationStateSummaryItem],
)
async def get_workspaces_conversation_state_summary(
    request: WorkspaceConversationStateSummaryRequest,
    user: User = Depends(get_current_user),
):
    """Return live/interrupted summary for multiple workspaces in one request."""
    return await _build_workspaces_conversation_state_summary(request, user)


@router.post(
    "/conversations/workspaces/state-summary-lite",
    response_model=List[WorkspaceConversationStateSummaryItem],
)
async def get_workspaces_conversation_state_summary_lite(
    request: WorkspaceConversationStateSummaryRequest,
    user: User = Depends(get_current_user),
):
    """Return workspace live/interrupted flags using batched lookups."""
    return await _build_workspaces_conversation_state_summary(request, user)


@router.post(
    "/conversations/workspaces/search",
    response_model=WorkspaceConversationSearchResponse,
)
async def search_workspaces_conversations(
    request: WorkspaceConversationSearchRequest,
    user: User = Depends(get_current_user),
):
    """Search chat text across multiple workspaces without returning full conversations."""
    query = request.query.strip()
    workspace_ids = [workspace_id.strip() for workspace_id in request.workspace_ids if workspace_id and workspace_id.strip()]
    if not query or not workspace_ids:
        return WorkspaceConversationSearchResponse(matches=[])

    deduped_workspace_ids = list(dict.fromkeys(workspace_ids))[:500]
    rows = await repository.search_workspace_conversation_rows(
        workspace_ids=deduped_workspace_ids,
        query=query,
        user_id=user.id,
        include_all=user.role == "admin",
    )

    matches: list[WorkspaceConversationSearchMatch] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        await _authorize_conversation_release(row, user=user, owner_user_id=str(row.get("user_id") or "") or None)
        workspace_id = str(row.get("workspace_id") or "")
        conversation_id = str(row.get("conversation_id") or "")
        if not workspace_id or not conversation_id or (workspace_id, conversation_id) in seen:
            continue
        seen.add((workspace_id, conversation_id))

        title = str(row.get("title") or "Untitled Chat")
        visible_text = _conversation_visible_search_text(row.get("messages"))
        snippet = _search_snippet(title, query, radius=40) or _search_snippet(visible_text, query)
        if snippet is None and query.lower() not in title.lower():
            continue
        matches.append(
            WorkspaceConversationSearchMatch(
                workspace_id=workspace_id,
                conversation_id=conversation_id,
                conversation_title=title,
                snippet=snippet,
            )
        )

    return WorkspaceConversationSearchResponse(matches=matches)


@router.post(
    "/conversations/branches/search",
    response_model=ConversationBranchSearchResponse,
)
async def search_conversation_branches(
    request: ConversationBranchSearchRequest,
    user: User = Depends(get_current_user),
):
    """Search branch-preserved chat text across explicit conversation IDs."""
    query = request.query.strip()
    conversation_ids = [conversation_id.strip() for conversation_id in request.conversation_ids if conversation_id and conversation_id.strip()]
    if not query or not conversation_ids:
        return ConversationBranchSearchResponse(matches=[])

    deduped_conversation_ids = list(dict.fromkeys(conversation_ids))[:500]
    if desktop_launch() is not None:
        deduped_conversation_ids = [cid for cid in deduped_conversation_ids if rag.desktop_tools.can_open(cid)]
    rows = await repository.search_conversation_branch_rows(
        conversation_ids=deduped_conversation_ids,
        query=query,
        user_id=user.id,
        include_all=user.role == "admin",
    )

    matches: list[ConversationBranchSearchMatch] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        await _authorize_conversation_release(row, user=user, owner_user_id=str(row.get("user_id") or "") or None)
        conversation_id = str(row.get("conversation_id") or "")
        branch_id = str(row.get("branch_id") or "")
        if not conversation_id or not branch_id or (conversation_id, branch_id) in seen:
            continue
        seen.add((conversation_id, branch_id))

        branch_kind_raw = row.get("branch_kind")
        branch_kind = str(branch_kind_raw) if branch_kind_raw else None
        if branch_kind not in {"edit", "delete", "replay", None}:
            branch_kind = None

        branch_point_raw = row.get("branch_point_index")
        branch_point_index = int(branch_point_raw) if branch_point_raw is not None else 0

        preserved_messages = [message for message in _coerce_visible_search_messages(row.get("preserved_messages")) if isinstance(message, dict)]
        visible_text = _conversation_visible_search_text(preserved_messages)
        snippet = _search_snippet(visible_text, query)
        if snippet is None:
            continue

        matches.append(
            ConversationBranchSearchMatch(
                conversation_id=conversation_id,
                branch_id=branch_id,
                branch_kind=cast(Optional[Literal["edit", "delete", "replay"]], branch_kind),
                branch_point_index=max(0, branch_point_index),
                snippet=snippet,
                preserved_messages=preserved_messages,
            )
        )

    return ConversationBranchSearchResponse(matches=matches)


@router.post("/conversations", response_model=ConversationResponse)
async def create_conversation(
    request: Optional[CreateConversationRequest] = None,
    user: User = Depends(get_current_user),
):
    """Create a new chat conversation for the current user."""
    workspace_id = request.workspace_id if request else None
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))

    title = request.title if request and request.title else "Untitled Chat"
    explicit_model = request.model if request else None
    if explicit_model:
        model = explicit_model
    else:
        app_settings = await repository.get_settings()
        model_preferences = _get_model_preferences_module()

        async def load_availability():
            return _build_model_availability_snapshot(await get_available_chat_models())

        model = await model_preferences.resolve_new_conversation_model(
            app_settings,
            user_id=user.id,
            workspace_id=workspace_id,
            availability_loader=load_availability,
        )

    conv = await repository.create_conversation(
        title=title,
        model=model,
        user_id=user.id,
        workspace_id=workspace_id,
    )
    return _to_conversation_response(conv)


@router.get(
    "/conversations/{conversation_id}/subagents/summaries",
    response_model=List[ConversationSummaryResponse],
)
async def list_subagent_conversation_summaries_route(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Return lightweight summaries of child subagent conversations."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return await repository.list_subagent_conversation_summaries(conversation_id)


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Get a specific conversation. Users can only access their own conversations."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await _authorize_conversation_release(conv, user=user, owner_user_id=conv.user_id)
    return _to_conversation_response(conv)


@timed_operation("conversation.window_access")
async def _require_conversation_window_access(conversation_id: str, workspace_id: Optional[str], user: User) -> None:
    """Apply the canonical conversation/window access gates without widening visibility."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    if not await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    ):
        raise HTTPException(status_code=404, detail="Conversation not found")


@router.get("/conversations/{conversation_id}/latest-exchange", response_model=ConversationMessageWindow)
async def get_conversation_latest_exchange(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Return the latest user/final exchange without hydrating the full transcript."""
    await _require_conversation_window_access(conversation_id, workspace_id, user)
    window = await repository.get_latest_conversation_exchange(conversation_id)
    if window is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await _authorize_conversation_release(window, user=user, owner_user_id=window.conversation.user_id)
    return window


@router.get("/conversations/{conversation_id}/message-window", response_model=ConversationMessageWindow)
async def get_conversation_message_window(
    conversation_id: str,
    cursor: str,
    limit: int = Query(default=20, ge=1, le=50),
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Return one revision-bound older transcript window."""
    await _require_conversation_window_access(conversation_id, workspace_id, user)
    try:
        window = await repository.get_conversation_message_window(conversation_id, cursor, limit)
    except ConversationWindowStaleError as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; reload messages") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if window is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await _authorize_conversation_release(window, user=user, owner_user_id=window.conversation.user_id)
    return window


@router.get("/conversations/{conversation_id}/messages/{message_index}", response_model=ConversationWindowEntry)
async def get_conversation_window_message(
    conversation_id: str,
    message_index: int,
    revision: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Hydrate a deliberate single transcript entry at an absolute index."""
    await _require_conversation_window_access(conversation_id, workspace_id, user)
    try:
        entry = await repository.get_conversation_window_message(conversation_id, message_index, revision)
    except ConversationWindowStaleError as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; reload messages") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if entry is None:
        raise HTTPException(status_code=404, detail="Conversation message not found")
    conv = await repository.get_conversation(conversation_id)
    await _authorize_conversation_release(entry, user=user, owner_user_id=getattr(conv, "user_id", None))
    return entry


@router.get(
    "/conversations/{conversation_id}/share-links",
    response_model=ConversationShareLinkListResponse,
)
async def list_conversation_share_links(
    conversation_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    return await userspace_service.list_conversation_share_links(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        base_url=get_browser_matched_origin(request),
    )


@router.get("/conversations/{conversation_id}/share-links/events")
async def stream_conversation_share_link_events(
    conversation_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    base_url = get_browser_matched_origin(request)
    initial_payload = await userspace_service.list_conversation_share_links(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        base_url=base_url,
    )

    async def event_stream() -> AsyncIterator[str]:
        last_payload: str | None = None
        payload = initial_payload
        first_iteration = True
        while True:
            if await request.is_disconnected():
                break
            try:
                if not first_iteration:
                    payload = await userspace_service.list_conversation_share_links(
                        conversation_id,
                        user.id,
                        is_admin=(user.role == "admin"),
                        base_url=base_url,
                    )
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
    "/conversations/{conversation_id}/share-links",
    response_model=ConversationShareLink,
)
async def create_conversation_share_link(
    conversation_id: str,
    request: Request,
    body: CreateConversationShareLinkRequest = Body(default_factory=CreateConversationShareLinkRequest),
    user: User = Depends(get_current_user),
):
    return await userspace_service.create_conversation_share_link(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        base_url=get_browser_matched_origin(request),
        label=body.label,
        scope_anchor_message_idx=body.scope_anchor_message_idx,
        scope_direction=body.scope_direction,
    )


@router.delete(
    "/conversations/{conversation_id}/share-links/{share_id}",
    status_code=204,
)
async def delete_conversation_share_link(
    conversation_id: str,
    share_id: str,
    user: User = Depends(get_current_user),
):
    await userspace_service.delete_conversation_share_link(
        conversation_id,
        share_id,
        user.id,
        is_admin=(user.role == "admin"),
    )
    return Response(status_code=204)


@router.put(
    "/conversations/{conversation_id}/share-links/{share_id}",
    response_model=ConversationShareLinkStatus,
)
async def update_conversation_share_link(
    conversation_id: str,
    share_id: str,
    request: Request,
    body: UpdateConversationShareLinkRequest,
    user: User = Depends(get_current_user),
):
    return await userspace_service.update_conversation_share_link_metadata(
        conversation_id,
        share_id,
        user.id,
        is_admin=(user.role == "admin"),
        base_url=get_browser_matched_origin(request),
        label=body.label,
        scope_anchor_message_idx=body.scope_anchor_message_idx,
        scope_direction=body.scope_direction,
        update_label=True,
        update_scope=True,
    )


@router.put(
    "/conversations/{conversation_id}/share-links/{share_id}/slug",
    response_model=ConversationShareLinkStatus,
)
async def update_conversation_share_link_slug(
    conversation_id: str,
    share_id: str,
    body: UpdateConversationShareSlugRequest,
    request: Request,
    user: User = Depends(get_current_user),
):
    return await userspace_service.update_conversation_share_link_slug(
        conversation_id,
        share_id,
        body.slug,
        user.id,
        is_admin=(user.role == "admin"),
        base_url=get_browser_matched_origin(request),
    )


@router.get(
    "/conversations/{conversation_id}/share-links/availability",
    response_model=ConversationShareSlugAvailabilityResponse,
)
async def check_conversation_share_slug_availability(
    conversation_id: str,
    slug: str = Query(min_length=1, max_length=120),
    share_id: Optional[str] = Query(default=None),
    user: User = Depends(get_current_user),
):
    return await userspace_service.check_conversation_share_slug_availability(
        conversation_id,
        share_id,
        slug,
        user.id,
        is_admin=(user.role == "admin"),
    )


@router.put(
    "/conversations/{conversation_id}/share-links/{share_id}/access",
    response_model=ConversationShareLinkStatus,
)
async def update_conversation_share_link_access(
    conversation_id: str,
    share_id: str,
    request: Request,
    body: dict = Body(...),
    user: User = Depends(get_current_user),
):
    share_access_request = UpdateConversationShareAccessRequest.model_validate(body)
    return await userspace_service.update_conversation_share_link_access(
        conversation_id,
        share_id,
        share_access_request,
        user.id,
        is_admin=(user.role == "admin"),
        base_url=get_browser_matched_origin(request),
    )


@router.get(
    "/public-shares/{share_token}/target",
    response_model=PublicShareTargetResponse,
)
async def resolve_public_share_target(share_token: str):
    return PublicShareTargetResponse(target_type=await userspace_service.resolve_public_share_target_by_token(share_token))


@router.get(
    "/public-shares/{owner_username}/{share_slug}/target",
    response_model=PublicShareTargetResponse,
)
async def resolve_public_share_target_by_slug(
    owner_username: str,
    share_slug: str,
):
    return PublicShareTargetResponse(
        target_type=await userspace_service.resolve_public_share_target_by_slug(
            owner_username,
            share_slug,
        )
    )


async def _shared_conversation_event_stream(
    conversation_id: str,
    *,
    user: User | None,
    owner_user_id: str | None,
):
    """SSE generator forwarding `conversation:{id}` channel events.

    Used by anonymous and authenticated subscribers of a shared conversation
    so the public chat view can react to task lifecycle and progress events
    in real time instead of polling.
    """
    context = content_protection_context(
        user_id=getattr(user, "id", None),
        owner_user_id=owner_user_id,
        surface="shared_chat",
        public=user is None,
    )
    with bind_content_protection_context(context):
        channel = f"conversation:{conversation_id}"
        queue = await task_event_bus.subscribe(channel)
        try:
            while True:
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=15.0)
                    try:
                        await authorize_history(data, context=context)
                    except Exception as exc:
                        detail = getattr(exc, "public_detail", None)
                        if not callable(detail):
                            raise
                        yield f"data: {json.dumps({'event': 'error', **cast(Callable[[], dict[str, str]], detail)()})}\n\n"
                        return
                    yield f"data: {json.dumps(data)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            task_event_bus.unsubscribe(channel, queue)


# IMPORTANT: The `/events` and `/join` routes must be registered BEFORE the slug-based
# `/shared-conversations/{owner_username}/{share_slug}` GET, otherwise FastAPI
# would match `/shared-conversations/TOKEN/events` (or `/join`) against the slug
# pattern and reject it as a missing share.
@router.get("/shared-conversations/{share_token}/events")
async def shared_conversation_events(
    share_token: str,
    request: Request,
    password: Optional[str] = None,
    user: User | None = Depends(get_current_user_optional),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record(
        share_token,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            share_token=share_token,
        ),
    )
    conversation_id = str(authorization.get("conversation_id") or "")
    if not conversation_id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return StreamingResponse(
        _shared_conversation_event_stream(
            conversation_id,
            user=user,
            owner_user_id=str(getattr(share_record, "ownerUserId", "") or "") or None,
        ),
        media_type="text/event-stream",
    )


@router.get("/shared-conversations/{owner_username}/{share_slug}/events")
async def shared_conversation_events_by_slug(
    owner_username: str,
    share_slug: str,
    request: Request,
    password: Optional[str] = None,
    user: User | None = Depends(get_current_user_optional),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record_by_slug(
        owner_username,
        share_slug,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            owner_username=owner_username,
            share_slug=share_slug,
        ),
    )
    conversation_id = str(authorization.get("conversation_id") or "")
    if not conversation_id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return StreamingResponse(
        _shared_conversation_event_stream(
            conversation_id,
            user=user,
            owner_user_id=str(getattr(share_record, "ownerUserId", "") or "") or None,
        ),
        media_type="text/event-stream",
    )


@router.post(
    "/shared-conversations/{share_token}/join",
    response_model=SharedConversationResponse,
)
async def join_shared_conversation(
    share_token: str,
    request: Request,
    password: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record(
        share_token,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            share_token=share_token,
        ),
    )
    conv = await repository.get_conversation(str(authorization.get("conversation_id") or ""))
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conv.workspace_id:
        raise HTTPException(
            status_code=400,
            detail="Workspace shared chats cannot be added to personal chats",
        )

    db = await repository._get_db()
    role = "editor" if authorization.get("can_edit") else "viewer"
    await _add_or_update_conversation_member(db, conv.id, user.id, role)
    return await _to_shared_conversation_response(
        conv,
        share_record,
        authorization,
        user,
    )


@router.post(
    "/shared-conversations/{owner_username}/{share_slug}/join",
    response_model=SharedConversationResponse,
)
async def join_shared_conversation_by_slug(
    owner_username: str,
    share_slug: str,
    request: Request,
    password: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record_by_slug(
        owner_username,
        share_slug,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            owner_username=owner_username,
            share_slug=share_slug,
        ),
    )
    conv = await repository.get_conversation(str(authorization.get("conversation_id") or ""))
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conv.workspace_id:
        raise HTTPException(
            status_code=400,
            detail="Workspace shared chats cannot be added to personal chats",
        )

    db = await repository._get_db()
    role = "editor" if authorization.get("can_edit") else "viewer"
    await _add_or_update_conversation_member(db, conv.id, user.id, role)
    return await _to_shared_conversation_response(
        conv,
        share_record,
        authorization,
        user,
    )


@router.get(
    "/shared-conversations/{share_token}",
    response_model=SharedConversationResponse,
)
async def get_shared_conversation(
    share_token: str,
    request: Request,
    password: Optional[str] = None,
    user: User | None = Depends(get_current_user_optional),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record(
        share_token,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            share_token=share_token,
        ),
    )
    conv = await repository.get_conversation(str(authorization.get("conversation_id") or ""))
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return await _to_shared_conversation_response(conv, share_record, authorization, user)


@router.get(
    "/shared-conversations/{owner_username}/{share_slug}",
    response_model=SharedConversationResponse,
)
async def get_shared_conversation_by_slug(
    owner_username: str,
    share_slug: str,
    request: Request,
    password: Optional[str] = None,
    user: User | None = Depends(get_current_user_optional),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record_by_slug(
        owner_username,
        share_slug,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            owner_username=owner_username,
            share_slug=share_slug,
        ),
    )
    conv = await repository.get_conversation(str(authorization.get("conversation_id") or ""))
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return await _to_shared_conversation_response(conv, share_record, authorization, user)


@router.post("/shared-conversations/{share_token}/messages")
async def send_shared_conversation_message(
    share_token: str,
    body: SendMessageRequest,
    request: Request,
    password: Optional[str] = None,
    user: User | None = Depends(get_current_user_optional),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record(
        share_token,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            share_token=share_token,
        ),
    )
    if not authorization.get("can_edit"):
        raise HTTPException(status_code=403, detail="Shared conversation is read-only")

    conv = await repository.get_conversation(str(authorization.get("conversation_id") or ""))
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    actor = await _shared_conversation_request_actor(conv, share_record, user)
    has_direct_access = False
    if user is not None:
        has_direct_access = await repository.check_conversation_access(
            conv.id,
            user.id,
            is_admin=(user.role == "admin"),
            workspace_id=conv.workspace_id,
        )
    blocked_tool_names = None
    workspace_context = None
    if not has_direct_access:
        blocked_tool_names = set(rag.get_blocked_config_tool_names([]))

    return await _send_background_message_to_loaded_conversation(
        conv,
        body,
        actor,
        workspace_id=conv.workspace_id,
        blocked_tool_names=blocked_tool_names,
        workspace_context=workspace_context,
        protection_context=_conversation_protection_context(
            user_id=getattr(user, "id", None),
            owner_user_id=conv.user_id,
            shared=True,
        ),
    )


@router.post("/shared-conversations/{owner_username}/{share_slug}/messages")
async def send_shared_conversation_message_by_slug(
    owner_username: str,
    share_slug: str,
    body: SendMessageRequest,
    request: Request,
    password: Optional[str] = None,
    user: User | None = Depends(get_current_user_optional),
):
    share_record, authorization = await userspace_service.get_authorized_shared_conversation_record_by_slug(
        owner_username,
        share_slug,
        current_user=user,
        password=password,
        share_auth_token=share_auth_token_from_request(
            request.headers,
            request.cookies,
            owner_username=owner_username,
            share_slug=share_slug,
        ),
    )
    if not authorization.get("can_edit"):
        raise HTTPException(status_code=403, detail="Shared conversation is read-only")

    conv = await repository.get_conversation(str(authorization.get("conversation_id") or ""))
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    actor = await _shared_conversation_request_actor(conv, share_record, user)
    has_direct_access = False
    if user is not None:
        has_direct_access = await repository.check_conversation_access(
            conv.id,
            user.id,
            is_admin=(user.role == "admin"),
            workspace_id=conv.workspace_id,
        )
    blocked_tool_names = None
    workspace_context = None
    if not has_direct_access:
        blocked_tool_names = set(rag.get_blocked_config_tool_names([]))

    return await _send_background_message_to_loaded_conversation(
        conv,
        body,
        actor,
        workspace_id=conv.workspace_id,
        blocked_tool_names=blocked_tool_names,
        workspace_context=workspace_context,
        protection_context=_conversation_protection_context(
            user_id=getattr(user, "id", None),
            owner_user_id=conv.user_id,
            shared=True,
        ),
    )


@router.get(
    "/conversations/{conversation_id}/provider-debug-prompts",
    response_model=ProviderPromptDebugListResponse,
)
async def list_conversation_provider_debug_prompts(
    conversation_id: str,
    limit: int = 100,
    before: Optional[datetime] = None,
    message_index: int = Query(..., ge=0),
    workspace_id: Optional[str] = None,
    user: User = Depends(require_admin),
):
    """List provider prompt debug records for a conversation (admin + DEBUG_MODE only)."""
    if not DEBUG_MODE:
        raise HTTPException(status_code=404, detail="Debug prompt capture is disabled")

    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=True,
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    records = await repository.list_provider_prompt_debug_records_for_conversation(
        conversation_id,
        limit=limit,
        before=before,
        message_index=message_index,
    )
    conversation = await repository.get_conversation(conversation_id)
    await _authorize_conversation_release(
        records,
        user=user,
        owner_user_id=getattr(conversation, "user_id", None),
    )

    def _content_to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, (int, float, bool)):
            return str(content)
        try:
            return json.dumps(content, ensure_ascii=True, default=str)
        except Exception:
            return str(content)

    enriched_records: list[ProviderPromptDebugRecord] = []
    for record in records:
        total_prompt_tokens = 0
        for message in record.rendered_provider_messages:
            if not isinstance(message, dict):
                continue
            text = _content_to_text(message.get("content"))
            if text:
                total_prompt_tokens += count_tokens(text)

        enriched_records.append(record.model_copy(update={"prompt_token_count": total_prompt_tokens}))

    return ProviderPromptDebugListResponse(records=enriched_records)


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Delete a conversation. Users can only delete their own conversations."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)

    success = await repository.delete_conversation(conversation_id)
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"message": "Conversation deleted"}


@router.patch("/conversations/{conversation_id}/title", response_model=ConversationResponse)
async def update_conversation_title(
    conversation_id: str,
    body: dict,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Update a conversation's title. Users can only update their own conversations."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    existing_conv = await repository.get_conversation(conversation_id)
    if not existing_conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(existing_conv)

    title = body.get("title", "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title is required")

    conv = await repository.update_conversation_title(conversation_id, title)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return _to_conversation_response(conv)


@router.patch("/conversations/{conversation_id}/model", response_model=ConversationResponse)
async def update_conversation_model(
    conversation_id: str,
    body: dict,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Update a conversation's model. Users can only update their own conversations."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    existing_conv = await repository.get_conversation(conversation_id)
    if not existing_conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(existing_conv)

    model = body.get("model", "").strip()
    model = model.lstrip("/")
    if not model:
        raise HTTPException(status_code=400, detail="Model is required")

    provider = _normalize_conversation_model_provider(body.get("provider"))

    stored_model = f"{provider}::{model}" if provider else model

    if provider:
        await _validate_conversation_model_selection(
            provider=provider,
            model_id=model,
            include_directory_models=False,
            force_refresh=(provider == "github_copilot"),
        )

    conv = await repository.update_conversation_model(conversation_id, stored_model)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return _to_conversation_response(conv)


@router.patch(
    "/conversations/{conversation_id}/tool-output-mode",
    response_model=ConversationResponse,
)
async def update_conversation_tool_output_mode(
    conversation_id: str,
    body: dict,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Update a conversation's tool output mode. Users can only update their own conversations."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    existing_conv = await repository.get_conversation(conversation_id)
    if not existing_conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(existing_conv)

    mode = body.get("tool_output_mode", "").strip()
    if mode not in ["default", "show", "hide", "auto"]:
        raise HTTPException(
            status_code=400,
            detail="tool_output_mode must be 'default', 'show', 'hide', or 'auto'",
        )

    conv = await repository.update_conversation_tool_output_mode(conversation_id, mode)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return _to_conversation_response(conv)


@router.post("/conversations/{conversation_id}/truncate", response_model=ConversationResponse)
async def truncate_conversation(
    conversation_id: str,
    keep_count: int,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Truncate conversation messages to keep only the first N messages.
    Used when editing/resending a message to remove subsequent messages.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    existing_conv = await repository.get_conversation(conversation_id)
    if not existing_conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(existing_conv)

    conv = await repository.truncate_messages(conversation_id, keep_count)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return _to_conversation_response(conv)


@router.post("/conversations/{conversation_id}/compact", response_model=ChatTaskResponse)
async def compact_conversation(
    conversation_id: str,
    request: CompactConversationRequest = Body(default_factory=CompactConversationRequest),
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
) -> ChatTaskResponse:
    """Compact provider context in a linked background task."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)
    if conv.active_task_id:
        raise HTTPException(status_code=409, detail="Conversation is currently processing")

    snapshot_message_count = len(conv.messages)
    snapshot_tail_message_id = conv.messages[-1].message_id if conv.messages else None
    desktop_options: dict[str, Any] = {}
    if desktop_launch() is not None:
        from ragtime import desktop_models  # inline-import: keep

        view = desktop_options["desktop_view"] = await desktop_models.snapshot(rag)
        # Like sending, compaction of an older chat uses the saved model.
        if saved_model := (view._app_settings or {}).get("default_chat_model"):
            conv = conv.model_copy(update={"model": saved_model})
        if request.replace_message_id or request.replace_message_index is not None:
            await _find_compaction_split_index_for_context([], 0, model=conv.model, **desktop_options)

    replace_marker_index: Optional[int] = None
    if request.replace_message_id:
        replace_marker_index = next(
            (idx for idx, message in enumerate(conv.messages) if (message.message_id or "") == request.replace_message_id),
            None,
        )
    elif request.replace_message_index is not None and 0 <= request.replace_message_index < len(conv.messages):
        replace_marker_index = request.replace_message_index

    if request.replace_message_id or request.replace_message_index is not None:
        if replace_marker_index is None:
            raise HTTPException(status_code=404, detail="Compaction marker not found")
        if conv.messages[replace_marker_index].role != "compaction":
            raise HTTPException(status_code=400, detail="Selected message is not a compaction marker")
        if request.create_revision_branch:
            branch = await repository.create_conversation_snapshot_branch(
                conversation_id=conversation_id,
                branch_point_index=replace_marker_index,
                branch_kind=ConversationBranchKind.EDIT,
                user_id=user.id,
                parent_branch_id=conv.active_branch_id,
            )
            if not branch:
                raise HTTPException(status_code=500, detail="Failed to create compaction revision branch")
        previous_marker_index = max(
            (idx for idx, message in enumerate(conv.messages[:replace_marker_index]) if message.role == "compaction"),
            default=-1,
        )
        split_index, messages_to_summarize = _find_compaction_split_index(
            conv.messages[:replace_marker_index],
            request.keep_recent_pairs,
        )
        if not messages_to_summarize:
            split_index = replace_marker_index
            summarize_start = previous_marker_index if previous_marker_index >= 0 else 0
            messages_to_summarize = conv.messages[summarize_start:replace_marker_index]
    else:
        split_index, messages_to_summarize = await _find_compaction_split_index_for_context(
            conv.messages,
            request.keep_recent_pairs,
            model=conv.model,
            **desktop_options,
        )

    if len(messages_to_summarize) < 2:
        raise HTTPException(
            status_code=400,
            detail="Conversation does not have enough older uncompressed history to compact yet.",
        )

    try:
        task_id = await background_task_service.start_compaction_async(
            conversation_id,
            model=conv.model,
            messages_to_summarize=messages_to_summarize,
            compaction_index=split_index,
            snapshot_message_count=snapshot_message_count,
            snapshot_tail_message_id=snapshot_tail_message_id,
            snapshot_user_id=user.id,
            snapshot_parent_branch_id=conv.active_branch_id,
            caller_user_id=user.id,
            replace_message_id=request.replace_message_id,
            replace_message_index=replace_marker_index,
            **desktop_options,
        )
    except Exception as exc:
        if isinstance(exc, RuntimeError) and str(exc) == "Conversation is busy":
            raise HTTPException(status_code=409, detail="Conversation is busy") from exc
        if desktop_options:
            code, message = desktop_models.safe_failure(exc)
            desktop_models.log_failure(exc, code)
            raise HTTPException(503, {"code": code, "message": message}) from None
        raise
    task = await repository.get_chat_task(task_id)
    if not task:
        raise HTTPException(status_code=500, detail="Failed to start compaction task")
    return _to_chat_task_response(task)


@router.patch("/conversations/{conversation_id}/compaction-marker", response_model=ConversationResponse)
async def update_conversation_compaction_marker(
    conversation_id: str,
    request: UpdateConversationCompactionRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
) -> ConversationResponse:
    """Update a persisted compaction marker summary."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    summary = request.summary.strip()
    if not summary:
        raise HTTPException(status_code=400, detail="Compaction summary cannot be empty")
    if not request.message_id and request.message_index is None:
        raise HTTPException(status_code=400, detail="message_id or message_index is required")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)

    target_index: Optional[int] = None
    if request.message_id:
        target_index = next(
            (idx for idx, message in enumerate(conv.messages) if (message.message_id or "") == request.message_id),
            None,
        )
    elif request.message_index is not None and 0 <= request.message_index < len(conv.messages):
        target_index = request.message_index

    if target_index is None:
        raise HTTPException(status_code=404, detail="Compaction marker not found")
    if conv.messages[target_index].role != "compaction":
        raise HTTPException(status_code=400, detail="Selected message is not a compaction marker")

    if request.create_revision_branch:
        branch = await repository.create_conversation_snapshot_branch(
            conversation_id=conversation_id,
            branch_point_index=target_index,
            branch_kind=ConversationBranchKind.EDIT,
            user_id=user.id,
            parent_branch_id=conv.active_branch_id,
        )
        if not branch:
            raise HTTPException(status_code=500, detail="Failed to create compaction revision branch")

    updated = await repository.update_compaction_marker_summary(
        conversation_id,
        summary,
        message_id=request.message_id,
        message_index=target_index,
    )
    if not updated:
        raise HTTPException(status_code=409, detail="Conversation changed while saving compaction marker")

    return _to_conversation_response(updated)


@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/restore-snapshot",
    response_model=MessageSnapshotRestoreResponse,
)
async def restore_message_snapshot(
    conversation_id: str,
    message_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Combined rollback: restore the workspace snapshot anchored to a chat
    message and rewind the chat to the link's stored ``restore_message_count``.

    Direct rollback semantics — no auto pre-preserve snapshot or branch is
    created. The link is upserted with "latest snapshot wins" per message,
    so repeat clicks resolve to the most recent snapshot for that message.
    """
    await _assert_workspace_access(workspace_id, user, "editor")
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)

    effective_workspace_id = workspace_id or conv.workspace_id
    if not effective_workspace_id:
        raise HTTPException(
            status_code=400,
            detail="Snapshot restore is only supported for workspace conversations",
        )

    link = await repository.get_message_snapshot_link(conversation_id, message_id)
    if not link:
        raise HTTPException(
            status_code=404,
            detail="No snapshot link exists for this message",
        )

    link_workspace_id = link.get("workspace_id")
    if link_workspace_id and link_workspace_id != effective_workspace_id:
        raise HTTPException(
            status_code=409,
            detail="Snapshot link belongs to a different workspace",
        )

    snapshot_id = link["snapshot_id"]
    restore_count = int(link["restore_message_count"])

    try:
        await userspace_service.restore_snapshot(effective_workspace_id, snapshot_id, user.id)
    except Exception as e:
        logger.warning(f"Failed to restore snapshot {snapshot_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to restore snapshot: {e}") from e

    try:
        await userspace_runtime_service.invalidate_workspace_runtime_state(effective_workspace_id)
    except Exception as e:
        logger.warning(f"Failed to invalidate runtime state after message snapshot restore: {e}")

    truncated = await repository.truncate_messages(conversation_id, restore_count)
    if truncated is None:
        raise HTTPException(
            status_code=500,
            detail="Workspace was restored but chat truncation failed",
        )
    decorated = await repository.attach_message_snapshot_links(truncated)
    if decorated is None:
        decorated = truncated

    return MessageSnapshotRestoreResponse(
        conversation=_to_conversation_response(decorated),
        restored_snapshot_id=snapshot_id,
        restored_message_count=restore_count,
    )


# -------------------------------------------------------------------------
# Conversation Branch Endpoints
# -------------------------------------------------------------------------


async def _create_workspace_chat_branch_auto_snapshot(
    workspace_id: Optional[str],
    user_id: str,
    from_message_index: int,
    auto_snapshot: bool,
) -> Optional[str]:
    """Best-effort workspace snapshot creation before a chat branch mutation."""
    if not auto_snapshot or not workspace_id:
        return None

    try:
        should_create_snapshot = await userspace_service.should_create_snapshot_for_workspace_chat_branch(
            workspace_id,
            user_id,
        )
    except Exception as e:
        logger.warning(f"Failed to determine whether chat branch auto-snapshot is needed: {e}")
        should_create_snapshot = True

    if not should_create_snapshot:
        return None

    try:
        snapshot = await userspace_service.create_snapshot(
            workspace_id,
            user_id,
            message=f"Auto-snapshot before chat branch at message {from_message_index}",
            auto_sync_to_scm=False,
        )
        return snapshot.id
    except Exception as e:
        logger.warning(f"Failed to auto-create snapshot for branch: {e}")
        return None


async def _link_branch_snapshot_to_anchor_message(
    *,
    conversation_id: str,
    workspace_id: Optional[str],
    associated_snapshot_id: Optional[str],
    from_message_index: int,
    pre_branch_messages: List[ChatMessage],
    branch: ConversationBranch,
) -> None:
    """Anchor a branch auto-snapshot to the original branch-point message.

    Lets the in-chat restore action resolve the snapshot after a branch
    switch. Preserves any existing link on that message so a delete rollback
    continues to target the user-visible snapshot it was already associated
    with.
    """
    if not associated_snapshot_id or not workspace_id:
        return

    anchor_msg: Optional[ChatMessage] = None
    if 0 <= from_message_index < len(pre_branch_messages):
        anchor_msg = pre_branch_messages[from_message_index]
    elif branch.preserved_messages:
        anchor_msg = branch.preserved_messages[0]

    if not anchor_msg or not anchor_msg.message_id or anchor_msg.snapshot_restore:
        return

    keep_count = from_message_index + 1 if anchor_msg.role == "user" else from_message_index
    try:
        await repository.upsert_message_snapshot_link(
            conversation_id=conversation_id,
            workspace_id=workspace_id,
            message_id=anchor_msg.message_id,
            snapshot_id=associated_snapshot_id,
            restore_message_count=max(keep_count, 0),
        )
    except Exception as e:
        logger.warning(f"Failed to link branch snapshot to anchor message: {e}")


@router.get(
    "/conversations/{conversation_id}/branches",
    response_model=List[ConversationBranchSummary],
)
async def list_conversation_branches(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """List all branches for a conversation."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return await repository.get_conversation_branches(conversation_id)


@router.get(
    "/conversations/{conversation_id}/branch-points",
    response_model=List[ConversationBranchPointInfo],
)
async def list_conversation_branch_points(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """List branches grouped by branch point index for UI rendering."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    branches = await repository.get_conversation_branches(conversation_id)
    active_branch_id = await repository.get_conversation_active_branch_id(conversation_id)

    # Group by branch_point_index
    points: dict[int, list[ConversationBranchSummary]] = {}
    for b in branches:
        points.setdefault(b.branch_point_index, []).append(b)

    return [
        ConversationBranchPointInfo(
            branch_point_index=idx,
            branches=point_branches,
            active_branch_id=active_branch_id,
        )
        for idx, point_branches in sorted(points.items())
    ]


@router.post(
    "/conversations/{conversation_id}/branches",
    response_model=ConversationBranchSummary,
)
async def create_conversation_branch(
    conversation_id: str,
    request: CreateConversationBranchRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Create a new branch at a message edit point.

    Preserves the original messages from the edit point onward, optionally
    creates a UserSpace snapshot before branching (for workspace chats).
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if request.from_message_index < 0 or request.from_message_index > len(conv.messages):
        raise HTTPException(status_code=400, detail="Invalid message index")

    # Refuse to branch while a chat task is actively streaming/processing
    if conv.active_task_id:
        # Check whether the task is still live before rejecting
        active_task = await repository.get_active_task_for_conversation(conversation_id)
        if active_task:
            raise HTTPException(
                status_code=409,
                detail="Cannot branch conversation while a chat is in progress. Wait for the current response to finish before editing.",
            )

    associated_snapshot_id = await _create_workspace_chat_branch_auto_snapshot(
        workspace_id,
        user.id,
        request.from_message_index,
        request.auto_snapshot,
    )

    try:
        branch = await repository.create_conversation_branch(
            conversation_id=conversation_id,
            branch_point_index=request.from_message_index,
            branch_kind=request.branch_kind,
            user_id=user.id,
            parent_branch_id=conv.active_branch_id,
            associated_snapshot_id=associated_snapshot_id,
        )
    except ConversationBranchMutationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if not branch:
        logger.warning(
            "Repository returned None for branch creation: conversation=%s index=%s",
            conversation_id,
            request.from_message_index,
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to create branch.",
        )

    await _link_branch_snapshot_to_anchor_message(
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        associated_snapshot_id=associated_snapshot_id,
        from_message_index=request.from_message_index,
        pre_branch_messages=conv.messages,
        branch=branch,
    )

    # Return summary
    branches = await repository.get_conversation_branches(conversation_id)
    for b in branches:
        if b.id == branch.id:
            return b

    raise HTTPException(
        status_code=500,
        detail="Branch created but not found in the database after creation.",
    )


class EditResendRequest(SendMessageRequest):
    """Request to replace a branch tail with an edited user message and regenerate."""

    from_message_index: int
    branch_kind: ConversationBranchKind = ConversationBranchKind.EDIT
    auto_snapshot: bool = True


class EditResendResponse(BaseModel):
    """Branch, conversation, and background task created by an edit-resend operation."""

    branch: ConversationBranchSummary
    conversation: ConversationResponse
    task: ChatTaskResponse


@router.post(
    "/conversations/{conversation_id}/branches/edit-resend",
    response_model=EditResendResponse,
)
async def edit_resend_conversation_branch(
    conversation_id: str,
    request: EditResendRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Atomically replace a branch tail with an edited message and start generation."""
    desktop_grant = rag.desktop_tools.queue_stamp(conversation_id) if desktop_launch() is not None else None
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)

    _, blocked_tool_names, workspace_context = await _resolve_workspace_runtime_scope(
        conv,
        user,
        workspace_id,
        "editor",
    )

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message is required")
    user_message = request.message if request.branch_kind == ConversationBranchKind.REPLAY else request.message.strip()

    current_time_context = _build_current_time_prompt_context(request)
    ui_theme_context = _build_ui_theme_prompt_context(request)
    associated_snapshot_id = await _create_workspace_chat_branch_auto_snapshot(
        workspace_id,
        user.id,
        request.from_message_index,
        request.auto_snapshot,
    )
    branch, updated_conversation, claimed_task, outcome = await repository.create_branch_and_start_edit_resend(
        conversation_id,
        request.from_message_index,
        user_message,
        branch_kind=request.branch_kind,
        user_id=user.id,
        parent_branch_id=conv.active_branch_id,
        associated_snapshot_id=associated_snapshot_id,
    )
    outcome_statuses = {
        "conversation_not_found": (404, "Conversation not found"),
        "invalid_branch_point": (400, "Invalid message index"),
        "active_task": (409, "Cannot branch conversation while a chat is in progress. Wait for the current response to finish before editing."),
        "claim_failed": (409, "Conversation was claimed by another request. Please try again."),
    }
    if outcome in outcome_statuses:
        status_code, detail = outcome_statuses[outcome]
        raise HTTPException(status_code=status_code, detail=detail)
    if outcome != "created" or not branch or not updated_conversation or not claimed_task:
        raise HTTPException(status_code=500, detail="Failed to create edit-resend background task")

    await _link_branch_snapshot_to_anchor_message(
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        associated_snapshot_id=associated_snapshot_id,
        from_message_index=request.from_message_index,
        pre_branch_messages=conv.messages,
        branch=branch,
    )

    conv = updated_conversation
    try:
        resolved_model = await _validate_generation_ready_after_user_message(
            conversation_id,
            conv.model,
            user_id=conv.user_id,
            caller_user_id=user.id,
            workspace_id=conv.workspace_id,
        )
        conv = await _apply_validated_conversation_model(conversation_id, conv, resolved_model)
    except BaseException:
        await _cancel_returned_claim(claimed_task.id)
        raise

    try:
        task = await _create_background_chat_task_after_user_message(
            conversation_id=conversation_id,
            user_message=user_message,
            user=user,
            conv=conv,
            blocked_tool_names=blocked_tool_names,
            workspace_context=workspace_context,
            current_time_context=current_time_context,
            ui_theme_context=ui_theme_context,
            disabled_builtin_tool_ids=set(conv.disabled_builtin_tool_ids),
            existing_task_id=claimed_task.id,
            desktop_grant=desktop_grant,
        )
    except BaseException:
        await _cancel_returned_claim(claimed_task.id)
        raise

    schedule_title_generation(conversation_id, user_message, user_id=user.id)
    branches = await repository.get_conversation_branches(conversation_id)
    branch_summary = next((candidate for candidate in branches if candidate.id == branch.id), None)
    if not branch_summary:
        raise HTTPException(status_code=500, detail="Branch created but not found in the database after creation.")

    return EditResendResponse(
        branch=branch_summary,
        conversation=_to_conversation_response(conv),
        task=_to_chat_task_response(task),
    )


@router.post(
    "/conversations/{conversation_id}/branches/switch",
    response_model=ConversationResponse,
)
async def switch_conversation_branch(
    conversation_id: str,
    request: SwitchConversationBranchRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Switch to a different conversation branch.

    Saves current downstream messages to the current branch, then
    restores the target branch's messages.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    try:
        conv = await repository.switch_conversation_branch(conversation_id, request.branch_id)
    except ConversationBranchMutationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if not conv:
        raise HTTPException(status_code=404, detail="Branch not found")

    decorated = await repository.attach_message_snapshot_links(conv)
    return _to_conversation_response(decorated or conv)


@router.post(
    "/conversations/{conversation_id}/branches/release",
    response_model=ConversationResponse,
)
async def release_conversation_branch(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Release the active branch and return the conversation to the live path.

    Stashes the current downstream messages back into the active branch so
    the user can round-trip between the restored and post-delete views via
    the "Current" option in the branch nav.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    try:
        conv = await repository.release_conversation_branch(conversation_id)
    except ConversationBranchMutationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    decorated = await repository.attach_message_snapshot_links(conv)
    return _to_conversation_response(decorated or conv)


@router.delete(
    "/conversations/{conversation_id}/branches/{branch_id}",
)
async def delete_conversation_branch(
    conversation_id: str,
    branch_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Delete a conversation branch."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    try:
        deleted = await repository.delete_conversation_branch(conversation_id, branch_id)
    except ConversationBranchMutationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Branch not found")

    return {"status": "deleted", "branch_id": branch_id}


@router.post("/conversations/{conversation_id}/messages")
async def send_message(
    conversation_id: str,
    request: SendMessageRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Send a message to a conversation and get a response.
    Non-streaming version.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))

    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Get conversation
    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)
    return await _send_message_to_loaded_conversation(
        conv,
        request,
        user,
        workspace_id=workspace_id,
    )


@router.post("/conversations/{conversation_id}/messages/stream")
async def send_message_stream(
    conversation_id: str,
    request: SendMessageRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    """
    Send a message to a conversation and stream the response.
    Returns SSE stream of tokens.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))

    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Get conversation
    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)

    _, blocked_tool_names, workspace_context = await _resolve_workspace_runtime_scope(
        conv,
        user,
        workspace_id,
        _workspace_chat_required_role(workspace_id),
    )

    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    context = _conversation_protection_context(user_id=user.id, owner_user_id=conv.user_id, workspace_id=workspace_id)
    try:
        with bind_content_protection_context(context):
            await authorize_inbound(user_message, context=context)
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    try:
        with bind_content_protection_context(context):
            await repository.add_message(conversation_id, "user", user_message)
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise

    # Refresh conversation to get updated messages
    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=500, detail="Failed to store message")

    resolved_model = await _validate_generation_ready_after_user_message(
        conversation_id,
        conv.model,
        user_id=conv.user_id,
        caller_user_id=user.id,
        workspace_id=conv.workspace_id,
    )
    conv = await _apply_validated_conversation_model(conversation_id, conv, resolved_model)
    schedule_title_generation(conversation_id, user_message, user_id=user.id)

    generation_surface: GenerationSurface = "userspace" if conv.workspace_id else "chat"
    # History expansion can invoke the configured model for attachments, so it
    # must use the same persisted-conversation scope as the main turn.
    with generation_context(generation_surface, user.id, conv.user_id):
        chat_history = await _build_chat_history_for_conversation(
            conv.messages[:-1],
            conversation_id=conversation_id,
            user_id=user.id,
            workspace_id=conv.workspace_id,
            model_id=conv.model,
        )

        current_user_message = parse_message_content(user_message)
        if not isinstance(current_user_message, str):
            current_user_message, _ = await rag.preprocess_message_content_async(
                current_user_message,
                conversation_id=conversation_id,
                user_id=user.id,
                owner_user_id=conv.user_id,
                workspace_id=conv.workspace_id,
                model_id=conv.model,
            )

    input_est = _estimate_input_tokens(user_message, chat_history)
    stream_attempt_id = await create_usage_attempt(
        user_id=user.id,
        request_source="ui",
        provider=conv.model or "",
        model=conv.model or "",
        conversation_id=conversation_id,
        input_tokens=input_est,
    )
    current_time_context = _build_current_time_prompt_context(request)
    ui_theme_context = _build_ui_theme_prompt_context(request)

    async def _stream_response() -> AsyncGenerator[str, None]:
        """Generate streaming response tokens."""
        chunk_id = f"chatcmpl-{int(time.time())}"
        full_response = ""
        chronological_events: list[dict[str, Any]] = []  # Collect events in order (content and tools)
        current_tool_call: dict[str, Any] | None = None  # Track current tool call being built
        reasoning_block_started_at: datetime | None = None
        current_user_context = _build_current_user_prompt_context(user)

        async def response_events() -> AsyncGenerator[Any, None]:
            """Close the upstream generator when the SSE client disconnects."""
            async with aclosing(
                rag.process_query_stream(
                    current_user_message,
                    chat_history,
                    is_ui=True,
                    blocked_tool_names=blocked_tool_names,
                    workspace_context=workspace_context,
                    conversation_model=conv.model,
                    conversation_id=conversation_id,
                    user_id=user.id,
                    owner_user_id=conv.user_id,
                    current_user_context=current_user_context,
                    current_time_context=current_time_context,
                    ui_theme_context=ui_theme_context,
                    message_index=len(conv.messages),
                    disabled_builtin_tool_ids=set(conv.disabled_builtin_tool_ids),
                    protection_surface="workspace_chat" if workspace_id else "chat",
                )
            ) as stream:
                async for event in stream:
                    yield event

        event_stream = response_events()
        try:
            # Use UI agent (with chart tool and enhanced prompt)
            async for event in event_stream:
                # Handle structured tool events
                if isinstance(event, dict):
                    event_type = event.get("type")
                    if event_type == "tool_start":
                        # Start tracking a new tool call
                        current_tool_call = {
                            "type": "tool",
                            "channel": "commentary",
                            "tool": event.get("tool"),
                            "input": event.get("input"),
                        }
                        tool_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": conv.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_call": {
                                            "type": "start",
                                            "tool": event.get("tool"),
                                            "input": event.get("input"),
                                        }
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(tool_chunk)}\n\n"
                    elif event_type == "tool_end":
                        # Complete the current tool call and save it
                        if current_tool_call is not None:
                            current_tool_call["output"] = event.get("output")
                            chronological_events.append(current_tool_call)
                            current_tool_call = None
                        tool_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": conv.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_call": {
                                            "type": "end",
                                            "tool": event.get("tool"),
                                            "output": event.get("output"),
                                        }
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(tool_chunk)}\n\n"
                    elif event_type == "reasoning":
                        # Reasoning/thinking content from LLM
                        reasoning_text = event.get("content", "")
                        if reasoning_text:
                            reasoning_block_started_at = append_reasoning_event(
                                chronological_events,
                                reasoning_text,
                                reasoning_block_started_at,
                            )

                            reasoning_chunk = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": conv.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"reasoning": reasoning_text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(reasoning_chunk)}\n\n"
                else:
                    # Handle regular text tokens
                    token = event
                    full_response += token
                    if reasoning_block_started_at is not None:
                        finalize_reasoning_block(chronological_events, reasoning_block_started_at)
                        reasoning_block_started_at = None
                    # Add content events when we get text (batch them for efficiency)
                    if chronological_events and chronological_events[-1].get("type") == "content":
                        # Append to last content event
                        chronological_events[-1]["content"] += token
                    else:
                        # Start new content event
                        chronological_events.append({"type": "content", "channel": "final", "content": token})

                    chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": conv.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": token},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
            if reasoning_block_started_at is not None:
                finalize_reasoning_block(chronological_events, reasoning_block_started_at)
                reasoning_block_started_at = None

            # Persist the full response using chronological events.
            persisted_conv = await repository.add_message(
                conversation_id,
                "assistant",
                full_response,
                events=chronological_events if chronological_events else None,
            )
            await _link_assistant_snapshot_tool_calls(persisted_conv, workspace_id)

            # Finalize usage attempt on success
            output_est = _estimate_output_tokens(full_response, chronological_events)
            await finalize_usage_attempt(
                stream_attempt_id,
                status="completed",
                output_tokens=output_est,
                input_tokens=input_est,
            )

            # Final chunk
            final_chunk = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": conv.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        except Exception as e:
            protection_error = e if isinstance(e, ContentProtectionError) else None
            is_protection_error = protection_error is not None
            if is_protection_error:
                logger.warning("Streaming response stopped by content protection")
            else:
                logger.exception("Error in streaming response")

            raw_error = str(e)
            friendly_error = "An error occurred while generating the response. Please try again."
            if protection_error is not None:
                await _persist_content_protection_denial(conversation_id, protection_error)
                friendly_error = str(protection_error.public_detail().get("message") or "This content is not available under your access profile.")

            max_iters = None
            if rag and getattr(rag, "agent_executor", None):
                max_iters = getattr(rag.agent_executor, "max_iterations", None)

            if not is_protection_error and ("iteration" in raw_error.lower() or "max iterations" in raw_error.lower()):
                limit_text = f" ({max_iters})" if max_iters else ""
                friendly_error = f"Stopped after reaching the max_iterations limit{limit_text}. Please narrow the request or retry."

            # Generic failures retain recoverable progress; a protection denial
            # must never retain model output or tool payloads.
            if is_protection_error:
                full_response = ""
                chronological_events.clear()
                current_tool_call = None
            elif current_tool_call is not None:
                current_tool_call["output"] = "(interrupted)"
                chronological_events.append(current_tool_call)

            if reasoning_block_started_at is not None:
                finalize_reasoning_block(chronological_events, reasoning_block_started_at)
                reasoning_block_started_at = None

            # Persist whatever we have so far using chronological events only.
            combined_response = full_response.strip()
            if friendly_error:
                combined_response = f"{combined_response}\n\n{friendly_error}" if combined_response else friendly_error

            if not is_protection_error:
                try:
                    persisted_err_conv = await repository.add_message(
                        conversation_id,
                        "assistant",
                        combined_response,
                        events=chronological_events if chronological_events else None,
                    )
                    await _link_assistant_snapshot_tool_calls(persisted_err_conv, workspace_id)
                except Exception:
                    logger.exception("Failed to persist assistant message after error")

            # Finalize usage attempt on failure
            output_est = _estimate_output_tokens(full_response, chronological_events)
            await finalize_usage_attempt(
                stream_attempt_id,
                status="failed",
                output_tokens=output_est,
                failure_reason=(protection_error.code if protection_error is not None else raw_error[:500]) if raw_error else None,
            )

            error_chunk = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": conv.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": f"\n\n{friendly_error}"},
                        "finish_reason": "error",
                    }
                ],
            }
            if protection_error is not None:
                error_chunk["error"] = protection_error.public_detail()
            yield f"data: {json.dumps(error_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            await event_stream.aclose()

    async def stream_response() -> AsyncGenerator[str, None]:
        protection_context = _conversation_protection_context(
            user_id=user.id,
            owner_user_id=conv.user_id,
            workspace_id=workspace_id,
        )
        # StreamingResponse consumes this generator after the route returns.
        # Bind generation policy for the iterator lifetime, not response setup.
        with generation_context(generation_surface, user.id, conv.user_id), bind_content_protection_context(protection_context):
            async with aclosing(_stream_response()) as stream:
                async for chunk in stream:
                    yield chunk

    return StreamingResponse(stream_response(), media_type="text/event-stream")


# =============================================================================
# Retry Visualization Endpoint
# =============================================================================


class RetryTerminalToolRequest(BaseModel):
    tool_config_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Tool config ID to replay",
    )
    builtin_tool_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description=("Optional built-in tool ID to replay when no tool config is used (currently supports run_chat_diagnostic_command)."),
    )
    input: dict[str, Any] = Field(
        default_factory=dict,
        description="Captured tool input to replay through the configured tool",
    )


class RetryTerminalToolResponse(BaseModel):
    success: bool
    output: Optional[str] = None
    error: Optional[str] = None


RERUNNABLE_TOOL_TYPES = frozenset(
    {
        ToolType.SSH_SHELL,
        ToolType.WINDOWS_SHELL,
        ToolType.ODOO_SHELL,
        ToolType.POSTGRES,
        ToolType.MYSQL,
        ToolType.MSSQL,
        ToolType.INFLUXDB,
    }
)


_REPLAY_KEEPALIVE_SECONDS = 15


async def _invoke_retry_terminal_tool(tool: Any, tool_input: dict[str, Any], maximum: int) -> RetryTerminalToolResponse:
    token = http_tool_call.set(True)
    try:
        requested = tool_input.get("timeout")
        if requested is not None and (type(requested) is not int or requested < 0):
            return RetryTerminalToolResponse(success=False, error="Timeout must be a non-negative integer.")
        timeout_seconds = resolve_http_tool_timeout(requested, maximum)
        output = await asyncio.wait_for(
            tool.ainvoke({**tool_input, "timeout": timeout_seconds}),
            timeout=timeout_seconds or None,
        )
        return RetryTerminalToolResponse(success=True, output=str(output))
    except asyncio.TimeoutError:
        duration = f" after {timeout_seconds} seconds" if timeout_seconds else ""
        return RetryTerminalToolResponse(success=True, output=f"Error: Replay query timed out{duration}.")
    except Exception as exc:
        logger.exception("Error replaying tool call")
        return RetryTerminalToolResponse(success=False, error=str(exc))
    finally:
        http_tool_call.reset(token)


def _terminal_replay_response(tool: Any, tool_input: dict[str, Any], maximum: int) -> StreamingResponse:
    async def stream() -> AsyncIterator[bytes]:
        task = asyncio.create_task(_invoke_retry_terminal_tool(tool, tool_input, maximum))
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=_REPLAY_KEEPALIVE_SECONDS)
                if not done:
                    # Leading JSON whitespace keeps the browser's existing
                    # response.json() contract and prevents a silent upstream.
                    yield b"\n"
            yield task.result().model_dump_json().encode()
        finally:
            if not task.done():
                task.cancel()
                with anyio.CancelScope(shield=True), contextlib.suppress(asyncio.CancelledError):
                    await task

    return StreamingResponse(stream(), media_type="application/json", headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})


@router.post("/conversations/{conversation_id}/retry-visualization")
async def retry_visualization(
    conversation_id: str,
    request: RetryVisualizationRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Retry a failed visualization tool call, repairing source data if needed.

    Deterministic structured-data retry is attempted first. If that fails, the
    retry service can rerun a captured read/query source tool and then use the
    configured LLM to repair malformed table/chart data before rendering.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conversation)

    _, selected_tool_ids, _ = await _resolve_selected_tool_ids_for_request(
        conversation,
        user,
        workspace_id,
        _workspace_chat_required_role(workspace_id),
    )

    try:
        return await retry_visualization_with_repair(
            request,
            VisualizationRetryContext(
                conversation=conversation,
                user_id=user.id,
                selected_tool_ids=set(selected_tool_ids),
            ),
        )

    except Exception as e:
        logger.exception(f"Error retrying visualization: {e}")
        return RetryVisualizationResponse(success=False, error=str(e))


def _get_visualization_event_output(
    conversation: Conversation,
    request: RefreshLiveVisualizationRequest,
    expected_tool: str,
) -> tuple[int, str]:
    target_index: int | None = None
    if request.message_id:
        for idx, message in enumerate(conversation.messages):
            if message.message_id == request.message_id:
                target_index = idx
                break
    if target_index is None and request.message_index is not None:
        if 0 <= request.message_index < len(conversation.messages):
            target_index = request.message_index
    if target_index is None:
        raise HTTPException(status_code=400, detail="Visualization message not found")

    message = conversation.messages[target_index]
    if message.role != "assistant" or not message.events:
        raise HTTPException(status_code=400, detail="Target message is not an assistant visualization message")
    if request.event_index >= len(message.events):
        raise HTTPException(status_code=400, detail="Visualization event not found")
    event = message.events[request.event_index]
    if not isinstance(event, dict) or event.get("type") != "tool":
        raise HTTPException(status_code=400, detail="Target event is not a tool event")
    if event.get("tool") != expected_tool:
        raise HTTPException(status_code=400, detail="Target event tool does not match refresh type")
    output = event.get("output")
    if not isinstance(output, str) or not output.strip():
        raise HTTPException(status_code=400, detail="Target visualization has no output")
    return target_index, output


def _active_visualization_branch_id(branches: list[Any]) -> str | None:
    for branch in branches:
        if getattr(branch, "active", False):
            return getattr(branch, "id", None)
    return None


async def _assert_conversation_download_access(
    conversation_id: str,
    user: User,
    workspace_id: Optional[str],
) -> Conversation:
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


def _build_export_source_from_request(request: CreateConversationExportRequest) -> dict[str, Any]:
    if request.source_kind == "binary":
        return content_source(content_base64=request.content_base64, mime_type=request.mime_type)
    if request.source_kind == "content":
        return content_source(text=request.text, content_base64=request.content_base64, mime_type=request.mime_type)
    if request.source_kind == "live_table":
        if not isinstance(request.data_connection, dict):
            raise HTTPException(status_code=400, detail="data_connection is required for live_table exports")
        table = request.table
        return live_table_source(
            request.data_connection,
            columns=(table.columns if table else None),
            rows=(table.rows if table else None),
        )
    if request.source_kind == "chart":
        payload = request.visualization_payload
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="visualization_payload is required for chart exports")
        return {"kind": "chart_snapshot", "payload": payload}
    if request.source_kind == "datatable":
        payload = request.visualization_payload
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="visualization_payload is required for datatable exports")
        return {"kind": "datatable_snapshot", "payload": payload}
    if not request.table:
        raise HTTPException(status_code=400, detail="table data is required for table exports")
    return table_source(request.table.columns, request.table.rows)


async def _resolve_live_export_table(source: dict[str, Any], selected_tool_ids: set[str]) -> tuple[list[str], list[list[Any]]]:
    connection = source.get("data_connection")
    try:
        normalized = normalize_live_data_connection(
            connection,
            require_component_id=True,
            require_request=True,
            include_mappings=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    assert normalized is not None
    component_request = ExecuteComponentRequest(
        component_id=str(normalized["component_id"]),
        request=normalized["request"],
    )
    component_response = await userspace_service.execute_component_for_selected_tools(
        set(selected_tool_ids),
        component_request,
        error_log_prefix="Conversation export live query failed",
    )
    if component_response.error:
        raise HTTPException(status_code=400, detail=component_response.error)
    columns = list(component_response.columns or [])
    rows_raw = list(component_response.rows or [])
    if not columns and rows_raw and isinstance(rows_raw[0], dict):
        columns = list(rows_raw[0].keys())
    if not columns:
        raise HTTPException(status_code=400, detail="Live export returned no columns")
    rows: list[list[Any]] = []
    for row in rows_raw:
        if isinstance(row, dict):
            rows.append([row.get(column) for column in columns])
        elif isinstance(row, (list, tuple)):
            rows.append(list(row))
        else:
            rows.append([row])
    return columns, rows


@router.post(
    "/conversations/{conversation_id}/exports",
    response_model=CreateConversationExportResponse,
)
async def create_conversation_export(
    conversation_id: str,
    request: CreateConversationExportRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Create an authenticated download link for a conversation export."""
    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    effective_workspace_id = (workspace_id or conversation.workspace_id or "").strip() or None
    await _assert_conversation_download_access(conversation_id, user, effective_workspace_id)

    source = _build_export_source_from_request(request)
    await _authorize_conversation_release(source, user=user, owner_user_id=conversation.user_id)
    spec = create_export_spec(
        conversation_id=conversation_id,
        filename=request.filename,
        export_format=request.format,
        source=source,
        workspace_id=effective_workspace_id,
        title=request.title,
        mime_type=request.mime_type,
        expires_in_seconds=request.expires_in_seconds,
    )
    return CreateConversationExportResponse(
        export_id=str(spec["id"]),
        filename=str(spec["filename"]),
        format=str(spec["format"]),
        download_url=str(spec["download_url"]),
        markdown_link=f"[{spec['filename']}]({spec['download_url']})",
        expires_at=datetime.fromisoformat(str(spec["expires_at"])),
        source_kind=str(source.get("kind") or request.source_kind),
    )


@router.get("/conversations/{conversation_id}/exports/{export_id}/{filename}")
async def download_conversation_export(
    conversation_id: str,
    export_id: str,
    filename: str,
    token: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Render and stream a conversation export just in time."""
    verify_token(token, conversation_id, export_id, filename)
    spec = load_export_spec(conversation_id, export_id)
    if spec.get("filename") != filename:
        raise HTTPException(status_code=403, detail="Invalid export link")
    spec_workspace_id = str(spec.get("workspace_id") or "").strip() or None
    effective_workspace_id = (workspace_id or spec_workspace_id or "").strip() or None
    conversation = await _assert_conversation_download_access(conversation_id, user, effective_workspace_id)
    _, selected_tool_ids, _ = await _resolve_selected_tool_ids_for_request(
        conversation,
        user,
        effective_workspace_id,
        _workspace_chat_required_role(effective_workspace_id),
    )

    async def live_resolver(source: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
        return await _resolve_live_export_table(source, selected_tool_ids)

    try:
        data, media_type = await render_export(spec, live_table_resolver=live_resolver)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to render conversation export %s: %s", export_id, exc)
        raise HTTPException(status_code=500, detail="Failed to render export") from exc

    try:
        export_text = data.decode("utf-8")
    except UnicodeDecodeError:
        # Binary document/image export is an explicit unsupported protected
        # modality; never infer safety from a filename or MIME type.
        from ragtime.content_protection.service import reject_unsupported_if_required

        await reject_unsupported_if_required(content_protection_context(user_id=user.id, owner_user_id=conversation.user_id))
    else:
        await _authorize_conversation_release(export_text, user=user, owner_user_id=conversation.user_id)

    return StreamingResponse(
        io.BytesIO(data),
        media_type=media_type,
        headers={"Content-Disposition": content_disposition(filename)},
    )


@router.post(
    "/conversations/{conversation_id}/visualizations/refresh-live-data",
    response_model=RefreshLiveVisualizationResponse,
)
async def refresh_live_visualization(
    conversation_id: str,
    request: RefreshLiveVisualizationRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Rerun a live component-backed chart/datatable/HTML component and version this event."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    expected_tool = visualization_tool_name_for_type(request.tool_type)
    try:
        message_index, original_output = _get_visualization_event_output(conversation, request, expected_tool)
        component_request = build_component_request_from_visualization(
            original_output,
            request.tool_type,
        )
    except LiveVisualizationRefreshError as exc:
        return RefreshLiveVisualizationResponse(success=False, error=str(exc))

    _, selected_tool_ids, _ = await _resolve_selected_tool_ids_for_request(
        conversation,
        user,
        workspace_id,
        _workspace_chat_required_role(workspace_id),
    )

    try:
        component_response = await userspace_service.execute_component_for_selected_tools(
            set(selected_tool_ids),
            component_request,
            error_log_prefix="Chat live visualization refresh failed",
        )
        refreshed_output = render_refreshed_visualization(
            original_output=original_output,
            tool_type=request.tool_type,
            component_response=component_response,
        )
    except HTTPException as exc:
        return RefreshLiveVisualizationResponse(success=False, error=str(exc.detail))
    except LiveVisualizationRefreshError as exc:
        return RefreshLiveVisualizationResponse(success=False, error=str(exc))
    except Exception as exc:
        logger.exception("Error refreshing live visualization: %s", exc)
        return RefreshLiveVisualizationResponse(success=False, error=str(exc))

    updated, branches, active_branch_id = await repository.create_visualization_refresh_version(
        conversation_id,
        message_id=request.message_id,
        message_index=message_index,
        event_index=request.event_index,
        new_output=refreshed_output,
        expected_tool=expected_tool,
        user_id=user.id,
    )
    if not updated or not active_branch_id:
        return RefreshLiveVisualizationResponse(
            success=False,
            error="Failed to persist refreshed visualization version.",
        )

    decorated = await repository.attach_message_snapshot_links(updated)
    return RefreshLiveVisualizationResponse(
        success=True,
        output=refreshed_output,
        conversation=_to_conversation_response(decorated or updated),
        branches=branches,
        active_branch_id=active_branch_id,
    )


@router.post(
    "/conversations/{conversation_id}/visualizations/html-component",
    response_model=RefreshLiveVisualizationResponse,
)
async def update_html_component(
    conversation_id: str,
    request: UpdateHtmlComponentRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Persist user-edited markup for an inline html component as a new version.

    The edit is stored through the same visualization-branch mechanism as live
    refresh, so the previous markup stays reachable via the version controls.
    """
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conversation)

    locator = RefreshLiveVisualizationRequest(
        tool_type="html_component",
        message_id=request.message_id,
        message_index=request.message_index,
        event_index=request.event_index,
    )
    try:
        message_index, original_output = _get_visualization_event_output(conversation, locator, HTML_COMPONENT_TOOL_NAME)
        edited_output = render_edited_html_component(original_output=original_output, html=request.html)
    except LiveVisualizationRefreshError as exc:
        return RefreshLiveVisualizationResponse(success=False, error=str(exc))

    updated, branches, active_branch_id = await repository.create_visualization_refresh_version(
        conversation_id,
        message_id=request.message_id,
        message_index=message_index,
        event_index=request.event_index,
        new_output=edited_output,
        expected_tool=HTML_COMPONENT_TOOL_NAME,
        user_id=user.id,
    )
    if not updated or not active_branch_id:
        return RefreshLiveVisualizationResponse(
            success=False,
            error="Failed to persist edited component version.",
        )

    decorated = await repository.attach_message_snapshot_links(updated)
    return RefreshLiveVisualizationResponse(
        success=True,
        output=edited_output,
        conversation=_to_conversation_response(decorated or updated),
        branches=branches,
        active_branch_id=active_branch_id,
    )


@router.get(
    "/conversations/{conversation_id}/visualizations/branches",
    response_model=ListVisualizationBranchesResponse,
)
async def list_visualization_branches(
    conversation_id: str,
    tool_type: VisualizationToolType,
    event_index: int,
    message_id: Optional[str] = None,
    message_index: Optional[int] = None,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """List stored versions for one chart/datatable/HTML component event."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")
    expected_tool = visualization_tool_name_for_type(tool_type)
    branches = await repository.get_visualization_branches(
        conversation_id,
        message_id=message_id,
        message_index=message_index,
        event_index=event_index,
        expected_tool=expected_tool,
    )
    return ListVisualizationBranchesResponse(
        branches=branches,
        active_branch_id=_active_visualization_branch_id(branches),
    )


@router.post(
    "/conversations/{conversation_id}/visualizations/branches/switch",
    response_model=SwitchVisualizationBranchResponse,
)
async def switch_visualization_branch(
    conversation_id: str,
    request: SwitchVisualizationBranchRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Activate a stored version for one chart/datatable event."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    updated, branches, active_branch_id, output = await repository.switch_visualization_branch(
        conversation_id,
        request.branch_id,
    )
    if not updated or not output or not active_branch_id:
        return SwitchVisualizationBranchResponse(
            success=False,
            error="Failed to switch visualization version.",
        )
    decorated = await repository.attach_message_snapshot_links(updated)
    return SwitchVisualizationBranchResponse(
        success=True,
        output=output,
        conversation=_to_conversation_response(decorated or updated),
        branches=branches,
        active_branch_id=active_branch_id,
    )


@router.post(
    "/conversations/{conversation_id}/retry-terminal-tool",
    response_model=RetryTerminalToolResponse,
)
async def retry_terminal_tool(
    conversation_id: str,
    request: RetryTerminalToolRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Replay a runtime shell or SQL tool with its captured input."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if not rag.is_ready:
        raise HTTPException(status_code=503, detail="RAG service initializing, please retry")

    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    builtin_tool_id = (request.builtin_tool_id or "").strip()
    tool_config_id = (request.tool_config_id or "").strip()

    if builtin_tool_id:
        if builtin_tool_id != CHAT_DIAGNOSTIC_COMMAND_TOOL_ID:
            raise HTTPException(status_code=400, detail="Built-in tool is not replayable")

        if builtin_tool_id not in CHAT_DIAGNOSTIC_BUILTIN_TOOL_IDS:
            raise HTTPException(status_code=404, detail="Built-in tool not available")

        if not chat_runtime_service.is_enabled():
            raise HTTPException(status_code=503, detail="Chat diagnostics runtime unavailable")

        command = str(request.input.get("command") or "").strip()
        timeout_seconds = normalize_chat_diagnostic_timeout_seconds(
            request.input.get("timeout_seconds"),
        )
        reason = str(request.input.get("reason") or "").strip()

        if not command:
            raise HTTPException(status_code=400, detail="command is required")

        ok, error_message = chat_runtime_service.validate_command(command)
        if not ok:
            return RetryTerminalToolResponse(
                success=False,
                output=json.dumps(
                    build_chat_diagnostic_rejection_payload(
                        command=command,
                        timeout_seconds=timeout_seconds,
                        error=error_message,
                    )
                ),
                error=error_message,
            )

        effective_conversation_id = resolve_chat_diagnostic_conversation_id(
            conversation_id,
            user.id,
        )

        try:
            response = await chat_runtime_service.exec_command(
                conversation_id=effective_conversation_id,
                command=command,
                timeout_seconds=timeout_seconds,
            )
        except Exception as e:
            logger.exception(f"Error replaying chat diagnostic command: {e}")
            return RetryTerminalToolResponse(success=False, error=str(e))

        payload = build_chat_diagnostic_command_payload(
            command=command,
            timeout_seconds=timeout_seconds,
            response=response,
            reason=reason,
        )
        return RetryTerminalToolResponse(success=True, output=json.dumps(payload))

    if not tool_config_id:
        raise HTTPException(
            status_code=400,
            detail="Provide either tool_config_id or builtin_tool_id",
        )

    _, selected_tool_ids, _ = await _resolve_selected_tool_ids_for_request(
        conversation,
        user,
        workspace_id,
        _workspace_chat_required_role(workspace_id),
    )
    if tool_config_id not in selected_tool_ids:
        raise HTTPException(status_code=404, detail="Tool not available")

    tool_config = await repository.get_tool_config(tool_config_id)
    if not tool_config or not tool_config.enabled:
        raise HTTPException(status_code=404, detail="Tool not found")

    if tool_config.tool_type not in RERUNNABLE_TOOL_TYPES:
        raise HTTPException(status_code=400, detail="Tool is not replayable")

    token = http_tool_call.set(True)
    try:
        tool = await rag.build_primary_runtime_tool_from_config(tool_config.model_dump())
        if tool is None:
            raise HTTPException(status_code=500, detail="Failed to build tool")

        return _terminal_replay_response(tool, request.input, tool_config.timeout_max_seconds)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error replaying tool call: {e}")
        return RetryTerminalToolResponse(success=False, error=str(e))
    finally:
        http_tool_call.reset(token)


# =============================================================================
# Background Chat Task Endpoints
# =============================================================================


def _queued_message_response(item: Any) -> ChatQueuedMessageResponse:
    def json_value(value: Any, fallback: Any) -> Any:
        raw = getattr(value, "data", value)
        return raw if isinstance(raw, type(fallback)) else fallback

    return ChatQueuedMessageResponse(
        id=str(item.id),
        conversation_id=str(item.conversationId),
        message=str(item.message),
        segments=json_value(getattr(item, "segments", None), []),
        request_context=json_value(getattr(item, "requestContext", None), {}),
        seq=str(item.seq),
        dispatch_error=getattr(item, "dispatchError", None),
        created_at=item.createdAt,
    )


async def _assert_queue_access(conversation_id: str, workspace_id: Optional[str], user: User) -> Conversation:
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
    if not await repository.check_conversation_access(conversation_id, user.id, is_admin=(user.role == "admin"), workspace_id=workspace_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    conversation = await repository.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conversation)
    return conversation


def _queue_message_content(request: QueueMessageRequest) -> str:
    return request.message.strip()


async def _validate_queue_attachments(message: str, conversation_id: str, user_id: str, workspace_id: Optional[str]) -> None:
    content_parts = parse_message_content(message)
    if not isinstance(content_parts, list):
        return
    for part in content_parts:
        if not isinstance(part, dict):
            raise HTTPException(status_code=422, detail="Attachment content is invalid")
        if part.get("type") != "file" or part.get("attachment_source") != CHAT_ATTACHMENT_SOURCE:
            continue
        attachment_id = str(part.get("attachment_id") or "")
        try:
            resolve_chat_attachment(attachment_id, conversation_id=conversation_id, user_id=user_id, workspace_id=workspace_id)
        except (FileNotFoundError, PermissionError) as exc:
            name = str(part.get("name") or attachment_id or "attachment")
            raise HTTPException(status_code=409, detail=f"Attachment {name} is no longer available") from exc


@dataclass(frozen=True)
class _QueueDispatchAdmission:
    user: Any
    conversation: Conversation
    blocked_tool_names: Optional[set[str]]
    workspace_context: Optional[dict[str, Any]]
    request: QueueMessageRequest
    resolved_model: str
    desktop_grant: str | None = None


async def _prepare_queued_message_dispatch(conversation_id: str, item: Any) -> _QueueDispatchAdmission:
    request_context = getattr(getattr(item, "requestContext", None), "data", getattr(item, "requestContext", {})) or {}
    stamp = request_context.get("desktop_grant") if desktop_launch() is not None else None
    if desktop_launch() is not None:
        if (
            rag.desktop_tools is None
            or item.userId != rag.desktop_tools.owner
            or not rag.desktop_tools.can_dispatch(conversation_id, request_context.get("desktop_grant"))
        ):
            raise HTTPException(status_code=409, detail="Desktop access changed. Review this message before sending it again.")
        request_context = {key: value for key, value in request_context.items() if key in {"client_clock", "ui_theme"}}
    segments = getattr(getattr(item, "segments", None), "data", getattr(item, "segments", [])) or []
    workspace_id = getattr(item, "workspaceId", None)
    db = await get_db()
    user = await db.user.find_unique(where={"id": item.userId}) if getattr(item, "userId", None) else None
    if user is None:
        raise HTTPException(status_code=403, detail="Queued message submitter is unavailable")
    conversation = await _assert_queue_access(conversation_id, workspace_id, user)
    await _validate_queue_attachments(str(item.message), conversation_id, user.id, workspace_id)
    _, blocked_tool_names, workspace_context = await _resolve_workspace_runtime_scope(conversation, user, workspace_id, "editor")
    context = _conversation_protection_context(user_id=user.id, owner_user_id=conversation.user_id, workspace_id=workspace_id)
    with bind_content_protection_context(context):
        await authorize_inbound(str(item.message), context=context)
    request = QueueMessageRequest(message=str(item.message), segments=segments, **request_context)
    resolved_model = await _validate_generation_ready_after_user_message(
        conversation_id, conversation.model, user_id=conversation.user_id, caller_user_id=user.id, workspace_id=conversation.workspace_id, persist_failure=False
    )
    return _QueueDispatchAdmission(user, conversation, blocked_tool_names, workspace_context, request, resolved_model, stamp)


async def _cancel_returned_claim(task_id: str) -> None:
    if desktop_launch() is None:
        await repository.cancel_chat_task(task_id)
        return
    # The transaction already returned a committed ID. Only this cleanup must
    # outlive cancellation, not the claim, preflight, or generation itself.
    cleanup = asyncio.create_task(background_task_service.settle_desktop_dispatch(task_id))
    interrupted = False
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            interrupted = True
    cleanup.result()
    if interrupted:
        raise asyncio.CancelledError


async def _start_claimed_queue_task(
    conversation_id: str, item: Any, task_id: str, admission: _QueueDispatchAdmission, claimed_conversation: Conversation
) -> ChatTaskResponse:
    if desktop_launch() is not None and background_task_service._shutdown:
        raise asyncio.CancelledError
    if desktop_launch() is not None and not rag.desktop_tools.can_dispatch(conversation_id, admission.desktop_grant):
        raise HTTPException(409, "Desktop access changed while claiming this message.")
    if claimed_conversation.model != admission.conversation.model:
        admission = await _prepare_queued_message_dispatch(conversation_id, item)
    conversation = await _apply_validated_conversation_model(conversation_id, claimed_conversation, admission.resolved_model)
    if desktop_launch() is not None and background_task_service._shutdown:
        raise asyncio.CancelledError
    if desktop_launch() is None:
        schedule_title_generation(conversation_id, str(item.message), user_id=admission.user.id)
    task = await _create_background_chat_task_after_user_message(
        conversation_id=conversation_id,
        user_message=str(item.message),
        user=admission.user,
        conv=conversation,
        blocked_tool_names=admission.blocked_tool_names,
        workspace_context=admission.workspace_context,
        current_time_context=_build_current_time_prompt_context(admission.request, server_received_at=getattr(item, "createdAt", None)),
        ui_theme_context=_build_ui_theme_prompt_context(admission.request),
        disabled_builtin_tool_ids=set(conversation.disabled_builtin_tool_ids),
        existing_task_id=task_id,
        desktop_grant=admission.desktop_grant,
    )
    if desktop_launch() is not None:
        schedule_title_generation(conversation_id, str(item.message), user_id=admission.user.id)
    return _to_chat_task_response(task)


@router.get("/conversations/{conversation_id}/queue", response_model=ChatQueueResponse)
async def get_conversation_queue(conversation_id: str, workspace_id: Optional[str] = None, user: User = Depends(get_current_user)):
    await _assert_queue_access(conversation_id, workspace_id, user)
    items, active_task_id, held = await repository.list_queued_chat_messages(conversation_id)
    return ChatQueueResponse(items=[_queued_message_response(item) for item in items], active_task_id=active_task_id, held=held)


@router.post("/conversations/{conversation_id}/queue")
async def enqueue_conversation_message(
    conversation_id: str, request: QueueMessageRequest, workspace_id: Optional[str] = None, user: User = Depends(get_current_user)
):
    desktop_grant = rag.desktop_tools.queue_stamp(conversation_id) if desktop_launch() is not None else None
    conversation = await _assert_queue_access(conversation_id, workspace_id, user)
    content = _queue_message_content(request)
    if not content:
        raise HTTPException(status_code=400, detail="Message is required")
    request_context = request.model_dump(include={"client_clock", "ui_theme"}, exclude_none=True)
    if desktop_launch() is not None:
        request_context["desktop_grant"] = desktop_grant
    queue_item = SimpleNamespace(message=content, segments=request.segments, requestContext=request_context, workspaceId=workspace_id, userId=user.id)
    try:
        admission = await _prepare_queued_message_dispatch(conversation_id, queue_item)
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error, suppress_if_task_active=True)
        raise
    status, result = await repository.enqueue_chat_message(
        conversation_id, user_id=user.id, workspace_id=workspace_id, message=content, segments=request.segments, request_context=request_context
    )
    if status == "missing":
        raise HTTPException(status_code=404, detail="Conversation not found")
    if status == "queued":
        await task_event_bus.publish(f"conversation:{conversation_id}", {"event": "queue_changed", "conversation_id": conversation_id})
        return {"status": "queued", "item": _queued_message_response(result)}
    updated_conversation, claimed_task = result
    try:
        task = await _start_claimed_queue_task(conversation_id, queue_item, claimed_task.id, admission, updated_conversation)
    except BaseException:
        await _cancel_returned_claim(claimed_task.id)
        raise
    return {"status": "started", "task": task}


@router.delete("/conversations/{conversation_id}/queue/{item_id}", response_model=ChatQueuedMessageResponse)
async def remove_conversation_queue_item(conversation_id: str, item_id: str, workspace_id: Optional[str] = None, user: User = Depends(get_current_user)):
    await _assert_queue_access(conversation_id, workspace_id, user)
    item = await repository.remove_queued_chat_message(conversation_id, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Queued message not found")
    await task_event_bus.publish(f"conversation:{conversation_id}", {"event": "queue_changed", "conversation_id": conversation_id})
    return _queued_message_response(item)


@router.post("/conversations/{conversation_id}/queue/dispatch")
async def dispatch_conversation_queue(conversation_id: str, workspace_id: Optional[str] = None, user: User = Depends(get_current_user)):
    await _assert_queue_access(conversation_id, workspace_id, user)
    items, active_task_id, _ = await repository.list_queued_chat_messages(conversation_id)
    if active_task_id:
        return {"status": "busy"}
    if not items:
        return {"status": "empty"}
    head = items[0]
    try:
        admission = await _prepare_queued_message_dispatch(conversation_id, head)
    except Exception as exc:
        db = await get_db()
        await db.chatqueuedmessage.update_many(
            where={"id": head.id, "conversationId": conversation_id}, data={"dispatchError": _generation_failure_message(exc)}
        )
        if isinstance(exc, ContentProtectionError):
            await _persist_content_protection_denial(conversation_id, exc, suppress_if_task_active=True)
            raise
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=422, detail=_generation_failure_message(exc)) from exc
    status, result = await repository.claim_queued_chat_message(conversation_id, expected_item_id=head.id)
    if status != "started":
        return {"status": "busy" if status == "changed" else status}
    claimed_item, updated_conversation, claimed_task = result
    try:
        task = await _start_claimed_queue_task(conversation_id, claimed_item, claimed_task.id, admission, updated_conversation)
    except BaseException:
        await _cancel_returned_claim(claimed_task.id)
        raise
    await task_event_bus.publish(f"conversation:{conversation_id}", {"event": "queue_changed", "conversation_id": conversation_id})
    return {"status": "started", "task": task}


async def _dispatch_queue_after_normal_completion(conversation_id: str) -> None:
    """Advance one queued message after a normal task only; compaction never calls this seam."""
    if background_task_service._shutdown:
        return
    items, active_task_id, _ = await repository.list_queued_chat_messages(conversation_id)
    if active_task_id:
        return
    if not items:
        return
    head = items[0]
    try:
        admission = await _prepare_queued_message_dispatch(conversation_id, head)
    except Exception as exc:
        db = await get_db()
        await db.chatqueuedmessage.update_many(
            where={"id": head.id, "conversationId": conversation_id}, data={"dispatchError": _generation_failure_message(exc)}
        )
        if isinstance(exc, ContentProtectionError):
            await _persist_content_protection_denial(conversation_id, exc, suppress_if_task_active=True)
        return
    status, result = await repository.claim_queued_chat_message(conversation_id, expected_item_id=head.id)
    if status != "started":
        return
    item, claimed_conversation, task = result
    try:
        await _start_claimed_queue_task(conversation_id, item, task.id, admission, claimed_conversation)
    except BaseException:
        await _cancel_returned_claim(task.id)
        raise
    await task_event_bus.publish(f"conversation:{conversation_id}", {"event": "queue_changed", "conversation_id": conversation_id})


register_successful_chat_completion_handler(_dispatch_queue_after_normal_completion)


@router.post(
    "/conversations/{conversation_id}/attachments",
    response_model=ChatAttachmentUploadResponse,
)
async def upload_chat_attachment(
    conversation_id: str,
    file: UploadFile = File(..., description="Chat attachment to upload"),
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Upload a non-image chat attachment for later chunking during message processing."""
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))

    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    metadata = await store_chat_attachment_upload(
        file,
        conversation_id=conversation_id,
        user_id=user.id,
        workspace_id=workspace_id,
    )
    return ChatAttachmentUploadResponse(
        attachment_id=str(metadata["attachment_id"]),
        attachment_source=str(metadata["source"]),
        filename=str(metadata["filename"]),
        mime_type=str(metadata["mime_type"]),
        size_bytes=int(metadata["size_bytes"]),
        expires_at=datetime.fromisoformat(str(metadata["expires_at"])),
    )


@router.post(
    "/conversations/{conversation_id}/messages/background",
    response_model=ChatTaskResponse,
)
async def send_message_background(
    conversation_id: str,
    request: SendMessageRequest,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Send a message to a conversation and process it in the background.
    Returns a task object that can be polled for status and results.
    """
    desktop_grant = rag.desktop_tools.queue_stamp(conversation_id) if desktop_launch() is not None else None
    await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))

    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Get conversation
    conv = await repository.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    _assert_conversation_mutable(conv)

    _, blocked_tool_names, workspace_context = await _resolve_workspace_runtime_scope(
        conv,
        user,
        workspace_id,
        "editor",
    )

    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    current_time_context = _build_current_time_prompt_context(request)
    ui_theme_context = _build_ui_theme_prompt_context(request)

    context = _conversation_protection_context(
        user_id=user.id,
        owner_user_id=conv.user_id,
        workspace_id=workspace_id,
    )
    try:
        with bind_content_protection_context(context):
            await authorize_inbound(user_message, context=context)
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise

    try:
        with bind_content_protection_context(context):
            updated_conversation, claimed_task, created_task = await repository.add_user_message_and_create_chat_task_if_idle(
                conversation_id,
                user_message,
            )
    except ContentProtectionError as error:
        await _persist_content_protection_denial(conversation_id, error)
        raise
    if claimed_task is None:
        raise HTTPException(status_code=500, detail="Failed to create background task")
    if not created_task:
        return _to_chat_task_response(claimed_task)
    if updated_conversation is None:
        raise HTTPException(status_code=500, detail="Failed to add user message")

    conv = updated_conversation

    try:
        resolved_model = await _validate_generation_ready_after_user_message(
            conversation_id,
            conv.model,
            user_id=conv.user_id,
            caller_user_id=user.id,
            workspace_id=conv.workspace_id,
        )
        conv = await _apply_validated_conversation_model(conversation_id, conv, resolved_model)
        if desktop_launch() is None:
            schedule_title_generation(conversation_id, user_message, user_id=user.id)
    except (Exception, asyncio.CancelledError) as error:
        if desktop_launch() is not None or isinstance(error, Exception):
            await _cancel_returned_claim(claimed_task.id)
        raise

    try:
        task = await _create_background_chat_task_after_user_message(
            conversation_id=conversation_id,
            user_message=user_message,
            user=user,
            conv=conv,
            blocked_tool_names=blocked_tool_names,
            workspace_context=workspace_context,
            current_time_context=current_time_context,
            ui_theme_context=ui_theme_context,
            disabled_builtin_tool_ids=set(conv.disabled_builtin_tool_ids),
            existing_task_id=claimed_task.id,
            desktop_grant=desktop_grant,
        )
    except (Exception, asyncio.CancelledError) as error:
        if desktop_launch() is not None or isinstance(error, Exception):
            await _cancel_returned_claim(claimed_task.id)
        raise

    if desktop_launch() is not None:
        schedule_title_generation(conversation_id, user_message, user_id=user.id)
    return _to_chat_task_response(task)


@router.get("/conversations/{conversation_id}/task", response_model=Optional[ChatTaskResponse])
async def get_conversation_active_task(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Get the active (pending/running) task for a conversation, if any.
    Returns null if no active task.
    """
    await _assert_workspace_access(workspace_id, user, "viewer")
    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    task = await repository.get_active_task_for_conversation(conversation_id)
    if not task:
        return None

    return _to_chat_task_response(task)


@router.get(
    "/conversations/{conversation_id}/interrupted-task",
    response_model=Optional[ChatTaskResponse],
)
async def get_conversation_interrupted_task(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Get the last interrupted task for a conversation, if any.
    Used to show Continue button after server restart.
    Returns null if no interrupted task.
    """
    await _assert_workspace_access(workspace_id, user, "viewer")
    # Check access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    task = await repository.get_last_interrupted_task_for_conversation(conversation_id)
    if not task:
        return None

    return _to_chat_task_response(task)


@router.get(
    "/conversations/{conversation_id}/task-state",
    response_model=ConversationTaskStateResponse,
)
async def get_conversation_task_state(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """Return combined active/interrupted task state for a conversation."""
    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=404, detail="Conversation not found")

    active_task = await repository.get_active_task_for_conversation(conversation_id)
    interrupted_task = None
    if not active_task:
        interrupted_task = await repository.get_last_interrupted_task_for_conversation(conversation_id)

    return ConversationTaskStateResponse(
        active_task=_to_chat_task_response(active_task) if active_task else None,
        interrupted_task=(_to_chat_task_response(interrupted_task) if interrupted_task else None),
    )


@router.get(
    "/conversations/workspace/{workspace_id}/interrupted-conversation-ids",
    response_model=list[str],
)
async def get_workspace_interrupted_conversation_ids(
    workspace_id: str,
    user: User = Depends(get_current_user),
):
    """
    Return conversation IDs that have at least one interrupted task in a workspace.
    Used to batch-check interrupted state instead of polling per-conversation.
    """
    await _assert_workspace_access(workspace_id, user, "viewer")
    return await repository.get_interrupted_conversation_ids_for_workspace(workspace_id)


@router.get("/tasks/{task_id}", response_model=ChatTaskResponse)
async def get_chat_task(
    task_id: str,
    since_version: int = 0,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Get a chat task by ID.
    Use this to poll for task status and streaming state.

    Query params:
        since_version: If provided, returns null streaming_state when version hasn't changed.
                      This reduces data transfer for polling clients.
        workspace_id: Optional workspace context for authorization.
    """
    task = await repository.get_chat_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        task.conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=403, detail="Access denied")

    # If client has current version and task is still running, omit streaming_state
    # to reduce data transfer. Client should use its cached version.
    streaming_state = task.streaming_state
    if since_version > 0 and streaming_state:
        current_version = streaming_state.version
        # Only omit if version matches AND task is still running
        # Always send full state when task completes so client gets final data
        if current_version <= since_version and task.status in (
            ChatTaskStatus.pending,
            ChatTaskStatus.running,
        ):
            streaming_state = None

    return ChatTaskResponse(
        id=task.id,
        conversation_id=task.conversation_id,
        status=task.status,
        user_message=task.user_message,
        streaming_state=streaming_state,
        response_content=task.response_content,
        error_message=task.error_message,
        created_at=task.created_at,
        started_at=task.started_at,
        completed_at=task.completed_at,
        last_update_at=task.last_update_at,
    )


def _completion_frame(task: Any) -> str:
    data = {"type": "completion", "status": task.status.value}
    if desktop_launch() is not None and task.status == ChatTaskStatus.failed:
        reason = getattr(task, "termination_reason", None)
        if reason in {"authentication", "payment_required", "rate_limited", "timeout", "unavailable", "model_not_found", "invalid_base_url", "provider_error"}:
            data["termination_reason"] = reason
    return f"data: {json.dumps(data)}\n\n"


@router.get("/tasks/{task_id}/stream")
async def stream_chat_task(
    task_id: str,
    since_version: int = 0,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Stream updates for a chat task via SSE.
    """
    # Verify task exists and user has access
    task = await repository.get_chat_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    await _assert_workspace_access(workspace_id, user, "viewer")
    # Check conversation access
    has_access = await repository.check_conversation_access(
        task.conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=403, detail="Access denied")

    async def event_generator():
        # First partial update if we are behind
        # If task has state and it is newer than what client has, send valid state immediately
        if task.streaming_state and task.streaming_state.version > since_version:
            # Send initial state
            yield f"data: {json.dumps({'type': 'state', 'state': task.streaming_state.dict()})}\n\n"

        if task.status in [
            ChatTaskStatus.completed,
            ChatTaskStatus.failed,
            ChatTaskStatus.cancelled,
            ChatTaskStatus.interrupted,
        ]:
            yield _completion_frame(task)
            return

        queue = await task_event_bus.subscribe(task_id)
        try:
            while True:
                # Wait for data or disconnect
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(data)}\n\n"

                    if data.get("completed"):
                        break

                except asyncio.TimeoutError:
                    # Helper keep-alive
                    yield ": keep-alive\n\n"
                    # Check if task is still running (handle restarted server case)
                    t = await repository.get_chat_task(task_id)
                    if t and t.status not in (
                        ChatTaskStatus.pending,
                        ChatTaskStatus.running,
                    ):
                        yield _completion_frame(t)
                        break

                    # Detect orphaned tasks: DB says running but the
                    # asyncio task is no longer alive (silent crash,
                    # unhandled edge-case, etc.).
                    if t and t.status == ChatTaskStatus.running:
                        if not background_task_service.is_task_running(task_id):
                            _err = "Task processing stopped unexpectedly"
                            await repository.update_chat_task_status(task_id, ChatTaskStatus.failed, _err)
                            yield f"data: {json.dumps({'type': 'completion', 'status': 'failed', 'error': _err})}\n\n"
                            break

        finally:
            task_event_bus.unsubscribe(task_id, queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/conversations/{conversation_id}/events")
async def conversation_events(
    conversation_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Subscribe to conversation events (e.g. title updates).
    """
    await _assert_workspace_access(workspace_id, user, "viewer")
    # Check conversation access
    has_access = await repository.check_conversation_access(
        conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=403, detail="Access denied")

    async def event_generator():
        channel = f"conversation:{conversation_id}"
        queue = await task_event_bus.subscribe(channel)
        try:
            while True:
                # Keep-alive heartbeat every 15s to handle load balancers
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(data)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            task_event_bus.unsubscribe(channel, queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/tasks/{task_id}/cancel", response_model=ChatTaskResponse)
async def cancel_chat_task(
    task_id: str,
    workspace_id: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    """
    Cancel a running chat task.

    Query params:
        workspace_id: Optional workspace context for authorization.
    """
    task = await repository.get_chat_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    await _assert_workspace_access(workspace_id, user, "viewer")
    has_access = await repository.check_conversation_access(
        task.conversation_id,
        user.id,
        is_admin=(user.role == "admin"),
        workspace_id=workspace_id,
    )
    if not has_access:
        raise HTTPException(status_code=403, detail="Access denied")

    if task.status not in (ChatTaskStatus.pending, ChatTaskStatus.running):
        return _to_chat_task_response(task)

    # Cancel the task
    background_task_service.cancel_task(task_id)
    parent_conv = await repository.get_conversation(task.conversation_id)
    if parent_conv and parent_conv.subagent_conversation_ids:
        for child_conversation_id in parent_conv.subagent_conversation_ids:
            child_task = await repository.get_active_task_for_conversation(child_conversation_id)
            if child_task:
                background_task_service.cancel_task(child_task.id)
                await repository.cancel_chat_task(child_task.id)
    updated_task = await repository.cancel_chat_task(task_id)

    if not updated_task:
        updated_task = await repository.get_chat_task(task_id)
        if not updated_task:
            raise HTTPException(status_code=404, detail="Task not found")
    return _to_chat_task_response(updated_task)


@router.get("/conversations/{conversation_id}/members")
async def get_conversation_members(
    conversation_id: str,
    user: User = Depends(get_current_user),
):
    """Get conversation members"""
    conversation = await get_conversation_read_metadata(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    is_admin = user.role == "admin"
    workspace_id = getattr(conversation, "workspaceId", None)

    if workspace_id:
        await _assert_workspace_access(workspace_id, user, "viewer")
    else:
        members = conversation.members or []
        user_member = next((m for m in members if m.userId == user.id), None)
        if not is_admin and not user_member and conversation.userId != user.id:
            raise HTTPException(status_code=403, detail="Access denied")

    return [{"user_id": m.userId, "role": m.role} for m in (conversation.members or [])]


@router.put("/conversations/{conversation_id}/members")
async def update_conversation_members(
    conversation_id: str,
    request: dict,
    user: User = Depends(get_current_user),
):
    """Update conversation members (owner only)"""
    db = Prisma()
    await db.connect()
    try:
        # Check if user is owner
        conversation = await db.conversation.find_unique(where={"id": conversation_id}, include={"members": True})
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        _assert_conversation_mutable(conversation)

        workspace_id = getattr(conversation, "workspaceId", None)
        if workspace_id:
            await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
        else:
            members = conversation.members or []
            user_member = next((m for m in members if m.userId == user.id), None)
            if user.role != "admin" and ((not user_member or user_member.role != "owner") and conversation.userId != user.id):
                raise HTTPException(status_code=403, detail="Only owner can manage members")

        members = request.get("members", [])

        # Delete existing non-owner members
        await db.conversationmember.delete_many(where=cast(Any, {"conversationId": conversation_id, "role": {"not": WorkspaceRole.owner}}))

        # Add new members
        for member in members:
            mid = member["user_id"]
            role = member["role"]
            # Normalize non-owner members trying to be owner to editor
            if role == "owner" and mid != (conversation.userId or user.id):
                role = "editor"
            await _add_or_update_conversation_member(db, conversation_id, mid, role)

        return {"success": True}
    finally:
        await db.disconnect()


@router.get("/conversations/{conversation_id}/tools")
async def get_conversation_tools(
    conversation_id: str,
    user: User = Depends(get_current_user),
):
    """Get conversation tool selections"""
    conversation = await get_conversation_read_metadata(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    is_admin = user.role == "admin"
    workspace_id = getattr(conversation, "workspaceId", None)

    if workspace_id:
        await _assert_workspace_access(workspace_id, user, "viewer")
    else:
        members = conversation.members or []
        user_member = next((m for m in members if m.userId == user.id), None)
        if not is_admin and not user_member and conversation.userId != user.id:
            raise HTTPException(status_code=403, detail="Access denied")

    db = await get_db()
    # Get tool selections
    selections = await db.conversationtoolselection.find_many(where={"conversationId": conversation_id})

    # Get tool group selections
    group_selections = await db.conversationtoolgroupselection.find_many(where={"conversationId": conversation_id})

    # Get per-tool options
    option_rows = await db.conversationtooloption.find_many(where={"conversationId": conversation_id})
    tool_options: dict[str, dict[str, bool]] = {}
    for row in option_rows:
        raw_options = row.options.data if isinstance(row.options, Json) else row.options
        options = _load_conversation_tool_options(cast(dict[str, Any] | None, raw_options))
        if options:
            tool_options[row.toolConfigId] = options

    tool_config_ids = [s.toolConfigId for s in selections]
    tool_group_ids = [s.toolGroupId for s in group_selections]
    tool_selection_mode = require_valid_tool_selection_mode(getattr(conversation, "toolSelectionMode", "") or "")
    workspace = None
    if workspace_id:
        workspace = await userspace_service.enforce_workspace_role(
            workspace_id,
            user.id,
            "viewer",
            is_admin=is_admin,
        )
    tool_config_ids, tool_group_ids, effective_visible_tool_ids = await _resolve_acl_visible_tool_selection(
        tool_selection_mode=tool_selection_mode,
        selected_tool_ids=tool_config_ids,
        selected_tool_group_ids=tool_group_ids,
        user=user,
        workspace=workspace,
    )
    if tool_selection_mode == "default_all":
        tool_config_ids = list(effective_visible_tool_ids)
        tool_group_ids = []
    visible_tool_id_set = set(effective_visible_tool_ids)
    tool_options = {tool_id: options for tool_id, options in tool_options.items() if tool_id in visible_tool_id_set}

    return {
        "tool_config_ids": tool_config_ids,
        "tool_group_ids": tool_group_ids,
        "tool_selection_mode": tool_selection_mode,
        "disabled_builtin_tool_ids": _normalize_disabled_builtin_tool_ids(getattr(conversation, "disabledBuiltinToolIds", [])),
        "subagents_enabled": bool(getattr(conversation, "subagentsEnabled", True)),
        "tool_options": tool_options,
    }


@router.put("/conversations/{conversation_id}/tools")
async def update_conversation_tools(
    conversation_id: str,
    request: dict,
    user: User = Depends(get_current_user),
):
    """Update conversation tool selections (owner/editor only)"""
    db = Prisma()
    await db.connect()
    try:
        # Check if user can edit
        conversation = await db.conversation.find_unique(where={"id": conversation_id}, include={"members": True})
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        _assert_conversation_mutable(conversation)

        workspace_id = getattr(conversation, "workspaceId", None)
        if workspace_id:
            await _assert_workspace_access(workspace_id, user, _workspace_chat_required_role(workspace_id))
        else:
            members = conversation.members or []
            user_member = next((m for m in members if m.userId == user.id), None)
            if user.role != "admin" and ((not user_member or user_member.role == "viewer") and conversation.userId != user.id):
                raise HTTPException(status_code=403, detail="Only owner/editor can manage tools")

        tool_config_ids = request.get("tool_config_ids", [])
        tool_group_ids = request.get("tool_group_ids", [])
        tool_selection_mode = str(request.get("tool_selection_mode", "custom") or "custom").strip()
        if tool_selection_mode not in {"default_all", "custom"}:
            raise HTTPException(status_code=400, detail="tool_selection_mode must be 'default_all' or 'custom'")
        has_builtin_update = "disabled_builtin_tool_ids" in request
        disabled_builtin_tool_ids = _normalize_disabled_builtin_tool_ids(request.get("disabled_builtin_tool_ids", []))
        has_subagents_enabled_update = "subagents_enabled" in request
        subagents_enabled = bool(request.get("subagents_enabled", True))
        has_tool_options_update = "tool_options" in request
        normalized_tool_options = normalize_conversation_tool_options(request.get("tool_options"))
        workspace = None
        if workspace_id:
            workspace = await userspace_service.enforce_workspace_role(
                workspace_id,
                user.id,
                _workspace_chat_required_role(workspace_id),
                is_admin=user.role == "admin",
            )
        visible_tool_config_ids, visible_tool_group_ids, effective_visible_tool_ids = await _resolve_acl_visible_tool_selection(
            tool_selection_mode=tool_selection_mode,
            selected_tool_ids=[str(tool_id or "").strip() for tool_id in tool_config_ids],
            selected_tool_group_ids=[str(group_id or "").strip() for group_id in tool_group_ids],
            user=user,
            workspace=workspace,
        )
        visible_tool_id_set = set(effective_visible_tool_ids)
        normalized_tool_options = {tool_id: options for tool_id, options in normalized_tool_options.items() if tool_id in visible_tool_id_set}

        # Delete existing selections
        await db.conversationtoolselection.delete_many(where={"conversationId": conversation_id})

        # Add new selections
        for tool_id in visible_tool_config_ids:
            await db.conversationtoolselection.create(data={"conversationId": conversation_id, "toolConfigId": tool_id})

        # Update group selections
        await db.conversationtoolgroupselection.delete_many(where={"conversationId": conversation_id})
        for group_id in visible_tool_group_ids:
            await db.conversationtoolgroupselection.create(data={"conversationId": conversation_id, "toolGroupId": group_id})

        if has_tool_options_update:
            await db.conversationtooloption.delete_many(where={"conversationId": conversation_id})
            for tool_id, options in normalized_tool_options.items():
                await db.conversationtooloption.create(
                    data={
                        "conversationId": conversation_id,
                        "toolConfigId": tool_id,
                        "options": Json(options),
                    }
                )

        conversation_update_data: dict[str, Any] = {"toolSelectionMode": tool_selection_mode}
        if has_subagents_enabled_update:
            conversation_update_data["subagentsEnabled"] = subagents_enabled
        await db.conversation.update(
            where={"id": conversation_id},
            data=conversation_update_data,  # type: ignore[arg-type]
        )
        if has_builtin_update:
            await db.conversation.update(
                where={"id": conversation_id},
                data={"disabledBuiltinToolIds": Json(disabled_builtin_tool_ids)},
            )

        return {"success": True}
    finally:
        await db.disconnect()


# =============================================================================
# Schema Indexer Routes (for SQL database tools)
# =============================================================================


@router.post(
    "/tools/{tool_id}/schema/index",
    response_model=SchemaIndexJobResponse,
    tags=["Schema Indexer"],
)
async def trigger_schema_index(
    tool_id: str,
    request: TriggerSchemaIndexRequest = Body(default=TriggerSchemaIndexRequest()),
    _user: User = Depends(require_admin),
):
    """
    Trigger schema indexing for a SQL database tool. Admin only.

    Starts a background job to introspect the database schema and create
    embeddings for each table (table name, columns, constraints, indexes).

    The embeddings enable semantic search of the database schema, helping
    the AI write better queries by understanding the database structure.
    """
    # Get the tool config
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    # Only allow for SQL database tools that support schema indexing
    if tool_config.tool_type.value not in SCHEMA_INDEXER_CAPABLE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Schema indexing is only available for {', '.join(sorted(SCHEMA_INDEXER_CAPABLE_TYPES))} tools, got '{tool_config.tool_type.value}'",
        )

    # Check that schema indexing is enabled
    conn_config = tool_config.connection_config or {}
    if not conn_config.get("schema_index_enabled", False):
        raise HTTPException(
            status_code=400,
            detail="Schema indexing is not enabled for this tool. Enable it in the tool configuration.",
        )

    # Start indexing
    try:
        job = await schema_indexer.trigger_index(
            tool_config_id=tool_id,
            tool_type=tool_config.tool_type.value,
            connection_config=conn_config,
            full_reindex=request.full_reindex,
            search_mode=request.search_mode,
            adopt_search_settings=request.adopt_search_settings,
            tool_name=safe_tool_name(tool_config.name) or None,
        )
    except (JobIntentError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return schema_indexer.job_to_response(job)


@router.get(
    "/tools/{tool_id}/schema/status",
    response_model=Optional[SchemaIndexJobResponse],
    tags=["Schema Indexer"],
)
async def get_schema_index_status(tool_id: str, _user: User = Depends(require_admin)):
    """Get the latest schema indexing job status for a tool. Admin only."""
    job = await schema_indexer.get_latest_job(tool_id)
    return job


@router.get(
    "/tools/{tool_id}/schema/job/{job_id}",
    response_model=SchemaIndexJobResponse,
    tags=["Schema Indexer"],
)
async def get_schema_index_job(tool_id: str, job_id: str, _user: User = Depends(require_admin)):
    """Get a specific schema indexing job status. Admin only."""
    job = await schema_indexer.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")
    return job


@router.post(
    "/tools/{tool_id}/schema/job/{job_id}/cancel",
    tags=["Schema Indexer"],
)
async def cancel_schema_index_job(tool_id: str, job_id: str, _user: User = Depends(require_admin)):
    """Cancel an active schema indexing job. Admin only."""
    job = await schema_indexer.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")

    success = await schema_indexer.cancel_job(job_id)
    if not success:
        raise HTTPException(status_code=400, detail="Cannot cancel job (not active)")

    return {"message": "Cancellation requested", "job_id": job_id}


@router.delete(
    "/tools/{tool_id}/schema/index",
    tags=["Schema Indexer"],
)
async def delete_schema_index(tool_id: str, _user: User = Depends(require_admin)):
    """Delete all schema embeddings for a tool. Admin only."""
    tool = await repository.get_tool_config(tool_id)
    if tool is None or tool.tool_type.value not in SCHEMA_INDEXER_CAPABLE_TYPES:
        raise HTTPException(status_code=404, detail="Schema tool configuration not found")
    success, message = await schema_indexer.delete_index(tool_id, safe_tool_name(tool.name))
    if not success:
        raise HTTPException(status_code=500, detail=message)

    return {"message": message}


class SchemaStatsResponse(BaseModel):
    """Response for schema index statistics."""

    embedding_count: int = Field(description="Number of table embeddings")
    last_indexed_at: Optional[str] = Field(default=None, description="ISO timestamp of last successful index")
    schema_hash: Optional[str] = Field(default=None, description="Hash of indexed schema for change detection")
    # Memory estimation for the schema index stored in pgvector
    embedding_dimension: Optional[int] = Field(default=None, description="Dimension of embedding vectors")
    estimated_memory_mb: Optional[float] = Field(
        default=None,
        description="Estimated memory size in MB (pgvector storage, not process RAM)",
    )


def _estimate_schema_index_memory_mb(
    embedding_count: int,
    embedding_dimension: int | None,
    avg_content_chars: int = 1500,
) -> float | None:
    """
    Estimate memory footprint for a schema index stored in pgvector.

    This is the storage footprint in PostgreSQL, not process RAM
    (schema indexes use pgvector, not FAISS in-memory indexes).

    Args:
        embedding_count: Number of embeddings
        embedding_dimension: Dimension of embedding vectors
        avg_content_chars: Average characters per schema entry (table definitions)

    Returns:
        Estimated size in MB, or None if dimension is unknown
    """
    if embedding_count == 0 or embedding_dimension is None:
        return None

    # Vector storage: embedding_count * dimensions * 4 bytes (float32)
    vector_bytes = embedding_count * embedding_dimension * 4

    # Content storage: schema text (table definitions are typically 1-3KB)
    content_bytes = embedding_count * avg_content_chars

    # Metadata overhead: ~200 bytes per embedding (uuid, index_name, table_name, etc.)
    metadata_bytes = embedding_count * 200

    # PostgreSQL row overhead: ~23 bytes per row + ~4 bytes tuple header
    pg_overhead_bytes = embedding_count * 27

    total_bytes = vector_bytes + content_bytes + metadata_bytes + pg_overhead_bytes

    # Convert to MB with 10% overhead for indexes
    return round(total_bytes * 1.1 / (1024 * 1024), 2)


@router.get(
    "/tools/{tool_id}/schema/stats",
    response_model=SchemaStatsResponse,
    tags=["Schema Indexer"],
)
async def get_schema_index_stats(tool_id: str, _user: User = Depends(require_admin)):
    """Get schema index statistics for a tool. Admin only."""
    # Get tool config first to get the name
    tool_config = await repository.get_tool_config(tool_id)

    # Get embedding count - pass both tool_id and safe tool name
    tool_name = safe_tool_name(tool_config.name) if tool_config else None
    embedding_count = await schema_indexer.get_embedding_count(tool_id, tool_name)
    last_indexed_at = None
    schema_hash = None

    if tool_config:
        conn_config = tool_config.connection_config or {}
        last_indexed_at = conn_config.get("last_schema_indexed_at")
        schema_hash = conn_config.get("schema_hash")

    # Get embedding dimension from app settings
    settings = await repository.get_settings()
    embedding_dimension = settings.embedding_dimension if settings else None

    # Estimate memory size
    estimated_memory_mb = _estimate_schema_index_memory_mb(embedding_count, embedding_dimension)

    return SchemaStatsResponse(
        embedding_count=embedding_count,
        last_indexed_at=last_indexed_at,
        schema_hash=schema_hash,
        embedding_dimension=embedding_dimension,
        estimated_memory_mb=estimated_memory_mb,
    )


@router.get(
    "/schema/jobs",
    response_model=List[SchemaIndexJobResponse],
    tags=["Schema Indexer"],
)
async def list_schema_jobs(
    limit: int = 50,
    _user: User = Depends(require_admin),
):
    """
    List all schema indexing jobs across all tools. Admin only.

    Returns jobs sorted by created_at descending.
    """
    jobs = await schema_indexer.list_all_jobs(limit=limit)
    return jobs


@router.post(
    "/tools/{tool_id}/schema/job/{job_id}/retry",
    response_model=SchemaIndexJobResponse,
    tags=["Schema Indexer"],
)
async def retry_schema_index_job(
    tool_id: str,
    job_id: str,
    _user: User = Depends(require_admin),
):
    """
    Retry a failed or cancelled schema job with its original action. Admin only.

    Older or stale jobs need a manual refresh or a deliberate full rebuild.
    External embeddings may incur provider charges.
    """
    # Verify job belongs to tool
    existing_job = await schema_indexer.get_job_status(job_id)
    if not existing_job:
        raise HTTPException(status_code=404, detail="Job not found")
    if existing_job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")

    # Retry the job
    try:
        new_job = await schema_indexer.retry_job(job_id)
    except (JobIntentError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not new_job:
        raise HTTPException(status_code=400, detail="Cannot retry job (not failed/cancelled)")

    return schema_indexer.job_to_response(new_job)


# =============================================================================
# SolidWorks PDM Indexer Routes
# =============================================================================


@router.post(
    "/tools/{tool_id}/pdm/index",
    response_model=PdmIndexJobResponse,
    tags=["PDM Indexer"],
)
async def trigger_pdm_index(
    tool_id: str,
    request: TriggerPdmIndexRequest = Body(default=TriggerPdmIndexRequest()),
    _user: User = Depends(require_admin),
):
    """
    Trigger PDM metadata indexing for a SolidWorks PDM tool. Admin only.

    Starts a background job to extract document metadata from the PDM database
    and create embeddings for semantic search over parts, assemblies, drawings,
    materials, BOMs, and other PDM properties.
    """
    # Get the tool config
    tool_config = await repository.get_tool_config(tool_id)
    if not tool_config:
        raise HTTPException(status_code=404, detail="Tool configuration not found")

    # Only allow for solidworks_pdm tools
    expected_type = ToolType("solidworks_pdm")
    if tool_config.tool_type != expected_type:
        raise HTTPException(
            status_code=400,
            detail=f"PDM indexing is only available for solidworks_pdm tools, got '{tool_config.tool_type.value}'",
        )

    # Start indexing
    try:
        job = await pdm_indexer.trigger_index(
            tool_config_id=tool_id,
            connection_config=tool_config.connection_config or {},
            full_reindex=request.full_reindex,
            search_mode=request.search_mode,
            adopt_search_settings=request.adopt_search_settings,
            tool_name=safe_tool_name(tool_config.name) or None,
        )
    except (JobIntentError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return PdmIndexJobResponse(
        id=job.id,
        tool_config_id=job.tool_config_id,
        status=job.status,
        index_name=job.index_name,
        progress_percent=job.progress_percent,
        total_documents=job.total_documents,
        processed_documents=job.processed_documents,
        skipped_documents=job.skipped_documents,
        total_chunks=job.total_chunks,
        processed_chunks=job.processed_chunks,
        error_message=job.error_message,
        cancel_requested=job.cancel_requested,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


@router.get(
    "/tools/{tool_id}/pdm/status",
    response_model=Optional[PdmIndexJobResponse],
    tags=["PDM Indexer"],
)
async def get_pdm_index_status(tool_id: str, _user: User = Depends(require_admin)):
    """Get the latest PDM indexing job status for a tool. Admin only."""
    job = await pdm_indexer.get_latest_job(tool_id)
    return job


@router.get(
    "/tools/{tool_id}/pdm/job/{job_id}",
    response_model=PdmIndexJobResponse,
    tags=["PDM Indexer"],
)
async def get_pdm_index_job(tool_id: str, job_id: str, _user: User = Depends(require_admin)):
    """Get a specific PDM indexing job status. Admin only."""
    job = await pdm_indexer.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")
    return job


@router.post(
    "/tools/{tool_id}/pdm/job/{job_id}/cancel",
    tags=["PDM Indexer"],
)
async def cancel_pdm_index_job(tool_id: str, job_id: str, _user: User = Depends(require_admin)):
    """Cancel an active PDM indexing job. Admin only."""
    job = await pdm_indexer.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")

    success = await pdm_indexer.cancel_job(job_id)
    if not success:
        raise HTTPException(status_code=400, detail="Cannot cancel job (not active)")

    return {"message": "Cancellation requested", "job_id": job_id}


@router.delete(
    "/tools/{tool_id}/pdm/index",
    tags=["PDM Indexer"],
)
async def delete_pdm_index(tool_id: str, _user: User = Depends(require_admin)):
    """Delete all PDM embeddings for a tool. Admin only."""
    success, message = await pdm_indexer.delete_index(tool_id)
    if not success:
        raise HTTPException(status_code=500, detail=message)

    return {"message": message}


class PdmStatsResponse(BaseModel):
    """Response for PDM index statistics."""

    document_count: int = Field(description="Number of indexed documents")
    embedding_count: int = Field(description="Number of embeddings")
    last_indexed_at: Optional[str] = Field(default=None, description="ISO timestamp of last successful index")


@router.get(
    "/tools/{tool_id}/pdm/stats",
    response_model=PdmStatsResponse,
    tags=["PDM Indexer"],
)
async def get_pdm_index_stats(tool_id: str, _user: User = Depends(require_admin)):
    """Get PDM index statistics for a tool. Admin only."""
    # Get counts
    tool_config = await repository.get_tool_config(tool_id)
    tool_name = safe_tool_name(tool_config.name) if tool_config else None

    document_count = await pdm_indexer.get_document_count(tool_id, tool_name)
    embedding_count = await pdm_indexer.get_embedding_count(tool_id, tool_name)

    # The index stays usable while a later job runs or after it failed or was cancelled.
    last_completed_at = await pdm_indexer.get_last_completed_at(tool_id)
    last_indexed_at = last_completed_at.isoformat() if last_completed_at else None

    return PdmStatsResponse(
        document_count=document_count,
        embedding_count=embedding_count,
        last_indexed_at=last_indexed_at,
    )


@router.get(
    "/pdm/jobs",
    response_model=List[PdmIndexJobResponse],
    tags=["PDM Indexer"],
)
async def list_pdm_jobs(
    limit: int = 50,
    _user: User = Depends(require_admin),
):
    """
    List all PDM indexing jobs across all tools. Admin only.

    Returns jobs sorted by created_at descending.
    """
    jobs = await pdm_indexer.list_all_jobs(limit=limit)
    return jobs


@router.post(
    "/tools/{tool_id}/pdm/job/{job_id}/retry",
    response_model=PdmIndexJobResponse,
    tags=["PDM Indexer"],
)
async def retry_pdm_index_job(
    tool_id: str,
    job_id: str,
    _user: User = Depends(require_admin),
):
    """
    Retry a failed or cancelled PDM job with its original action. Admin only.

    Older or stale jobs need a manual refresh or a deliberate full rebuild.
    A full rebuild removes deleted vault IDs. External embeddings may incur
    provider charges.
    """
    # Verify job belongs to tool
    existing_job = await pdm_indexer.get_job_status(job_id)
    if not existing_job:
        raise HTTPException(status_code=404, detail="Job not found")
    if existing_job.tool_config_id != tool_id:
        raise HTTPException(status_code=404, detail="Job not found for this tool")

    # Retry the job
    try:
        new_job = await pdm_indexer.retry_job(job_id)
    except (JobIntentError, ownership.IndexOwnershipError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not new_job:
        raise HTTPException(status_code=400, detail="Cannot retry job (not failed/cancelled)")

    return PdmIndexJobResponse(
        id=new_job.id,
        tool_config_id=new_job.tool_config_id,
        status=new_job.status,
        index_name=new_job.index_name,
        progress_percent=new_job.progress_percent,
        total_documents=new_job.total_documents,
        processed_documents=new_job.processed_documents,
        skipped_documents=new_job.skipped_documents,
        total_chunks=new_job.total_chunks,
        processed_chunks=new_job.processed_chunks,
        error_message=new_job.error_message,
        cancel_requested=new_job.cancel_requested,
        created_at=new_job.created_at,
        started_at=new_job.started_at,
        completed_at=new_job.completed_at,
    )
