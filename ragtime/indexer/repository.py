"""
Database repository for indexer jobs and metadata.

Provides Prisma-backed persistence for IndexJob and IndexMetadata,
replacing the previous JSON file-based storage.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import hmac
import importlib
import json
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, List, Literal, Mapping, Optional, cast

from fastapi import HTTPException

from ragtime.chat_runtime.presets import CHAT_LEGACY_BUILTIN_TOOL_ID_ALIASES
from ragtime.content_protection.hosted import authorize_persistence
from ragtime.content_protection.models import ContentProtectionError
from ragtime.core.app_setting_defaults import (
    DEFAULT_AGGREGATE_SEARCH,
    DEFAULT_AUTHENTICATED_WEBGL_BACKGROUND_ENABLED,
    DEFAULT_CHAT_ATTACHMENT_TOKEN_BUDGET,
    DEFAULT_CHAT_AUTO_COMPACTION_THRESHOLD_PERCENT,
    DEFAULT_CHAT_COMPACTION_THRESHOLD_PERCENT,
    DEFAULT_CHUNKING_MAX_BATCH_SIZE,
    DEFAULT_CHUNKING_MAX_WORKERS,
    DEFAULT_CHUNKING_USE_TOKENS,
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_EXPORT_PASSWORD_MIN_LENGTH,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_LOWERCASE,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_NUMBER,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_SPECIAL,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_UPPERCASE,
    DEFAULT_GITHUB_COPILOT_BASE_URL,
    DEFAULT_HTTP_PROXY_SAFE_TIMEOUT_SECONDS,
    DEFAULT_IMAGE_PAYLOAD_LIMITS,
    DEFAULT_INCLUDE_COPILOT_THIRD_PARTY_MODELS,
    DEFAULT_INDEXING_MEMORY_BUDGET_MB,
    DEFAULT_IVFFLAT_LISTS,
    DEFAULT_LEGACY_ODOO_CONTAINER,
    DEFAULT_LEGACY_POSTGRES_CONTAINER,
    DEFAULT_LEGACY_POSTGRES_PORT,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_QUERY_RESULTS,
    DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    DEFAULT_MCP_DEFAULT_ROUTE_AUTH,
    DEFAULT_MCP_DEFAULT_ROUTE_AUTH_METHOD,
    DEFAULT_MCP_ENABLED,
    DEFAULT_OCR_CONCURRENCY_LIMIT,
    DEFAULT_OCR_MODE,
    DEFAULT_OCR_PROVIDER,
    DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS,
    DEFAULT_OPENAPI_MODEL_PREFIX_ENABLED,
    DEFAULT_OPENAPI_SYNC_CHAT_MODELS,
    DEFAULT_QUERY_TIMEOUT_SECONDS,
    DEFAULT_SCRATCHPAD_WINDOW_SIZE,
    DEFAULT_SEARCH_MMR_LAMBDA,
    DEFAULT_SEARCH_MODE,
    DEFAULT_SEARCH_RESULTS_K,
    DEFAULT_SEARCH_USE_MMR,
    DEFAULT_SEQUENTIAL_INDEX_LOADING,
    DEFAULT_SERVER_NAME,
    DEFAULT_SHOW_TOOL_CARD_FOOTER_ACTIONS,
    DEFAULT_SNAPSHOT_RETENTION_DAYS,
    DEFAULT_SNAPSHOT_STALE_BRANCH_THRESHOLD,
    DEFAULT_TOOL_OUTPUT_MODE,
    DEFAULT_TOOL_SKILLS_ENABLED,
    DEFAULT_USERSPACE_CODE_INDEX_DEBOUNCE_SECONDS,
    DEFAULT_USERSPACE_CODE_INDEX_ENABLED,
    DEFAULT_USERSPACE_CODE_INDEX_MAX_ATTEMPTS,
    DEFAULT_USERSPACE_CODE_INDEX_RECONCILE_INTERVAL_SECONDS,
    DEFAULT_USERSPACE_DUPLICATE_COPY_CHATS,
    DEFAULT_USERSPACE_DUPLICATE_COPY_FILES,
    DEFAULT_USERSPACE_DUPLICATE_COPY_METADATA,
    DEFAULT_USERSPACE_DUPLICATE_COPY_MOUNTS,
    DEFAULT_USERSPACE_MOUNT_SYNC_INTERVAL_SECONDS,
)
from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.core.auth import refresh_ldap_user_groups_if_expired
from ragtime.core.database import get_db
from ragtime.core.datetimes import (
    coerce_utc_datetime,
    parse_utc_iso_datetime,
    utc_now,
)
from ragtime.core.encryption import (
    CONNECTION_CONFIG_PASSWORD_FIELDS,
    ENCRYPTED_PREFIX,
    attempt_decrypt,
    decrypt_json_passwords,
    decrypt_secret,
    encrypt_json_passwords,
    encrypt_secret,
)
from ragtime.core.logging import get_logger
from ragtime.core.performance import timed_operation
from ragtime.core.profiles import desktop_launch
from ragtime.core.sql import sql_quote_literal as _sql_quote_literal
from ragtime.core.sql_utils import strip_table_metadata
from ragtime.core.theme import canonicalize_theme_pack_id
from ragtime.core.tokenization import count_tokens
from ragtime.core.tool_access import (
    AccessSubject,
    IndexAccessLevel,
    MatchedAccessRule,
    ToolSurface,
    ensure_index_access_policy,
    evaluate_surface_access,
    normalize_default_access_level,
    summarize_access_policy,
    tool_type_supports_write,
)
from ragtime.core.userspace_limits import (
    clamp_archive_max_file_count,
    clamp_archive_max_total_size_bytes,
    clamp_userspace_primitive_archive_max_entries,
    clamp_userspace_primitive_upload_max_bytes,
    clamp_userspace_sqlite_import_max_bytes,
    resolve_userspace_exec_timeout_bounds,
)
from ragtime.core.userspace_preview_sandbox import (
    USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS,
    normalize_userspace_preview_sandbox_flags,
)
from ragtime.desktop_db_types import AppSettingsUpdateInput, Json, McpAuthMethod, Prisma
from ragtime.desktop_db_types import ChatTaskStatus as PrismaChatTaskStatus
from ragtime.desktop_db_types import IndexJob as PrismaIndexJob
from ragtime.desktop_db_types import IndexJobPhase as PrismaIndexJobPhase
from ragtime.desktop_db_types import IndexMetadata as PrismaIndexMetadata
from ragtime.desktop_db_types import IndexStatus as PrismaIndexStatus
from ragtime.desktop_db_types import ToolType as PrismaToolType
from ragtime.desktop_db_types import VectorStoreType as PrismaVectorStoreType
from ragtime.http_api.models import (
    HTTP_API_SECRET_FIELDS,
    merge_http_api_secret_updates,
    sanitize_persisted_http_api_connection_config,
)
from ragtime.http_api.secrets import (
    clear_undecryptable_http_api_nested_secrets,
    configured_http_api_secret_paths,
    decrypt_http_api_nested_secrets,
    encrypt_http_api_nested_secrets,
    undecryptable_http_api_secret_paths,
)
from ragtime.indexer.chat_events import with_event_channel
from ragtime.indexer.denial_notices import build_denial_message, denial_dedup_key, denial_preview_events, latest_denial_message_id
from ragtime.indexer.job_warnings import warnings_from_persisted
from ragtime.indexer.models import (
    DEFAULT_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
    SCHEMA_INDEXER_CAPABLE_TOOL_TYPES,
    AccessPolicyPreviewRequest,
    AccessPolicyPreviewResponse,
    AccessPolicyPreviewRuleMatch,
    AccessPolicyPreviewSurfaceResult,
    AccessSummaryMode,
    AppSettings,
    ChatMessage,
    ChatTask,
    ChatTaskStatus,
    ChatTaskStreamingState,
    Conversation,
    ConversationBranch,
    ConversationBranchKind,
    ConversationBranchSummary,
    ConversationMessagePreview,
    ConversationMessageWindow,
    ConversationSummaryResponse,
    ConversationWindowEntry,
    ConversationWindowMetadata,
    FaissSearchConcurrencyMode,
    IndexAccessEntry,
    IndexAccessEntryUpdate,
    IndexAccessPolicyResponse,
    IndexAccessPolicyUpdateRequest,
    IndexConfig,
    IndexJob,
    IndexJobPhase,
    IndexStatus,
    MessageSnapshotRestore,
    OcrMode,
    OcrProvider,
    ProviderPromptDebugRecord,
    ReceivedConversationShare,
    ToolAccessEntry,
    ToolAccessEntryUpdate,
    ToolAccessLevel,
    ToolAccessPolicyResponse,
    ToolAccessPolicyUpdateRequest,
    ToolCallRecord,
    ToolConfig,
    ToolGroup,
    ToolOutputMode,
    ToolType,
    VectorStoreType,
    VisualizationBranchSummary,
)
from ragtime.indexer.tool_health import tool_health_monitor
from ragtime.indexer.tool_presentation import normalize_tool_presentation
from ragtime.indexer.utils import safe_tool_name
from ragtime.indexer.vector_backends import get_faiss_backend
from ragtime.indexer.vector_utils import FILESYSTEM_STAGING_PREFIX
from ragtime.search import ownership
from ragtime.search.contracts import SearchScope
from ragtime.search.storage import SearchStore

logger = get_logger(__name__)

FILESYSTEM_ANALYSIS_DRAFT = "_filesystem_analysis_draft"

_CONVERSATION_WINDOW_PAGE_BUDGET_BYTES = 256 * 1024
# Branch mutations rewrite whole-transcript JSON and may freeze every legacy
# branch prefix, which exceeds Prisma's 5 second default on long chats.
_BRANCH_MUTATION_TX_MAX_WAIT = timedelta(seconds=10)
_BRANCH_MUTATION_TX_TIMEOUT = timedelta(seconds=30)


class ConversationBranchMutationError(RuntimeError):
    """A branch mutation was rejected without changing persisted state."""

    def __init__(self, detail: str, *, status_code: int = 409) -> None:
        super().__init__(detail)
        self.status_code = status_code


class ConversationWindowStaleError(RuntimeError):
    """A revision-bound transcript read no longer matches persisted content."""


def _is_unique_violation(exc: Exception) -> bool:
    try:
        unique_violation_error = getattr(importlib.import_module("prisma.errors"), "UniqueViolationError", None)
    except Exception:
        return False
    return isinstance(unique_violation_error, type) and isinstance(exc, unique_violation_error)


def _normalize_ocr_mode_value(value: Any) -> str:
    normalized = str(getattr(value, "value", value) or "").strip().lower()
    if normalized == "ollama":
        return "vision"
    return normalized or "disabled"


def _normalize_ocr_snapshot(config_snapshot: dict | None) -> dict | None:
    if not isinstance(config_snapshot, dict):
        return config_snapshot
    normalized = dict(config_snapshot)
    mode = _normalize_ocr_mode_value(normalized.get("ocr_mode"))
    normalized["ocr_mode"] = mode
    if mode == "vision" and "ocr_provider" not in normalized:
        normalized["ocr_provider"] = "ollama"
    return normalized


EDITABLE_INDEX_CONFIG_SNAPSHOT_KEYS: tuple[str, ...] = (
    "file_patterns",
    "exclude_patterns",
    "chunk_size",
    "chunk_overlap",
    "max_file_size_kb",
    "ocr_mode",
    "ocr_provider",
    "ocr_vision_model",
    "git_clone_timeout_minutes",
    "git_history_depth",
    "reindex_interval_hours",
    "reindex_start_minute",
    "reindex_timezone",
)

PUBLIC_INDEX_CONFIG_SNAPSHOT_KEYS: tuple[str, ...] = (
    "search_mode",
    "vector_store_type",
    *EDITABLE_INDEX_CONFIG_SNAPSHOT_KEYS,
)


def public_index_config_snapshot(config_snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return only public config fields, excluding server-owned identity, hashes, and provenance."""
    if not isinstance(config_snapshot, Mapping):
        return {}
    return {key: copy.deepcopy(config_snapshot[key]) for key in PUBLIC_INDEX_CONFIG_SNAPSHOT_KEYS if key in config_snapshot}


def merge_editable_index_config_snapshot(
    existing_snapshot: Mapping[str, Any] | None,
    incoming_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge editable config fields onto the stored snapshot, preserving server-written provenance."""
    merged: dict[str, Any] = copy.deepcopy(dict(existing_snapshot)) if isinstance(existing_snapshot, Mapping) else {}
    if str(merged.get("ocr_mode") or "").strip().lower() == "ollama":
        merged["ocr_mode"] = "vision"
        if "ocr_provider" not in merged:
            merged["ocr_provider"] = "ollama"
    for key in EDITABLE_INDEX_CONFIG_SNAPSHOT_KEYS:
        if key in incoming_snapshot:
            merged[key] = copy.deepcopy(incoming_snapshot[key])
    normalized = _normalize_ocr_snapshot(merged)
    return normalized if isinstance(normalized, dict) else merged


def schema_or_pdm_index_source(tool_type: ToolType | str) -> tuple[str, str] | None:
    """Return (index_prefix, ownership_source) for schema-capable or PDM tools."""
    value = tool_type.value if isinstance(tool_type, ToolType) else str(tool_type)
    if value in {tool.value for tool in SCHEMA_INDEXER_CAPABLE_TOOL_TYPES}:
        return ("schema", "schema")
    if value == ToolType.SOLIDWORKS_PDM.value:
        return ("pdm", "pdm")
    return None


def _sanitize_for_postgres(text: str) -> str:
    """
    Sanitize text for PostgreSQL storage.

    PostgreSQL text columns cannot store null bytes (\\u0000).
    This function removes them to prevent storage errors.

    Args:
        text: The text to sanitize.

    Returns:
        Sanitized text safe for PostgreSQL storage.
    """
    return text.replace("\x00", "") if text else text


def _sanitize_json_for_postgres(value: Any) -> Any:
    """Recursively sanitize nested JSON-like payloads for PostgreSQL storage."""
    if isinstance(value, str):
        return _sanitize_for_postgres(value)
    if isinstance(value, list):
        return [_sanitize_json_for_postgres(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json_for_postgres(item) for item in value]
    if isinstance(value, dict):
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            sanitized_key = _sanitize_for_postgres(key) if isinstance(key, str) else key
            sanitized[sanitized_key] = _sanitize_json_for_postgres(item)
        return sanitized
    return value


def _safe_serialize(value: Any) -> str:
    try:
        return json.dumps(value, default=str)
    except Exception:
        return str(value) if value is not None else ""


def _sql_jsonb_literal(value: Any) -> str:
    """Quote a JSON-compatible value as a PostgreSQL jsonb literal."""
    sanitized = _sanitize_json_for_postgres(value)
    payload = json.dumps(sanitized, default=str, ensure_ascii=False, separators=(",", ":"))
    return f"{_sql_quote_literal(payload)}::jsonb"


def _identifier_in_allowed_models(
    identifier: str,
    allowed_models: list[str],
) -> bool:
    normalized_identifier = identifier.strip()
    return bool(normalized_identifier) and normalized_identifier in {value.strip() for value in allowed_models if value.strip()}


def _resolve_default_conversation_model(app_settings: Optional[AppSettings]) -> str:
    """Resolve the configured default model for a new conversation."""
    if app_settings is None:
        return "gpt-4-turbo"

    manual_default = str(getattr(app_settings, "default_chat_model", "") or "").strip()
    configured_model = str(app_settings.llm_model or "").strip()
    allowed_models = [str(value).strip() for value in (app_settings.allowed_chat_models or []) if str(value).strip()]

    if allowed_models:
        if manual_default and _identifier_in_allowed_models(manual_default, allowed_models):
            return manual_default
        if configured_model and _identifier_in_allowed_models(configured_model, allowed_models):
            return configured_model
        return allowed_models[0]

    if manual_default:
        return manual_default
    if configured_model:
        return configured_model
    return "gpt-4-turbo"


def _extract_tool_calls_from_events(
    events: list[dict[str, Any]] | None,
) -> list[ToolCallRecord] | None:
    """Build compatibility tool-call records from chronological message events."""
    if not events:
        return None

    tool_calls: list[ToolCallRecord] = []
    for event in events:
        if not isinstance(event, dict) or event.get("type") != "tool":
            continue
        tool_calls.append(
            ToolCallRecord(
                tool=str(event.get("tool", "")),
                input=event.get("input"),
                output=event.get("output"),
                connection=event.get("connection"),
                presentation=normalize_tool_presentation(
                    str(event.get("tool", "")),
                    cast(Optional[dict[str, Any]], event.get("connection")),
                    cast(Optional[dict[str, Any]], event.get("presentation")),
                ),
                mcp=event.get("mcp"),
            )
        )

    return tool_calls or None


def _normalize_message_events(
    events: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Normalize additive tool event metadata for backwards compatibility."""
    if not events:
        return events

    normalized_events: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            normalized_events.append(event)
            continue

        normalized_event = with_event_channel(event)
        if event.get("type") != "tool":
            normalized_events.append(normalized_event)
            continue

        presentation = normalize_tool_presentation(
            str(event.get("tool", "")),
            cast(Optional[dict[str, Any]], event.get("connection")),
            cast(Optional[dict[str, Any]], event.get("presentation")),
        )
        if presentation:
            normalized_event["presentation"] = presentation
        if event.get("mcp") is not None:
            normalized_event["mcp"] = event.get("mcp")
        normalized_events.append(normalized_event)

    return normalized_events


def _synthesize_events_from_legacy_message(
    message: Any,
) -> list[dict[str, Any]] | None:
    """Build chronological events for legacy assistant messages that only stored tool_calls."""
    if not isinstance(message, dict):
        return None

    legacy_tool_calls = message.get("tool_calls")
    if not isinstance(legacy_tool_calls, list) or not legacy_tool_calls:
        return None

    events: list[dict[str, Any]] = []
    for tool_call in legacy_tool_calls:
        if not isinstance(tool_call, dict):
            continue
        event = {
            "type": "tool",
            "channel": "commentary",
            "tool": tool_call.get("tool", ""),
            "input": tool_call.get("input"),
            "output": tool_call.get("output"),
            "connection": tool_call.get("connection"),
        }
        if tool_call.get("mcp") is not None:
            event["mcp"] = tool_call.get("mcp")
        presentation = normalize_tool_presentation(
            str(tool_call.get("tool", "")),
            cast(Optional[dict[str, Any]], tool_call.get("connection")),
            cast(Optional[dict[str, Any]], tool_call.get("presentation")),
        )
        if presentation:
            event["presentation"] = presentation
        events.append(event)

    content = str(message.get("content", "") or "")
    if content:
        events.append({"type": "content", "channel": "final", "content": content})

    return events or None


def _coerce_legacy_message_entry(message: Any) -> dict[str, Any] | None:
    """Normalize a persisted message entry into a dictionary payload."""
    if isinstance(message, dict):
        return message

    if isinstance(message, str):
        stripped = message.strip()
        if not stripped:
            return None

        try:
            parsed = json.loads(stripped)
        except Exception:
            parsed = None

        if isinstance(parsed, dict):
            return parsed

        if isinstance(parsed, str):
            parsed = parsed.strip()
            if parsed:
                return {"role": "assistant", "content": parsed}
            return None

        return {"role": "assistant", "content": stripped}

    return None


def _normalize_message_payloads(messages_data: Any) -> list[dict[str, Any]]:
    """Normalize persisted conversation messages into a list of dict entries."""
    raw_entries: list[Any]
    if messages_data is None:
        raw_entries = []
    elif isinstance(messages_data, list):
        raw_entries = messages_data
    elif isinstance(messages_data, tuple):
        raw_entries = list(messages_data)
    else:
        raw_entries = [messages_data]

    normalized: list[dict[str, Any]] = []
    for entry in raw_entries:
        message = _coerce_legacy_message_entry(entry)
        if message is not None:
            normalized.append(message)
    return normalized


def _normalize_string_list(value: Any) -> list[str]:
    """Return unique non-empty strings from JSON-ish list values."""
    if not isinstance(value, list):
        return []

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
        if not item or item in seen:
            continue
        normalized.append(item)
        seen.add(item)
    return normalized


def _normalize_loaded_tool_skill_ids(value: Any) -> list[str]:
    """Return unique non-empty tool skill IDs while preserving order."""
    if value is None:
        return []
    json_data = getattr(value, "data", None)
    if json_data is not None:
        value = json_data
    if isinstance(value, str):
        raw_values: Iterable[Any] = [value]
    else:
        try:
            iter(value)
        except TypeError:
            return []
        raw_values = cast(Iterable[Any], value)

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        skill_id = str(item or "").strip()
        if not skill_id or skill_id in seen:
            continue
        normalized.append(skill_id)
        seen.add(skill_id)
    return normalized


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return count_tokens(text)


def _provider_compaction_system_content(summary: str) -> str:
    return (
        "Earlier conversation history has been compacted. Use this continuity summary as the authoritative context "
        "for messages before this point, then continue with the uncompressed messages that follow.\n\n"
        f"{summary}"
    )


def _truncate_tool_output_for_history(output: str, max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS) -> str:
    if not output:
        return "(no output)"
    output = strip_table_metadata(output)
    if max_chars > 0 and len(output) > max_chars:
        return output[:max_chars] + "... (truncated)"
    return output


def _estimate_message_tokens(message: dict[str, Any]) -> int:
    """Estimate tokens for a message.

    If events exist, they contain the full picture (content + tool calls).
    Otherwise fall back to content + legacy tool_calls to avoid double-counting.
    """
    role = str(message.get("role") or "")
    if role == "compaction":
        return _estimate_text_tokens(_provider_compaction_system_content(str(message.get("content", ""))))

    events = message.get("events")
    if isinstance(events, list) and events:
        tokens = 0
        for event in events:
            if not isinstance(event, dict):
                continue
            if event.get("type") == "content":
                tokens += _estimate_text_tokens(str(event.get("content", "")))
            elif event.get("type") == "tool":
                tokens += _estimate_text_tokens(_safe_serialize(event.get("input")))
                tokens += _estimate_text_tokens(_truncate_tool_output_for_history(str(event.get("output", ""))))
        return tokens

    # Fallback: use content + legacy tool_calls
    tokens = _estimate_text_tokens(str(message.get("content", "")))

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            tokens += _estimate_text_tokens(_safe_serialize(call.get("input")))
            tokens += _estimate_text_tokens(_truncate_tool_output_for_history(str(call.get("output", ""))))

    return tokens


def _estimate_conversation_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(_estimate_message_tokens(message) for message in messages)


def _estimate_effective_conversation_tokens(messages: list[dict[str, Any]]) -> int:
    last_compaction_index = -1
    for idx, message in enumerate(messages):
        if message.get("role") == "compaction":
            last_compaction_index = idx
    if last_compaction_index >= 0:
        return _estimate_conversation_tokens(messages[last_compaction_index:])
    return _estimate_conversation_tokens(messages)


def _to_prisma_index_status(status: IndexStatus) -> PrismaIndexStatus:
    """Convert model IndexStatus to Prisma IndexStatus."""
    return PrismaIndexStatus(status.value)


def _to_prisma_index_job_phase(phase: IndexJobPhase) -> PrismaIndexJobPhase:
    """Convert model IndexJobPhase to Prisma IndexJobPhase."""
    return PrismaIndexJobPhase(phase.value)


def _to_prisma_tool_type(tool_type: ToolType) -> PrismaToolType:
    """Convert model ToolType to Prisma ToolType."""
    return PrismaToolType(tool_type.value)


def _to_prisma_vector_store_type(
    store_type: VectorStoreType,
) -> PrismaVectorStoreType:
    """Convert model VectorStoreType to Prisma enum."""
    return PrismaVectorStoreType(store_type.value)


def _from_prisma_vector_store_type(
    store_type: PrismaVectorStoreType,
) -> VectorStoreType:
    """Convert Prisma vector store enum to model VectorStoreType."""
    return VectorStoreType(store_type.value)


def _to_prisma_task_status(status: ChatTaskStatus) -> PrismaChatTaskStatus:
    """Convert model ChatTaskStatus to Prisma ChatTaskStatus."""
    return PrismaChatTaskStatus(status.value)


def _to_prisma_faiss_search_concurrency_mode(
    mode: FaissSearchConcurrencyMode | str,
) -> str:
    """Convert model FAISS search concurrency mode to persisted string value."""
    normalized = mode if isinstance(mode, FaissSearchConcurrencyMode) else FaissSearchConcurrencyMode(mode)
    return "global_mode" if normalized is FaissSearchConcurrencyMode.GLOBAL else normalized.value


def _normalize_faiss_search_concurrency_mode_value(
    value: FaissSearchConcurrencyMode | str | None,
) -> FaissSearchConcurrencyMode:
    """Normalize Prisma/client/raw stored values to wire-mode enum values."""
    candidate = getattr(value, "value", value)
    normalized = str(candidate or FaissSearchConcurrencyMode.PER_INDEX.value).strip().lower()
    if normalized in {"global", "global_mode"}:
        return FaissSearchConcurrencyMode.GLOBAL
    return FaissSearchConcurrencyMode.PER_INDEX


class _SearchTransaction:
    """Join metadata's transaction rather than opening a second Prisma transaction."""

    def __init__(self, transaction: Any) -> None:
        self._transaction = transaction

    def tx(self, *, timeout: int) -> nullcontext[Any]:
        return nullcontext(self._transaction)


_ACCESS_SURFACES: tuple[ToolSurface, ...] = ("chat", "workspace", "mcp")
_PRISMA_DEFAULT_FIELDS: dict[str, str] = {
    "default_chat_access": "defaultChatAccess",
    "default_workspace_access": "defaultWorkspaceAccess",
    "default_mcp_access": "defaultMcpAccess",
}


@dataclass(frozen=True)
class _AccessTables:
    """SQL table names and Prisma delegate names for one resource's ACL tables."""

    resource_table: str
    resource_key: str
    policy_table: str
    user_table: str
    group_table: str
    owner_column: str
    owner_field: str
    owner_relation: str
    policy_delegate: str
    user_delegate: str
    group_delegate: str


_TOOL_ACCESS_TABLES = _AccessTables(
    resource_table="tool_configs",
    resource_key="id",
    policy_table="tool_access_policies",
    user_table="tool_user_access",
    group_table="tool_auth_group_access",
    owner_column="tool_config_id",
    owner_field="toolConfigId",
    owner_relation="toolConfig",
    policy_delegate="toolaccesspolicy",
    user_delegate="tooluseraccess",
    group_delegate="toolauthgroupaccess",
)
_INDEX_ACCESS_TABLES = _AccessTables(
    resource_table="index_metadata",
    resource_key="name",
    policy_table="index_access_policies",
    user_table="index_user_access",
    group_table="index_auth_group_access",
    owner_column="index_metadata_id",
    owner_field="indexMetadataId",
    owner_relation="indexMetadata",
    policy_delegate="indexaccesspolicy",
    user_delegate="indexuseraccess",
    group_delegate="indexauthgroupaccess",
)


def _has_access_surface(entry: Any) -> bool:
    return any(getattr(entry, f"{surface}_access") is not None for surface in _ACCESS_SURFACES)


def _cap_access_level(level: Any, *, supports_write: bool) -> ToolAccessLevel | None:
    if level is None:
        return None
    return normalize_default_access_level(level, allow_write=supports_write)


def _cap_entry_levels(entry: Any, *, supports_write: bool) -> Any:
    """Cap a principal row's levels to what the resource type supports."""
    return entry.model_copy(
        update={f"{surface}_access": _cap_access_level(getattr(entry, f"{surface}_access"), supports_write=supports_write) for surface in _ACCESS_SURFACES}
    )


def _tool_default_allow_write(tool: Any) -> bool:
    return bool(getattr(tool, "allowWrite", False)) and tool_type_supports_write(getattr(tool, "toolType", None))


def _enum_text(value: Any) -> str | None:
    return None if value is None else str(getattr(value, "value", value))


def _normalized_defaults(source: Any, *, allow_write: bool, existing_mcp_access: str | None) -> dict[str, ToolAccessLevel]:
    """Normalize draft or request defaults; a missing MCP default keeps the existing one."""
    mcp_level = source.default_mcp_access if source.default_mcp_access is not None else existing_mcp_access
    return {
        "default_chat_access": normalize_default_access_level(source.default_chat_access, allow_write=allow_write),
        "default_workspace_access": normalize_default_access_level(source.default_workspace_access, allow_write=allow_write),
        "default_mcp_access": normalize_default_access_level(mcp_level, allow_write=allow_write),
    }


def _update_defaults(request: Any, defaults: dict[str, ToolAccessLevel]) -> dict[str, ToolAccessLevel]:
    """Omit the MCP default from updates when the request left it unset."""
    if request.default_mcp_access is not None:
        return dict(defaults)
    return {key: level for key, level in defaults.items() if key != "default_mcp_access"}


def _access_default_fields(policy: Any, *, allow_write: bool) -> dict[str, ToolAccessLevel]:
    return {
        "default_chat_access": normalize_default_access_level(getattr(policy, "defaultChatAccess", None), allow_write=allow_write),
        "default_workspace_access": normalize_default_access_level(getattr(policy, "defaultWorkspaceAccess", None), allow_write=allow_write),
        "default_mcp_access": normalize_default_access_level(getattr(policy, "defaultMcpAccess", None), allow_write=allow_write),
    }


def _index_access_default_fields(policy: Any) -> dict[str, IndexAccessLevel]:
    """Index defaults never grant write, so every normalized level is deny or read."""
    return cast(dict[str, IndexAccessLevel], _access_default_fields(policy, allow_write=False))


def _access_row(policy_id: str, principal_key: str, entry: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "policyId": policy_id,
        principal_key: entry.principal_id,
        "chatAccess": entry.chat_access,
        "workspaceAccess": entry.workspace_access,
    }
    if entry.mcp_access is not None:
        row["mcpAccess"] = entry.mcp_access
    return row


def _preserves_mcp_access(request: ToolAccessPolicyUpdateRequest) -> bool:
    """A request that omits every MCP field predates MCP rules, so existing MCP rules must survive it."""
    if "default_mcp_access" in request.model_fields_set:
        return False
    return all("mcp_access" not in entry.model_fields_set for entry in [*request.users, *request.groups])


async def _carry_forward_mcp_access(
    user_delegate: Any,
    group_delegate: Any,
    policy_id: str,
    users: list[Any],
    groups: list[Any],
) -> tuple[list[Any], list[Any]]:
    existing_users = _existing_mcp_levels(await user_delegate.find_many(where={"policyId": policy_id}), "userId")
    existing_groups = _existing_mcp_levels(await group_delegate.find_many(where={"policyId": policy_id}), "authGroupId")
    return _with_mcp_levels(users, existing_users), _with_mcp_levels(groups, existing_groups)


def _existing_mcp_levels(rows: Sequence[Any], principal_field: str) -> dict[str, ToolAccessLevel]:
    return {str(getattr(row, principal_field)): getattr(row, "mcpAccess") for row in rows if getattr(row, "mcpAccess", None) is not None}


def _with_mcp_levels(entries: list[Any], existing: dict[str, ToolAccessLevel]) -> list[Any]:
    """Keep each requested principal's existing MCP level and add MCP-only rows the request does not mention."""
    requested_ids = {entry.principal_id for entry in entries}
    kept = [entry.model_copy(update={"mcp_access": existing.get(entry.principal_id)}) for entry in entries]
    mcp_only = [
        ToolAccessEntryUpdate(principal_id=principal_id, mcp_access=level) for principal_id, level in existing.items() if principal_id not in requested_ids
    ]
    return [*kept, *mcp_only]


def _surface_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "chat_access": row.get("chat_access"),
        "workspace_access": row.get("workspace_access"),
        "mcp_access": row.get("mcp_access"),
    }


def _user_entry_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "principal_id": str(row.get("principal_id") or ""),
        **_surface_fields(row),
        "display_name": row.get("display_name"),
        "principal_detail": row.get("username"),
        "orphaned": not bool(row.get("username") or row.get("display_name")),
    }


def _group_entry_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    member_count = int(row.get("active_member_count") or 0)
    return {
        "principal_id": str(row.get("principal_id") or ""),
        **_surface_fields(row),
        "display_name": row.get("display_name"),
        "principal_detail": row.get("provider"),
        "member_count": member_count,
        "orphaned": member_count <= 0 or not bool(row.get("display_name")),
    }


def _written_user_fields(entry: Any, user: Any) -> dict[str, Any]:
    return {
        **entry.model_dump(),
        "display_name": getattr(user, "displayName", None),
        "principal_detail": getattr(user, "username", None),
        "orphaned": False,
    }


def _written_group_fields(entry: Any, group: Any) -> dict[str, Any]:
    return {
        **entry.model_dump(),
        "display_name": getattr(group, "displayName", None),
        "principal_detail": _enum_text(getattr(group, "provider", None)),
        "orphaned": False,
    }


def _matching_preview_rules(
    surface: str,
    *,
    subject_user: Any | None,
    draft_users: list[Any],
    draft_groups: list[Any],
    memberships: dict[str, dict[str, Any]],
) -> list[MatchedAccessRule]:
    """Match draft rules to the subject; expired memberships only contribute explicit denies."""
    if subject_user is None:
        return []
    rules: list[MatchedAccessRule] = []
    for entry in draft_users:
        level = getattr(entry, f"{surface}_access")
        if entry.principal_id == subject_user.id and level is not None:
            display_name = str(getattr(subject_user, "displayName", None) or getattr(subject_user, "username", None) or subject_user.id)
            rules.append(MatchedAccessRule("user", subject_user.id, display_name, _enum_text(getattr(subject_user, "authProvider", None)), level))
    for entry in draft_groups:
        level = getattr(entry, f"{surface}_access")
        membership = memberships.get(entry.principal_id)
        if level is None or membership is None:
            continue
        if not (membership.get("is_active") or level == "deny"):
            continue
        rules.append(
            MatchedAccessRule(
                "group",
                entry.principal_id,
                str(membership.get("display_name") or entry.principal_id),
                membership.get("provider"),
                level,
            )
        )
    return rules


class IndexerRepository:
    """Repository for indexer data persistence via Prisma."""

    def __init__(self) -> None:
        self._conversation_branch_locks: dict[str, asyncio.Lock] = {}

    def _get_conversation_branch_lock(self, conversation_id: str) -> asyncio.Lock:
        lock = self._conversation_branch_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._conversation_branch_locks[conversation_id] = lock
        return lock

    async def _get_db(self) -> Prisma:
        """Get database connection."""
        return await get_db()

    async def _lock_conversation_for_branch_mutation(self, tx: Any, conversation_id: str) -> Any:
        """Serialize all branch/message RMW operations across application workers."""
        rows = await tx.query_raw(f"SELECT id FROM conversations WHERE id = {_sql_quote_literal(conversation_id)} FOR UPDATE")
        if not rows:
            return None
        return await tx.conversation.find_unique(where={"id": conversation_id}, include={"user": True})

    async def _freeze_and_validate_branch_bases(
        self,
        tx: Any,
        conversation_id: str,
        messages: list[dict[str, Any]],
        *,
        active_branch_id: Optional[str] = None,
    ) -> dict[str, tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]]:
        """Freeze legacy branch prefixes and return validated (row, base, suffix).

        Legacy unparented rows have no authoritative ancestry.  Their current
        conversation prefix is used once as a compatibility snapshot; a prefix
        overwritten before this migration cannot be recovered.
        """
        rows = await tx.conversationbranch.find_many(where={"conversationId": conversation_id})
        by_id = {str(row.id): row for row in rows}
        resolved: dict[str, tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]] = {}
        resolving: set[str] = set()

        async def resolve(branch_id: str) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
            if branch_id in resolved:
                return resolved[branch_id]
            if branch_id in resolving:
                raise ConversationBranchMutationError("Conversation branch lineage contains a cycle")
            row = by_id.get(branch_id)
            if row is None:
                raise ConversationBranchMutationError("Conversation branch lineage is missing its parent")
            resolving.add(branch_id)
            point = int(getattr(row, "branchPointIndex", -1))
            if point < 0:
                raise ConversationBranchMutationError("Conversation branch has an invalid branch point")
            raw_base = getattr(row, "baseMessages", None)
            raw_suffix = getattr(row, "preservedMessages", None)
            if not isinstance(raw_suffix, list) or any(not isinstance(message, dict) for message in raw_suffix):
                raise ConversationBranchMutationError("Conversation branch contains malformed messages")
            suffix = list(raw_suffix)
            if raw_base is None:
                parent_id = getattr(row, "parentBranchId", None)
                if str(row.id) == active_branch_id:
                    if point > len(messages):
                        raise ConversationBranchMutationError("Active branch has a short prefix")
                    base = list(messages[:point])
                elif parent_id:
                    _parent, parent_base, parent_suffix = await resolve(str(parent_id))
                    inherited = parent_base + parent_suffix
                    if point > len(inherited):
                        raise ConversationBranchMutationError("Conversation branch lineage has a short prefix")
                    base = list(inherited[:point])
                else:
                    if point > len(messages):
                        raise ConversationBranchMutationError("Conversation branch has a short legacy prefix")
                    base = list(messages[:point])
                await tx.conversationbranch.update(where={"id": row.id}, data={"baseMessages": Json(base), "updatedAt": utc_now()})
            else:
                if not isinstance(raw_base, list):
                    raise ConversationBranchMutationError("Conversation branch has malformed prefix data")
                if any(not isinstance(message, dict) for message in raw_base):
                    raise ConversationBranchMutationError("Conversation branch contains malformed prefix data")
                base = list(raw_base)
            if len(base) != point:
                raise ConversationBranchMutationError("Conversation branch prefix length does not match its branch point")
            resolving.remove(branch_id)
            resolved[branch_id] = (row, base, suffix)
            return resolved[branch_id]

        branch_ids = list(by_id)
        if active_branch_id in by_id:
            branch_ids.remove(cast(str, active_branch_id))
            branch_ids.insert(0, cast(str, active_branch_id))
        for branch_id in branch_ids:
            await resolve(branch_id)
        return resolved

    async def _has_legacy_branch_bases(self, tx: Any, conversation_id: str) -> bool:
        rows = await tx.query_raw(
            f"SELECT id FROM conversation_branches WHERE conversation_id = {_sql_quote_literal(conversation_id)} AND base_messages IS NULL LIMIT 1"
        )
        return bool(rows)

    @staticmethod
    def _validated_branch_payload(row: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        point = int(getattr(row, "branchPointIndex", -1))
        base = getattr(row, "baseMessages", None)
        suffix = getattr(row, "preservedMessages", None)
        if point < 0 or not isinstance(base, list) or not isinstance(suffix, list):
            raise ConversationBranchMutationError("Conversation branch has malformed snapshot data")
        if any(not isinstance(message, dict) for message in base + suffix):
            raise ConversationBranchMutationError("Conversation branch contains malformed messages")
        if len(base) != point:
            raise ConversationBranchMutationError("Conversation branch prefix length does not match its branch point")
        return list(base), list(suffix)

    async def _freeze_and_preserve_active_branch(
        self, tx: Any, conversation_id: str, messages: list[dict[str, Any]], active_branch_id: Optional[str]
    ) -> dict[str, tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]]:
        """Freeze legacy prefixes and save the active source at its own point."""
        if await self._has_legacy_branch_bases(tx, conversation_id):
            branches = await self._freeze_and_validate_branch_bases(tx, conversation_id, messages, active_branch_id=active_branch_id)
        else:
            branches = {}
            if active_branch_id:
                row = await tx.conversationbranch.find_unique(where={"id": active_branch_id})
                if not row or getattr(row, "conversationId", None) != conversation_id:
                    raise ConversationBranchMutationError("Conversation has a stale active branch")
                base, suffix = self._validated_branch_payload(row)
                branches[str(active_branch_id)] = (row, base, suffix)
        if not active_branch_id:
            return branches
        source = branches.get(str(active_branch_id))
        if source is None:
            raise ConversationBranchMutationError("Conversation has a stale active branch")
        row, _base, _suffix = source
        point = int(getattr(row, "branchPointIndex", -1))
        if point < 0 or point > len(messages):
            raise ConversationBranchMutationError("Active branch has a short prefix")
        await tx.conversationbranch.update(
            where={"id": row.id},
            data={
                "baseMessages": Json(list(messages[:point])),
                "preservedMessages": Json(list(messages[point:])),
                "updatedAt": utc_now(),
            },
        )
        return branches

    # -------------------------------------------------------------------------
    # Job Operations
    # -------------------------------------------------------------------------

    async def create_job(self, job: IndexJob) -> IndexJob:
        """Create a new indexing job in the database."""
        db = await self._get_db()
        observed = await db.indexmetadata.find_unique(where={"name": job.name})
        display = observed.displayName if observed else None
        async with db.tx() as tx:
            await ownership.lock_index_names(tx, job.name, display or job.name)
            metadata = await tx.indexmetadata.find_unique(where={"name": job.name})
            if (metadata.id if metadata else None) != (observed.id if observed else None) or (metadata and metadata.displayName != display):
                raise ownership.IndexOwnershipError("The document changed during admission.")
            await ownership.check_index_owner(
                tx,
                job.name,
                job.source_type,
                owner_id=metadata.id if metadata else None,
                allow_new=True,
                require_idle=True,
            )
            if job.config.adopt_search_settings:
                if not metadata or not job.config.search_mode:
                    raise ownership.IndexOwnershipError("Adoption requires an existing index and an explicit search mode.")
                if job.config.adoption_owner_id is None:
                    active = await SearchStore(tx).active(SearchScope(job.source_type, job.name))
                    job.config.adoption_owner_id = metadata.id
                    job.config.adoption_generation = active.generation if active else None
                else:
                    await self.check_job_adoption(tx, job)
            await self._insert_index_job(tx, job)
        return job

    async def check_job_adoption(self, tx: Any, job: IndexJob) -> None:
        """Reject stale conversions under the caller's index-name fence."""
        if not job.config.adopt_search_settings:
            return
        metadata = await tx.indexmetadata.find_unique(where={"name": job.name})
        if not metadata or metadata.id != job.config.adoption_owner_id or metadata.sourceType != job.source_type:
            raise ownership.IndexOwnershipError("The index was replaced after this rebuild was requested.")
        active = await SearchStore(tx).active(SearchScope(job.source_type, job.name))
        if (active.generation if active else None) != job.config.adoption_generation:
            raise ownership.IndexOwnershipError("A newer generation superseded this rebuild.")

    @staticmethod
    async def _insert_index_job(db: Any, job: IndexJob) -> None:
        # First create the config
        config_data = {
            "name": job.config.name,
            "description": job.config.description,
            "filePatterns": job.config.file_patterns,
            "excludePatterns": job.config.exclude_patterns,
            "chunkSize": job.config.chunk_size,
            "chunkOverlap": job.config.chunk_overlap,
            "embeddingModel": job.config.embedding_model,
            "configSnapshot": Json(job.config.job_snapshot()),
        }

        # Create job with nested config
        job_data: dict[str, Any] = {
            "id": job.id,
            "name": job.name,
            "status": _to_prisma_index_status(job.status),
            "phase": _to_prisma_index_job_phase(job.phase),
            "sourceType": job.source_type,
            "sourcePath": job.source_path,
            "gitUrl": job.git_url,
            "gitBranch": job.git_branch,
            "gitToken": encrypt_secret(job.git_token) if job.git_token else None,
            "totalFiles": job.total_files,
            "processedFiles": job.processed_files,
            "totalChunks": job.total_chunks,
            "processedChunks": job.processed_chunks,
            "errorMessage": job.error_message,
            "warnings": Json(job.warnings.model_dump(mode="json")),
            "createdAt": job.created_at,
            "startedAt": job.started_at,
            "completedAt": job.completed_at,
            "config": {"create": config_data},
        }

        await db.indexjob.create(data=cast(Any, job_data), include={"config": True})

        logger.debug(f"Created job {job.id} in database")

    async def get_job(self, job_id: str) -> Optional[IndexJob]:
        """Get a job by ID."""
        db = await self._get_db()

        prisma_job = await db.indexjob.find_unique(where={"id": job_id}, include={"config": True})

        if prisma_job is None:
            return None

        return self._prisma_job_to_model(prisma_job)

    async def list_jobs(self) -> list[IndexJob]:
        """List all jobs."""
        db = await self._get_db()

        prisma_jobs = await db.indexjob.find_many(include={"config": True}, order={"createdAt": "desc"})

        return [self._prisma_job_to_model(j) for j in prisma_jobs]

    async def update_job(self, job: IndexJob) -> IndexJob:
        """Update an existing job."""
        db = await self._get_db()

        await db.indexjob.update_many(
            where=cast(
                Any,
                {
                    "id": job.id,
                    "status": {"in": [PrismaIndexStatus.pending, PrismaIndexStatus.processing]},
                    "phase": {"not": PrismaIndexJobPhase.cancelled},
                },
            ),
            data={  # type: ignore[arg-type]
                "status": _to_prisma_index_status(job.status),
                "phase": _to_prisma_index_job_phase(job.phase),
                "totalFiles": job.total_files,
                "processedFiles": job.processed_files,
                "totalChunks": job.total_chunks,
                "processedChunks": job.processed_chunks,
                "errorMessage": job.error_message,
                "warnings": Json(job.warnings.model_dump(mode="json")),
                "startedAt": job.started_at,
                "completedAt": job.completed_at,
            },
        )

        logger.debug(f"Updated job {job.id} in database")
        return job

    async def get_active_job_for_index(self, name: str) -> Optional[IndexJob]:
        """Get an active (pending/processing) job for the given index name.

        Returns the first active job found, or None if no active jobs exist.
        """
        db = await self._get_db()

        # Find any pending or processing job for this index
        prisma_job = await db.indexjob.find_first(
            where={  # type: ignore[arg-type]
                "name": name,
                "OR": [
                    {"status": PrismaIndexStatus.pending},
                    {"status": PrismaIndexStatus.processing},
                ],
            },
            include={"config": True},
            order={"createdAt": "desc"},
        )

        if prisma_job:
            return self._prisma_job_to_model(prisma_job)
        return None

    async def list_active_index_names(self) -> set[str]:
        """List index names with pending or processing jobs."""
        db = await self._get_db()
        rows = await db.indexjob.find_many(
            where={
                "OR": [
                    {"status": PrismaIndexStatus.pending},
                    {"status": PrismaIndexStatus.processing},
                ]
            },
            distinct=["name"],
        )
        return {row.name for row in rows}

    async def count_completed_jobs(self, name: str) -> int:
        """Count how many successfully completed jobs exist for an index name."""
        db = await self._get_db()
        return await db.indexjob.count(
            where={  # type: ignore[arg-type]
                "name": name,
                "status": PrismaIndexStatus.completed,
            }
        )

    async def count_jobs(self, name: str) -> int:
        """Count all jobs for an index name."""
        db = await self._get_db()
        return await db.indexjob.count(where={"name": name})

    async def list_stale_analyze_only_git_metadata(self, max_age_seconds: int) -> list[PrismaIndexMetadata]:
        """List abandoned analyze-only git metadata rows that can be pruned."""
        db = await self._get_db()
        cutoff = utc_now() - timedelta(seconds=max_age_seconds)
        candidates = await db.indexmetadata.find_many(
            where={  # type: ignore[arg-type]
                "sourceType": "git",
                "gitToken": {"not": None},
                "documentCount": 0,
                "chunkCount": 0,
                "lastModified": {"lt": cutoff},
            }
        )

        stale: list[PrismaIndexMetadata] = []
        for metadata in candidates:
            snapshot = getattr(metadata, "configSnapshot", None)
            if isinstance(snapshot, dict) and snapshot.get("_analyze_only_git_token") is True:
                stale.append(metadata)
        return stale

    def _prisma_job_to_model(self, prisma_job: PrismaIndexJob) -> IndexJob:
        """Convert Prisma job to Pydantic model."""
        if prisma_job.config is None:
            raise ValueError(f"Job {prisma_job.id} has no config")

        config_snapshot = getattr(prisma_job.config, "configSnapshot", None)
        if config_snapshot is not None:
            config = IndexConfig.model_validate(config_snapshot)
        else:
            config = IndexConfig(
                name=prisma_job.config.name,
                description=prisma_job.config.description,
                file_patterns=prisma_job.config.filePatterns,
                exclude_patterns=prisma_job.config.excludePatterns,
                chunk_size=prisma_job.config.chunkSize,
                chunk_overlap=prisma_job.config.chunkOverlap,
                embedding_model=prisma_job.config.embeddingModel,
            )

        git_token_raw = getattr(prisma_job, "gitToken", None)

        return IndexJob(
            id=prisma_job.id,
            name=prisma_job.name,
            status=IndexStatus(prisma_job.status),
            phase=IndexJobPhase(prisma_job.phase),
            config=config,
            source_type=prisma_job.sourceType,
            source_path=prisma_job.sourcePath,
            git_url=prisma_job.gitUrl,
            git_branch=prisma_job.gitBranch,
            git_token=(decrypt_secret(git_token_raw) if git_token_raw else None),
            total_files=prisma_job.totalFiles,
            processed_files=prisma_job.processedFiles,
            total_chunks=prisma_job.totalChunks,
            processed_chunks=prisma_job.processedChunks,
            error_message=prisma_job.errorMessage,
            warnings=warnings_from_persisted(getattr(prisma_job, "warnings", None)),
            created_at=prisma_job.createdAt,
            started_at=prisma_job.startedAt,
            completed_at=prisma_job.completedAt,
        )

    # -------------------------------------------------------------------------
    # Index Metadata Operations
    # -------------------------------------------------------------------------

    async def upsert_index_metadata(
        self,
        name: str,
        path: str,
        document_count: int,
        chunk_count: int,
        size_bytes: int,
        source_type: str,
        source: Optional[str],
        config_snapshot: Optional[dict],
        description: str = "",
        git_branch: Optional[str] = None,
        git_token: Optional[str] = None,
        preserve_git_token: bool = False,
        display_name: Optional[str] = None,
        vector_store_type: VectorStoreType = VectorStoreType.FAISS,
        *,
        tx: Any | None = None,
        job_id: str | None = None,
    ) -> None:
        """Create or update index metadata."""
        db = tx if tx is not None else await self._get_db()

        # Build create/update data - only include configSnapshot if it has a value
        # Encrypt gitToken for secure storage
        encrypted_git_token = encrypt_secret(git_token) if git_token else None
        prisma_vector_store_type = _to_prisma_vector_store_type(vector_store_type)
        ocr_mode = None
        ocr_provider = None
        ocr_vision_model = None
        normalized_config_snapshot = _normalize_ocr_snapshot(config_snapshot)
        if isinstance(normalized_config_snapshot, dict):
            normalized_config_snapshot.pop("adopt_search_settings", None)
            normalized_config_snapshot.pop("adoption_owner_id", None)
            normalized_config_snapshot.pop("adoption_generation", None)
            ocr_mode = _normalize_ocr_mode_value(normalized_config_snapshot.get("ocr_mode"))
            raw_ocr_provider = normalized_config_snapshot.get("ocr_provider")
            ocr_provider = getattr(raw_ocr_provider, "value", raw_ocr_provider)
            ocr_vision_model = normalized_config_snapshot.get("ocr_vision_model")

        create_data: dict = {
            "name": name,
            "displayName": display_name,
            "description": description,
            "path": path,
            "documentCount": document_count,
            "chunkCount": chunk_count,
            "sizeBytes": size_bytes,
            "sourceType": source_type,
            "source": source,
            "gitBranch": git_branch,
            "gitToken": encrypted_git_token,
            "vectorStoreType": prisma_vector_store_type,
            "ocrMode": ocr_mode or "disabled",
            "ocrProvider": ocr_provider,
            "ocrVisionModel": ocr_vision_model,
            "createdAt": utc_now(),
            "lastModified": utc_now(),
        }
        update_data: dict = {
            "description": description,
            "path": path,
            "documentCount": document_count,
            "chunkCount": chunk_count,
            "sizeBytes": size_bytes,
            "sourceType": source_type,
            "source": source,
            "gitBranch": git_branch,
            "vectorStoreType": prisma_vector_store_type,
            "ocrMode": ocr_mode or "disabled",
            "ocrProvider": ocr_provider,
            "ocrVisionModel": ocr_vision_model,
            "lastModified": utc_now(),
        }

        if git_token or not preserve_git_token:
            update_data["gitToken"] = encrypted_git_token

        # Only update displayName if provided (don't overwrite with None)
        if display_name is not None:
            update_data["displayName"] = display_name

        # Only include configSnapshot if we have actual data
        if normalized_config_snapshot is not None:
            create_data["configSnapshot"] = Json(normalized_config_snapshot)
            update_data["configSnapshot"] = Json(normalized_config_snapshot)

        observed = await db.indexmetadata.find_unique(where={"name": name})
        old_display = observed.displayName if observed else None
        async with db.tx() if tx is None else nullcontext(tx) as writer:
            await ownership.lock_index_names(writer, name, old_display or name, display_name or name)
            current = await writer.indexmetadata.find_unique(where={"name": name})
            if (current.id if current else None) != (observed.id if observed else None) or (current and current.displayName != old_display):
                raise ownership.IndexOwnershipError("The document changed before publication.")
            await ownership.check_index_owner(
                writer,
                name,
                source_type,
                owner_id=current.id if current else None,
                job_id=job_id,
                allow_new=True,
                require_idle=True,
            )
            if display_name and safe_tool_name(display_name) not in (safe_tool_name(name), safe_tool_name(old_display)):
                await ownership.reserve_index_name(writer, safe_tool_name(display_name), job_id=job_id)
            if job_id is not None:
                running = await writer.indexjob.find_unique(where={"id": job_id})
                if not running or running.name != name or running.sourceType != source_type or running.status not in ("pending", "processing"):
                    raise ownership.IndexOwnershipError("The indexing job is no longer active.")
            record = await writer.indexmetadata.upsert(where={"name": name}, data=cast(Any, {"create": create_data, "update": update_data}))
            if current is None:
                await ensure_index_access_policy(record.id, db=writer)

        logger.debug(f"Upserted metadata for index {name}")

    async def get_index_metadata(self, name: str) -> Optional[PrismaIndexMetadata]:
        """Get metadata for a specific index."""
        db = await self._get_db()
        return await db.indexmetadata.find_unique(where={"name": name})

    async def update_index_metadata_counts(
        self,
        name: str,
        document_count: int,
        chunk_count: int,
        size_bytes: int,
    ) -> None:
        """Update only the document/chunk/size counts for an index.

        Used to restore counts after a failed re-index without overwriting
        other metadata fields like description, config_snapshot, etc.
        """
        db = await self._get_db()
        await db.indexmetadata.update(
            where={"name": name},
            data={
                "documentCount": document_count,
                "chunkCount": chunk_count,
                "sizeBytes": size_bytes,
                "lastModified": utc_now(),
            },
        )
        logger.debug(f"Updated counts for index {name}: {document_count} docs, {chunk_count} chunks")

    async def list_index_metadata(self) -> list[PrismaIndexMetadata]:
        """List all index metadata."""
        db = await self._get_db()
        return await db.indexmetadata.find_many(order={"createdAt": "desc"})

    async def delete_index_metadata(self, name: str, *, tx: Any | None = None) -> bool:
        """Delete metadata for an index."""
        db = tx if tx is not None else await self._get_db()
        observed = await db.indexmetadata.find_unique(where={"name": name})
        if not observed:
            return False
        lock_names = [name]
        if observed.displayName and safe_tool_name(observed.displayName):
            lock_names.append(observed.displayName)
        async with db.tx() if tx is None else nullcontext(tx) as writer:
            await ownership.lock_index_names(writer, *lock_names)
            metadata = await writer.indexmetadata.find_unique(where={"name": name})
            if not metadata or metadata.id != observed.id or metadata.displayName != observed.displayName or metadata.sourceType != observed.sourceType:
                raise ownership.IndexOwnershipError("The document changed before deletion.")
            if metadata.sourceType == "unknown":
                await ownership.check_unknown_document_delete(writer, name, owner_id=metadata.id)
                grant_names = sorted({n for n in (name, metadata.displayName) if n and safe_tool_name(n)})
                await ownership.retire_index_grants(writer, *grant_names)
                await writer.execute_raw("DELETE FROM filesystem_embeddings WHERE index_name = $1", name)
            else:
                await ownership.check_index_owner(writer, name, metadata.sourceType, owner_id=metadata.id, require_idle=True)
                await ownership.retire_index_grants(writer, name)
            await writer.indexmetadata.delete(where={"name": name})
        return True

    async def set_index_enabled(self, name: str, enabled: bool) -> bool:
        """Set the enabled status for an index."""
        db = await self._get_db()

        try:
            await db.indexmetadata.update(where={"name": name}, data={"enabled": enabled})
            logger.debug(f"Set index {name} enabled={enabled}")
            return True
        except Exception as e:
            logger.warning(f"Failed to update enabled status for index {name}: {e}")
            return False

    async def update_index_description(self, name: str, description: str) -> bool:
        """Update the description for an index."""
        db = await self._get_db()

        try:
            await db.indexmetadata.update(where={"name": name}, data={"description": description})
            logger.debug(f"Updated description for index {name}")
            return True
        except Exception as e:
            logger.warning(f"Failed to update description for index {name}: {e}")
            return False

    async def update_index_weight(self, name: str, weight: float) -> bool:
        """Update the search weight for an index."""
        db = await self._get_db()

        # Clamp weight to valid range
        weight = max(0.0, min(10.0, weight))

        try:
            await db.indexmetadata.update(where={"name": name}, data=cast(Any, {"searchWeight": weight}))
            logger.debug(f"Updated search weight for index {name} to {weight}")
            return True
        except Exception as e:
            logger.warning(f"Failed to update search weight for index {name}: {e}")
            return False

    async def update_index_memory_stats(self, name: str, stats: dict[str, Any]) -> bool:
        """Update the observed memory statistics for an index.

        Args:
            name: Index name
            stats: Dictionary with keys:
                - embedding_dimension: int (dimension of vectors)
                - steady_memory_bytes: int (RAM after loading)
                - peak_memory_bytes: int (peak RAM during loading)
                - load_time_seconds: float (time to load)

        Returns:
            True if update succeeded, False otherwise
        """
        db = await self._get_db()

        update_data: dict[str, Any] = {}
        if "embedding_dimension" in stats and stats["embedding_dimension"] is not None:
            update_data["embeddingDimension"] = stats["embedding_dimension"]
        if "steady_memory_bytes" in stats and stats["steady_memory_bytes"] is not None:
            update_data["steadyMemoryBytes"] = stats["steady_memory_bytes"]
        if "peak_memory_bytes" in stats and stats["peak_memory_bytes"] is not None:
            update_data["peakMemoryBytes"] = stats["peak_memory_bytes"]
        if "load_time_seconds" in stats and stats["load_time_seconds"] is not None:
            update_data["loadTimeSeconds"] = stats["load_time_seconds"]

        if not update_data:
            return True  # Nothing to update

        try:
            await db.indexmetadata.update(where={"name": name}, data=cast(Any, update_data))
            logger.debug(f"Updated memory stats for index {name}")
            return True
        except Exception as e:
            logger.warning(f"Failed to update memory stats for index {name}: {e}")
            return False

    async def update_index_config(
        self,
        name: str,
        git_branch: str | None = None,
        config_snapshot: dict | None = None,
        git_token: str | None = None,
        clear_git_token: bool = False,
    ) -> bool:
        """Update the git branch and/or config snapshot for an index."""
        if git_branch is None and config_snapshot is None and not clear_git_token and not git_token:
            return True

        db = await self._get_db()
        observed = await db.indexmetadata.find_unique(where={"name": name})
        if not observed:
            return False
        old_display = getattr(observed, "displayName", None)
        lock_names = [name]
        if old_display and safe_tool_name(old_display):
            lock_names.append(old_display)

        try:
            async with db.tx() as tx:
                await ownership.lock_index_names(tx, *lock_names)
                current = await tx.indexmetadata.find_unique(where={"name": name})
                if not current:
                    return False
                if (
                    getattr(current, "id", None) != getattr(observed, "id", None)
                    or getattr(current, "displayName", None) != old_display
                    or getattr(current, "sourceType", None) != getattr(observed, "sourceType", None)
                ):
                    raise ownership.IndexOwnershipError("The document changed before config update.")

                update_data: dict[str, Any] = {}
                if git_branch is not None:
                    update_data["gitBranch"] = git_branch
                if config_snapshot is not None:
                    current_snapshot = getattr(current, "configSnapshot", None)
                    merged_snapshot = merge_editable_index_config_snapshot(
                        current_snapshot if isinstance(current_snapshot, Mapping) else None,
                        config_snapshot,
                    )
                    update_data["configSnapshot"] = Json(merged_snapshot)
                if clear_git_token:
                    update_data["gitToken"] = None
                elif git_token:
                    update_data["gitToken"] = encrypt_secret(git_token.strip())

                if not update_data:
                    return True

                await tx.indexmetadata.update(where={"name": name}, data=cast(Any, update_data))
                logger.debug(f"Updated config for index {name}")
                return True
        except ownership.IndexOwnershipError:
            raise
        except Exception as e:
            logger.warning(f"Failed to update config for index {name}: {e}")
            return False

    async def rename_index(
        self, old_name: str, new_name: str, display_name: Optional[str] = None, *, index_root: Path | None = None, owner_id: str | None = None
    ) -> bool:
        """Move an owned document and its grants under the same name fence."""
        db = await self._get_db()
        previous = await db.indexmetadata.find_unique(where={"name": old_name})
        if not previous:
            return False
        if not all(name and name not in (".", "..") and Path(name).name == name for name in (old_name, new_name)):
            raise ownership.IndexOwnershipError("Invalid document name.")
        old_display = previous.displayName or old_name
        moved: tuple[Path, Path] | None = None
        try:
            async with db.tx() as tx:
                await ownership.lock_index_names(tx, old_name, old_display, new_name, display_name or new_name)
                await ownership.check_index_owner(tx, old_name, previous.sourceType, owner_id=owner_id or previous.id, require_idle=True)
                await ownership.reserve_index_name(tx, new_name)
                if display_name and safe_tool_name(display_name) != safe_tool_name(new_name):
                    await ownership.reserve_index_name(tx, safe_tool_name(display_name))
                metadata = await tx.indexmetadata.find_unique(where={"name": old_name})
                if not metadata or metadata.id != previous.id or metadata.displayName != previous.displayName or metadata.sourceType not in ("git", "upload"):
                    raise ownership.IndexOwnershipError("The document changed during rename.")
                scope = SearchScope(metadata.sourceType, old_name)
                active = await SearchStore(tx).active(scope)
                if active and active.policy.backend == "pgvector" and active.policy.provider not in ("", "builtin"):
                    await tx.execute_raw("UPDATE filesystem_embeddings SET index_name = $2 WHERE index_name = $1", old_name, new_name)
                elif await tx.filesystemembedding.find_first(where={"indexName": old_name}):
                    raise ownership.IndexOwnershipError("Cannot establish document vector ownership.")
                updates = {"name": new_name, "displayName": display_name or new_name}
                if metadata.path:
                    path = Path(metadata.path)
                    root = path.parent.parent if path.parent.name == ".generations" else path
                    updates["path"] = str(root.with_name(new_name) / path.relative_to(root))
                await ownership.move_index_grants(tx, old_name, new_name)
                await tx.indexmetadata.update(where={"name": old_name}, data=cast(Any, updates))
                await tx.indexjob.update_many(where={"name": old_name}, data={"name": new_name})
                await SearchStore(_SearchTransaction(tx)).rename(scope, SearchScope(metadata.sourceType, new_name))
                if index_root is not None:
                    source, destination = index_root / old_name, index_root / new_name
                    if destination.exists() or destination.is_symlink():
                        raise ownership.IndexOwnershipError("The destination already has index files.")
                    if source.exists():
                        source.rename(destination)
                        moved = (source, destination)
        except BaseException:
            if moved:
                moved[1].rename(moved[0])
            raise
        return True

    # -------------------------------------------------------------------------
    # Application Settings Operations
    # -------------------------------------------------------------------------

    @timed_operation("repository.get_settings")
    async def get_settings(self) -> AppSettings:
        """Get application settings, creating defaults if needed."""
        db = await self._get_db()

        prisma_settings = cast(Any, await db.appsettings.find_unique(where={"id": "default"}))

        if prisma_settings is None:
            # Create default settings
            prisma_settings = cast(
                Any,
                await db.appsettings.create(
                    data={
                        "id": "default",
                        "mcpDefaultRouteAuthMethod": McpAuthMethod(DEFAULT_MCP_DEFAULT_ROUTE_AUTH_METHOD),
                    }
                ),
            )
            logger.info("Created default application settings")

        settings: Any = prisma_settings

        # Decrypt secrets for API response
        openai_key = settings.openaiApiKey or ""
        anthropic_key = settings.anthropicApiKey or ""
        openrouter_key = getattr(settings, "openrouterApiKey", "") or ""
        typesafe_key = getattr(settings, "typesafeApiKey", "") or ""
        openrouter_management_key = getattr(settings, "openrouterManagementApiKey", "") or ""
        github_models_api_token = getattr(settings, "githubModelsApiToken", "") or ""
        github_copilot_access_token = getattr(settings, "githubCopilotAccessToken", "") or ""
        github_copilot_refresh_token = getattr(settings, "githubCopilotRefreshToken", "") or ""
        github_copilot_oauth_refresh_token = getattr(settings, "githubCopilotOauthRefreshToken", "") or ""
        openai_codex_access_token = getattr(settings, "openaiCodexAccessToken", "") or ""
        openai_codex_refresh_token = getattr(settings, "openaiCodexRefreshToken", "") or ""
        mcp_password = getattr(settings, "mcpDefaultRoutePassword", None)

        # Decrypt if encrypted (starts with 'enc::')
        if openai_key:
            openai_key = decrypt_secret(openai_key)
        if anthropic_key:
            anthropic_key = decrypt_secret(anthropic_key)
        if openrouter_key:
            openrouter_key = decrypt_secret(openrouter_key)
        if typesafe_key:
            typesafe_key = decrypt_secret(typesafe_key)
        if openrouter_management_key:
            openrouter_management_key = decrypt_secret(openrouter_management_key)
        if github_models_api_token:
            github_models_api_token = decrypt_secret(github_models_api_token)
        if github_copilot_access_token:
            github_copilot_access_token = decrypt_secret(github_copilot_access_token)
        if github_copilot_refresh_token:
            github_copilot_refresh_token = decrypt_secret(github_copilot_refresh_token)
        if github_copilot_oauth_refresh_token:
            github_copilot_oauth_refresh_token = decrypt_secret(github_copilot_oauth_refresh_token)
        if openai_codex_access_token:
            openai_codex_access_token = decrypt_secret(openai_codex_access_token)
        if openai_codex_refresh_token:
            openai_codex_refresh_token = decrypt_secret(openai_codex_refresh_token)
        if mcp_password:
            mcp_password = decrypt_secret(mcp_password)
        omlx_api_key = decrypt_secret(getattr(settings, "omlxApiKey", None) or "")
        openai_compatible_api_key = decrypt_secret(getattr(settings, "openaiCompatibleApiKey", "") or "")

        try:
            userspace_preview_sandbox_flags = normalize_userspace_preview_sandbox_flags(getattr(settings, "userspacePreviewSandboxFlags", None))
        except ValueError as exc:
            logger.warning(
                "Invalid userspace preview sandbox flags in app settings; falling back to defaults: %s",
                exc,
            )
            userspace_preview_sandbox_flags = list(USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS)
        userspace_exec_timeout_default_seconds, userspace_exec_timeout_max_seconds = resolve_userspace_exec_timeout_bounds(settings)

        return AppSettings(
            id=settings.id,
            # Server branding
            server_name=getattr(settings, "serverName", DEFAULT_SERVER_NAME),
            default_theme_pack=canonicalize_theme_pack_id(getattr(settings, "defaultThemePack", "default")) or "default",
            authenticated_webgl_background_enabled=getattr(
                settings,
                "authenticatedWebglBackgroundEnabled",
                DEFAULT_AUTHENTICATED_WEBGL_BACKGROUND_ENABLED,
            ),
            openapi_model_prefix_enabled=getattr(
                settings,
                "openapiModelPrefixEnabled",
                DEFAULT_OPENAPI_MODEL_PREFIX_ENABLED,
            ),
            available_models_cache_enabled=getattr(settings, "availableModelsCacheEnabled", True),
            show_tool_card_footer_actions=getattr(
                settings,
                "showToolCardFooterActions",
                DEFAULT_SHOW_TOOL_CARD_FOOTER_ACTIONS,
            ),
            tool_skills_enabled=getattr(
                settings,
                "toolSkillsEnabled",
                DEFAULT_TOOL_SKILLS_ENABLED,
            ),
            chat_enabled=getattr(settings, "chatEnabled", True),
            userspace_generation_enabled=getattr(settings, "userspaceGenerationEnabled", True),
            # Embedding settings
            search_mode=getattr(settings, "searchMode", DEFAULT_SEARCH_MODE),
            embedding_provider=getattr(settings, "embeddingProvider", DEFAULT_EMBEDDING_PROVIDER),
            embedding_model=getattr(settings, "embeddingModel", DEFAULT_EMBEDDING_MODEL),
            embedding_dimensions=getattr(settings, "embeddingDimensions", None),
            ollama_protocol=settings.ollamaProtocol,
            ollama_host=settings.ollamaHost,
            ollama_port=settings.ollamaPort,
            ollama_base_url=settings.ollamaBaseUrl,
            llama_cpp_protocol=getattr(settings, "llamaCppProtocol", "http"),
            llama_cpp_host=getattr(settings, "llamaCppHost", "host.docker.internal"),
            llama_cpp_port=getattr(settings, "llamaCppPort", 8081),
            llama_cpp_base_url=getattr(
                settings,
                "llamaCppBaseUrl",
                "http://host.docker.internal:8081",
            ),
            lmstudio_protocol=getattr(settings, "lmstudioProtocol", "http"),
            lmstudio_host=getattr(settings, "lmstudioHost", "host.docker.internal"),
            lmstudio_port=getattr(settings, "lmstudioPort", 1234),
            lmstudio_base_url=getattr(
                settings,
                "lmstudioBaseUrl",
                "http://host.docker.internal:1234",
            ),
            lmstudio_api_key=decrypt_secret(getattr(settings, "lmstudioApiKey", None) or ""),
            omlx_protocol=getattr(settings, "omlxProtocol", "http"),
            omlx_host=getattr(settings, "omlxHost", "host.docker.internal"),
            omlx_port=getattr(settings, "omlxPort", 8000),
            omlx_base_url=getattr(
                settings,
                "omlxBaseUrl",
                "http://host.docker.internal:8000",
            ),
            omlx_api_key=omlx_api_key,
            # LLM settings
            llm_provider=getattr(settings, "llmProvider", DEFAULT_LLM_PROVIDER),
            llm_model=getattr(settings, "llmModel", DEFAULT_LLM_MODEL),
            llm_max_tokens=getattr(settings, "llmMaxTokens", DEFAULT_LLM_MAX_TOKENS),
            image_payload_max_width=getattr(
                settings,
                "imagePayloadMaxWidth",
                DEFAULT_IMAGE_PAYLOAD_LIMITS["max_width"],
            ),
            image_payload_max_height=getattr(
                settings,
                "imagePayloadMaxHeight",
                DEFAULT_IMAGE_PAYLOAD_LIMITS["max_height"],
            ),
            image_payload_max_pixels=getattr(
                settings,
                "imagePayloadMaxPixels",
                DEFAULT_IMAGE_PAYLOAD_LIMITS["max_pixels"],
            ),
            image_payload_max_bytes=getattr(
                settings,
                "imagePayloadMaxBytes",
                DEFAULT_IMAGE_PAYLOAD_LIMITS["max_bytes"],
            ),
            llm_ollama_protocol=getattr(settings, "llmOllamaProtocol", "http"),
            llm_ollama_host=getattr(settings, "llmOllamaHost", "localhost"),
            llm_ollama_port=getattr(settings, "llmOllamaPort", 11434),
            llm_ollama_base_url=getattr(
                settings,
                "llmOllamaBaseUrl",
                "http://localhost:11434",
            ),
            llm_llama_cpp_protocol=getattr(settings, "llmLlamaCppProtocol", "http"),
            llm_llama_cpp_host=getattr(settings, "llmLlamaCppHost", "host.docker.internal"),
            llm_llama_cpp_port=getattr(settings, "llmLlamaCppPort", 8080),
            llm_llama_cpp_base_url=getattr(
                settings,
                "llmLlamaCppBaseUrl",
                "http://host.docker.internal:8080",
            ),
            llm_lmstudio_protocol=getattr(settings, "llmLmstudioProtocol", "http"),
            llm_lmstudio_host=getattr(settings, "llmLmstudioHost", "host.docker.internal"),
            llm_lmstudio_port=getattr(settings, "llmLmstudioPort", 1234),
            llm_lmstudio_base_url=getattr(
                settings,
                "llmLmstudioBaseUrl",
                "http://host.docker.internal:1234",
            ),
            llm_omlx_protocol=getattr(settings, "llmOmlxProtocol", "http"),
            llm_omlx_host=getattr(settings, "llmOmlxHost", "host.docker.internal"),
            llm_omlx_port=getattr(settings, "llmOmlxPort", 8000),
            llm_omlx_base_url=getattr(
                settings,
                "llmOmlxBaseUrl",
                "http://host.docker.internal:8000",
            ),
            openai_compatible_base_url=getattr(settings, "openaiCompatibleBaseUrl", "") or "",
            openai_compatible_api_key=openai_compatible_api_key,
            openai_compatible_provider_name=str(getattr(settings, "openaiCompatibleProviderName", "") or "").strip(),
            openai_compatible_catalog_provider=getattr(settings, "openaiCompatibleCatalogProvider", "") or "",
            openai_compatible_model_limits=getattr(settings, "openaiCompatibleModelLimits", {}) or {},
            openai_api_key=openai_key,
            openai_codex_access_token=openai_codex_access_token,
            openai_codex_refresh_token=openai_codex_refresh_token,
            openai_codex_token_expires_at=getattr(settings, "openaiCodexTokenExpiresAt", None),
            openai_codex_account_id=getattr(settings, "openaiCodexAccountId", "") or "",
            openai_codex_base_url=getattr(settings, "openaiCodexBaseUrl", "https://chatgpt.com/backend-api/codex"),
            has_openai_codex_auth=bool(openai_codex_access_token or openai_codex_refresh_token),
            anthropic_api_key=anthropic_key,
            openrouter_api_key=openrouter_key,
            typesafe_api_key=typesafe_key,
            userspace_build_model=getattr(settings, "userspaceBuildModel", None),
            openrouter_credit_monitor_enabled=getattr(settings, "openrouterCreditMonitorEnabled", False),
            openrouter_low_credit_threshold_usd=getattr(settings, "openrouterLowCreditThresholdUsd", 5.0),
            openrouter_management_api_key=None,
            has_openrouter_management_api_key=bool(openrouter_management_key),
            github_models_api_token=github_models_api_token,
            github_copilot_access_token=github_copilot_access_token,
            github_copilot_refresh_token=github_copilot_refresh_token,
            github_copilot_oauth_refresh_token=github_copilot_oauth_refresh_token,
            github_copilot_token_expires_at=getattr(settings, "githubCopilotTokenExpiresAt", None),
            github_copilot_enterprise_url=getattr(settings, "githubCopilotEnterpriseUrl", None),
            github_copilot_base_url=getattr(
                settings,
                "githubCopilotBaseUrl",
                DEFAULT_GITHUB_COPILOT_BASE_URL,
            ),
            has_claude_code_auth=bool(os.getenv("CLAUDE_CODE_OAUTH_TOKEN", "").strip()),
            include_copilot_third_party_models=getattr(
                settings,
                "includeCopilotThirdPartyModels",
                DEFAULT_INCLUDE_COPILOT_THIRD_PARTY_MODELS,
            ),
            has_github_copilot_auth=bool(github_copilot_access_token),
            allowed_chat_models=settings.allowedChatModels or [],
            default_chat_model=getattr(settings, "defaultChatModel", None),
            # OpenAPI model configuration
            allowed_openapi_models=getattr(settings, "allowedOpenapiModels", None) or [],
            openapi_sync_chat_models=getattr(
                settings,
                "openapiSyncChatModels",
                DEFAULT_OPENAPI_SYNC_CHAT_MODELS,
            ),
            max_iterations=getattr(settings, "maxIterations", DEFAULT_MAX_ITERATIONS),
            chat_compaction_threshold_percent=getattr(
                settings,
                "chatCompactionThresholdPercent",
                DEFAULT_CHAT_COMPACTION_THRESHOLD_PERCENT,
            ),
            chat_auto_compaction_threshold_percent=getattr(
                settings,
                "chatAutoCompactionThresholdPercent",
                DEFAULT_CHAT_AUTO_COMPACTION_THRESHOLD_PERCENT,
            ),
            # Tool settings
            enabled_tools=settings.enabledTools,
            odoo_container=getattr(settings, "odooContainer", DEFAULT_LEGACY_ODOO_CONTAINER),
            postgres_container=getattr(settings, "postgresContainer", DEFAULT_LEGACY_POSTGRES_CONTAINER),
            postgres_host=settings.postgresHost,
            postgres_port=getattr(settings, "postgresPort", DEFAULT_LEGACY_POSTGRES_PORT),
            postgres_user=settings.postgresUser,
            postgres_password=(decrypt_secret(settings.postgresPassword) if settings.postgresPassword else ""),
            postgres_database=settings.postgresDb,
            max_query_results=getattr(settings, "maxQueryResults", DEFAULT_MAX_QUERY_RESULTS),
            query_timeout=getattr(settings, "queryTimeout", DEFAULT_QUERY_TIMEOUT_SECONDS),
            http_proxy_safe_timeout_seconds=getattr(
                settings,
                "httpProxySafeTimeoutSeconds",
                DEFAULT_HTTP_PROXY_SAFE_TIMEOUT_SECONDS,
            ),
            enable_write_ops=settings.enableWriteOps,
            export_password_min_length=getattr(
                settings,
                "exportPasswordMinLength",
                DEFAULT_EXPORT_PASSWORD_MIN_LENGTH,
            ),
            export_password_require_uppercase=getattr(
                settings,
                "exportPasswordRequireUppercase",
                DEFAULT_EXPORT_PASSWORD_REQUIRE_UPPERCASE,
            ),
            export_password_require_lowercase=getattr(
                settings,
                "exportPasswordRequireLowercase",
                DEFAULT_EXPORT_PASSWORD_REQUIRE_LOWERCASE,
            ),
            export_password_require_number=getattr(
                settings,
                "exportPasswordRequireNumber",
                DEFAULT_EXPORT_PASSWORD_REQUIRE_NUMBER,
            ),
            export_password_require_special=getattr(
                settings,
                "exportPasswordRequireSpecial",
                DEFAULT_EXPORT_PASSWORD_REQUIRE_SPECIAL,
            ),
            # Token optimization
            max_tool_output_chars=getattr(
                settings,
                "maxToolOutputChars",
                DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            ),
            scratchpad_window_size=getattr(
                settings,
                "scratchpadWindowSize",
                DEFAULT_SCRATCHPAD_WINDOW_SIZE,
            ),
            # Search configuration
            search_results_k=getattr(settings, "searchResultsK", DEFAULT_SEARCH_RESULTS_K),
            aggregate_search=getattr(settings, "aggregateSearch", DEFAULT_AGGREGATE_SEARCH),
            faiss_search_concurrency_mode=_normalize_faiss_search_concurrency_mode_value(
                getattr(settings, "faissSearchConcurrencyMode", FaissSearchConcurrencyMode.PER_INDEX.value)
            ),
            # Retrieval optimization
            search_use_mmr=getattr(settings, "searchUseMmr", DEFAULT_SEARCH_USE_MMR),
            search_mmr_lambda=getattr(
                settings,
                "searchMmrLambda",
                DEFAULT_SEARCH_MMR_LAMBDA,
            ),
            context_token_budget=getattr(
                settings,
                "contextTokenBudget",
                DEFAULT_CONTEXT_TOKEN_BUDGET,
            ),
            chat_attachment_token_budget=getattr(
                settings,
                "chatAttachmentTokenBudget",
                DEFAULT_CHAT_ATTACHMENT_TOKEN_BUDGET,
            ),
            chunking_use_tokens=getattr(
                settings,
                "chunkingUseTokens",
                DEFAULT_CHUNKING_USE_TOKENS,
            ),
            ivfflat_lists=getattr(settings, "ivfflatLists", DEFAULT_IVFFLAT_LISTS),
            # Performance configuration
            sequential_index_loading=getattr(
                settings,
                "sequentialIndexLoading",
                DEFAULT_SEQUENTIAL_INDEX_LOADING,
            ),
            chunking_max_workers=getattr(
                settings,
                "chunkingMaxWorkers",
                DEFAULT_CHUNKING_MAX_WORKERS,
            ),
            chunking_max_batch_size=getattr(
                settings,
                "chunkingMaxBatchSize",
                DEFAULT_CHUNKING_MAX_BATCH_SIZE,
            ),
            indexing_memory_budget_mb=getattr(
                settings,
                "indexingMemoryBudgetMb",
                DEFAULT_INDEXING_MEMORY_BUDGET_MB,
            ),
            # API Tool Output configuration
            tool_output_mode=ToolOutputMode(getattr(settings, "toolOutputMode", DEFAULT_TOOL_OUTPUT_MODE) or DEFAULT_TOOL_OUTPUT_MODE),
            # MCP configuration
            mcp_enabled=getattr(settings, "mcpEnabled", DEFAULT_MCP_ENABLED),
            mcp_default_route_auth=getattr(
                settings,
                "mcpDefaultRouteAuth",
                DEFAULT_MCP_DEFAULT_ROUTE_AUTH,
            ),
            mcp_default_route_auth_method=getattr(
                settings,
                "mcpDefaultRouteAuthMethod",
                DEFAULT_MCP_DEFAULT_ROUTE_AUTH_METHOD,
            ),
            mcp_default_route_password=mcp_password,
            mcp_default_route_client_id=getattr(settings, "mcpDefaultRouteClientId", None),
            mcp_default_route_allowed_group=getattr(settings, "mcpDefaultRouteAllowedGroup", None),
            has_mcp_default_password=getattr(settings, "mcpDefaultRoutePassword", None) is not None,
            # Embedding dimension tracking
            embedding_dimension=getattr(settings, "embeddingDimension", None),
            embedding_config_hash=getattr(settings, "embeddingConfigHash", None),
            # OCR configuration
            default_ocr_mode=OcrMode(_normalize_ocr_mode_value(getattr(settings, "defaultOcrMode", DEFAULT_OCR_MODE))),
            default_ocr_provider=(
                OcrProvider(default_provider) if (default_provider := getattr(settings, "defaultOcrProvider", DEFAULT_OCR_PROVIDER)) else None
            ),
            default_ocr_vision_model=getattr(settings, "defaultOcrVisionModel", None),
            ocr_concurrency_limit=getattr(
                settings,
                "ocrConcurrencyLimit",
                DEFAULT_OCR_CONCURRENCY_LIMIT,
            ),
            ollama_embedding_timeout_seconds=getattr(
                settings,
                "ollamaEmbeddingTimeoutSeconds",
                DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS,
            ),
            # User Space configuration
            snapshot_retention_days=getattr(
                settings,
                "snapshotRetentionDays",
                DEFAULT_SNAPSHOT_RETENTION_DAYS,
            ),
            snapshot_stale_branch_threshold=getattr(
                settings,
                "snapshotStaleBranchThreshold",
                DEFAULT_SNAPSHOT_STALE_BRANCH_THRESHOLD,
            ),
            userspace_preview_sandbox_flags=userspace_preview_sandbox_flags,
            userspace_duplicate_copy_files_default=getattr(
                settings,
                "userspaceDuplicateCopyFilesDefault",
                DEFAULT_USERSPACE_DUPLICATE_COPY_FILES,
            ),
            userspace_duplicate_copy_metadata_default=getattr(
                settings,
                "userspaceDuplicateCopyMetadataDefault",
                DEFAULT_USERSPACE_DUPLICATE_COPY_METADATA,
            ),
            userspace_duplicate_copy_chats_default=getattr(
                settings,
                "userspaceDuplicateCopyChatsDefault",
                DEFAULT_USERSPACE_DUPLICATE_COPY_CHATS,
            ),
            userspace_duplicate_copy_mounts_default=getattr(
                settings,
                "userspaceDuplicateCopyMountsDefault",
                DEFAULT_USERSPACE_DUPLICATE_COPY_MOUNTS,
            ),
            userspace_mount_sync_interval_seconds=getattr(
                settings,
                "userspaceMountSyncIntervalSeconds",
                DEFAULT_USERSPACE_MOUNT_SYNC_INTERVAL_SECONDS,
            ),
            userspace_mount_sync_start_minute=getattr(
                settings,
                "userspaceMountSyncStartMinute",
                None,
            ),
            userspace_mount_sync_timezone=getattr(
                settings,
                "userspaceMountSyncTimezone",
                None,
            ),
            userspace_code_index_enabled=getattr(
                settings,
                "userspaceCodeIndexEnabled",
                DEFAULT_USERSPACE_CODE_INDEX_ENABLED,
            ),
            userspace_code_index_debounce_seconds=getattr(
                settings,
                "userspaceCodeIndexDebounceSeconds",
                DEFAULT_USERSPACE_CODE_INDEX_DEBOUNCE_SECONDS,
            ),
            userspace_code_index_reconcile_interval_seconds=getattr(
                settings,
                "userspaceCodeIndexReconcileIntervalSeconds",
                DEFAULT_USERSPACE_CODE_INDEX_RECONCILE_INTERVAL_SECONDS,
            ),
            userspace_code_index_max_attempts=getattr(
                settings,
                "userspaceCodeIndexMaxAttempts",
                DEFAULT_USERSPACE_CODE_INDEX_MAX_ATTEMPTS,
            ),
            userspace_code_index_max_concurrency=getattr(
                settings,
                "userspaceCodeIndexMaxConcurrency",
                DEFAULT_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
            ),
            userspace_exec_timeout_default_seconds=userspace_exec_timeout_default_seconds,
            userspace_exec_timeout_max_seconds=userspace_exec_timeout_max_seconds,
            userspace_sqlite_import_max_bytes=clamp_userspace_sqlite_import_max_bytes(getattr(settings, "userspaceSqliteImportMaxBytes", None)),
            userspace_primitive_upload_max_bytes=clamp_userspace_primitive_upload_max_bytes(getattr(settings, "userspacePrimitiveUploadMaxBytes", None)),
            userspace_primitive_archive_max_entries=clamp_userspace_primitive_archive_max_entries(
                getattr(settings, "userspacePrimitiveArchiveMaxEntries", None)
            ),
            archive_max_total_size_bytes=clamp_archive_max_total_size_bytes(getattr(settings, "archiveMaxTotalSizeBytes", None)),
            archive_max_file_count=clamp_archive_max_file_count(getattr(settings, "archiveMaxFileCount", None)),
            updated_at=settings.updatedAt,
        )

    async def update_settings(self, updates: dict) -> AppSettings:
        """Update application settings with provided fields."""
        await self.write_settings(updates)
        return await self.get_settings()

    async def write_settings(self, updates: dict) -> None:
        """Persist application settings; returns once the write commits, without a read-back."""
        db = await self._get_db()

        # A credential is bound to its normalized compatible API root. API
        # callers can omit the key, so enforce the same boundary as the UI.
        if "openai_compatible_base_url" in updates and "openai_compatible_api_key" not in updates:
            from ragtime.core.openai_compatible import normalize_base_url

            current_settings = await self.get_settings()
            old_url = str(current_settings.openai_compatible_base_url or "").strip()
            new_url = str(updates["openai_compatible_base_url"] or "").strip()
            old_normalized = normalize_base_url(old_url) if old_url else ""
            new_normalized = normalize_base_url(new_url) if new_url else ""
            if old_normalized != new_normalized:
                updates = {**updates, "openai_compatible_api_key": ""}

        # Map snake_case to camelCase for Prisma
        field_mapping = {
            # Server branding
            "server_name": "serverName",
            "default_theme_pack": "defaultThemePack",
            "authenticated_webgl_background_enabled": "authenticatedWebglBackgroundEnabled",
            "openapi_model_prefix_enabled": "openapiModelPrefixEnabled",
            "available_models_cache_enabled": "availableModelsCacheEnabled",
            "show_tool_card_footer_actions": "showToolCardFooterActions",
            "tool_skills_enabled": "toolSkillsEnabled",
            "chat_enabled": "chatEnabled",
            "userspace_generation_enabled": "userspaceGenerationEnabled",
            "userspace_build_model": "userspaceBuildModel",
            "openrouter_credit_monitor_enabled": "openrouterCreditMonitorEnabled",
            "openrouter_low_credit_threshold_usd": "openrouterLowCreditThresholdUsd",
            "openrouter_management_api_key": "openrouterManagementApiKey",
            # Embedding settings
            "search_mode": "searchMode",
            "embedding_provider": "embeddingProvider",
            "embedding_model": "embeddingModel",
            "embedding_dimensions": "embeddingDimensions",
            "ollama_protocol": "ollamaProtocol",
            "ollama_host": "ollamaHost",
            "ollama_port": "ollamaPort",
            "ollama_base_url": "ollamaBaseUrl",
            "llama_cpp_protocol": "llamaCppProtocol",
            "llama_cpp_host": "llamaCppHost",
            "llama_cpp_port": "llamaCppPort",
            "llama_cpp_base_url": "llamaCppBaseUrl",
            "lmstudio_protocol": "lmstudioProtocol",
            "lmstudio_host": "lmstudioHost",
            "lmstudio_port": "lmstudioPort",
            "lmstudio_base_url": "lmstudioBaseUrl",
            "lmstudio_api_key": "lmstudioApiKey",
            "omlx_protocol": "omlxProtocol",
            "omlx_host": "omlxHost",
            "omlx_port": "omlxPort",
            "omlx_base_url": "omlxBaseUrl",
            "omlx_api_key": "omlxApiKey",
            # LLM settings
            "llm_provider": "llmProvider",
            "llm_model": "llmModel",
            "llm_max_tokens": "llmMaxTokens",
            "image_payload_max_width": "imagePayloadMaxWidth",
            "image_payload_max_height": "imagePayloadMaxHeight",
            "image_payload_max_pixels": "imagePayloadMaxPixels",
            "image_payload_max_bytes": "imagePayloadMaxBytes",
            "llm_ollama_protocol": "llmOllamaProtocol",
            "llm_ollama_host": "llmOllamaHost",
            "llm_ollama_port": "llmOllamaPort",
            "llm_ollama_base_url": "llmOllamaBaseUrl",
            "llm_llama_cpp_protocol": "llmLlamaCppProtocol",
            "llm_llama_cpp_host": "llmLlamaCppHost",
            "llm_llama_cpp_port": "llmLlamaCppPort",
            "llm_llama_cpp_base_url": "llmLlamaCppBaseUrl",
            "llm_lmstudio_protocol": "llmLmstudioProtocol",
            "llm_lmstudio_host": "llmLmstudioHost",
            "llm_lmstudio_port": "llmLmstudioPort",
            "llm_lmstudio_base_url": "llmLmstudioBaseUrl",
            "llm_omlx_protocol": "llmOmlxProtocol",
            "llm_omlx_host": "llmOmlxHost",
            "llm_omlx_port": "llmOmlxPort",
            "llm_omlx_base_url": "llmOmlxBaseUrl",
            "openai_compatible_base_url": "openaiCompatibleBaseUrl",
            "openai_compatible_api_key": "openaiCompatibleApiKey",
            "openai_compatible_provider_name": "openaiCompatibleProviderName",
            "openai_compatible_catalog_provider": "openaiCompatibleCatalogProvider",
            "openai_compatible_model_limits": "openaiCompatibleModelLimits",
            "openai_api_key": "openaiApiKey",
            "openai_codex_access_token": "openaiCodexAccessToken",
            "openai_codex_refresh_token": "openaiCodexRefreshToken",
            "openai_codex_token_expires_at": "openaiCodexTokenExpiresAt",
            "openai_codex_account_id": "openaiCodexAccountId",
            "openai_codex_base_url": "openaiCodexBaseUrl",
            "anthropic_api_key": "anthropicApiKey",
            "openrouter_api_key": "openrouterApiKey",
            "typesafe_api_key": "typesafeApiKey",
            "github_models_api_token": "githubModelsApiToken",
            "github_copilot_access_token": "githubCopilotAccessToken",
            "github_copilot_refresh_token": "githubCopilotRefreshToken",
            "github_copilot_oauth_refresh_token": "githubCopilotOauthRefreshToken",
            "github_copilot_token_expires_at": "githubCopilotTokenExpiresAt",
            "github_copilot_enterprise_url": "githubCopilotEnterpriseUrl",
            "github_copilot_base_url": "githubCopilotBaseUrl",
            "include_copilot_third_party_models": "includeCopilotThirdPartyModels",
            "allowed_chat_models": "allowedChatModels",
            "default_chat_model": "defaultChatModel",
            "allowed_openapi_models": "allowedOpenapiModels",
            "openapi_sync_chat_models": "openapiSyncChatModels",
            "max_iterations": "maxIterations",
            "chat_compaction_threshold_percent": "chatCompactionThresholdPercent",
            "chat_auto_compaction_threshold_percent": "chatAutoCompactionThresholdPercent",
            # Token optimization settings
            "max_tool_output_chars": "maxToolOutputChars",
            "scratchpad_window_size": "scratchpadWindowSize",
            # Tool settings
            "enabled_tools": "enabledTools",
            "odoo_container": "odooContainer",
            "postgres_container": "postgresContainer",
            "postgres_host": "postgresHost",
            "postgres_port": "postgresPort",
            "postgres_user": "postgresUser",
            "postgres_password": "postgresPassword",
            "postgres_database": "postgresDb",
            "max_query_results": "maxQueryResults",
            "query_timeout": "queryTimeout",
            "http_proxy_safe_timeout_seconds": "httpProxySafeTimeoutSeconds",
            "enable_write_ops": "enableWriteOps",
            # Export password policy
            "export_password_min_length": "exportPasswordMinLength",
            "export_password_require_uppercase": "exportPasswordRequireUppercase",
            "export_password_require_lowercase": "exportPasswordRequireLowercase",
            "export_password_require_number": "exportPasswordRequireNumber",
            "export_password_require_special": "exportPasswordRequireSpecial",
            # Search configuration
            "search_results_k": "searchResultsK",
            "aggregate_search": "aggregateSearch",
            "faiss_search_concurrency_mode": "faissSearchConcurrencyMode",
            # Retrieval optimization
            "search_use_mmr": "searchUseMmr",
            "search_mmr_lambda": "searchMmrLambda",
            "context_token_budget": "contextTokenBudget",
            "chat_attachment_token_budget": "chatAttachmentTokenBudget",
            "chunking_use_tokens": "chunkingUseTokens",
            "ivfflat_lists": "ivfflatLists",
            # Performance configuration
            "sequential_index_loading": "sequentialIndexLoading",
            "chunking_max_workers": "chunkingMaxWorkers",
            "chunking_max_batch_size": "chunkingMaxBatchSize",
            "indexing_memory_budget_mb": "indexingMemoryBudgetMb",
            # API Tool Output configuration
            "tool_output_mode": "toolOutputMode",
            # MCP configuration
            "mcp_enabled": "mcpEnabled",
            "mcp_default_route_auth": "mcpDefaultRouteAuth",
            "mcp_default_route_auth_method": "mcpDefaultRouteAuthMethod",
            "mcp_default_route_password": "mcpDefaultRoutePassword",
            "mcp_default_route_client_id": "mcpDefaultRouteClientId",
            "mcp_default_route_allowed_group": "mcpDefaultRouteAllowedGroup",
            # Embedding dimension tracking (internal use)
            "embedding_dimension": "embeddingDimension",
            "embedding_config_hash": "embeddingConfigHash",
            # OCR configuration
            "default_ocr_mode": "defaultOcrMode",
            "default_ocr_provider": "defaultOcrProvider",
            "default_ocr_vision_model": "defaultOcrVisionModel",
            "ocr_concurrency_limit": "ocrConcurrencyLimit",
            "ollama_embedding_timeout_seconds": "ollamaEmbeddingTimeoutSeconds",
            # User Space configuration
            "snapshot_retention_days": "snapshotRetentionDays",
            "snapshot_stale_branch_threshold": "snapshotStaleBranchThreshold",
            "userspace_preview_sandbox_flags": "userspacePreviewSandboxFlags",
            "userspace_duplicate_copy_files_default": "userspaceDuplicateCopyFilesDefault",
            "userspace_duplicate_copy_metadata_default": "userspaceDuplicateCopyMetadataDefault",
            "userspace_duplicate_copy_chats_default": "userspaceDuplicateCopyChatsDefault",
            "userspace_duplicate_copy_mounts_default": "userspaceDuplicateCopyMountsDefault",
            "userspace_mount_sync_interval_seconds": "userspaceMountSyncIntervalSeconds",
            "userspace_mount_sync_start_minute": "userspaceMountSyncStartMinute",
            "userspace_mount_sync_timezone": "userspaceMountSyncTimezone",
            "userspace_code_index_enabled": "userspaceCodeIndexEnabled",
            "userspace_code_index_debounce_seconds": "userspaceCodeIndexDebounceSeconds",
            "userspace_code_index_reconcile_interval_seconds": "userspaceCodeIndexReconcileIntervalSeconds",
            "userspace_code_index_max_attempts": "userspaceCodeIndexMaxAttempts",
            "userspace_code_index_max_concurrency": "userspaceCodeIndexMaxConcurrency",
            "userspace_exec_timeout_default_seconds": "userspaceExecTimeoutDefaultSeconds",
            "userspace_exec_timeout_max_seconds": "userspaceExecTimeoutMaxSeconds",
            "userspace_sqlite_import_max_bytes": "userspaceSqliteImportMaxBytes",
            "userspace_primitive_upload_max_bytes": "userspacePrimitiveUploadMaxBytes",
            "userspace_primitive_archive_max_entries": "userspacePrimitiveArchiveMaxEntries",
            "archive_max_total_size_bytes": "archiveMaxTotalSizeBytes",
            "archive_max_file_count": "archiveMaxFileCount",
        }

        # Build update data with only provided fields
        update_data = {}
        nullable_setting_fields = {"default_ocr_provider", "default_ocr_vision_model"}
        for snake_key, camel_key in field_mapping.items():
            if snake_key in updates and (updates[snake_key] is not None or snake_key in nullable_setting_fields):
                value = updates[snake_key]
                if snake_key == "default_theme_pack" and isinstance(value, str):
                    value = canonicalize_theme_pack_id(value) or "default"
                if snake_key == "openai_compatible_provider_name" and isinstance(value, str):
                    value = value.strip()
                    if len(value) > 80:
                        raise ValueError("openai_compatible_provider_name must be at most 80 characters")
                update_data[camel_key] = value

        # Encrypt secret fields before storage
        # These need to be reversibly encrypted so we can show them in the UI
        secret_fields = [
            "openai_api_key",
            "openai_codex_access_token",
            "openai_codex_refresh_token",
            "anthropic_api_key",
            "openrouter_api_key",
            "typesafe_api_key",
            "openrouter_management_api_key",
            "github_models_api_token",
            "github_copilot_access_token",
            "github_copilot_refresh_token",
            "github_copilot_oauth_refresh_token",
            "postgres_password",
            "lmstudio_api_key",
            "omlx_api_key",
            "openai_compatible_api_key",
        ]
        for field in secret_fields:
            if field in updates and updates[field]:
                camel_key = field_mapping[field]
                update_data[camel_key] = encrypt_secret(updates[field])

        if "openai_compatible_api_key" in updates and updates["openai_compatible_api_key"] == "":
            update_data["openaiCompatibleApiKey"] = ""

        if "openai_compatible_model_limits" in updates and updates["openai_compatible_model_limits"] is not None:
            overrides = updates["openai_compatible_model_limits"]
            update_data["openaiCompatibleModelLimits"] = Json(
                {model_id: override.model_dump(exclude_none=True) if hasattr(override, "model_dump") else override for model_id, override in overrides.items()}
            )

        # Special handling for mcp_default_route_password:
        # - Empty string clears the password (set to None)
        # - Non-empty string gets encrypted before storage
        if "mcp_default_route_password" in updates:
            pwd_value = updates["mcp_default_route_password"]
            if pwd_value == "":
                # Clear password
                update_data["mcpDefaultRoutePassword"] = None
            elif pwd_value is not None:
                # Encrypt and store
                update_data["mcpDefaultRoutePassword"] = encrypt_secret(pwd_value)

        # Special handling for mcp_default_route_client_id:
        # - Empty string clears the client_id (set to None)
        if "mcp_default_route_client_id" in updates:
            cid_value = updates["mcp_default_route_client_id"]
            if cid_value == "":
                update_data["mcpDefaultRouteClientId"] = None
            elif cid_value is not None:
                update_data["mcpDefaultRouteClientId"] = cid_value

        # Special handling for mcp_default_route_allowed_group:
        # - Empty string clears the group (set to None/empty)
        if "mcp_default_route_allowed_group" in updates:
            group_value = updates["mcp_default_route_allowed_group"]
            if group_value in {"", None}:
                update_data["mcpDefaultRouteAllowedGroup"] = None
            elif group_value is not None:
                update_data["mcpDefaultRouteAllowedGroup"] = group_value

        if "faiss_search_concurrency_mode" in updates and updates["faiss_search_concurrency_mode"] is not None:
            update_data["faissSearchConcurrencyMode"] = _to_prisma_faiss_search_concurrency_mode(
                cast(FaissSearchConcurrencyMode | str, updates["faiss_search_concurrency_mode"])
            )

        # Optional manual default chat model override:
        # - None or empty string clears override (automatic selection)
        if "default_chat_model" in updates:
            default_chat_model_value = updates["default_chat_model"]
            if default_chat_model_value is None:
                update_data["defaultChatModel"] = None
            else:
                normalized_default_chat_model = str(default_chat_model_value).strip()
                update_data["defaultChatModel"] = normalized_default_chat_model or None

        # The builder override is optional: an explicit null/empty update restores
        # the normal workspace/user/global model preference chain.
        if "userspace_build_model" in updates:
            builder_model_value = updates["userspace_build_model"]
            update_data["userspaceBuildModel"] = str(builder_model_value).strip() if builder_model_value else None

        # Empty management credentials revoke wallet-credit access immediately.
        if "openrouter_management_api_key" in updates and updates["openrouter_management_api_key"] == "":
            update_data["openrouterManagementApiKey"] = None

        # Fields that the UI may intentionally clear with an explicit null.
        if "embedding_dimensions" in updates and updates["embedding_dimensions"] is None:
            update_data["embeddingDimensions"] = None

        if "default_ocr_vision_model" in updates and updates["default_ocr_vision_model"] is None:
            update_data["defaultOcrVisionModel"] = None

        # Special handling for GitHub Copilot nullable fields.
        # These may need explicit clearing to NULL.
        if "github_copilot_token_expires_at" in updates:
            update_data["githubCopilotTokenExpiresAt"] = updates["github_copilot_token_expires_at"]
        if "openai_codex_token_expires_at" in updates:
            update_data["openaiCodexTokenExpiresAt"] = updates["openai_codex_token_expires_at"]

        if "github_copilot_enterprise_url" in updates:
            enterprise_value = updates["github_copilot_enterprise_url"]
            if enterprise_value == "":
                update_data["githubCopilotEnterpriseUrl"] = None
            else:
                update_data["githubCopilotEnterpriseUrl"] = enterprise_value

        if not update_data:
            return

        # Ensure default settings exist
        await self.get_settings()

        await db.appsettings.update(
            where={"id": "default"},
            data=update_data,  # type: ignore[arg-type]
        )

        logger.info(f"Updated settings: {list(update_data.keys())}")

    async def rotate_openai_codex_tokens_if_refresh_token_matches(
        self,
        expected_refresh_token: str,
        updates: Mapping[str, Any],
    ) -> bool:
        """Atomically persist refreshed Codex tokens if the stored refresh token is unchanged."""
        allowed_fields = {
            "openai_codex_access_token": "openaiCodexAccessToken",
            "openai_codex_refresh_token": "openaiCodexRefreshToken",
            "openai_codex_token_expires_at": "openaiCodexTokenExpiresAt",
            "openai_codex_account_id": "openaiCodexAccountId",
        }
        unexpected_fields = set(updates).difference(allowed_fields)
        if unexpected_fields:
            raise ValueError(f"Unsupported Codex token fields: {', '.join(sorted(unexpected_fields))}")
        if not updates:
            return False

        db = await self._get_db()
        async with db.tx() as tx:
            await tx.query_raw("SELECT id FROM app_settings WHERE id = 'default' FOR UPDATE")
            settings = await tx.appsettings.find_unique(where={"id": "default"})
            if settings is None:
                return False
            stored_refresh_token = decrypt_secret(getattr(settings, "openaiCodexRefreshToken", "") or "")
            if not hmac.compare_digest(stored_refresh_token, expected_refresh_token):
                return False

            update_data = AppSettingsUpdateInput()
            if "openai_codex_access_token" in updates:
                value = updates["openai_codex_access_token"]
                update_data["openaiCodexAccessToken"] = encrypt_secret(value) if value else value
            if "openai_codex_refresh_token" in updates:
                value = updates["openai_codex_refresh_token"]
                update_data["openaiCodexRefreshToken"] = encrypt_secret(value) if value else value
            if "openai_codex_token_expires_at" in updates:
                update_data["openaiCodexTokenExpiresAt"] = updates["openai_codex_token_expires_at"]
            if "openai_codex_account_id" in updates:
                update_data["openaiCodexAccountId"] = updates["openai_codex_account_id"]
            await tx.appsettings.update(where={"id": "default"}, data=update_data)
        return True

    async def update_embedding_tracking(self, dimension: int, config_hash: str) -> AppSettings:
        """
        Update embedding dimension and config hash after successful indexing.
        Called by filesystem_service after first batch of embeddings is inserted.
        """
        db = await self._get_db()
        await self.get_settings()  # Ensure exists

        await db.appsettings.update(
            where={"id": "default"},
            data=cast(
                Any,
                {
                    "embeddingDimension": dimension,
                    "embeddingConfigHash": config_hash,
                },
            ),
        )  # type: ignore[arg-type]
        invalidate_settings_cache()
        logger.info("Updated embedding tracking: dimension=%s", dimension)
        return await self.get_settings()

    async def clear_embedding_tracking(self) -> AppSettings:
        """
        Clear embedding tracking when all filesystem indexes are deleted.
        This allows a fresh start with a new embedding provider.
        """
        db = await self._get_db()
        await self.get_settings()  # Ensure exists

        await db.appsettings.update(
            where={"id": "default"},
            data=cast(
                Any,
                {
                    "embeddingDimension": None,
                    "embeddingConfigHash": None,
                },
            ),
        )  # type: ignore[arg-type]
        invalidate_settings_cache()
        logger.info("Cleared embedding tracking")
        return await self.get_settings()

    # -------------------------------------------------------------------------
    # Tool Configuration Operations
    # -------------------------------------------------------------------------

    async def create_tool_config(self, config: ToolConfig) -> ToolConfig:
        """Create a new tool configuration."""
        db = await self._get_db()

        # Encrypt password fields in connection_config
        connection_config = config.connection_config
        if config.tool_type == ToolType.HTTP_API:
            connection_config = sanitize_persisted_http_api_connection_config(connection_config)
            connection_config = encrypt_http_api_nested_secrets(connection_config)
        encrypted_config = encrypt_json_passwords(connection_config, CONNECTION_CONFIG_PASSWORD_FIELDS)

        create_data: dict[str, Any] = {
            "name": config.name,
            "toolType": _to_prisma_tool_type(config.tool_type),
            "enabled": config.enabled,
            "description": config.description,
            "connectionConfig": Json(encrypted_config),
            "maxResults": config.max_results,
            "timeoutMaxSeconds": config.timeout_max_seconds,
            "allowWrite": config.allow_write,
        }
        if config.group_id:
            create_data["groupId"] = config.group_id

        indexed_source = schema_or_pdm_index_source(config.tool_type)
        needs_tx = config.tool_type == ToolType.FILESYSTEM_INDEXER or indexed_source is not None
        async with db.tx() if needs_tx else nullcontext(db) as writer:
            if config.tool_type == ToolType.FILESYSTEM_INDEXER:
                names = {connection_config.get("index_name") or "", safe_tool_name(config.name)}
                await ownership.lock_index_names(writer, *names)
                await self._reserve_folder_names(writer, names)
            elif indexed_source is not None:
                prefix, _source = indexed_source
                safe_name = safe_tool_name(config.name)
                if not safe_name:
                    raise ownership.IndexOwnershipError("Reserved or empty index name.")
                derived_name = f"{prefix}_{safe_name}"
                await ownership.lock_index_names(writer, derived_name)
                await ownership.reserve_index_name(writer, derived_name)
            prisma_config = await writer.toolconfig.create(data=cast(Any, create_data), include={"group": True})

        logger.info(f"Created tool config: {config.name} ({config.tool_type.value})")
        return self._prisma_tool_config_to_model(prisma_config)

    @staticmethod
    async def _reserve_folder_names(tx: Any, names: set[str]) -> None:
        backend = get_faiss_backend()
        for name in sorted(names):
            await ownership.reserve_index_name(tx, name)
            if backend._get_index_path(name).exists() or backend._artifact_root(name).exists():
                raise ownership.IndexOwnershipError("An index already owns the destination files.")

    @asynccontextmanager
    async def filesystem_write(self, tool: ToolConfig, *destinations: str) -> AsyncIterator[Any]:
        """Fence the observed tool and every alias before touching storage or grants."""
        tool_id = tool.id
        if not tool_id:
            raise ownership.IndexOwnershipError("The filesystem tool no longer exists.")
        db = await self._get_db()
        physical = tool.connection_config.get("index_name") or ""
        original = {physical, safe_tool_name(tool.name)}
        async with db.tx(timeout=timedelta(seconds=60)) as tx:
            await ownership.lock_index_names(tx, *original, *destinations)
            await ownership.check_index_owner(tx, physical, "filesystem", owner_id=tool_id, require_idle=True)
            current = await tx.toolconfig.find_unique(where={"id": tool_id})
            current_cfg: dict[str, Any] = current.connectionConfig if current and isinstance(current.connectionConfig, dict) else {}
            if (
                not current
                or current.name != tool.name
                or current_cfg.get("index_name") != physical
                or current_cfg.get(FILESYSTEM_ANALYSIS_DRAFT) != tool.connection_config.get(FILESYSTEM_ANALYSIS_DRAFT)
            ):
                raise ownership.IndexOwnershipError("The filesystem tool has changed. Reopen it before retrying.")
            await self._reserve_folder_names(tx, set(destinations) - original)
            yield tx

    async def save_filesystem_tool(self, tool: ToolConfig, updates: dict[str, Any]) -> ToolConfig:
        """Commit a folder identity change together with its inventory and grants."""
        if not tool.id:
            raise ownership.IndexOwnershipError("The filesystem tool no longer exists.")
        old_name = tool.connection_config["index_name"]
        display = safe_tool_name(updates.get("name") or tool.name)
        incoming = updates.get("connection_config") or {}
        new_name = safe_tool_name(incoming.get("index_name") or (display if updates.get("name") != tool.name and updates.get("name") else old_name))
        incoming["index_name"] = new_name
        updates["connection_config"] = incoming
        backend = get_faiss_backend()
        moving = False
        try:
            async with self.filesystem_write(tool, display, new_name) as tx:
                if new_name != old_name:
                    if tool.connection_config.get(FILESYSTEM_ANALYSIS_DRAFT):
                        await ownership.retire_index_grants(tx, old_name)
                    else:
                        await ownership.move_index_grants(tx, old_name, new_name)
                        await tx.execute_raw("UPDATE filesystem_embeddings SET index_name = $2 WHERE index_name = $1", old_name, new_name)
                        await tx.execute_raw("UPDATE filesystem_file_metadata SET index_name = $2 WHERE index_name = $1", old_name, new_name)
                saved = await self.update_tool_config(tool.id, updates, tx=tx)
                if not saved:
                    raise ownership.IndexOwnershipError("The filesystem tool no longer exists.")
                if new_name != old_name and not tool.connection_config.get(FILESYSTEM_ANALYSIS_DRAFT):
                    if backend._get_index_path(old_name).exists() or backend._artifact_root(old_name).exists():
                        moving = True
                        if not await backend.rename_index(old_name, new_name):
                            raise ownership.IndexOwnershipError("Could not move the existing filesystem index.")
            return saved
        except BaseException:
            # A cancelled move still finishes on disk before it raises. The fence
            # proved the destination vacant, so any files there are this tool's.
            if moving and (backend._get_index_path(new_name).exists() or backend._artifact_root(new_name).exists()):
                if not await backend.rename_index(new_name, old_name):
                    logger.error("Could not restore the files of filesystem index %s after a failed rename", old_name)
            raise

    async def get_tool_config(self, config_id: str, *, tx: Any | None = None) -> Optional[ToolConfig]:
        """Get a tool configuration by ID."""
        db = tx if tx is not None else await self._get_db()

        prisma_config = await db.toolconfig.find_unique(where={"id": config_id}, include={"group": True})
        if prisma_config is None:
            return None

        return self._prisma_tool_config_to_model(prisma_config)

    async def get_tool_access_policy(self, tool_id: str) -> ToolAccessPolicyResponse:
        """Return the admin-facing ACL policy for one tool."""
        db = await self._get_db()
        tool = await db.toolconfig.find_unique(where={"id": tool_id})
        if tool is None:
            raise HTTPException(status_code=404, detail="Tool configuration not found")

        policy = await cast(Any, db).toolaccesspolicy.find_unique(where={"toolConfigId": tool_id})
        user_rows, group_rows = await self._fetch_access_principal_rows(db, _TOOL_ACCESS_TABLES, tool_id)
        return ToolAccessPolicyResponse(
            tool_id=tool_id,
            **_access_default_fields(policy, allow_write=_tool_default_allow_write(tool)),
            users=[ToolAccessEntry(**_user_entry_fields(row)) for row in user_rows],
            groups=[ToolAccessEntry(**_group_entry_fields(row)) for row in group_rows],
        )

    async def get_index_access_policy(self, index_name: str) -> IndexAccessPolicyResponse:
        """Return the admin-facing ACL policy for one document index."""
        db = await self._get_db()
        index = await self._find_index_for_access(db, index_name)
        policy = await cast(Any, db).indexaccesspolicy.find_unique(where={"indexMetadataId": index.id})
        user_rows, group_rows = await self._fetch_access_principal_rows(db, _INDEX_ACCESS_TABLES, index.id)
        return IndexAccessPolicyResponse(
            index_id=index.id,
            index_name=index_name,
            **_index_access_default_fields(policy),
            users=[IndexAccessEntry(**_user_entry_fields(row)) for row in user_rows],
            groups=[IndexAccessEntry(**_group_entry_fields(row)) for row in group_rows],
        )

    async def _fetch_access_principal_rows(self, db: Any, tables: _AccessTables, owner_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        user_rows: list[dict[str, Any]] = await db.query_raw(
            f"""
            SELECT
                access."user_id" AS principal_id,
                access."chat_access"::text AS chat_access,
                access."workspace_access"::text AS workspace_access,
                access."mcp_access"::text AS mcp_access,
                users."display_name" AS display_name,
                users."username" AS username
            FROM "{tables.user_table}" access
            JOIN "{tables.policy_table}" policy ON policy."id" = access."policy_id"
            LEFT JOIN "users" users ON users."id" = access."user_id"
            WHERE policy."{tables.owner_column}" = $1::text
            ORDER BY COALESCE(users."display_name", users."username", ''), access."user_id"
            """,
            owner_id,
        )
        group_rows: list[dict[str, Any]] = await db.query_raw(
            f"""
            SELECT
                access."auth_group_id" AS principal_id,
                access."chat_access"::text AS chat_access,
                access."workspace_access"::text AS workspace_access,
                access."mcp_access"::text AS mcp_access,
                groups."display_name" AS display_name,
                groups."provider"::text AS provider,
                COUNT(membership."id")::int AS active_member_count
            FROM "{tables.group_table}" access
            JOIN "{tables.policy_table}" policy ON policy."id" = access."policy_id"
            LEFT JOIN "auth_groups" groups ON groups."id" = access."auth_group_id"
            LEFT JOIN "auth_group_memberships" membership
                ON membership."group_id" = access."auth_group_id"
               AND (membership."expires_at" IS NULL OR membership."expires_at" > CURRENT_TIMESTAMP)
            WHERE policy."{tables.owner_column}" = $1::text
            GROUP BY access."auth_group_id", access."chat_access", access."workspace_access", access."mcp_access", groups."display_name", groups."provider"
            ORDER BY COALESCE(groups."display_name", ''), access."auth_group_id"
            """,
            owner_id,
        )
        return user_rows, group_rows

    @staticmethod
    def _validate_access_entries(entries: Sequence[ToolAccessEntryUpdate | IndexAccessEntryUpdate], *, label: str) -> None:
        seen: set[str] = set()
        duplicates: list[str] = []
        null_entries: list[str] = []
        for entry in entries:
            if entry.principal_id in seen and entry.principal_id not in duplicates:
                duplicates.append(entry.principal_id)
            seen.add(entry.principal_id)
            if not _has_access_surface(entry):
                null_entries.append(entry.principal_id)
        if duplicates:
            raise HTTPException(status_code=400, detail=f"Duplicate {label} principals: {', '.join(sorted(duplicates))}")
        if null_entries:
            raise HTTPException(
                status_code=400,
                detail=f"{label.capitalize()} entries must define at least one surface: {', '.join(sorted(null_entries))}",
            )

    def _prepare_access_entries(
        self,
        request: ToolAccessPolicyUpdateRequest | IndexAccessPolicyUpdateRequest,
        *,
        supports_write: bool,
    ) -> tuple[list[Any], list[Any]]:
        self._validate_access_entries(request.users, label="user")
        self._validate_access_entries(request.groups, label="group")
        users = [_cap_entry_levels(entry, supports_write=supports_write) for entry in request.users]
        groups = [_cap_entry_levels(entry, supports_write=supports_write) for entry in request.groups]
        return users, groups

    async def _load_access_principals(self, db: Any, users: list[Any], groups: list[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        user_ids = list(dict.fromkeys(entry.principal_id for entry in users if entry.principal_id))
        group_ids = list(dict.fromkeys(entry.principal_id for entry in groups if entry.principal_id))
        existing_users = await db.user.find_many(where={"id": {"in": user_ids}}) if user_ids else []
        existing_groups = await db.authgroup.find_many(where={"id": {"in": group_ids}}) if group_ids else []
        users_by_id = {str(getattr(user, "id", "")): user for user in existing_users}
        groups_by_id = {str(getattr(group, "id", "")): group for group in existing_groups}
        missing_users = sorted(user_id for user_id in user_ids if user_id not in users_by_id)
        missing_groups = sorted(group_id for group_id in group_ids if group_id not in groups_by_id)
        if missing_users or missing_groups:
            missing_parts: list[str] = []
            if missing_users:
                missing_parts.append(f"users: {', '.join(missing_users)}")
            if missing_groups:
                missing_parts.append(f"groups: {', '.join(missing_groups)}")
            raise HTTPException(status_code=400, detail=f"Unknown tool access principals: {'; '.join(missing_parts)}")
        return users_by_id, groups_by_id

    async def _write_access_policy(
        self,
        db: Any,
        tables: _AccessTables,
        *,
        owner_id: str,
        defaults: dict[str, ToolAccessLevel],
        update_defaults: dict[str, ToolAccessLevel],
        users: list[Any],
        groups: list[Any],
        label: str,
        preserve_mcp_access: bool = False,
    ) -> tuple[list[Any], list[Any]]:
        """Replace one resource's policy defaults and principal rows in a single transaction.

        Returns the principal rows as written, including MCP rules carried forward when requested.
        """
        prisma_defaults = {_PRISMA_DEFAULT_FIELDS[field]: level for field, level in defaults.items()}
        prisma_updates = {_PRISMA_DEFAULT_FIELDS[field]: level for field, level in update_defaults.items()}
        try:
            async with db.tx() as tx:
                tx_any = cast(Any, tx)
                policy = await getattr(tx_any, tables.policy_delegate).upsert(
                    where={tables.owner_field: owner_id},
                    data=cast(
                        Any,
                        {
                            "create": {tables.owner_relation: {"connect": {"id": owner_id}}, **prisma_defaults},
                            "update": prisma_updates,
                        },
                    ),
                )
                user_delegate = getattr(tx_any, tables.user_delegate)
                group_delegate = getattr(tx_any, tables.group_delegate)
                if preserve_mcp_access:
                    users, groups = await _carry_forward_mcp_access(user_delegate, group_delegate, policy.id, users, groups)
                await user_delegate.delete_many(where={"policyId": policy.id})
                if users:
                    await user_delegate.create_many(data=cast(Any, [_access_row(policy.id, "userId", entry) for entry in users]))
                await group_delegate.delete_many(where={"policyId": policy.id})
                if groups:
                    await group_delegate.create_many(data=cast(Any, [_access_row(policy.id, "authGroupId", entry) for entry in groups]))
        except Exception as exc:
            if _is_unique_violation(exc):
                raise HTTPException(status_code=409, detail=f"{label} access policy changed concurrently; retry the update") from exc
            raise
        return users, groups

    async def replace_tool_access_policy(
        self,
        tool_id: str,
        request: ToolAccessPolicyUpdateRequest,
    ) -> ToolAccessPolicyResponse:
        """Replace all explicit ACL rows and fallback defaults for one tool."""
        db = await self._get_db()
        tool = await db.toolconfig.find_unique(where={"id": tool_id})
        if tool is None:
            raise HTTPException(status_code=404, detail="Tool configuration not found")

        supports_write = tool_type_supports_write(getattr(tool, "toolType", None))
        users, groups = self._prepare_access_entries(request, supports_write=supports_write)
        await self._load_access_principals(db, users, groups)
        existing_policy = await cast(Any, db).toolaccesspolicy.find_unique(where={"toolConfigId": tool_id})
        existing_mcp = getattr(existing_policy, "defaultMcpAccess", None)
        allow_write = _tool_default_allow_write(tool)
        defaults = _normalized_defaults(request, allow_write=allow_write, existing_mcp_access=existing_mcp)
        update_defaults = _update_defaults(request, defaults)
        written_users, written_groups = await self._write_access_policy(
            db,
            _TOOL_ACCESS_TABLES,
            owner_id=tool_id,
            defaults=defaults,
            update_defaults=update_defaults,
            users=users,
            groups=groups,
            label="Tool",
            preserve_mcp_access=_preserves_mcp_access(request),
        )
        users_by_id, groups_by_id = await self._load_access_principals(db, written_users, written_groups)
        return ToolAccessPolicyResponse(
            tool_id=tool_id,
            **defaults,
            users=[ToolAccessEntry(**_written_user_fields(entry, users_by_id.get(entry.principal_id))) for entry in written_users],
            groups=[ToolAccessEntry(**_written_group_fields(entry, groups_by_id.get(entry.principal_id))) for entry in written_groups],
        )

    async def replace_index_access_policy(
        self,
        index_name: str,
        request: IndexAccessPolicyUpdateRequest,
    ) -> IndexAccessPolicyResponse:
        """Replace all explicit ACL rows and fallback defaults for one document index."""
        db = await self._get_db()
        index = await self._find_index_for_access(db, index_name)
        users, groups = self._prepare_access_entries(request, supports_write=False)
        users_by_id, groups_by_id = await self._load_access_principals(db, users, groups)
        defaults = _normalized_defaults(request, allow_write=False, existing_mcp_access=None)
        await self._write_access_policy(
            db,
            _INDEX_ACCESS_TABLES,
            owner_id=index.id,
            defaults=defaults,
            update_defaults=defaults,
            users=users,
            groups=groups,
            label="Index",
        )
        return IndexAccessPolicyResponse(
            index_id=index.id,
            index_name=index_name,
            **cast(dict[str, IndexAccessLevel], defaults),
            users=[IndexAccessEntry(**_written_user_fields(entry, users_by_id.get(entry.principal_id))) for entry in users],
            groups=[IndexAccessEntry(**_written_group_fields(entry, groups_by_id.get(entry.principal_id))) for entry in groups],
        )

    async def _find_index_for_access(self, db: Any, index_name: str) -> Any:
        index = await db.indexmetadata.find_unique(where={"name": index_name})
        if index is None:
            raise HTTPException(status_code=404, detail="Index not found")
        return index

    async def get_tool_access_summaries(self, tool_ids: list[str]) -> dict[str, AccessSummaryMode]:
        """Summarize the ACL of many tools with one query."""
        return await self._access_summaries(_TOOL_ACCESS_TABLES, tool_ids)

    async def get_index_access_summaries(self, index_names: list[str]) -> dict[str, AccessSummaryMode]:
        """Summarize the ACL of many document indexes with one query."""
        return await self._access_summaries(_INDEX_ACCESS_TABLES, index_names)

    async def _access_summaries(self, tables: _AccessTables, resource_keys: list[str]) -> dict[str, AccessSummaryMode]:
        if not resource_keys:
            return {}
        try:
            db = await self._get_db()
            rows: list[dict[str, Any]] = await db.query_raw(
                f"""
                SELECT
                    resource."{tables.resource_key}" AS resource_key,
                    policy."default_chat_access"::text AS default_chat_access,
                    policy."default_workspace_access"::text AS default_workspace_access,
                    policy."default_mcp_access"::text AS default_mcp_access,
                    (
                        EXISTS (SELECT 1 FROM "{tables.user_table}" user_access WHERE user_access."policy_id" = policy."id")
                        OR EXISTS (SELECT 1 FROM "{tables.group_table}" group_access WHERE group_access."policy_id" = policy."id")
                    ) AS has_explicit_rules
                FROM "{tables.resource_table}" resource
                LEFT JOIN "{tables.policy_table}" policy ON policy."{tables.owner_column}" = resource."id"
                WHERE resource."{tables.resource_key}" = ANY($1::text[])
                """,
                resource_keys,
            )
        except RuntimeError:
            return {}
        return {
            str(row["resource_key"]): summarize_access_policy(
                default_chat_access=row.get("default_chat_access"),
                default_workspace_access=row.get("default_workspace_access"),
                default_mcp_access=row.get("default_mcp_access"),
                has_explicit_rules=bool(row.get("has_explicit_rules")),
            )
            for row in rows
        }

    async def preview_tool_access_policy(self, tool_id: str, request: AccessPolicyPreviewRequest) -> AccessPolicyPreviewResponse:
        """Evaluate an unsaved tool ACL draft for one subject."""
        db = await self._get_db()
        tool = await db.toolconfig.find_unique(where={"id": tool_id})
        if tool is None:
            raise HTTPException(status_code=404, detail="Tool configuration not found")
        return await self._preview_access_policy(
            db,
            request,
            supports_write=tool_type_supports_write(getattr(tool, "toolType", None)),
            tool_allow_write=bool(getattr(tool, "allowWrite", False)),
        )

    async def preview_index_access_policy(self, index_name: str, request: AccessPolicyPreviewRequest) -> AccessPolicyPreviewResponse:
        """Evaluate an unsaved document index ACL draft for one subject."""
        db = await self._get_db()
        await self._find_index_for_access(db, index_name)
        return await self._preview_access_policy(db, request, supports_write=False, tool_allow_write=False)

    async def _preview_access_policy(
        self,
        db: Any,
        request: AccessPolicyPreviewRequest,
        *,
        supports_write: bool,
        tool_allow_write: bool,
    ) -> AccessPolicyPreviewResponse:
        draft = request.policy
        defaults = _normalized_defaults(draft, allow_write=supports_write and tool_allow_write, existing_mcp_access=None)
        draft_users = [_cap_entry_levels(entry, supports_write=supports_write) for entry in draft.users if _has_access_surface(entry)]
        draft_groups = [_cap_entry_levels(entry, supports_write=supports_write) for entry in draft.groups if _has_access_surface(entry)]

        subject = AccessSubject.shared_credential()
        is_admin = False
        subject_user: Any | None = None
        memberships: dict[str, dict[str, Any]] = {}
        if request.subject_kind == "user":
            subject_user = await db.user.find_unique(where={"id": request.user_id})
            if subject_user is None:
                raise HTTPException(status_code=404, detail="User not found")
            is_admin = _enum_text(getattr(subject_user, "role", None)) == "admin"
            if not is_admin:
                await refresh_ldap_user_groups_if_expired(subject_user.id)
            subject = AccessSubject.authenticated_user(subject_user.id, is_admin)
            memberships = await self._fetch_user_memberships(db, subject_user.id)

        surface_results: dict[str, AccessPolicyPreviewSurfaceResult] = {}
        for surface in _ACCESS_SURFACES:
            matching_rules = _matching_preview_rules(
                surface,
                subject_user=subject_user,
                draft_users=draft_users,
                draft_groups=draft_groups,
                memberships=memberships,
            )
            evaluation = evaluate_surface_access(
                surface=surface,
                default_level=defaults[f"default_{surface}_access"],
                supports_write=supports_write,
                subject=subject,
                matching_rules=matching_rules,
            )
            write_disabled = supports_write and not tool_allow_write and evaluation.effective_level == "read_write"
            surface_results[surface] = AccessPolicyPreviewSurfaceResult(
                effective_level=evaluation.effective_level,
                # Preview subjects are users or the shared credential, so the evaluator never returns service_baseline here.
                source=cast(Literal["admin", "shared_credential_default", "not_applicable", "explicit_deny", "explicit_grant", "default"], evaluation.source),
                default_level=evaluation.default_level,
                write_disabled_on_tool=write_disabled,
                winning_rules=[AccessPolicyPreviewRuleMatch(**asdict(rule)) for rule in evaluation.winning_rules],
                overridden_rules=[AccessPolicyPreviewRuleMatch(**asdict(rule)) for rule in evaluation.overridden_rules],
            )
        return AccessPolicyPreviewResponse(
            subject_kind=request.subject_kind,
            user_id=request.user_id,
            is_admin=is_admin,
            supports_write=supports_write,
            chat=surface_results["chat"],
            workspace=surface_results["workspace"],
            mcp=surface_results["mcp"],
        )

    async def _fetch_user_memberships(self, db: Any, user_id: str) -> dict[str, dict[str, Any]]:
        rows: list[dict[str, Any]] = await db.query_raw(
            """
            SELECT
                membership."group_id" AS group_id,
                auth_group."display_name" AS display_name,
                auth_group."provider"::text AS provider,
                (membership."expires_at" IS NULL OR membership."expires_at" > CURRENT_TIMESTAMP) AS is_active
            FROM "auth_group_memberships" membership
            JOIN "auth_groups" auth_group ON auth_group."id" = membership."group_id"
            WHERE membership."user_id" = $1::text
            """,
            user_id,
        )
        return {str(row["group_id"]): row for row in rows}

    async def list_tool_configs(self, enabled_only: bool = False) -> list[ToolConfig]:
        """List all tool configurations."""
        db = await self._get_db()

        where = {"enabled": True} if enabled_only else {}
        prisma_configs = await db.toolconfig.find_many(
            where=where,  # type: ignore[arg-type]
            order=[{"sortOrder": "asc"}, {"createdAt": "asc"}],
            include={"group": True},
        )

        configs = [self._prisma_tool_config_to_model(c) for c in prisma_configs]

        # Native search can serve text without a root-level FAISS artifact.
        for config in configs:
            if config.tool_type != ToolType.FILESYSTEM_INDEXER:
                continue
            connection = config.connection_config
            index_name = connection.get("index_name")
            if connection.get("vector_store_type") != "faiss" or not index_name or connection.get(FILESYSTEM_ANALYSIS_DRAFT):
                continue
            if config.id and await SearchStore(db).active(SearchScope("filesystem", config.id)):
                continue
            if config.id and connection.get(FILESYSTEM_ANALYSIS_DRAFT) is False and not connection.get("last_indexed_at"):
                # Saving the draft and starting its first job are separate requests.
                job = await db.filesystemindexjob.find_first(where={"toolConfigId": config.id}, order={"createdAt": "desc"})
                if job is None or job.status in ("pending", "indexing"):
                    continue
            try:
                path = await asyncio.to_thread(get_faiss_backend()._serving_index_path, index_name)
                if await asyncio.to_thread((path / "index.faiss").is_file):
                    continue
            except RuntimeError:
                logger.warning("Invalid FAISS serving manifest for %s", index_name)
            config.disabled_reason = "No usable FAISS index was found."
            if config.enabled and config.id:
                logger.warning("Auto-disabling filesystem index %s: %s", config.name, config.disabled_reason)
                await db.toolconfig.update(where={"id": config.id}, data={"enabled": False})
                config.enabled = False

        if enabled_only:
            return [c for c in configs if c.enabled]

        return configs

    async def update_tool_config(self, config_id: str, updates: dict[str, Any], *, tx: Any | None = None) -> Optional[ToolConfig]:
        """Update a tool configuration."""
        db = tx if tx is not None else await self._get_db()

        # Map snake_case to camelCase
        field_mapping = {
            "name": "name",
            "enabled": "enabled",
            "description": "description",
            "connection_config": "connectionConfig",
            "max_results": "maxResults",
            "timeout_max_seconds": "timeoutMaxSeconds",
            "allow_write": "allowWrite",
            "sort_order": "sortOrder",
            "last_test_at": "lastTestAt",
            "last_test_result": "lastTestResult",
            "last_test_error": "lastTestError",
        }

        update_data = {}
        for snake_key, camel_key in field_mapping.items():
            if snake_key in updates and updates[snake_key] is not None:
                value = updates[snake_key]
                if snake_key == "connection_config":
                    # Preserve non-password fields from existing config
                    # This ensures metadata like last_schema_indexed_at is not lost
                    existing_config = await db.toolconfig.find_unique(where={"id": config_id})
                    if existing_config and existing_config.connectionConfig:
                        merged_config = dict(existing_config.connectionConfig)
                        # Update only the fields provided in the request
                        if getattr(existing_config, "toolType", None) == ToolType.HTTP_API.value:
                            merged_config = merge_http_api_secret_updates(merged_config, value)
                            for field in ("token_request_fields", "request_body_fields"):
                                incoming_rows = value.get(field)
                                stored_rows = merged_config.get(field)
                                if not isinstance(incoming_rows, list) or not isinstance(stored_rows, list):
                                    continue
                                incoming_by_name = {str(row.get("name", "")): row for row in incoming_rows if isinstance(row, dict)}
                                for row in stored_rows:
                                    incoming = incoming_by_name.get(str(row.get("name", "")))
                                    if isinstance(incoming, dict) and "secret" in incoming:
                                        row["secret"] = incoming["secret"]
                        else:
                            merged_config.update(value)
                        value = merged_config
                    if getattr(existing_config, "toolType", None) == ToolType.HTTP_API.value:
                        value = sanitize_persisted_http_api_connection_config(value)
                        value = encrypt_http_api_nested_secrets(value)

                    # Encrypt password fields
                    value = encrypt_json_passwords(value, CONNECTION_CONFIG_PASSWORD_FIELDS)
                    value = Json(value)
                update_data[camel_key] = value

        # Handle group_id: empty string means ungroup, non-empty means set
        if "group_id" in updates:
            gid = updates["group_id"]
            update_data["groupId"] = None if gid in (None, "") else gid

        if not update_data:
            return await self.get_tool_config(config_id, tx=tx)

        try:
            await db.toolconfig.update(
                where={"id": config_id},
                data=update_data,  # type: ignore[arg-type]
            )
            if updates.get("enabled") is True:
                # A pairing draft becomes durable when its tool is first saved.
                # Keep this marker independent from later enable/disable toggles.
                await db.execute_raw(
                    "UPDATE remote_pairings SET is_draft = false, updated_at = CURRENT_TIMESTAMP WHERE tool_id = $1 AND is_draft = true",
                    config_id,
                )
            logger.info(f"Updated tool config {config_id}: {list(update_data.keys())}")
            return await self.get_tool_config(config_id, tx=tx)
        except Exception as e:
            logger.error(f"Failed to update tool config {config_id}: {e}")
            return None

    async def reorder_tool_configs(self, tool_ids: list[str]) -> None:
        """Assign sort_order to each tool in the given order (0, 100, 200, ...)."""
        db = await self._get_db()

        if not tool_ids:
            return

        if len(set(tool_ids)) != len(tool_ids):
            raise ValueError("Tool IDs must be unique")

        existing = await db.toolconfig.find_many(where={"id": {"in": tool_ids}})
        existing_ids = {tool.id for tool in existing}
        missing_ids = [tool_id for tool_id in tool_ids if tool_id not in existing_ids]
        if missing_ids:
            raise ValueError(f"Unknown tool IDs: {', '.join(missing_ids)}")

        updates_json = json.dumps([{"id": tool_id, "sort_order": idx * 100} for idx, tool_id in enumerate(tool_ids)]).replace("'", "''")

        await db.execute_raw(f"""
            UPDATE tool_configs AS t
            SET sort_order = v.sort_order
            FROM jsonb_to_recordset('{updates_json}'::jsonb) AS v(id text, sort_order int)
            WHERE t.id = v.id
            """)

    async def delete_tool_config(self, config_id: str, *, tx: Any | None = None) -> bool:
        """Delete a tool configuration."""
        db = tx if tx is not None else await self._get_db()

        try:
            pairing_rows = await db.query_raw(
                "UPDATE remote_pairings SET status = 'revoked', updated_at = CURRENT_TIMESTAMP WHERE tool_id = $1 AND status <> 'revoked' RETURNING id",
                config_id,
            )
            if pairing_rows:
                from ragtime.remote_client.relay import relay_manager

                for pairing in pairing_rows:
                    await relay_manager.revoke(str(pairing["id"]))
            await db.toolconfig.delete(where={"id": config_id})
            logger.info(f"Deleted tool config {config_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete tool config {config_id}: {e}")
            return False

    async def rename_tool_config(self, config_id: str, new_name: str) -> tuple[Optional[ToolConfig], dict[str, int]]:
        """
        Rename a tool configuration and update all associated index names.

        This method ensures consistency across:
        - tool_configs.name
        - schema_embeddings.index_name (for postgres/mssql tools)
        - pdm_embeddings.index_name (for solidworks_pdm tools)
        - pdm_document_metadata.index_name (for solidworks_pdm tools)
        - pdm_document_state.index_name (for solidworks_pdm tools)
        - filesystem_embeddings.index_name (for filesystem_indexer tools)
        - filesystem_file_metadata.index_name (for filesystem_indexer tools)
        - schema_index_jobs.index_name (for postgres/mssql tools)
        - pdm_index_jobs.index_name (for solidworks_pdm tools)
        - connection_config.index_name (for filesystem_indexer tools)

        Args:
            config_id: The tool configuration ID to rename
            new_name: The new display name for the tool

        Returns:
            Tuple of (updated ToolConfig or None, dict of update counts)
        """
        db = await self._get_db()
        update_counts: dict[str, int] = {
            "schema_embeddings": 0,
            "schema_index_jobs": 0,
            "pdm_embeddings": 0,
            "pdm_document_metadata": 0,
            "pdm_document_state": 0,
            "pdm_index_jobs": 0,
            "filesystem_embeddings": 0,
            "filesystem_file_metadata": 0,
        }

        # Get current tool config
        tool = await self.get_tool_config(config_id)
        if not tool:
            logger.warning(f"Cannot rename tool: config {config_id} not found")
            return None, update_counts

        old_safe_name = safe_tool_name(tool.name)
        new_safe_name = safe_tool_name(new_name)

        if tool.tool_type == ToolType.FILESYSTEM_INDEXER:
            return await self.save_filesystem_tool(tool, {"name": new_name}), update_counts

        indexed_source = schema_or_pdm_index_source(tool.tool_type)
        if indexed_source is not None and (not old_safe_name or not new_safe_name):
            raise ownership.IndexOwnershipError("Reserved or empty index name.")

        # If safe names are the same, just update the display name
        if old_safe_name == new_safe_name:
            updated = await self.update_tool_config(config_id, {"name": new_name})
            return updated, update_counts

        try:
            if indexed_source is not None:
                prefix, source = indexed_source
                old_index_name = f"{prefix}_{old_safe_name}"
                new_index_name = f"{prefix}_{new_safe_name}"
                id_index_name = f"{prefix}_{config_id}"

                async with db.tx(timeout=timedelta(seconds=60)) as tx:
                    await ownership.lock_index_names(tx, old_index_name, new_index_name, id_index_name)
                    await ownership.check_index_owner(tx, old_index_name, source, owner_id=config_id, require_idle=True)
                    current = await tx.toolconfig.find_unique(where={"id": config_id})
                    if not current or safe_tool_name(current.name) != old_safe_name:
                        raise ownership.IndexOwnershipError("The tool changed before rename.")
                    await ownership.reserve_index_name(tx, new_index_name)

                    if source == "schema":
                        result = await tx.execute_raw(
                            "UPDATE schema_embeddings SET index_name = $1 WHERE index_name = $2",
                            new_index_name,
                            old_index_name,
                        )
                        update_counts["schema_embeddings"] = result if isinstance(result, int) else 0

                        result = await tx.execute_raw(
                            "UPDATE schema_index_jobs SET index_name = $1 WHERE tool_config_id = $2",
                            new_index_name,
                            config_id,
                        )
                        update_counts["schema_index_jobs"] = result if isinstance(result, int) else 0
                    else:
                        result = await tx.execute_raw(
                            "UPDATE pdm_embeddings SET index_name = $1 WHERE index_name = $2",
                            new_index_name,
                            old_index_name,
                        )
                        update_counts["pdm_embeddings"] = result if isinstance(result, int) else 0

                        result = await tx.execute_raw(
                            "UPDATE pdm_document_metadata SET index_name = $1 WHERE index_name = $2",
                            new_index_name,
                            old_index_name,
                        )
                        update_counts["pdm_document_metadata"] = result if isinstance(result, int) else 0

                        result = await tx.execute_raw(
                            "UPDATE pdm_document_state SET index_name = $1 WHERE index_name = $2",
                            new_index_name,
                            old_index_name,
                        )
                        update_counts["pdm_document_state"] = result if isinstance(result, int) else 0

                        result = await tx.execute_raw(
                            "UPDATE pdm_index_jobs SET index_name = $1 WHERE tool_config_id = $2",
                            new_index_name,
                            config_id,
                        )
                        update_counts["pdm_index_jobs"] = result if isinstance(result, int) else 0

                    await ownership.move_index_grants(tx, old_index_name, new_index_name)
                    prisma_updated = await tx.toolconfig.update(
                        where={"id": config_id},
                        data={"name": new_name},
                        include={"group": True},
                    )
                    updated = self._prisma_tool_config_to_model(prisma_updated) if prisma_updated else None
            else:
                # Update the tool name
                updated = await self.update_tool_config(config_id, {"name": new_name})

            total_updates = sum(update_counts.values())
            if total_updates > 0:
                logger.info(f"Renamed tool '{tool.name}' to '{new_name}' (safe: '{old_safe_name}' -> '{new_safe_name}'): {update_counts}")
            else:
                logger.info(f"Renamed tool '{tool.name}' to '{new_name}' (no embeddings)")

            return updated, update_counts

        except ownership.IndexOwnershipError:
            raise
        except Exception as e:
            logger.error(f"Failed to rename tool config {config_id}: {e}")
            return None, update_counts

    async def update_tool_test_result(self, config_id: str, success: bool, error: Optional[str] = None) -> None:
        """Update the test result for a tool configuration."""
        db = await self._get_db()

        try:
            await db.toolconfig.update(
                where={"id": config_id},
                data={
                    "lastTestAt": utc_now(),
                    "lastTestResult": success,
                    "lastTestError": error,
                },
            )
        except Exception as e:
            logger.warning(f"Failed to update test result for {config_id}: {e}")

    async def clear_tool_undecryptable_credentials(self, config_id: str) -> Optional[ToolConfig]:
        """Clear only undecryptable credential fields for a single tool config.

        Fetches the raw stored connection_config, removes keys that are encrypted
        but fail decryption with the active server key, and updates the DB. Other
        keys (decryptable secrets, plaintext, non-secret metadata) are preserved.

        Returns:
            Updated ToolConfig if found, otherwise None.
        """
        db = await self._get_db()

        prisma_config = await db.toolconfig.find_unique(where={"id": config_id}, include={"group": True})
        if prisma_config is None:
            return None

        raw_config = getattr(prisma_config, "connectionConfig", None) or {}
        if not isinstance(raw_config, dict):
            raw_config = {}

        cleaned_config = dict(raw_config)
        changed = False
        cleared_paths: list[str] = []
        for field in CONNECTION_CONFIG_PASSWORD_FIELDS:
            value = cleaned_config.get(field)
            if isinstance(value, str) and value.startswith(ENCRYPTED_PREFIX) and not attempt_decrypt(value):
                cleaned_config.pop(field, None)
                changed = True
                cleared_paths.append(field)

        if getattr(prisma_config, "toolType", None) == ToolType.HTTP_API.value:
            cleaned_config, nested_cleared_paths = clear_undecryptable_http_api_nested_secrets(cleaned_config)
            if nested_cleared_paths:
                changed = True
                cleared_paths.extend(nested_cleared_paths)

        if changed:
            await db.toolconfig.update(
                where={"id": config_id},
                data={"connectionConfig": Json(cleaned_config)},  # type: ignore[arg-type]
            )
            logger.info(f"Cleared undecryptable credential fields for tool config {config_id}: {cleared_paths}")

        return await self.get_tool_config(config_id)

    def _prisma_tool_config_to_model(self, prisma_config: Any) -> ToolConfig:
        """Convert Prisma ToolConfig to Pydantic model."""
        # Inspect raw connection_config for encrypted fields that cannot be
        # decrypted with the active server key. Expose field names only.
        raw_config = getattr(prisma_config, "connectionConfig", None) or {}
        if not isinstance(raw_config, dict):
            raw_config = {}

        undecryptable_fields: list[str] = []
        for field in CONNECTION_CONFIG_PASSWORD_FIELDS:
            value = raw_config.get(field)
            if isinstance(value, str) and value.startswith(ENCRYPTED_PREFIX) and not attempt_decrypt(value):
                undecryptable_fields.append(field)

        if getattr(prisma_config, "toolType", None) == ToolType.HTTP_API.value:
            undecryptable_fields.extend(undecryptable_http_api_secret_paths(raw_config))

        configured_secret_fields: list[str] = []
        if getattr(prisma_config, "toolType", None) == ToolType.HTTP_API.value:
            for field in HTTP_API_SECRET_FIELDS:
                value = raw_config.get(field)
                if isinstance(value, str) and value:
                    configured_secret_fields.append(field)
            configured_secret_fields.extend(configured_http_api_secret_paths(raw_config, include_explicit_non_secret=False))

        # Decrypt password fields in connection_config
        decrypted_config = decrypt_json_passwords(raw_config, CONNECTION_CONFIG_PASSWORD_FIELDS)
        if getattr(prisma_config, "toolType", None) == ToolType.HTTP_API.value:
            decrypted_config = decrypt_http_api_nested_secrets(decrypted_config)

        # Resolve group fields if relation or raw field present
        group_id = getattr(prisma_config, "groupId", None)
        group_name: str | None = None
        group_rel = getattr(prisma_config, "group", None)
        if group_rel is not None:
            group_name = getattr(group_rel, "name", None)

        return ToolConfig(
            id=prisma_config.id,
            name=prisma_config.name,
            tool_type=ToolType(prisma_config.toolType),
            enabled=prisma_config.enabled,
            description=prisma_config.description,
            connection_config=decrypted_config,
            max_results=prisma_config.maxResults,
            timeout_max_seconds=getattr(prisma_config, "timeoutMaxSeconds", 300),
            allow_write=prisma_config.allowWrite,
            sort_order=getattr(prisma_config, "sortOrder", 0),
            group_id=group_id,
            group_name=group_name,
            last_test_at=prisma_config.lastTestAt,
            last_test_result=prisma_config.lastTestResult,
            last_test_error=prisma_config.lastTestError,
            created_at=prisma_config.createdAt,
            updated_at=prisma_config.updatedAt,
            undecryptable_fields=undecryptable_fields,
            configured_secret_fields=configured_secret_fields,
        )

    # -------------------------------------------------------------------------
    # Tool Group Operations
    # -------------------------------------------------------------------------

    async def list_tool_groups(self) -> list["ToolGroup"]:
        """List all tool groups ordered by sort_order then name."""
        db = await self._get_db()
        rows = await db.toolgroup.find_many(order=[{"sortOrder": "asc"}, {"name": "asc"}])
        return [
            ToolGroup(
                id=r.id,
                name=r.name,
                description=r.description,
                sort_order=r.sortOrder,
                created_at=r.createdAt,
                updated_at=r.updatedAt,
            )
            for r in rows
        ]

    async def get_tool_group(self, group_id: str) -> "ToolGroup | None":
        db = await self._get_db()
        r = await db.toolgroup.find_unique(where={"id": group_id})
        if r is None:
            return None
        return ToolGroup(
            id=r.id,
            name=r.name,
            description=r.description,
            sort_order=r.sortOrder,
            created_at=r.createdAt,
            updated_at=r.updatedAt,
        )

    async def create_tool_group(self, name: str, description: str = "", sort_order: int = 0) -> "ToolGroup":
        db = await self._get_db()
        r = await db.toolgroup.create(
            data={
                "name": name,
                "description": description,
                "sortOrder": sort_order,
            }
        )
        logger.info(f"Created tool group: {name}")
        return ToolGroup(
            id=r.id,
            name=r.name,
            description=r.description,
            sort_order=r.sortOrder,
            created_at=r.createdAt,
            updated_at=r.updatedAt,
        )

    async def update_tool_group(self, group_id: str, updates: dict[str, Any]) -> "ToolGroup | None":
        db = await self._get_db()
        data: dict[str, Any] = {}
        if "name" in updates and updates["name"] is not None:
            data["name"] = updates["name"]
        if "description" in updates and updates["description"] is not None:
            data["description"] = updates["description"]
        if "sort_order" in updates and updates["sort_order"] is not None:
            data["sortOrder"] = updates["sort_order"]
        if not data:
            return await self.get_tool_group(group_id)
        try:
            r = await db.toolgroup.update(where={"id": group_id}, data=cast(Any, data))
        except Exception:
            return None
        if r is None:
            return None
        return ToolGroup(
            id=r.id,
            name=r.name,
            description=r.description,
            sort_order=r.sortOrder,
            created_at=r.createdAt,
            updated_at=r.updatedAt,
        )

    async def delete_tool_group(self, group_id: str) -> bool:
        """Delete a tool group. Tools in the group become ungrouped."""
        db = await self._get_db()
        try:
            await db.toolgroup.delete(where={"id": group_id})
            logger.info(f"Deleted tool group {group_id}")
            return True
        except Exception:
            return False

    async def reorder_tool_groups(self, group_ids: list[str]) -> None:
        """Assign sort_order to every group in the given order."""
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("Tool group IDs must be unique")

        db = await self._get_db()
        existing = await db.toolgroup.find_many()
        existing_ids = {group.id for group in existing}
        unknown_ids = [group_id for group_id in group_ids if group_id not in existing_ids]
        if unknown_ids:
            raise ValueError(f"Unknown tool group IDs: {', '.join(unknown_ids)}")
        missing_ids = sorted(existing_ids - set(group_ids))
        if missing_ids:
            raise ValueError(f"Missing tool group IDs: {', '.join(missing_ids)}")
        if not group_ids:
            return

        updates_json = json.dumps([{"id": group_id, "sort_order": idx * 100} for idx, group_id in enumerate(group_ids)]).replace("'", "''")
        await db.execute_raw(f"""
            UPDATE tool_groups AS t
            SET sort_order = v.sort_order
            FROM jsonb_to_recordset('{updates_json}'::jsonb) AS v(id text, sort_order int)
            WHERE t.id = v.id
            """)

    async def get_tool_ids_for_groups(self, group_ids: list[str]) -> list[str]:
        """Return enabled tool config IDs that belong to any of the given groups."""
        if not group_ids:
            return []
        db = await self._get_db()
        tools = await db.toolconfig.find_many(
            where={
                "groupId": {"in": group_ids},
                "enabled": True,
            },
        )
        return [t.id for t in tools]

    async def list_enabled_tool_ids(self) -> list[str]:
        """Return enabled tool config IDs without heartbeat filtering."""
        db = await self._get_db()
        tools = await db.toolconfig.find_many(where={"enabled": True})
        return [tool.id for tool in tools]

    async def list_healthy_enabled_tool_ids(self) -> list[str]:
        """Return enabled tool config IDs with a recent successful heartbeat."""
        tool_configs = await self.list_tool_configs(enabled_only=True)
        if not tool_configs:
            return []
        return tool_health_monitor.healthy_tool_ids_for_configs(tool_configs)

    # -------------------------------------------------------------------------
    # Conversation Operations
    # -------------------------------------------------------------------------

    async def create_conversation(
        self,
        title: str = "Untitled Chat",
        model: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        loaded_tool_skill_ids: Iterable[str] = (),
        parent_conversation_id: Optional[str] = None,
        subagent_role: Optional[str] = None,
        subagent_index: Optional[int] = None,
        subagents_enabled: bool = True,
    ) -> Conversation:
        """Create a new conversation."""
        db = await self._get_db()
        resolved_model = (model or "").strip()
        if not resolved_model:
            app_settings = await self.get_settings()
            resolved_model = _resolve_default_conversation_model(app_settings)

        prisma_conv = await db.conversation.create(
            data={
                "id": str(uuid.uuid4()),
                "title": title,
                "model": resolved_model,
                "messages": Json([]),
                "loadedToolSkillIds": Json(_normalize_loaded_tool_skill_ids(loaded_tool_skill_ids)),
                "totalTokens": 0,
                "userId": user_id,
                "workspaceId": workspace_id,
                "parentConversationId": parent_conversation_id,
                "subagentRole": subagent_role,
                "subagentIndex": subagent_index,
                "subagentsEnabled": subagents_enabled,
                "toolSelectionMode": "default_all",
            },
            include={"user": True},
        )

        return self._prisma_conversation_to_model(prisma_conv)

    async def get_conversation_loaded_tool_skill_ids(self, conversation_id: str) -> list[str]:
        """Return normalized requested tool skill IDs for one conversation."""
        db = await self._get_db()
        prisma_conv = await db.conversation.find_unique(where={"id": conversation_id})
        if prisma_conv is None:
            return []
        return _normalize_loaded_tool_skill_ids(getattr(prisma_conv, "loadedToolSkillIds", []))

    async def mutate_conversation_loaded_tool_skill_ids(
        self,
        conversation_id: str,
        *,
        add_ids: Iterable[str] = (),
        remove_ids: Iterable[str] = (),
    ) -> list[str]:
        """Atomically mutate requested tool skill IDs for a conversation."""
        db = await self._get_db()
        normalized_remove_ids = set(_normalize_loaded_tool_skill_ids(remove_ids))
        normalized_add_ids = [skill_id for skill_id in _normalize_loaded_tool_skill_ids(add_ids) if skill_id not in normalized_remove_ids]

        async with db.tx() as tx:
            rows = await tx.query_raw(f"SELECT loaded_tool_skill_ids FROM conversations WHERE id = {_sql_quote_literal(conversation_id)} FOR UPDATE")
            if not rows:
                return []

            current_ids = _normalize_loaded_tool_skill_ids(rows[0].get("loaded_tool_skill_ids"))
            next_ids = [skill_id for skill_id in current_ids if skill_id not in normalized_remove_ids]
            seen = set(next_ids)
            for skill_id in normalized_add_ids:
                if skill_id in seen:
                    continue
                next_ids.append(skill_id)
                seen.add(skill_id)

            await tx.execute_raw(
                f"UPDATE conversations "
                f"SET loaded_tool_skill_ids = {_sql_jsonb_literal(next_ids)}, updated_at = NOW() "
                f"WHERE id = {_sql_quote_literal(conversation_id)}"
            )
            return next_ids

    @timed_operation("repository.get_conversation")
    async def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Get a conversation by ID."""
        db = await self._get_db()

        prisma_conv = await db.conversation.find_unique(where={"id": conversation_id}, include={"user": True})

        if prisma_conv is None:
            return None

        conv = self._prisma_conversation_to_model(prisma_conv)
        if not conv.parent_conversation_id:
            await self.attach_child_conversation_ids_many([conv])
        return await self.attach_message_snapshot_links(conv)

    @staticmethod
    def _encode_conversation_window_cursor(conversation_id: str, active_branch_id: str | None, revision: str, before_index: int) -> str:
        payload = json.dumps(
            {"conversation_id": conversation_id, "active_branch_id": active_branch_id, "revision": revision, "before_index": before_index},
            separators=(",", ":"),
        ).encode()
        return base64.urlsafe_b64encode(payload).decode().rstrip("=")

    @staticmethod
    def decode_conversation_window_cursor(cursor: str) -> dict[str, Any]:
        try:
            padded = cursor + "=" * (-len(cursor) % 4)
            decoded = json.loads(base64.urlsafe_b64decode(padded.encode()))
        except Exception as exc:
            raise ValueError("Invalid conversation message cursor") from exc
        if (
            not isinstance(decoded, dict)
            or not isinstance(decoded.get("conversation_id"), str)
            or not isinstance(decoded.get("revision"), str)
            or isinstance(decoded.get("before_index"), bool)
            or not isinstance(decoded.get("before_index"), int)
            or decoded["before_index"] < 0
        ):
            raise ValueError("Invalid conversation message cursor")
        if decoded.get("active_branch_id") is not None and not isinstance(decoded["active_branch_id"], str):
            raise ValueError("Invalid conversation message cursor")
        return decoded

    @staticmethod
    def _window_entry_key(message: dict[str, Any], index: int) -> str:
        message_id = message.get("message_id")
        if isinstance(message_id, str) and message_id:
            return message_id
        digest = hashlib.sha256(json.dumps(message, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()[:24]
        return f"legacy:{index}:{digest}"

    @staticmethod
    def _window_preview(message: dict[str, Any], *, max_bytes: int, has_details: bool | None = None) -> ConversationMessagePreview:
        raw_content = message.get("content")
        content = str(raw_content or "")
        raw_events = message.get("events")
        if isinstance(raw_content, str):
            try:
                parsed_content = json.loads(raw_content)
            except (TypeError, ValueError):
                parsed_content = None
            if isinstance(parsed_content, list):
                content = "\n".join(str(part.get("text") or "") for part in parsed_content if isinstance(part, dict) and part.get("type") == "text")
        if content.startswith("data:"):
            content = ""
        if not content and isinstance(raw_events, list):
            for event in raw_events:
                if isinstance(event, dict) and event.get("type") == "content" and isinstance(event.get("content"), str):
                    content = event["content"]
                    break
        encoded = content.encode("utf-8")
        truncated = len(encoded) > max_bytes
        if truncated:
            content = encoded[:max_bytes].decode("utf-8", errors="ignore")
        return ConversationMessagePreview(
            role=str(message.get("role") or "user"),
            content=content,
            timestamp=parse_utc_iso_datetime(message["timestamp"]) if message.get("timestamp") else utc_now(),
            message_id=message.get("message_id"),
            content_truncated=truncated,
            has_details=bool(message.get("events") or message.get("tool_calls")) if has_details is None else has_details,
            events=denial_preview_events(message),
        )

    def _conversation_window_metadata(self, row: dict[str, Any]) -> ConversationWindowMetadata:
        return ConversationWindowMetadata(
            id=str(row.get("id") or ""),
            title=str(row.get("title") or "Untitled Chat"),
            model=str(row.get("model") or ""),
            user_id=row.get("user_id"),
            workspace_id=row.get("workspace_id"),
            username=row.get("username"),
            display_name=row.get("display_name"),
            total_tokens=int(row.get("total_tokens") or 0),
            active_task_id=row.get("active_task_id"),
            last_denial_message_id=row.get("last_denial_message_id"),
            active_branch_id=row.get("active_branch_id"),
            disabled_builtin_tool_ids=_normalize_string_list(row.get("disabled_builtin_tool_ids")),
            subagents_enabled=bool(row.get("subagents_enabled", True)),
            parent_conversation_id=row.get("parent_conversation_id"),
            subagent_role=row.get("subagent_role"),
            subagent_index=row.get("subagent_index"),
            is_subagent=bool(row.get("parent_conversation_id")),
            read_only=bool(row.get("parent_conversation_id")),
            tool_selection_mode=str(row.get("tool_selection_mode") or "custom"),
            tool_output_mode=ToolOutputMode(row.get("tool_output_mode") or "default"),
            created_at=cast(datetime, row.get("created_at") or utc_now()),
            updated_at=cast(datetime, row.get("updated_at") or utc_now()),
        )

    async def _legacy_conversation_window(self, conversation_id: str, revision: str) -> ConversationMessageWindow | None:
        conversation = await self.get_conversation(conversation_id)
        if conversation is None:
            return None
        metadata = ConversationWindowMetadata.model_validate(conversation.model_dump(exclude={"messages", "loaded_tool_skill_ids"}))
        metadata.last_denial_message_id = latest_denial_message_id(conversation.messages)
        metadata.is_subagent = bool(conversation.parent_conversation_id)
        metadata.read_only = bool(conversation.parent_conversation_id)
        entries = [
            ConversationWindowEntry(index=index, key=self._window_entry_key(message.model_dump(mode="json"), index), state="ready", message=message)
            for index, message in enumerate(conversation.messages)
        ]
        return ConversationMessageWindow(
            conversation=metadata, revision=revision, total_message_count=len(entries), entries=entries, legacy_conversation=conversation
        )

    @timed_operation("repository.query_conversation_window")
    async def _query_conversation_window(
        self,
        conversation_id: str,
        *,
        before_index: int | None,
        latest_exchange: bool,
        limit: int = 50,
        message_index: int | None = None,
        thin_oversized: bool = True,
    ) -> dict[str, Any] | None:
        """Read metadata, revision, and only the selected canonical JSON entries in one snapshot."""
        db = await self._get_db()
        ordinary_page = not latest_exchange and message_index is None
        positions = (
            f"SELECT {int(message_index)} AS message_index"
            if message_index is not None
            else "SELECT DISTINCT message_index FROM unnest(ARRAY[c.total_message_count - 1, c.latest_user_index]) AS message_index WHERE message_index IS NOT NULL"
            if latest_exchange
            else ""
        )
        latest_user_index = "max(CASE WHEN item.value->>'role' = 'user' THEN item.ordinality - 1 END)" if latest_exchange else "NULL::bigint"
        readable_content = """coalesce(nullif(e.message->>'content', ''),
                        (SELECT event.value->>'content'
                         FROM jsonb_array_elements(CASE WHEN jsonb_typeof(e.message->'events') = 'array' THEN e.message->'events' ELSE '[]'::jsonb END) AS event(value)
                         WHERE event.value->>'type' = 'content' AND event.value ? 'content'
                         LIMIT 1), '')"""
        oversized_projection = (
            f"""
                    CASE WHEN octet_length(e.message::text) > {_CONVERSATION_WINDOW_PAGE_BUDGET_BYTES} THEN
                        jsonb_set(
                            e.message - 'events' - 'tool_calls',
                            '{{content}}',
                            to_jsonb({readable_content}),
                            true
                        )
                    ELSE e.message END
        """
            if thin_oversized
            else "e.message"
        )
        denial_events_patch = """(
                SELECT CASE WHEN count(*) > 0 THEN jsonb_build_object('events', jsonb_agg(jsonb_strip_nulls(jsonb_build_object(
                        'type', event.value->'type',
                        'channel', event.value->'channel',
                        'code', event.value->'code',
                        'public_reason', event.value->'public_reason',
                        'request_id', event.value->'request_id',
                        'timestamp', event.value->'timestamp'
                    )) ORDER BY event.ordinality)) ELSE '{}'::jsonb END
                FROM jsonb_array_elements(CASE WHEN jsonb_typeof(e.message->'events') = 'array' THEN e.message->'events' ELSE '[]'::jsonb END) WITH ORDINALITY AS event(value, ordinality)
                WHERE jsonb_typeof(event.value) = 'object' AND event.value->>'type' = 'content_protection_denial'
            )"""
        latest_exchange_projection = f"""jsonb_set(
                    (e.message - 'events' - 'tool_calls') || {denial_events_patch},
                    '{{content}}',
                    to_jsonb({readable_content}),
                    true
                )"""
        force_deferred = f"octet_length(e.message::text) > {_CONVERSATION_WINDOW_PAGE_BUDGET_BYTES}" if thin_oversized else "FALSE"
        entry_source = (
            f"""
                SELECT item.ordinality - 1 AS message_index, item.value AS message
                FROM c
                CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(c.messages) = 'array' THEN c.messages ELSE '[]'::jsonb END) WITH ORDINALITY AS item(value, ordinality)
                WHERE item.ordinality - 1 < {int(before_index) if before_index is not None else "c.total_message_count"}
                ORDER BY message_index DESC
                LIMIT {limit}
            """
            if ordinary_page
            else f"""
                SELECT positions.message_index, c.messages -> positions.message_index::integer AS message
                FROM c
                CROSS JOIN LATERAL ({positions}) AS positions
                WHERE positions.message_index >= 0 AND positions.message_index < c.total_message_count
            """
        )
        return_rows = await db.query_raw(f"""
            WITH c AS (
                SELECT c.*, u.username, u.display_name,
                    CASE WHEN jsonb_typeof(c.messages) = 'array' THEN jsonb_array_length(c.messages) ELSE 0 END AS total_message_count,
                    {latest_user_index} AS latest_user_index,
                    (array_agg(item.value->>'message_id' ORDER BY item.ordinality DESC) FILTER (
                        WHERE item.value->>'role' = 'assistant'
                          AND (CASE WHEN jsonb_typeof(item.value->'events') = 'array' THEN item.value->'events' ELSE '[]'::jsonb END)
                              @> '[{{"type":"content_protection_denial"}}]'::jsonb
                    ))[1] AS last_denial_message_id,
                    encode(sha256(convert_to(c.messages::text || coalesce(c.active_branch_id, ''), 'UTF8')), 'hex') AS revision,
                    jsonb_typeof(c.messages) = 'array' AND coalesce(bool_and(jsonb_typeof(item.value) = 'object'), TRUE) AS is_canonical
                FROM conversations c
                LEFT JOIN users u ON u.id = c.user_id
                LEFT JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(c.messages) = 'array' THEN c.messages ELSE '[]'::jsonb END) WITH ORDINALITY AS item(value, ordinality) ON TRUE
                WHERE c.id = {_sql_quote_literal(conversation_id)}
                GROUP BY c.id, u.username, u.display_name
            ), selected AS (
                SELECT e.message_index,
                    {latest_exchange_projection if latest_exchange else oversized_projection} AS message,
                    (e.message ? 'events' OR e.message ? 'tool_calls') AS has_details,
                    {force_deferred} AS force_deferred,
                    coalesce(e.message->>'message_id', 'legacy:' || e.message_index || ':' || encode(sha256(convert_to(e.message::text, 'UTF8')), 'hex')) AS entry_key
                FROM ({entry_source}) AS e
            )
            SELECT c.id, c.title, c.model, c.user_id, c.workspace_id, c.username, c.display_name, c.total_tokens,
                c.active_task_id, c.active_branch_id, c.disabled_builtin_tool_ids, c.subagents_enabled,
                c.parent_conversation_id, c.subagent_role, c.subagent_index, c.tool_selection_mode,
                    c.tool_output_mode, c.created_at, c.updated_at, c.total_message_count, c.revision, c.is_canonical,
                    c.last_denial_message_id,
                COALESCE((SELECT jsonb_agg(jsonb_build_object('index', selected.message_index, 'message', selected.message, 'has_details', selected.has_details, 'force_deferred', selected.force_deferred, 'key', selected.entry_key) ORDER BY selected.message_index) FROM selected), '[]'::jsonb) AS entries
            FROM c
        """)
        return return_rows[0] if return_rows else None

    @timed_operation("repository.build_conversation_window")
    async def _build_conversation_window(
        self,
        conversation_id: str,
        *,
        before_index: int | None,
        latest_exchange: bool,
        expected_revision: str | None = None,
        expected_active_branch_id: str | None = None,
        limit: int = 50,
        message_index: int | None = None,
        force_ready: bool = False,
    ) -> ConversationMessageWindow | None:
        row = await self._query_conversation_window(
            conversation_id,
            before_index=before_index,
            latest_exchange=latest_exchange,
            limit=limit,
            message_index=message_index,
            thin_oversized=not latest_exchange and not force_ready,
        )
        if row is None:
            return None
        revision = str(row.get("revision") or "")
        if expected_revision is not None and (
            revision != expected_revision or (expected_active_branch_id is not None and row.get("active_branch_id") != expected_active_branch_id)
        ):
            raise ConversationWindowStaleError("Conversation changed; reload messages")
        if not bool(row.get("is_canonical", True)):
            return await self._legacy_conversation_window(conversation_id, revision)
        total = int(row.get("total_message_count") or 0)
        if before_index is not None and before_index > total:
            raise ValueError("Invalid conversation message cursor")
        raw_entries_value = row.get("entries")
        raw_entries = raw_entries_value if isinstance(raw_entries_value, list) else []
        entries: list[ConversationWindowEntry] = []
        budget = _CONVERSATION_WINDOW_PAGE_BUDGET_BYTES
        used = 0
        for raw_entry in raw_entries:
            if not isinstance(raw_entry, dict) or not isinstance(raw_entry.get("message"), dict):
                continue
            index = int(raw_entry.get("index") or 0)
            message_data = cast(dict[str, Any], raw_entry["message"])
            key = str(raw_entry.get("key") or self._window_entry_key(message_data, index))
            if latest_exchange:
                entries.append(
                    ConversationWindowEntry(
                        index=index,
                        key=key,
                        state="deferred",
                        preview=self._window_preview(message_data, max_bytes=16 * 1024, has_details=bool(raw_entry.get("has_details"))),
                    )
                )
                continue
            if bool(raw_entry.get("force_deferred")):
                deferred_entry = ConversationWindowEntry(
                    index=index,
                    key=key,
                    state="deferred",
                    preview=self._window_preview(message_data, max_bytes=1024, has_details=bool(raw_entry.get("has_details"))),
                )
                entries.append(deferred_entry)
                used += len(json.dumps(deferred_entry.model_dump(mode="json"), separators=(",", ":")).encode())
                continue
            message = self._parse_messages_json([message_data])[0]
            ready_entry = ConversationWindowEntry(index=index, key=key, state="ready", message=message)
            ready_size = len(json.dumps(ready_entry.model_dump(mode="json"), separators=(",", ":")).encode())
            if not force_ready and used + ready_size > budget:
                deferred_entry = ConversationWindowEntry(
                    index=index,
                    key=key,
                    state="deferred",
                    preview=self._window_preview(message_data, max_bytes=1024, has_details=bool(raw_entry.get("has_details"))),
                )
                entries.append(deferred_entry)
                used += len(json.dumps(deferred_entry.model_dump(mode="json"), separators=(",", ":")).encode())
                continue
            entries.append(ready_entry)
            used += ready_size
        ready_messages = [entry.message for entry in entries if entry.message is not None]
        ready_message_ids = [message.message_id for message in ready_messages if message.message_id]
        if ready_message_ids:
            try:
                snapshot_links = await self.get_message_snapshot_links_for_conversation(conversation_id, message_ids=ready_message_ids)
                for message in ready_messages:
                    if message.message_id and message.message_id in snapshot_links:
                        message.snapshot_restore = snapshot_links[message.message_id]
            except Exception:
                pass
        range_start = min((entry.index for entry in entries), default=total)
        next_before_index = total if latest_exchange else range_start
        has_more = total > 0 if latest_exchange else total > 0 and range_start > 0
        metadata = self._conversation_window_metadata(row)
        if not metadata.parent_conversation_id:
            metadata.subagent_conversation_ids = (await self.get_subagent_conversation_ids_by_parent([conversation_id])).get(conversation_id, [])
        return ConversationMessageWindow(
            conversation=metadata,
            revision=revision,
            total_message_count=total,
            entries=entries,
            next_cursor=self._encode_conversation_window_cursor(conversation_id, row.get("active_branch_id"), revision, next_before_index)
            if has_more
            else None,
            has_more=has_more,
        )

    async def get_latest_conversation_exchange(self, conversation_id: str) -> ConversationMessageWindow | None:
        return await self._build_conversation_window(conversation_id, before_index=None, latest_exchange=True)

    async def get_conversation_message_window(self, conversation_id: str, cursor: str, limit: int) -> ConversationMessageWindow | None:
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        decoded = self.decode_conversation_window_cursor(cursor)
        if decoded["conversation_id"] != conversation_id:
            raise ValueError("Invalid conversation message cursor")
        window = await self._build_conversation_window(
            conversation_id,
            before_index=decoded["before_index"],
            latest_exchange=False,
            expected_revision=decoded["revision"],
            expected_active_branch_id=decoded.get("active_branch_id"),
            limit=limit,
        )
        return window

    async def get_conversation_window_message(self, conversation_id: str, message_index: int, revision: str) -> ConversationWindowEntry | None:
        if message_index < 0 or not revision:
            raise ValueError("Invalid conversation message index or revision")
        window = await self._build_conversation_window(
            conversation_id, before_index=None, latest_exchange=False, expected_revision=revision, message_index=message_index, force_ready=True
        )
        if window is None:
            return None
        for entry in window.entries:
            if entry.index == message_index:
                return entry
        return None

    async def list_conversations(
        self,
        user_id: Optional[str] = None,
        include_all: bool = False,
        workspace_id: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: Optional[int] = None,
        cursor_updated_at: Optional[datetime] = None,
        cursor_id: Optional[str] = None,
        excluded_ids: Optional[list[str]] = None,
    ) -> list[Conversation]:
        """
        List conversations, newest first.

        Args:
            user_id: Filter by user ID (required unless include_all=True)
            include_all: If True, return all conversations (admin only)
            since: If provided, only conversations with updatedAt >= since are returned.
            until: If provided, only conversations with updatedAt < until are returned.
            limit: If provided, cap the result count for incremental loading.
            cursor_updated_at: If provided, return rows strictly older than this cursor.
            cursor_id: Tie-breaker for cursor pagination when updatedAt values match.
        """
        db = await self._get_db()

        where_parts: list[str] = []
        if workspace_id is not None:
            if not include_all:
                if not user_id:
                    return []

                workspace = await db.workspace.find_unique(
                    where={"id": workspace_id},
                    include={"members": True},
                )
                if not workspace:
                    return []

                has_workspace_access = bool(
                    workspace.ownerUserId == user_id
                    or any(getattr(member, "userId", None) == user_id for member in list(getattr(workspace, "members", []) or []))
                )
                if not has_workspace_access:
                    return []

            where_parts.append(f"c.workspace_id = {_sql_quote_literal(workspace_id)}")
        else:
            where_parts.append("c.workspace_id IS NULL")
        where_parts.append("c.parent_conversation_id IS NULL")

        if workspace_id is None and not include_all:
            if not user_id:
                return []
            quoted_user_id = _sql_quote_literal(user_id)
            where_parts.append(
                "(c.user_id = "
                f"{quoted_user_id} OR EXISTS ("
                "SELECT 1 FROM conversation_members cm "
                "WHERE cm.conversation_id = c.id "
                f"AND cm.user_id = {quoted_user_id}))"
            )

        if since is not None:
            where_parts.append(f"c.updated_at >= {_sql_quote_literal(since.isoformat())}::timestamp")
        if until is not None:
            where_parts.append(f"c.updated_at < {_sql_quote_literal(until.isoformat())}::timestamp")
        if cursor_updated_at is not None:
            cursor_updated_at_sql = f"{_sql_quote_literal(cursor_updated_at.isoformat())}::timestamp"
            cursor_id_sql = _sql_quote_literal(cursor_id or "")
            where_parts.append(f"(c.updated_at < {cursor_updated_at_sql} OR (c.updated_at = {cursor_updated_at_sql} AND c.id < {cursor_id_sql}))")

        if excluded_ids:
            where_parts.append("c.id <> ALL($1::text[])")
        where_clause = " AND ".join(where_parts) if where_parts else "TRUE"
        limit_clause = f"LIMIT {int(limit)}" if limit is not None else ""
        id_rows = await db.query_raw(
            f"""
            SELECT c.id
            FROM conversations c
            WHERE {where_clause}
            ORDER BY c.updated_at DESC, c.id DESC
            {limit_clause}
            """,
            *([excluded_ids] if excluded_ids else []),
        )

        conversation_ids = [str(row.get("id") or "") for row in id_rows if row.get("id")]
        if not conversation_ids:
            return []

        prisma_convs = await db.conversation.find_many(
            where={"id": {"in": conversation_ids}},
            include={"user": True},
        )
        prisma_convs_by_id = {str(conv.id): conv for conv in prisma_convs}
        ordered_conversations = [prisma_convs_by_id[conversation_id] for conversation_id in conversation_ids if conversation_id in prisma_convs_by_id]

        conversations = [self._prisma_conversation_to_model(c) for c in ordered_conversations]
        conversations = await self.attach_child_conversation_ids_many(conversations)
        return await self.attach_message_snapshot_links_many(conversations)

    async def list_subagent_conversations(self, parent_conversation_id: str) -> list[Conversation]:
        """List child subagent conversations for a parent conversation."""
        db = await self._get_db()
        prisma_convs = await db.conversation.find_many(
            where={"parentConversationId": parent_conversation_id},
            include={"user": True},
            order=[{"subagentIndex": "asc"}, {"createdAt": "asc"}],
        )
        conversations = [self._prisma_conversation_to_model(c) for c in prisma_convs]
        return await self.attach_message_snapshot_links_many(conversations)

    async def list_conversation_summaries(
        self,
        user_id: Optional[str] = None,
        include_all: bool = False,
        workspace_id: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: Optional[int] = None,
        cursor_updated_at: Optional[datetime] = None,
        cursor_id: Optional[str] = None,
        owner_scope: str = "all",
        excluded_ids: Optional[list[str]] = None,
    ) -> list[ConversationSummaryResponse]:
        """List conversations without materializing message payloads."""
        db = await self._get_db()
        where_parts: list[str] = []
        if owner_scope not in {"all", "self", "others"}:
            raise ValueError("owner_scope must be all, self, or others")

        if workspace_id is not None:
            where_parts.append(f"c.workspace_id = {_sql_quote_literal(workspace_id)}")
        else:
            where_parts.append("c.workspace_id IS NULL")
        where_parts.append("c.parent_conversation_id IS NULL")

        if workspace_id is None and not include_all:
            if not user_id:
                return []
            quoted_user_id = _sql_quote_literal(user_id)
            where_parts.append(
                "(c.user_id = "
                f"{quoted_user_id} OR EXISTS ("
                "SELECT 1 FROM conversation_members cm "
                "WHERE cm.conversation_id = c.id "
                f"AND cm.user_id = {quoted_user_id}))"
            )

        if owner_scope == "self":
            if not user_id:
                return []
            where_parts.append(f"c.user_id = {_sql_quote_literal(user_id)}")
        elif owner_scope == "others":
            if not user_id:
                return []
            where_parts.append(f"c.user_id IS DISTINCT FROM {_sql_quote_literal(user_id)}")

        if since is not None:
            where_parts.append(f"c.updated_at >= {_sql_quote_literal(since.isoformat())}::timestamp")
        if until is not None:
            where_parts.append(f"c.updated_at < {_sql_quote_literal(until.isoformat())}::timestamp")
        if cursor_updated_at is not None:
            cursor_updated_at_sql = f"{_sql_quote_literal(cursor_updated_at.isoformat())}::timestamp"
            cursor_id_sql = _sql_quote_literal(cursor_id or "")
            where_parts.append(f"(c.updated_at < {cursor_updated_at_sql} OR (c.updated_at = {cursor_updated_at_sql} AND c.id < {cursor_id_sql}))")

        if excluded_ids:
            where_parts.append("c.id <> ALL($1::text[])")
        where_clause = " AND ".join(where_parts)
        limit_clause = f"LIMIT {int(limit)}" if limit is not None else ""
        rows = await db.query_raw(
            f"""
            SELECT
                c.id,
                c.title,
                c.model,
                c.user_id,
                c.workspace_id,
                u.username,
                u.display_name,
                CASE
                    WHEN jsonb_typeof(c.messages) = 'array' THEN jsonb_array_length(c.messages)
                    ELSE 0
                END AS message_count,
                c.total_tokens,
                c.active_task_id,
                c.active_branch_id,
                c.subagents_enabled,
                c.parent_conversation_id,
                c.subagent_role,
                c.subagent_index,
                (SELECT item.value->>'message_id'
                 FROM jsonb_array_elements(CASE WHEN jsonb_typeof(c.messages) = 'array' THEN c.messages ELSE '[]'::jsonb END)
                      WITH ORDINALITY AS item(value, ordinality)
                 WHERE item.value->>'role' = 'assistant'
                   AND EXISTS (
                       SELECT 1
                       FROM jsonb_array_elements(CASE WHEN jsonb_typeof(item.value->'events') = 'array' THEN item.value->'events' ELSE '[]'::jsonb END) event(value)
                       WHERE event.value->>'type' = 'content_protection_denial'
                   )
                 ORDER BY item.ordinality DESC
                 LIMIT 1) AS last_denial_message_id,
                c.created_at,
                c.updated_at
            FROM conversations c
            LEFT JOIN users u ON u.id = c.user_id
            WHERE {where_clause}
            ORDER BY c.updated_at DESC, c.id DESC
            {limit_clause}
            """,
            *([excluded_ids] if excluded_ids else []),
        )

        summaries = [
            ConversationSummaryResponse(
                id=str(row.get("id") or ""),
                title=str(row.get("title") or "Untitled Chat"),
                model=str(row.get("model") or ""),
                user_id=row.get("user_id"),
                workspace_id=row.get("workspace_id"),
                username=row.get("username"),
                display_name=row.get("display_name"),
                message_count=int(row.get("message_count") or 0),
                total_tokens=int(row.get("total_tokens") or 0),
                active_task_id=row.get("active_task_id"),
                active_branch_id=row.get("active_branch_id"),
                subagents_enabled=bool(row.get("subagents_enabled", True)),
                parent_conversation_id=row.get("parent_conversation_id"),
                subagent_role=row.get("subagent_role"),
                subagent_index=row.get("subagent_index"),
                last_denial_message_id=row.get("last_denial_message_id"),
                created_at=cast(datetime, row.get("created_at")),
                updated_at=cast(datetime, row.get("updated_at")),
            )
            for row in rows
        ]
        child_ids_by_parent = await self.get_subagent_conversation_ids_by_parent([summary.id for summary in summaries])
        for summary in summaries:
            summary.subagent_conversation_ids = child_ids_by_parent.get(summary.id, [])
        return summaries

    async def list_received_conversation_shares(
        self,
        user_id: str,
        *,
        limit: int = 50,
        cursor_created_at: Optional[datetime] = None,
        cursor_id: Optional[str] = None,
    ) -> list[ReceivedConversationShare]:
        """List metadata-only selected-user shares addressed to ``user_id``.

        This deliberately mirrors the recipient branch of
        ``UserSpaceService._enforce_share_access``: only selected-user records
        whose selected IDs contain the current user are discoverable. Owners are
        excluded here even though the release endpoint grants them an access
        bypass, so this remains a received-share inbox rather than a share index.
        """
        if not user_id:
            return []
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")

        db = await self._get_db()
        quoted_user_id = _sql_quote_literal(user_id)
        # Encode JSON before SQL quoting so a recipient ID cannot alter the JSONB
        # containment predicate or raw SQL syntax.
        selected_user_ids_json = _sql_quote_literal(json.dumps([user_id]))
        where_parts = [
            "s.share_access_mode = 'selected_users'",
            f"s.share_selected_user_ids @> {selected_user_ids_json}::jsonb",
            "c.workspace_id IS NULL",
            "c.parent_conversation_id IS NULL",
            f"s.owner_user_id IS DISTINCT FROM {quoted_user_id}",
            f"c.user_id IS DISTINCT FROM {quoted_user_id}",
            "NULLIF(BTRIM(s.share_token), '') IS NOT NULL",
        ]
        if cursor_created_at is not None:
            cursor_created_at_sql = f"{_sql_quote_literal(cursor_created_at.isoformat())}::timestamp"
            cursor_id_sql = _sql_quote_literal(cursor_id or "")
            where_parts.append(f"(s.created_at < {cursor_created_at_sql} OR (s.created_at = {cursor_created_at_sql} AND s.id < {cursor_id_sql}))")

        rows = await db.query_raw(f"""
            SELECT
                s.id,
                s.conversation_id,
                c.title,
                u.username AS owner_username,
                u.display_name AS owner_display_name,
                s.share_token,
                s.label,
                s.granted_role,
                s.scope_anchor_message_idx,
                s.scope_direction,
                s.created_at
            FROM conversation_shares s
            INNER JOIN conversations c ON c.id = s.conversation_id
            INNER JOIN users u ON u.id = s.owner_user_id
            WHERE {" AND ".join(where_parts)}
            ORDER BY s.created_at DESC, s.id DESC
            LIMIT {int(limit)}
            """)
        return [
            ReceivedConversationShare(
                id=str(row.get("id") or ""),
                conversation_id=str(row.get("conversation_id") or ""),
                title=str(row.get("title") or "Untitled Chat"),
                owner_username=str(row.get("owner_username") or ""),
                owner_display_name=row.get("owner_display_name"),
                share_token=str(row.get("share_token") or ""),
                label=row.get("label"),
                granted_role=cast(Any, row.get("granted_role") if row.get("granted_role") in {"viewer", "editor"} else "viewer"),
                scope_anchor_message_idx=(int(row["scope_anchor_message_idx"]) if row.get("scope_anchor_message_idx") is not None else None),
                scope_direction=cast(Any, row.get("scope_direction") if row.get("scope_direction") in {"forward", "backward"} else None),
                created_at=cast(datetime, row.get("created_at")),
            )
            for row in rows
        ]

    async def list_subagent_conversation_summaries(
        self,
        parent_conversation_id: str,
    ) -> list[ConversationSummaryResponse]:
        """List child subagent conversation summaries without message payloads."""
        db = await self._get_db()
        quoted_parent_id = _sql_quote_literal(parent_conversation_id)
        rows = await db.query_raw(f"""
            SELECT
                c.id,
                c.title,
                c.model,
                c.user_id,
                c.workspace_id,
                u.username,
                u.display_name,
                CASE
                    WHEN jsonb_typeof(c.messages) = 'array' THEN jsonb_array_length(c.messages)
                    ELSE 0
                END AS message_count,
                c.total_tokens,
                c.active_task_id,
                c.active_branch_id,
                c.subagents_enabled,
                c.parent_conversation_id,
                c.subagent_role,
                c.subagent_index,
                (SELECT item.value->>'message_id'
                 FROM jsonb_array_elements(CASE WHEN jsonb_typeof(c.messages) = 'array' THEN c.messages ELSE '[]'::jsonb END)
                      WITH ORDINALITY AS item(value, ordinality)
                 WHERE item.value->>'role' = 'assistant'
                   AND EXISTS (
                       SELECT 1
                       FROM jsonb_array_elements(CASE WHEN jsonb_typeof(item.value->'events') = 'array' THEN item.value->'events' ELSE '[]'::jsonb END) event(value)
                       WHERE event.value->>'type' = 'content_protection_denial'
                   )
                 ORDER BY item.ordinality DESC
                 LIMIT 1) AS last_denial_message_id,
                c.created_at,
                c.updated_at
            FROM conversations c
            LEFT JOIN users u ON u.id = c.user_id
            WHERE c.parent_conversation_id = {quoted_parent_id}
            ORDER BY c.subagent_index ASC NULLS LAST, c.created_at ASC, c.id ASC
            """)

        return [
            ConversationSummaryResponse(
                id=str(row.get("id") or ""),
                title=str(row.get("title") or "Untitled Chat"),
                model=str(row.get("model") or ""),
                user_id=row.get("user_id"),
                workspace_id=row.get("workspace_id"),
                username=row.get("username"),
                display_name=row.get("display_name"),
                message_count=int(row.get("message_count") or 0),
                total_tokens=int(row.get("total_tokens") or 0),
                active_task_id=row.get("active_task_id"),
                active_branch_id=row.get("active_branch_id"),
                subagents_enabled=bool(row.get("subagents_enabled", True)),
                parent_conversation_id=row.get("parent_conversation_id"),
                subagent_role=row.get("subagent_role"),
                subagent_index=row.get("subagent_index"),
                last_denial_message_id=row.get("last_denial_message_id"),
                created_at=cast(datetime, row.get("created_at")),
                updated_at=cast(datetime, row.get("updated_at")),
            )
            for row in rows
        ]

    async def get_subagent_conversation_ids_by_parent(self, parent_conversation_ids: list[str]) -> dict[str, list[str]]:
        """Return child subagent conversation IDs keyed by parent conversation ID."""
        parent_ids = [parent_id for parent_id in dict.fromkeys(parent_conversation_ids) if parent_id]
        if not parent_ids:
            return {}
        db = await self._get_db()
        quoted_ids = ", ".join(_sql_quote_literal(parent_id) for parent_id in parent_ids)
        rows = await db.query_raw(f"""
            SELECT parent_conversation_id, id
            FROM conversations
            WHERE parent_conversation_id IN ({quoted_ids})
            ORDER BY parent_conversation_id, subagent_index ASC NULLS LAST, created_at ASC, id ASC
            """)
        result: dict[str, list[str]] = {}
        for row in rows:
            parent_id = str(row.get("parent_conversation_id") or "")
            child_id = str(row.get("id") or "")
            if parent_id and child_id:
                result.setdefault(parent_id, []).append(child_id)
        return result

    async def count_conversations(
        self,
        user_id: Optional[str] = None,
        include_all: bool = False,
        workspace_id: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        excluded_ids: Optional[list[str]] = None,
    ) -> int:
        """Count conversations without materializing any conversation payloads."""
        db = await self._get_db()
        where_parts: list[str] = []

        if workspace_id is not None:
            where_parts.append(f"c.workspace_id = {_sql_quote_literal(workspace_id)}")
        else:
            where_parts.append("c.workspace_id IS NULL")
        where_parts.append("c.parent_conversation_id IS NULL")

        if workspace_id is None and not include_all:
            if not user_id:
                return 0
            quoted_user_id = _sql_quote_literal(user_id)
            where_parts.append(
                "(c.user_id = "
                f"{quoted_user_id} OR EXISTS ("
                "SELECT 1 FROM conversation_members cm "
                "WHERE cm.conversation_id = c.id "
                f"AND cm.user_id = {quoted_user_id}))"
            )

        if since is not None:
            where_parts.append(f"c.updated_at >= {_sql_quote_literal(since.isoformat())}::timestamp")
        if until is not None:
            where_parts.append(f"c.updated_at < {_sql_quote_literal(until.isoformat())}::timestamp")

        if excluded_ids:
            where_parts.append("c.id <> ALL($1::text[])")
        where_clause = " AND ".join(where_parts)
        rows = await db.query_raw(
            f"""
            SELECT COUNT(*) AS conversation_count
            FROM conversations c
            WHERE {where_clause}
            """,
            *([excluded_ids] if excluded_ids else []),
        )
        if not rows:
            return 0
        return int(rows[0].get("conversation_count") or 0)

    async def search_workspace_conversation_rows(
        self,
        workspace_ids: list[str],
        query: str,
        user_id: Optional[str] = None,
        include_all: bool = False,
        limit_per_workspace: int = 3,
    ) -> list[dict[str, Any]]:
        """Return lightweight conversation rows matching a workspace chat search."""
        deduped_workspace_ids = [workspace_id for workspace_id in dict.fromkeys(workspace_ids) if workspace_id]
        needle = query.strip()
        if not deduped_workspace_ids or not needle:
            return []

        db = await self._get_db()
        workspace_id_clause = ", ".join(_sql_quote_literal(workspace_id) for workspace_id in deduped_workspace_ids)
        pattern = _sql_quote_literal(f"%{needle}%")
        access_clause = ""
        if not include_all:
            if not user_id:
                return []
            quoted_user_id = _sql_quote_literal(user_id)
            access_clause = f"""
                AND (
                    w.owner_user_id = {quoted_user_id}
                    OR EXISTS (
                        SELECT 1
                        FROM workspace_members wm
                        WHERE wm.workspace_id = w.id
                        AND wm.user_id = {quoted_user_id}
                    )
                )
            """

        per_workspace_limit = max(1, min(int(limit_per_workspace), 5))
        rows = await db.query_raw(f"""
            WITH ranked_matches AS (
                SELECT
                    c.workspace_id,
                    c.id AS conversation_id,
                    c.title,
                    c.messages,
                    c.updated_at,
                    row_number() OVER (PARTITION BY c.workspace_id ORDER BY c.updated_at DESC, c.id DESC) AS rn
                FROM conversations c
                JOIN workspaces w ON w.id = c.workspace_id
                WHERE c.workspace_id IN ({workspace_id_clause})
                {access_clause}
                AND (
                    c.title ILIKE {pattern}
                    OR c.messages::text ILIKE {pattern}
                )
            )
            SELECT workspace_id, conversation_id, title, messages, updated_at
            FROM ranked_matches
            WHERE rn <= {per_workspace_limit}
            ORDER BY updated_at DESC, conversation_id DESC
            """)
        return [dict(row) for row in rows]

    async def search_conversation_branch_rows(
        self,
        conversation_ids: list[str],
        query: str,
        user_id: Optional[str] = None,
        include_all: bool = False,
        limit_per_conversation: int = 2,
    ) -> list[dict[str, Any]]:
        """Return branch-preserved message rows matching a conversation search query."""
        deduped_conversation_ids = [conversation_id for conversation_id in dict.fromkeys(conversation_ids) if conversation_id]
        needle = query.strip()
        if not deduped_conversation_ids or not needle:
            return []

        db = await self._get_db()
        conversation_id_clause = ", ".join(_sql_quote_literal(conversation_id) for conversation_id in deduped_conversation_ids)
        pattern = _sql_quote_literal(f"%{needle}%")

        access_clause = ""
        if not include_all:
            if not user_id:
                return []
            quoted_user_id = _sql_quote_literal(user_id)
            access_clause = f"""
                AND (
                    (
                        c.workspace_id IS NULL
                        AND (
                            c.user_id = {quoted_user_id}
                            OR EXISTS (
                                SELECT 1
                                FROM conversation_members cm
                                WHERE cm.conversation_id = c.id
                                AND cm.user_id = {quoted_user_id}
                            )
                        )
                    )
                    OR (
                        c.workspace_id IS NOT NULL
                        AND (
                            w.owner_user_id = {quoted_user_id}
                            OR EXISTS (
                                SELECT 1
                                FROM workspace_members wm
                                WHERE wm.workspace_id = c.workspace_id
                                AND wm.user_id = {quoted_user_id}
                            )
                        )
                    )
                )
            """

        per_conversation_limit = max(1, min(int(limit_per_conversation), 5))
        rows = await db.query_raw(f"""
            WITH ranked_matches AS (
                SELECT
                    cb.conversation_id,
                    cb.id AS branch_id,
                    cb.branch_kind,
                    cb.branch_point_index,
                    cb.preserved_messages,
                    cb.updated_at,
                    row_number() OVER (
                        PARTITION BY cb.conversation_id
                        ORDER BY cb.updated_at DESC, cb.id DESC
                    ) AS rn
                FROM conversation_branches cb
                JOIN conversations c ON c.id = cb.conversation_id
                LEFT JOIN workspaces w ON w.id = c.workspace_id
                WHERE cb.conversation_id IN ({conversation_id_clause})
                {access_clause}
                AND cb.preserved_messages::text ILIKE {pattern}
            )
            SELECT conversation_id, branch_id, branch_kind, branch_point_index, preserved_messages, updated_at
            FROM ranked_matches
            WHERE rn <= {per_conversation_limit}
            ORDER BY updated_at DESC, branch_id DESC
            """)
        return [dict(row) for row in rows]

    async def list_conversations_by_ids(self, conversation_ids: list[str]) -> list[Conversation]:
        """List conversations by explicit IDs, newest first."""
        if not conversation_ids:
            return []

        db = await self._get_db()
        prisma_convs = await db.conversation.find_many(
            where={"id": {"in": conversation_ids}},
            order={"updatedAt": "desc"},
            include={"user": True},
        )
        conversations = [self._prisma_conversation_to_model(c) for c in prisma_convs]
        return await self.attach_message_snapshot_links_many(conversations)

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        events: Optional[List[dict]] = None,
    ) -> Optional[Conversation]:
        """Add a message to a conversation."""
        await authorize_persistence(
            {"role": role, "content": content, "events": events or []},
            direction="assistant_response" if role == "assistant" else "inbound",
            operation="conversation_persist",
        )
        db = await self._get_db()

        # Sanitize content for PostgreSQL storage (remove null bytes)
        content = _sanitize_for_postgres(content)
        sanitized_events = (
            cast(
                List[dict],
                _sanitize_json_for_postgres(_normalize_message_events(events)),
            )
            if events
            else None
        )

        async with self._get_conversation_branch_lock(conversation_id):
            async with db.tx() as tx:
                prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                if not prisma_conv:
                    return None
                messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                new_message: dict[str, Any] = {
                    "role": role,
                    "content": content,
                    "timestamp": utc_now().isoformat(),
                    "message_id": str(uuid.uuid4()),
                }
                if sanitized_events:
                    new_message["events"] = sanitized_events
                messages.append(new_message)
                updated = await tx.conversation.update(
                    where={"id": conversation_id},
                    data={"messages": Json(messages), "totalTokens": _estimate_effective_conversation_tokens(messages), "updatedAt": utc_now()},
                    include={"user": True},
                )

        return self._prisma_conversation_to_model(updated)

    async def record_content_protection_denial(
        self,
        conversation_id: str,
        error: ContentProtectionError,
        *,
        task_id: str | None = None,
        suppress_if_task_active: bool = False,
    ) -> Optional[Conversation]:
        """Append one validated server control notice, deduplicated under the branch lock."""
        message = build_denial_message(conversation_id, error, task_id=task_id)
        message_id = denial_dedup_key(conversation_id, error, task_id)
        db = await self._get_db()

        async with self._get_conversation_branch_lock(conversation_id):
            async with db.tx() as tx:
                prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                if not prisma_conv:
                    return None
                if suppress_if_task_active and await self._conversation_task_is_live(tx, prisma_conv):
                    logger.info("Skipped content-protection denial notice while conversation task is active: %s", conversation_id)
                    return None
                messages = _normalize_message_payloads(prisma_conv.messages)
                if not any(str(existing.get("message_id") or "") == message_id for existing in messages):
                    messages.append(_sanitize_json_for_postgres(message))
                    prisma_conv = await tx.conversation.update(
                        where={"id": conversation_id},
                        data={"messages": Json(messages), "totalTokens": _estimate_effective_conversation_tokens(messages), "updatedAt": utc_now()},
                        include={"user": True},
                    )

        return self._prisma_conversation_to_model(prisma_conv)

    @staticmethod
    async def _conversation_task_is_live(tx: Any, conversation: Any) -> bool:
        """Return whether the locked conversation currently points to a live task."""
        active_task_id = getattr(conversation, "activeTaskId", None)
        if not active_task_id:
            return False
        task_table = getattr(tx, "chattask", None)
        if task_table is None:
            return False
        task = await task_table.find_unique(where={"id": active_task_id})
        return bool(task and task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running})

    async def update_message_event_output(
        self,
        conversation_id: str,
        message_id: Optional[str],
        event_index: int,
        new_output: str,
        *,
        message_index: Optional[int] = None,
        expected_tool: Optional[str] = None,
    ) -> bool:
        """Persist a replacement ``output`` for a single tool event in a message.

        The target message is located by ``message_id`` first; if that is not
        provided or does not match (e.g. legacy messages persisted before
        per-message ids existed), ``message_index`` is used as a fallback.

        Returns True when the conversation was updated. Returns False when the
        message/event cannot be located, the event is not a tool event, or the
        ``expected_tool`` does not match. Used by the visualization retry flow
        to make a successful repair survive a page refresh.
        """
        if event_index < 0:
            return False
        if not message_id and message_index is None:
            return False
        db = await self._get_db()
        prisma_conv = await db.conversation.find_unique(where={"id": conversation_id})
        if not prisma_conv:
            return False

        messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
        target_msg: Optional[dict[str, Any]] = None
        if message_id:
            for m in messages:
                if m.get("message_id") == message_id:
                    target_msg = m
                    break
        if target_msg is None and message_index is not None and 0 <= message_index < len(messages):
            target_msg = messages[message_index]
        if target_msg is None:
            return False

        events = target_msg.get("events")
        if not isinstance(events, list) or event_index >= len(events):
            return False
        ev = events[event_index]
        if not isinstance(ev, dict) or ev.get("type") != "tool":
            return False
        if expected_tool and ev.get("tool") != expected_tool:
            return False

        sanitized_output = _sanitize_for_postgres(new_output)
        ev["output"] = sanitized_output
        ev["repaired"] = True

        try:
            await db.conversation.update(
                where={"id": conversation_id},
                data={
                    "messages": Json(messages),
                    "updatedAt": utc_now(),
                },
            )
            return True
        except Exception as e:
            logger.warning(
                f"Failed to persist repaired event output for "
                f"conversation={conversation_id} message_id={message_id} "
                f"message_index={message_index} event_index={event_index}: {e}"
            )
            return False

    async def update_conversation_title(self, conversation_id: str, title: str) -> Optional[Conversation]:
        """Update a conversation's title."""
        db = await self._get_db()

        try:
            updated = await db.conversation.update(
                where={"id": conversation_id},
                data={"title": title, "updatedAt": utc_now()},
                include={"user": True},
            )
            return self._prisma_conversation_to_model(updated)
        except Exception as e:
            logger.warning(f"Failed to update conversation title: {e}")
            return None

    async def update_conversation_model(self, conversation_id: str, model: str) -> Optional[Conversation]:
        """Update a conversation's model."""
        db = await self._get_db()

        try:
            updated = await db.conversation.update(
                where={"id": conversation_id},
                data={"model": model, "updatedAt": utc_now()},
                include={"user": True},
            )
            return self._prisma_conversation_to_model(updated)
        except Exception as e:
            logger.warning(f"Failed to update conversation model: {e}")
            return None

    async def reconcile_empty_conversation_model(
        self,
        conversation_id: str,
        *,
        expected_model: str,
        new_model: str,
    ) -> tuple[Optional[Conversation], bool]:
        """Atomically update a conversation's model only while it remains empty, idle, and on ``expected_model``."""
        db = await self._get_db()

        async with db.tx() as tx:
            locked = await tx.query_raw("SELECT id FROM conversations WHERE id = $1 FOR UPDATE", conversation_id)
            if not locked:
                return None, False
            prisma_conv = await tx.conversation.find_unique(
                where={"id": conversation_id},
                include={"user": True},
            )
            if prisma_conv is None:
                return None, False
            conv = self._prisma_conversation_to_model(prisma_conv)
            if conv.model != expected_model or conv.messages or conv.active_task_id:
                return conv, False
            updated = await tx.conversation.update(
                where={"id": conversation_id},
                data={"model": new_model, "updatedAt": utc_now()},
                include={"user": True},
            )
            return self._prisma_conversation_to_model(updated), True

    async def update_conversation_tool_output_mode(self, conversation_id: str, tool_output_mode: str) -> Optional[Conversation]:
        """Update a conversation's tool output mode."""
        db = await self._get_db()

        try:
            updated = await db.conversation.update(
                where={"id": conversation_id},
                data=cast(
                    Any,
                    {
                        "toolOutputMode": tool_output_mode,
                        "updatedAt": utc_now(),
                    },
                ),
                include={"user": True},
            )
            return self._prisma_conversation_to_model(updated)
        except Exception as e:
            logger.warning(f"Failed to update conversation tool output mode: {e}")
            return None

    async def truncate_messages(self, conversation_id: str, keep_count: int) -> Optional[Conversation]:
        """Truncate messages to keep only the first N messages."""
        db = await self._get_db()

        try:
            prisma_conv = await db.conversation.find_unique(where={"id": conversation_id})
            if not prisma_conv:
                return None

            messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
            truncated = messages[:keep_count]

            # Recalculate tokens, including tool calls and events
            total_tokens = _estimate_effective_conversation_tokens(truncated)

            updated = await db.conversation.update(
                where={"id": conversation_id},
                data={
                    "messages": Json(truncated),
                    "totalTokens": total_tokens,
                    "updatedAt": utc_now(),
                },
                include={"user": True},
            )
            return self._prisma_conversation_to_model(updated)
        except Exception as e:
            logger.warning(f"Failed to truncate conversation: {e}")
            return None

    async def compact_conversation(
        self,
        conversation_id: str,
        compaction_index: int,
        summary: str,
        *,
        expected_message_count: Optional[int] = None,
        expected_tail_message_id: Optional[str] = None,
        expected_active_task_id: Optional[str] = None,
        snapshot_branch_kind: Optional[ConversationBranchKind] = None,
        snapshot_user_id: Optional[str] = None,
        snapshot_parent_branch_id: Optional[str] = None,
        replace_message_id: Optional[str] = None,
        replace_message_index: Optional[int] = None,
    ) -> Optional[Conversation]:
        """Insert or replace a compaction marker without removing visible history."""
        db = await self._get_db()

        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx() as tx:
                    prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not prisma_conv:
                        return None

                    active_task_id = getattr(prisma_conv, "activeTaskId", None)
                    if active_task_id and active_task_id != expected_active_task_id:
                        return None

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    if await self._has_legacy_branch_bases(tx, conversation_id):
                        await self._freeze_and_validate_branch_bases(
                            tx, conversation_id, messages, active_branch_id=getattr(prisma_conv, "activeBranchId", None)
                        )
                    replacing_marker = bool(replace_message_id) or replace_message_index is not None
                    if expected_message_count is not None:
                        if replacing_marker and len(messages) != expected_message_count:
                            return None
                        if not replacing_marker and len(messages) < expected_message_count:
                            return None
                    if replacing_marker and expected_tail_message_id is not None:
                        actual_tail_message_id = str(messages[-1].get("message_id") or "") if messages else ""
                        if actual_tail_message_id != expected_tail_message_id:
                            return None
                    resolved_compaction_index = compaction_index
                    replace_index: Optional[int] = None
                    replacement_index = -1
                    if replace_message_id:
                        replace_index = next(
                            (idx for idx, message in enumerate(messages) if str(message.get("message_id") or "") == replace_message_id),
                            None,
                        )
                    elif replace_message_index is not None and 0 <= replace_message_index < len(messages):
                        replace_index = replace_message_index

                    if replacing_marker:
                        if replace_index is None:
                            return None
                        replacement_index = replace_index
                        if messages[replace_index].get("role") != "compaction":
                            return None
                        if compaction_index < 0 or compaction_index > len(messages):
                            return None
                        resolved_compaction_index = compaction_index
                    elif expected_tail_message_id is not None:
                        expected_anchor_index = (expected_message_count - 1) if expected_message_count is not None else None
                        anchor_index = next(
                            (idx for idx, message in enumerate(messages) if str(message.get("message_id") or "") == expected_tail_message_id),
                            None,
                        )
                        if anchor_index is None:
                            return None
                        if expected_anchor_index is not None and anchor_index != expected_anchor_index:
                            return None
                        resolved_compaction_index = anchor_index + 1
                    if resolved_compaction_index < 0 or resolved_compaction_index > len(messages):
                        return None

                    compacted_at = utc_now()
                    if replacing_marker:
                        existing_marker = messages[resolved_compaction_index]
                        marker = {
                            **existing_marker,
                            "content": _sanitize_for_postgres(summary),
                        }
                    else:
                        marker = {
                            "role": "compaction",
                            "content": _sanitize_for_postgres(summary),
                            "timestamp": compacted_at.isoformat(),
                            "message_id": str(uuid.uuid4()),
                        }

                    if replacing_marker:
                        messages_without_replaced_marker = [
                            *messages[:replacement_index],
                            *messages[replacement_index + 1 :],
                        ]
                        token_insert_index = resolved_compaction_index
                        if resolved_compaction_index > replacement_index:
                            token_insert_index -= 1
                        token_insert_index = max(0, min(token_insert_index, len(messages_without_replaced_marker)))
                        updated_messages_for_tokens = [
                            *messages_without_replaced_marker[:token_insert_index],
                            marker,
                            *messages_without_replaced_marker[token_insert_index:],
                        ]
                    else:
                        updated_messages_for_tokens = [
                            *messages[:resolved_compaction_index],
                            marker,
                            *messages[resolved_compaction_index:],
                        ]
                    total_tokens = _estimate_effective_conversation_tokens(updated_messages_for_tokens)
                    active_task_clause = (
                        f"AND (active_task_id IS NULL OR active_task_id = {_sql_quote_literal(expected_active_task_id)})"
                        if expected_active_task_id
                        else "AND active_task_id IS NULL"
                    )
                    message_count_clause = ""
                    if expected_message_count is not None:
                        operator = "=" if replacing_marker else ">="
                        message_count_clause = f"AND jsonb_array_length(messages) {operator} {int(expected_message_count)}"
                    tail_clause = ""
                    if expected_message_count is not None and expected_tail_message_id is not None:
                        tail_clause = f"AND messages -> {int(expected_message_count - 1)} ->> 'message_id' = {_sql_quote_literal(expected_tail_message_id)}"
                    marker_json = _sql_jsonb_literal(marker)
                    compacted_at_literal = _sql_quote_literal(compacted_at.isoformat())

                    if snapshot_branch_kind is not None:
                        branch_kind_literal = _sql_quote_literal(snapshot_branch_kind.value)
                        inserted_branches = await tx.execute_raw(f"""
                            INSERT INTO conversation_branches (
                                id,
                                conversation_id,
                                parent_branch_id,
                                branch_point_index,
                                branch_kind,
                                preserved_messages,
                                base_messages,
                                associated_snapshot_id,
                                created_by_user_id,
                                created_at,
                                updated_at
                            )
                            SELECT
                                {_sql_quote_literal(str(uuid.uuid4()))},
                                id,
                                {_sql_quote_literal(snapshot_parent_branch_id)},
                                0,
                                {branch_kind_literal}::"ConversationBranchKind",
                                messages,
                                '[]'::jsonb,
                                NULL,
                                {_sql_quote_literal(snapshot_user_id)},
                                {compacted_at_literal}::timestamp,
                                {compacted_at_literal}::timestamp
                            FROM conversations
                            WHERE id = {_sql_quote_literal(conversation_id)}
                            {active_task_clause}
                            AND jsonb_typeof(messages) = 'array'
                            {message_count_clause}
                            {tail_clause}
                            """)
                        if inserted_branches == 0:
                            return None

                    if replacing_marker:
                        marker_guard_clause = f"AND messages -> {int(replacement_index)} ->> 'role' = 'compaction'"
                        if resolved_compaction_index == replacement_index:
                            update_expression = f"jsonb_set(messages, ARRAY[{_sql_quote_literal(str(replacement_index))}]::text[], {marker_json}, false)"
                        else:
                            target_index = resolved_compaction_index
                            if resolved_compaction_index > replacement_index:
                                target_index -= 1
                            target_index = max(0, min(target_index, len(messages) - 1))
                            without_replaced_marker_expression = f"messages - {int(replacement_index)}"
                            if target_index >= len(messages) - 1:
                                update_expression = f"({without_replaced_marker_expression}) || jsonb_build_array({marker_json})"
                            else:
                                update_expression = (
                                    f"jsonb_insert({without_replaced_marker_expression}, "
                                    f"ARRAY[{_sql_quote_literal(str(target_index))}]::text[], {marker_json}, false)"
                                )
                    elif resolved_compaction_index >= len(messages):
                        update_expression = f"messages || jsonb_build_array({marker_json})"
                        marker_guard_clause = ""
                    else:
                        update_expression = f"jsonb_insert(messages, ARRAY[{_sql_quote_literal(str(resolved_compaction_index))}]::text[], {marker_json}, false)"
                        marker_guard_clause = ""

                    updated_rows = await tx.execute_raw(f"""
                        UPDATE conversations
                        SET
                            messages = {update_expression},
                            total_tokens = {int(total_tokens)},
                            updated_at = {compacted_at_literal}::timestamp
                        WHERE id = {_sql_quote_literal(conversation_id)}
                        {active_task_clause}
                        AND jsonb_typeof(messages) = 'array'
                        {message_count_clause}
                        {tail_clause}
                        {marker_guard_clause}
                        """)
                    if updated_rows == 0:
                        raise RuntimeError("Compaction marker update affected 0 rows")

                    updated = await tx.conversation.find_unique(
                        where={"id": conversation_id},
                        include={"user": True},
                    )
                return self._prisma_conversation_to_model(updated)
        except Exception as e:
            logger.warning(f"Failed to compact conversation: {e}")
            return None

    async def update_compaction_marker_summary(
        self,
        conversation_id: str,
        summary: str,
        *,
        message_id: Optional[str] = None,
        message_index: Optional[int] = None,
    ) -> Optional[Conversation]:
        """Update one persisted compaction marker summary in a conversation."""
        db = await self._get_db()

        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx() as tx:
                    prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not prisma_conv:
                        return None

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    resolved_index: Optional[int] = None
                    if message_id:
                        resolved_index = next(
                            (idx for idx, message in enumerate(messages) if str(message.get("message_id") or "") == message_id),
                            None,
                        )
                    elif message_index is not None and 0 <= message_index < len(messages):
                        resolved_index = message_index

                    if resolved_index is None:
                        return None

                    marker = messages[resolved_index]
                    if marker.get("role") != "compaction":
                        return None

                    updated_marker = {
                        **marker,
                        "content": _sanitize_for_postgres(summary),
                    }
                    updated_messages = [*messages]
                    updated_messages[resolved_index] = updated_marker
                    total_tokens = _estimate_effective_conversation_tokens(updated_messages)
                    updated_at = utc_now()

                    message_id_clause = ""
                    if message_id:
                        message_id_clause = f"AND messages -> {int(resolved_index)} ->> 'message_id' = {_sql_quote_literal(message_id)}"
                    updated_rows = await tx.execute_raw(f"""
                        UPDATE conversations
                        SET
                            messages = jsonb_set(
                                messages,
                                ARRAY[{_sql_quote_literal(str(resolved_index))}]::text[],
                                {_sql_jsonb_literal(updated_marker)},
                                false
                            ),
                            total_tokens = {int(total_tokens)},
                            updated_at = {_sql_quote_literal(updated_at.isoformat())}::timestamp
                        WHERE id = {_sql_quote_literal(conversation_id)}
                        AND jsonb_typeof(messages) = 'array'
                        AND messages -> {int(resolved_index)} ->> 'role' = 'compaction'
                        {message_id_clause}
                        """)
                    if updated_rows == 0:
                        return None

                    updated = await tx.conversation.find_unique(
                        where={"id": conversation_id},
                        include={"user": True},
                    )
                return self._prisma_conversation_to_model(updated)
        except Exception as e:
            logger.warning(f"Failed to update compaction marker summary: {e}")
            return None

    # -------------------------------------------------------------------------
    # Conversation Branch Operations
    # -------------------------------------------------------------------------

    async def create_conversation_branch(
        self,
        conversation_id: str,
        branch_point_index: int,
        branch_kind: Optional[ConversationBranchKind] = None,
        user_id: Optional[str] = None,
        parent_branch_id: Optional[str] = None,
        associated_snapshot_id: Optional[str] = None,
    ) -> Optional[ConversationBranch]:
        """Create a branch preserving messages from branch_point_index onward.

        The preserved messages are saved in the branch record, then the
        conversation is truncated to *branch_point_index* messages.
        The conversation stays on the live path after branch creation.
        """
        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx(max_wait=_BRANCH_MUTATION_TX_MAX_WAIT, timeout=_BRANCH_MUTATION_TX_TIMEOUT) as tx:
                    prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not prisma_conv:
                        return None
                    if getattr(prisma_conv, "activeTaskId", None):
                        raise ConversationBranchMutationError("Cannot branch conversation while a chat is in progress")

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)

                    await self._freeze_and_preserve_active_branch(tx, conversation_id, messages, getattr(prisma_conv, "activeBranchId", None))

                    if branch_point_index < 0 or branch_point_index > len(messages):
                        return None

                    preserved: list[dict[str, Any]] = list(messages[branch_point_index:])

                    branch_id = str(uuid.uuid4())
                    await tx.conversationbranch.create(
                        data={
                            "id": branch_id,
                            "conversationId": conversation_id,
                            "parentBranchId": getattr(prisma_conv, "activeBranchId", None),
                            "branchPointIndex": branch_point_index,
                            "branchKind": cast(Any, branch_kind.value if branch_kind else None),
                            "preservedMessages": Json(preserved),
                            "baseMessages": Json(list(messages[:branch_point_index])),
                            "associatedSnapshotId": associated_snapshot_id,
                            "createdByUserId": user_id,
                        }
                    )

                    truncated = messages[:branch_point_index]
                    total_tokens = _estimate_effective_conversation_tokens(truncated)
                    await tx.conversation.update(
                        where={"id": conversation_id},
                        data={
                            "messages": Json(truncated),
                            "totalTokens": total_tokens,
                            "activeBranchId": None,
                            "updatedAt": utc_now(),
                        },
                    )

                    created_branch = await tx.conversationbranch.find_unique(
                        where={"id": branch_id},
                        include={"createdByUser": True},
                    )

                return self._prisma_branch_to_model(created_branch)
        except ConversationBranchMutationError:
            raise
        except Exception as e:
            logger.warning(
                "Failed to create conversation branch for conversation=%s branch_point=%s: %s: %s",
                conversation_id,
                branch_point_index,
                type(e).__name__,
                e,
            )
            return None

    async def create_conversation_snapshot_branch(
        self,
        conversation_id: str,
        branch_point_index: int,
        branch_kind: Optional[ConversationBranchKind] = None,
        user_id: Optional[str] = None,
        parent_branch_id: Optional[str] = None,
        associated_snapshot_id: Optional[str] = None,
    ) -> Optional[ConversationBranch]:
        """Create a branch preserving messages from branch_point_index onward without truncating the live conversation."""
        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx(max_wait=_BRANCH_MUTATION_TX_MAX_WAIT, timeout=_BRANCH_MUTATION_TX_TIMEOUT) as tx:
                    prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not prisma_conv:
                        return None
                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    if await self._has_legacy_branch_bases(tx, conversation_id):
                        await self._freeze_and_validate_branch_bases(
                            tx, conversation_id, messages, active_branch_id=getattr(prisma_conv, "activeBranchId", None)
                        )
                    if branch_point_index < 0 or branch_point_index > len(messages):
                        return None
                    created = await tx.conversationbranch.create(
                        data={
                            "id": str(uuid.uuid4()),
                            "conversationId": conversation_id,
                            "parentBranchId": getattr(prisma_conv, "activeBranchId", None),
                            "branchPointIndex": branch_point_index,
                            "branchKind": cast(Any, branch_kind.value if branch_kind else None),
                            "preservedMessages": Json(list(messages[branch_point_index:])),
                            "baseMessages": Json(list(messages[:branch_point_index])),
                            "associatedSnapshotId": associated_snapshot_id,
                            "createdByUserId": user_id,
                        },
                        include={"createdByUser": True},
                    )
                return self._prisma_branch_to_model(created)
        except ConversationBranchMutationError:
            raise
        except Exception as e:
            logger.warning(
                "Failed to create conversation snapshot branch for conversation=%s branch_point=%s: %s: %s",
                conversation_id,
                branch_point_index,
                type(e).__name__,
                e,
            )
            return None

    async def switch_conversation_branch(
        self,
        conversation_id: str,
        branch_id: str,
    ) -> Optional[Conversation]:
        """Switch using immutable branch prefixes, preserving the source first."""
        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx(max_wait=_BRANCH_MUTATION_TX_MAX_WAIT, timeout=_BRANCH_MUTATION_TX_TIMEOUT) as tx:
                    prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not prisma_conv:
                        return None
                    if getattr(prisma_conv, "activeTaskId", None):
                        raise ConversationBranchMutationError("Cannot switch branches while a chat is in progress")

                    current_branch_id = getattr(prisma_conv, "activeBranchId", None)
                    if current_branch_id == branch_id:
                        return self._prisma_conversation_to_model(prisma_conv)

                    target_branch = await tx.conversationbranch.find_unique(where={"id": branch_id})
                    if not target_branch or target_branch.conversationId != conversation_id:
                        return None

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    if await self._has_legacy_branch_bases(tx, conversation_id):
                        branches = await self._freeze_and_validate_branch_bases(tx, conversation_id, messages, active_branch_id=current_branch_id)
                        target_row, target_base, target_preserved = branches[branch_id]
                    else:
                        target_row = target_branch
                        target_base, target_preserved = self._validated_branch_payload(target_row)
                        branches = {branch_id: (target_row, target_base, target_preserved)}
                    source_row: Any = None
                    source_point: Optional[int] = None
                    source_parent_id: Optional[str] = None
                    if current_branch_id:
                        source_row = await tx.conversationbranch.find_unique(where={"id": current_branch_id})
                        if not source_row or getattr(source_row, "conversationId", None) != conversation_id:
                            raise ConversationBranchMutationError("Conversation has a stale active branch")
                        if getattr(source_row, "baseMessages", None) is not None:
                            self._validated_branch_payload(source_row)
                        source_point = int(getattr(source_row, "branchPointIndex", -1))
                        if source_point < 0 or source_point > len(messages):
                            raise ConversationBranchMutationError("Active branch has a short prefix")
                        source_parent_id = getattr(source_row, "parentBranchId", None)
                        await tx.conversationbranch.update(
                            where={"id": source_row.id},
                            data={
                                "baseMessages": Json(list(messages[:source_point])),
                                "preservedMessages": Json(list(messages[source_point:])),
                                "updatedAt": utc_now(),
                            },
                        )

                    target_group = (getattr(target_row, "parentBranchId", None), int(target_row.branchPointIndex))
                    source_group = (source_parent_id, source_point) if source_row else None
                    if source_group is None or source_group != target_group:
                        # Current is only an alternative when moving between groups.
                        # Its own immutable base records the outgoing view; it is
                        # never merged with a same-group row whose prefix differs.
                        current_point = min(target_group[1], len(messages))
                        current_base = list(messages[:current_point])
                        current_suffix = list(messages[current_point:])
                        candidates = await tx.conversationbranch.find_many(
                            where=cast(
                                Any,
                                {
                                    "conversationId": conversation_id,
                                    "parentBranchId": target_group[0],
                                    "branchPointIndex": current_point,
                                    "branchKind": None,
                                },
                            )
                        )
                        # Saved Current rows are immutable alternatives.  Only
                        # the active source may be updated above; an inactive
                        # Current with the same prefix can still have a
                        # distinct suffix.  Reuse is therefore read-only and
                        # requires the complete outgoing view to match.
                        exact_outgoing = next(
                            (row for row in candidates if self._validated_branch_payload(row) == (current_base, current_suffix)),
                            None,
                        )
                        if exact_outgoing is None:
                            await tx.conversationbranch.create(
                                data={
                                    "id": str(uuid.uuid4()),
                                    "conversationId": conversation_id,
                                    "parentBranchId": target_group[0],
                                    "branchPointIndex": current_point,
                                    "branchKind": None,
                                    "createdByUserId": getattr(prisma_conv, "userId", None),
                                    "baseMessages": Json(current_base),
                                    "preservedMessages": Json(current_suffix),
                                }
                            )

                    new_messages = target_base + target_preserved
                    total_tokens = _estimate_effective_conversation_tokens(new_messages)

                    updated = await tx.conversation.update(
                        where={"id": conversation_id},
                        data={
                            "messages": Json(new_messages),
                            "totalTokens": total_tokens,
                            "activeBranchId": branch_id,
                            "updatedAt": utc_now(),
                        },
                        include={"user": True},
                    )

                return self._prisma_conversation_to_model(updated)
        except ConversationBranchMutationError:
            raise
        except Exception:
            logger.exception("Failed to switch conversation branch for conversation=%s branch=%s", conversation_id, branch_id)
            raise

    @staticmethod
    def _locate_visualization_event_in_messages(
        messages: List[dict[str, Any]],
        *,
        message_id: Optional[str],
        message_index: Optional[int],
        event_index: int,
        expected_tool: Optional[str] = None,
    ) -> tuple[Optional[int], Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        target_index: Optional[int] = None
        if message_id:
            for idx, message in enumerate(messages):
                if str(message.get("message_id") or "") == message_id:
                    target_index = idx
                    break
        if target_index is None and message_index is not None:
            if 0 <= message_index < len(messages):
                target_index = message_index
        if target_index is None:
            return None, None, None

        target_message = messages[target_index]
        if target_message.get("role") != "assistant":
            return None, None, None
        events = target_message.get("events")
        if not isinstance(events, list) or event_index < 0 or event_index >= len(events):
            return None, None, None
        target_event = events[event_index]
        if not isinstance(target_event, dict) or target_event.get("type") != "tool":
            return None, None, None
        if expected_tool and target_event.get("tool") != expected_tool:
            return None, None, None
        return target_index, target_message, target_event

    @staticmethod
    def _visualization_branch_where(
        conversation_id: str,
        *,
        message_id: Optional[str],
        message_index: int,
        event_index: int,
        tool_name: str,
    ) -> Any:
        where: dict[str, Any] = {
            "conversationId": conversation_id,
            "messageIndex": message_index,
            "eventIndex": event_index,
            "toolName": tool_name,
        }
        if message_id:
            where["messageId"] = message_id
        return where

    async def create_visualization_refresh_version(
        self,
        conversation_id: str,
        *,
        message_id: Optional[str],
        message_index: Optional[int],
        event_index: int,
        new_output: str,
        expected_tool: str,
        user_id: Optional[str] = None,
    ) -> tuple[Optional[Conversation], list[VisualizationBranchSummary], Optional[str]]:
        """Store a new version for one visualization and make it active."""
        if event_index < 0:
            return None, [], None
        if not message_id and message_index is None:
            return None, [], None

        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx() as tx:
                    prisma_conv = await tx.conversation.find_unique(
                        where={"id": conversation_id},
                        include={"user": True},
                    )
                    if not prisma_conv:
                        return None, [], None

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    target_index, target_message, target_event = self._locate_visualization_event_in_messages(
                        messages,
                        message_id=message_id,
                        message_index=message_index,
                        event_index=event_index,
                        expected_tool=expected_tool,
                    )
                    if target_index is None or not target_message or not target_event:
                        return None, [], None

                    current_output = target_event.get("output")
                    if not isinstance(current_output, str) or not current_output.strip():
                        return None, [], None

                    resolved_message_id = str(target_message.get("message_id") or message_id or "").strip() or None
                    branch_where = self._visualization_branch_where(
                        conversation_id,
                        message_id=resolved_message_id,
                        message_index=target_index,
                        event_index=event_index,
                        tool_name=expected_tool,
                    )
                    existing_branches = await tx.conversationvisualizationbranch.find_many(
                        where=branch_where,
                        order=[{"sequence": "asc"}],
                        include={"createdByUser": True},
                    )
                    next_sequence = max((int(getattr(branch, "sequence", 0) or 0) for branch in existing_branches), default=0) + 1

                    if not existing_branches:
                        await tx.conversationvisualizationbranch.create(
                            data={
                                "id": str(uuid.uuid4()),
                                "conversationId": conversation_id,
                                "messageId": resolved_message_id,
                                "messageIndex": target_index,
                                "eventIndex": event_index,
                                "toolName": expected_tool,
                                "sequence": next_sequence,
                                "output": current_output,
                                "active": False,
                                "createdByUserId": user_id,
                            }
                        )
                        next_sequence += 1

                    await tx.conversationvisualizationbranch.update_many(
                        where=branch_where,
                        data={"active": False},
                    )
                    created_branch = await tx.conversationvisualizationbranch.create(
                        data={
                            "id": str(uuid.uuid4()),
                            "conversationId": conversation_id,
                            "messageId": resolved_message_id,
                            "messageIndex": target_index,
                            "eventIndex": event_index,
                            "toolName": expected_tool,
                            "sequence": next_sequence,
                            "output": new_output,
                            "active": True,
                            "createdByUserId": user_id,
                        }
                    )

                    refreshed_messages = json.loads(json.dumps(messages, default=str))
                    refreshed_events = refreshed_messages[target_index].get("events")
                    if not isinstance(refreshed_events, list):
                        return None, [], None
                    refreshed_event = refreshed_events[event_index]
                    if not isinstance(refreshed_event, dict):
                        return None, [], None
                    refreshed_event["output"] = new_output

                    total_tokens = _estimate_effective_conversation_tokens(refreshed_messages)
                    updated = await tx.conversation.update(
                        where={"id": conversation_id},
                        data={
                            "messages": Json(refreshed_messages),
                            "totalTokens": total_tokens,
                            "updatedAt": utc_now(),
                        },
                        include={"user": True},
                    )
                    branches = await tx.conversationvisualizationbranch.find_many(
                        where=branch_where,
                        order=[{"sequence": "asc"}],
                        include={"createdByUser": True},
                    )

                return (
                    self._prisma_conversation_to_model(updated),
                    [self._prisma_visualization_branch_to_summary(branch) for branch in branches],
                    getattr(created_branch, "id", None),
                )
        except Exception as e:
            logger.warning(f"Failed to refresh visualization version: {e}")
            return None, [], None

    async def get_visualization_branches(
        self,
        conversation_id: str,
        *,
        message_id: Optional[str],
        message_index: Optional[int],
        event_index: int,
        expected_tool: str,
    ) -> list[VisualizationBranchSummary]:
        """List stored versions for one chart/datatable event."""
        if event_index < 0:
            return []
        if not message_id and message_index is None:
            return []

        conversation = await self.get_conversation(conversation_id)
        if not conversation:
            return []
        target_index: Optional[int] = None
        resolved_message_id = message_id
        if message_id:
            for idx, message in enumerate(conversation.messages):
                if message.message_id == message_id:
                    target_index = idx
                    resolved_message_id = message.message_id
                    break
        if target_index is None and message_index is not None:
            if 0 <= message_index < len(conversation.messages):
                target_index = message_index
                resolved_message_id = conversation.messages[message_index].message_id or message_id
        if target_index is None:
            return []

        db = await self._get_db()
        try:
            where = self._visualization_branch_where(
                conversation_id,
                message_id=resolved_message_id,
                message_index=target_index,
                event_index=event_index,
                tool_name=expected_tool,
            )
            branches = await db.conversationvisualizationbranch.find_many(
                where=where,
                order=[{"sequence": "asc"}],
                include={"createdByUser": True},
            )
            return [self._prisma_visualization_branch_to_summary(branch) for branch in branches]
        except Exception as e:
            logger.warning(f"Failed to list visualization branches: {e}")
            return []

    async def switch_visualization_branch(
        self,
        conversation_id: str,
        branch_id: str,
    ) -> tuple[Optional[Conversation], list[VisualizationBranchSummary], Optional[str], Optional[str]]:
        """Activate a stored visualization version and update only that event output."""
        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx() as tx:
                    branch = await tx.conversationvisualizationbranch.find_unique(
                        where={"id": branch_id},
                    )
                    if not branch or getattr(branch, "conversationId", None) != conversation_id:
                        return None, [], None, None

                    prisma_conv = await tx.conversation.find_unique(
                        where={"id": conversation_id},
                        include={"user": True},
                    )
                    if not prisma_conv:
                        return None, [], None, None

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    target_index, _target_message, target_event = self._locate_visualization_event_in_messages(
                        messages,
                        message_id=getattr(branch, "messageId", None),
                        message_index=getattr(branch, "messageIndex", None),
                        event_index=int(getattr(branch, "eventIndex", -1)),
                        expected_tool=getattr(branch, "toolName", None),
                    )
                    if target_index is None or not target_event:
                        return None, [], None, None

                    output = str(getattr(branch, "output", "") or "")
                    if not output.strip():
                        return None, [], None, None

                    refreshed_messages = json.loads(json.dumps(messages, default=str))
                    refreshed_events = refreshed_messages[target_index].get("events")
                    if not isinstance(refreshed_events, list):
                        return None, [], None, None
                    refreshed_event = refreshed_events[int(getattr(branch, "eventIndex", -1))]
                    if not isinstance(refreshed_event, dict):
                        return None, [], None, None
                    refreshed_event["output"] = output

                    branch_where = self._visualization_branch_where(
                        conversation_id,
                        message_id=getattr(branch, "messageId", None),
                        message_index=int(getattr(branch, "messageIndex", target_index)),
                        event_index=int(getattr(branch, "eventIndex", -1)),
                        tool_name=str(getattr(branch, "toolName", "") or ""),
                    )
                    await tx.conversationvisualizationbranch.update_many(
                        where=branch_where,
                        data={"active": False},
                    )
                    await tx.conversationvisualizationbranch.update(
                        where={"id": branch_id},
                        data={"active": True},
                    )

                    total_tokens = _estimate_effective_conversation_tokens(refreshed_messages)
                    updated = await tx.conversation.update(
                        where={"id": conversation_id},
                        data={
                            "messages": Json(refreshed_messages),
                            "totalTokens": total_tokens,
                            "updatedAt": utc_now(),
                        },
                        include={"user": True},
                    )
                    branches = await tx.conversationvisualizationbranch.find_many(
                        where=branch_where,
                        order=[{"sequence": "asc"}],
                        include={"createdByUser": True},
                    )

                return (
                    self._prisma_conversation_to_model(updated),
                    [self._prisma_visualization_branch_to_summary(item) for item in branches],
                    branch_id,
                    output,
                )
        except Exception as e:
            logger.warning(f"Failed to switch visualization branch: {e}")
            return None, [], None, None

    async def get_conversation_branches(
        self,
        conversation_id: str,
    ) -> List[ConversationBranchSummary]:
        """List all branches for a conversation, grouped by branch point."""
        db = await self._get_db()
        try:
            rows = await db.query_raw(f"""
                SELECT
                    cb.id,
                    cb.conversation_id,
                    cb.parent_branch_id,
                    cb.branch_point_index,
                    cb.branch_kind,
                    CASE WHEN jsonb_typeof(cb.preserved_messages) = 'array'
                         THEN jsonb_array_length(cb.preserved_messages) ELSE 0 END AS message_count,
                    cb.associated_snapshot_id,
                    cb.created_by_user_id,
                    u.username AS created_by_username,
                    cb.created_at
                FROM conversation_branches cb
                LEFT JOIN users u ON u.id = cb.created_by_user_id
                WHERE cb.conversation_id = {_sql_quote_literal(conversation_id)}
                ORDER BY cb.created_at ASC, cb.id ASC
            """)
            return [
                ConversationBranchSummary(
                    id=str(row.get("id") or ""),
                    conversation_id=str(row.get("conversation_id") or ""),
                    parent_branch_id=row.get("parent_branch_id"),
                    branch_point_index=int(row.get("branch_point_index") or 0),
                    branch_kind=row.get("branch_kind"),
                    message_count=int(row.get("message_count") or 0),
                    associated_snapshot_id=row.get("associated_snapshot_id"),
                    created_by_user_id=row.get("created_by_user_id"),
                    created_by_username=row.get("created_by_username"),
                    created_at=cast(datetime, row.get("created_at")),
                )
                for row in rows
            ]
        except Exception as e:
            logger.warning(f"Failed to list conversation branches: {e}")
            raise

    async def get_conversation_active_branch_id(self, conversation_id: str) -> Optional[str]:
        """Fetch only the active branch pointer without materializing messages."""
        db = await self._get_db()
        rows = await db.query_raw(f"SELECT active_branch_id FROM conversations WHERE id = {_sql_quote_literal(conversation_id)}")
        if not rows:
            return None
        value = rows[0].get("active_branch_id")
        return str(value) if value else None

    async def release_conversation_branch(
        self,
        conversation_id: str,
    ) -> Optional[Conversation]:
        """Release the active branch: stash current downstream back into it
        and return the conversation to the live (pre-branch) view.

        Used by the UI "Current" option in the branch nav so users can
        toggle between the restored state and the post-delete/live state
        without having to refresh or hunt for the original branch_id.
        """
        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx(max_wait=_BRANCH_MUTATION_TX_MAX_WAIT, timeout=_BRANCH_MUTATION_TX_TIMEOUT) as tx:
                    prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not prisma_conv:
                        return None
                    if getattr(prisma_conv, "activeTaskId", None):
                        raise ConversationBranchMutationError("Cannot release a branch while a chat is in progress")

                    active_branch_id = getattr(prisma_conv, "activeBranchId", None)
                    if not active_branch_id:
                        return self._prisma_conversation_to_model(prisma_conv)

                    messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                    if await self._has_legacy_branch_bases(tx, conversation_id):
                        branches = await self._freeze_and_validate_branch_bases(tx, conversation_id, messages, active_branch_id=active_branch_id)
                    else:
                        row = await tx.conversationbranch.find_unique(where={"id": active_branch_id})
                        if not row or getattr(row, "conversationId", None) != conversation_id:
                            raise ConversationBranchMutationError("Conversation has a stale active branch")
                        base, suffix = self._validated_branch_payload(row)
                        branches = {str(active_branch_id): (row, base, suffix)}
                    active = branches.get(str(active_branch_id))
                    if active is None:
                        raise ConversationBranchMutationError("Conversation has a stale active branch")
                    active_row, active_base, _active_suffix = active
                    branch_point = int(getattr(active_row, "branchPointIndex", -1))
                    if branch_point < 0 or branch_point > len(messages):
                        raise ConversationBranchMutationError("Active branch has a short prefix")
                    await tx.conversationbranch.update(
                        where={"id": active_row.id},
                        data={
                            "baseMessages": Json(list(messages[:branch_point])),
                            "preservedMessages": Json(list(messages[branch_point:])),
                            "updatedAt": utc_now(),
                        },
                    )
                    if getattr(active_row, "branchKind", None) is None:
                        updated = await tx.conversation.update(
                            where={"id": conversation_id},
                            data={"activeBranchId": None, "updatedAt": utc_now()},
                            include={"user": True},
                        )
                        return self._prisma_conversation_to_model(updated)
                    candidate_rows = await tx.conversationbranch.find_many(
                        where=cast(
                            Any,
                            {
                                "conversationId": conversation_id,
                                "parentBranchId": getattr(active_row, "parentBranchId", None),
                                "branchPointIndex": branch_point,
                                "branchKind": None,
                            },
                        )
                    )
                    current_candidates = [(row, *self._validated_branch_payload(row)) for row in candidate_rows if row.id != active_row.id]
                    exact_current = [item for item in current_candidates if item[1] == active_base]
                    candidates = exact_current or current_candidates

                    def current_order_key(item: tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]) -> tuple[float, float, str]:
                        row = item[0]
                        updated_at = getattr(row, "updatedAt", None) or getattr(row, "createdAt", None)
                        created_at = getattr(row, "createdAt", None)
                        return (
                            updated_at.timestamp() if isinstance(updated_at, datetime) else float("-inf"),
                            created_at.timestamp() if isinstance(created_at, datetime) else float("-inf"),
                            str(row.id),
                        )

                    current = max(
                        candidates,
                        key=current_order_key,
                        default=None,
                    )
                    if current:
                        current_row, current_base, current_suffix = current
                        new_messages = current_base + current_suffix
                        total_tokens = _estimate_effective_conversation_tokens(new_messages)
                        updated = await tx.conversation.update(
                            where={"id": conversation_id},
                            data={
                                "messages": Json(new_messages),
                                "totalTokens": total_tokens,
                                "activeBranchId": current_row.id,
                                "updatedAt": utc_now(),
                            },
                            include={"user": True},
                        )
                        return self._prisma_conversation_to_model(updated)

                    # Legacy conversations may not yet have a Current sibling.
                    truncated = active_base
                    total_tokens = _estimate_effective_conversation_tokens(truncated)
                    updated = await tx.conversation.update(
                        where={"id": conversation_id},
                        data={
                            "messages": Json(truncated),
                            "totalTokens": total_tokens,
                            "activeBranchId": None,
                            "updatedAt": utc_now(),
                        },
                        include={"user": True},
                    )

                return self._prisma_conversation_to_model(updated)
        except ConversationBranchMutationError:
            raise
        except Exception:
            logger.exception("Failed to release conversation branch for conversation=%s", conversation_id)
            raise

    async def delete_conversation_branch(
        self,
        conversation_id: str,
        branch_id: str,
    ) -> bool:
        """Delete a branch. If it's the active branch, clear active_branch_id."""
        db = await self._get_db()
        try:
            async with self._get_conversation_branch_lock(conversation_id):
                async with db.tx() as tx:
                    conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                    if not conv:
                        return False
                    if getattr(conv, "activeTaskId", None):
                        raise ConversationBranchMutationError("Cannot delete a branch while a chat is in progress")
                    branch = await tx.conversationbranch.find_unique(where={"id": branch_id})
                    if not branch or branch.conversationId != conversation_id:
                        return False
                    child = await tx.conversationbranch.find_first(where={"conversationId": conversation_id, "parentBranchId": branch_id})
                    if child:
                        raise ConversationBranchMutationError("Cannot delete a branch that has child branches")
                    if getattr(conv, "activeBranchId", None) == branch_id:
                        await tx.conversation.update(
                            where={"id": conversation_id},
                            data={
                                "activeBranchId": None,
                                "updatedAt": utc_now(),
                            },
                        )

                    await tx.conversationbranch.delete(where={"id": branch_id})

                return True
        except ConversationBranchMutationError:
            raise
        except Exception as e:
            logger.warning(f"Failed to delete conversation branch: {e}")
            return False

    # -------------------------------------------------------------------------
    # Per-Message Snapshot Link Operations
    # -------------------------------------------------------------------------

    async def upsert_message_snapshot_link(
        self,
        *,
        conversation_id: str,
        workspace_id: str,
        message_id: str,
        snapshot_id: str,
        restore_message_count: int,
    ) -> bool:
        """Upsert a (conversation_id, message_id) → snapshot link.

        Latest write wins: if a prior link exists for the same
        (conversation_id, message_id), it is replaced.
        Returns True on success, False on failure.
        """
        if not message_id or not snapshot_id or restore_message_count < 0:
            return False
        db = await self._get_db()
        try:
            now = utc_now()
            await db.conversationmessagesnapshotlink.upsert(
                where={
                    "conversationId_messageId": {
                        "conversationId": conversation_id,
                        "messageId": message_id,
                    }
                },
                data=cast(
                    Any,
                    {
                        "create": {
                            "id": str(uuid.uuid4()),
                            "conversationId": conversation_id,
                            "workspaceId": workspace_id,
                            "messageId": message_id,
                            "snapshotId": snapshot_id,
                            "restoreMessageCount": restore_message_count,
                        },
                        "update": {
                            "snapshotId": snapshot_id,
                            "restoreMessageCount": restore_message_count,
                            "workspaceId": workspace_id,
                            "updatedAt": now,
                        },
                    },
                ),
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to upsert message snapshot link: {e}")
            return False

    async def get_message_snapshot_link(self, conversation_id: str, message_id: str) -> Optional[dict[str, Any]]:
        """Look up a single link by (conversation_id, message_id)."""
        if not message_id:
            return None
        db = await self._get_db()
        try:
            link = await db.conversationmessagesnapshotlink.find_unique(
                where={
                    "conversationId_messageId": {
                        "conversationId": conversation_id,
                        "messageId": message_id,
                    }
                }
            )
        except Exception as e:
            logger.warning(f"Failed to fetch message snapshot link: {e}")
            return None
        if not link:
            return None
        return {
            "id": link.id,
            "snapshot_id": link.snapshotId,
            "workspace_id": link.workspaceId,
            "restore_message_count": link.restoreMessageCount,
            "created_at": link.createdAt,
            "updated_at": link.updatedAt,
        }

    async def get_message_snapshot_links_for_conversation(
        self, conversation_id: str, *, message_ids: list[str] | None = None
    ) -> dict[str, MessageSnapshotRestore]:
        """Return links keyed by message_id for one conversation."""
        if message_ids is not None and not message_ids:
            return {}
        db = await self._get_db()
        try:
            links = await db.conversationmessagesnapshotlink.find_many(
                where={"conversationId": conversation_id} if message_ids is None else {"conversationId": conversation_id, "messageId": {"in": message_ids}}
            )
        except Exception as e:
            logger.warning(f"Failed to list message snapshot links: {e}")
            return {}
        out: dict[str, MessageSnapshotRestore] = {}
        for link in links:
            out[link.messageId] = MessageSnapshotRestore(
                snapshot_id=link.snapshotId,
                restore_message_count=link.restoreMessageCount,
                created_at=link.updatedAt or link.createdAt,
            )
        return out

    async def attach_message_snapshot_links(self, conversation: Optional[Conversation]) -> Optional[Conversation]:
        """Decorate each message with its snapshot_restore metadata when present."""
        if conversation is None or not conversation.messages:
            return conversation
        try:
            links = await self.get_message_snapshot_links_for_conversation(conversation.id)
        except Exception:
            return conversation
        if not links:
            return conversation
        for msg in conversation.messages:
            if msg.message_id and msg.message_id in links:
                msg.snapshot_restore = links[msg.message_id]
        return conversation

    async def attach_message_snapshot_links_many(self, conversations: list[Conversation]) -> list[Conversation]:
        """Decorate a list of conversations with snapshot link metadata."""
        decorated: list[Conversation] = []
        for conversation in conversations:
            decorated.append(await self.attach_message_snapshot_links(conversation) or conversation)
        return decorated

    async def attach_child_conversation_ids_many(self, conversations: list[Conversation]) -> list[Conversation]:
        """Attach child subagent conversation IDs to parent conversation rows."""
        parent_ids = [conversation.id for conversation in conversations if not conversation.parent_conversation_id]
        if not parent_ids:
            return conversations

        child_ids_by_parent = await self.get_subagent_conversation_ids_by_parent(parent_ids)

        for conversation in conversations:
            conversation.subagent_conversation_ids = child_ids_by_parent.get(conversation.id, [])
        return conversations

    async def link_assistant_snapshot_tool_calls(
        self,
        conversation: Optional[Conversation],
        workspace_id: Optional[str],
    ) -> None:
        """Inspect the most recently persisted assistant message for
        ``create_userspace_snapshot`` tool calls and upsert a per-message
        snapshot link (latest snapshot in the turn wins).

        Best-effort: silently ignores parse/DB errors so chat persistence
        is never blocked.
        """
        if not conversation or not workspace_id or not conversation.messages:
            return
        last_msg = conversation.messages[-1]
        if last_msg.role != "assistant" or not last_msg.message_id or not last_msg.events:
            return
        snapshot_ids: list[str] = []
        for event in last_msg.events:
            if not isinstance(event, dict):
                continue
            if event.get("type") != "tool_end":
                continue
            if event.get("tool") != "create_userspace_snapshot":
                continue
            output = event.get("output")
            if not isinstance(output, str):
                continue
            try:
                payload = json.loads(output)
            except (TypeError, ValueError):
                continue
            snap = payload.get("snapshot") if isinstance(payload, dict) else None
            if isinstance(snap, dict):
                snap_id = snap.get("id")
                if isinstance(snap_id, str) and snap_id:
                    snapshot_ids.append(snap_id)
        if not snapshot_ids:
            return
        # Anchor on the assistant message; restore excludes that reply
        # ("before assistant reply" semantics).
        keep_count = max(len(conversation.messages) - 1, 0)
        await self.upsert_message_snapshot_link(
            conversation_id=conversation.id,
            workspace_id=workspace_id,
            message_id=last_msg.message_id,
            snapshot_id=snapshot_ids[-1],
            restore_message_count=keep_count,
        )

    def _prisma_branch_to_model(self, prisma_branch: Any) -> Optional[ConversationBranch]:
        """Convert Prisma ConversationBranch to Pydantic model."""
        if not prisma_branch:
            return None
        preserved_raw = prisma_branch.preservedMessages if prisma_branch.preservedMessages else []
        preserved_messages = self._parse_messages_json(preserved_raw)
        return ConversationBranch(
            id=prisma_branch.id,
            conversation_id=prisma_branch.conversationId,
            parent_branch_id=getattr(prisma_branch, "parentBranchId", None),
            branch_point_index=prisma_branch.branchPointIndex,
            branch_kind=getattr(prisma_branch, "branchKind", None),
            preserved_messages=preserved_messages,
            associated_snapshot_id=getattr(prisma_branch, "associatedSnapshotId", None),
            created_by_user_id=getattr(prisma_branch, "createdByUserId", None),
            created_at=prisma_branch.createdAt,
            updated_at=prisma_branch.updatedAt,
        )

    def _prisma_branch_to_summary(self, prisma_branch: Any) -> ConversationBranchSummary:
        """Convert Prisma ConversationBranch to lightweight summary."""
        preserved_raw = prisma_branch.preservedMessages if prisma_branch.preservedMessages else []
        message_count = len(preserved_raw) if isinstance(preserved_raw, list) else 0
        user = getattr(prisma_branch, "createdByUser", None)
        return ConversationBranchSummary(
            id=prisma_branch.id,
            conversation_id=prisma_branch.conversationId,
            parent_branch_id=getattr(prisma_branch, "parentBranchId", None),
            branch_point_index=prisma_branch.branchPointIndex,
            branch_kind=getattr(prisma_branch, "branchKind", None),
            message_count=message_count,
            associated_snapshot_id=getattr(prisma_branch, "associatedSnapshotId", None),
            created_by_user_id=getattr(prisma_branch, "createdByUserId", None),
            created_by_username=getattr(user, "username", None) if user else None,
            created_at=prisma_branch.createdAt,
        )

    def _prisma_visualization_branch_to_summary(self, prisma_branch: Any) -> VisualizationBranchSummary:
        """Convert Prisma ConversationVisualizationBranch to lightweight summary."""
        user = getattr(prisma_branch, "createdByUser", None)
        return VisualizationBranchSummary(
            id=prisma_branch.id,
            conversation_id=prisma_branch.conversationId,
            message_id=getattr(prisma_branch, "messageId", None),
            message_index=prisma_branch.messageIndex,
            event_index=prisma_branch.eventIndex,
            tool_name=prisma_branch.toolName,
            sequence=prisma_branch.sequence,
            active=bool(getattr(prisma_branch, "active", False)),
            created_by_user_id=getattr(prisma_branch, "createdByUserId", None),
            created_by_username=getattr(user, "username", None) if user else None,
            created_at=prisma_branch.createdAt,
        )

    def _parse_messages_json(self, messages_data: Any) -> List[ChatMessage]:
        """Parse a JSON messages array into ChatMessage list (reuses _prisma_conversation_to_model logic)."""
        if not messages_data:
            return []
        result: List[ChatMessage] = []
        for m in _normalize_message_payloads(messages_data):
            events = None
            if "events" in m and m["events"]:
                events = _normalize_message_events(m["events"])
            else:
                events = _synthesize_events_from_legacy_message(m)
            tool_calls = _extract_tool_calls_from_events(events)
            if tool_calls is None and "tool_calls" in m and m["tool_calls"]:
                tool_calls = [
                    ToolCallRecord(
                        tool=tc.get("tool", ""),
                        input=tc.get("input"),
                        output=tc.get("output"),
                        connection=tc.get("connection"),
                        presentation=normalize_tool_presentation(
                            str(tc.get("tool", "")),
                            cast(Optional[dict[str, Any]], tc.get("connection")),
                            cast(Optional[dict[str, Any]], tc.get("presentation")),
                        ),
                        mcp=tc.get("mcp"),
                    )
                    for tc in m["tool_calls"]
                    if isinstance(tc, dict)
                ]
            result.append(
                ChatMessage(
                    role=m.get("role", "user"),
                    content=m.get("content", ""),
                    timestamp=(parse_utc_iso_datetime(m["timestamp"]) if "timestamp" in m else utc_now()),
                    message_id=m.get("message_id"),
                    tool_calls=tool_calls,
                    events=events,
                )
            )
        return result

    async def check_conversation_access(
        self,
        conversation_id: str,
        user_id: Optional[str],
        is_admin: bool = False,
        workspace_id: Optional[str] = None,
    ) -> bool:
        """
        Check if user has access to a conversation.

        Args:
            conversation_id: The conversation ID to check
            user_id: The user's ID (None if not authenticated)
            is_admin: Whether the user is an admin (admins can access all)

        Returns:
            True if user has access, False otherwise
        """
        db = await self._get_db()
        quoted_conversation_id = _sql_quote_literal(conversation_id)
        conversation_rows = await db.query_raw(f"SELECT c.user_id, c.workspace_id FROM conversations c WHERE c.id = {quoted_conversation_id}")
        if not conversation_rows:
            return False

        conversation_row = conversation_rows[0]
        conversation_user_id = conversation_row.get("user_id")
        if conversation_user_id is not None:
            conversation_user_id = str(conversation_user_id)
        conversation_workspace_id = conversation_row.get("workspace_id")
        if conversation_workspace_id is not None:
            conversation_workspace_id = str(conversation_workspace_id)

        if workspace_id is not None:
            if conversation_workspace_id != workspace_id:
                return False
        elif conversation_workspace_id is not None:
            return False

        if is_admin:
            return True

        if not user_id:
            return False

        if conversation_workspace_id:
            workspace_rows = await db.query_raw(
                f"""
                SELECT
                    w.owner_user_id,
                    EXISTS(
                        SELECT 1 FROM workspace_members wm
                        WHERE wm.workspace_id = w.id AND wm.user_id = {_sql_quote_literal(user_id)}
                    ) AS is_member
                FROM workspaces w
                WHERE w.id = {_sql_quote_literal(conversation_workspace_id)}
                """
            )
            if not workspace_rows:
                return False

            workspace_row = workspace_rows[0]
            workspace_owner_user_id = workspace_row.get("owner_user_id")
            if workspace_owner_user_id is not None:
                workspace_owner_user_id = str(workspace_owner_user_id)

            if workspace_owner_user_id == user_id:
                return True

            return bool(workspace_row.get("is_member"))

        # Allow access if conversation has no owner (legacy) or matches user
        if conversation_user_id is None or conversation_user_id == user_id:
            return True

        member_rows = await db.query_raw(
            f"""
            SELECT 1 AS present
            FROM conversation_members cm
            WHERE cm.conversation_id = {quoted_conversation_id}
              AND cm.user_id = {_sql_quote_literal(user_id)}
            LIMIT 1
            """
        )
        return bool(member_rows)

    async def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation."""
        db = await self._get_db()

        try:
            await db.conversation.delete(where={"id": conversation_id})
            logger.info(f"Deleted conversation {conversation_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete conversation {conversation_id}: {e}")
            return False

    async def delete_workspace_conversations(self, workspace_id: str) -> int:
        """Delete all conversations linked to a workspace and return delete count."""
        db = await self._get_db()

        try:
            deleted = await db.conversation.delete_many(where={"workspaceId": workspace_id})
            count = getattr(deleted, "count", 0)
            logger.info("Deleted %s conversations for workspace %s", count, workspace_id)
            return int(count)
        except Exception as e:
            logger.warning(
                "Failed to delete conversations for workspace %s: %s",
                workspace_id,
                e,
            )
            return 0

    def _prisma_conversation_to_model(self, prisma_conv: Any) -> Conversation:
        """Convert Prisma Conversation to Pydantic model."""
        # Parse messages from JSON
        messages_data = _normalize_message_payloads(prisma_conv.messages)
        total_tokens = _estimate_effective_conversation_tokens(messages_data)
        messages: List[ChatMessage] = []
        for m in messages_data:
            # Parse events if present; synthesize them for legacy tool_calls-only messages.
            events = None
            if "events" in m and m["events"]:
                events = _normalize_message_events(m["events"])
            else:
                events = _synthesize_events_from_legacy_message(m)

            # Legacy persisted tool_calls remain readable; new tool_calls are derived from events.
            tool_calls = _extract_tool_calls_from_events(events)
            if tool_calls is None and "tool_calls" in m and m["tool_calls"]:
                tool_calls = [
                    ToolCallRecord(
                        tool=tc.get("tool", ""),
                        input=tc.get("input"),
                        output=tc.get("output"),
                        connection=tc.get("connection"),
                        presentation=normalize_tool_presentation(
                            str(tc.get("tool", "")),
                            cast(Optional[dict[str, Any]], tc.get("connection")),
                            cast(Optional[dict[str, Any]], tc.get("presentation")),
                        ),
                        mcp=tc.get("mcp"),
                    )
                    for tc in m["tool_calls"]
                    if isinstance(tc, dict)
                ]

            messages.append(
                ChatMessage(
                    role=m.get("role", "user"),
                    content=m.get("content", ""),
                    timestamp=(parse_utc_iso_datetime(m["timestamp"]) if "timestamp" in m else utc_now()),
                    message_id=m.get("message_id"),
                    tool_calls=tool_calls,
                    events=events,
                )
            )

        user = getattr(prisma_conv, "user", None)

        # Parse tool_output_mode
        tool_output_mode_raw = getattr(prisma_conv, "toolOutputMode", "default")
        try:
            tool_output_mode = ToolOutputMode(tool_output_mode_raw)
        except ValueError:
            tool_output_mode = ToolOutputMode.DEFAULT
        tool_selection_mode = str(getattr(prisma_conv, "toolSelectionMode", "") or "").strip()
        loaded_tool_skill_ids = _normalize_loaded_tool_skill_ids(getattr(prisma_conv, "loadedToolSkillIds", []))

        created_at = getattr(prisma_conv, "createdAt", None)
        updated_at = getattr(prisma_conv, "updatedAt", None)
        if created_at is None:
            created_at = updated_at or utc_now()
        if updated_at is None:
            updated_at = created_at

        return Conversation(
            id=prisma_conv.id,
            title=prisma_conv.title,
            model=prisma_conv.model,
            user_id=getattr(prisma_conv, "userId", None),
            workspace_id=getattr(prisma_conv, "workspaceId", None),
            username=getattr(user, "username", None) if user else None,
            display_name=getattr(user, "displayName", None) if user else None,
            messages=messages,
            total_tokens=total_tokens,
            disabled_builtin_tool_ids=_normalize_string_list(getattr(prisma_conv, "disabledBuiltinToolIds", [])),
            subagents_enabled=bool(getattr(prisma_conv, "subagentsEnabled", True)),
            parent_conversation_id=getattr(prisma_conv, "parentConversationId", None),
            subagent_role=getattr(prisma_conv, "subagentRole", None),
            subagent_index=getattr(prisma_conv, "subagentIndex", None),
            tool_selection_mode=tool_selection_mode,
            loaded_tool_skill_ids=loaded_tool_skill_ids,
            created_at=created_at,
            updated_at=updated_at,
            active_task_id=getattr(prisma_conv, "activeTaskId", None),
            active_branch_id=getattr(prisma_conv, "activeBranchId", None),
            tool_output_mode=tool_output_mode,
        )

    # -------------------------------------------------------------------------
    # Background Chat Task Operations
    # -------------------------------------------------------------------------

    async def create_chat_task(
        self,
        conversation_id: str,
        user_message: str,
        *,
        execution_policy: Optional[dict[str, Any]] = None,
    ) -> ChatTask:
        """Create a new background chat task."""
        db = await self._get_db()

        # Sanitize user message for PostgreSQL storage (remove null bytes)
        user_message = _sanitize_for_postgres(user_message)

        create_data: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "conversation": {"connect": {"id": conversation_id}},
            "status": _to_prisma_task_status(ChatTaskStatus.pending),
            "userMessage": user_message,
        }
        # Prisma rejects null for nullable Json fields, so omit the key.
        if execution_policy is not None:
            create_data["executionPolicy"] = Json(_sanitize_json_for_postgres(execution_policy))
        prisma_task = await db.chattask.create(data=cast(Any, create_data))

        # Update conversation to track active task
        await db.conversation.update(where={"id": conversation_id}, data={"activeTaskId": prisma_task.id})

        return self._prisma_task_to_model(prisma_task)

    async def create_chat_task_if_idle(self, conversation_id: str, user_message: str) -> Optional[ChatTask]:
        """Atomically reserve a task slot for work that must not overlap a chat run."""
        db = await self._get_db()
        async with db.tx(max_wait=timedelta(seconds=10), timeout=timedelta(seconds=30)) as tx:
            conversation = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
            if conversation is None:
                return None
            active_task_id = getattr(conversation, "activeTaskId", None)
            if active_task_id:
                active_task = await tx.chattask.find_unique(where={"id": active_task_id})
                if active_task and active_task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running}:
                    return None
            task_id = str(uuid.uuid4())
            prisma_task = await tx.chattask.create(
                data={
                    "id": task_id,
                    "conversationId": conversation_id,
                    "status": _to_prisma_task_status(ChatTaskStatus.pending),
                    "userMessage": _sanitize_for_postgres(user_message),
                }
            )
            guard = "active_task_id IS NULL" if active_task_id is None else f"(active_task_id IS NULL OR active_task_id = {_sql_quote_literal(active_task_id)})"
            claimed = await tx.execute_raw(
                f"UPDATE conversations SET active_task_id = {_sql_quote_literal(task_id)}, updated_at = NOW() WHERE id = {_sql_quote_literal(conversation_id)} AND {guard}"
            )
            if claimed != 1:
                raise RuntimeError("Conversation task claim lost")
            return self._prisma_task_to_model(prisma_task)

    async def add_user_message_and_create_chat_task_if_idle(
        self,
        conversation_id: str,
        user_message: str,
    ) -> tuple[Optional[Conversation], Optional[ChatTask], bool]:
        """Atomically claim a conversation for generation, append the user message, and create a task.

        Returns (updated_conversation, task, created). When another request has
        already claimed the conversation, updated_conversation is None and task
        is the active task that should be reused.
        """
        db = await self._get_db()
        user_message = _sanitize_for_postgres(user_message)

        async with db.tx(max_wait=timedelta(seconds=10), timeout=timedelta(seconds=30)) as tx:
            prisma_conv = await tx.conversation.find_unique(
                where={"id": conversation_id},
                include={"user": True},
            )
            if not prisma_conv:
                return None, None, False

            active_task_id = getattr(prisma_conv, "activeTaskId", None)
            if active_task_id:
                active_task = await tx.chattask.find_unique(where={"id": active_task_id})
                if active_task and active_task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running}:
                    return None, self._prisma_task_to_model(active_task), False

            task_id = str(uuid.uuid4())
            prisma_task = await tx.chattask.create(
                data={  # type: ignore[arg-type]
                    "id": task_id,
                    "conversation": {"connect": {"id": conversation_id}},
                    "status": _to_prisma_task_status(ChatTaskStatus.pending),
                    "userMessage": user_message,
                }
            )

            claim_guard = "active_task_id IS NULL"
            if active_task_id:
                claim_guard = f"active_task_id = {_sql_quote_literal(active_task_id)}"
            claimed_rows = await tx.execute_raw(f"""
                UPDATE conversations
                SET active_task_id = {_sql_quote_literal(task_id)}, updated_at = {_sql_quote_literal(utc_now().isoformat())}::timestamp
                WHERE id = {_sql_quote_literal(conversation_id)}
                AND {claim_guard}
                """)
            if claimed_rows != 1:
                await tx.chattask.update(
                    where={"id": task_id},
                    data={  # type: ignore[arg-type]
                        "status": _to_prisma_task_status(ChatTaskStatus.cancelled),
                        "completedAt": utc_now(),
                        "lastUpdateAt": utc_now(),
                    },
                )
                rows = await tx.query_raw(f"""
                    SELECT active_task_id
                    FROM conversations
                    WHERE id = {_sql_quote_literal(conversation_id)}
                    LIMIT 1
                    """)
                current_active_task_id = str((rows[0] or {}).get("active_task_id") or "") if rows else ""
                if current_active_task_id:
                    current_active_task = await tx.chattask.find_unique(where={"id": current_active_task_id})
                    if current_active_task:
                        return None, self._prisma_task_to_model(current_active_task), False
                return None, None, False

            new_message = {
                "role": "user",
                "content": user_message,
                "timestamp": utc_now().isoformat(),
                "message_id": str(uuid.uuid4()),
            }
            token_delta = _estimate_message_tokens(new_message)
            updated_rows = await tx.execute_raw(f"""
                UPDATE conversations
                SET
                    messages = COALESCE(messages, '[]'::jsonb) || {_sql_jsonb_literal(new_message)},
                    total_tokens = total_tokens + {int(token_delta)},
                    updated_at = NOW()
                WHERE id = {_sql_quote_literal(conversation_id)}
                AND active_task_id = {_sql_quote_literal(task_id)}
                """)
            if updated_rows != 1:
                # Post-claim failure: raise so the transaction rolls back instead
                # of committing a claimed task without the user message.
                raise RuntimeError("Failed to append user message after claiming conversation task")

            updated_conv = await tx.conversation.find_unique(
                where={"id": conversation_id},
                include={"user": True},
            )
            if not updated_conv:
                raise RuntimeError("Conversation disappeared after claiming conversation task")

            return self._prisma_conversation_to_model(updated_conv), self._prisma_task_to_model(prisma_task), True

    async def enqueue_chat_message(
        self,
        conversation_id: str,
        *,
        user_id: str,
        workspace_id: Optional[str],
        message: str,
        segments: list[dict[str, Any]],
        request_context: dict[str, Any],
    ) -> tuple[str, Any]:
        """Append a message under the conversation lock, or atomically claim an idle slot."""
        db = await self._get_db()
        message = _sanitize_for_postgres(message)
        async with db.tx(max_wait=timedelta(seconds=10), timeout=timedelta(seconds=30)) as tx:
            conversation = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
            if conversation is None:
                return "missing", None
            active = getattr(conversation, "activeTaskId", None)
            if active:
                task = await tx.chattask.find_unique(where={"id": active})
                if task and task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running}:
                    return "queued", await self._create_queued_message(tx, conversation_id, user_id, workspace_id, message, segments, request_context)
            queued_count = await tx.chatqueuedmessage.count(where={"conversationId": conversation_id})
            if queued_count:
                return "queued", await self._create_queued_message(tx, conversation_id, user_id, workspace_id, message, segments, request_context)
            task, updated_conversation = await self._claim_message_as_task(tx, conversation_id, message, active)
            return "started", (self._prisma_conversation_to_model(updated_conversation), self._prisma_task_to_model(task))

    async def _create_queued_message(
        self,
        tx: Any,
        conversation_id: str,
        user_id: str,
        workspace_id: Optional[str],
        message: str,
        segments: list[dict[str, Any]],
        request_context: dict[str, Any],
    ) -> Any:
        count = await tx.chatqueuedmessage.count(where={"conversationId": conversation_id})
        if count >= 20:
            raise HTTPException(status_code=409, detail="QUEUE_FULL")
        return await tx.chatqueuedmessage.create(
            data={
                "id": str(uuid.uuid4()),
                "conversationId": conversation_id,
                "userId": user_id,
                "workspaceId": workspace_id,
                "message": message,
                "segments": Json(_sanitize_json_for_postgres(segments)),
                "requestContext": Json(_sanitize_json_for_postgres(request_context)),
            }
        )

    async def _claim_message_as_task(self, tx: Any, conversation_id: str, message: str, stale_active_task_id: Optional[str] = None) -> tuple[Any, Any]:
        task_id = str(uuid.uuid4())
        task = await tx.chattask.create(
            data={"id": task_id, "conversationId": conversation_id, "status": _to_prisma_task_status(ChatTaskStatus.pending), "userMessage": message}
        )
        claimed_rows = await tx.execute_raw(
            """UPDATE conversations SET active_task_id = $1, updated_at = NOW()
               WHERE id = $2 AND (active_task_id IS NULL OR active_task_id = $3::text)""",
            task_id,
            conversation_id,
            stale_active_task_id,
        )
        if claimed_rows != 1:
            raise RuntimeError("Conversation task claim lost")
        new_message = {"role": "user", "content": message, "timestamp": utc_now().isoformat(), "message_id": str(uuid.uuid4())}
        token_delta = _estimate_message_tokens(new_message)
        appended_rows = await tx.execute_raw(
            """UPDATE conversations
               SET messages = COALESCE(messages, '[]'::jsonb) || $1::jsonb,
                   total_tokens = total_tokens + $2::integer, updated_at = NOW()
               WHERE id = $3 AND active_task_id = $4""",
            json.dumps(_sanitize_json_for_postgres(new_message), ensure_ascii=False),
            token_delta,
            conversation_id,
            task_id,
        )
        if appended_rows != 1:
            raise RuntimeError("Failed to append claimed queue message")
        conversation = await tx.conversation.find_unique(where={"id": conversation_id}, include={"user": True})
        if conversation is None:
            raise RuntimeError("Conversation disappeared after task claim")
        return task, conversation

    async def claim_queued_chat_message(self, conversation_id: str, expected_item_id: Optional[str] = None) -> tuple[str, Any]:
        """Consume exactly the FIFO head while atomically creating its pending task."""
        db = await self._get_db()
        async with db.tx(max_wait=timedelta(seconds=10), timeout=timedelta(seconds=30)) as tx:
            conversation = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
            if conversation is None:
                return "missing", None
            active = getattr(conversation, "activeTaskId", None)
            if active:
                task = await tx.chattask.find_unique(where={"id": active})
                if task and task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running}:
                    return "busy", None
            item = await tx.chatqueuedmessage.find_first(where={"conversationId": conversation_id}, order={"seq": "asc"})
            if item is None:
                return "empty", None
            if expected_item_id is not None and item.id != expected_item_id:
                return "changed", None
            task, updated_conversation = await self._claim_message_as_task(tx, conversation_id, str(item.message), active)
            deleted = await tx.chatqueuedmessage.delete_many(where={"id": item.id, "conversationId": conversation_id})
            if deleted != 1:
                raise RuntimeError("Queue head changed during claim")
            return "started", (item, self._prisma_conversation_to_model(updated_conversation), self._prisma_task_to_model(task))

    async def list_queued_chat_messages(self, conversation_id: str) -> tuple[list[Any], Optional[str], bool]:
        """Read a coherent queue snapshot while serializing against queue mutation."""
        db = await self._get_db()
        async with db.tx(max_wait=timedelta(seconds=10), timeout=timedelta(seconds=30)) as tx:
            conversation = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
            if conversation is None:
                return [], None, False
            items = await tx.chatqueuedmessage.find_many(where={"conversationId": conversation_id}, order={"seq": "asc"})
            active_id = getattr(conversation, "activeTaskId", None)
            active_task = await tx.chattask.find_unique(where={"id": active_id}) if active_id else None
            is_active = bool(active_task and active_task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running})
            return items, active_id if is_active else None, bool(items) and not is_active

    async def remove_queued_chat_message(self, conversation_id: str, item_id: str) -> Optional[Any]:
        db = await self._get_db()
        async with db.tx(max_wait=timedelta(seconds=10), timeout=timedelta(seconds=30)) as tx:
            if await self._lock_conversation_for_branch_mutation(tx, conversation_id) is None:
                return None
            item = await tx.chatqueuedmessage.find_unique(where={"id": item_id})
            if item is None or item.conversationId != conversation_id:
                return None
            await tx.chatqueuedmessage.delete(where={"id": item_id})
            return item

    async def create_branch_and_start_edit_resend(
        self,
        conversation_id: str,
        branch_point_index: int,
        user_message: str,
        *,
        branch_kind: Optional[ConversationBranchKind],
        user_id: Optional[str],
        parent_branch_id: Optional[str],
        associated_snapshot_id: Optional[str],
    ) -> tuple[Optional[ConversationBranch], Optional[Conversation], Optional[ChatTask], str]:
        """Atomically preserve an edit branch, replace its live path, and start generation."""
        db = await self._get_db()
        user_message = _sanitize_for_postgres(user_message)

        class ClaimFailed(Exception):
            pass

        try:
            async with (
                self._get_conversation_branch_lock(conversation_id),
                db.tx(max_wait=_BRANCH_MUTATION_TX_MAX_WAIT, timeout=_BRANCH_MUTATION_TX_TIMEOUT) as tx,
            ):
                prisma_conv = await self._lock_conversation_for_branch_mutation(tx, conversation_id)
                if not prisma_conv:
                    return None, None, None, "conversation_not_found"

                messages: List[dict[str, Any]] = _normalize_message_payloads(prisma_conv.messages)
                active_task_id = getattr(prisma_conv, "activeTaskId", None)
                if active_task_id:
                    active_task = await tx.chattask.find_unique(where={"id": active_task_id})
                    if active_task and active_task.status in {PrismaChatTaskStatus.pending, PrismaChatTaskStatus.running}:
                        return None, None, self._prisma_task_to_model(active_task), "active_task"
                if branch_point_index < 0 or branch_point_index > len(messages):
                    return None, None, None, "invalid_branch_point"
                await self._freeze_and_preserve_active_branch(tx, conversation_id, messages, getattr(prisma_conv, "activeBranchId", None))

                branch_id = str(uuid.uuid4())
                await tx.conversationbranch.create(
                    data={
                        "id": branch_id,
                        "conversationId": conversation_id,
                        "parentBranchId": getattr(prisma_conv, "activeBranchId", None),
                        "branchPointIndex": branch_point_index,
                        "branchKind": cast(Any, branch_kind.value if branch_kind else None),
                        "preservedMessages": Json(list(messages[branch_point_index:])),
                        "baseMessages": Json(list(messages[:branch_point_index])),
                        "associatedSnapshotId": associated_snapshot_id,
                        "createdByUserId": user_id,
                    }
                )

                task_id = str(uuid.uuid4())
                prisma_task = await tx.chattask.create(
                    data={  # type: ignore[arg-type]
                        "id": task_id,
                        "conversation": {"connect": {"id": conversation_id}},
                        "status": _to_prisma_task_status(ChatTaskStatus.pending),
                        "userMessage": user_message,
                    }
                )

                claim_guard = "active_task_id IS NULL"
                if active_task_id:
                    claim_guard = f"active_task_id = {_sql_quote_literal(active_task_id)}"
                claimed_rows = await tx.execute_raw(f"""
                    UPDATE conversations
                    SET active_task_id = {_sql_quote_literal(task_id)}, updated_at = NOW()
                    WHERE id = {_sql_quote_literal(conversation_id)}
                    AND {claim_guard}
                    """)
                if claimed_rows != 1:
                    raise ClaimFailed

                new_message = {
                    "role": "user",
                    "content": user_message,
                    "timestamp": utc_now().isoformat(),
                    "message_id": str(uuid.uuid4()),
                }
                token_delta = _estimate_message_tokens(new_message)
                computed_total = _estimate_effective_conversation_tokens(messages[:branch_point_index]) + token_delta
                updated_rows = await tx.execute_raw(
                    """
                    UPDATE conversations
                    SET
                        messages = (
                            SELECT COALESCE(jsonb_agg(elem ORDER BY ord), '[]'::jsonb)
                            FROM jsonb_array_elements(messages) WITH ORDINALITY AS t(elem, ord)
                            WHERE ord <= $1::integer
                        ) || $2::jsonb,
                        total_tokens = $3::integer,
                        active_branch_id = NULL,
                        updated_at = NOW()
                    WHERE id = $4 AND active_task_id = $5
                    """,
                    branch_point_index,
                    json.dumps(_sanitize_json_for_postgres(new_message), ensure_ascii=False),
                    computed_total,
                    conversation_id,
                    task_id,
                )
                if updated_rows != 1:
                    raise ClaimFailed

                created_branch = await tx.conversationbranch.find_unique(
                    where={"id": branch_id},
                    include={"createdByUser": True},
                )
                updated_conv = await tx.conversation.find_unique(
                    where={"id": conversation_id},
                    include={"user": True},
                )
                if not created_branch or not updated_conv:
                    raise ClaimFailed

                return (
                    self._prisma_branch_to_model(created_branch),
                    self._prisma_conversation_to_model(updated_conv),
                    self._prisma_task_to_model(prisma_task),
                    "created",
                )
        except ClaimFailed:
            return None, None, None, "claim_failed"

    async def get_chat_task(self, task_id: str) -> Optional[ChatTask]:
        """Get a chat task by ID."""
        db = await self._get_db()

        prisma_task = await db.chattask.find_unique(where={"id": task_id})

        if prisma_task is None:
            return None

        return self._prisma_task_to_model(prisma_task)

    async def get_active_task_for_conversation(self, conversation_id: str) -> Optional[ChatTask]:
        """Get the active (pending/running) task for a conversation."""
        db = await self._get_db()

        prisma_task = await db.chattask.find_first(
            where=cast(
                Any,
                {
                    "conversationId": conversation_id,
                    "status": {
                        "in": [
                            PrismaChatTaskStatus.pending,
                            PrismaChatTaskStatus.running,
                        ]
                    },
                },
            ),
            order={"createdAt": "desc"},
        )  # type: ignore[arg-type]

        if prisma_task is None:
            return None

        return self._prisma_task_to_model(prisma_task)

    async def get_last_interrupted_task_for_conversation(self, conversation_id: str) -> Optional[ChatTask]:
        """Get an interrupted task only when it is the latest task for a conversation."""
        db = await self._get_db()

        rows = await db.query_raw(f"""
            SELECT id, status
            FROM chat_tasks
            WHERE conversation_id = {_sql_quote_literal(conversation_id)}
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """)
        if not rows:
            return None

        latest_row = rows[0]
        if str(latest_row.get("status") or "") != ChatTaskStatus.interrupted.value:
            return None

        latest_task_id = str(latest_row.get("id") or "").strip()
        if not latest_task_id:
            return None

        return await self.get_chat_task(latest_task_id)

    async def get_interrupted_conversation_ids_for_workspace(self, workspace_id: str) -> list[str]:
        """Return conversation IDs whose latest task is interrupted in a workspace."""
        db = await self._get_db()

        rows = await db.query_raw(f"""
            SELECT latest.conversation_id
            FROM (
                SELECT DISTINCT ON (ct.conversation_id)
                    ct.conversation_id,
                    ct.status
                FROM chat_tasks ct
                INNER JOIN conversations c ON c.id = ct.conversation_id
                WHERE c.workspace_id = {_sql_quote_literal(workspace_id)}
                ORDER BY ct.conversation_id, ct.created_at DESC, ct.id DESC
            ) latest
            WHERE latest.status = {_sql_quote_literal(ChatTaskStatus.interrupted.value)}
            """)

        return [str(row.get("conversation_id") or "").strip() for row in rows if str(row.get("conversation_id") or "").strip()]

    async def get_workspace_task_state_summary(self, workspace_ids: list[str]) -> tuple[set[str], set[str]]:
        """Return workspace IDs with live tasks and interrupted tasks."""
        deduped_workspace_ids = [wid.strip() for wid in dict.fromkeys(workspace_ids) if wid and wid.strip()]
        if not deduped_workspace_ids:
            return set(), set()

        db = await self._get_db()

        live_rows = await db.conversation.find_many(
            where=cast(
                Any,
                {
                    "workspaceId": {"in": deduped_workspace_ids},
                    "activeTaskId": {"not": None},
                },
            ),
            distinct=["workspaceId"],
        )  # type: ignore[arg-type]

        workspace_id_clause = ", ".join(_sql_quote_literal(workspace_id) for workspace_id in deduped_workspace_ids)
        interrupted_rows = await db.query_raw(f"""
            SELECT DISTINCT latest.workspace_id
            FROM (
                SELECT DISTINCT ON (ct.conversation_id)
                    ct.conversation_id,
                    c.workspace_id,
                    ct.status
                FROM chat_tasks ct
                INNER JOIN conversations c ON c.id = ct.conversation_id
                WHERE c.workspace_id IN ({workspace_id_clause})
                ORDER BY ct.conversation_id, ct.created_at DESC, ct.id DESC
            ) latest
            WHERE latest.status = {_sql_quote_literal(ChatTaskStatus.interrupted.value)}
            """)

        live_workspace_ids = {str(getattr(row, "workspaceId", "") or "") for row in live_rows if getattr(row, "workspaceId", None)}
        interrupted_workspace_ids = {
            str((row.get("workspace_id") if isinstance(row, dict) else None) or "")
            for row in interrupted_rows
            if (row.get("workspace_id") if isinstance(row, dict) else None)
        }

        return live_workspace_ids, interrupted_workspace_ids

    async def update_chat_task_status(
        self,
        task_id: str,
        status: ChatTaskStatus,
        error_message: Optional[str] = None,
        *,
        response_content: Optional[str] = None,
        termination_reason: Optional[str] = None,
        outcome_summary: Optional[dict[str, Any]] = None,
        clear_streaming_state: bool = False,
    ) -> Optional[ChatTask]:
        """Update a chat task's status."""
        db = await self._get_db()

        update_data: dict[str, Any] = {
            "status": _to_prisma_task_status(status),
            "lastUpdateAt": utc_now(),
        }

        if status == ChatTaskStatus.running:
            update_data["startedAt"] = utc_now()
            if desktop_launch() is not None:
                # Lock the conversation slot before the guarded task transition,
                # in the same order as FIFO claims and branch replacement.
                async with db.tx() as tx:
                    active = await tx.query_raw(
                        """SELECT c.id FROM conversations c JOIN chat_tasks t ON t.conversation_id = c.id
                           WHERE c.active_task_id = t.id AND t.id = $1 AND t.status = 'pending' FOR UPDATE OF c""",
                        task_id,
                    )
                    if not active:
                        return None
                    updated = await tx.chattask.update_many(
                        where={"id": task_id, "status": PrismaChatTaskStatus.pending},
                        data={"status": PrismaChatTaskStatus.running, "startedAt": utc_now(), "lastUpdateAt": utc_now()},
                    )
                    if not updated:
                        return None
                    running = await tx.chattask.find_unique(where={"id": task_id})
                    return self._prisma_task_to_model(running) if running else None
        elif status in (
            ChatTaskStatus.completed,
            ChatTaskStatus.failed,
            ChatTaskStatus.cancelled,
            ChatTaskStatus.interrupted,
        ):
            update_data["completedAt"] = utc_now()

        if error_message:
            update_data["errorMessage"] = _sanitize_for_postgres(error_message)
        if response_content is not None:
            update_data["responseContent"] = _sanitize_for_postgres(response_content)
        if termination_reason is not None:
            update_data["terminationReason"] = _sanitize_for_postgres(termination_reason)
        if outcome_summary is not None:
            update_data["outcomeSummary"] = Json(_sanitize_json_for_postgres(outcome_summary))

        try:
            if clear_streaming_state:
                if status not in (ChatTaskStatus.completed, ChatTaskStatus.failed, ChatTaskStatus.cancelled, ChatTaskStatus.interrupted):
                    raise ValueError("clear_streaming_state requires a terminal task status")
                current_task = await db.chattask.find_unique(where={"id": task_id})
                if current_task is None:
                    return None
                raw_streaming_state = getattr(current_task, "streamingState", None)
                streaming_state = getattr(raw_streaming_state, "data", raw_streaming_state)
                raw_version = streaming_state.get("version", 0) if isinstance(streaming_state, dict) else 0
                current_version = raw_version if isinstance(raw_version, int) and not isinstance(raw_version, bool) else 0
                update_data["streamingState"] = Json(
                    {
                        "content": "",
                        "events": [],
                        "tool_calls": [],
                        "hit_max_iterations": False,
                        "version": current_version + 1,
                        "content_length": 0,
                    }
                )
                updated = await db.chattask.update_many(
                    where={
                        "id": task_id,
                        "OR": [
                            {"status": _to_prisma_task_status(ChatTaskStatus.pending)},
                            {"status": _to_prisma_task_status(ChatTaskStatus.running)},
                        ],
                    },
                    data=update_data,  # type: ignore[arg-type]
                )
                if not updated:
                    return None
                prisma_task = await db.chattask.find_unique(where={"id": task_id})
            else:
                if status in (ChatTaskStatus.completed, ChatTaskStatus.failed, ChatTaskStatus.cancelled, ChatTaskStatus.interrupted):
                    updated = await db.chattask.update_many(
                        where={
                            "id": task_id,
                            "OR": [
                                {"status": _to_prisma_task_status(ChatTaskStatus.pending)},
                                {"status": _to_prisma_task_status(ChatTaskStatus.running)},
                            ],
                        },
                        data=update_data,  # type: ignore[arg-type]
                    )
                    if not updated:
                        return None
                    prisma_task = await db.chattask.find_unique(where={"id": task_id})
                else:
                    prisma_task = await db.chattask.update(where={"id": task_id}, data=update_data)  # type: ignore[arg-type]

            # Clear active task from conversation for terminal states
            if (
                status
                in (
                    ChatTaskStatus.completed,
                    ChatTaskStatus.failed,
                    ChatTaskStatus.cancelled,
                    ChatTaskStatus.interrupted,
                )
                and prisma_task
                and prisma_task.conversationId
            ):
                await db.execute_raw(
                    f"UPDATE conversations SET active_task_id = NULL WHERE id = {_sql_quote_literal(prisma_task.conversationId)} AND active_task_id = {_sql_quote_literal(task_id)}"
                )

            return self._prisma_task_to_model(prisma_task)
        except Exception as e:
            logger.warning(f"Failed to update chat task status: {e}")
            return None

    async def update_chat_task_streaming_state(
        self,
        task_id: str,
        content: str,
        events: List[dict],
        tool_calls: List[dict],
        hit_max_iterations: bool = False,
        current_version: int = 0,
    ) -> Optional[ChatTask]:
        """Update a chat task's streaming state with version tracking."""
        db = await self._get_db()

        # Sanitize content for PostgreSQL storage (remove null bytes)
        content = _sanitize_for_postgres(content)
        normalized_events = _normalize_message_events(events) or []
        sanitized_events = cast(List[dict], _sanitize_json_for_postgres(normalized_events))
        sanitized_tool_calls = cast(List[dict], _sanitize_json_for_postgres(tool_calls))

        # Increment version for change detection
        new_version = current_version + 1

        streaming_state = {
            "content": content,
            "events": sanitized_events,
            "tool_calls": sanitized_tool_calls,
            "hit_max_iterations": hit_max_iterations,
            "version": new_version,
            "content_length": len(content),
        }

        try:
            updated = await db.chattask.update_many(
                where={"id": task_id, "status": _to_prisma_task_status(ChatTaskStatus.running)},
                data={
                    "streamingState": Json(streaming_state),
                    "lastUpdateAt": utc_now(),
                },
            )
            if not updated:
                return None
            prisma_task = await db.chattask.find_unique(where={"id": task_id})
            return self._prisma_task_to_model(prisma_task)
        except Exception as e:
            logger.warning(f"Failed to update chat task streaming state: {e}")
            return None

    async def complete_chat_task(
        self,
        task_id: str,
        response_content: str,
        final_events: List[dict],
        tool_calls: List[dict],
        hit_max_iterations: bool = False,
        current_version: int = 0,
        *,
        termination_reason: Optional[str] = None,
        outcome_summary: Optional[dict[str, Any]] = None,
    ) -> Optional[ChatTask]:
        """Mark a chat task as completed with the final response."""
        db = await self._get_db()

        # Sanitize content for PostgreSQL storage (remove null bytes)
        response_content = _sanitize_for_postgres(response_content)
        normalized_final_events = _normalize_message_events(final_events) or []
        sanitized_final_events = cast(List[dict], _sanitize_json_for_postgres(normalized_final_events))
        sanitized_tool_calls = cast(List[dict], _sanitize_json_for_postgres(tool_calls))

        # Final version increment to signal completion
        final_version = current_version + 1

        streaming_state = {
            "content": response_content,
            "events": sanitized_final_events,
            "tool_calls": sanitized_tool_calls,
            "hit_max_iterations": hit_max_iterations,
            "version": final_version,
            "content_length": len(response_content),
        }

        try:
            completion_data: dict[str, Any] = {
                "status": _to_prisma_task_status(ChatTaskStatus.completed),
                "responseContent": response_content,
                "streamingState": Json(streaming_state),
                "completedAt": utc_now(),
                "lastUpdateAt": utc_now(),
            }
            if termination_reason is not None:
                completion_data["terminationReason"] = _sanitize_for_postgres(termination_reason)
            if outcome_summary is not None:
                completion_data["outcomeSummary"] = Json(_sanitize_json_for_postgres(outcome_summary))
            updated = await db.chattask.update_many(
                where={
                    "id": task_id,
                    "OR": [
                        {"status": _to_prisma_task_status(ChatTaskStatus.pending)},
                        {"status": _to_prisma_task_status(ChatTaskStatus.running)},
                    ],
                },
                data=completion_data,  # type: ignore[arg-type]
            )

            if not updated:
                return None
            prisma_task = await db.chattask.find_unique(where={"id": task_id})
            # Clear only the slot claimed by this task.
            if prisma_task and prisma_task.conversationId:
                await db.execute_raw(
                    f"UPDATE conversations SET active_task_id = NULL WHERE id = {_sql_quote_literal(prisma_task.conversationId)} AND active_task_id = {_sql_quote_literal(task_id)}"
                )

            return self._prisma_task_to_model(prisma_task) if prisma_task else None
        except Exception as e:
            logger.warning(f"Failed to complete chat task: {e}")
            return None

    async def cancel_chat_task(self, task_id: str) -> Optional[ChatTask]:
        """Cancel a chat task."""
        db = await self._get_db()

        try:
            updated = await db.chattask.update_many(
                where={
                    "id": task_id,
                    "OR": [
                        {"status": _to_prisma_task_status(ChatTaskStatus.pending)},
                        {"status": _to_prisma_task_status(ChatTaskStatus.running)},
                    ],
                },
                data={  # type: ignore[arg-type]
                    "status": _to_prisma_task_status(ChatTaskStatus.cancelled),
                    "completedAt": utc_now(),
                    "lastUpdateAt": utc_now(),
                },
            )

            if not updated:
                return None
            prisma_task = await db.chattask.find_unique(where={"id": task_id})
            # Clear only the slot claimed by this task.
            if prisma_task and prisma_task.conversationId:
                await db.execute_raw(
                    f"UPDATE conversations SET active_task_id = NULL WHERE id = {_sql_quote_literal(prisma_task.conversationId)} AND active_task_id = {_sql_quote_literal(task_id)}"
                )

            return self._prisma_task_to_model(prisma_task) if prisma_task else None
        except Exception as e:
            logger.warning(f"Failed to cancel chat task: {e}")
            return None

    async def cleanup_stale_tasks(self, max_age_seconds: int = 3600) -> int:
        """Clean up stale tasks that have been running for too long."""
        db = await self._get_db()
        cutoff = utc_now() - timedelta(seconds=max_age_seconds)

        try:
            # Find stale running tasks
            stale_tasks = await db.chattask.find_many(
                where=cast(
                    Any,
                    {
                        "status": {
                            "in": [
                                PrismaChatTaskStatus.pending,
                                PrismaChatTaskStatus.running,
                            ]
                        },
                        "lastUpdateAt": {"lt": cutoff},
                    },
                )
            )  # type: ignore[arg-type]

            count = 0
            for task in stale_tasks:
                updated = await db.chattask.update_many(
                    where={
                        "id": task.id,
                        "OR": [
                            {"status": _to_prisma_task_status(ChatTaskStatus.pending)},
                            {"status": _to_prisma_task_status(ChatTaskStatus.running)},
                        ],
                    },
                    data={  # type: ignore[arg-type]
                        "status": _to_prisma_task_status(ChatTaskStatus.failed),
                        "errorMessage": "Task timed out",
                        "completedAt": utc_now(),
                    },
                )
                if updated:
                    if task.conversationId:
                        await db.execute_raw(
                            f"UPDATE conversations SET active_task_id = NULL WHERE id = {_sql_quote_literal(task.conversationId)} AND active_task_id = {_sql_quote_literal(task.id)}"
                        )
                    count += 1

            if count > 0:
                logger.info(f"Cleaned up {count} stale chat tasks")
            return count
        except Exception as e:
            logger.warning(f"Failed to cleanup stale tasks: {e}")
            return 0

    async def create_provider_prompt_debug_record(
        self,
        *,
        conversation_id: str,
        provider: str,
        model: str,
        mode: str,
        request_kind: str,
        rendered_system_prompt: str,
        rendered_user_input: str,
        rendered_provider_messages: List[dict[str, Any]],
        rendered_chat_history: List[dict[str, Any]],
        tool_scope_prompt: str = "",
        prompt_additions: str = "",
        turn_reminders: str = "",
        debug_metadata: Optional[dict[str, Any]] = None,
        user_id: Optional[str] = None,
        chat_task_id: Optional[str] = None,
        message_index: Optional[int] = None,
    ) -> Optional[ProviderPromptDebugRecord]:
        """Persist a DEBUG-only provider prompt record for a single API call."""
        await authorize_persistence(
            {
                "rendered_system_prompt": rendered_system_prompt,
                "rendered_user_input": rendered_user_input,
                "rendered_provider_messages": rendered_provider_messages,
                "rendered_chat_history": rendered_chat_history,
                "debug_metadata": debug_metadata or {},
            },
            direction="stored_readback",
            operation="debug_persist",
        )
        db = await self._get_db()

        try:
            sanitized_provider_messages = cast(
                List[dict[str, Any]],
                _sanitize_json_for_postgres(rendered_provider_messages),
            )
            sanitized_chat_history = cast(
                List[dict[str, Any]],
                _sanitize_json_for_postgres(rendered_chat_history),
            )
            sanitized_debug_metadata = cast(
                Optional[dict[str, Any]],
                (_sanitize_json_for_postgres(debug_metadata) if debug_metadata is not None else None),
            )

            create_data: dict[str, Any] = {
                "id": str(uuid.uuid4()),
                "conversationId": conversation_id,
                "provider": provider,
                "model": model,
                "mode": mode,
                "requestKind": request_kind,
                "renderedSystemPrompt": _sanitize_for_postgres(rendered_system_prompt),
                "renderedUserInput": _sanitize_for_postgres(rendered_user_input),
                "renderedProviderMessages": Json(sanitized_provider_messages),
                "renderedChatHistory": Json(sanitized_chat_history),
                "toolScopePrompt": _sanitize_for_postgres(tool_scope_prompt),
                "promptAdditions": _sanitize_for_postgres(prompt_additions),
                "turnReminders": _sanitize_for_postgres(turn_reminders),
                "debugMetadata": (Json(sanitized_debug_metadata) if sanitized_debug_metadata is not None else None),
                "messageIndex": message_index,
            }
            if chat_task_id:
                create_data["chatTaskId"] = chat_task_id
            if user_id:
                create_data["userId"] = user_id

            prisma_record = await db.providerpromptdebugrecord.create(data=cast(Any, create_data))
            return self._prisma_provider_prompt_debug_to_model(prisma_record)
        except Exception as e:
            logger.warning("Failed to persist provider prompt debug record: %s", e)
            return None

    async def list_provider_prompt_debug_records_for_conversation(
        self,
        conversation_id: str,
        *,
        limit: int = 100,
        before: Optional[datetime] = None,
        message_index: Optional[int] = None,
    ) -> List[ProviderPromptDebugRecord]:
        """List provider prompt debug records for a conversation, newest first."""
        db = await self._get_db()

        where: dict[str, Any] = {"conversationId": conversation_id}
        if before is not None:
            where["createdAt"] = {"lt": before}
        if message_index is not None:
            where["messageIndex"] = message_index

        prisma_records = await db.providerpromptdebugrecord.find_many(
            where=cast(Any, where),
            order={"createdAt": "desc"},
            take=max(1, min(limit, 200)),
        )
        return [self._prisma_provider_prompt_debug_to_model(record) for record in prisma_records]

    def _prisma_task_to_model(self, prisma_task: Any) -> ChatTask:
        """Convert Prisma ChatTask to Pydantic model."""
        streaming_state = None
        if prisma_task.streamingState:
            state_data = prisma_task.streamingState
            streaming_state = ChatTaskStreamingState(
                content=state_data.get("content", ""),
                events=state_data.get("events", []),
                tool_calls=state_data.get("tool_calls", []),
                hit_max_iterations=state_data.get("hit_max_iterations", False),
                version=state_data.get("version", 0),
                content_length=state_data.get("content_length", 0),
            )

        return ChatTask(
            id=prisma_task.id,
            conversation_id=prisma_task.conversationId,
            status=ChatTaskStatus(prisma_task.status),
            user_message=prisma_task.userMessage,
            streaming_state=streaming_state,
            response_content=prisma_task.responseContent,
            execution_policy=getattr(prisma_task, "executionPolicy", None),
            termination_reason=getattr(prisma_task, "terminationReason", None),
            outcome_summary=getattr(prisma_task, "outcomeSummary", None),
            error_message=prisma_task.errorMessage,
            created_at=prisma_task.createdAt,
            started_at=prisma_task.startedAt,
            completed_at=prisma_task.completedAt,
            last_update_at=prisma_task.lastUpdateAt,
        )

    def _prisma_provider_prompt_debug_to_model(self, prisma_record: Any) -> ProviderPromptDebugRecord:
        """Convert Prisma ProviderPromptDebugRecord to Pydantic model."""
        rendered_provider_messages = list(prisma_record.renderedProviderMessages or [])
        rendered_chat_history = list(prisma_record.renderedChatHistory or [])
        return ProviderPromptDebugRecord(
            id=prisma_record.id,
            conversation_id=prisma_record.conversationId,
            chat_task_id=getattr(prisma_record, "chatTaskId", None),
            user_id=getattr(prisma_record, "userId", None),
            provider=prisma_record.provider,
            model=prisma_record.model,
            mode=prisma_record.mode,
            request_kind=prisma_record.requestKind,
            rendered_system_prompt=prisma_record.renderedSystemPrompt,
            rendered_user_input=prisma_record.renderedUserInput,
            rendered_provider_messages=rendered_provider_messages,
            rendered_chat_history=rendered_chat_history,
            tool_scope_prompt=prisma_record.toolScopePrompt,
            prompt_additions=prisma_record.promptAdditions,
            turn_reminders=prisma_record.turnReminders,
            debug_metadata=getattr(prisma_record, "debugMetadata", None),
            message_index=getattr(prisma_record, "messageIndex", None),
            created_at=prisma_record.createdAt,
        )

    async def cleanup_orphaned_embeddings(self, *, preserve_staging: bool = False) -> dict[str, int]:
        """
        Remove orphaned embeddings from pgvector tables.

        Orphaned embeddings are those whose index_name doesn't match any
        existing tool configuration. This can happen when:
        - Tool configs were deleted before the embedding cleanup fix
        - The server crashed during a tool deletion

        Returns a dict with counts of deleted embeddings per table.
        """
        db = await self._get_db()
        deleted: dict[str, int] = {
            "filesystem_embeddings": 0,
            "filesystem_file_metadata": 0,
            "schema_embeddings": 0,
            "pdm_embeddings": 0,
            "pdm_document_metadata": 0,
            "pdm_document_state": 0,
        }

        try:
            # Get all tool configs to build valid index name lists
            all_tools = await self.list_tool_configs()

            # Build valid index names for each tool type
            valid_filesystem_indexes: set[str] = set()
            valid_schema_indexes: set[str] = set()
            valid_pdm_indexes: set[str] = set()

            for tool in all_tools:
                tool_safe_name = safe_tool_name(tool.name)

                if tool.tool_type == ToolType.FILESYSTEM_INDEXER:
                    # Filesystem index name comes from connection_config
                    if tool.connection_config:
                        index_name = tool.connection_config.get("index_name")
                        if index_name:
                            valid_filesystem_indexes.add(index_name)

                elif tool.tool_type in SCHEMA_INDEXER_CAPABLE_TOOL_TYPES:
                    # Schema indexes use format: schema_{tool_name} or schema_{tool_id}
                    if tool_safe_name:
                        valid_schema_indexes.add(f"schema_{tool_safe_name}")
                    valid_schema_indexes.add(f"schema_{tool.id}")

                elif tool.tool_type == ToolType.SOLIDWORKS_PDM:
                    # PDM indexes use format: pdm_{tool_name} or pdm_{tool_id}
                    if tool_safe_name:
                        valid_pdm_indexes.add(f"pdm_{tool_safe_name}")
                    valid_pdm_indexes.add(f"pdm_{tool.id}")

            # Clean up orphaned filesystem embeddings. Hidden User Space code
            # indexes intentionally have no ToolConfig, so preserve them by prefix.
            from ragtime.userspace.workspace_code_index_service import USERSPACE_WORKSPACE_CODE_INDEX_PREFIX

            userspace_code_index_like = f"{USERSPACE_WORKSPACE_CODE_INDEX_PREFIX}%"
            valid_filesystem_indexes.update(get_faiss_backend().active_folder_stages())
            stage_guard = f"substr(index_name, 1, {len(FILESYSTEM_STAGING_PREFIX)}) <> '{FILESYSTEM_STAGING_PREFIX}'"
            if not preserve_staging:
                # Document and workspace staging UUIDs are independent of job IDs.
                # Reclaim the shared prefix only at an idle startup.
                stage_guard += (
                    " OR (NOT EXISTS (SELECT 1 FROM index_jobs WHERE status IN ('pending', 'processing'))"
                    " AND NOT EXISTS (SELECT 1 FROM filesystem_index_jobs WHERE status IN ('pending', 'indexing'))"
                    " AND NOT EXISTS (SELECT 1 FROM workspace_code_index_jobs WHERE status IN ('pending', 'indexing')))"
                )
            filesystem_guard = (
                f"index_name NOT LIKE '{userspace_code_index_like}' AND ({stage_guard})"
                " AND index_name NOT IN (SELECT name FROM index_metadata WHERE vector_store_type = 'pgvector' AND source_type IN ('upload', 'git'))"
            )

            # Manual collection can overlap publication. Check live jobs in each
            # DELETE snapshot rather than gathering their IDs before cleanup.
            schema_guard = "index_name NOT IN (SELECT 'schema-stage:' || id FROM schema_index_jobs WHERE status IN ('pending', 'indexing'))"
            pdm_guard = "index_name NOT IN (SELECT 'pdm:staging:' || id FROM pdm_index_jobs WHERE status IN ('pending', 'indexing'))"
            for table, guard, names in (
                ("filesystem_embeddings", filesystem_guard, valid_filesystem_indexes),
                ("filesystem_file_metadata", filesystem_guard, valid_filesystem_indexes),
                ("schema_embeddings", schema_guard, valid_schema_indexes),
                ("pdm_embeddings", pdm_guard, valid_pdm_indexes),
                ("pdm_document_metadata", pdm_guard, valid_pdm_indexes),
                ("pdm_document_state", pdm_guard, valid_pdm_indexes),
            ):
                sql = f"DELETE FROM {table} WHERE {guard}"
                if names:
                    result = await db.execute_raw(sql + " AND NOT (index_name = ANY($1::text[]))", sorted(names))
                else:
                    result = await db.execute_raw(sql)
                deleted[table] = result if isinstance(result, int) else 0

            total = sum(deleted.values())
            if total > 0:
                logger.info(f"Garbage collection: removed {total} orphaned embedding(s): {deleted}")
            return deleted

        except Exception as e:
            logger.warning(f"Failed to cleanup orphaned embeddings: {e}")
            return deleted


# Global repository instance
repository = IndexerRepository()
