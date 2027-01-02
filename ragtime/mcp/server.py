"""
MCP Server - Model Context Protocol server for Ragtime.

Exposes Ragtime tools (postgres, odoo, ssh, filesystem search) via MCP protocol.
Supports both stdio (for Claude Desktop) and SSE (for web clients) transports.

Features:
- Dynamic tool discovery from ToolConfig database
- Heartbeat-based filtering (only exposes healthy tools)
- Automatic tool refresh on config changes
- Custom MCP routes with tool selection
- Optional authorization for routes
- Extensible architecture for adding new tool types
"""

import argparse
import asyncio
import contextvars
import json
import logging
import sys
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any, cast

import jsonschema
from mcp.server import NotificationOptions, Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.session import ServerSession
from mcp.types import CallToolRequest, CallToolResult, ListToolsRequest, ListToolsResult, Resource, ServerResult, TextContent, Tool, ToolAnnotations
from pydantic import AnyUrl

from ragtime.content_protection import classification_required
from ragtime.content_protection.external import (
    authorize_external_content,
    external_protection_context,
    public_error_detail,
)
from ragtime.core.app_settings import get_app_settings, invalidate_settings_cache
from ragtime.core.database import connect_db, disconnect_db, get_db
from ragtime.core.logging import get_logger
from ragtime.core.tool_access import AccessSubject
from ragtime.indexer.utils import safe_tool_name
from ragtime.mcp.artifact_content import build_artifact_content
from ragtime.mcp.guide import default_route_instructions
from ragtime.mcp.skills import RouteSkillSet, proposal_catalog, read_skill_description, route_instructions, visible_skills
from ragtime.mcp.tools import EffectiveAccess, McpRouteFilter, MCPToolAdapter, MCPToolDefinition, mcp_tool_adapter
from ragtime.rag import rag
from ragtime.skills.contract import (
    DEFAULT_ROUTE_OWNER_ID,
    PROPOSE_SKILL_TOOL_NAME,
    READ_SKILL_TOOL_NAME,
    SKILL_MARKDOWN_MIME_TYPE,
    SKILL_OWNER_ROUTE,
    SKILL_OWNER_TOOL,
    SkillRecord,
    parse_skill_uri,
    render_skill_markdown,
)
from ragtime.skills.proposals import PROPOSE_SKILL_DESCRIPTION, PROPOSE_SKILL_INPUT_SCHEMA, ProposalCatalog, SkillProposalError, SkillProposer, propose_skill
from ragtime.skills.repository import enabled_skill_records, list_enabled_skill_records
from ragtime.solidworks.linking import any_effective_write
from ragtime.tools.ssh_transfer import build_workspace_file_callbacks
from ragtime.userspace.development_accounts import (
    AccountWorkspaceCreateRequest,
    AccountWorkspaceListRequest,
    account_development_service,
)
from ragtime.userspace.development_bootstrap import (
    _validate_resource_page,
    build_compact_context,
    read_context_facts,
    read_document,
    read_operation_contract,
    read_resource_contract,
    read_resource_description,
    read_resources,
    serialize_mcp_payload,
)
from ragtime.userspace.development_service import development_service, release_candidate

logger = get_logger(__name__)


def _proposal_available(principal: Any | None, user_id: str, catalog: ProposalCatalog, definitions: list[Any]) -> bool:
    return bool(
        _general_tools_allowed(principal) and user_id and catalog.tools and not any(definition.name == PROPOSE_SKILL_TOOL_NAME for definition in definitions)
    )


_DOCUMENT_REVISION_SCHEMA = {
    "type": "string",
    "description": (
        "Optional only for offset 0. For a continuation, pass THIS target document or contract sha256 "
        "returned by the first page or context reference; never pass context_revision or guidance_revision."
    ),
}
_DOCUMENT_OFFSET_SCHEMA = {
    "type": "integer",
    "minimum": 0,
    "description": "UTF-8 byte offset. Start at 0; then pass the exact next_offset returned by the preceding page.",
}
_ACCOUNT_TOOL_NAMES = frozenset({"workspace_development_workspaces", "workspace_development_create"})
_READER_TOOL_NAMES = frozenset(
    {
        "workspace_development_document",
        "workspace_development_contract",
        "workspace_development_resources",
        "workspace_development_resource_description",
        "workspace_development_resource_contract",
        "workspace_development_facts",
    }
)
_DEVELOPMENT_TOOL_NAMES = frozenset({"workspace_development", "workspace_development_context", *_READER_TOOL_NAMES, *_ACCOUNT_TOOL_NAMES})
_READ_ONLY_ANNOTATIONS = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
_READ_SKILL_INPUT_SCHEMA = {"type": "object", "properties": {"uri": {"type": "string"}}, "required": ["uri"]}
# Built-in skill tools authorize through the skill catalog, not route grants.
_SKILL_TOOL_NAMES = frozenset({READ_SKILL_TOOL_NAME, PROPOSE_SKILL_TOOL_NAME})

SkillCatalogResult = tuple[list[Any], dict[str, tuple[SkillRecord, str]]]


@dataclass
class _ToolCallPlan:
    """Everything one tools/call needs, resolved once before dispatch."""

    input_schema: dict[str, Any] | None = None
    access: EffectiveAccess | None = None
    definition: MCPToolDefinition | None = None
    catalog: SkillCatalogResult | None = None
    resolved: bool = False


_SAFE_ACCOUNT_ERROR_CODES = frozenset(
    {
        "account_tools_unavailable",
        "idempotency_key_conflict",
        "workspace_create_throttled",
        "workspace_name_conflict",
        "workspace_unavailable",
        "workspace_create_failed",
    }
)

# Server and tool definitions are shared; caller identity must not be. This
# context is reset after every HTTP request and inherited only by that request's
# MCP task.
_development_principal: contextvars.ContextVar[Any | None] = contextvars.ContextVar("mcp_development_principal", default=None)
_mcp_route_id: contextvars.ContextVar[str] = contextvars.ContextVar("mcp_route_id", default="default")
_request_context_bound: contextvars.ContextVar[bool] = contextvars.ContextVar("mcp_request_context_bound", default=False)
_session_request_contexts: weakref.WeakKeyDictionary[ServerSession, tuple[Any | None, str]] = weakref.WeakKeyDictionary()


@contextmanager
def development_principal_context(principal: Any | None) -> Iterator[None]:
    """Bind an authenticated development principal for one MCP request."""
    token = _development_principal.set(principal)
    bound_token = _request_context_bound.set(True)
    try:
        yield
    finally:
        _request_context_bound.reset(bound_token)
        _development_principal.reset(token)


def get_request_development_principal() -> Any | None:
    """Return the request-local principal; never cache this value."""
    return _development_principal.get()


def _general_tools_allowed(principal: Any | None) -> bool:
    """Keep legacy open/no-principal routes while default-denying bound identities."""
    return principal is None or bool(getattr(principal, "general_tools_allowed", False))


def _request_mcp_acl_subject(principal: Any | None) -> AccessSubject | None:
    """Return the MCP ACL subject for the bound request.

    None means no transport bound a request context (in-process calls), so the
    adapter keeps its unscoped behavior. Every bound request, including open
    `/mcp` and `stdio` with no principal, resolves to an explicit subject.
    """
    if not _request_context_bound.get():
        return None
    acl_subject = getattr(principal, "acl_subject", None)
    if principal is not None and isinstance(acl_subject, AccessSubject):
        return acl_subject
    user_id = str(getattr(principal, "user_id", "") or "").strip() if principal is not None else ""
    if user_id:
        return AccessSubject.authenticated_user(user_id, bool(getattr(principal, "is_admin", False)))
    return AccessSubject.shared_credential()


def _bind_session_request_context(server: Server) -> None:
    """Recover the authenticated request context for stateful MCP callbacks.

    Streamable-HTTP may invoke a later tool callback from the session task,
    after the ASGI request's ContextVars have been reset.  The server is shared
    but its session is not, so retain only the verified principal and route on
    that session and rebind them at callback entry. A transport callback is
    always a bound request, so the restored context is marked bound as well.
    """
    try:
        session = server.request_context.session
    except LookupError:
        return
    if _request_context_bound.get():
        principal = _development_principal.get()
        route_id = _mcp_route_id.get()
        _session_request_contexts[session] = (principal, route_id)
        return
    saved = _session_request_contexts.get(session)
    _development_principal.set(saved[0] if saved is not None else None)
    _mcp_route_id.set(saved[1] if saved is not None else "default")
    _request_context_bound.set(True)


@contextmanager
def mcp_request_context(principal: Any | None, route_id: str = "default") -> Iterator[None]:
    """Bind identity and canonical route for one request, never a cached server."""
    principal_token = _development_principal.set(principal)
    route_token = _mcp_route_id.set(route_id or "default")
    bound_token = _request_context_bound.set(True)
    try:
        with external_protection_context(principal, surface="mcp", mcp_route=route_id or "default"):
            yield
    finally:
        _request_context_bound.reset(bound_token)
        _mcp_route_id.reset(route_token)
        _development_principal.reset(principal_token)


_SIGNATURES_MAX_BYTES = 6 * 1024
_SIGNATURES_TRUNCATED = "[signatures truncated; use the contract reader]"


async def _get_development_operations(principal: Any) -> list[dict[str, Any]]:
    """Get only operations whose declared scope is present on this credential."""
    operations = development_service.list_operations(principal=principal)
    scopes = set(getattr(principal, "scopes", frozenset()))
    return [operation for operation in operations if str(operation.get("scope", "read")) in scopes]


def _operation_signatures(operations: list[dict[str, Any]]) -> str:
    signatures = []
    size = 0
    for operation in operations:
        name = operation.get("name")
        if not isinstance(name, str) or not name:
            continue
        schema = operation.get("input_schema") or {}
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        required_values = schema.get("required") if isinstance(schema, dict) else None
        required = {value for value in required_values if isinstance(value, str)} if isinstance(required_values, list) else set()
        if not isinstance(properties, dict):
            properties = {}
        fields = [f"{field}{'' if field in required else '?'}" for field in properties if isinstance(field, str)]
        signature = f"{name}({', '.join(fields)})"
        encoded_size = len(signature.encode("utf-8")) + 2
        if size + encoded_size + len(_SIGNATURES_TRUNCATED.encode("utf-8")) + 2 > _SIGNATURES_MAX_BYTES:
            signatures.append(_SIGNATURES_TRUNCATED)
            break
        signatures.append(signature)
        size += encoded_size
    return "; ".join(signatures)


async def _development_tools_for_principal(principal: Any) -> list[Tool]:
    operations = await _get_development_operations(principal)
    if not operations:
        return []
    operation_names = [str(operation["name"]) for operation in operations if operation.get("name")]
    operation_descriptions = ", ".join(operation_names)
    tools = [
        Tool(
            name="workspace_development",
            description=(
                "Perform an authorized workspace development operation. Operations are "
                "authorized again when executed; pass only the arguments defined for the "
                "selected operation. Use workspace_development_contract for the complete contract. "
                f"Available operation names: {operation_descriptions}. "
                f"Signatures (? = optional): {_operation_signatures(operations)}"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string", "description": "Authorized workspace identifier."},
                    "operation": {
                        "type": "string",
                        "enum": operation_names,
                        "description": "Development operation to perform.",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "Arguments for the selected operation, matching its documented input schema.",
                        "additionalProperties": True,
                    },
                },
                "required": ["workspace_id", "operation"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="workspace_development_document",
            description="Read a canonical guidance document page. revision is optional only on the first page; continuation must use this document sha256, not context_revision.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "document_id": {"type": "string"},
                    "revision": _DOCUMENT_REVISION_SCHEMA,
                    "offset": _DOCUMENT_OFFSET_SCHEMA,
                },
                "required": ["workspace_id", "document_id"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
        Tool(
            name="workspace_development_contract",
            description="Read an operation contract page. revision is optional only on the first page; continuation must use this contract sha256, not context_revision.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "operation": {"type": "string"},
                    "revision": _DOCUMENT_REVISION_SCHEMA,
                    "offset": _DOCUMENT_OFFSET_SCHEMA,
                },
                "required": ["workspace_id", "operation"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
        Tool(
            name="workspace_development_resources",
            description="Page caller-authorized tools and indexes; long descriptions are explicitly referenced, never truncated.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0, "description": "Item offset; use next_offset from the preceding resource page."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "query": {"type": "string", "maxLength": 120},
                },
                "required": ["workspace_id"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
        Tool(
            name="workspace_development_resource_description",
            description="Read the complete hash-pinned configured description referenced by a resource page.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "resource_id": {"type": "string"},
                    "revision": _DOCUMENT_REVISION_SCHEMA,
                    "offset": _DOCUMENT_OFFSET_SCHEMA,
                },
                "required": ["workspace_id", "resource_id"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
        Tool(
            name="workspace_development_resource_contract",
            description="Read the complete hash-pinned schema and controls for one authorized resource.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "resource_id": {"type": "string"},
                    "revision": _DOCUMENT_REVISION_SCHEMA,
                    "offset": _DOCUMENT_OFFSET_SCHEMA,
                },
                "required": ["workspace_id", "resource_id"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
        Tool(
            name="workspace_development_facts",
            description="Read a hash-pinned page of authorized live workspace facts omitted from compact context.",
            inputSchema={
                "type": "object",
                "properties": {"workspace_id": {"type": "string"}, "revision": _DOCUMENT_REVISION_SCHEMA, "offset": _DOCUMENT_OFFSET_SCHEMA},
                "required": ["workspace_id"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
        Tool(
            name="workspace_development_context",
            description="Retrieve the current authorized workspace development context. Set compact to true for names and scopes instead of detailed contract references.",
            inputSchema={
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string", "description": "Authorized workspace identifier."},
                    "compact": {
                        "type": "boolean",
                        "description": "Omit detailed operation references; contracts remain available through the contract reader.",
                    },
                },
                "required": ["workspace_id"],
                "additionalProperties": False,
            },
            annotations=_READ_ONLY_ANNOTATIONS,
        ),
    ]
    if getattr(principal, "auth_source", None) == "user" and account_development_service.can_use_account_tools(principal):
        tools.extend(
            (
                Tool(
                    name="workspace_development_workspaces",
                    description="List workspaces available to the verified user. Use full workspace IDs for later calls.",
                    inputSchema=AccountWorkspaceListRequest.model_json_schema(),
                    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True),
                ),
                Tool(
                    name="workspace_development_create",
                    description=(
                        "Create a workspace only when the user explicitly requests it, using a required idempotency key. "
                        "Retry an uncertain outcome with the same key; do not change keys to retry."
                    ),
                    inputSchema=AccountWorkspaceCreateRequest.model_json_schema(),
                    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True),
                ),
            )
        )
    return tools


def _development_error(code: str, message: Any, *, hint: str | None = None, next_operation: str | None = None) -> CallToolResult:
    # Error construction must remain safe even when the original error is huge.
    safe_code = code if len(str(code).encode("utf-8")) <= 128 else "operation_failed"
    try:
        error = {"code": safe_code, "message": message}
        if hint:
            error["hint"] = hint
        if next_operation:
            error["next_operation"] = next_operation
        text = serialize_mcp_payload({"error": error})
    except Exception:
        text = serialize_mcp_payload({"error": {"code": safe_code, "message": "Error response truncated", "truncated": True}})
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=True)


def _account_error(exc: Exception, *, operation: str) -> CallToolResult:
    """Return only stable account-operation failures and bounded retry metadata."""
    status_code = getattr(exc, "status_code", None)
    detail = getattr(exc, "detail", None)
    detail_code = detail.get("code") if isinstance(detail, dict) else detail
    safe_detail_code = detail_code if isinstance(detail_code, str) and detail_code in _SAFE_ACCOUNT_ERROR_CODES else None
    code = safe_detail_code or ("create_unavailable" if operation == "workspace_development_create" else "operation_failed")
    if status_code == 503 and detail_code == "account_tools_unavailable":
        code = "account_tools_unavailable"
    if status_code == 409 and detail_code == "idempotency_key_conflict":
        code = "idempotency_key_conflict"
    payload: dict[str, Any] = {"code": code, "message": "Account workspace operation failed."}
    retry_after = detail.get("retry_after") if isinstance(detail, dict) else None
    if status_code == 429 and isinstance(retry_after, int) and not isinstance(retry_after, bool) and retry_after >= 0:
        payload["retry_after"] = retry_after
    return CallToolResult(content=[TextContent(type="text", text=serialize_mcp_payload({"error": payload}))], isError=True)


def _development_refusal_detail(exc: Exception) -> dict[str, str] | None:
    """Recognize only the complete public refusal contract from an exception."""
    public_detail = getattr(exc, "public_detail", None)
    value = public_detail() if callable(public_detail) else getattr(exc, "detail", None)
    if not isinstance(value, dict):
        return None
    required = ("code", "message", "reason", "next_step", "request_id")
    if any(not isinstance(value.get(key), str) or not value[key].strip() for key in required):
        return None
    detail = {key: value[key] for key in required}
    if isinstance(value.get("reason_code"), str) and value["reason_code"].strip():
        detail["reason_code"] = value["reason_code"]
    for key in ("recovery_action", "execution_status"):
        if isinstance(value.get(key), str) and value[key].strip():
            detail[key] = value[key]
    return detail


def _development_refusal_error(detail: dict[str, str]) -> CallToolResult:
    """Serialize a public refusal unchanged without nesting it as a message."""
    try:
        text = serialize_mcp_payload({"error": detail})
    except Exception:
        text = serialize_mcp_payload({"error": {"code": "operation_failed", "message": "Error response truncated", "truncated": True}})
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=True)


async def _development_result(result: Any, *, operation: str, execution_completed: bool = True) -> CallToolResult:
    """Release development resource/context bundles only after authorization."""
    await authorize_external_content(
        release_candidate(result),
        direction="outbound",
        principal=get_request_development_principal(),
        surface="development",
        mcp_route=_mcp_route_id.get(),
        tool_id=operation,
        operation=operation,
        execution_completed=execution_completed,
    )
    return CallToolResult(content=[TextContent(type="text", text=serialize_mcp_payload(result, limit=None))])


async def _execute_development_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
    """Dispatch a development MCP tool through the shared service layer."""
    principal = get_request_development_principal()
    if principal is None:
        return _development_error("authentication_required", "A session, MCP OAuth user token, or workspace development credential is required.")

    if name in _ACCOUNT_TOOL_NAMES:
        return await _execute_account_tool(name, principal, arguments)

    workspace_id = arguments.get("workspace_id")
    if not isinstance(workspace_id, str) or not workspace_id:
        return _development_error("invalid_arguments", "workspace_id is required.")
    reader_names = _READER_TOOL_NAMES
    operation = "context" if name == "workspace_development_context" else arguments.get("operation")
    if name not in reader_names and (not isinstance(operation, str) or not operation):
        return _development_error("invalid_arguments", "operation is required.")
    operation_arguments = {} if name == "workspace_development_context" else arguments.get("arguments", {})
    compact = arguments.get("compact", False) if name == "workspace_development_context" else False
    if not isinstance(compact, bool):
        return _development_error("invalid_arguments", "compact must be a boolean.")
    if not isinstance(operation_arguments, dict):
        return _development_error("invalid_arguments", "arguments must be an object.")

    allowed_names: set[str] = set()
    try:
        allowed_names = {str(item["name"]) for item in await _get_development_operations(principal) if item.get("name")}
        if name in reader_names:
            # Static readers need only a fresh ACL check; dynamic readers obtain
            # the caller-filtered context needed for their material.
            operations = await development_service.list_authorized_operations(principal, workspace_id)
            if name in {"workspace_development_document", "workspace_development_contract"}:
                full_context = {}
            elif name == "workspace_development_facts":
                full_context = await development_service.execute(principal, workspace_id, "context", {})
            else:
                full_context = {"capabilities": await development_service.get_resource_catalog(principal, workspace_id)}
            if name == "workspace_development_document":
                result = read_document(str(arguments.get("document_id", "")), arguments.get("revision"), offset=int(arguments.get("offset", 0)))
            elif name == "workspace_development_contract":
                result = read_operation_contract(
                    str(arguments.get("operation", "")), arguments.get("revision"), operations=operations, offset=int(arguments.get("offset", 0))
                )
            elif name == "workspace_development_resource_description":
                result = read_resource_description(
                    full_context, resource_id=str(arguments.get("resource_id", "")), revision=arguments.get("revision"), offset=int(arguments.get("offset", 0))
                )
            elif name == "workspace_development_resource_contract":
                result = read_resource_contract(
                    full_context, resource_id=str(arguments.get("resource_id", "")), revision=arguments.get("revision"), offset=int(arguments.get("offset", 0))
                )
            elif name == "workspace_development_facts":
                result = read_context_facts(full_context, arguments.get("revision"), offset=int(arguments.get("offset", 0)))
            else:
                result = read_resources(full_context, offset=arguments.get("offset", 0), limit=arguments.get("limit", 20), query=arguments.get("query"))
            return await _development_result(result, operation=name)
        if operation not in allowed_names:
            return _development_error("operation_not_allowed", "The requested operation is not available for this credential.")
        if operation == "resources":
            unknown_resource_arguments = set(operation_arguments) - {"offset", "limit", "query"}
            if unknown_resource_arguments:
                return _development_error("invalid_arguments", "Resource paging arguments are invalid.")
            _validate_resource_page(
                operation_arguments.get("offset", 0),
                operation_arguments.get("limit", 20),
                operation_arguments.get("query"),
            )
            catalog = await development_service.get_resource_catalog(principal, workspace_id)
            result = read_resources(
                {"capabilities": catalog},
                offset=operation_arguments.get("offset", 0),
                limit=operation_arguments.get("limit", 20),
                query=operation_arguments.get("query"),
            )
            return await _development_result(result, operation=operation)
        result = await development_service.execute(principal, workspace_id, operation, operation_arguments)
        if operation == "context":
            result = build_compact_context(result, operations=await _get_development_operations(principal), workspace_id=workspace_id, compact=compact)
        return await _development_result(result, operation=operation)
    except Exception as exc:
        # The shared service remains the authorization boundary. Keep failures
        # structured without returning a traceback through MCP.
        refusal = _development_refusal_detail(exc)
        if refusal is not None:
            return _development_refusal_error(refusal)
        status_code = getattr(exc, "status_code", None)
        detail = getattr(exc, "detail", None)
        message = detail if detail is not None else str(exc)
        code = (
            str(detail.get("code"))
            if isinstance(detail, dict) and detail.get("code")
            else ("operation_failed" if status_code is None else f"http_{status_code}")
        )
        hint = None
        next_operation = None
        if code in {"runtime_session_stale", "runtime_not_running"}:
            hint = "Check runtime status and context. An editor with exec scope can explicitly start the runtime; otherwise ask the workspace owner. Afterward review authoritative files and job state."
            if "runtime_status" in allowed_names:
                next_operation = "runtime_status"
        elif code == "file_authority_changed":
            hint = "Refresh the authoritative file manifest before preparing new changes."
            if "files_manifest" in allowed_names:
                next_operation = "files_manifest"
        elif code == "exec_job_not_found":
            hint = "Check the available exec jobs; the requested job is no longer available."
            if "exec_list" in allowed_names:
                next_operation = "exec_list"
        elif code == "content_hash_conflict":
            hint = "Re-read the authoritative file and its hash before preparing a new change."
            if "file_read" in allowed_names:
                next_operation = "file_read"
        elif code in {"patch_target_not_found", "patch_ambiguous"} or (operation == "file_patch" and status_code == 409 and detail == "Patch target not found"):
            hint = "Re-read the authoritative file and prepare an exact, unique patch."
            if "file_read" in allowed_names:
                next_operation = "file_read"
        elif code == "stale_revision":
            hint = (
                f"Restart {name} at offset zero to obtain its current revision."
                if name in reader_names
                else "Restart the relevant reader at offset zero to obtain its current revision."
            )
            if "context" in allowed_names:
                next_operation = "context"
        if hint and isinstance(message, dict):
            message = {key: value for key, value in message.items() if key not in {"hint", "next_operation"}}
        return _development_error(code, message or "Workspace development operation failed.", hint=hint, next_operation=next_operation)


async def _execute_account_tool(name: str, principal: Any, arguments: dict[str, Any]) -> CallToolResult:
    """Run an account operation with transport protection around every outcome."""
    if not account_development_service.can_use_account_tools(principal):
        return _development_error("account_tools_unavailable", "Account workspace tools are unavailable for this identity.")
    request_model = AccountWorkspaceListRequest if name == "workspace_development_workspaces" else AccountWorkspaceCreateRequest
    try:
        request = request_model.model_validate(arguments)
    except Exception:
        return _development_error("invalid_arguments", "Account workspace arguments are invalid.")
    try:
        await authorize_external_content(
            request.model_dump(), direction="inbound", principal=principal, surface="development", mcp_route=_mcp_route_id.get(), tool_id=name, operation=name
        )
        if name == "workspace_development_workspaces":
            assert isinstance(request, AccountWorkspaceListRequest)
            result = await account_development_service.list_workspaces(principal, request)
        else:
            assert isinstance(request, AccountWorkspaceCreateRequest)
            result = await account_development_service.create_workspace(principal, request)
        return await _development_result(result, operation=name, execution_completed=result.get("status") == "completed")
    except Exception as exc:
        refusal = _development_refusal_detail(exc)
        if refusal is not None:
            return _development_refusal_error(refusal)
        try:
            await authorize_external_content(
                {"error": "Account workspace operation failed."},
                direction="outbound",
                principal=principal,
                surface="development",
                mcp_route=_mcp_route_id.get(),
                tool_id=name,
                operation=name,
            )
        except Exception as release_exc:
            release_refusal = _development_refusal_detail(release_exc)
            if release_refusal is not None:
                return _development_refusal_error(release_refusal)
            return _development_error("operation_failed", "Account workspace operation failed.")
        logger.warning("Account workspace MCP dispatch failed exception_type=%s", type(exc).__name__)
        return _account_error(exc, operation=name)


# Default MCP server identity (brandable from settings)
_DEFAULT_MCP_SERVER_ID = "ragtime"
_mcp_server_state: dict[str, Any] = {
    "id": _DEFAULT_MCP_SERVER_ID,
    "server": None,
}

# Cache of custom route servers
_custom_route_servers: dict[str, Server] = {}
_custom_route_adapters: dict[str, MCPToolAdapter] = {}

# Cache of default route filter servers (keyed by filter ID)
_default_filter_servers: dict[str, Server] = {}
_default_filter_adapters: dict[str, MCPToolAdapter] = {}

# Active MCP sessions (for best-effort tools/list_changed notifications)
_active_sessions: weakref.WeakSet[ServerSession] = weakref.WeakSet()

# Callbacks invoked when tools/routes change (used by HTTP transport layer caches)
_tools_changed_callbacks: list[Callable[[], None]] = []
_default_route_skills: list[SkillRecord] | None = None
_default_route_skills_generation = 0
_default_route_skill_set: contextvars.ContextVar[RouteSkillSet | None] = contextvars.ContextVar("default_route_skill_set", default=None)


async def get_default_route_skills() -> list[SkillRecord]:
    global _default_route_skills
    if _default_route_skills is None:
        generation = _default_route_skills_generation
        try:
            records = await list_enabled_skill_records(SKILL_OWNER_ROUTE, DEFAULT_ROUTE_OWNER_ID)
        except Exception:
            logger.exception("Failed to load default route instruction skills")
            return []
        if generation == _default_route_skills_generation:
            _default_route_skills = records
        return records
    return _default_route_skills


@asynccontextmanager
async def default_route_skills_context() -> AsyncIterator[None]:
    records = await get_default_route_skills()
    inline_always = False
    if records and _general_tools_allowed(get_request_development_principal()):
        try:
            inline_always = not await classification_required()
        except Exception:
            logger.exception("Failed to resolve content protection for default route skills")
    token = _default_route_skill_set.set(RouteSkillSet(records, inline_always))
    try:
        yield
    finally:
        _default_route_skill_set.reset(token)


async def _load_default_route_skill_set() -> RouteSkillSet:
    return _default_route_skill_set.get() or RouteSkillSet([], False)


def _to_mcp_server_id(server_name: str | None) -> str:
    """Convert display name into a stable MCP server identifier."""
    sanitized = safe_tool_name(server_name)
    # MCP server ids conventionally use dash separators.
    return sanitized.replace("_", "-") or _DEFAULT_MCP_SERVER_ID


def _create_server(server_id: str) -> Server:
    """Create a new MCP server instance with default handlers registered."""
    server = Server(server_id)
    _enable_dynamic_tool_refresh(server)
    _enable_default_route_instructions(server, development_tools=True)
    _register_handlers(server, development_tools=True, route_id=DEFAULT_ROUTE_OWNER_ID, route_skills_loader=_load_default_route_skill_set)
    return server


def _enable_dynamic_tool_refresh(server: Server) -> None:
    """Advertise tools/listChanged by default for all Ragtime MCP servers."""
    original_create_initialization_options = server.create_initialization_options

    def create_initialization_options_with_tool_refresh(
        notification_options: NotificationOptions | None = None,
        experimental_capabilities: dict[str, dict[str, Any]] | None = None,
    ):
        effective_notification_options = notification_options
        if effective_notification_options is None:
            effective_notification_options = NotificationOptions(tools_changed=True)

        return original_create_initialization_options(
            notification_options=effective_notification_options,
            experimental_capabilities=experimental_capabilities,
        )

    server_any = cast(Any, server)
    server_any.create_initialization_options = create_initialization_options_with_tool_refresh


def _enable_default_route_instructions(server: Server, *, development_tools: bool) -> None:
    original = server.create_initialization_options

    def create_initialization_options_with_guidance(
        notification_options: NotificationOptions | None = None,
        experimental_capabilities: dict[str, dict[str, Any]] | None = None,
    ):
        options = original(notification_options=notification_options, experimental_capabilities=experimental_capabilities)
        if not _request_context_bound.get():
            general, workspace, skill_set = True, development_tools, RouteSkillSet([], False)
        else:
            principal = get_request_development_principal()
            general = _general_tools_allowed(principal)
            workspace = principal is not None and development_tools
            skill_set = (_default_route_skill_set.get() or RouteSkillSet([], False)) if general else RouteSkillSet([], False)
        instructions = default_route_instructions(
            general_tools=general, workspace_tools=workspace, route_skills=skill_set.records, inline_always=skill_set.inline_always
        )
        return options.model_copy(update={"instructions": instructions})

    cast(Any, server).create_initialization_options = create_initialization_options_with_guidance


def register_tools_changed_callback(callback: Callable[[], None]) -> None:
    """Register a callback to run when MCP tools/routes are invalidated."""
    if callback in _tools_changed_callbacks:
        return
    _tools_changed_callbacks.append(callback)


def _track_active_session(server: Server) -> None:
    """Track the current MCP session if running inside a request context."""
    try:
        session = server.request_context.session
    except LookupError:
        return
    _active_sessions.add(session)


async def _notify_active_sessions_tool_list_changed() -> None:
    """Best-effort broadcast of tools/list_changed to active MCP sessions."""
    if not _active_sessions:
        return

    for session in list(_active_sessions):
        try:
            await session.send_tool_list_changed()
        except Exception:
            logger.debug("Failed to send tools/list_changed to MCP session")


async def get_mcp_server() -> Server:
    """Get the default MCP server and refresh branding from current settings."""
    app_settings = await get_app_settings()
    configured_name = str(app_settings.get("server_name", "Ragtime") or "Ragtime")
    # Use the slug only for state change detection; the Server() display name uses
    # the configured value directly so `serverInfo.name` in MCP initialize responses
    # does not collide with other MCP servers a client may have configured locally.
    # Compare by display name (not slug) so serverInfo.name is always the full
    # configured value and the server is recreated whenever branding changes.
    current_server_id = str(_mcp_server_state["id"])
    if configured_name != current_server_id:
        _mcp_server_state["server"] = _create_server(configured_name)
        # Keep legacy module-level export in sync for backward compatibility.
        globals()["mcp_server"] = _mcp_server_state["server"]
        logger.info("Updated MCP server name to %s from Server Branding", configured_name)
        _mcp_server_state["id"] = configured_name
    return cast(Server, _mcp_server_state["server"])


def get_mcp_server_id() -> str:
    """Return the current default MCP server identifier."""
    return str(_mcp_server_state["id"])


def notify_tools_changed() -> None:
    """
    Notify that tools have changed.

    This invalidates the MCP tool cache so the next tools/list request
    returns the updated list. In stateless mode, clients poll for changes
    when they see listChanged: true in server capabilities.
    """
    # Drop the shared tool-config cache so the next rebuild reads fresh
    # ToolConfig rows (e.g. an updated allow_write flag). This keeps the
    # signal self-contained for callers that do not separately invalidate it.
    global _default_route_skills, _default_route_skills_generation
    _default_route_skills = None
    _default_route_skills_generation += 1
    invalidate_settings_cache()
    mcp_tool_adapter.invalidate_cache()
    # The long-lived default SDK server also validates against its last
    # listing, including the previous maximum after a tool setting changes.
    cast(Server, _mcp_server_state["server"])._tool_cache.clear()
    # Also invalidate all custom route adapters
    for adapter in _custom_route_adapters.values():
        adapter.invalidate_cache()
    # Invalidate default filter adapters
    for adapter in _default_filter_adapters.values():
        adapter.invalidate_cache()
    # Clear all server caches (they'll be recreated with new config)
    _custom_route_servers.clear()
    _custom_route_adapters.clear()
    _default_filter_servers.clear()
    _default_filter_adapters.clear()

    # Notify additional cache owners (e.g., HTTP route-level server caches)
    for callback in _tools_changed_callbacks:
        try:
            callback()
        except Exception:
            logger.exception("Failed to run MCP tools-changed callback")

    # Best-effort notify connected sessions (if transport/session supports it)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        loop.create_task(_notify_active_sessions_tool_list_changed())

    logger.info("MCP tool cache invalidated - tools list has changed")


def _register_handlers(
    server: Server,
    adapter: MCPToolAdapter | None = None,
    route_filter: McpRouteFilter | None = None,
    *,
    development_tools: bool = True,
    route_id: str | None = None,
    route_skills_loader: Callable[[], Awaitable[RouteSkillSet]] | None = None,
) -> None:
    """Register MCP protocol handlers on the server instance."""

    # Use provided adapter or default
    tool_adapter = adapter if adapter else mcp_tool_adapter

    async def skill_catalog() -> SkillCatalogResult:
        principal = get_request_development_principal()
        if not _general_tools_allowed(principal):
            return [], {}
        definitions = await tool_adapter.get_available_skill_sources(route_filter=route_filter, subject=_request_mcp_acl_subject(principal))
        route_skills = await route_skills_loader() if route_skills_loader else RouteSkillSet([], False)
        return definitions, visible_skills(definitions, route_id, route_skills.records)

    def skill_tool_id(uri: str) -> str | None:
        owner = parse_skill_uri(uri)
        return owner[1] if owner and owner[0] == SKILL_OWNER_TOOL else None

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        """
        List all available tools.

        Tools are dynamically discovered from the ToolConfig database.
        Only healthy tools (passing heartbeat check) are exposed.
        """
        _bind_session_request_context(server)
        tools: list[Tool] = []
        _track_active_session(server)

        try:
            principal = get_request_development_principal()
            # A workspace development credential is deliberately not a general
            # MCP route credential. It can see only its workspace development
            # tools, never the legacy global tool catalog.
            if _general_tools_allowed(principal):
                subject = _request_mcp_acl_subject(principal)
                tool_definitions = await tool_adapter.get_available_tools(route_filter=route_filter, subject=subject)
                route_skills = await route_skills_loader() if route_skills_loader else RouteSkillSet([], False)
                skills = visible_skills(tool_definitions, route_id, route_skills.records)
                collision = any(definition.name == READ_SKILL_TOOL_NAME for definition in tool_definitions)
                if collision and skills:
                    logger.warning("Skipping built-in read_skill: a configured tool already uses that name")

                for tool_def in tool_definitions:
                    input_schema = tool_adapter.tool_input_schema(tool_def)
                    description = tool_def.description.split("\nSkills:", 1)[0] if collision else tool_def.description
                    if tool_def.is_synthetic:
                        tools.append(
                            Tool(
                                name=tool_def.name,
                                description=description,
                                inputSchema=input_schema,
                                annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=True),
                            )
                        )
                    else:
                        tools.append(
                            Tool(
                                name=tool_def.name,
                                description=description,
                                inputSchema=input_schema,
                                annotations=(
                                    ToolAnnotations(
                                        readOnlyHint=not (
                                            destructive := bool(
                                                any_effective_write(tool_def.tool_config)
                                                or (tool_def.tool_config.get("connection_config") or {}).get("allow_scripts")
                                            )
                                        ),
                                        destructiveHint=destructive,
                                    )
                                    if tool_def.tool_config.get("tool_type") == "solidworks"
                                    else None
                                ),
                            )
                        )

                if skills and not collision:
                    tools.append(
                        Tool(
                            name=READ_SKILL_TOOL_NAME,
                            description=read_skill_description(skills, inline_route_always=route_skills.inline_always),
                            inputSchema=_READ_SKILL_INPUT_SCHEMA,
                        )
                    )

                proposals = proposal_catalog(tool_definitions)
                proposal_collision = any(definition.name == PROPOSE_SKILL_TOOL_NAME for definition in tool_definitions)
                if proposal_collision and proposals.tools:
                    logger.warning("Skipping built-in propose_skill: a configured tool already uses that name")
                user_id = str(getattr(principal, "user_id", "") or "")
                if _proposal_available(principal, user_id, proposals, tool_definitions):
                    tools.append(Tool(name=PROPOSE_SKILL_TOOL_NAME, description=PROPOSE_SKILL_DESCRIPTION, inputSchema=PROPOSE_SKILL_INPUT_SCHEMA))

            if principal is not None and development_tools:
                # Definitions are rebuilt per request because the operation
                # list is scope-dependent. The shared adapter remains cached.
                tools.extend(await _development_tools_for_principal(principal))

            logger.debug(f"MCP list_tools: exposing {len(tools)} tools")

        except Exception as e:
            logger.exception(f"Error listing MCP tools: {e}")
            # Return empty list on error - better than crashing

        return tools

    # The SDK caches the tools returned by list_tools for input validation
    # across stateless requests. Apply transport limits to response copies only:
    # a later call can negotiate a different transport, even on the same route.
    list_canonical_tools = server.request_handlers[ListToolsRequest]

    async def list_for_transport(request: ListToolsRequest) -> ServerResult:
        result = await list_canonical_tools(request)
        if tool_adapter.http_call_limit_enabled and isinstance(result.root, ListToolsResult):
            limit = await tool_adapter.get_http_call_timeout_limit()
            result.root.tools = [
                tool.model_copy(update={"inputSchema": tool_adapter.limit_input_schema(tool.inputSchema, limit)}) for tool in result.root.tools
            ]
        return result

    server.request_handlers[ListToolsRequest] = list_for_transport

    async def run_tool_call(
        name: str,
        arguments: dict[str, Any],
        *,
        access: EffectiveAccess | None = None,
        resolved_definition: MCPToolDefinition | None = None,
        catalog: SkillCatalogResult | None = None,
        resolved: bool = False,
    ) -> list[TextContent] | CallToolResult:
        """
        Execute a tool and return the result.

        Args:
            name: Tool name (e.g., "query_production_db")
            arguments: Tool arguments from MCP client
            access: This call's resolved grants, shared so the caller is resolved once
            resolved_definition: The definition this call was validated against, reused for execution
            catalog: This call's skill catalog, shared so skill tools read it once
            resolved: True when call_tool_for_caller already resolved resolved_definition for this call

        Returns:
            List containing a single TextContent with the result
        """
        _bind_session_request_context(server)
        _track_active_session(server)
        logger.info(f"MCP call_tool: {name}")
        # Arguments are untrusted content and must not enter ordinary logs.

        try:
            principal = get_request_development_principal()
            subject = _request_mcp_acl_subject(principal)
            if resolved:
                # The resolved row already names its canonical ID; no lookup is needed.
                resolved_id = str(resolved_definition.tool_config.get("id") or "") if resolved_definition is not None else ""
                canonical_tool_id = resolved_id or name
            else:
                canonical_tool_id = await tool_adapter.resolve_canonical_tool_id(name, route_filter, subject=subject, access=access)
            await authorize_external_content(
                arguments,
                direction="inbound",
                principal=get_request_development_principal(),
                surface="mcp",
                mcp_route=_mcp_route_id.get(),
                tool_id=canonical_tool_id,
                operation="tools/call",
            )
            if name in _DEVELOPMENT_TOOL_NAMES:
                if not development_tools:
                    return _development_error("tool_not_available", "Workspace development tools are available only on the default MCP route.")
                return await _execute_development_tool(name, arguments)

            if name == PROPOSE_SKILL_TOOL_NAME and not _general_tools_allowed(principal):
                return _development_error("tool_not_available", "propose_skill is not available to this identity.")
            if not _general_tools_allowed(principal):
                return _development_error("tool_not_available", "This identity cannot call legacy MCP tools.")

            if name == READ_SKILL_TOOL_NAME:
                definitions, skills = catalog if catalog is not None else await skill_catalog()
                if not any(definition.name == READ_SKILL_TOOL_NAME for definition in definitions):
                    uri = str(arguments.get("uri", ""))
                    skill = skills.get(uri)
                    if skill is None:
                        return _development_error("skill_not_available", "Skill is not available.")
                    result = render_skill_markdown(skill[0])
                    await authorize_external_content(
                        result,
                        direction="outbound",
                        principal=principal,
                        surface="mcp",
                        mcp_route=_mcp_route_id.get(),
                        tool_id=skill_tool_id(uri),
                        operation="tools/call",
                        execution_completed=True,
                    )
                    return [TextContent(type="text", text=result)]

            if name == PROPOSE_SKILL_TOOL_NAME:
                definitions, _ = catalog if catalog is not None else await skill_catalog()
                proposals = proposal_catalog(definitions)
                if not any(definition.name == PROPOSE_SKILL_TOOL_NAME for definition in definitions):
                    user_id = str(getattr(principal, "user_id", "") or "")
                    if not _proposal_available(principal, user_id, proposals, definitions):
                        return _development_error("tool_not_available", "propose_skill is not available to this identity.")
                    try:
                        proposal_payload = await propose_skill(proposals, SkillProposer(user_id, "mcp", _mcp_route_id.get()), arguments)
                    except SkillProposalError as error:
                        return _development_error(error.code, error.message)
                    return [TextContent(type="text", text=json.dumps(proposal_payload))]

            # Scoped callers and filtered routes are both checked at call time, so a
            # denied tool never reaches an executor. The effective filter already
            # carries the caller's grants. A skill-named tool that is not a built-in
            # reaches here without grants, so resolve them once, here.
            if route_filter is not None or subject is not None:
                if resolved:
                    # resolve_tool_definition_for_call already proved this exact definition is selected and granted.
                    authorized = resolved_definition is not None
                else:
                    if access is None:
                        access = await tool_adapter.resolve_effective_route_filter(route_filter, subject=subject)
                    effective_filter, _ = access
                    authorized = effective_filter is not None and await tool_adapter.is_tool_allowed_by_route_filter(name, effective_filter)
                if not authorized:
                    logger.warning(f"Tool '{name}' not allowed by route filter")
                    return [
                        TextContent(
                            type="text",
                            text=f"Error: Tool '{name}' is not available",
                        )
                    ]

            synthetic_transfer = name == "ssh_transfer" and (
                resolved_definition.is_synthetic
                if resolved_definition is not None
                else not resolved and await tool_adapter.get_ssh_transfer_definition(route_filter, subject=subject, access=access) is not None
            )
            if synthetic_transfer:
                # The synthetic tool must be resolved against the route again at
                # call time; never use a global adapter cache for its endpoints.
                principal = get_request_development_principal()
                workspace_read = workspace_write = None
                principal_user_id = str(getattr(principal, "user_id", "") or "")
                if principal_user_id and getattr(principal, "credential_id", None) is None:
                    workspace_read, workspace_write = build_workspace_file_callbacks(
                        user_id=principal_user_id,
                        is_admin=bool(getattr(principal, "is_admin", False)),
                    )

                # stdio callbacks do not pass through the ASGI request wrapper.
                # Bind a fresh transport context so endpoint-scoped protection
                # sees the same trusted identity/route as the outer guards.
                with mcp_request_context(principal, _mcp_route_id.get()):
                    result = await tool_adapter.execute_ssh_transfer(
                        arguments,
                        route_filter,
                        subject=subject,
                        workspace_read=workspace_read,
                        workspace_write=workspace_write,
                        access=access,
                        resolved_definition=resolved_definition,
                    )
            else:
                result = await tool_adapter.execute_tool(
                    name,
                    arguments,
                    route_filter=route_filter,
                    subject=subject,
                    access=access,
                    resolved_definition=resolved_definition,
                )
            await authorize_external_content(
                result,
                direction="outbound",
                principal=get_request_development_principal(),
                surface="mcp",
                mcp_route=_mcp_route_id.get(),
                tool_id=canonical_tool_id,
                operation="tools/call",
                execution_completed=True,
            )

            content = [TextContent(type="text", text=result)]
            if not synthetic_transfer and await tool_adapter.is_solidworks_tool(name):
                try:
                    extras = await build_artifact_content(result)
                    return CallToolResult(content=[*content, *extras])
                except Exception:
                    logger.debug("Unable to build SolidWorks artifact content")
            return content

        except Exception as e:
            detail = public_error_detail(e)
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps({"error": detail}, sort_keys=True))],
                isError=True,
            )

    async def plan_tool_call(name: str) -> _ToolCallPlan:
        """Resolve one tools/call's schema, grants and definition, each at most once.

        A tool the route does not select gets no plan entries, so its schema never
        leaks through a validation error and the call reports it as unavailable.
        """
        principal = get_request_development_principal()
        if name in _DEVELOPMENT_TOOL_NAMES:
            if principal is None or not development_tools:
                return _ToolCallPlan()
            schema = next((tool.inputSchema for tool in await _development_tools_for_principal(principal) if tool.name == name), None)
            return _ToolCallPlan(input_schema=schema)
        if not _general_tools_allowed(principal):
            return _ToolCallPlan()
        plan = _ToolCallPlan()
        if name in _SKILL_TOOL_NAMES:
            # The catalog is read once: it serves the collision check and the skill dispatch.
            plan.catalog = await skill_catalog()
            if not any(definition.name == name for definition in plan.catalog[0]):
                plan.input_schema = _READ_SKILL_INPUT_SCHEMA if name == READ_SKILL_TOOL_NAME else PROPOSE_SKILL_INPUT_SCHEMA
                return plan
        subject = _request_mcp_acl_subject(principal)
        plan.access = await tool_adapter.resolve_effective_route_filter(route_filter, subject=subject)
        plan.definition = await tool_adapter.resolve_tool_definition_for_call(name, route_filter=route_filter, subject=subject, access=plan.access)
        # Without a route or subject nothing is checked, so the call keeps the direct-call fallback.
        plan.resolved = route_filter is not None or subject is not None
        if plan.definition is not None:
            plan.input_schema = tool_adapter.tool_input_schema(plan.definition)
        return plan

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent] | CallToolResult:
        return await run_tool_call(name, arguments)

    async def call_tool_for_caller(request: CallToolRequest) -> ServerResult:
        """Validate and run a call against this caller's own schema.

        The SDK validates against `server._tool_cache`, which every caller on this
        shared Server writes. One caller's listing could then hide or reshape a tool
        for another. This handler resolves the schema per request and never reads
        that cache.
        """
        name = request.params.name
        arguments = request.params.arguments or {}
        try:
            plan = await plan_tool_call(name)
            if plan.input_schema is not None:
                try:
                    jsonschema.validate(instance=arguments, schema=plan.input_schema)
                except jsonschema.ValidationError as error:
                    return server._make_error_result(f"Input validation error: {error.message}")
            results = await run_tool_call(
                name,
                arguments,
                access=plan.access,
                resolved_definition=plan.definition,
                catalog=plan.catalog,
                resolved=plan.resolved,
            )
        except Exception as error:
            return server._make_error_result(str(error))
        if isinstance(results, CallToolResult):
            return ServerResult(results)
        return ServerResult(CallToolResult(content=[*results], isError=False))

    server.request_handlers[CallToolRequest] = call_tool_for_caller

    @server.list_resources()
    async def list_resources() -> list[Resource]:
        _bind_session_request_context(server)
        _, skills = await skill_catalog()
        return [
            Resource(uri=AnyUrl(uri), name=skill["name"], description=skill["description"], mimeType=SKILL_MARKDOWN_MIME_TYPE)
            for uri, (skill, _) in skills.items()
        ]

    @server.read_resource()
    async def read_resource(uri: AnyUrl) -> list[ReadResourceContents]:
        _bind_session_request_context(server)
        _, skills = await skill_catalog()
        skill = skills.get(str(uri))
        if skill is None:
            raise ValueError("Skill is not available.")
        result = render_skill_markdown(skill[0])
        await authorize_external_content(
            result,
            direction="outbound",
            principal=get_request_development_principal(),
            surface="mcp",
            mcp_route=_mcp_route_id.get(),
            tool_id=skill_tool_id(str(uri)),
            operation="resources/read",
            execution_completed=True,
        )
        return [ReadResourceContents(content=result, mime_type=SKILL_MARKDOWN_MIME_TYPE)]


def _saved_route_filter(record: Any, settings: dict[str, Any]) -> McpRouteFilter:
    """Only the combined document toggle represents an all-index grant."""
    documents = list(record.selectedDocumentIndexes or [])
    combined = settings.get("aggregate_search", True) and record.includeKnowledgeSearch
    return McpRouteFilter(
        tool_config_ids=[selection.toolConfigId for selection in record.toolSelections or []],
        include_knowledge_search=record.includeKnowledgeSearch,
        include_git_history=record.includeGitHistory,
        selected_document_indexes=None if combined and not documents else documents,
        selected_filesystem_indexes=list(record.selectedFilesystemIndexes or []),
        selected_schema_indexes=list(record.selectedSchemaIndexes or []),
    )


async def get_custom_route_server(
    route_path: str,
) -> tuple[Server, MCPToolAdapter, bool, str | None, str | None, str | None, str | None] | None:
    """
    Get or create an MCP server for a custom route.

    Args:
        route_path: The route path suffix (e.g., 'my_toolset')

    Returns:
        Tuple of (Server, MCPToolAdapter, require_auth, auth_password, auth_method,
        allowed_group, auth_client_id) or None if route not found
    """
    # Check cache first
    if route_path in _custom_route_servers:
        adapter = _custom_route_adapters.get(route_path, mcp_tool_adapter)
        # Need to fetch require_auth, authPassword, authMethod, allowedLdapGroup from db
        db = await get_db()
        route = await db.mcprouteconfig.find_unique(where={"routePath": route_path})
        if route and route.enabled:
            return (
                _custom_route_servers[route_path],
                adapter,
                route.requireAuth,
                route.authPassword,
                route.authMethod,
                route.allowedLdapGroup,
                getattr(route, "authClientId", None),
            )
        return None

    db = await get_db()

    # Find the route configuration
    route = await db.mcprouteconfig.find_unique(
        where={"routePath": route_path},
        include={"toolSelections": True, "instructionSkills": True},
    )

    if not route or not route.enabled:
        return None

    app_settings = await get_app_settings()
    route_filter = _saved_route_filter(route, app_settings)
    adapter = MCPToolAdapter(route_filter=route_filter)
    _custom_route_adapters[route_path] = adapter

    server_name = app_settings.get("server_name", "Ragtime")
    route_server_name = f"{server_name}-{route_path}"

    route_rows = getattr(route, "instructionSkills", None)
    route_skills = enabled_skill_records(route_rows if isinstance(route_rows, list) else [])

    async def load_route_skills() -> RouteSkillSet:
        return RouteSkillSet(route_skills, True)

    server = Server(route_server_name, instructions=route_instructions(str(route.id), route_skills))
    _enable_dynamic_tool_refresh(server)
    _register_handlers(server, adapter, route_filter, development_tools=False, route_id=str(route.id), route_skills_loader=load_route_skills)
    _custom_route_servers[route_path] = server

    logger.info(f"Created custom MCP server for route: /mcp/{route_path}")

    return (
        server,
        adapter,
        route.requireAuth,
        route.authPassword,
        route.authMethod,
        route.allowedLdapGroup,
        getattr(route, "authClientId", None),
    )


async def get_default_route_filtered_server(
    filter_id: str,
) -> tuple[Server, MCPToolAdapter] | None:
    """
    Get or create an MCP server for a default route filter.

    This is used when OAuth2 auth is enabled on the default route and the user
    is a member of an LDAP group that has a configured filter.

    Args:
        filter_id: The filter ID

    Returns:
        Tuple of (Server, MCPToolAdapter) or None if filter not found
    """
    # Check cache first
    if filter_id in _default_filter_servers:
        adapter = _default_filter_adapters.get(filter_id, mcp_tool_adapter)
        return (_default_filter_servers[filter_id], adapter)

    db = await get_db()

    # Find the filter configuration
    f = await db.mcpdefaultroutefilter.find_unique(
        where={"id": filter_id},
        include={"toolSelections": True},
    )

    if not f or not f.enabled:
        return None

    app_settings = await get_app_settings()
    route_filter = _saved_route_filter(f, app_settings)
    adapter = MCPToolAdapter(route_filter=route_filter)
    _default_filter_adapters[filter_id] = adapter

    server_name = app_settings.get("server_name", "Ragtime")
    filter_server_name = f"{server_name}-filter-{filter_id[:8]}"

    server = Server(filter_server_name)
    _enable_dynamic_tool_refresh(server)
    _enable_default_route_instructions(server, development_tools=True)
    _register_handlers(
        server, adapter, route_filter, development_tools=True, route_id=DEFAULT_ROUTE_OWNER_ID, route_skills_loader=_load_default_route_skill_set
    )
    _default_filter_servers[filter_id] = server

    logger.info(f"Created filtered MCP server for default route filter: {f.name}")

    return (server, adapter)


# For backward compatibility - create a default instance with handlers
_mcp_server_state["server"] = _create_server(_DEFAULT_MCP_SERVER_ID)
mcp_server = cast(Server, _mcp_server_state["server"])


async def run_mcp_server(transport: str = "stdio") -> None:
    """
    Run the MCP server with the specified transport.

    Args:
        transport: "stdio" for Claude Desktop, "sse" for web clients
    """
    logger.info(f"Starting MCP server with {transport} transport")

    # Initialize database connection
    await connect_db()

    # Initialize RAG components (needed for knowledge search)
    try:
        await rag.initialize()
    except Exception as e:
        logger.warning(f"RAG initialization failed (knowledge search unavailable): {e}")

    previous_http_call_limit_enabled = mcp_tool_adapter.http_call_limit_enabled
    try:
        if transport == "stdio":
            from mcp.server.stdio import stdio_server

            mcp_tool_adapter.http_call_limit_enabled = False
            default_server = await get_mcp_server()

            async with stdio_server() as (read_stream, write_stream):
                # Advertise listChanged: true so clients know to poll for tool updates
                notification_options = NotificationOptions(tools_changed=True)
                # stdio has no HTTP wrapper; bind it as the shared (no-user) caller so
                # every request resolves against default_mcp_access, not unscoped.
                with mcp_request_context(None, "default"):
                    await default_server.run(
                        read_stream,
                        write_stream,
                        default_server.create_initialization_options(notification_options=notification_options),
                    )
        else:
            raise ValueError(f"Unsupported transport: {transport}")
    finally:
        mcp_tool_adapter.http_call_limit_enabled = previous_http_call_limit_enabled
        await disconnect_db()
        logger.info("MCP server stopped")


def main() -> None:
    """Entry point for running MCP server from command line."""
    parser = argparse.ArgumentParser(description="Ragtime MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio"],
        default="stdio",
        help="Transport type (default: stdio)",
    )
    args = parser.parse_args()

    # Set up basic logging for standalone mode
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,  # MCP uses stdout for protocol, logs go to stderr
    )

    try:
        asyncio.run(run_mcp_server(args.transport))
    except KeyboardInterrupt:
        logger.info("MCP server interrupted")
    except Exception as e:
        logger.exception(f"MCP server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
