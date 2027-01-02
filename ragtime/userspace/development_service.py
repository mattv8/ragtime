"""Actor-aware external workspace-development operations.

This module is deliberately transport neutral: HTTP and MCP both resolve a
``DevelopmentPrincipal`` and call this dispatcher.  It never manufactures a
conversation or substitutes the workspace owner for the caller.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import posixpath
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException
from pydantic import ValidationError

from ragtime.content_protection import service as content_protection_service
from ragtime.content_protection.external import authorize_external_content, context_for_principal, external_protection_context, public_error_detail
from ragtime.core.database import get_db
from ragtime.core.http_timeouts import get_http_proxy_safe_timeout_seconds
from ragtime.core.tool_access import resolve_index_access, resolve_tool_access
from ragtime.http_api.models import HttpApiConnectionConfig, HttpApiRequest
from ragtime.http_api.openapi import search_openapi_catalog
from ragtime.indexer.models import SCHEMA_INDEXER_CAPABLE_TOOL_TYPES, ToolType
from ragtime.indexer.pdm_service import search_pdm_index
from ragtime.indexer.repository import repository
from ragtime.indexer.schema_service import search_schema_index
from ragtime.indexer.vector_utils import public_index_name
from ragtime.rag.components import RAGComponents, rag
from ragtime.search import ownership
from ragtime.search.contracts import SearchScope
from ragtime.search.retrieval.server import search_documents
from ragtime.tools.filesystem_indexer import search_filesystem_index
from ragtime.userspace.agent_read_service import agent_read_service
from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_changesets import INLINE_LIMITS, MAX_STAGED_BYTES, STAGED_LIMITS, Changeset, apply_changeset, count_matches
from ragtime.userspace.development_management import MANAGEMENT_OPERATIONS, execute_management_operation, management_operation_visible
from ragtime.userspace.development_transfer import TransferError, TransferRejected, get_transfer_service
from ragtime.userspace.development_transfer_identity import DevelopmentTransferIdentityError, development_transfer_binding_reference, resolve_transfer_principal
from ragtime.userspace.instruction_bundle import build_instruction_bundle
from ragtime.userspace.instruction_facts import build_env_var_turn_hint, build_runtime_observation_turn_hint, normalize_facts
from ragtime.userspace.models import ExecuteComponentRequest, UpsertWorkspaceFileRequest
from ragtime.userspace.planning_service import planning_service
from ragtime.userspace.service import (
    _DEVELOPMENT_SERVER_LANE_TIMEOUT_MARGIN_SECONDS,
    _USERSPACE_PREVIEW_ENTRY_PATH,
    _USPACE_DEVELOPMENT_SERVER_LANE_TOOL_TYPES,
    _USPACE_EXEC_BROWSER_SUPPORTED_TOOL_TYPES,
    _USPACE_RUNTIME_BRIDGE_SUPPORTED_TOOL_TYPES,
    _requires_entrypoint_wiring,
    userspace_service,
)
from ragtime.userspace.templates.ragtime_mirror import is_excluded as mirror_excludes_path
from ragtime.userspace.templates.ragtime_mirror import is_portable_path, validate_paths

if TYPE_CHECKING:
    from prisma.types import WorkspaceIndexGrantWhereUniqueInput


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        result["required"] = required
    return result


def _changeset_schema() -> dict[str, Any]:
    model = Changeset.model_json_schema()
    definitions = model["$defs"]
    variants = model["properties"]["changes"]["items"]["oneOf"]
    items = {"type": "object", "oneOf": [definitions[variant["$ref"].rsplit("/", 1)[-1]] for variant in variants]}
    return _schema(
        {
            "changes": {
                "type": "array",
                "minItems": 1,
                "maxItems": INLINE_LIMITS.changes,
                "items": items,
                "description": f"Inline changes, at most {INLINE_LIMITS.changes} and {INLINE_LIMITS.bytes} bytes.",
            },
            "staged_id": {
                "type": "string",
                "description": f"Staged changeset from transfer_stage_create, at most {STAGED_LIMITS.changes} changes and {STAGED_LIMITS.bytes} bytes.",
            },
            "checkpoint": {"type": "boolean"},
        }
    ) | {
        "$defs": definitions,
        "oneOf": [{"required": ["changes"], "not": {"required": ["staged_id"]}}, {"required": ["staged_id"], "not": {"required": ["changes"]}}],
    }


def _file_schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Expose the same content/metadata constraints that writes validate."""
    model_schema = UpsertWorkspaceFileRequest.model_json_schema()
    canonical_properties = model_schema.get("properties", {})
    result = _schema({key: canonical_properties.get(key, value) for key, value in properties.items()}, required)
    if "$defs" in model_schema:
        result["$defs"] = model_schema["$defs"]
    return result


TRANSFER_GRANT_HEADER = "X-Ragtime-Transfer-Grant"
EXPORT_MAX_BYTES = 25 * 1024 * 1024
EXPORT_FILE_MAX_BYTES = 1024 * 1024
CLASSIFIER_CANDIDATE_MAX_BYTES = 1024 * 1024
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class TransferTicket(dict):
    """A transfer grant result. Gates authorize only its projection; the bearer is released after the gate."""

    def projection(self) -> dict[str, Any]:
        """Metadata without the bearer: the header is named, never valued."""
        projected = {key: value for key, value in self.items() if key != "headers"}
        projected["headers"] = [TRANSFER_GRANT_HEADER]
        return projected


def release_candidate(result: Any) -> Any:
    """Only transfer tickets are projected; generic operation data is authorized unchanged."""
    return result.projection() if isinstance(result, TransferTicket) else result


def _transfer_origin() -> tuple[str, str]:
    """Surface and route come only from the verified protection context, never from the caller."""
    context = content_protection_service.current_context()
    if context is None or not context.surface:
        raise HTTPException(status_code=403, detail={"code": "transfer_unavailable", "message": "Transfer context is unavailable."})
    return str(context.surface), str(context.mcp_route or "")


def _transfer_failure(exc: Exception) -> HTTPException:
    if isinstance(exc, TransferRejected):
        return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})
    return HTTPException(status_code=404, detail={"code": "transfer_unavailable", "message": "Transfer is unavailable."})


def _ticket(grant: Any, *, staged: bool) -> TransferTicket:
    """Relative path and method come from the grant; the bearer appears only in its header."""
    ticket = TransferTicket(path=grant.path, method=grant.method, headers={TRANSFER_GRANT_HEADER: grant.bearer}, bytes=grant.bytes, expires_in=grant.expires_in)
    if staged:
        ticket["staged_id"] = grant.resource_id
    return ticket


def _export_payload(export: dict[str, Any]) -> bytes:
    payload = json.dumps(export, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(payload) > EXPORT_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Export exceeds aggregate size limit")
    return payload


def _observation_unavailable(acknowledged: Any) -> Any:
    """Report the last known state of an existing job after a transient read failure."""
    return {**acknowledged, "observation_code": "observation_unavailable"} if isinstance(acknowledged, dict) else acknowledged


PATH_LOCK_TIMEOUT_SECONDS = 10.0
EXEC_RESPONSE_MARGIN_SECONDS = 0.25
_exec_deadline: ContextVar[float | None] = ContextVar("development_exec_deadline", default=None)


@asynccontextmanager
async def _file_mutation_locks(workspace_id: str, paths: list[str]) -> AsyncIterator[None]:
    async with AsyncExitStack() as stack:
        deadline = asyncio.get_running_loop().time() + PATH_LOCK_TIMEOUT_SECONDS
        try:
            locks = await asyncio.wait_for(
                userspace_service._get_workspace_file_mutation_locks(workspace_id, sorted(set(paths))),
                timeout=max(0, deadline - asyncio.get_running_loop().time()),
            )
            for lock in locks:
                async with asyncio.timeout(max(0, deadline - asyncio.get_running_loop().time())):
                    await lock.acquire()
                stack.callback(lock.release)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=503, detail={"code": "workspace_busy"}) from None
        yield


async def _with_file_authority(workspace_id: str, call: Callable[[], Awaitable[Any]]) -> Any:
    """Execute under the workspace file authority."""
    from ragtime.userspace.runtime_service import userspace_runtime_service  # inline-import: keep

    async with userspace_runtime_service.workspace_file_authority(workspace_id):
        # Tasks spawned here inherit the authority context and must not outlive the pin.
        return await call()


_OPERATIONS: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ("context", "Complete ACL-filtered external harness instruction bundle.", "read", _schema({})),
    ("operation_describe", "Describe one authorized operation and its input schema.", "read", _schema({"operation": {"type": "string"}}, ["operation"])),
    ("files_list", "List workspace files.", "read", _schema({"prefix": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}})),
    (
        "files_manifest",
        "List permitted workspace files and their UTF-8 hashes.",
        "read",
        _schema({"prefix": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}),
    ),
    (
        "file_read",
        "Read a UTF-8 workspace file with its content hash.",
        "read",
        _schema({"path": {"type": "string"}, "start_line": {"type": "integer"}, "max_lines": {"type": "integer"}, "exact": {"type": "boolean"}}, ["path"]),
    ),
    (
        "file_write",
        "Write a file when its expected content hash matches.",
        "write",
        _file_schema(
            {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "expected_hash": {"type": ["string", "null"]},
                "artifact_type": {"type": ["string", "null"]},
                "live_data_requested": {"type": "boolean"},
                "live_data_connections": {},
                "live_data_checks": {},
            },
            ["path", "content", "expected_hash"],
        ),
    ),
    (
        "file_patch",
        "Apply an exact text replacement when its expected hash matches.",
        "write",
        _file_schema(
            {
                "path": {"type": "string"},
                "expected_hash": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 200,
                    "items": _schema({"old": {"type": "string", "minLength": 1}, "new": {"type": "string"}}, ["old", "new"]),
                },
                "artifact_type": {"type": ["string", "null"]},
                "live_data_requested": {"type": "boolean"},
                "live_data_connections": {},
                "live_data_checks": {},
            },
            ["path", "expected_hash"],
        )
        | {
            "oneOf": [
                {"required": ["old", "new"], "not": {"required": ["edits"]}},
                {"required": ["edits"], "not": {"anyOf": [{"required": ["old"]}, {"required": ["new"]}]}},
            ]
        },
    ),
    (
        "file_delete",
        "Delete a file when its expected content hash matches.",
        "write",
        _schema({"path": {"type": "string"}, "expected_hash": {"type": "string"}}, ["path", "expected_hash"]),
    ),
    (
        "files_apply",
        "Apply a strict batch of file writes, patches, deletes and moves; each carries its base_hash and results are reported per path. Pass inline changes or a staged_id from transfer_stage_create, never both.",
        "write",
        _changeset_schema(),
    ),
    (
        "transfer_stage_create",
        "Create a single-use upload ticket for one changeset JSON body of the given sha256 and byte size. PUT the exact bytes to the relative path with the grant header, then pass staged_id to files_apply.",
        "write",
        _schema(
            {"sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"}, "bytes": {"type": "integer", "minimum": 1, "maximum": MAX_STAGED_BYTES}},
            ["sha256", "bytes"],
        ),
    ),
    (
        "files_export",
        "Create a single-use download ticket for the authorized UTF-8 workspace files as {workspace_id, files:[{path,sha256,content}], complete, excluded_prefixes, skipped}. GET the relative path with the grant header.",
        "read",
        _schema({"prefix": {"type": "string"}}),
    ),
    (
        "code_search",
        "Search the workspace's hidden code index.",
        "read",
        _schema(
            {"query": {"type": "string"}, "mode": {"type": "string", "enum": ["semantic", "symbols", "hybrid"]}, "max_results": {"type": "integer"}}, ["query"]
        ),
    ),
    (
        "snapshot_create",
        "Create a workspace snapshot; returns 503 busy when the authority fence is unavailable.",
        "write",
        _schema({"message": {"type": "string"}}),
    ),
    ("snapshots_list", "List workspace snapshots.", "read", _schema({})),
    ("snapshot_restore", "Restore a snapshot.", "write", _schema({"snapshot_id": {"type": "string"}}, ["snapshot_id"])),
    ("validate", "Validate current workspace file and entrypoint state.", "read", _schema({})),
    ("runtime_status", "Read runtime session status.", "read", _schema({})),
    ("runtime_start", "Start the workspace runtime (non-retry-safe).", "exec", _schema({})),
    ("runtime_stop", "Stop the workspace runtime.", "exec", _schema({})),
    ("preview_launch", "Launch an authenticated workspace preview.", "exec", _schema({"control_plane_origin": {"type": "string"}})),
    (
        "resources",
        "List caller-authorized selected tools and granted indexes.",
        "read",
        _schema({"query": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}),
    ),
    (
        "http_api_catalog_search",
        "Search an authorized HTTP API OpenAPI catalog.",
        "read",
        _schema({"component_id": {"type": "string"}, "query": {"type": "string"}, "limit": {"type": "integer"}}, ["component_id", "query"]),
    ),
    (
        "execute_component",
        "Execute caller-authorized SQL/HTTP tools read-only. Server-lane tools such as Odoo require exec scope and an editor role; see the resource contract.",
        "read",
        _schema({"component_id": {"type": "string"}, "request": {}}, ["component_id", "request"]),
    ),
    (
        "index_search",
        "Search the code index or an explicitly granted index.",
        "read",
        _schema({"index_name": {"type": "string"}, "query": {"type": "string"}}, ["index_name", "query"]),
    ),
    ("index_grants_list", "List workspace index grants.", "read", _schema({})),
    ("index_grant_create", "Grant a general index to this workspace.", "write", _schema({"index_name": {"type": "string"}}, ["index_name"])),
    ("index_grant_delete", "Remove a general index grant.", "write", _schema({"index_name": {"type": "string"}}, ["index_name"])),
    (
        "exec_start",
        "Start an asynchronous sandbox exec job.",
        "exec",
        _schema(
            {
                "command": {"type": "string"},
                "timeout_seconds": {"type": "integer"},
                "cwd": {"type": "string"},
                "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 55},
            },
            ["command"],
        ),
    ),
    ("exec_list", "List runtime exec jobs.", "exec", _schema({})),
    (
        "exec_get",
        "Read incremental exec-job output.",
        "exec",
        _schema(
            {
                "job_id": {"type": "string"},
                "cursor": {"type": "integer"},
                "limit": {"type": "integer"},
                "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 55},
            },
            ["job_id"],
        ),
    ),
    ("exec_cancel", "Cancel a running exec job.", "exec", _schema({"job_id": {"type": "string"}}, ["job_id"])),
    (
        "ssh_execute",
        "Execute a command through a selected SSH connection. Also requires write scope and workspace write authorization.",
        "exec",
        _schema(
            {"component_id": {"type": "string"}, "command": {"type": "string"}, "reason": {"type": "string"}, "timeout": {"type": "integer"}},
            ["component_id", "command"],
        ),
    ),
    (
        "ssh_transfer",
        "Transfer files between authorized SSH endpoints, inline content, and workspace files; destination writes require write scope.",
        "exec",
        _schema(
            {
                "source": {"type": "string"},
                "destination": {"type": "string"},
                "content": {"type": ["string", "null"]},
                "encoding": {"type": "string", "enum": ["text", "base64"]},
                "reason": {"type": "string"},
                "timeout": {"type": "integer"},
                "recursive": {"type": "boolean"},
                "overwrite": {"type": "boolean"},
                "expected_content_hash": {"type": ["string", "null"]},
            },
            ["source", "destination"],
        ),
    ),
) + MANAGEMENT_OPERATIONS


@dataclass(frozen=True)
class _BoundIndex:
    owner: ownership.IndexOwner
    aliases: tuple[str, ...]
    descriptor: dict[str, Any] = field(compare=False)


class DevelopmentService:
    def list_operations(self, scopes: frozenset[str] | None = None, *, principal: DevelopmentPrincipal | None = None) -> list[dict[str, Any]]:
        """Return registry operations, optionally limited to credential scopes."""
        return [
            {"name": name, "description": description, "scope": scope, "input_schema": schema}
            for name, description, scope, schema in _OPERATIONS
            if (scopes is None or scope in scopes)
            and (principal is None or management_operation_visible(principal, name) or name not in {item[0] for item in MANAGEMENT_OPERATIONS})
        ]

    async def list_authorized_operations(
        self,
        principal: DevelopmentPrincipal,
        workspace_id: str,
    ) -> list[dict[str, Any]]:
        """Return operations available to an authorized workspace caller."""
        await self._workspace(principal, workspace_id, "read")
        return self.list_operations(principal.scopes, principal=principal)

    async def _workspace(self, principal: DevelopmentPrincipal, workspace_id: str, scope: str, *, sync_runtime_bootstrap: bool = True) -> Any:
        if principal.workspace_id is not None and principal.workspace_id != workspace_id:
            raise HTTPException(status_code=403, detail="Development credential is bound to another workspace")
        if scope not in principal.scopes:
            raise HTTPException(status_code=403, detail=f"Development credential lacks {scope} scope")
        role = "viewer" if scope == "read" else "editor"
        return await userspace_service.enforce_workspace_role(
            workspace_id,
            principal.user_id,
            role,
            is_admin=principal.is_admin,
            **({} if sync_runtime_bootstrap else {"sync_runtime_bootstrap": False}),
        )

    @staticmethod
    def _hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _is_file_not_found(exc: HTTPException) -> bool:
        return exc.status_code == 404 and exc.detail == "File not found"

    @staticmethod
    def _validate_arguments(schema: dict[str, Any], arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise HTTPException(status_code=422, detail="arguments must be a JSON object")
        properties = schema.get("properties", {})
        unknown = set(arguments) - set(properties)
        missing = [key for key in schema.get("required", []) if key not in arguments]
        if unknown or missing:
            raise HTTPException(status_code=422, detail={"unknown": sorted(unknown), "missing": missing})
        for key, value in arguments.items():
            definition = properties[key]
            expected = definition.get("type") if isinstance(definition, dict) else None
            allowed = expected if isinstance(expected, list) else [expected]
            if expected is None:
                continue
            valid = (
                ("string" in allowed and isinstance(value, str))
                or ("integer" in allowed and isinstance(value, int) and not isinstance(value, bool))
                or ("boolean" in allowed and isinstance(value, bool))
                or ("null" in allowed and value is None)
                or (
                    "array" in allowed
                    and isinstance(value, list)
                    and (definition.get("items", {}).get("type") == "object" or all(isinstance(item, str) for item in value))
                )
            )
            if not valid:
                raise HTTPException(status_code=422, detail=f"arguments.{key} has an invalid type")
            if isinstance(definition, dict) and "enum" in definition and value not in definition["enum"]:
                raise HTTPException(status_code=422, detail=f"arguments.{key} has an invalid value")
            if key == "wait_seconds" and (not isinstance(value, int) or not 0 <= value <= 55):
                raise HTTPException(status_code=422, detail="wait_seconds must be between 0 and 55")
        if "edits" in properties:
            has_edits = "edits" in arguments
            if has_edits == ("old" in arguments or "new" in arguments) or (not has_edits and not {"old", "new"} <= arguments.keys()):
                raise HTTPException(status_code=422, detail="Provide either old/new or edits")
            if has_edits:
                edits = arguments["edits"]
                if not 1 <= len(edits) <= 200 or any(
                    not isinstance(edit, dict)
                    or set(edit) != {"old", "new"}
                    or not isinstance(edit["old"], str)
                    or not edit["old"]
                    or not isinstance(edit["new"], str)
                    for edit in edits
                ):
                    raise HTTPException(status_code=422, detail="Invalid patch edits")
        if "changes" in properties and "staged_id" in properties and ("changes" in arguments) == ("staged_id" in arguments):
            raise HTTPException(status_code=422, detail="Provide either changes or staged_id")
        return arguments

    @staticmethod
    def _apply_ordered_edits(content: str, edits: list[dict[str, str]]) -> str:
        for edit in edits:
            if count_matches(content, edit["old"]) != 1:
                raise HTTPException(status_code=409, detail="Patch edit must match exactly once")
            content = content.replace(edit["old"], edit["new"], 1)
        return content

    @staticmethod
    def _build_file_write_request(
        *,
        content: str,
        arguments: dict[str, Any],
        existing_file: Any | None = None,
    ) -> UpsertWorkspaceFileRequest:
        """Use the canonical write model so live-data proof validation remains intact."""
        patch = existing_file is not None
        payload: dict[str, Any] = {
            "content": content,
            "artifact_type": arguments.get("artifact_type", getattr(existing_file, "artifact_type", None) if patch else None),
            "live_data_requested": arguments.get("live_data_requested", getattr(existing_file, "live_data_requested", False) if patch else False),
            "live_data_connections": arguments.get("live_data_connections", getattr(existing_file, "live_data_connections", None) if patch else None),
            "live_data_checks": arguments.get("live_data_checks", getattr(existing_file, "live_data_checks", None) if patch else None),
        }
        try:
            return UpsertWorkspaceFileRequest(**payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

    async def _read_with_hash(
        self, principal: DevelopmentPrincipal, workspace_id: str, path: str, *, start_line: int = 1, max_lines: int = 400, exact: bool = False
    ) -> dict[str, Any]:
        file = await userspace_service.get_workspace_file(workspace_id, path, principal.user_id, is_admin=principal.is_admin)
        lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n|$)", file.content) if exact else file.content.splitlines()
        if exact and lines and not lines[-1]:
            lines.pop()
        start_line = max(1, start_line)
        max_lines = max(1, min(max_lines, 2000))
        selected = lines[start_line - 1 : start_line - 1 + max_lines]
        end_line = start_line - 1 + len(selected)
        return {
            "path": file.path,
            "content": ("" if exact else "\n").join(selected),
            "content_hash": self._hash(file.content),
            "updated_at": file.updated_at,
            "total_lines": len(lines),
            "start_line": start_line,
            "end_line": end_line,
            "next_start_line": end_line + 1 if end_line < len(lines) else None,
            "truncated": end_line < len(lines),
        }

    async def _scope_entries(self, principal: DevelopmentPrincipal, workspace_id: str, prefix: str) -> tuple[list[Any], set[str], list[dict[str, str]]]:
        """Visible files under prefix, declared exclusions, and paths withheld by reserved or mount policy."""
        from runtime.core.workspace_ops import workspace_mount_target_repo_relative_path, workspace_path_matches_mount_prefix

        mounts = await userspace_service.list_workspace_mounts(workspace_id, principal.user_id, is_admin=principal.is_admin)
        excluded = {".git", ".ragtime/s3", "node_modules", "__pycache__", "dist"}
        mount_prefixes: list[str] = []
        root_mounted = False
        for mount in mounts:
            target = str(getattr(mount, "target_path", "") or "")
            if target.rstrip("/") == "/workspace":
                root_mounted = True
            mount_prefix = workspace_mount_target_repo_relative_path(target)
            if mount_prefix:
                mount_prefixes.append(mount_prefix)
                excluded.add(mount_prefix)
        entries = await userspace_service.list_workspace_files(
            workspace_id,
            principal.user_id,
            is_admin=principal.is_admin,
            initialize_git=False,
        )
        if root_mounted:
            raise HTTPException(status_code=409, detail="A workspace-root mount cannot be represented in a manifest")
        excluded.update(entry.path for entry in entries if entry.path.startswith(".ragtime/db/") and not entry.path.startswith(".ragtime/db/migrations/"))
        visible: list[Any] = []
        withheld: list[dict[str, str]] = []
        for entry in sorted(entries, key=lambda item: item.path):
            path = str(entry.path)
            if getattr(entry, "entry_type", "file") == "directory" or not path.startswith(prefix):
                continue
            if userspace_service._is_reserved_internal_path(path):
                withheld.append({"path": path, "reason": "reserved"})
                continue
            if any(workspace_path_matches_mount_prefix(path, item) for item in mount_prefixes):
                withheld.append({"path": path, "reason": "mounted"})
                continue
            if any(workspace_path_matches_mount_prefix(path, item) for item in excluded):
                continue
            visible.append(entry)
        return visible, excluded, withheld

    async def _files_manifest(self, principal: DevelopmentPrincipal, workspace_id: str, args: dict[str, Any]) -> dict[str, Any]:
        prefix = args.get("prefix", "")
        offset = max(0, args.get("offset", 0))
        limit = max(1, min(200, args.get("limit", 200)))
        visible, excluded, _withheld = await self._scope_entries(principal, workspace_id, prefix)
        files = []
        for entry in visible[offset : offset + limit]:
            if entry.size_bytes > 1024 * 1024:
                raise HTTPException(status_code=413, detail="Manifest file exceeds effective per-file limit")
            try:
                file = await userspace_service.get_workspace_file(
                    workspace_id,
                    entry.path,
                    principal.user_id,
                    is_admin=principal.is_admin,
                    initialize_git=False,
                )
            except HTTPException as exc:
                if exc.status_code != 415:
                    raise
                files.append({"path": entry.path, "size_bytes": entry.size_bytes, "sha256": None, "text": False, "updated_at": entry.updated_at})
                continue
            await authorize_external_content(
                file.content,
                direction="outbound",
                principal=principal,
                surface="development",
                context=content_protection_service.current_context(),
                tool_id="files_manifest",
                resource_id=workspace_id,
                operation="files_manifest",
            )
            size = len(file.content.encode("utf-8"))
            if size > 1024 * 1024:
                raise HTTPException(status_code=413, detail="Manifest file exceeds effective per-file limit")
            files.append(
                {
                    "path": file.path,
                    "size_bytes": size,
                    "sha256": self._hash(file.content),
                    "text": True,
                    "updated_at": file.updated_at,
                    "artifact_type": getattr(file, "artifact_type", None),
                    "live_data_connections": [item.model_dump(mode="json") for item in (getattr(file, "live_data_connections", None) or [])],
                    "live_data_checks": [item.model_dump(mode="json") for item in (getattr(file, "live_data_checks", None) or [])],
                }
            )
        next_offset = offset + len(files) if offset + len(files) < len(visible) else None
        return {
            "workspace_id": workspace_id,
            "files": files,
            "offset": offset,
            "next_offset": next_offset,
            "total": len(visible),
            "complete": not prefix and offset == 0 and next_offset is None,
            "excluded_prefixes": sorted(excluded),
            "limits": {
                "page_size": 200,
                "file_bytes": 1024 * 1024,
                "ragtime_exceptions": [
                    ".ragtime/runtime-entrypoint.json",
                    ".ragtime/runtime-bootstrap.json",
                    ".ragtime/external-api.json",
                    ".ragtime/scripts/",
                    ".ragtime/db/migrations/",
                ],
            },
        }

    async def _export_snapshot(self, principal: DevelopmentPrincipal, workspace_id: str, prefix: str) -> dict[str, Any]:
        """Build the export from authoritative reads; callers hold the file authority around this call."""
        visible, excluded, withheld = await self._scope_entries(principal, workspace_id, prefix)
        portable_exclusions = sorted(path for path in excluded if is_portable_path(path))
        skipped = [item for item in withheld if is_portable_path(item["path"])]
        complete = not prefix and len(portable_exclusions) == len(excluded) and len(skipped) == len(withheld)
        files: list[dict[str, str]] = []
        total = 0
        for entry in visible:
            if not is_portable_path(entry.path):
                complete = False
                continue
            if mirror_excludes_path(entry.path):
                skipped.append({"path": entry.path, "reason": "mirror_excluded"})
                continue
            if entry.size_bytes > EXPORT_FILE_MAX_BYTES:
                raise HTTPException(status_code=413, detail="Export file exceeds effective per-file limit")
            try:
                file = await userspace_service.get_workspace_file(
                    workspace_id,
                    entry.path,
                    principal.user_id,
                    is_admin=principal.is_admin,
                    initialize_git=False,
                )
            except HTTPException as exc:
                if exc.status_code != 415:
                    raise
                skipped.append({"path": entry.path, "reason": "binary"})
                continue
            try:
                raw = file.content.encode("utf-8")
            except UnicodeEncodeError:
                skipped.append({"path": entry.path, "reason": "binary"})
                continue
            if len(raw) > EXPORT_FILE_MAX_BYTES:
                raise HTTPException(status_code=413, detail="Export file exceeds effective per-file limit")
            if b"\0" in raw:
                skipped.append({"path": entry.path, "reason": "binary"})
                continue
            total += len(raw)
            if total > EXPORT_MAX_BYTES:
                raise HTTPException(status_code=413, detail="Export exceeds aggregate size limit")
            files.append({"path": file.path, "sha256": self._hash(file.content), "content": file.content})
        try:
            validate_paths(item["path"] for item in files)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="Export contains paths that cannot coexist in a portable mirror") from exc
        return {
            "workspace_id": workspace_id,
            "files": files,
            "complete": complete,
            "excluded_prefixes": portable_exclusions,
            "skipped": skipped,
        }

    async def _files_export(self, principal: DevelopmentPrincipal, workspace_id: str, args: dict[str, Any]) -> TransferTicket:
        surface, route = _transfer_origin()
        context = content_protection_service.current_context()
        prefix = str(args.get("prefix", ""))
        export = await _with_file_authority(workspace_id, lambda: self._export_snapshot(principal, workspace_id, prefix))
        payload = _export_payload(export)
        if len(payload) > CLASSIFIER_CANDIDATE_MAX_BYTES and await content_protection_service.classification_required(context):
            raise HTTPException(
                status_code=413,
                detail={"code": "export_exceeds_classifier_limit", "message": "Export exceeds the classifier candidate limit; export fewer files."},
            )
        try:
            grant = await get_transfer_service().issue_export(principal, workspace_id=workspace_id, payload=payload, surface=surface, route=route)
        except (TransferError, TransferRejected) as exc:
            raise _transfer_failure(exc) from None
        return _ticket(grant, staged=False)

    async def _transfer_stage_create(self, principal: DevelopmentPrincipal, workspace_id: str, args: dict[str, Any]) -> TransferTicket:
        digest, size = args["sha256"], args["bytes"]
        if not _SHA256_HEX.fullmatch(digest) or not 1 <= size <= MAX_STAGED_BYTES:
            raise HTTPException(status_code=422, detail="Invalid staged changeset digest or size")
        surface, route = _transfer_origin()
        try:
            grant = await get_transfer_service().issue_upload(principal, workspace_id=workspace_id, sha256=digest, size=size, surface=surface, route=route)
        except (TransferError, TransferRejected) as exc:
            raise _transfer_failure(exc) from None
        return _ticket(grant, staged=True)

    async def _files_apply(self, principal: DevelopmentPrincipal, workspace_id: str, args: dict[str, Any]) -> Any:
        if "staged_id" not in args:
            return await apply_changeset(principal, workspace_id, args)
        payload, encoded_bytes = await self._staged_changeset(principal, workspace_id, args)
        return await apply_changeset(principal, workspace_id, payload, STAGED_LIMITS, encoded_bytes=encoded_bytes)

    async def _staged_changeset(self, principal: DevelopmentPrincipal, workspace_id: str, args: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Take the staged bytes once and parse exactly those bytes; a failed take is never retried."""
        surface, route = _transfer_origin()
        try:
            raw = await get_transfer_service().take_staged(args["staged_id"], principal, workspace_id=workspace_id, surface=surface, route=route)
        except (TransferError, TransferRejected) as exc:
            raise _transfer_failure(exc) from None
        try:
            staged = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise HTTPException(status_code=422, detail="Invalid changeset") from None
        if not isinstance(staged, dict):
            raise HTTPException(status_code=422, detail="Invalid changeset")
        if "checkpoint" in args:
            if "checkpoint" in staged:
                raise HTTPException(status_code=422, detail="Invalid changeset")
            staged["checkpoint"] = args["checkpoint"]
        return staged, len(raw)

    async def _context(self, principal: DevelopmentPrincipal, workspace_id: str) -> dict[str, Any]:
        from ragtime.userspace.runtime_service import userspace_runtime_service

        context = await planning_service.get_workspace_context(workspace_id, principal.user_id)
        db = await get_db()
        user = await db.user.find_unique(where={"id": principal.user_id})
        context["user"] = {"username": getattr(user, "username", None), "display_name": getattr(user, "displayName", None), "role": getattr(user, "role", None)}
        context["access_guidance"] = await content_protection_service.access_guidance(
            content_protection_service.current_context() or context_for_principal(principal, surface="workspace_development", resource_id=workspace_id)
        )
        catalog = await self._resources(principal, workspace_id)
        mounts, mountable_sources, env_vars, diagnostics = await asyncio.gather(
            userspace_service.list_workspace_mounts(workspace_id, principal.user_id, is_admin=principal.is_admin),
            userspace_service.list_mountable_sources(workspace_id, principal.user_id),
            userspace_service.list_workspace_env_var_summaries(workspace_id, principal.user_id),
            userspace_service.list_workspace_preview_diagnostic_summary(workspace_id),
        )
        try:
            runtime_status = await userspace_runtime_service.get_devserver_status(workspace_id, principal.user_id, allow_recovery=False)
        except Exception:
            # Context export must remain available when a transient provider
            # readiness read fails; do not substitute a guessed runtime state.
            runtime_status = None
        storage = await userspace_service.get_workspace_object_storage_summary(workspace_id, principal.user_id)
        shared_sqlite = await userspace_service.list_accessible_cross_workspace_sqlite_targets(workspace_id, principal.user_id)
        context["selected_tools"] = catalog["tools"]
        context["authorized_tools"] = catalog["tools"]
        context["authorized_indexes"] = catalog["indexes"]
        context["authorized_resources"] = {
            "mounts_enabled": bool(mounts or mountable_sources),
            "mounts": [
                {
                    "workspace_relative_path": posixpath.relpath(str(getattr(item, "target_path", "/workspace") or "/workspace"), "/workspace"),
                    "target_path": str(getattr(item, "target_path", "") or "/workspace"),
                    "source_name": getattr(item, "source_name", None),
                    "source_path": getattr(item, "source_path", None),
                    "description": getattr(item, "description", None),
                    "sync_status": getattr(item, "sync_status", None),
                    "enabled": "true" if bool(getattr(item, "enabled", False)) else "false",
                }
                for item in mounts
            ],
            "object_storage_enabled": bool(storage and storage.buckets),
            "object_storage_buckets": [
                {
                    "name": bucket.name,
                    "description": bucket.description,
                    "public_root": f"/{bucket.name}/{getattr(bucket, 'public_prefix', 'public') or 'public'}",
                    "private_root": f"/{bucket.name}/{getattr(bucket, 'private_prefix', 'private') or 'private'}",
                    "is_default": "true" if storage is not None and bucket.name == storage.default_bucket_name else "false",
                }
                for bucket in (storage.buckets if storage else [])
            ],
            "shared_sqlite_databases": shared_sqlite,
        }
        context["env_vars"] = [{"key": item.key, "has_value": item.has_value} for item in env_vars]
        context["diagnostics"] = normalize_facts(diagnostics)
        context["runtime_status"] = normalize_facts(runtime_status)
        context["runtime_observation"] = (normalize_facts(runtime_status.observation) if runtime_status is not None else None) or {
            "state": "unavailable",
            "devserver_running": None,
            "warning": "Runtime observation is unavailable; recorded runtime state is not current evidence.",
        }
        from ragtime.rag.prompts import build_userspace_diagnostics_turn_reminder_line

        context["env_var_reminder_line"] = build_env_var_turn_hint(env_vars)
        observation_hint = build_runtime_observation_turn_hint(context["runtime_observation"])
        runtime_blocker_hint = ""
        if runtime_status is not None:
            runtime_blocker_hint = RAGComponents._build_userspace_runtime_status_turn_hint(runtime_status)
            if (context["runtime_observation"] or {}).get("state") != "observed":
                runtime_blocker_hint = runtime_blocker_hint.replace(
                    "- Current runtime blocker:",
                    "- Recorded runtime blocker (not current liveness evidence):",
                )
        context["runtime_blocker_line"] = runtime_blocker_hint
        context["runtime_status_reminder_line"] = observation_hint + runtime_blocker_hint
        context["diagnostics_reminder_line"] = build_userspace_diagnostics_turn_reminder_line(diagnostics)
        return build_instruction_bundle(context)

    @staticmethod
    def _browser_component_request_schema(tool_type: str) -> dict[str, Any]:
        """Describe the payload accepted by execute_component, not tool-only fields."""
        if tool_type == "http_api":
            return HttpApiRequest.model_json_schema()
        return {
            "oneOf": [
                {"type": "string", "description": "Read-only query text."},
                {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ]
        }

    async def _enrich_authorized_tool(
        self,
        tool_config: Any,
        access: str,
        caller_scopes: frozenset[str],
        caller_has_editor_role: bool,
        proxy_safe_timeout_seconds: int,
    ) -> dict[str, Any] | None:
        """Build external metadata from the canonical runtime tool after ACL filtering."""
        tool_type = str(getattr(getattr(tool_config, "tool_type", None), "value", getattr(tool_config, "tool_type", "")))
        runtime_config = userspace_service._tool_config_runtime_dict(tool_config, allow_write=False)
        try:
            runtime_tool = await rag.build_primary_runtime_tool_from_config(runtime_config)
        except Exception:
            return None
        if runtime_tool is None:
            return None

        canonical_description = str(getattr(runtime_tool, "description", "") or "")
        browser_supported = tool_type in _USPACE_EXEC_BROWSER_SUPPORTED_TOOL_TYPES
        server_supported = tool_type in _USPACE_RUNTIME_BRIDGE_SUPPORTED_TOOL_TYPES
        development_server_supported = tool_type in _USPACE_DEVELOPMENT_SERVER_LANE_TOOL_TYPES and "exec" in caller_scopes and caller_has_editor_role
        browser_lane: dict[str, Any] = {
            "supported": browser_supported,
            "mode": "browser_read_only",
            "write_policy": "Browser/external execution is always read-only.",
        }
        if browser_supported:
            browser_lane["request_schema"] = self._browser_component_request_schema(tool_type)
            browser_lane["instructions"] = canonical_description
            browser_lane["timeout_max_seconds"] = int(getattr(tool_config, "timeout_max_seconds", 300) or 300)
        else:
            browser_lane["reason"] = "This tool type is not supported on the browser/external read-only execute_component surface."

        server_direct_lane: dict[str, Any] | None = None
        if tool_type in _USPACE_DEVELOPMENT_SERVER_LANE_TOOL_TYPES:
            server_direct_lane = {
                "supported": development_server_supported,
                "mode": "server_direct",
                "write_policy": (
                    "Server code execution. Read access uses best-effort read-only validation, not a sandbox. "
                    "Writes require tool allow_write, workspace write opt-in, owner Read+Write, caller Workspace Read+Write, and write scope."
                ),
            }
            if development_server_supported:
                server_direct_lane.update(
                    {
                        "request_schema": {
                            "oneOf": [
                                {"type": "string", "description": "Odoo shell code."},
                                {
                                    "type": "object",
                                    "properties": {
                                        "code": {"type": "string"},
                                        "reason": {"type": "string"},
                                        "timeout": {
                                            "type": "integer",
                                            "minimum": 1,
                                            "maximum": min(
                                                int(getattr(tool_config, "timeout_max_seconds", 300) or 300),
                                                max(1, proxy_safe_timeout_seconds - _DEVELOPMENT_SERVER_LANE_TIMEOUT_MARGIN_SECONDS),
                                            ),
                                        },
                                    },
                                    "required": ["code"],
                                    "additionalProperties": False,
                                },
                            ]
                        },
                        "instructions": canonical_description,
                        "timeout_max_seconds": min(
                            int(getattr(tool_config, "timeout_max_seconds", 300) or 300),
                            max(1, proxy_safe_timeout_seconds - _DEVELOPMENT_SERVER_LANE_TIMEOUT_MARGIN_SECONDS),
                        ),
                    }
                )
            else:
                server_direct_lane["reason"] = (
                    "Direct server execution requires exec scope."
                    if "exec" not in caller_scopes
                    else "Direct server execution requires a workspace editor role."
                )

        return {
            "component_id": str(getattr(tool_config, "id", "")),
            "name": str(getattr(tool_config, "name", "") or ""),
            "tool_type": tool_type,
            "description": str(getattr(tool_config, "description", "") or ""),
            "canonical_description": canonical_description,
            "access": access,
            "execute_component": server_direct_lane if server_direct_lane is not None else browser_lane,
            "execution_lanes": {
                "browser": browser_lane,
                "server_runtime_bridge": {
                    "supported": server_supported,
                    "mode": "server_runtime_bridge",
                    "write_policy": "Server execution applies workspace owner opt-in and tool access policy.",
                },
                **({"server_direct": server_direct_lane} if server_direct_lane is not None else {}),
            },
        }

    async def _resources(self, principal: DevelopmentPrincipal, workspace_id: str) -> dict[str, Any]:
        workspace = await self._workspace(principal, workspace_id, "read", sync_runtime_bootstrap=False)
        proxy_safe_timeout_seconds = int(await get_http_proxy_safe_timeout_seconds())
        caller_role = userspace_service._workspace_role_for_user(workspace, principal.user_id, is_admin=principal.is_admin)
        caller_has_editor_role = userspace_service._workspace_role_allows(caller_role, "editor")
        selected_ids = await planning_service._selected_tool_ids(workspace)
        levels = await resolve_tool_access(user_id=principal.user_id, is_admin=principal.is_admin, surface="workspace", tool_config_ids=selected_ids)
        allowed_tool_ids = [tool_id for tool_id in selected_ids if levels.get(tool_id, "deny") in {"read", "read_write"}]
        tools: list[dict[str, Any]] = []
        ssh_entries: list[tuple[Any, dict[str, Any]]] = []
        for tool_id in allowed_tool_ids:
            tool_config = await repository.get_tool_config(tool_id)
            if tool_config is None or not bool(getattr(tool_config, "enabled", False)):
                continue
            enriched = await self._enrich_authorized_tool(
                tool_config,
                levels[tool_id],
                principal.scopes,
                caller_has_editor_role,
                proxy_safe_timeout_seconds,
            )
            if enriched is None:
                continue
            if str(getattr(getattr(tool_config, "tool_type", None), "value", getattr(tool_config, "tool_type", ""))) == "ssh_shell":
                ssh_entries.append((tool_config, enriched))
            else:
                tools.append(enriched)
        from ragtime.userspace.development_ssh import resource_metadata

        if ssh_entries:
            ssh_metadata = {
                item["component_id"]: item
                for item in await resource_metadata(
                    principal,
                    workspace,
                    configs=[config for config, _canonical in ssh_entries],
                    caller_access=levels,
                )
            }
            for config, canonical in ssh_entries:
                metadata = ssh_metadata.get(str(config.id))
                if metadata is not None:
                    tools.append({**canonical, **metadata})
        db = await get_db()
        grants = await db.workspaceindexgrant.find_many(where={"workspaceId": workspace_id}, order={"indexName": "asc"})
        indexes = [{"name": "workspace_code", "source_type": "workspace_code"}]
        # Resolve only named grants; never enumerate global metadata for a
        # workspace caller. Stale grants are omitted until an owner repairs it.
        granted_descriptors: dict[tuple[str, str], dict[str, Any]] = {}
        for grant in grants:
            descriptor = await self._resolve_general_index_descriptor(grant.indexName)
            if descriptor is not None:
                granted_descriptors[grant.id, grant.indexName] = descriptor
        backing_tool_ids = [descriptor["backing_tool_id"] for descriptor in granted_descriptors.values() if descriptor.get("backing_tool_id")]
        index_levels = await resolve_tool_access(
            user_id=principal.user_id,
            is_admin=principal.is_admin,
            surface="workspace",
            tool_config_ids=backing_tool_ids,
        )
        document_names = [descriptor["name"] for descriptor in granted_descriptors.values() if not descriptor.get("backing_tool_id")]
        allowed_document_names = await self._workspace_index_names_allowed(principal, workspace, document_names)
        if granted_descriptors:
            live_grants = await db.workspaceindexgrant.find_many(where={"workspaceId": workspace_id}, order={"indexName": "asc"})
            for grant in live_grants:
                descriptor = granted_descriptors.get((grant.id, grant.indexName))
                if descriptor and (
                    index_levels.get(descriptor["backing_tool_id"]) in {"read", "read_write"}
                    if descriptor.get("backing_tool_id")
                    else descriptor["name"] in allowed_document_names
                ):
                    indexes.append(descriptor)
        return {
            "tools": tools,
            "indexes": indexes,
            "catalog_revision": self._hash(json.dumps({"tools": tools, "indexes": indexes}, default=str, sort_keys=True))[:16],
        }

    async def _workspace_index_names_allowed(self, principal: DevelopmentPrincipal, workspace: Any, index_names: list[str]) -> set[str]:
        """Upload and Git indexes need workspace-surface read for both the caller and the workspace owner."""
        if not index_names:
            return set()
        caller_levels = await resolve_index_access(user_id=principal.user_id, is_admin=principal.is_admin, surface="workspace", index_names=index_names)
        owner_user_id = userspace_service._workspace_owner_user_id(workspace)
        owner_levels = caller_levels
        if owner_user_id and owner_user_id != principal.user_id:
            owner_principal = await userspace_service._resolve_workspace_owner_principal(workspace)
            if owner_principal is None:
                return set()
            owner_id, owner_is_admin = owner_principal
            owner_levels = await resolve_index_access(user_id=owner_id, is_admin=owner_is_admin, surface="workspace", index_names=index_names)
        return {
            name
            for name in index_names
            if caller_levels.get(name, "deny") in {"read", "read_write"} and owner_levels.get(name, "deny") in {"read", "read_write"}
        }

    async def _resolve_general_index_descriptor(self, index_name: str) -> dict[str, Any] | None:
        target = await self._bound_index(await get_db(), index_name)
        return target.descriptor if target else None

    @staticmethod
    async def _bound_index(db: Any, index_name: str) -> _BoundIndex | None:
        """Resolve the current physical owner; never treat a display alias or an old job as a grant."""
        if not public_index_name(index_name):
            return None
        try:
            owner = await ownership.index_owner(db, index_name)
        except ownership.IndexOwnershipError:
            return None
        if not owner:
            return None
        descriptor: dict[str, Any] = {"name": index_name, "source_type": owner.source, "enabled": True}
        if owner.source in {"upload", "git"}:
            metadata = await db.indexmetadata.find_unique(where={"name": index_name})
            if not metadata or not metadata.enabled or metadata.id != owner.owner_id or metadata.sourceType != owner.source:
                return None
            descriptor.update(
                description=getattr(metadata, "description", "") or "",
                document_count=getattr(metadata, "documentCount", 0),
                chunk_count=getattr(metadata, "chunkCount", 0),
            )
            alias = getattr(metadata, "displayName", None)
            return _BoundIndex(owner, (index_name, alias) if alias else (index_name,), descriptor)

        tool = await db.toolconfig.find_unique(where={"id": owner.owner_id})
        if not tool or not tool.enabled or tool.id != owner.owner_id:
            return None
        connection = tool.connectionConfig or {}
        if owner.source == "filesystem" and tool.toolType == ToolType.FILESYSTEM_INDEXER and connection.get("index_name") == index_name:
            jobs = db.filesystemindexjob
        elif owner.source == "schema" and tool.toolType in SCHEMA_INDEXER_CAPABLE_TOOL_TYPES and connection.get("schema_index_enabled"):
            jobs = db.schemaindexjob
        elif owner.source == "pdm" and tool.toolType == ToolType.SOLIDWORKS_PDM:
            jobs = db.pdmindexjob
        else:
            return None
        job = await jobs.find_first(where={"indexName": index_name}, order={"createdAt": "desc"})
        if not job or job.toolConfigId != owner.owner_id:
            return None
        descriptor.update(description=tool.description or "", backing_tool_id=owner.owner_id)
        return _BoundIndex(owner, (index_name, tool.name), descriptor)

    async def _issue_index_grant(self, principal: DevelopmentPrincipal, workspace_id: str, name: str) -> None:
        db = await get_db()
        expected = await self._bound_index(db, name)
        if expected is None:
            raise HTTPException(status_code=404, detail="Eligible index not found")
        try:
            async with db.tx() as tx:
                await ownership.lock_index_names(tx, *expected.aliases)
                if await self._bound_index(tx, name) != expected:
                    raise HTTPException(status_code=409, detail="Index ownership changed. Refresh the available indexes.")
                await self._check_search_reader(principal, workspace_id, scope="write")
                await userspace_service.enforce_workspace_role(
                    workspace_id, principal.user_id, "owner", is_admin=principal.is_admin, sync_runtime_bootstrap=False
                )
                if tool_id := expected.descriptor.get("backing_tool_id"):
                    levels = await resolve_tool_access(user_id=principal.user_id, is_admin=principal.is_admin, surface="workspace", tool_config_ids=[tool_id])
                    if levels.get(tool_id) not in {"read", "read_write"}:
                        raise HTTPException(status_code=403, detail="Index access is unavailable")
                elif expected.owner.source in {"upload", "git"}:
                    workspace = await self._workspace(principal, workspace_id, "read", sync_runtime_bootstrap=False)
                    if name not in await self._workspace_index_names_allowed(principal, workspace, [name]):
                        raise HTTPException(status_code=403, detail="Index access is unavailable")
                await tx.workspaceindexgrant.upsert(
                    where={"workspaceId_indexName": {"workspaceId": workspace_id, "indexName": name}},
                    data={"create": {"workspaceId": workspace_id, "indexName": name, "createdById": principal.user_id}, "update": {}},
                )
        except ownership.IndexOwnershipError:
            raise HTTPException(status_code=409, detail="Index ownership changed. Refresh the available indexes.") from None

    async def _check_search_reader(self, principal: DevelopmentPrincipal, workspace_id: str, *, scope: str = "read") -> None:
        if principal.credential_id or principal.oauth_grant_id:
            try:
                current = await resolve_transfer_principal(*development_transfer_binding_reference(principal))
            except DevelopmentTransferIdentityError:
                raise HTTPException(status_code=403, detail="Workspace access is unavailable") from None
            if current.user_id != principal.user_id or current.credential_id != principal.credential_id or current.is_admin != principal.is_admin:
                raise HTTPException(status_code=403, detail="Workspace access has changed")
            principal = current
        await self._workspace(principal, workspace_id, scope, sync_runtime_bootstrap=False)

    async def _search_granted_index(self, principal: DevelopmentPrincipal, workspace_id: str, args: dict[str, Any]) -> dict[str, Any]:
        name = args["index_name"]
        resources = await self._resources(principal, workspace_id)
        granted = next((item for item in resources["indexes"] if item["name"] == name), None)
        denied = HTTPException(status_code=403, detail="Index is not granted to this workspace")
        if not granted or not public_index_name(name):
            raise denied
        source = granted["source_type"]
        tool_id = granted.get("backing_tool_id")
        if source not in {"upload", "git", "filesystem", "schema", "pdm"} or bool(tool_id) != (source in {"filesystem", "schema", "pdm"}):
            raise denied
        scope = SearchScope(source, tool_id or name)
        db = await get_db()
        where: WorkspaceIndexGrantWhereUniqueInput = {"workspaceId_indexName": {"workspaceId": workspace_id, "indexName": name}}
        grant = await db.workspaceindexgrant.find_unique(where=where)
        if grant is None:
            raise denied
        target = await self._bound_index(db, name)
        if not target or target.owner.source != source or target.descriptor.get("backing_tool_id") != tool_id:
            raise denied

        async def reauthorize(candidate: SearchScope) -> bool:
            if candidate != scope:
                return False
            await self._check_search_reader(principal, workspace_id)
            if await self._bound_index(db, name) != target:
                return False
            if tool_id:
                levels = await resolve_tool_access(user_id=principal.user_id, is_admin=principal.is_admin, surface="workspace", tool_config_ids=[tool_id])
                if levels.get(tool_id) not in {"read", "read_write"}:
                    return False
            else:
                workspace = await self._workspace(principal, workspace_id, "read", sync_runtime_bootstrap=False)
                if name not in await self._workspace_index_names_allowed(principal, workspace, [name]):
                    return False
            live = await db.workspaceindexgrant.find_unique(where=where)
            return live is not None and live.id == grant.id

        if not await reauthorize(scope):
            raise denied
        query = args["query"]
        if source in {"upload", "git"}:
            metadata = {**granted, "id": target.owner.owner_id}
            entries, issues = await search_documents(query, metadata=[metadata], dbs=rag.faiss_dbs, reauthorize=reauthorize, limit=8, max_chars_per_result=1200)
            result = "\n\n".join(f"{item['source']}\n{item['content']}" for item in entries)
            if not result:
                result = "Search unavailable." if any(not item.get("warning") for item in issues) else "No relevant documents found."
            for item in issues:
                if item.get("warning"):
                    result += f"\n\n{item['message']}"
        elif source == "filesystem":
            result = await search_filesystem_index(
                query=query, index_name=name, tool_config_id=tool_id, reauthorize=reauthorize, max_results=8, max_chars_per_result=1200
            )
        elif source == "schema":
            result = await search_schema_index(query=query, index_name=name, tool_config_id=tool_id, reauthorize=reauthorize, max_results=8)
        else:
            result = await search_pdm_index(query=query, index_name=name, tool_config_id=tool_id, reauthorize=reauthorize, max_results=8)
        if not await reauthorize(scope):
            raise denied
        return {"index_name": name, "source_type": source, "result": result}

    async def _exec(self, principal: DevelopmentPrincipal, workspace_id: str, action: str, args: dict[str, Any]) -> Any:
        from ragtime.userspace.runtime_service import userspace_runtime_service

        started = asyncio.get_running_loop().time()
        try:
            deadline = _exec_deadline.get()
            if deadline is None:
                proxy_timeout = await asyncio.wait_for(get_http_proxy_safe_timeout_seconds(), timeout=0.25)
                deadline = started + max(0, int(proxy_timeout) - 5)
            session = await asyncio.wait_for(
                userspace_runtime_service.get_runtime_session(workspace_id, principal.user_id),
                timeout=max(0, deadline - asyncio.get_running_loop().time()),
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Exec setup timed out") from None
        active = session.session
        if not active:
            raise HTTPException(status_code=404, detail={"code": "runtime_not_running", "message": "No active runtime session"})
        provider = active.provider_session_id
        wait = args.get("wait_seconds", 0)
        if not isinstance(wait, int) or isinstance(wait, bool) or wait < 0 or wait > 55:
            raise HTTPException(status_code=422, detail="wait_seconds must be between 0 and 55")
        if action == "exec_start":
            from ragtime.core.app_settings import get_app_settings
            from ragtime.core.userspace_limits import resolve_userspace_exec_timeout

            try:
                app_settings = await asyncio.wait_for(get_app_settings(), timeout=max(0, deadline - asyncio.get_running_loop().time()))
                timeout_seconds = resolve_userspace_exec_timeout(app_settings, args.get("timeout_seconds"))
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Exec setup timed out") from None
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            create_request = userspace_runtime_service._runtime_manager_request(
                "POST",
                f"/sessions/{provider}/exec-jobs",
                json_payload={
                    "command": args["command"],
                    "timeout_seconds": timeout_seconds,
                    "cwd": args.get("cwd"),
                    "user_id": principal.user_id,
                    "credential_id": principal.credential_id,
                    "operation": "development_exec",
                },
                retry_safe=False,
            )
            try:
                created = await asyncio.wait_for(create_request, timeout=max(0, deadline - EXEC_RESPONSE_MARGIN_SECONDS - asyncio.get_running_loop().time()))
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Exec job creation timed out; its outcome is unknown") from None
            if not wait or created.get("status") not in {"running", "pending", "queued"}:
                return created
            remaining = min(wait, max(0, deadline - EXEC_RESPONSE_MARGIN_SECONDS - asyncio.get_running_loop().time()))
            return await self._wait_for_exec(userspace_runtime_service, provider, created["id"], 0, 16384, remaining, initial=created)
        suffix = "exec-jobs" if action == "exec_list" else f"exec-jobs/{args['job_id']}"
        if action == "exec_cancel":
            try:
                return await asyncio.wait_for(
                    userspace_runtime_service._runtime_manager_request("POST", f"/sessions/{provider}/{suffix}/cancel", retry_safe=False),
                    timeout=max(0, deadline - asyncio.get_running_loop().time()),
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Exec cancellation timed out; its outcome is unknown") from None
        if action == "exec_get":
            cursor = int(args.get("cursor", 0))
            limit = int(args.get("limit", 16384))
            if wait:
                remaining = min(wait, max(0, deadline - asyncio.get_running_loop().time()))
                if not remaining:
                    raise HTTPException(status_code=504, detail="Exec job read timed out")
                return await self._wait_for_exec(userspace_runtime_service, provider, args["job_id"], cursor, limit, remaining)
            suffix += f"?cursor={cursor}&limit={limit}"
        try:
            return await asyncio.wait_for(
                userspace_runtime_service._runtime_manager_request("GET", f"/sessions/{provider}/{suffix}", allow_list_response=action == "exec_list"),
                timeout=max(0, deadline - asyncio.get_running_loop().time()),
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Exec job read timed out") from None

    @staticmethod
    async def _wait_for_exec(runtime: Any, provider: str | None, job_id: str, cursor: int, limit: int, wait: float, *, initial: Any = None) -> Any:
        deadline = asyncio.get_running_loop().time() + wait
        result = initial
        path = f"/sessions/{provider}/exec-jobs/{job_id}?cursor={cursor}&limit={limit}"
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return result
            try:
                result = await asyncio.wait_for(runtime._runtime_manager_request("GET", path, retry_safe=False), timeout=remaining)
            except asyncio.TimeoutError:
                if result is not None:
                    return _observation_unavailable(result)
                raise HTTPException(status_code=504, detail="Exec job read timed out") from None
            except Exception:
                # An acknowledged job is never replayed; keep its identity and last known state.
                if result is None:
                    raise
                return _observation_unavailable(result)
            if result.get("status") not in {"running", "pending", "queued"}:
                return result
            await asyncio.sleep(min(0.2, max(0, deadline - asyncio.get_running_loop().time())))

    async def execute(self, principal: DevelopmentPrincipal, workspace_id: str, operation: str, arguments: dict[str, Any] | None = None) -> Any:
        """Guard development inputs before side effects and outputs before release."""
        if operation.startswith("exec_"):
            started = asyncio.get_running_loop().time()
            try:
                timeout = await asyncio.wait_for(get_http_proxy_safe_timeout_seconds(), timeout=0.25)
                deadline = started + max(0, int(timeout) - 5)
                token = _exec_deadline.set(deadline)
                try:
                    return await asyncio.wait_for(
                        self._execute_with_protection(principal, workspace_id, operation, arguments),
                        timeout=max(0, deadline - asyncio.get_running_loop().time()),
                    )
                finally:
                    _exec_deadline.reset(token)
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Exec operation timed out; its outcome may be unknown") from None
        return await self._execute_with_protection(principal, workspace_id, operation, arguments)

    async def _execute_with_protection(self, principal: DevelopmentPrincipal, workspace_id: str, operation: str, arguments: dict[str, Any] | None) -> Any:
        # HTTP calls have no pre-bound context. MCP dispatch does, and must
        # retain its trusted route identity rather than replacing it.
        if content_protection_service.current_context() is None:
            with external_protection_context(principal, surface="development", resource_id=workspace_id):
                return await self._execute_with_context(principal, workspace_id, operation, arguments)
        return await self._execute_with_context(principal, workspace_id, operation, arguments)

    async def get_resource_catalog(self, principal: DevelopmentPrincipal, workspace_id: str) -> dict[str, Any]:
        """Return the protected, selected-resource catalog for bounded readers.

        This intentionally bypasses the public operation registry: the catalog is
        an implementation detail, not an unpaged development operation.
        """

        async def read_catalog() -> dict[str, Any]:
            await self._workspace(principal, workspace_id, "read")
            await self._audit_operation(principal, workspace_id, "resources_catalog", "read")
            resources = await self._resources(principal, workspace_id)
            return {"authorized_tools": resources["tools"], "authorized_indexes": resources["indexes"]}

        if content_protection_service.current_context() is None:
            with external_protection_context(principal, surface="development", resource_id=workspace_id):
                return await self._execute_with_context(principal, workspace_id, "resources_catalog", dispatch=read_catalog)
        return await self._execute_with_context(principal, workspace_id, "resources_catalog", dispatch=read_catalog)

    async def _execute_with_context(
        self,
        principal: DevelopmentPrincipal,
        workspace_id: str,
        operation: str,
        arguments: dict[str, Any] | None = None,
        *,
        dispatch: Callable[[], Awaitable[Any]] | None = None,
    ) -> Any:
        candidate = {"workspace_id": workspace_id, "operation": operation, "arguments": arguments or {}}
        try:
            await authorize_external_content(
                candidate,
                direction="inbound",
                principal=principal,
                surface="development",
                tool_id=operation,
                resource_id=workspace_id,
                operation=operation,
            )
            result = await dispatch() if dispatch is not None else await self._execute_unprotected(principal, workspace_id, operation, arguments)
            await authorize_external_content(
                release_candidate(result),
                direction="outbound",
                principal=principal,
                surface="development",
                tool_id=operation,
                resource_id=workspace_id,
                operation=operation,
                execution_completed=True,
            )
            return result
        except Exception as exc:
            # Existing operational errors remain available only after their
            # body has passed the same release gate. Protection failures get a
            # fixed transport-safe detail instead of classifier diagnostics.
            if hasattr(exc, "public_detail"):
                raise HTTPException(status_code=403, detail=public_error_detail(exc)) from exc
            try:
                await authorize_external_content(
                    {"error": getattr(exc, "detail", str(exc))},
                    direction="outbound",
                    principal=principal,
                    surface="development",
                    tool_id=operation,
                    resource_id=workspace_id,
                    operation=operation,
                )
            except Exception as release_exc:
                raise HTTPException(status_code=403, detail=public_error_detail(release_exc)) from release_exc
            raise

    async def _execute_unprotected(self, principal: DevelopmentPrincipal, workspace_id: str, operation: str, arguments: dict[str, Any] | None = None) -> Any:
        args = arguments if arguments is not None else {}
        op = next((item for item in _OPERATIONS if item[0] == operation), None)
        if op is None:
            raise HTTPException(status_code=404, detail="Unknown development operation")
        args = self._validate_arguments(op[3], args)
        scope = op[2]
        if operation in {"files_manifest", "files_export", "transfer_stage_create", "files_apply", "code_search", "index_search"}:
            workspace = await self._workspace(principal, workspace_id, scope, sync_runtime_bootstrap=False)
        else:
            workspace = await self._workspace(principal, workspace_id, scope)
        await self._audit_operation(principal, workspace_id, operation, scope)
        if operation == "context":
            return await self._context(principal, workspace_id)
        if operation == "operation_describe":
            contract = next((item for item in self.list_operations(principal.scopes, principal=principal) if item["name"] == args["operation"]), None)
            if contract is None:
                raise HTTPException(status_code=404, detail="Operation is not authorized")
            return contract
        if operation == "files_list":
            return await _with_file_authority(
                workspace_id,
                lambda: planning_service.list_files(
                    workspace_id,
                    principal.user_id,
                    prefix=str(args.get("prefix", "")),
                    offset=int(args.get("offset", 0)),
                    limit=int(args.get("limit", 200)),
                    developer_full_inventory=True,
                ),
            )
        if operation == "files_manifest":
            return await _with_file_authority(workspace_id, lambda: self._files_manifest(principal, workspace_id, args))
        if operation == "files_export":
            return await self._files_export(principal, workspace_id, args)
        if operation == "transfer_stage_create":
            return await self._transfer_stage_create(principal, workspace_id, args)
        if operation == "file_read":
            return await self._read_with_hash(
                principal,
                workspace_id,
                args["path"],
                start_line=args.get("start_line", 1),
                max_lines=args.get("max_lines", 400),
                exact=args.get("exact", False),
            )
        if operation == "files_apply":
            return await self._files_apply(principal, workspace_id, args)
        if operation in {"file_write", "file_patch", "file_delete"}:
            from ragtime.userspace.runtime_service import userspace_runtime_service

            normalized_path = userspace_service._normalize_workspace_relative_path(args["path"])
            paths = [normalized_path]
            if operation != "file_delete" and _requires_entrypoint_wiring(normalized_path, "module_ts"):
                paths.append(_USERSPACE_PREVIEW_ENTRY_PATH)
            async with (
                userspace_runtime_service.workspace_file_authority(workspace_id),
                _file_mutation_locks(workspace_id, paths),
            ):
                current_content: str | None = None
                existing_file = None
                try:
                    current_file = await userspace_service.get_workspace_file(
                        workspace_id, args["path"], principal.user_id, is_admin=principal.is_admin, initialize_git=False
                    )
                    current_content = current_file.content
                    existing_file = current_file
                except HTTPException as exc:
                    if not self._is_file_not_found(exc):
                        raise
                expected = args["expected_hash"]
                actual = self._hash(current_content) if current_content is not None else None
                if expected != actual:
                    raise HTTPException(status_code=409, detail={"code": "content_hash_conflict", "expected_hash": expected, "actual_hash": actual})
                if operation == "file_delete":
                    await userspace_service.delete_workspace_file(
                        workspace_id, args["path"], principal.user_id, expected_content_hash=expected, require_content_hash=True, mutation_lock_held=True
                    )
                    return {"path": args["path"], "deleted": True}
                if operation == "file_write":
                    content = args["content"]
                else:
                    if current_content is None:
                        raise HTTPException(status_code=409, detail="Patch target not found")
                    if "edits" in args:
                        content = self._apply_ordered_edits(current_content, args["edits"])
                    else:
                        if args["old"] not in current_content:
                            raise HTTPException(status_code=409, detail="Patch target not found")
                        content = current_content.replace(args["old"], args["new"], 1)
                request = self._build_file_write_request(
                    content=content,
                    arguments=args,
                    existing_file=existing_file if operation == "file_patch" else None,
                )
                result = await userspace_service.upsert_workspace_file(
                    workspace_id, args["path"], request, principal.user_id, expected_content_hash=expected, require_content_hash=True, mutation_lock_held=True
                )
                return {"path": result.path, "content_hash": self._hash(content), "updated_at": result.updated_at}
        if operation == "code_search":
            return await agent_read_service.search_code(
                workspace_id,
                principal.user_id,
                is_admin=principal.is_admin,
                query=str(args["query"]),
                mode=args.get("mode", "hybrid"),
                max_results=int(args.get("max_results", 8)),
                max_chars_per_result=1200,
            )
        if operation == "snapshot_create":
            snapshot = await _with_file_authority(
                workspace_id, lambda: userspace_service.create_snapshot(workspace_id, principal.user_id, str(args.get("message") or "Snapshot"))
            )
            return snapshot.model_dump()
        if operation == "snapshots_list":
            return {"snapshots": [item.model_dump() for item in await userspace_service.list_snapshots(workspace_id, principal.user_id)]}
        if operation == "snapshot_restore":
            return (await userspace_service.restore_snapshot(workspace_id, str(args["snapshot_id"]), principal.user_id)).model_dump()
        if operation == "validate":
            from ragtime.rag.components import validate_userspace_source_content

            status = await userspace_service.get_workspace_entrypoint_status_authoritative(workspace_id)
            files = await userspace_service.list_workspace_files(workspace_id, principal.user_id, is_admin=principal.is_admin)
            diagnostics = []
            for item in files:
                if not item.path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py", ".html", ".htm")):
                    continue
                try:
                    source = await userspace_service.get_workspace_file(workspace_id, item.path, principal.user_id, is_admin=principal.is_admin)
                except HTTPException:
                    continue
                diagnostics.append({"path": item.path, **await validate_userspace_source_content(source.content, item.path)})
            return {
                "entrypoint": {"state": status.state, "framework": status.framework, "command": status.command, "cwd": status.cwd, "error": status.error},
                "valid": status.state == "valid" and all(not item.get("errors") for item in diagnostics),
                "diagnostics": diagnostics,
            }
        if operation in {"runtime_status", "runtime_start", "runtime_stop", "preview_launch"}:
            from ragtime.userspace.runtime_service import userspace_runtime_service

            if operation == "runtime_status":
                # Refresh provider-backed readiness first; this is read-only and
                # deliberately does not start or reconcile a runtime session.
                observed_status = await userspace_runtime_service.get_devserver_status(workspace_id, principal.user_id, allow_recovery=False)
                session_response = await userspace_runtime_service.get_runtime_session(workspace_id, principal.user_id)
                session = session_response.session.model_dump() if session_response.session is not None else None
                return {
                    "workspace_id": workspace_id,
                    "session": session,
                    "observed_status": observed_status.model_dump(),
                    "observation": observed_status.observation.model_dump() if observed_status.observation else None,
                    "session_record": {"source": "database", "liveness_authoritative": False},
                }
            if operation == "runtime_start":
                return (await userspace_runtime_service.start_runtime_session(workspace_id, principal.user_id)).model_dump()
            if operation == "runtime_stop":
                return (await userspace_runtime_service.stop_runtime_session(workspace_id, principal.user_id)).model_dump()
            origin = str(args.get("control_plane_origin") or userspace_runtime_service._default_public_control_plane_origin())
            return (
                await userspace_runtime_service.issue_workspace_preview_launch(workspace_id, principal.user_id, control_plane_origin=origin, auto_start=True)
            ).model_dump()
        if operation == "resources":
            if not args:
                return await self._resources(principal, workspace_id)
            from ragtime.userspace.development_bootstrap import read_resources

            catalog = await self.get_resource_catalog(principal, workspace_id)
            return read_resources(
                {"capabilities": catalog},
                offset=args.get("offset", 0),
                limit=args.get("limit", 20),
                query=args.get("query"),
            )
        if operation in {item[0] for item in MANAGEMENT_OPERATIONS}:
            return await execute_management_operation(principal, workspace_id, operation, args)
        if operation in {"ssh_execute", "ssh_transfer"}:
            from ragtime.userspace.development_ssh import execute as ssh_execute
            from ragtime.userspace.development_ssh import transfer as ssh_transfer

            if operation == "ssh_execute":
                return await ssh_execute(principal, workspace_id, workspace, args)
            return await ssh_transfer(principal, workspace_id, workspace, dict(args))
        if operation == "http_api_catalog_search":
            catalog = await self._resources(principal, workspace_id)
            tool = next((item for item in catalog["tools"] if item["component_id"] == args["component_id"]), None)
            if tool is None or tool.get("tool_type") != "http_api":
                raise HTTPException(status_code=403, detail="HTTP API tool is not authorized for this caller")
            config = await repository.get_tool_config(args["component_id"])
            if config is None:
                raise HTTPException(status_code=404, detail="HTTP API tool is unavailable")
            try:
                connection = HttpApiConnectionConfig(**(getattr(config, "connection_config", {}) or {}))
            except Exception as exc:
                raise HTTPException(status_code=409, detail="HTTP API catalog is unavailable") from exc
            if not connection.openapi_catalog:
                return {"component_id": args["component_id"], "query": args["query"], "total_results": 0, "results": []}
            limit = max(1, min(int(args.get("limit", 10)), 50))
            matches = search_openapi_catalog(connection.openapi_catalog, args["query"], limit=limit)
            return {
                "component_id": args["component_id"],
                "query": args["query"],
                "total_results": len(matches),
                "results": [
                    {
                        "operation_id": item.operation_id,
                        "method": getattr(item.method, "value", item.method),
                        "path": item.path,
                        "summary": item.summary,
                        "description": item.description,
                        "tags": list(item.tags),
                    }
                    for item in matches
                ],
            }
        if operation == "execute_component":
            catalog = await self._resources(principal, workspace_id)
            tool = next((item for item in catalog["tools"] if item["component_id"] == args["component_id"]), None)
            if tool is None:
                raise HTTPException(status_code=403, detail="Tool is not authorized for this caller")
            if tool["tool_type"] in _USPACE_DEVELOPMENT_SERVER_LANE_TOOL_TYPES:
                await self._workspace(principal, workspace_id, "exec")
                component_result = await userspace_service.execute_component_from_development_server_lane(
                    workspace_id,
                    ExecuteComponentRequest(component_id=args["component_id"], request=args["request"]),
                    user_id=principal.user_id,
                    credential_id=principal.credential_id,
                    caller_write_allowed=tool["access"] == "read_write" and "write" in principal.scopes,
                )
                return component_result.model_dump()
            component_result = await userspace_service.execute_component(
                workspace_id, ExecuteComponentRequest(component_id=args["component_id"], request=args["request"]), principal.user_id
            )
            return component_result.model_dump()
        if operation == "index_search":
            if args["index_name"] != "workspace_code":
                return await self._search_granted_index(principal, workspace_id, args)
            return await agent_read_service.search_code(
                workspace_id, principal.user_id, is_admin=principal.is_admin, query=str(args["query"]), mode="hybrid", max_results=8, max_chars_per_result=1200
            )
        if operation in {"index_grants_list", "index_grant_create", "index_grant_delete"}:
            await userspace_service.enforce_workspace_role(workspace_id, principal.user_id, "owner", is_admin=principal.is_admin)
            db = await get_db()
            if operation == "index_grants_list":
                resources = await self._resources(principal, workspace_id)
                return {"grants": [item["name"] for item in resources["indexes"] if item["name"] != "workspace_code"]}
            if operation == "index_grant_create":
                await self._issue_index_grant(principal, workspace_id, args["index_name"])
                return {"index_name": args["index_name"], "granted": True}
            await db.workspaceindexgrant.delete_many(where={"workspaceId": workspace_id, "indexName": str(args["index_name"])})
            return {"index_name": args["index_name"], "granted": False}
        if operation.startswith("exec_"):
            return await self._exec(principal, workspace_id, operation, args)
        raise HTTPException(status_code=400, detail="Invalid development operation state")

    @staticmethod
    async def _audit_operation(principal: DevelopmentPrincipal, workspace_id: str, operation: str, scope: str) -> None:
        """Record a development action without retaining its caller arguments."""
        from ragtime.userspace.runtime_service import userspace_runtime_service

        await userspace_runtime_service._audit(
            workspace_id,
            "development_operation",
            user_id=principal.user_id,
            session_id=None,
            payload={"operation": operation, "credential_id": principal.credential_id, "scope": scope},
        )


development_service = DevelopmentService()
