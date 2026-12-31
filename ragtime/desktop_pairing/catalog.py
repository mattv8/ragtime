"""Authorized hosted catalog and live events for paired Desktop servers."""

import asyncio
import contextlib
import hashlib
import json
import re
import time
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import HTTPException, Request

from ragtime.core.app_settings import get_enabled_tool_configs
from ragtime.core.tool_access import resolve_index_access, resolve_tool_access, tool_type_supports_write
from ragtime.desktop_pairing.auth import DefaultRouteFilterConstraint, PairedPrincipal, authenticate_paired_desktop
from ragtime.desktop_pairing.models import (
    CompanionKind,
    HostedCatalogItem,
    HostedCompanionDef,
    HostedGroupItem,
    HostedSkillMeta,
    PairedServerCatalogResponse,
    UnavailableCode,
)
from ragtime.indexer.repository import repository
from ragtime.indexer.tool_health import ToolHealthCheckResult, tool_health_monitor
from ragtime.mcp.server import register_tools_changed_callback
from ragtime.mcp.tools import MCPToolAdapter
from ragtime.solidworks.linking import hidden_pdm_config_ids, links_of

DESCRIPTION_MAX_CHARS = 1200
KEEPALIVE_SECONDS = 15.0
GRANT_RECHECK_SECONDS = 30.0
HEALTH_POLL_SECONDS = 1.0
RESERVED_TOOL_NAMES = frozenset({"ssh_transfer", "propose_skill"})
RESERVED_TOOL_NAME_PREFIX = "workspace_development"
REVOKED_STATUS_CODES = frozenset({401, 403})
GIT_SOURCE_TYPE = "git"
SOLIDWORKS_TOOL_TYPE = "solidworks"
HTTP_API_TOOL_TYPE = "http_api"
FILESYSTEM_INDEXER_TOOL_TYPE = "filesystem_indexer"

_active_grant_streams: dict[str, asyncio.Event] = {}
_stream_wakeups: set[asyncio.Event] = set()


@dataclass(frozen=True)
class _ToolScope:
    adapter: MCPToolAdapter
    route_filter: DefaultRouteFilterConstraint | None
    levels: Mapping[str, str]
    configs_by_id: dict[str, dict[str, Any]]
    group_ids: dict[str, str | None]
    groups_by_id: dict[str, Any]


@dataclass
class _StreamState:
    principal: PairedPrincipal
    item_ids: set[str]
    catalog_hash: str
    last_grant_check: float


async def build_paired_catalog(principal: PairedPrincipal) -> PairedServerCatalogResponse:
    adapter = MCPToolAdapter()
    visible = [cfg for cfg in await get_enabled_tool_configs() if _is_route_visible_tool(cfg, principal.route_filter)]
    levels = await resolve_tool_access(
        subject=principal.access_subject,
        surface="mcp",
        tool_config_ids=[str(cfg["id"]) for cfg in visible],
    )
    authorized = [cfg for cfg in visible if levels.get(str(cfg["id"]), "deny") != "deny" and not _is_reserved_tool(cfg, adapter)]
    hidden_pdm_ids = hidden_pdm_config_ids(authorized)
    groups_by_id, group_ids = await _load_group_index()
    scope = _ToolScope(
        adapter=adapter,
        route_filter=principal.route_filter,
        levels=levels,
        configs_by_id={str(cfg["id"]): cfg for cfg in authorized},
        group_ids=group_ids,
        groups_by_id=groups_by_id,
    )
    tool_items = [await _tool_item(cfg, scope) for cfg in authorized if str(cfg["id"]) not in hidden_pdm_ids]
    index_items = [_document_index_item(row) for row in await _authorized_indexes(principal)]
    items = [*tool_items, *index_items]
    groups = _referenced_groups(items, groups_by_id)
    return PairedServerCatalogResponse(
        server_origin=principal.server_origin,
        user_id=principal.user_id,
        username=principal.username,
        display_name=principal.display_name,
        checked_at=datetime.now(timezone.utc).isoformat(),
        catalog_hash=_catalog_hash(groups, items),
        groups=groups,
        items=items,
    )


async def stream_paired_events(request: Request, principal: PairedPrincipal) -> AsyncGenerator[str, None]:
    superseded = _supersede_grant_stream(principal.grant_id)
    wakeup = asyncio.Event()
    _stream_wakeups.add(wakeup)
    register_tools_changed_callback(_on_tools_changed)
    health_queue = await tool_health_monitor.subscribe()
    try:
        async with contextlib.aclosing(_stream_messages(request, principal, superseded, wakeup, health_queue)) as messages:
            async for message in messages:
                yield message
    finally:
        _stream_wakeups.discard(wakeup)
        await tool_health_monitor.unsubscribe(health_queue)
        if _active_grant_streams.get(principal.grant_id) is superseded:
            del _active_grant_streams[principal.grant_id]


async def _stream_messages(
    request: Request,
    principal: PairedPrincipal,
    superseded: asyncio.Event,
    wakeup: asyncio.Event,
    health_queue: asyncio.Queue[ToolHealthCheckResult],
) -> AsyncGenerator[str, None]:
    catalog = await build_paired_catalog(principal)
    state = _StreamState(principal, _item_ids(catalog), catalog.catalog_hash, time.monotonic())
    last_emit = time.monotonic()
    while not superseded.is_set() and not await request.is_disconnected():
        if _is_expired(state.principal):
            yield _sse("token_expired", {})
            return
        try:
            messages = await _poll_events(request, state, wakeup, health_queue)
        except HTTPException as exc:
            if exc.status_code not in REVOKED_STATUS_CODES:
                raise
            yield _sse("access_revoked", {"reason": "grant_revoked"})
            return
        if not messages and time.monotonic() - last_emit >= KEEPALIVE_SECONDS:
            messages = [": keepalive\n\n"]
        for message in messages:
            yield message
        if messages:
            last_emit = time.monotonic()


async def _poll_events(
    request: Request,
    state: _StreamState,
    wakeup: asyncio.Event,
    health_queue: asyncio.Queue[ToolHealthCheckResult],
) -> list[str]:
    messages = [message for result in await _next_health_results(health_queue) for message in _heartbeat_messages(result, state.item_ids)]
    grant_due = time.monotonic() - state.last_grant_check >= GRANT_RECHECK_SECONDS
    if grant_due or wakeup.is_set():
        wakeup.clear()
        state.last_grant_check = time.monotonic()
        messages.extend(await _refresh_catalog(request, state))
    return messages


async def _refresh_catalog(request: Request, state: _StreamState) -> list[str]:
    state.principal = await authenticate_paired_desktop(request)
    catalog = await build_paired_catalog(state.principal)
    state.item_ids = _item_ids(catalog)
    if catalog.catalog_hash == state.catalog_hash:
        return []
    state.catalog_hash = catalog.catalog_hash
    return [_sse("catalog_changed", {"catalog_hash": catalog.catalog_hash})]


async def _next_health_results(health_queue: asyncio.Queue[ToolHealthCheckResult]) -> list[ToolHealthCheckResult]:
    try:
        first = await asyncio.wait_for(health_queue.get(), timeout=HEALTH_POLL_SECONDS)
    except TimeoutError:
        return []
    results = [first]
    while not health_queue.empty():
        results.append(health_queue.get_nowait())
    return results


def _heartbeat_messages(result: ToolHealthCheckResult, item_ids: set[str]) -> list[str]:
    return [_sse("heartbeat", _heartbeat_payload(tool_id)) for tool_id in sorted(result.changed_tool_ids & item_ids)]


def _heartbeat_payload(tool_id: str) -> dict[str, Any]:
    available, unavailable_code = _availability(tool_id)
    return {"item_id": tool_id, "available": available, "unavailable_code": unavailable_code}


def _availability(tool_id: str) -> tuple[bool, UnavailableCode | None]:
    status = tool_health_monitor.get_status(tool_id)
    if status is None or not tool_health_monitor.is_status_fresh(status):
        return False, "heartbeat_missing"
    if not status.alive:
        return False, "heartbeat_failed"
    return True, None


async def _load_group_index() -> tuple[dict[str, Any], dict[str, str | None]]:
    groups_by_id = {group.id: group for group in await repository.list_tool_groups() if group.id}
    group_ids = {tool.id: tool.group_id for tool in await repository.list_tool_configs(enabled_only=True) if tool.id}
    return groups_by_id, group_ids


async def _tool_item(cfg: dict[str, Any], scope: _ToolScope) -> HostedCatalogItem:
    """Export one tool's catalog entry.

    ``ToolConfig.description`` is user-visible summary text, shown the same way as Chat and MCP tool listings.
    ``connection_config`` and credential fields are never exported.
    """
    tool_id = str(cfg["id"])
    tool_type = str(cfg.get("tool_type") or "")
    name = str(cfg.get("name") or "")
    effective_write = bool(cfg.get("allow_write")) and tool_type_supports_write(tool_type) and scope.levels.get(tool_id) == "read_write"
    read_schema = _input_schema(scope.adapter, {**cfg, "allow_write": False})
    write_schema = _input_schema(scope.adapter, {**cfg, "allow_write": True}) if effective_write else read_schema
    available, unavailable_code = _availability(tool_id)
    group_id = scope.group_ids.get(tool_id)
    group = scope.groups_by_id.get(group_id) if group_id else None
    skills = _tool_skills(cfg, scope.configs_by_id)
    return HostedCatalogItem(
        kind="tool_config",
        item_id=tool_id,
        slug=_slug(name),
        name=name,
        tool_type=tool_type,
        description=_strip_skill_lines_and_truncate(str(cfg.get("description") or name)),
        read_description=_tool_description(scope.adapter, {**cfg, "allow_write": False}),
        write_description=_tool_description(scope.adapter, {**cfg, "allow_write": effective_write}),
        group_id=group.id if group else None,
        group_name=group.name if group else None,
        effective_allow_write=effective_write,
        available=available,
        unavailable_code=unavailable_code,
        read_input_schema=read_schema,
        write_input_schema=write_schema,
        skill_count=len(skills),
        skills=skills,
        companions=await _companions(scope, cfg),
    )


def _is_route_visible_tool(cfg: dict[str, Any], route_filter: DefaultRouteFilterConstraint | None) -> bool:
    if route_filter is None:
        return True
    tool_id = str(cfg.get("id") or "")
    if tool_id not in route_filter.tool_config_ids:
        return False
    if cfg.get("tool_type") == FILESYSTEM_INDEXER_TOOL_TYPE and route_filter.selected_filesystem_indexes is not None:
        return tool_id in route_filter.selected_filesystem_indexes
    return True


def _is_reserved_tool(cfg: dict[str, Any], adapter: MCPToolAdapter) -> bool:
    tool_name = adapter._build_tool_name(cfg)
    return tool_name in RESERVED_TOOL_NAMES or tool_name.startswith(RESERVED_TOOL_NAME_PREFIX)


def _input_schema(adapter: MCPToolAdapter, config: dict[str, Any]) -> dict[str, Any]:
    return adapter._build_input_schema(config) or {}


def _tool_description(adapter: MCPToolAdapter, config: dict[str, Any]) -> str:
    without_skills = {**config, "skills": [], "pdm_link": None, "pdm_links": None}
    return _strip_skill_lines_and_truncate(adapter._build_tool_description(without_skills))


def _tool_skills(cfg: dict[str, Any], configs_by_id: dict[str, dict[str, Any]]) -> list[HostedSkillMeta]:
    owners = [cfg, *_linked_pdm_configs(cfg, configs_by_id)]
    return [
        HostedSkillMeta(
            skill_id=str(skill.get("id") or ""),
            name=str(skill.get("name") or ""),
            description=_strip_skill_lines_and_truncate(str(skill.get("description") or "")),
        )
        for owner in owners
        for skill in owner.get("skills") or []
    ]


def _linked_pdm_configs(cfg: dict[str, Any], configs_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if cfg.get("tool_type") != SOLIDWORKS_TOOL_TYPE:
        return []
    return [configs_by_id[link["pdm_tool_id"]] for link in links_of(cfg) if link["pdm_tool_id"] in configs_by_id]


async def _companions(scope: _ToolScope, cfg: dict[str, Any]) -> list[HostedCompanionDef]:
    tool_id = str(cfg["id"])
    companions: list[HostedCompanionDef] = []
    if _schema_companion_visible(scope.route_filter, tool_id):
        schema_definition = await scope.adapter._create_schema_search_tool_definition(cfg)
        if schema_definition is not None:
            companions.append(_companion(schema_definition, "companion_schema", "schema"))
    if cfg.get("tool_type") == HTTP_API_TOOL_TYPE:
        api_definition = await scope.adapter._create_http_api_catalog_search_tool_definition(cfg)
        if api_definition is not None:
            companions.append(_companion(api_definition, "companion_api", "api"))
    return companions


def _schema_companion_visible(route_filter: DefaultRouteFilterConstraint | None, tool_id: str) -> bool:
    return route_filter is None or route_filter.selected_schema_indexes is None or tool_id in route_filter.selected_schema_indexes


def _companion(definition: Any, companion_kind: CompanionKind, slug_suffix: Literal["schema", "api"]) -> HostedCompanionDef:
    return HostedCompanionDef(
        companion_kind=companion_kind,
        slug_suffix=slug_suffix,
        description=_strip_skill_lines_and_truncate(definition.description),
        input_schema=dict(definition.input_schema),
    )


async def _authorized_indexes(principal: PairedPrincipal) -> list[Any]:
    rows = [row for row in await repository.list_index_metadata() if row.enabled and _is_route_visible_index(row, principal.route_filter)]
    if not rows:
        return []
    levels = await resolve_index_access(
        subject=principal.access_subject,
        surface="mcp",
        index_names=[row.name for row in rows],
    )
    return [row for row in rows if levels.get(row.name, "deny") != "deny"]


def _is_route_visible_index(row: Any, route_filter: DefaultRouteFilterConstraint | None) -> bool:
    if route_filter is None:
        return True
    if not route_filter.include_knowledge_search:
        return False
    return route_filter.selected_document_indexes is None or row.name in route_filter.selected_document_indexes


def _is_git_index(row: Any) -> bool:
    return str(row.sourceType).lower() == GIT_SOURCE_TYPE


def _document_index_item(row: Any) -> HostedCatalogItem:
    name = str(row.displayName or row.name)
    description = _describe(f"Search the indexed documents from '{name}'.", str(row.description or ""))
    return HostedCatalogItem(
        kind="document_index",
        item_id=str(row.id),
        slug=str(row.name),
        name=name,
        tool_type="git_index" if _is_git_index(row) else "knowledge_index",
        description=description,
        read_description=description,
        write_description=description,
        effective_allow_write=False,
        available=True,
        unavailable_code=None,
        read_input_schema=_document_search_schema(),
        write_input_schema=_document_search_schema(),
        skill_count=0,
        skills=[],
        companions=[],
    )


def _document_search_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 4000, "description": "Search query"},
            "k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5, "description": "Max results (1-50)"},
        },
        "required": ["query"],
    }


def _referenced_groups(items: list[HostedCatalogItem], groups_by_id: dict[str, Any]) -> list[HostedGroupItem]:
    used_group_ids = {item.group_id for item in items if item.group_id}
    return [
        HostedGroupItem(id=group.id, name=group.name, description=group.description or "", sort_order=group.sort_order)
        for group_id, group in groups_by_id.items()
        if group_id in used_group_ids
    ]


def _catalog_hash(groups: list[HostedGroupItem], items: list[HostedCatalogItem]) -> str:
    payload = {
        "groups": [group.model_dump(mode="json") for group in groups],
        "items": [item.model_dump(mode="json") for item in items],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _item_ids(catalog: PairedServerCatalogResponse) -> set[str]:
    return {item.item_id for item in catalog.items}


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


def _strip_skill_lines_and_truncate(text: str) -> str:
    kept_lines = [line for line in text.splitlines() if "skill://" not in line]
    return "\n".join(kept_lines).strip()[:DESCRIPTION_MAX_CHARS]


def _describe(base: str, extra: str) -> str:
    return _strip_skill_lines_and_truncate(f"{base} This resource contains: {extra}" if extra else base)


def _supersede_grant_stream(grant_id: str) -> asyncio.Event:
    previous = _active_grant_streams.get(grant_id)
    if previous is not None:
        previous.set()
    current = asyncio.Event()
    _active_grant_streams[grant_id] = current
    return current


def _on_tools_changed() -> None:
    for wakeup in list(_stream_wakeups):
        wakeup.set()


def _is_expired(principal: PairedPrincipal) -> bool:
    expires_at = principal.exp if principal.exp.tzinfo else principal.exp.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) >= expires_at


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
