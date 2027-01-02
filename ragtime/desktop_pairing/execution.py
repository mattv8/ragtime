"""Execute paired requests against live MCP permissions and capabilities."""

import asyncio
from types import SimpleNamespace

import jsonschema
from fastapi import HTTPException
from pydantic import ValidationError

from ragtime.content_protection.external import authorize_external_content, external_protection_context, public_error_detail
from ragtime.content_protection.models import ContentProtectionError
from ragtime.core.database import get_db
from ragtime.core.tool_access import resolve_index_access, resolve_tool_access, tool_type_supports_write
from ragtime.desktop_pairing.auth import PairedPrincipal
from ragtime.desktop_pairing.models import (
    DocumentIndexSearchArgs,
    HostedSkillReadRequest,
    HostedSkillReadResponse,
    HostedToolCallRequest,
    HostedToolCallResponse,
)
from ragtime.indexer.tool_health import tool_health_monitor
from ragtime.mcp.tools import MCPToolAdapter, get_tool_configs
from ragtime.rag.components import _search_grant
from ragtime.solidworks.linking import links_of


def _route_allows_tool(principal: PairedPrincipal, tool_id: str) -> bool:
    route = principal.route_filter
    return route is None or tool_id in route.tool_config_ids


async def _tool_access(principal: PairedPrincipal, tool_id: str) -> str:
    if not _route_allows_tool(principal, tool_id):
        return "deny"
    access = await resolve_tool_access(subject=principal.access_subject, surface="mcp", tool_config_ids=[tool_id])
    return access.get(tool_id, "deny")


def _protection_principal(principal: PairedPrincipal) -> SimpleNamespace:
    return SimpleNamespace(user_id=principal.user_id, is_admin=principal.is_admin)


async def execute_paired_tool(principal: PairedPrincipal, req: HostedToolCallRequest) -> HostedToolCallResponse:
    cp_principal = _protection_principal(principal)
    try:
        if req.kind == "document_index":
            db = await get_db()
            idx = await db.indexmetadata.find_unique(where={"id": req.item_id})
            if not idx or not getattr(idx, "enabled", True):
                raise HTTPException(status_code=404, detail="Hosted index not found")
            route = principal.route_filter
            if route is not None:
                if not route.include_knowledge_search or (route.selected_document_indexes is not None and idx.name not in route.selected_document_indexes):
                    raise HTTPException(status_code=403, detail="Access denied")
            index_name = idx.name
            index_levels = await resolve_index_access(subject=principal.access_subject, surface="mcp", index_names=[index_name])
            if index_levels.get(index_name, "deny") == "deny":
                raise HTTPException(status_code=403, detail="Access denied")
            adapter = MCPToolAdapter()
            tool_def = await adapter._create_knowledge_search_tool(selected_indexes=[idx.name])
            if tool_def is None:
                raise HTTPException(status_code=409, detail="Hosted index is not loaded")
            try:
                parsed_args = DocumentIndexSearchArgs.model_validate(req.arguments)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail="Invalid search arguments") from exc
            arguments = {"query": parsed_args.query, "index_name": idx.name, "k": parsed_args.k}
        else:
            configs = await get_tool_configs()
            cfg = next((c for c in configs if str(c.get("id")) == req.item_id and c.get("enabled", True)), None)
            if cfg is None:
                raise HTTPException(status_code=404, detail="Hosted tool not found")
            route = principal.route_filter
            if route is not None and (
                req.item_id not in route.tool_config_ids
                or (
                    cfg.get("tool_type") == "filesystem_indexer"
                    and route.selected_filesystem_indexes is not None
                    and req.item_id not in route.selected_filesystem_indexes
                )
                or (req.kind == "companion_schema" and route.selected_schema_indexes is not None and req.item_id not in route.selected_schema_indexes)
            ):
                raise HTTPException(status_code=403, detail="Access denied")
            tool_level = await _tool_access(principal, req.item_id)
            if tool_level == "deny":
                raise HTTPException(status_code=403, detail="Access denied")
            if not tool_health_monitor.is_tool_healthy(req.item_id):
                raise HTTPException(status_code=409, detail="Hosted tool has no recent healthy heartbeat")
            effective_write = bool(
                req.kind == "tool_config"
                and req.allow_write
                and cfg.get("allow_write")
                and tool_type_supports_write(cfg.get("tool_type"))
                and tool_level == "read_write"
            )
            adapter = MCPToolAdapter()
            scoped_cfg = {**cfg, "allow_write": effective_write}
            if cfg.get("tool_type") == "solidworks":
                pdm_by_id = {
                    str(c["id"]): c
                    for c in configs
                    if c.get("id") and c.get("enabled", True) and c.get("tool_type") == "solidworks_pdm" and _route_allows_tool(principal, str(c["id"]))
                }
                candidate_pdm_ids = list(dict.fromkeys(link["pdm_tool_id"] for link in links_of(cfg) if link["pdm_tool_id"] in pdm_by_id))
                pdm_acl = await resolve_tool_access(
                    subject=principal.access_subject,
                    surface="mcp",
                    tool_config_ids=candidate_pdm_ids,
                )
                authorized_ids = [pid for pid in candidate_pdm_ids if pdm_acl.get(pid, "deny") != "deny"]
                scoped_cfg["_authorized_pdm_tool_ids"] = authorized_ids
                scoped_cfg["_writable_pdm_tool_ids"] = [
                    pid for pid in authorized_ids if effective_write and pdm_acl.get(pid) == "read_write" and bool(pdm_by_id[pid].get("allow_write"))
                ]
                scoped_cfg["connection_config"] = {
                    **(cfg.get("connection_config") or {}),
                    "pdm_links": [
                        {**link, "allow_write": link["allow_write"] and link["pdm_tool_id"] in scoped_cfg["_writable_pdm_tool_ids"]}
                        for link in links_of(cfg)
                        if link["pdm_tool_id"] in authorized_ids
                    ],
                }
                resolved_links = [
                    {
                        "id": pid,
                        "name": pdm_by_id[pid].get("name"),
                        "vault": (pdm_by_id[pid].get("connection_config") or {}).get("database"),
                        "description": pdm_by_id[pid].get("description"),
                        "skills": pdm_by_id[pid].get("skills") or [],
                    }
                    for pid in authorized_ids
                ]
                single = resolved_links[0] if len(resolved_links) == 1 else None
                scoped_cfg.update(pdm_links=resolved_links, pdm_link=single, pdm_link_name=single["name"] if single else None)
            if req.kind == "tool_config":
                tool_def = await adapter._create_tool_definition(scoped_cfg)
            elif req.kind == "companion_schema":
                tool_def = await adapter._create_schema_search_tool_definition(scoped_cfg)
            else:
                tool_def = await adapter._create_http_api_catalog_search_tool_definition(scoped_cfg)
            if tool_def is None:
                raise HTTPException(status_code=404, detail="Requested tool capability is not enabled")
            try:
                jsonschema.validate(instance=req.arguments, schema=tool_def.input_schema)
            except jsonschema.ValidationError as exc:
                raise HTTPException(status_code=422, detail="Invalid tool arguments") from exc
            arguments = req.arguments

        await authorize_external_content(
            req.arguments,
            direction="inbound",
            principal=cp_principal,
            surface="mcp",
            mcp_route="default",
            tool_id=req.item_id,
            operation=req.kind,
        )

        async def grant_check(tool_id: str) -> bool:
            return await _tool_access(principal, tool_id) != "deny"

        token = _search_grant.set(grant_check)
        try:
            with external_protection_context(cp_principal, surface="mcp", mcp_route="default", tool_id=req.item_id):
                result = await asyncio.wait_for(tool_def.execute_fn(**arguments), timeout=await adapter.get_http_call_timeout_limit())
        finally:
            _search_grant.reset(token)
        if req.kind == "document_index":
            current_idx = await db.indexmetadata.find_unique(where={"id": req.item_id})
            if not current_idx or not getattr(current_idx, "enabled", True) or current_idx.name != index_name:
                raise HTTPException(status_code=403, detail="Access denied")
            current_levels = await resolve_index_access(subject=principal.access_subject, surface="mcp", index_names=[current_idx.name])
            if current_levels.get(current_idx.name, "deny") == "deny":
                raise HTTPException(status_code=403, detail="Access denied")
        result_text = str(result)
        await authorize_external_content(
            result_text,
            direction="outbound",
            principal=cp_principal,
            surface="mcp",
            mcp_route="default",
            tool_id=req.item_id,
            operation=req.kind,
            execution_completed=True,
        )
        return HostedToolCallResponse(call_id=req.call_id, content=result_text)
    except ContentProtectionError as exc:
        raise HTTPException(status_code=403, detail=public_error_detail(exc)) from exc


async def read_paired_skill(principal: PairedPrincipal, req: HostedSkillReadRequest) -> HostedSkillReadResponse:
    configs = await get_tool_configs()
    cfg = next((c for c in configs if str(c.get("id")) == req.tool_id and c.get("enabled", True)), None)
    if cfg is None:
        raise HTTPException(status_code=404, detail="Hosted tool not found")
    if await _tool_access(principal, req.tool_id) == "deny":
        raise HTTPException(status_code=403, detail="Access denied")
    skills = list(cfg.get("skills") or [])
    if cfg.get("tool_type") == "solidworks":
        for link in links_of(cfg):
            tool_id = link["pdm_tool_id"]
            linked = next((c for c in configs if str(c.get("id")) == tool_id and c.get("enabled", True)), None)
            if linked is not None and await _tool_access(principal, tool_id) != "deny":
                skills.extend(linked.get("skills") or [])
    skill = next((s for s in skills if str(s.get("id")) == req.skill_id or s.get("name") == req.skill_id), None)
    if skill is None:
        raise HTTPException(status_code=404, detail="Skill not found")
    skill_id = str(skill.get("id") or skill["name"])
    try:
        await authorize_external_content(
            skill["content"],
            direction="outbound",
            principal=_protection_principal(principal),
            surface="mcp",
            mcp_route="default",
            tool_id=req.tool_id,
            resource_id=skill_id,
            operation="read_skill",
        )
    except ContentProtectionError as exc:
        raise HTTPException(status_code=403, detail=public_error_detail(exc)) from exc
    return HostedSkillReadResponse(tool_id=req.tool_id, skill_id=skill_id, name=skill["name"], content=skill["content"])
