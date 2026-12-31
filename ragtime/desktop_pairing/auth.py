"""Bearer authentication and default MCP route admission for desktop pairing."""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from fastapi import HTTPException, Request

from ragtime.core.app_settings import get_app_settings
from ragtime.core.auth import (
    _expires_at_is_active,
    _provider_value,
    canonical_oauth_origin,
    ldap_user_is_member_of_group_strict,
)
from ragtime.core.database import get_db
from ragtime.core.tool_access import AccessSubject
from ragtime.mcp.user_oauth import validate_mcp_token_and_fetch_user


@dataclass(frozen=True)
class DefaultRouteFilterConstraint:
    tool_config_ids: frozenset[str]
    include_knowledge_search: bool
    include_git_history: bool
    selected_document_indexes: frozenset[str] | None
    selected_filesystem_indexes: frozenset[str] | None
    selected_schema_indexes: frozenset[str] | None


@dataclass(frozen=True)
class PairedPrincipal:
    user: Any
    user_id: str
    username: str
    display_name: str | None
    is_admin: bool
    grant_id: str
    exp: datetime
    server_origin: str
    access_subject: AccessSubject
    route_filter: DefaultRouteFilterConstraint | None


async def _strict_user_matches_group(user: Any, group_identifier: str) -> bool:
    normalized_identifier = str(group_identifier or "").strip()
    if not normalized_identifier:
        return True
    if _provider_value(user.authProvider) == "local" and user.role == "admin":
        return True
    cached_groups = getattr(user, "cachedGroups", None)
    if isinstance(cached_groups, list) and _expires_at_is_active(getattr(user, "sourceExpiresAt", None)):
        if normalized_identifier.lower() in {str(group).lower() for group in cached_groups}:
            return True
    db = await get_db()
    groups = await db.authgroup.find_many(
        where={
            "OR": [
                {"key": normalized_identifier},
                {"sourceDn": normalized_identifier},
                {"sourceId": normalized_identifier},
            ]
        }
    )
    for group in groups:
        membership = await db.authgroupmembership.find_unique(where={"userId_groupId": {"userId": user.id, "groupId": group.id}})
        if membership and _expires_at_is_active(getattr(membership, "expiresAt", None)):
            return True
    if getattr(user, "ldapDn", None):
        return await ldap_user_is_member_of_group_strict(user.ldapDn, normalized_identifier)
    return False


def _policy_unavailable() -> HTTPException:
    return HTTPException(status_code=503, detail={"code": "policy_unavailable", "message": "Could not verify route access policy"})


async def resolve_default_route_filter(user: Any) -> DefaultRouteFilterConstraint | None:
    try:
        db = await get_db()
        rows = await db.mcpdefaultroutefilter.find_many(where={"enabled": True}, include={"toolSelections": True}, order={"priority": "asc"})
        for row in rows:
            if await _strict_user_matches_group(user, row.ldapGroupDn):
                settings = await get_app_settings()
                documents = frozenset(row.selectedDocumentIndexes or [])
                combined = settings.get("aggregate_search", True) and row.includeKnowledgeSearch
                return DefaultRouteFilterConstraint(
                    tool_config_ids=frozenset(selection.toolConfigId for selection in row.toolSelections or []),
                    include_knowledge_search=row.includeKnowledgeSearch,
                    include_git_history=row.includeGitHistory,
                    selected_document_indexes=None if combined and not documents else documents,
                    selected_filesystem_indexes=frozenset(row.selectedFilesystemIndexes or []),
                    selected_schema_indexes=frozenset(row.selectedSchemaIndexes or []),
                )
        return None
    except Exception as exc:
        raise _policy_unavailable() from exc


async def authenticate_paired_desktop(request: Request) -> PairedPrincipal:
    match = re.fullmatch(r"(?i:Bearer) ([^\s]+)", request.headers.get("authorization", ""))
    if not match:
        raise HTTPException(status_code=401, detail="Bearer token required")
    origin = canonical_oauth_origin(request)
    token_data, user = await validate_mcp_token_and_fetch_user(match.group(1), resource=f"{origin}/mcp", issuer=origin)
    if not token_data or not user:
        raise HTTPException(status_code=401, detail="Invalid or expired pairing token")

    settings = await get_app_settings()
    method = settings.get("mcp_default_route_auth_method", "oauth2")
    if settings.get("mcp_enabled") is not True or settings.get("mcp_default_route_auth") is not True or str(getattr(method, "value", method)) != "oauth2":
        raise HTTPException(status_code=403, detail={"code": "pairing_admission_denied", "message": "Interactive MCP pairing is disabled on this server"})
    is_admin = user.role == "admin"
    allowed_group = str(settings.get("mcp_default_route_allowed_group") or "").strip()
    if allowed_group and not is_admin:
        try:
            matches_group = await _strict_user_matches_group(user, allowed_group)
        except Exception as exc:
            raise _policy_unavailable() from exc
        if not matches_group:
            raise HTTPException(
                status_code=403, detail={"code": "pairing_admission_denied", "message": "General server tools are not enabled for this account"}
            )
    route_filter = await resolve_default_route_filter(user)
    user_id = str(user.id)
    return PairedPrincipal(
        user=user,
        user_id=user_id,
        username=user.username,
        display_name=getattr(user, "displayName", None),
        is_admin=is_admin,
        grant_id=str(getattr(token_data, "grant_id", "")),
        exp=token_data.exp,
        server_origin=origin,
        access_subject=AccessSubject.authenticated_user(user_id, is_admin),
        route_filter=route_filter,
    )
