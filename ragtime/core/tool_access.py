from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence, cast

from ragtime.core.auth import refresh_ldap_user_groups_if_expired
from ragtime.core.database import get_db as _get_db
from ragtime.core.profiles import desktop_launch

DESKTOP_ALLOWED_TOOL_TYPES: frozenset[str] = frozenset({"postgres", "mysql", "mssql", "http_api", "ssh_shell", "windows_shell", "odoo_shell"})
_REDIRECT_OAUTH_FLOWS = frozenset({"authorization_code", "authorization_code_pkce"})
_SERVER_ONLY_FIELDS = ("container", "docker_network", "docker_ssh_enabled", "pairing_id", "schema_index_enabled", "allow_userspace_mount")


def validate_desktop_tool_config(tool_type: str | Any, connection_config: Mapping[str, Any] | None) -> None:
    normalized_type = str(getattr(tool_type, "value", tool_type) or "").strip()
    if normalized_type not in DESKTOP_ALLOWED_TOOL_TYPES:
        raise ValueError("Tool type is unavailable on Desktop")
    if connection_config is not None and not isinstance(connection_config, Mapping):
        raise ValueError("Invalid connection configuration")
    cfg = dict(connection_config or {})
    if any(cfg.get(field) for field in _SERVER_ONLY_FIELDS):
        raise ValueError("Server-only configuration is unavailable on Desktop")
    if normalized_type == "odoo_shell" and cfg.get("mode") != "ssh":
        raise ValueError("Only SSH mode is available for Odoo on Desktop")
    auth_mode = cfg.get("auth_mode")
    if auth_mode is not None and not isinstance(auth_mode, str):
        raise ValueError("Invalid auth mode")
    if normalized_type == "http_api" and auth_mode == "oauth2":
        oauth_flow = cfg.get("oauth_flow")
        if oauth_flow is not None and not isinstance(oauth_flow, str):
            raise ValueError("Invalid OAuth flow")
        if oauth_flow in _REDIRECT_OAUTH_FLOWS:
            raise ValueError("Browser redirect OAuth flow is unavailable on Desktop")


ToolSurface = Literal["chat", "workspace", "mcp"]
ToolAccessLevel = Literal["deny", "read", "read_write"]
IndexAccessLevel = Literal["deny", "read"]
AccessSummaryMode = Literal["admins_only", "everyone", "custom"]
AccessSubjectKind = Literal["user", "shared_credential", "service"]
READ_ONLY_TOOL_TYPES: frozenset[str] = frozenset({"filesystem_indexer"})


@dataclass(frozen=True)
class AccessSubject:
    kind: AccessSubjectKind
    user_id: str | None = None
    is_admin: bool = False

    @classmethod
    def authenticated_user(cls, user_id: str, is_admin: bool = False) -> AccessSubject:
        return cls("user", user_id, is_admin)

    @classmethod
    def shared_credential(cls) -> AccessSubject:
        return cls("shared_credential")

    @classmethod
    def service_baseline(cls) -> AccessSubject:
        return cls("service")


@dataclass(frozen=True)
class MatchedAccessRule:
    principal_kind: Literal["user", "group"]
    principal_id: str
    display_name: str
    provider: str | None
    level: ToolAccessLevel


@dataclass(frozen=True)
class SurfaceAccessEvaluation:
    effective_level: ToolAccessLevel | Literal["not_applicable"]
    source: Literal["admin", "shared_credential_default", "service_baseline", "not_applicable", "explicit_deny", "explicit_grant", "default"]
    default_level: ToolAccessLevel
    winning_rules: tuple[MatchedAccessRule, ...]
    overridden_rules: tuple[MatchedAccessRule, ...]


def tool_type_supports_write(tool_type: str | Any) -> bool:
    return str(getattr(tool_type, "value", tool_type)) not in READ_ONLY_TOOL_TYPES


def summarize_access_policy(
    *, default_chat_access: str | None, default_workspace_access: str | None, default_mcp_access: str | None, has_explicit_rules: bool
) -> AccessSummaryMode:
    levels = [normalize_default_access_level(level, allow_write=True) for level in (default_chat_access, default_workspace_access, default_mcp_access)]
    if not has_explicit_rules and all(level == "deny" for level in levels):
        return "admins_only"
    if not has_explicit_rules and all(level != "deny" for level in levels):
        return "everyone"
    return "custom"


def evaluate_surface_access(
    *, surface: ToolSurface, default_level: ToolAccessLevel, supports_write: bool, subject: AccessSubject, matching_rules: Sequence[MatchedAccessRule]
) -> SurfaceAccessEvaluation:
    default = normalize_default_access_level(default_level, allow_write=supports_write)
    if subject.kind == "shared_credential":
        if surface != "mcp":
            return SurfaceAccessEvaluation("not_applicable", "not_applicable", default, (), ())
        return SurfaceAccessEvaluation(default, "shared_credential_default", default, (), ())
    if subject.is_admin or desktop_launch() is not None:
        return SurfaceAccessEvaluation("read_write" if supports_write else "read", "admin", default, (), ())
    if subject.kind == "service":
        return SurfaceAccessEvaluation("read_write" if supports_write else "read", "service_baseline", default, (), ())
    denies = tuple(rule for rule in matching_rules if rule.level == "deny")
    if denies:
        return SurfaceAccessEvaluation("deny", "explicit_deny", default, denies, tuple(rule for rule in matching_rules if rule.level != "deny"))
    if matching_rules:
        highest = max(_GRANT_PRIORITY[rule.level] for rule in matching_rules)
        winning = tuple(rule for rule in matching_rules if _GRANT_PRIORITY[rule.level] == highest)
        overridden = tuple(rule for rule in matching_rules if _GRANT_PRIORITY[rule.level] < highest)
        return SurfaceAccessEvaluation(
            normalize_default_access_level(winning[0].level, allow_write=supports_write), "explicit_grant", default, winning, overridden
        )
    return SurfaceAccessEvaluation(default, "default", default, (), ())


_POLICY_COLUMN_BY_SURFACE = {
    "chat": '"default_chat_access"',
    "workspace": '"default_workspace_access"',
    "mcp": '"default_mcp_access"',
}
_ACCESS_COLUMN_BY_SURFACE = {
    "chat": '"chat_access"',
    "workspace": '"workspace_access"',
    "mcp": '"mcp_access"',
}
_GRANT_PRIORITY: dict[ToolAccessLevel, int] = {
    "deny": 0,
    "read": 1,
    "read_write": 2,
}


def normalize_default_access_level(level: str | None, *, allow_write: bool) -> ToolAccessLevel:
    normalized: ToolAccessLevel = cast(ToolAccessLevel, level) if level in _GRANT_PRIORITY else "deny"
    if not allow_write and normalized == "read_write":
        return "read"
    return normalized


def _unique_tool_ids(tool_config_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(tool_id for tool_id in tool_config_ids if tool_id))


async def get_db() -> Any:
    return await _get_db()


async def resolve_tool_access(
    *,
    user_id: str | None = None,
    is_admin: bool = False,
    subject: AccessSubject | None = None,
    surface: ToolSurface,
    tool_config_ids: Sequence[str],
) -> dict[str, ToolAccessLevel]:
    """Batched. Returns level for every requested id ('deny' when no policy)."""
    unique_tool_ids = _unique_tool_ids(tool_config_ids)
    if not unique_tool_ids:
        return {}
    return await _resolve_access(unique_tool_ids, subject or _legacy_subject(user_id, is_admin), surface, is_index=False)


async def filter_tool_ids_by_access(
    *,
    user_id: str | None = None,
    is_admin: bool = False,
    subject: AccessSubject | None = None,
    surface: ToolSurface,
    tool_config_ids: Sequence[str],
) -> list[str]:
    """Order-preserving ids with level != deny."""
    resolved = await resolve_tool_access(
        user_id=user_id,
        is_admin=is_admin,
        subject=subject,
        surface=surface,
        tool_config_ids=tool_config_ids,
    )
    return [tool_id for tool_id in tool_config_ids if resolved.get(tool_id, "deny") != "deny"]


async def ensure_tool_access_policy(tool_config_id: str) -> None:
    """Idempotent deny/deny policy creation (create/import/duplicate paths)."""
    db = await get_db()
    await db.toolaccesspolicy.upsert(
        where={"toolConfigId": tool_config_id},
        data=cast(
            Any,
            {
                "create": {
                    "toolConfig": {"connect": {"id": tool_config_id}},
                    "defaultChatAccess": "deny",
                    "defaultWorkspaceAccess": "deny",
                    "defaultMcpAccess": "deny",
                },
                "update": {},
            },
        ),
    )


def _legacy_subject(user_id: str | None, is_admin: bool) -> AccessSubject:
    return AccessSubject.authenticated_user(user_id or ("__admin__" if is_admin else ""), is_admin)


def _grant_union_sql(user_table: str, group_table: str, access_column: str) -> str:
    """Rules matching one user ($2): direct user rows plus unexpired group rows; expired group denies still apply."""
    return f'''SELECT access."policy_id", 'user'::text AS rule_kind, access.{access_column}::text AS access_level
        FROM "{user_table}" access
        WHERE access."user_id" = $2::text AND access.{access_column} IS NOT NULL
        UNION ALL
        SELECT access."policy_id", 'group'::text AS rule_kind, access.{access_column}::text AS access_level
        FROM "{group_table}" access
        JOIN "auth_group_memberships" membership ON membership."group_id" = access."auth_group_id"
        WHERE membership."user_id" = $2::text AND access.{access_column} IS NOT NULL
            AND (membership."expires_at" IS NULL OR membership."expires_at" > CURRENT_TIMESTAMP OR access.{access_column}::text = 'deny')'''


async def _resolve_access(names: list[str], subject: AccessSubject, surface: ToolSurface, *, is_index: bool) -> dict[str, ToolAccessLevel]:
    if not names:
        return {}
    if subject.kind == "user" and not subject.user_id and not subject.is_admin:
        return dict.fromkeys(names, "deny")
    if subject.kind == "shared_credential" and surface != "mcp":
        return dict.fromkeys(names, "deny")
    if subject.is_admin or subject.kind == "service" or desktop_launch() is not None:
        return dict.fromkeys(names, "read" if is_index else "read_write")
    db = await get_db()
    policy_column = _POLICY_COLUMN_BY_SURFACE[surface]
    access_column = _ACCESS_COLUMN_BY_SURFACE[surface]
    policy_table = "index_access_policies" if is_index else "tool_access_policies"
    user_table = "index_user_access" if is_index else "tool_user_access"
    group_table = "index_auth_group_access" if is_index else "tool_auth_group_access"
    resource_table = "index_metadata" if is_index else "tool_configs"
    policy_key = "index_metadata_id" if is_index else "tool_config_id"
    resource_key = "name" if is_index else "id"
    capability = (
        "FALSE AS allow_write, NULL::text AS tool_type" if is_index else 'resource."allow_write" AS allow_write, resource."tool_type"::text AS tool_type'
    )
    select = f'''SELECT resource."{resource_key}" AS resource_key, policy.{policy_column}::text AS default_access, {capability}'''
    from_clause = f'''FROM "{resource_table}" resource LEFT JOIN "{policy_table}" policy ON resource."id" = policy."{policy_key}"'''
    where_clause = f'''WHERE resource."{resource_key}" = ANY($1::text[])'''
    if subject.kind == "user" and not subject.is_admin and desktop_launch() is None:
        await refresh_ldap_user_groups_if_expired(cast(str, subject.user_id))
        rows = await db.query_raw(
            f"""{select}, grants.rule_kind, grants.access_level
                {from_clause}
                LEFT JOIN ({_grant_union_sql(user_table, group_table, access_column)}) grants ON grants."policy_id" = policy."id"
                {where_clause}""",
            names,
            subject.user_id,
        )
    else:
        rows = await db.query_raw(f"{select} {from_clause} {where_clause}", names)
    policy_by_name: dict[str, dict[str, Any]] = {}
    rules_by_name: dict[str, list[MatchedAccessRule]] = {}
    for row in rows:
        name = str(row["resource_key"])
        policy_by_name.setdefault(name, row)
        if row.get("rule_kind") in ("user", "group") and row.get("access_level") in _GRANT_PRIORITY:
            rule = MatchedAccessRule(cast(Literal["user", "group"], row["rule_kind"]), "", "", None, cast(ToolAccessLevel, row["access_level"]))
            rules_by_name.setdefault(name, []).append(rule)
    result: dict[str, ToolAccessLevel] = {}
    for name in names:
        policy = policy_by_name.get(name)
        if policy is None:
            result[name] = "deny"
            continue
        type_supports_write = not is_index and tool_type_supports_write(policy.get("tool_type"))
        default_allow_write = type_supports_write and bool(policy["allow_write"])
        rules = rules_by_name.get(name, [])
        evaluated = evaluate_surface_access(
            surface=surface,
            default_level=normalize_default_access_level(policy.get("default_access"), allow_write=default_allow_write),
            supports_write=type_supports_write,
            subject=subject,
            matching_rules=rules,
        )
        result[name] = "deny" if evaluated.effective_level == "not_applicable" else evaluated.effective_level
    return result


async def resolve_index_access(
    *, user_id: str | None = None, is_admin: bool = False, subject: AccessSubject | None = None, surface: ToolSurface, index_names: Sequence[str]
) -> dict[str, IndexAccessLevel]:
    result = await _resolve_access(_unique_tool_ids(index_names), subject or _legacy_subject(user_id, is_admin), surface, is_index=True)
    return cast(dict[str, IndexAccessLevel], result)


async def filter_index_names_by_access(
    *, user_id: str | None = None, is_admin: bool = False, subject: AccessSubject | None = None, surface: ToolSurface, index_names: Sequence[str]
) -> list[str]:
    result = await resolve_index_access(user_id=user_id, is_admin=is_admin, subject=subject, surface=surface, index_names=index_names)
    return [name for name in index_names if result.get(name, "deny") != "deny"]


async def ensure_index_access_policy(index_metadata_id: str, *, db: Any | None = None) -> None:
    active_db = db if db is not None else await get_db()
    await cast(Any, active_db).indexaccesspolicy.upsert(
        where={"indexMetadataId": index_metadata_id},
        data={
            "create": {
                "indexMetadata": {"connect": {"id": index_metadata_id}},
                "defaultChatAccess": "deny",
                "defaultWorkspaceAccess": "deny",
                "defaultMcpAccess": "deny",
            },
            "update": {},
        },
    )
