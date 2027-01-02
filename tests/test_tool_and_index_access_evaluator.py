import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from ragtime.core import auth, tool_access
from ragtime.indexer import models


@pytest.mark.parametrize("surface", ["chat", "workspace", "mcp"])
def test_deny_precedes_all_grants(surface: tool_access.ToolSurface) -> None:
    rules = [
        tool_access.MatchedAccessRule("user", "u", "User", None, "read_write"),
        tool_access.MatchedAccessRule("group", "g", "Group", "ldap", "deny"),
        tool_access.MatchedAccessRule("group", "h", "Other", "ldap", "deny"),
    ]
    result = tool_access.evaluate_surface_access(
        surface=surface, default_level="read", supports_write=True, subject=tool_access.AccessSubject.authenticated_user("u"), matching_rules=rules
    )
    assert result.effective_level == "deny"
    assert result.source == "explicit_deny"
    assert result.winning_rules == tuple(rules[1:])
    assert result.overridden_rules == (rules[0],)


def test_shared_credential_and_service_are_explicit() -> None:
    subject = tool_access.AccessSubject.shared_credential()
    kwargs: dict[str, Any] = dict(default_level="read_write", supports_write=False, subject=subject, matching_rules=[])
    assert tool_access.evaluate_surface_access(surface="chat", **kwargs).effective_level == "not_applicable"
    assert tool_access.evaluate_surface_access(surface="mcp", **kwargs).effective_level == "read"
    kwargs["subject"] = tool_access.AccessSubject.service_baseline()
    assert tool_access.evaluate_surface_access(surface="mcp", **kwargs).source == "service_baseline"


def test_grant_provenance_and_cap() -> None:
    low = tool_access.MatchedAccessRule("user", "u", "User", None, "read")
    high = tool_access.MatchedAccessRule("group", "g", "Group", None, "read_write")
    result = tool_access.evaluate_surface_access(
        surface="workspace",
        default_level="deny",
        supports_write=False,
        subject=tool_access.AccessSubject.authenticated_user("u"),
        matching_rules=[low, high],
    )
    assert result.effective_level == "read"
    assert result.source == "explicit_grant"
    assert result.winning_rules == (high,)
    assert result.overridden_rules == (low,)


def test_create_policies_default_to_deny(monkeypatch: pytest.MonkeyPatch) -> None:
    db = SimpleNamespace(toolaccesspolicy=SimpleNamespace(upsert=AsyncMock()), indexaccesspolicy=SimpleNamespace(upsert=AsyncMock()))
    monkeypatch.setattr(tool_access, "get_db", AsyncMock(return_value=db))
    asyncio.run(tool_access.ensure_tool_access_policy("tool"))
    asyncio.run(tool_access.ensure_index_access_policy("index", db=db))
    for repository in (db.toolaccesspolicy, db.indexaccesspolicy):
        assert repository.upsert.await_args is not None
        created = repository.upsert.await_args.kwargs["data"]["create"]
        assert [created[key] for key in ("defaultChatAccess", "defaultWorkspaceAccess", "defaultMcpAccess")] == ["deny"] * 3


def test_missing_identity_never_uses_shared_defaults() -> None:
    assert asyncio.run(tool_access.resolve_tool_access(surface="mcp", tool_config_ids=["x"])) == {"x": "deny"}
    assert asyncio.run(tool_access.resolve_index_access(surface="mcp", index_names=["x"])) == {"x": "deny"}


@pytest.mark.parametrize("baseline", ["admin", "service", "desktop"])
@pytest.mark.parametrize("is_index", [False, True])
def test_baseline_resolution_needs_no_database(monkeypatch: pytest.MonkeyPatch, baseline: str, is_index: bool) -> None:
    get_db = AsyncMock(side_effect=AssertionError("database should not be queried"))
    monkeypatch.setattr(tool_access, "get_db", get_db)
    monkeypatch.setattr(tool_access, "desktop_launch", lambda: object() if baseline == "desktop" else None)
    subject = (
        tool_access.AccessSubject.service_baseline()
        if baseline == "service"
        else tool_access.AccessSubject.authenticated_user("u", is_admin=baseline == "admin")
    )
    result: dict[str, Any]
    if is_index:
        result = asyncio.run(tool_access.resolve_index_access(subject=subject, surface="chat", index_names=["x"]))
    else:
        result = asyncio.run(tool_access.resolve_tool_access(subject=subject, surface="chat", tool_config_ids=["x"]))
    assert result == {"x": "read" if is_index else "read_write"}
    get_db.assert_not_awaited()


@pytest.mark.parametrize("principal", ["user", "group"])
@pytest.mark.parametrize("surface", ["chat", "workspace", "mcp"])
def test_explicit_write_grant_is_not_capped_by_tool_default(monkeypatch: pytest.MonkeyPatch, principal: str, surface: tool_access.ToolSurface) -> None:
    class Database:
        async def query_raw(self, sql: str, *args: object) -> list[dict]:
            policies = [
                {"resource_key": name, "default_access": "read_write", "allow_write": False, "tool_type": kind, "rule_kind": None, "access_level": None}
                for name, kind in (("default", "http_api"), ("granted", "http_api"), ("readonly", "filesystem_indexer"))
            ]
            grants = [{"resource_key": name, "rule_kind": principal, "access_level": "read_write"} for name in ("granted", "readonly")]
            return [*policies, *grants]

    monkeypatch.setattr(tool_access, "get_db", AsyncMock(return_value=Database()))
    monkeypatch.setattr(tool_access, "refresh_ldap_user_groups_if_expired", AsyncMock(return_value=False))
    monkeypatch.setattr(tool_access, "desktop_launch", lambda: None)
    result = asyncio.run(tool_access.resolve_tool_access(user_id="u", surface=surface, tool_config_ids=["default", "granted", "readonly"]))
    assert result == {"default": "read", "granted": "read_write", "readonly": "read"}


def test_summary_distinguishes_presets_and_rules() -> None:
    def summary(level: str, rules: bool = False) -> str:
        return tool_access.summarize_access_policy(
            default_chat_access=level, default_workspace_access=level, default_mcp_access=level, has_explicit_rules=rules
        )

    assert summary("deny") == "admins_only"
    assert summary("read") == "everyone"
    assert summary("read", True) == "custom"


@pytest.mark.parametrize("surface", ["chat", "workspace", "mcp"])
@pytest.mark.parametrize("is_index", [False, True])
def test_resolver_enforces_denies_and_caps_read_only(monkeypatch: pytest.MonkeyPatch, surface: tool_access.ToolSurface, is_index: bool) -> None:
    class Database:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def query_raw(self, sql: str, *args: object) -> list[dict]:
            self.queries.append(sql)

            def row(name: str, default_access: str, rule_kind: str | None = None, access_level: str | None = None) -> dict:
                return {
                    "resource_key": name,
                    "default_access": default_access,
                    "allow_write": True,
                    "tool_type": "filesystem_indexer",
                    "rule_kind": rule_kind,
                    "access_level": access_level,
                }

            return [
                row("one", "read_write"),
                row("two", "deny"),
                row("two", "deny", "user", "read_write"),
                row("two", "deny", "group", "deny"),
            ]

    db = Database()

    async def get_db() -> Database:
        return db

    async def refresh(user_id: str) -> bool:
        assert user_id == "u"
        return False

    monkeypatch.setattr(tool_access, "get_db", get_db)
    monkeypatch.setattr(tool_access, "refresh_ldap_user_groups_if_expired", refresh)
    monkeypatch.setattr(tool_access, "desktop_launch", lambda: None)
    resolver = cast(Any, tool_access.resolve_index_access if is_index else tool_access.resolve_tool_access)
    resources = {"index_names": ["one", "two", "missing"]} if is_index else {"tool_config_ids": ["one", "two", "missing"]}
    result = asyncio.run(resolver(user_id="u", surface=surface, **resources))
    assert result == {"one": "read", "two": "deny", "missing": "deny"}
    assert "expires_at" in db.queries[-1] and "::text = 'deny'" in db.queries[-1]


def test_shared_credential_skips_principal_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    class Database:
        async def query_raw(self, sql: str, *args: object) -> list[dict]:
            assert "default_access" in sql
            return [{"resource_key": "one", "default_access": "read", "allow_write": True, "tool_type": "http_api"}]

    async def get_db() -> Database:
        return Database()

    monkeypatch.setattr(tool_access, "get_db", get_db)
    result = asyncio.run(tool_access.resolve_tool_access(subject=tool_access.AccessSubject.shared_credential(), surface="mcp", tool_config_ids=["one"]))
    assert result == {"one": "read"}


def test_expired_ldap_membership_refreshes_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(timezone.utc)
    user = SimpleNamespace(authProvider="ldap", sourceExpiresAt=now + timedelta(hours=1), username="alice", ldapDn="cn=alice")
    db = SimpleNamespace(
        user=SimpleNamespace(find_unique=AsyncMock(return_value=user), update=AsyncMock()),
        authgroupmembership=SimpleNamespace(find_first=AsyncMock(return_value=object())),
    )
    monkeypatch.setattr(auth, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(auth, "get_ldap_config", AsyncMock(return_value=SimpleNamespace(serverUrl="ldap://host", bindDn="cn=bind")))
    monkeypatch.setattr(auth, "get_auth_provider_config", AsyncMock(return_value=SimpleNamespace(cache_ttl_minutes=240)))
    monkeypatch.setattr(auth, "search_ldap_user_profile", AsyncMock(return_value=SimpleNamespace(source_dn="cn=alice", groups=["cn=group"])))
    sync = AsyncMock()
    monkeypatch.setattr(auth, "_sync_user_auth_groups", sync)
    assert asyncio.run(auth.refresh_ldap_user_groups_if_expired("u")) is True
    assert sync.await_args is not None
    assert sync.await_args.kwargs["group_identifiers"] == ["cn=group"]
    db.user.update.assert_awaited_once()


def test_ldap_refresh_replaces_cached_groups_when_membership_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(timezone.utc)
    user = SimpleNamespace(
        id="u",
        authProvider="ldap",
        role="user",
        sourceExpiresAt=now - timedelta(seconds=1),
        username="alice",
        ldapDn="cn=alice",
        cachedGroups=["cn=removed"],
    )
    db = SimpleNamespace(
        user=SimpleNamespace(find_unique=AsyncMock(return_value=user), update=AsyncMock()),
        authgroupmembership=SimpleNamespace(find_first=AsyncMock(return_value=object())),
        authgroup=SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )
    monkeypatch.setattr(auth, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(auth, "get_ldap_config", AsyncMock(return_value=SimpleNamespace(serverUrl="ldap://host", bindDn="cn=bind")))
    monkeypatch.setattr(auth, "get_auth_provider_config", AsyncMock(return_value=SimpleNamespace(cache_ttl_minutes=240)))
    monkeypatch.setattr(auth, "search_ldap_user_profile", AsyncMock(return_value=SimpleNamespace(source_dn="cn=alice", groups=[])))
    monkeypatch.setattr(auth, "_sync_user_auth_groups", AsyncMock())
    monkeypatch.setattr(auth, "ldap_user_is_member_of_group", AsyncMock(return_value=False))
    assert asyncio.run(auth.refresh_ldap_user_groups_if_expired("u")) is True
    data = db.user.update.await_args.kwargs["data"]
    assert "cachedGroups" in data
    refreshed = SimpleNamespace(**(vars(user) | {"cachedGroups": data["cachedGroups"].data, "sourceExpiresAt": data["sourceExpiresAt"]}))
    assert asyncio.run(auth.user_matches_group_identifier(refreshed, "cn=removed")) is False


def test_user_resolution_reads_policy_and_grants_in_one_statement(monkeypatch: pytest.MonkeyPatch) -> None:
    class Database:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def query_raw(self, sql: str, *args: object) -> list[dict]:
            self.queries.append(sql)
            return [
                {
                    "resource_key": "one",
                    "default_access": "read",
                    "allow_write": True,
                    "tool_type": "http_api",
                    "rule_kind": "user",
                    "access_level": "deny",
                }
            ]

    db = Database()

    async def get_db() -> Database:
        return db

    monkeypatch.setattr(tool_access, "get_db", get_db)
    monkeypatch.setattr(tool_access, "refresh_ldap_user_groups_if_expired", AsyncMock(return_value=False))
    monkeypatch.setattr(tool_access, "desktop_launch", lambda: None)
    result = asyncio.run(tool_access.resolve_tool_access(user_id="u", surface="chat", tool_config_ids=["one"]))
    assert result == {"one": "deny"}
    assert len(db.queries) == 1


def test_ldap_refresh_fails_closed_on_lookup_error(monkeypatch: pytest.MonkeyPatch) -> None:
    user = SimpleNamespace(authProvider="ldap", sourceExpiresAt=datetime.now(timezone.utc) - timedelta(seconds=1), username="alice", ldapDn="cn=alice")
    db = SimpleNamespace(
        user=SimpleNamespace(find_unique=AsyncMock(return_value=user), update=AsyncMock()),
        authgroupmembership=SimpleNamespace(find_first=AsyncMock(return_value=None)),
    )
    monkeypatch.setattr(auth, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(auth, "get_ldap_config", AsyncMock(return_value=SimpleNamespace(serverUrl="ldap://host", bindDn="cn=bind")))
    monkeypatch.setattr(auth, "search_ldap_user_profile", AsyncMock(side_effect=RuntimeError("offline")))
    assert asyncio.run(auth.refresh_ldap_user_groups_if_expired("u")) is False
    db.user.update.assert_not_awaited()


def test_access_wire_models_preserve_legacy_tool_defaults() -> None:
    policy = models.ToolAccessPolicyResponse(tool_id="tool", default_chat_access="read", default_workspace_access="deny")
    assert policy.default_mcp_access == "deny"
    update = models.ToolAccessPolicyUpdateRequest(default_chat_access="read", default_workspace_access="deny")
    assert update.default_mcp_access is None
    assert models.ToolAccessEntryUpdate(principal_id="user", mcp_access="read").mcp_access == "read"


def test_index_access_wire_models_reject_write() -> None:
    with pytest.raises(ValidationError):
        models.IndexAccessEntryUpdate(principal_id="user", mcp_access=cast(Any, "read_write"))


def test_preview_request_validates_subject_identity() -> None:
    policy = cast(Any, {"default_chat_access": "deny", "default_workspace_access": "deny"})
    with pytest.raises(ValidationError):
        models.AccessPolicyPreviewRequest(subject_kind="user", policy=policy)
    with pytest.raises(ValidationError):
        models.AccessPolicyPreviewRequest(subject_kind="shared_credential", user_id="user", policy=policy)
    assert models.AccessPolicyPreviewRequest(subject_kind="shared_credential", policy=policy).user_id is None
