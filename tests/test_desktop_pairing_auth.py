from datetime import datetime, timezone
from enum import Enum
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from starlette.requests import Request

from ragtime.desktop_pairing import auth
from ragtime.desktop_pairing.models import HostedSkillReadRequest, HostedToolCallRequest

strict_group_match = auth._strict_user_matches_group


@pytest.fixture
def anyio_backend():
    return "asyncio"


def request(authorization=None):
    headers = [(b"host", b"example.com"), (b"cookie", b"ragtime_session=cookie")]
    if authorization is not None:
        headers.append((b"authorization", authorization.encode()))
    return Request({"type": "http", "scheme": "https", "headers": headers, "path": "/"})


@pytest.fixture
def dependencies(monkeypatch):
    user = SimpleNamespace(id="user-1", username="alice", displayName="Alice", role="user")
    token = SimpleNamespace(grant_id="grant-1", exp=datetime(2030, 1, 1, tzinfo=timezone.utc))
    validator = AsyncMock(return_value=(token, user))
    settings = {"mcp_enabled": True, "aggregate_search": True}
    rows = AsyncMock(return_value=[])
    monkeypatch.setattr(auth, "validate_mcp_token_and_fetch_user", validator)
    monkeypatch.setattr(auth, "get_app_settings", AsyncMock(return_value=settings))
    monkeypatch.setattr(auth, "get_db", AsyncMock(return_value=SimpleNamespace(mcpdefaultroutefilter=SimpleNamespace(find_many=rows))))
    monkeypatch.setattr(auth, "_strict_user_matches_group", AsyncMock(return_value=False))
    return SimpleNamespace(user=user, token=token, validator=validator, settings=settings, rows=rows)


@pytest.mark.anyio
@pytest.mark.parametrize("header", [None, "", "Basic abc", "Bearer", "Bearer ", "Bearer a b", "Bearer\tabc"])
async def test_rejects_missing_or_malformed_bearer(header, dependencies):
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request(header))
    assert (exc.value.status_code, exc.value.detail) == (401, "Bearer token required")
    dependencies.validator.assert_not_awaited()


@pytest.mark.anyio
async def test_valid_principal_uses_canonical_origin_and_grant(dependencies):
    principal = await auth.authenticate_paired_desktop(request("Bearer token"))
    dependencies.validator.assert_awaited_once_with("token", resource="https://example.com/mcp", issuer="https://example.com")
    assert (principal.user_id, principal.username, principal.display_name, principal.grant_id) == ("user-1", "alice", "Alice", "grant-1")
    assert principal.exp == dependencies.token.exp
    assert principal.access_subject.user_id == "user-1"
    assert principal.route_filter is None
    dependencies.rows.assert_awaited_once_with(where={"enabled": True}, include={"toolSelections": True}, order={"priority": "asc"})


@pytest.mark.anyio
async def test_invalid_token_rejected(dependencies):
    dependencies.validator.return_value = (None, None)
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer invalid"))
    assert (exc.value.status_code, exc.value.detail) == (401, "Invalid or expired pairing token")


@pytest.mark.anyio
@pytest.mark.parametrize("key,value", [("mcp_enabled", False), ("mcp_default_route_auth_method", "password"), ("mcp_enabled", 1)])
async def test_disabled_admission_rejected(key, value, dependencies):
    dependencies.settings[key] = value
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer token"))
    assert exc.value.status_code == 403
    assert cast(dict[str, str], exc.value.detail)["code"] == "pairing_admission_denied"


@pytest.mark.anyio
async def test_oauth_enum_and_admin_group_bypass(dependencies):
    class Method(Enum):
        OAUTH = "oauth2"

    dependencies.settings.update(mcp_default_route_auth_method=Method.OAUTH, mcp_default_route_allowed_group="group")
    dependencies.user.role = "admin"
    principal = await auth.authenticate_paired_desktop(request("Bearer token"))
    assert principal.is_admin and principal.access_subject.is_admin
    auth._strict_user_matches_group.assert_not_awaited()


@pytest.mark.anyio
async def test_allowed_group_requires_membership(dependencies):
    dependencies.settings["mcp_default_route_allowed_group"] = " group "
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer token"))
    assert exc.value.status_code == 403
    assert cast(dict[str, str], exc.value.detail)["code"] == "pairing_admission_denied"
    auth._strict_user_matches_group.assert_awaited_once_with(dependencies.user, "group")


def filter_row(group, documents=()):
    return SimpleNamespace(
        ldapGroupDn=group,
        toolSelections=[SimpleNamespace(toolConfigId="tool-1")],
        includeKnowledgeSearch=True,
        includeGitHistory=False,
        selectedDocumentIndexes=list(documents),
        selectedFilesystemIndexes=["fs"],
        selectedSchemaIndexes=[],
    )


@pytest.mark.anyio
@pytest.mark.parametrize("aggregate,documents,expected", [(True, (), None), (False, (), frozenset()), (True, ("doc",), frozenset({"doc"}))])
async def test_first_matching_filter_preserves_mcp_selection_semantics(dependencies, aggregate, documents, expected):
    dependencies.settings["aggregate_search"] = aggregate
    dependencies.rows.return_value = [filter_row("no"), filter_row("yes", documents), filter_row("later")]
    auth._strict_user_matches_group.side_effect = [False, True]
    principal = await auth.authenticate_paired_desktop(request("Bearer token"))
    route = principal.route_filter
    assert route is not None
    assert route.tool_config_ids == frozenset({"tool-1"})
    assert route.include_knowledge_search and not route.include_git_history
    assert route.selected_document_indexes == expected
    assert route.selected_filesystem_indexes == frozenset({"fs"})
    assert route.selected_schema_indexes == frozenset()
    assert auth._strict_user_matches_group.await_count == 2


@pytest.mark.anyio
async def test_database_filter_failure_is_unavailable(dependencies):
    dependencies.rows.side_effect = RuntimeError("private database detail")
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer token"))
    assert exc.value.status_code == 503
    assert cast(dict[str, str], exc.value.detail)["code"] == "policy_unavailable"


@pytest.mark.anyio
async def test_filter_membership_query_failure_is_unavailable(dependencies):
    dependencies.rows.return_value = [filter_row("group")]
    auth._strict_user_matches_group.side_effect = RuntimeError("private database detail")
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer token"))
    assert exc.value.status_code == 503
    assert cast(dict[str, str], exc.value.detail)["code"] == "policy_unavailable"


@pytest.mark.anyio
async def test_disabled_knowledge_search_does_not_grant_all_documents(dependencies):
    row = filter_row("group")
    row.includeKnowledgeSearch = False
    dependencies.rows.return_value = [row]
    auth._strict_user_matches_group.return_value = True
    principal = await auth.authenticate_paired_desktop(request("Bearer token"))
    assert principal.route_filter is not None
    assert principal.route_filter.selected_document_indexes == frozenset()


@pytest.mark.parametrize(
    "model,values",
    [
        (HostedToolCallRequest, {"call_id": "1", "kind": "tool_config", "item_id": "id", "arguments": {}, "unknown": 1}),
        (HostedSkillReadRequest, {"tool_id": "id", "skill_id": "skill", "unknown": 1}),
    ],
)
def test_request_models_forbid_extra_fields(model, values):
    with pytest.raises(ValidationError):
        model(**values)


@pytest.mark.anyio
async def test_ldap_outage_during_filter_is_unavailable(dependencies, monkeypatch):
    dependencies.user.authProvider = "ldap"
    dependencies.user.ldapDn = "cn=alice"
    dependencies.rows.return_value = [filter_row("cn=group")]
    db = SimpleNamespace(
        mcpdefaultroutefilter=SimpleNamespace(find_many=dependencies.rows),
        authgroup=SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )
    monkeypatch.setattr(auth, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(auth, "_strict_user_matches_group", strict_group_match)
    monkeypatch.setattr(auth, "ldap_user_is_member_of_group_strict", AsyncMock(side_effect=RuntimeError("LDAP offline")))
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer token"))
    assert exc.value.status_code == 503
    assert cast(dict[str, str], exc.value.detail)["code"] == "policy_unavailable"


@pytest.mark.anyio
async def test_allowed_group_outage_is_unavailable(dependencies):
    dependencies.settings["mcp_default_route_allowed_group"] = "group"
    auth._strict_user_matches_group.side_effect = RuntimeError("LDAP offline")
    with pytest.raises(HTTPException) as exc:
        await auth.authenticate_paired_desktop(request("Bearer token"))
    assert exc.value.status_code == 503
    assert cast(dict[str, str], exc.value.detail)["code"] == "policy_unavailable"
