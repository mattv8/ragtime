import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest import mock

import ragtime.mcp.routes as routes
from ragtime.core.tool_access import AccessSubject
from ragtime.userspace.development_access import DevelopmentPrincipal


def _scope(path: str = "/mcp", headers: dict[str, str] | None = None, flags: dict | None = None) -> dict:
    raw_headers = [(key.lower().encode(), value.encode()) for key, value in (headers or {}).items()]
    scope: dict = {"type": "http", "method": "POST", "path": path, "headers": raw_headers}
    scope.update(flags or {})
    return scope


def test_development_principal_is_returned_unchanged():
    principal = DevelopmentPrincipal(user_id="user-1", is_admin=False, general_tools_allowed=True)

    result = routes._protection_principal(_scope(), principal)

    assert result is principal
    assert isinstance(result, DevelopmentPrincipal)


def test_oauth_user_binds_authenticated_subject_for_regular_user():
    scope = _scope(flags={"_mcp_oauth_user": SimpleNamespace(id=7, role="user"), "_mcp_general_tools_allowed": True})

    principal = routes._protection_principal(scope)

    assert principal is not None
    assert principal.user_id == "7"
    assert principal.is_admin is False
    assert principal.general_tools_allowed is True
    assert principal.acl_subject == AccessSubject.authenticated_user("7", False)


def test_oauth_user_binds_admin_subject_for_admin_role():
    scope = _scope(flags={"_mcp_oauth_user": SimpleNamespace(id=3, role="admin"), "_mcp_general_tools_allowed": True})

    principal = routes._protection_principal(scope)

    assert principal is not None
    assert principal.is_admin is True
    assert principal.acl_subject == AccessSubject.authenticated_user("3", True)


def test_dual_auth_password_fallback_keeps_oauth_identity_on_scope():
    user = SimpleNamespace(id="user-7", role="user")
    scope = _scope(path="/mcp/tools", headers={"Authorization": "Bearer token", "MCP-Password": "secret"})

    async def _oauth_rejected_by_group(target_scope: dict, allowed_group_dn: str | None) -> bool:
        target_scope["_mcp_oauth_user"] = user
        target_scope["_mcp_user_id"] = "user-7"
        target_scope["_mcp_oauth_group_mismatch"] = True
        return False

    with (
        mock.patch.object(routes, "_validate_oauth2_token", new=mock.AsyncMock(side_effect=_oauth_rejected_by_group)),
        mock.patch.object(routes, "_validate_route_password", new=mock.AsyncMock(return_value=True)),
    ):
        is_valid, method, detail = asyncio.run(routes._validate_oauth2_or_password_fallback(scope, allowed_group_dn="cn=group", encrypted_password="encrypted"))
    scope["_mcp_general_tools_allowed"] = True

    assert (is_valid, method, detail) == (True, "password", None)
    assert scope["_mcp_oauth_user"] is user
    assert scope["_mcp_user_id"] == "user-7"
    principal = routes._protection_principal(scope)
    assert principal is not None
    assert principal.acl_subject == AccessSubject.authenticated_user("user-7", False)


def test_shared_custom_route_binds_shared_credential_subject():
    scope = _scope(flags={"_mcp_general_tools_allowed": True})

    principal = routes._protection_principal(scope, custom_route=True)

    assert principal is not None
    assert principal.user_id is None
    assert principal.is_admin is False
    assert principal.general_tools_allowed is True
    assert principal.acl_subject == AccessSubject.shared_credential()


def test_default_route_without_user_stays_unbound_to_avoid_workspace_tools():
    scope = _scope(flags={"_mcp_general_tools_allowed": True})

    assert routes._protection_principal(scope) is None


def test_open_custom_route_grants_general_tools_and_binds_shared_subject():
    bound: list[Any] = []

    def _record_context(principal, route_id="default"):
        bound.append(principal)
        return nullcontext()

    serve = mock.AsyncMock()
    with (
        mock.patch.object(routes, "_check_mcp_enabled", new=mock.AsyncMock(return_value=True)),
        mock.patch.object(routes, "get_custom_route_server_cached", new=mock.AsyncMock(return_value=(object(), False, None, None, None, None))),
        mock.patch.object(routes, "_serve_http", new=serve),
        mock.patch.object(routes, "_log_mcp", new=mock.AsyncMock()),
        mock.patch.object(routes, "mcp_request_context", side_effect=_record_context),
    ):

        async def _send(message: Any) -> None:
            return None

        async def _receive() -> dict:
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = _scope(path="/mcp/tools")
        asyncio.run(routes.MCPCustomRouteEndpoint()(scope, _receive, _send))

    assert scope["_mcp_general_tools_allowed"] is True
    assert len(bound) == 1
    assert bound[0].general_tools_allowed is True
    assert bound[0].acl_subject == AccessSubject.shared_credential()
