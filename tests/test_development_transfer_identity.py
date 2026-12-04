import base64
import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

from starlette.requests import Request

from ragtime.core.oauth_grants import OAuthGrantData
from ragtime.mcp import routes, user_oauth
from ragtime.userspace import development_access
from ragtime.userspace import development_transfer_identity as identity
from ragtime.userspace.development_access import DevelopmentPrincipal


def _future() -> datetime:
    return datetime.now(timezone.utc) + timedelta(hours=1)


def _past() -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=1)


def _grant(
    *,
    audience: str = "https://ragtime.example/mcp",
    scope: str = "mcp",
    security_generation: int = 3,
    mfa_verified_at: datetime | None = None,
) -> OAuthGrantData:
    return OAuthGrantData(
        id="grant-1",
        user_id="user-1",
        client_id="client-1",
        audience=audience,
        scope=scope,
        expires_at=_future(),
        security_generation=security_generation,
        mfa_verified_at=mfa_verified_at,
        auth_methods=["password"],
        revoked_at=None,
    )


def _mcp_candidate_token() -> str:
    encoded = base64.urlsafe_b64encode(json.dumps({"token_use": "mcp_access"}).encode()).decode().rstrip("=")
    return f"header.{encoded}.signature"


def _bearer_scope(token: str) -> dict:
    return {"type": "http", "method": "POST", "path": "/mcp", "headers": [(b"authorization", f"Bearer {token}".encode())]}


def _credential(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "id": "credential-1",
        "workspaceId": "workspace-1",
        "userId": "user-1",
        "selector": "a" * 32,
        "revokedAt": None,
        "expiresAt": None,
        "scopes": ["read", "exec"],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _db(*, credential: object = None, user: object = None) -> SimpleNamespace:
    return SimpleNamespace(
        workspacedevelopmentcredential=SimpleNamespace(find_unique=mock.AsyncMock(return_value=credential)),
        user=SimpleNamespace(find_unique=mock.AsyncMock(return_value=user)),
    )


class DevelopmentTransferBindingReferenceTests(unittest.TestCase):
    def test_workspace_credential_principal_binds_to_its_live_selector(self) -> None:
        principal = DevelopmentPrincipal(
            user_id="user-1",
            is_admin=False,
            credential_id="credential-1",
            workspace_id="workspace-1",
            auth_source="workspace_credential",
            credential_selector="a" * 32,
        )

        self.assertEqual(identity.development_transfer_binding_reference(principal), ("workspace_credential", "a" * 32))

    def test_oauth_principal_binds_to_its_verified_grant(self) -> None:
        principal = DevelopmentPrincipal(user_id="user-1", is_admin=False, auth_source="user", oauth_grant_id="grant-1")

        self.assertEqual(identity.development_transfer_binding_reference(principal), ("oauth_grant", "grant-1"))

    def test_legacy_session_principal_cannot_bind_a_transfer(self) -> None:
        principal = DevelopmentPrincipal(user_id="user-1", is_admin=False, general_tools_allowed=True, auth_source="user")

        with self.assertRaises(identity.DevelopmentTransferIdentityError):
            identity.development_transfer_binding_reference(principal)

    def test_ambiguous_principal_is_rejected(self) -> None:
        principal = DevelopmentPrincipal(
            user_id="user-1",
            is_admin=False,
            auth_source="workspace_credential",
            credential_selector="a" * 32,
            oauth_grant_id="grant-1",
        )

        with self.assertRaises(identity.DevelopmentTransferIdentityError):
            identity.development_transfer_binding_reference(principal)

    def test_binding_reference_never_exposes_a_token_secret(self) -> None:
        principal = DevelopmentPrincipal(
            user_id="user-1",
            is_admin=False,
            auth_source="workspace_credential",
            credential_selector="a" * 32,
        )

        kind, ref = identity.development_transfer_binding_reference(principal)

        self.assertNotIn("rtdev_", ref)
        self.assertEqual(ref, "a" * 32)
        self.assertEqual(kind, "workspace_credential")


class ResolveWorkspaceCredentialTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_selector_resolves_current_user_role_and_scopes(self) -> None:
        db = _db(credential=_credential(), user=SimpleNamespace(id="user-1", role="admin"))
        with mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)):
            principal = await identity.resolve_transfer_principal("workspace_credential", "a" * 32)

        db.workspacedevelopmentcredential.find_unique.assert_awaited_once_with(where={"selector": "a" * 32})
        self.assertEqual(principal.user_id, "user-1")
        self.assertTrue(principal.is_admin)
        self.assertEqual(principal.workspace_id, "workspace-1")
        self.assertEqual(principal.scopes, frozenset({"read", "exec"}))
        self.assertEqual(principal.credential_selector, "a" * 32)
        self.assertEqual(principal.auth_source, "workspace_credential")
        self.assertFalse(principal.general_tools_allowed)

    async def test_rotated_or_unknown_selector_is_rejected(self) -> None:
        db = _db(credential=None)
        with mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)):
            with self.assertRaises(identity.DevelopmentTransferIdentityError):
                await identity.resolve_transfer_principal("workspace_credential", "a" * 32)

    async def test_revoked_expired_or_scopeless_credential_is_rejected(self) -> None:
        cases = [
            _credential(revokedAt=_past()),
            _credential(expiresAt=_past()),
            _credential(scopes=["unknown"]),
        ]
        for credential in cases:
            db = _db(credential=credential, user=SimpleNamespace(id="user-1", role="user"))
            with self.subTest(credential=credential):
                with mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)):
                    with self.assertRaises(identity.DevelopmentTransferIdentityError):
                        await identity.resolve_transfer_principal("workspace_credential", "a" * 32)

    async def test_missing_user_is_rejected(self) -> None:
        db = _db(credential=_credential(), user=None)
        with mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)):
            with self.assertRaises(identity.DevelopmentTransferIdentityError):
                await identity.resolve_transfer_principal("workspace_credential", "a" * 32)


class ResolveOAuthGrantTests(unittest.IsolatedAsyncioTestCase):
    async def test_active_grant_resolves_current_user_without_tool_escalation(self) -> None:
        db = _db(user=SimpleNamespace(id="user-1", role="admin", securityGeneration=3))
        with (
            mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)),
            mock.patch.object(identity, "get_active_grant", mock.AsyncMock(return_value=_grant())) as active,
            mock.patch.object(identity, "mfa_needed_for_user", mock.AsyncMock(return_value=False)),
        ):
            principal = await identity.resolve_transfer_principal("oauth_grant", "grant-1")

        active.assert_awaited_once_with("grant-1")
        self.assertEqual(principal.oauth_grant_id, "grant-1")
        self.assertEqual(principal.user_id, "user-1")
        self.assertTrue(principal.is_admin)
        self.assertIsNone(principal.workspace_id)
        self.assertIsNone(principal.credential_selector)
        self.assertFalse(principal.general_tools_allowed)

    async def test_missing_or_inactive_grant_is_rejected(self) -> None:
        with (
            mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=_db())),
            mock.patch.object(identity, "get_active_grant", mock.AsyncMock(return_value=None)),
        ):
            with self.assertRaises(identity.DevelopmentTransferIdentityError):
                await identity.resolve_transfer_principal("oauth_grant", "grant-1")

    async def test_stale_user_generation_is_rejected(self) -> None:
        db = _db(user=SimpleNamespace(id="user-1", role="user", securityGeneration=4))
        with (
            mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)),
            mock.patch.object(identity, "get_active_grant", mock.AsyncMock(return_value=_grant(security_generation=3))),
            mock.patch.object(identity, "mfa_needed_for_user", mock.AsyncMock(return_value=False)),
        ):
            with self.assertRaises(identity.DevelopmentTransferIdentityError):
                await identity.resolve_transfer_principal("oauth_grant", "grant-1")

    async def test_mfa_policy_requires_a_verified_grant(self) -> None:
        user = SimpleNamespace(id="user-1", role="user", securityGeneration=3)
        for mfa_verified_at, allowed in ((None, False), (_past(), True)):
            db = _db(user=user)
            with self.subTest(mfa_verified_at=mfa_verified_at):
                with (
                    mock.patch.object(identity, "get_db", mock.AsyncMock(return_value=db)),
                    mock.patch.object(identity, "get_active_grant", mock.AsyncMock(return_value=_grant(mfa_verified_at=mfa_verified_at))),
                    mock.patch.object(identity, "mfa_needed_for_user", mock.AsyncMock(return_value=True)),
                ):
                    if allowed:
                        principal = await identity.resolve_transfer_principal("oauth_grant", "grant-1")
                        self.assertEqual(principal.oauth_grant_id, "grant-1")
                    else:
                        with self.assertRaises(identity.DevelopmentTransferIdentityError):
                            await identity.resolve_transfer_principal("oauth_grant", "grant-1")


class ResolveUnsupportedKindTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_session_and_unknown_kinds_are_unsupported(self) -> None:
        for kind in ("user", "session", "password", ""):
            with self.subTest(kind=kind):
                with self.assertRaises(identity.DevelopmentTransferIdentityError):
                    await identity.resolve_transfer_principal(kind, "ref-1")

    async def test_empty_reference_is_rejected(self) -> None:
        with self.assertRaises(identity.DevelopmentTransferIdentityError):
            await identity.resolve_transfer_principal("oauth_grant", "")


class OAuthTokenDataProvenanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_validated_grant_token_returns_verified_grant_id(self) -> None:
        issuer = "https://ragtime.example"
        resource = f"{issuer}/mcp"
        token = user_oauth._mint_access_token(
            grant=SimpleNamespace(id="grant-1", user_id="user-1", client_id="client-1", audience=resource, scope="mcp", security_generation=3),
            user=cast(Any, SimpleNamespace(id="user-1")),
            issuer=issuer,
            expires_at=_future(),
        )
        user = SimpleNamespace(id="user-1", username="alice", role="user", securityGeneration=3)
        with (
            mock.patch.object(user_oauth, "get_active_grant", mock.AsyncMock(return_value=_grant(audience=resource, scope="mcp"))),
            mock.patch.object(user_oauth, "_current_user", mock.AsyncMock(return_value=user)),
            mock.patch.object(user_oauth, "mfa_needed_for_user", mock.AsyncMock(return_value=False)),
        ):
            token_data, _user = await user_oauth.validate_mcp_token_and_fetch_user(token, resource=resource, issuer=issuer)

        self.assertIsInstance(token_data, user_oauth.McpOAuthTokenData)
        assert isinstance(token_data, user_oauth.McpOAuthTokenData)
        self.assertEqual(token_data.grant_id, "grant-1")
        self.assertEqual(token_data.user_id, "user-1")

    async def test_oauth_validation_attaches_grant_to_default_route_principal(self) -> None:
        token_data = user_oauth.McpOAuthTokenData(
            user_id="user-1",
            username="alice",
            role="user",
            exp=_future(),
            grant_id="grant-1",
        )
        user = SimpleNamespace(id="user-1", role="user")
        scope = _bearer_scope(_mcp_candidate_token())
        with (
            mock.patch.object(routes, "validate_mcp_token_and_fetch_user", mock.AsyncMock(return_value=(token_data, user))),
            mock.patch.object(routes, "_resource_base", mock.Mock(return_value="https://ragtime.example")),
        ):
            valid = await routes._validate_oauth2_token(scope)
            principal = await routes._resolve_default_development_principal(scope, auth_method="oauth2", resolved_auth_method="oauth2")

        self.assertTrue(valid)
        self.assertIsNotNone(principal)
        assert principal is not None
        self.assertEqual(principal.oauth_grant_id, "grant-1")
        self.assertEqual(identity.development_transfer_binding_reference(principal), ("oauth_grant", "grant-1"))

    async def test_legacy_session_token_has_no_grant_provenance(self) -> None:
        scope = _bearer_scope("session-jwt")
        session_data = SimpleNamespace(user_id="user-1", username="alice", role="user")
        user = SimpleNamespace(id="user-1", role="user")
        with mock.patch.object(routes, "validate_session_and_fetch_user", mock.AsyncMock(return_value=(session_data, user))):
            valid = await routes._validate_oauth2_token(scope)

        self.assertTrue(valid)
        self.assertIsNone(scope.get("_mcp_oauth_grant_id"))


class WorkspaceCredentialSelectorProvenanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_rtdev_principal_carries_selector_for_binding(self) -> None:
        token, selector, token_hash = development_access.build_development_credential_token()
        db = _db(credential=_credential(selector=selector, tokenHash=token_hash), user=SimpleNamespace(id="user-1", role="user"))
        request = Request({"type": "http", "method": "GET", "path": "/", "headers": [(b"authorization", f"Bearer {token}".encode())]})
        with mock.patch.object(development_access, "get_db", mock.AsyncMock(return_value=db)):
            principal = await development_access.resolve_development_principal(request)

        self.assertEqual(principal.credential_selector, selector)
        self.assertEqual(identity.development_transfer_binding_reference(principal), ("workspace_credential", selector))
        self.assertNotIn(token, repr(principal))


if __name__ == "__main__":
    unittest.main()
