"""Live identity resolution for development transfer bindings.

A transfer binds only a non-secret reference to the credential that issued it:
a workspace credential's current selector or a verified MCP OAuth grant ID.
Redemption resolves that reference again, so rotation, revocation, expiry,
security-generation changes, and MFA policy apply before any transfer runs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ragtime.core.database import get_db
from ragtime.core.datetimes import utc_now
from ragtime.core.mfa import mfa_needed_for_user
from ragtime.core.oauth_grants import get_active_grant
from ragtime.userspace.development_access import DevelopmentPrincipal, normalize_development_scopes

WORKSPACE_CREDENTIAL_KIND = "workspace_credential"
OAUTH_GRANT_KIND = "oauth_grant"


class DevelopmentTransferIdentityError(Exception):
    """A transfer identity could not be proven live. Carries no credential detail."""


def _rejected() -> DevelopmentTransferIdentityError:
    return DevelopmentTransferIdentityError("transfer identity is not authorized")


def _is_admin(user: Any) -> bool:
    return str(getattr(user, "role", "")) == "admin"


def development_transfer_binding_reference(principal: DevelopmentPrincipal) -> tuple[str, str]:
    """Return the ``(auth_kind, auth_ref)`` pair a transfer binds to, or fail closed."""
    if principal.auth_source == "workspace_credential" and principal.credential_selector and principal.oauth_grant_id is None:
        return WORKSPACE_CREDENTIAL_KIND, principal.credential_selector
    if principal.auth_source == "user" and principal.oauth_grant_id and principal.credential_selector is None:
        return OAUTH_GRANT_KIND, principal.oauth_grant_id
    raise DevelopmentTransferIdentityError("principal has no transfer-bindable credential")


async def resolve_transfer_principal(auth_kind: str, auth_ref: str) -> DevelopmentPrincipal:
    """Re-verify a bound identity against live state and return its principal.

    Any failure raises ``DevelopmentTransferIdentityError``. Legacy session
    identities are unsupported. The caller must still compare the returned
    workspace and scopes with its binding and check the workspace role.
    """
    if not auth_ref:
        raise _rejected()
    if auth_kind == WORKSPACE_CREDENTIAL_KIND:
        return await _resolve_workspace_credential(auth_ref)
    if auth_kind == OAUTH_GRANT_KIND:
        return await _resolve_oauth_grant(auth_ref)
    raise _rejected()


async def _resolve_workspace_credential(selector: str) -> DevelopmentPrincipal:
    db = await get_db()
    credential = await db.workspacedevelopmentcredential.find_unique(where={"selector": selector})
    if credential is None or getattr(credential, "revokedAt", None) is not None:
        raise _rejected()
    expires_at = getattr(credential, "expiresAt", None)
    if expires_at is not None and (not isinstance(expires_at, datetime) or expires_at <= utc_now()):
        raise _rejected()
    scopes = normalize_development_scopes(getattr(credential, "scopes", None))
    if not scopes:
        raise _rejected()
    user = await db.user.find_unique(where={"id": str(credential.userId)})
    if user is None:
        raise _rejected()
    return DevelopmentPrincipal(
        user_id=str(user.id),
        is_admin=_is_admin(user),
        credential_id=str(credential.id),
        workspace_id=str(credential.workspaceId),
        scopes=scopes,
        auth_source="workspace_credential",
        credential_selector=selector,
    )


async def _resolve_oauth_grant(grant_id: str) -> DevelopmentPrincipal:
    grant = await get_active_grant(grant_id)
    if grant is None:
        raise _rejected()
    db = await get_db()
    user = await db.user.find_unique(where={"id": grant.user_id})
    if user is None or int(getattr(user, "securityGeneration", 0)) != grant.security_generation:
        raise _rejected()
    if await mfa_needed_for_user(user) and grant.mfa_verified_at is None:
        raise _rejected()
    return DevelopmentPrincipal(
        user_id=str(user.id),
        is_admin=_is_admin(user),
        auth_source="user",
        oauth_grant_id=grant.id,
    )
