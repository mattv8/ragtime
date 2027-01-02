"""
Authentication module for LDAP and local auth with JWT sessions.

Supports:
- LDAP authentication against Active Directory or OpenLDAP
- Local fallback admin account (env-based, prefixed with "local:")
- JWT tokens in httpOnly cookies
- User sync to PostgreSQL on successful auth
- Role-based access control (user/admin)
"""

import asyncio
import base64
import hashlib
import hmac
import re
import secrets
import ssl
import traceback
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

from fastapi import Request, Response
from jose import JWTError, jwt  # type: ignore[import-untyped]
from ldap3 import (
    ALL,
    AUTO_BIND_NO_TLS,  # type: ignore[import-untyped]
    AUTO_BIND_NONE,
    AUTO_BIND_TLS_BEFORE_BIND,
    SUBTREE,
    Connection,
    Server,
    Tls,
)
from ldap3.core.exceptions import (  # type: ignore[import-untyped]
    LDAPBindError,
    LDAPException,
    LDAPNoSuchObjectResult,
    LDAPOperationResult,
)
from ldap3.utils.conv import escape_filter_chars  # type: ignore[import-untyped]
from pydantic import BaseModel

from ragtime.config.settings import settings
from ragtime.core.auth_policy import (
    MCP_ACCESS_TOKEN_MINUTES_DEFAULT,
    MCP_ACCESS_TOKEN_MINUTES_MAX,
    MCP_ACCESS_TOKEN_MINUTES_MIN,
    MCP_AUTHORIZATION_DAYS_DEFAULT,
    MCP_AUTHORIZATION_DAYS_MAX,
    MCP_AUTHORIZATION_DAYS_MIN,
    WEB_SESSION_HOURS_MAX,
    WEB_SESSION_HOURS_MIN,
    resolve_web_session_hours,
)
from ragtime.core.database import get_db
from ragtime.core.encryption import decrypt_secret
from ragtime.core.ldap_errors import (
    AuthFailureCode,
    auth_failure_message,
    classify_directory_failure,
    classify_user_bind_failure,
)
from ragtime.core.logging import get_logger
from ragtime.core.oauth_grants import OAuthGrantError, lock_user_security_generation, revoke_user_auth
from ragtime.desktop_db_types import AuthProvider, Json, TotpPolicy, UniqueViolationError, UserRole

if TYPE_CHECKING:
    from prisma import types

logger = get_logger(__name__)

_BROWSER_ORIGIN_HINT_HEADER = "x-ragtime-browser-origin"


class AuthenticationInvalidatedError(Exception):
    """An authentication continuation no longer matches the user's generation."""


# =============================================================================
# Models
# =============================================================================


class TokenData(BaseModel):
    """JWT token payload data."""

    user_id: str
    username: str
    role: str
    exp: datetime
    mfa_verified: bool = False
    auth_methods: list[str] = []
    security_generation: int = 0


class AuthResult(BaseModel):
    """Result of authentication attempt."""

    success: bool
    user_id: Optional[str] = None
    username: Optional[str] = None
    display_name: Optional[str] = None
    email: Optional[str] = None
    role: str = "user"
    error: Optional[str] = None
    failure_code: AuthFailureCode | None = None


class LdapDiscoveryResult(BaseModel):
    """Result of LDAP discovery."""

    success: bool
    base_dn: Optional[str] = None
    user_ous: list[str] = []
    groups: list[dict] = []  # [{dn: str, name: str}, ...]
    error: Optional[str] = None


class AuthProviderConfigData(BaseModel):
    """Provider-neutral authentication behavior flags."""

    local_users_enabled: bool = True
    ldap_lazy_sync_enabled: bool = True
    manual_role_override_wins: bool = True
    cache_ttl_minutes: int = 240
    totp_policy: str = "optional"
    totp_required_group_ids: list[str] = []
    totp_remember_device_days: int = 30
    mfa_allowed_methods: list[str] = ["totp"]
    mfa_default_method: str | None = None
    web_session_hours: int | None = None
    effective_web_session_hours: int = 24
    mcp_access_token_minutes: int = MCP_ACCESS_TOKEN_MINUTES_DEFAULT
    mcp_authorization_days: int = MCP_AUTHORIZATION_DAYS_DEFAULT


_UNSET = object()


class AuthUserProfile(BaseModel):
    """Provider-neutral identity projection used by auth providers."""

    username: str
    source_provider: str
    source_id: Optional[str] = None
    source_dn: Optional[str] = None
    ldap_identity_key: Optional[str] = None
    display_name: Optional[str] = None
    email: Optional[str] = None
    role: str = "user"
    groups: list[str] = []


PBKDF2_ALGORITHM = "pbkdf2_sha256"
PBKDF2_ITERATIONS = 310_000


# =============================================================================
# JWT Token Management
# =============================================================================


def _is_loopback_hostname(hostname: str | None) -> bool:
    normalized = str(hostname or "").strip().strip(".").lower().strip("[]")
    if not normalized:
        return False
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    return normalized.endswith(".localhost")


def _host_matches_family(
    candidate_host: str | None,
    request_host: str | None,
) -> bool:
    """Return True if candidate_host belongs to a trusted host family.

    Trusted means: identical bare hostname to the active request, a
    loopback alias in both positions, or a subdomain of the configured
    USERSPACE_PREVIEW_BASE_DOMAIN. This constrains how much a client-
    supplied forwarding/browser header can shift the minted origin when
    EXTERNAL_BASE_URL is unset.
    """
    candidate = str(candidate_host or "").strip().lower().strip("[]")
    request_bare = str(request_host or "").strip().lower().strip("[]")
    if not candidate:
        return False
    if candidate == request_bare:
        return True
    if _is_loopback_hostname(candidate) and _is_loopback_hostname(request_bare):
        return True
    preview_base = str(getattr(settings, "userspace_preview_base_domain", "") or "").strip().lower()
    if preview_base:
        if candidate == preview_base or candidate.endswith("." + preview_base):
            return True
    return False


def get_external_origin(request: Request) -> str:
    """Derive the public-facing origin for the current request.

    When EXTERNAL_BASE_URL is set it is authoritative. Otherwise forwarded
    headers are only honored if the host they describe matches the active
    request's host family; any mismatch falls back to the direct request
    origin so hostile Host/X-Forwarded-Host values cannot redirect minted
    preview/share URLs onto unintended hostnames.
    """
    configured = str(getattr(settings, "external_base_url", "") or "").strip()
    if configured:
        return configured.rstrip("/")

    request_scheme = request.url.scheme or "http"
    request_host_header = request.headers.get("host", "") or ""
    request_host_only = urlsplit(f"{request_scheme}://{request_host_header}").hostname

    forwarded_host = request.headers.get("x-forwarded-host", "").strip()
    forwarded_proto = request.headers.get("x-forwarded-proto", "").lower().strip()
    if forwarded_host:
        forwarded_host_only = urlsplit(f"{forwarded_proto or request_scheme}://{forwarded_host}").hostname
        if _host_matches_family(forwarded_host_only, request_host_only):
            return f"{forwarded_proto or request_scheme}://{forwarded_host}"

    if request_host_header:
        return f"{request_scheme}://{request_host_header}"

    return str(request.base_url).rstrip("/")


def canonical_oauth_origin(request: Request) -> str:
    """Return the stable server OAuth issuer origin without browser hints."""
    configured = str(getattr(settings, "external_base_url", "") or "").strip()
    if configured:
        candidate = configured
    else:
        scheme = str(request.url.scheme or "http").lower()
        if scheme not in {"http", "https"}:
            scheme = "http"
        host_header = request.headers.get("host", "").strip()
        direct_host = urlsplit(f"{scheme}://{host_header}").hostname
        forwarded_host = request.headers.get("x-forwarded-host", "").strip()
        forwarded_proto = request.headers.get("x-forwarded-proto", "").strip().lower()
        forwarded_name = urlsplit(f"{scheme}://{forwarded_host}").hostname if forwarded_host else None
        if forwarded_name and direct_host and forwarded_name.lower() == direct_host.lower():
            candidate = f"{forwarded_proto if forwarded_proto in {'http', 'https'} else scheme}://{forwarded_host}"
        else:
            candidate = f"{scheme}://{host_header}" if host_header else str(request.base_url)

    parsed = urlsplit(candidate)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not hostname:
        raise ValueError("Unable to determine a valid OAuth origin")
    return f"{scheme}://{_format_origin_host(hostname, parsed.port, scheme)}"


def _normalize_origin_candidate(origin: str | None) -> str | None:
    raw = str(origin or "").strip()
    if not raw:
        return None
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")


def _origin_from_referer(referer: str | None) -> str | None:
    parsed = urlsplit(str(referer or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")


def _format_origin_host(hostname: str, port: int | None, scheme: str) -> str:
    normalized_host = hostname
    if ":" in normalized_host and not normalized_host.startswith("["):
        normalized_host = f"[{normalized_host}]"
    default_port = (scheme == "https" and port in {None, 443}) or (scheme == "http" and port in {None, 80})
    return normalized_host if default_port else f"{normalized_host}:{port}"


def get_browser_matched_origin(
    request: Request,
    *,
    browser_origin: str | None = None,
) -> str:
    """Derive a public origin that preserves the browser-visible host when proxied.

    When EXTERNAL_BASE_URL is configured, it remains the source of truth.
    Otherwise, if the request originated from the UI dev server or another proxy,
    prefer the browser-visible scheme/host while keeping the backend server port.
    """
    server_origin = get_external_origin(request)
    configured = str(getattr(settings, "external_base_url", "") or "").strip()
    if configured:
        return configured.rstrip("/")

    browser_candidate = (
        _normalize_origin_candidate(browser_origin)
        or _normalize_origin_candidate(request.headers.get(_BROWSER_ORIGIN_HINT_HEADER))
        or _normalize_origin_candidate(request.headers.get("origin"))
        or _origin_from_referer(request.headers.get("referer"))
    )
    if not browser_candidate:
        return server_origin

    browser_parts = urlsplit(browser_candidate)
    server_parts = urlsplit(server_origin)
    # Only honor browser-supplied origin hints when they describe a host
    # in the same family as the active request; otherwise fall back to
    # the server-derived origin. This prevents attacker-controlled
    # Origin/Referer/x-ragtime-browser-origin headers from steering
    # minted preview/share URLs onto unrelated hostnames.
    request_host_only = urlsplit(f"{request.url.scheme}://{request.headers.get('host', '')}").hostname
    if not _host_matches_family(browser_parts.hostname, request_host_only):
        return server_origin
    scheme = browser_parts.scheme or server_parts.scheme or request.url.scheme or "http"
    hostname = browser_parts.hostname or server_parts.hostname
    if not hostname:
        return server_origin
    netloc = _format_origin_host(hostname, server_parts.port, scheme)
    return urlunsplit((scheme, netloc, "", "", "")).rstrip("/")


def create_access_token(
    user_id: str,
    username: str,
    role: str,
    *,
    mfa_verified: bool = False,
    auth_methods: list[str] | None = None,
    security_generation: int = 0,
    expires_at: datetime | None = None,
) -> str:
    """Create a JWT access token."""
    expire = expires_at or (datetime.now(timezone.utc) + timedelta(hours=settings.jwt_expire_hours))
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "exp": expire,
        "mfa": bool(mfa_verified),
        "amr": auth_methods or ["password"],
        "security_generation": int(security_generation),
    }
    return encode_jwt_payload(payload)


def encode_jwt_payload(payload: dict[str, Any]) -> str:
    """Encode a JWT payload with Ragtime's configured signing settings."""
    return jwt.encode(payload, settings.encryption_key, algorithm=settings.jwt_algorithm)


def decode_jwt_payload(token: str, *, audience: str | None = None) -> Optional[dict[str, Any]]:
    """Decode a JWT payload with Ragtime's configured verification settings."""
    try:
        decode_kwargs: dict[str, Any] = {
            "algorithms": [settings.jwt_algorithm],
        }
        if audience is not None:
            decode_kwargs["audience"] = audience
        payload = jwt.decode(token, settings.encryption_key, **decode_kwargs)
        return dict(payload)
    except JWTError as e:
        logger.debug(f"JWT decode error: {e}")
        return None


def decode_access_token(token: str) -> Optional[TokenData]:
    """Decode and validate a JWT access token."""
    payload = decode_jwt_payload(token)
    if payload is None:
        return None
    if payload.get("token_use") == "mcp_access" or "grant_id" in payload or "aud" in payload:
        return None
    try:
        return TokenData(
            user_id=str(payload["sub"]),
            username=str(payload["username"]),
            role=str(payload["role"]),
            exp=datetime.fromtimestamp(payload["exp"], tz=timezone.utc),
            mfa_verified=bool(payload.get("mfa", False)),
            auth_methods=[str(method) for method in payload.get("amr", []) if str(method)],
            security_generation=int(payload.get("security_generation", 0)),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def hash_token(token: str) -> str:
    """Create a hash of a token for database storage."""
    return hashlib.sha256(token.encode()).hexdigest()


def hash_local_password(password: str) -> str:
    """Hash a local managed user password with PBKDF2-HMAC-SHA256."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii").rstrip("=")
    digest_b64 = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return f"{PBKDF2_ALGORITHM}${PBKDF2_ITERATIONS}${salt_b64}${digest_b64}"


def verify_local_password(password: str, stored_hash: str | None) -> bool:
    """Verify a local managed user password against the stored PBKDF2 hash."""
    if not stored_hash:
        return False

    try:
        algorithm, iterations_raw, salt_b64, digest_b64 = stored_hash.split("$", 3)
        if algorithm != PBKDF2_ALGORITHM:
            return False
        iterations = int(iterations_raw)
        salt = base64.urlsafe_b64decode(salt_b64 + "=" * (-len(salt_b64) % 4))
        expected = base64.urlsafe_b64decode(digest_b64 + "=" * (-len(digest_b64) % 4))
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


async def get_auth_provider_config() -> AuthProviderConfigData:
    """Get auth provider policy flags, creating defaults if needed."""
    db = await get_db()
    config = await db.authproviderconfig.find_unique(where={"id": "default"})
    if not config:
        config = await db.authproviderconfig.create(data={"id": "default"})

    raw_methods = getattr(config, "mfaAllowedMethods", getattr(config, "mfa_allowed_methods", None)) if config else None
    valid_methods = {"totp", "webauthn"}
    mfa_allowed_methods = [str(v).lower().strip() for v in (raw_methods or []) if str(v).lower().strip() in valid_methods]
    if not mfa_allowed_methods:
        mfa_allowed_methods = ["totp"]

    raw_default = getattr(config, "mfaDefaultMethod", getattr(config, "mfa_default_method", None)) if config else None
    mfa_default_method = str(raw_default).lower().strip() if raw_default else None
    if mfa_default_method not in mfa_allowed_methods:
        mfa_default_method = None

    return AuthProviderConfigData(
        local_users_enabled=bool(config.localUsersEnabled),
        ldap_lazy_sync_enabled=bool(config.ldapLazySyncEnabled),
        manual_role_override_wins=bool(config.manualRoleOverrideWins),
        cache_ttl_minutes=max(int(config.cacheTtlMinutes or 240), 1),
        totp_policy=str(getattr(config, "totpPolicy", "optional") or "optional"),
        totp_required_group_ids=list(getattr(config, "totpRequiredGroupIds", []) or []),
        totp_remember_device_days=max(int(getattr(config, "totpRememberDeviceDays", 30) or 30), 1),
        mfa_allowed_methods=mfa_allowed_methods,
        mfa_default_method=mfa_default_method,
        web_session_hours=getattr(config, "webSessionHours", getattr(config, "web_session_hours", None)),
        effective_web_session_hours=resolve_web_session_hours(config, settings.jwt_expire_hours),
        mcp_access_token_minutes=max(
            MCP_ACCESS_TOKEN_MINUTES_MIN,
            min(
                int(getattr(config, "mcpAccessTokenMinutes", MCP_ACCESS_TOKEN_MINUTES_DEFAULT) or MCP_ACCESS_TOKEN_MINUTES_DEFAULT),
                MCP_ACCESS_TOKEN_MINUTES_MAX,
            ),
        ),
        mcp_authorization_days=max(
            MCP_AUTHORIZATION_DAYS_MIN,
            min(int(getattr(config, "mcpAuthorizationDays", MCP_AUTHORIZATION_DAYS_DEFAULT) or MCP_AUTHORIZATION_DAYS_DEFAULT), MCP_AUTHORIZATION_DAYS_MAX),
        ),
    )


async def update_auth_provider_config(
    *,
    local_users_enabled: bool | None = None,
    ldap_lazy_sync_enabled: bool | None = None,
    manual_role_override_wins: bool | None = None,
    cache_ttl_minutes: int | None = None,
    totp_policy: str | None = None,
    totp_required_group_ids: list[str] | None = None,
    totp_remember_device_days: int | None = None,
    mfa_allowed_methods: list[str] | None = None,
    mfa_default_method: Any = _UNSET,
    web_session_hours: Any = _UNSET,
    mcp_access_token_minutes: Any = _UNSET,
    mcp_authorization_days: Any = _UNSET,
) -> AuthProviderConfigData:
    """Update provider-neutral authentication policy flags."""
    data: types.AuthProviderConfigUpdateInput = {}
    totp_policy_value = TotpPolicy(totp_policy) if totp_policy is not None else None
    if local_users_enabled is not None:
        data["localUsersEnabled"] = local_users_enabled
    if ldap_lazy_sync_enabled is not None:
        data["ldapLazySyncEnabled"] = ldap_lazy_sync_enabled
    if manual_role_override_wins is not None:
        data["manualRoleOverrideWins"] = manual_role_override_wins
    if cache_ttl_minutes is not None:
        data["cacheTtlMinutes"] = max(int(cache_ttl_minutes), 1)
    if totp_policy_value is not None:
        data["totpPolicy"] = totp_policy_value
    if totp_required_group_ids is not None:
        data["totpRequiredGroupIds"] = totp_required_group_ids
    if totp_remember_device_days is not None:
        data["totpRememberDeviceDays"] = max(int(totp_remember_device_days), 1)
    if mfa_allowed_methods is not None:
        data["mfaAllowedMethods"] = mfa_allowed_methods
    if mfa_default_method is not _UNSET:
        data["mfaDefaultMethod"] = mfa_default_method
    if web_session_hours is not _UNSET:
        if web_session_hours is not None and not WEB_SESSION_HOURS_MIN <= int(web_session_hours) <= WEB_SESSION_HOURS_MAX:
            raise ValueError("web_session_hours must be between 1 and 720")
        data["webSessionHours"] = web_session_hours  # type: ignore[typeddict-unknown-key]
    if mcp_access_token_minutes is not _UNSET:
        if mcp_access_token_minutes is None or not MCP_ACCESS_TOKEN_MINUTES_MIN <= int(mcp_access_token_minutes) <= MCP_ACCESS_TOKEN_MINUTES_MAX:
            raise ValueError("mcp_access_token_minutes must be between 5 and 1440")
        data["mcpAccessTokenMinutes"] = int(mcp_access_token_minutes)  # type: ignore[typeddict-unknown-key]
    if mcp_authorization_days is not _UNSET:
        if mcp_authorization_days is None or not MCP_AUTHORIZATION_DAYS_MIN <= int(mcp_authorization_days) <= MCP_AUTHORIZATION_DAYS_MAX:
            raise ValueError("mcp_authorization_days must be between 1 and 90")
        data["mcpAuthorizationDays"] = int(mcp_authorization_days)  # type: ignore[typeddict-unknown-key]

    db = await get_db()
    create_data: types.AuthProviderConfigCreateInput = {"id": "default"}
    if local_users_enabled is not None:
        create_data["localUsersEnabled"] = local_users_enabled
    if ldap_lazy_sync_enabled is not None:
        create_data["ldapLazySyncEnabled"] = ldap_lazy_sync_enabled
    if manual_role_override_wins is not None:
        create_data["manualRoleOverrideWins"] = manual_role_override_wins
    if cache_ttl_minutes is not None:
        create_data["cacheTtlMinutes"] = max(int(cache_ttl_minutes), 1)
    if totp_policy_value is not None:
        create_data["totpPolicy"] = totp_policy_value
    if totp_required_group_ids is not None:
        create_data["totpRequiredGroupIds"] = totp_required_group_ids
    if totp_remember_device_days is not None:
        create_data["totpRememberDeviceDays"] = max(int(totp_remember_device_days), 1)
    if mfa_allowed_methods is not None:
        create_data["mfaAllowedMethods"] = mfa_allowed_methods
    if mfa_default_method is not _UNSET:
        create_data["mfaDefaultMethod"] = mfa_default_method
    if web_session_hours is not _UNSET:
        create_data["webSessionHours"] = web_session_hours  # type: ignore[typeddict-unknown-key]
    if mcp_access_token_minutes is not _UNSET:
        create_data["mcpAccessTokenMinutes"] = int(mcp_access_token_minutes)  # type: ignore[typeddict-unknown-key]
    if mcp_authorization_days is not _UNSET:
        create_data["mcpAuthorizationDays"] = int(mcp_authorization_days)  # type: ignore[typeddict-unknown-key]
    await db.authproviderconfig.upsert(
        where={"id": "default"},
        data={"create": create_data, "update": data},
    )
    return await get_auth_provider_config()


def _group_key(provider: str, identifier: str) -> str:
    normalized = identifier.strip().lower()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]
    return f"{provider}:{digest}"


def _provider_value(provider: Any) -> str:
    return str(getattr(provider, "value", provider) or "")


def _display_name_from_group_identifier(identifier: str) -> str:
    first_part = identifier.split(",", 1)[0]
    if "=" in first_part:
        return first_part.split("=", 1)[1] or identifier
    return first_part or identifier


def _expires_at_is_active(expires_at: Any) -> bool:
    if not expires_at:
        return True
    if isinstance(expires_at, datetime):
        comparable = expires_at
        if comparable.tzinfo is None:
            comparable = comparable.replace(tzinfo=timezone.utc)
        return comparable > datetime.now(timezone.utc)
    return True


def _entry_group_dns(user_entry: Any) -> list[str]:
    if hasattr(user_entry, "memberOf") and user_entry.memberOf:
        return [str(group_dn) for group_dn in user_entry.memberOf]
    return []


def _entry_primary_group_id(user_entry: Any) -> int | None:
    if not hasattr(user_entry, "primaryGroupID") or not user_entry.primaryGroupID:
        return None
    try:
        return int(str(user_entry.primaryGroupID))
    except (TypeError, ValueError):
        return None


def _group_entry_rid(group_entry: Any) -> int | None:
    if hasattr(group_entry, "primaryGroupToken") and group_entry.primaryGroupToken:
        try:
            return int(str(group_entry.primaryGroupToken))
        except (TypeError, ValueError):
            return None

    if hasattr(group_entry, "objectSid") and group_entry.objectSid:
        sid_value = group_entry.objectSid.value
        if isinstance(sid_value, bytes) and len(sid_value) >= 4:
            return int.from_bytes(sid_value[-4:], byteorder="little")

    return None


def _ldap_group_rid(
    ldap_config: Any,
    bind_password: str,
    group_dn: str,
    *,
    strict: bool = False,
) -> int | None:
    group_conn = _get_ldap_connection(
        ldap_config.serverUrl,
        ldap_config.bindDn,
        bind_password,
        ldap_config.allowSelfSigned,
    )
    if not group_conn:
        if strict:
            raise LDAPException("LDAP group lookup connection failed")
        return None

    try:
        search_succeeded = group_conn.search(
            search_base=group_dn,
            search_filter="(objectClass=*)",
            search_scope="BASE",
            attributes=["primaryGroupToken", "objectSid"],
        )
        if not search_succeeded:
            result = getattr(group_conn, "result", {}) or {}
            result_code = result.get("result") if isinstance(result, dict) else None
            if result_code not in (None, 0):
                raise _ldap_operation_result(result, response_type="searchResDone")
        if group_conn.entries:
            return _group_entry_rid(group_conn.entries[0])
    except LDAPException as exc:
        logger.debug("LDAP group RID lookup failed exception_type=%s ldap_result=%s", type(exc).__name__, _ldap_result_code(exc))
        if strict:
            raise
    finally:
        if group_conn.bound:
            group_conn.unbind()

    return None


def _ldap_entry_has_group_dn(
    *,
    user_entry: Any,
    group_dn: str,
    ldap_config: Any | None = None,
    bind_password: str | None = None,
    strict: bool = False,
) -> bool:
    """Check direct memberOf and, when possible, AD primary-group membership."""
    group_dn_lower = group_dn.lower()
    member_dns = {group.lower() for group in _entry_group_dns(user_entry)}
    if group_dn_lower in member_dns:
        return True

    if ldap_config is None or bind_password is None:
        return False

    primary_group_id = _entry_primary_group_id(user_entry)
    if not primary_group_id:
        return False

    return _ldap_group_rid(ldap_config, bind_password, group_dn, strict=strict) == primary_group_id


async def _record_auth_sync_event(
    *,
    username: str,
    source_provider: AuthProvider,
    action: str,
    status: str,
    detail: str = "",
    user_id: str | None = None,
) -> None:
    db = await get_db()
    try:
        await db.authsyncevent.create(
            data={
                "userId": user_id,
                "username": username,
                "sourceProvider": source_provider,
                "action": action,
                "status": status,
                "detail": detail,
            }
        )
    except Exception as exc:
        logger.debug(f"Failed to record auth sync event for {username}: {exc}")


# =============================================================================
# LDAP Operations
# =============================================================================


async def get_ldap_config():
    """Get LDAP configuration from database."""
    db = await get_db()
    config = await db.ldapconfig.find_unique(where={"id": "default"})
    if not config:
        # Create default config
        config = await db.ldapconfig.create(data={"id": "default"})
    return config


def _ldap_server(
    server_url: str,
    allow_self_signed: bool,
    connect_timeout: int,
) -> Server:
    """Build the common LDAP server configuration for service and user binds."""
    use_ssl = server_url.startswith("ldaps://")
    tls_config = Tls(validate=ssl.CERT_NONE if allow_self_signed else ssl.CERT_REQUIRED) if use_ssl else None
    return Server(
        server_url,
        get_info=ALL,
        use_ssl=use_ssl,
        tls=tls_config,
        connect_timeout=connect_timeout,
    )


def _get_ldap_connection(
    server_url: str,
    bind_dn: str,
    bind_password: str,
    allow_self_signed: bool = False,
    connect_timeout: int = 5,
    max_retries: int = 2,
) -> Optional[Connection]:
    """Create an LDAP connection with timeout and retry logic."""
    last_error = None

    for attempt in range(max_retries):
        try:
            server = _ldap_server(server_url, allow_self_signed, connect_timeout)
            conn = Connection(
                server,
                user=bind_dn,
                password=bind_password,
                # Server(use_ssl=True) performs implicit LDAPS; StartTLS is not needed.
                auto_bind=AUTO_BIND_NO_TLS,
                raise_exceptions=True,
                receive_timeout=connect_timeout,
            )
            return conn
        except LDAPException as e:
            last_error = e
            if attempt < max_retries - 1:
                logger.warning(f"LDAP connection attempt {attempt + 1} failed: {e}, retrying...")
            continue

    logger.error(f"LDAP connection failed after {max_retries} attempts: {last_error}")
    return None


def _ldap_result_code(exc: Exception) -> int | None:
    result = getattr(exc, "result", None)
    return result if isinstance(result, int) else None


def _ldap_operation_result(result: dict[str, Any], *, response_type: str) -> LDAPOperationResult:
    """Turn a non-raising LDAP result into a classifiable structured exception."""
    result_code = result.get("result")
    return LDAPOperationResult(
        result=result_code if isinstance(result_code, int) else -1,
        description=str(result.get("description", "")),
        dn=str(result.get("dn", "")),
        message=str(result.get("message", "")),
        response_type=response_type,
    )


def _log_ldap_failure(code: AuthFailureCode, *, phase: str, exc: Exception | None = None) -> None:
    """Log only normalized LDAP failure metadata, never server diagnostics."""
    logger.warning(
        "LDAP authentication failed phase=%s code=%s exception_type=%s ldap_result=%s",
        phase,
        code.value,
        type(exc).__name__ if exc is not None else None,
        _ldap_result_code(exc) if exc is not None else None,
    )


def _ldap_failure(code: AuthFailureCode, *, phase: str, exc: Exception | None = None) -> AuthResult:
    """Create a public LDAP failure without exposing directory diagnostics."""
    _log_ldap_failure(code, phase=phase, exc=exc)
    if exc is not None and code is AuthFailureCode.INTERNAL_ERROR and exc.__traceback__ is not None:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        logger.warning(
            "LDAP authentication unexpected failure phase=%s frame_file=%s frame_function=%s frame_line=%s",
            phase,
            frame.filename,
            frame.name,
            frame.lineno,
        )
    return AuthResult(success=False, error=auth_failure_message(code), failure_code=code)


def _bind_ldap_user(
    server_url: str,
    user_dn: str,
    password: str,
    allow_self_signed: bool = False,
    connect_timeout: int = 5,
) -> AuthFailureCode | None:
    """Verify one user's password exactly once, preserving bind failures for classification."""
    if not password:
        return AuthFailureCode.INVALID_CREDENTIALS

    conn: Connection | None = None
    try:
        server = _ldap_server(server_url, allow_self_signed, connect_timeout)
        conn = Connection(
            server,
            user=user_dn,
            password=password,
            auto_bind=AUTO_BIND_NONE,
            raise_exceptions=True,
            receive_timeout=connect_timeout,
        )
        conn.open(read_server_info=False)
        if conn.closed:
            return AuthFailureCode.DIRECTORY_UNAVAILABLE
        if not conn.bind(read_server_info=False):
            result = getattr(conn, "result", {}) or {}
            if isinstance(result, dict) and isinstance(result.get("result"), int):
                bind_error = _ldap_operation_result(result, response_type="bindResponse")
                code = classify_user_bind_failure(bind_error)
                _log_ldap_failure(code, phase="user_bind", exc=bind_error)
                return code
            return AuthFailureCode.INVALID_CREDENTIALS
        return None
    except Exception as exc:
        code = classify_user_bind_failure(exc)
        _log_ldap_failure(code, phase="user_bind", exc=exc)
        return code
    finally:
        if conn is not None:
            try:
                conn.unbind()
            except Exception:
                pass


def _is_invalid_attribute_error(error: LDAPException) -> bool:
    """Return True when an LDAP error indicates an unsupported attribute."""
    error_text = str(error).lower()
    return "invalid attribute type" in error_text or "undefined attribute type" in error_text


def _split_username_variants(username: str) -> tuple[str, str]:
    """Return full and short username variants for directory searches."""
    full_username = username.strip()
    normalized = full_username

    if "\\" in normalized:
        normalized = normalized.split("\\", 1)[1]

    short_username = normalized.split("@", 1)[0].strip()
    return full_username, short_username


def _build_default_user_search_filters(username: str) -> list[str]:
    """Build broad LDAP/AD-compatible filter candidates for a username."""
    full_username, short_username = _split_username_variants(username)
    filters: list[str] = []

    def add_filter(attr_name: str, value: str) -> None:
        if not value:
            return
        filter_value = f"({attr_name}={escape_filter_chars(value)})"
        if filter_value not in filters:
            filters.append(filter_value)

    # LDAP-first attributes, followed by AD-specific attributes.
    add_filter("uid", short_username)
    add_filter("mail", full_username)
    add_filter("mailPrimaryAddress", full_username)
    add_filter("mailAlternativeAddress", full_username)
    add_filter("cn", short_username)
    add_filter("sAMAccountName", short_username)
    add_filter("userPrincipalName", full_username)
    return filters


def _build_default_user_search_attributes() -> list[str]:
    """Return ordered fallback LDAP/AD attributes used for user lookup."""
    return [
        "uid",
        "mail",
        "mailPrimaryAddress",
        "mailAlternativeAddress",
        "cn",
        "sAMAccountName",
        "userPrincipalName",
    ]


def _build_ldap_typeahead_filters(query: str) -> list[str]:
    """Build ordered LDAP filters for typeahead across common uid attributes."""
    full_query, short_query = _split_username_variants(query)
    filters: list[str] = []
    attributes = _build_default_user_search_attributes()

    def add_filter(attr_name: str, value: str, *, contains: bool) -> None:
        if not value:
            return
        escaped = escape_filter_chars(value)
        rendered = f"({attr_name}=*{escaped}*)" if contains else f"({attr_name}={escaped}*)"
        if rendered not in filters:
            filters.append(rendered)

    for value in (short_query, full_query):
        for attr_name in attributes:
            add_filter(attr_name, value, contains=False)

    for value in (short_query, full_query):
        for attr_name in attributes:
            add_filter(attr_name, value, contains=True)

    return filters


def _get_first_entry_attribute_value(entry: Any, *attribute_names: str) -> str | None:
    """Return the first populated LDAP entry attribute value as a string."""
    for attribute_name in attribute_names:
        if not hasattr(entry, attribute_name):
            continue

        attribute_value = getattr(entry, attribute_name)
        if attribute_value:
            return str(attribute_value)

    return None


def _format_ldap_group_entry(entry: Any) -> dict[str, str]:
    """Format an LDAP group entry for API/UI discovery responses."""
    dn = str(entry.entry_dn)
    name = _get_first_entry_attribute_value(entry, "cn") or dn.split(",")[0].replace("CN=", "")
    group = {"dn": dn, "name": name}
    display_name = _get_first_entry_attribute_value(entry, "displayName", "display_name")
    if display_name:
        group["display_name"] = display_name
    return group


def _get_user_entry_search_attributes() -> list[str]:
    """Return LDAP attributes needed for user lookup and role checks."""
    # ``+`` asks LDAP servers for operational attributes, notably entryUUID.
    # AD returns objectGUID through ``*``. Avoid explicitly naming either
    # schema-specific attribute: strict LDAP servers reject unknown names.
    return ["*", "+", "memberOf"]


def _build_user_search_filters(configured_filter: str, username: str) -> list[str]:
    """Build ordered filter candidates from configured filter + safe fallbacks."""
    filters: list[str] = []

    if configured_filter:
        full_username, short_username = _split_username_variants(username)
        rendered_full = configured_filter.replace("{username}", escape_filter_chars(full_username))
        filters.append(rendered_full)

        if "{username}" in configured_filter and short_username != full_username:
            rendered_short = configured_filter.replace("{username}", escape_filter_chars(short_username))
            if rendered_short not in filters:
                filters.append(rendered_short)

    for fallback_filter in _build_default_user_search_filters(username):
        if fallback_filter not in filters:
            filters.append(fallback_filter)

    return filters


def _compatible_ldap_search_attributes(attributes: list[str]) -> list[str]:
    """Drop operational-attribute requests for directories that reject them."""
    return [attribute for attribute in attributes if attribute != "+"]


def _search_with_attribute_fallback(
    conn: Connection,
    *,
    search_base: str,
    search_filter: str,
    search_scope: Any,
    attributes: list[str],
    size_limit: int | None = None,
) -> bool:
    """Search with operational attributes, then retry compatibly if unsupported."""
    kwargs: dict[str, Any] = {
        "search_base": search_base,
        "search_filter": search_filter,
        "search_scope": search_scope,
        "attributes": attributes,
    }
    if size_limit is not None:
        kwargs["size_limit"] = size_limit
    try:
        return bool(conn.search(**kwargs))
    except LDAPException as error:
        compatible_attributes = _compatible_ldap_search_attributes(attributes)
        if not _is_invalid_attribute_error(error) or compatible_attributes == attributes:
            raise
        kwargs["attributes"] = compatible_attributes
        return bool(conn.search(**kwargs))


def _search_first_matching_entry(
    conn: Connection,
    search_base: str,
    search_filters: list[str],
    attributes: list[str],
    context: str,
    strict: bool = False,
) -> Optional[Any]:
    """Try search filters in order and return first matching LDAP entry."""
    retained_error: LDAPException | None = None
    for search_filter in search_filters:
        try:
            search_succeeded = _search_with_attribute_fallback(
                conn,
                search_base=search_base,
                search_filter=search_filter,
                search_scope=SUBTREE,
                attributes=attributes,
            )
            if not search_succeeded:
                result = getattr(conn, "result", {}) or {}
                result_code = result.get("result") if isinstance(result, dict) else None
                if result_code not in (None, 0):
                    if result_code == 32:
                        raise LDAPNoSuchObjectResult(
                            result=32,
                            description=str(result.get("description", "noSuchObject")),
                            dn=str(result.get("dn", "")),
                            message=str(result.get("message", "")),
                            response_type="searchResDone",
                        )
                    raise LDAPException("LDAP search returned an operational failure")
            if conn.entries:
                return conn.entries[0]
        except LDAPException as e:
            if _is_invalid_attribute_error(e):
                logger.debug(f"LDAP filter skipped in {context} due to unsupported attribute: {search_filter} ({e})")
                continue

            logger.debug(
                "LDAP search failed context=%s exception_type=%s ldap_result=%s",
                context,
                type(e).__name__,
                _ldap_result_code(e),
            )
            retained_error = e

    if strict and retained_error is not None:
        raise retained_error
    return None


def _ldap_entry_identity_key(user_entry: Any) -> str | None:
    """Return a canonical immutable LDAP identity key when the server exposes one."""

    def attribute_value(attribute_name: str) -> Any:
        if not hasattr(user_entry, attribute_name):
            return None
        attribute = getattr(user_entry, attribute_name)
        raw_values = getattr(attribute, "raw_values", None)
        if raw_values:
            return raw_values[0]
        value = getattr(attribute, "value", attribute)
        if isinstance(value, (list, tuple)):
            return value[0] if value else None
        return value

    def parse_uuid(value: Any, *, little_endian_bytes: bool = False) -> str | None:
        if value is None:
            return None
        try:
            if isinstance(value, bytes):
                if little_endian_bytes and len(value) == 16:
                    return str(UUID(bytes_le=value))
                value = value.decode("ascii")
            return str(UUID(str(value).strip()))
        except (TypeError, ValueError, UnicodeDecodeError, AttributeError):
            return None

    entry_uuid = parse_uuid(attribute_value("entryUUID"))
    if entry_uuid:
        return f"entryuuid:{entry_uuid}"

    object_guid = parse_uuid(attribute_value("objectGUID"), little_endian_bytes=True)
    if object_guid:
        return f"objectguid:{object_guid}"
    return None


def _ldap_profile_from_entry(
    *,
    user_entry: Any,
    input_username: str,
    role: UserRole,
) -> AuthUserProfile:
    """Convert an LDAP entry into the provider-neutral profile projection."""
    ldap_username = input_username
    if hasattr(user_entry, "sAMAccountName") and user_entry.sAMAccountName:
        ldap_username = str(user_entry.sAMAccountName)
    elif hasattr(user_entry, "uid") and user_entry.uid:
        ldap_username = str(user_entry.uid)

    display_name = _get_first_entry_attribute_value(user_entry, "displayName", "cn")
    email = _get_first_entry_attribute_value(
        user_entry,
        "mail",
        "mailPrimaryAddress",
        "mailAlternativeAddress",
    )

    return AuthUserProfile(
        username=ldap_username,
        source_provider="ldap",
        source_id=str(user_entry.entry_dn),
        source_dn=str(user_entry.entry_dn),
        ldap_identity_key=_ldap_entry_identity_key(user_entry),
        display_name=display_name or ldap_username,
        email=email,
        role=role,
        groups=_entry_group_dns(user_entry),
    )


async def _sync_user_auth_groups(
    *,
    user_id: str,
    source_provider: AuthProvider,
    group_identifiers: list[str],
    expires_at: datetime | None,
) -> None:
    """Project provider group identifiers into generic AuthGroup memberships."""
    db = await get_db()
    now = datetime.now(timezone.utc)
    group_ids: list[str] = []

    for identifier in group_identifiers:
        normalized_identifier = str(identifier or "").strip()
        if not normalized_identifier:
            continue
        source_provider_value = _provider_value(source_provider)
        key = _group_key(source_provider_value, normalized_identifier)
        create_data: types.AuthGroupCreateInput = {
            "key": key,
            "displayName": _display_name_from_group_identifier(normalized_identifier),
            "provider": source_provider,
            "sourceId": normalized_identifier,
            "sourceDn": (normalized_identifier if source_provider_value == "ldap" else None),
        }
        update_data: types.AuthGroupUpdateInput = {
            "displayName": _display_name_from_group_identifier(normalized_identifier),
            "sourceId": normalized_identifier,
            "sourceDn": (normalized_identifier if source_provider_value == "ldap" else None),
        }
        if source_provider_value == "ldap":
            ldap_config = await get_ldap_config()
            normalized_dn = normalized_identifier.casefold()
            admin_group_dns = _normalized_group_dns(getattr(ldap_config, "adminGroupDns", []))
            user_group_dns = _normalized_group_dns(getattr(ldap_config, "userGroupDns", []))
            create_data["role"] = UserRole.admin if normalized_dn in admin_group_dns else None
            create_data["isLogonGroup"] = normalized_dn in user_group_dns
            update_data["role"] = UserRole.admin if normalized_dn in admin_group_dns else None
            update_data["isLogonGroup"] = normalized_dn in user_group_dns
        group = await db.authgroup.upsert(
            where={"key": key},
            data={
                "create": create_data,
                "update": update_data,
            },
        )
        group_ids.append(group.id)
        await db.authgroupmembership.upsert(
            where={"userId_groupId": {"userId": user_id, "groupId": group.id}},
            data={
                "create": {
                    "userId": user_id,
                    "groupId": group.id,
                    "sourceProvider": source_provider,
                    "sourceSyncedAt": now,
                    "expiresAt": expires_at,
                },
                "update": {
                    "sourceProvider": source_provider,
                    "sourceSyncedAt": now,
                    "expiresAt": expires_at,
                },
            },
        )

    existing = await db.authgroupmembership.find_many(where={"userId": user_id, "sourceProvider": source_provider})
    keep_group_ids = set(group_ids)
    for membership in existing:
        if membership.groupId not in keep_group_ids:
            await db.authgroupmembership.delete(where={"id": membership.id})


async def _apply_local_group_role(user: Any, base_role: UserRole) -> UserRole:
    """Apply local managed group role grants to a user's provider-derived role."""
    db = await get_db()
    memberships = await db.authgroupmembership.find_many(where={"userId": user.id, "sourceProvider": AuthProvider.local_managed})
    if not memberships:
        return base_role

    for membership in memberships:
        group = await db.authgroup.find_unique(where={"id": membership.groupId})
        if group and _provider_value(group.provider) == "local_managed" and group.role == UserRole.admin:
            return UserRole.admin
    return base_role


async def resolve_user_effective_role(
    user: Any,
    *,
    auth_config: AuthProviderConfigData | None = None,
) -> UserRole:
    """Resolve a user's effective role from provider state plus local groups."""
    config = auth_config or await get_auth_provider_config()
    if config.manual_role_override_wins and getattr(user, "roleManuallySet", False):
        return UserRole.admin if user.role == UserRole.admin else UserRole.user

    provider = _provider_value(getattr(user, "authProvider", None))
    base_role = UserRole.user
    if provider == "ldap" and getattr(user, "ldapDn", None):
        resolved_role, _error = await resolve_ldap_role_for_user_dn(
            user.ldapDn,
            ldap_username_hint=getattr(user, "username", None),
        )
        base_role = resolved_role or UserRole.user

    return await _apply_local_group_role(user, base_role)


async def recompute_user_effective_role(user_id: str) -> Any | None:
    """Persist the current effective role for one user and return the user."""
    db = await get_db()
    user = await db.user.find_unique(where={"id": user_id})
    if not user:
        return None

    effective_role = await resolve_user_effective_role(user)
    if effective_role != user.role:
        return await db.user.update(
            where={"id": user.id},
            data={"role": effective_role},
        )
    return user


async def recompute_auth_group_member_roles(group_id: str) -> None:
    """Recompute roles for every current member of an auth group."""
    db = await get_db()
    memberships = await db.authgroupmembership.find_many(where={"groupId": group_id})
    user_ids = sorted({membership.userId for membership in memberships})
    for user_id in user_ids:
        await recompute_user_effective_role(user_id)


async def _passes_local_logon_gate(user: Any) -> bool:
    """Return whether a local managed user is in a required logon gate group."""
    db = await get_db()
    gate_groups = await db.authgroup.find_many(where={"provider": AuthProvider.local_managed, "isLogonGroup": True})
    if not gate_groups:
        return True

    memberships = await db.authgroupmembership.find_many(where={"userId": user.id, "sourceProvider": AuthProvider.local_managed})
    gate_group_ids = {group.id for group in gate_groups}
    return any(membership.groupId in gate_group_ids for membership in memberships)


def _normalized_group_dns(values: list[str] | None) -> set[str]:
    return {str(value).strip().casefold() for value in (values or []) if str(value).strip()}


class LdapIdentityResolutionError(RuntimeError):
    """LDAP profile cannot be safely associated with one local user."""


def _folded_ldap_value(value: str | None) -> str:
    return str(value or "").strip().casefold()


def _is_ldap_user(user: Any) -> bool:
    return _provider_value(getattr(user, "authProvider", None)) == AuthProvider.ldap.value


async def _resolve_ldap_profile_user(profile: AuthUserProfile, *, db: Any) -> Any | None:
    """Resolve an LDAP profile without ever converting a local account to LDAP.

    The immutable directory key is authoritative.  Rows which predate that key
    may only be attached through an unambiguous, case-folded username *and*
    matching DN.  This deliberately fails closed rather than guessing when old
    records or local account names conflict.
    """
    if profile.source_provider != "ldap":
        return None

    folded_username = _folded_ldap_value(profile.username)
    if not folded_username:
        raise LdapIdentityResolutionError("LDAP profile has no username")

    username_matches = await db.user.find_many(where={"username": {"equals": profile.username, "mode": "insensitive"}})
    local_matches = [user for user in username_matches if not _is_ldap_user(user)]
    if local_matches:
        raise LdapIdentityResolutionError("LDAP username conflicts with a local account")

    identity_match = None
    if profile.ldap_identity_key:
        identity_match = await db.user.find_unique(where={"ldapIdentityKey": profile.ldap_identity_key})
        if identity_match is not None:
            if not _is_ldap_user(identity_match):
                raise LdapIdentityResolutionError("LDAP identity key conflicts with a local account")
            if any(user.id != identity_match.id for user in username_matches):
                raise LdapIdentityResolutionError("LDAP username is ambiguous")
            return identity_match

    ldap_matches = [user for user in username_matches if _is_ldap_user(user)]
    if not ldap_matches:
        return None
    if len(ldap_matches) != 1:
        raise LdapIdentityResolutionError("LDAP username is ambiguous")

    legacy_user = ldap_matches[0]
    existing_identity_key = getattr(legacy_user, "ldapIdentityKey", None)
    if existing_identity_key:
        raise LdapIdentityResolutionError("LDAP immutable identity does not match")

    stored_dn = _folded_ldap_value(getattr(legacy_user, "ldapDn", None))
    profile_dn = _folded_ldap_value(profile.source_dn)
    if not stored_dn or not profile_dn or stored_dn != profile_dn:
        raise LdapIdentityResolutionError("LDAP legacy identity DN does not match")
    return legacy_user


async def _claim_legacy_ldap_identity_key(*, db: Any, user: Any, profile: AuthUserProfile) -> bool:
    """Atomically attach a key to a legacy row without overwriting a race winner."""
    if not profile.ldap_identity_key or getattr(user, "ldapIdentityKey", None):
        return True
    result = await db.user.update_many(
        where={"id": user.id, "ldapIdentityKey": None},
        data={"ldapIdentityKey": profile.ldap_identity_key},
    )
    return int(result) == 1


async def _upsert_provider_user_profile(
    profile: AuthUserProfile,
    *,
    provider: AuthProvider,
    password_hash: str | None = None,
    mark_login: bool = True,
) -> Any:
    """Create/update a user record from a provider-neutral identity projection."""
    db = await get_db()
    auth_config = await get_auth_provider_config()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=auth_config.cache_ttl_minutes)
    role = UserRole.admin if profile.role == "admin" else UserRole.user
    update_data: types.UserUpdateInput = {
        "authProvider": provider,
        "ldapDn": profile.source_dn if provider == AuthProvider.ldap else None,
        "sourceProvider": provider,
        "sourceId": profile.source_id,
        "email": profile.email,
        "displayName": profile.display_name,
        "cachedGroups": Json(profile.groups),
        "sourceSyncedAt": now,
        "sourceExpiresAt": expires_at,
    }
    if provider == AuthProvider.ldap and profile.ldap_identity_key:
        update_data["ldapIdentityKey"] = profile.ldap_identity_key  # type: ignore[typeddict-unknown-key]
    if mark_login:
        update_data["lastLoginAt"] = now
    if password_hash is not None:
        update_data["passwordHash"] = password_hash

    user = None
    for attempt in range(2):
        existing_user = (
            await _resolve_ldap_profile_user(profile, db=db)
            if provider == AuthProvider.ldap
            else await db.user.find_unique(where={"username": profile.username})
        )
        try:
            if existing_user:
                if provider == AuthProvider.ldap and not await _claim_legacy_ldap_identity_key(
                    db=db,
                    user=existing_user,
                    profile=profile,
                ):
                    continue
                if provider == AuthProvider.ldap:
                    update_data["username"] = profile.username
                if not (auth_config.manual_role_override_wins and existing_user.roleManuallySet):
                    update_data["role"] = await _apply_local_group_role(existing_user, role)
                user = await db.user.update(where={"id": existing_user.id}, data=update_data)
            else:
                create_data: types.UserCreateInput = {
                    "username": profile.username,
                    "authProvider": provider,
                    "ldapDn": profile.source_dn if provider == AuthProvider.ldap else None,
                    "sourceProvider": provider,
                    "sourceId": profile.source_id,
                    "email": profile.email,
                    "displayName": profile.display_name,
                    "cachedGroups": Json(profile.groups),
                    "sourceSyncedAt": now,
                    "sourceExpiresAt": expires_at,
                    "role": role,
                }
                if provider == AuthProvider.ldap and profile.ldap_identity_key:
                    create_data["ldapIdentityKey"] = profile.ldap_identity_key  # type: ignore[typeddict-unknown-key]
                if mark_login:
                    create_data["lastLoginAt"] = now
                if password_hash is not None:
                    create_data["passwordHash"] = password_hash
                user = await db.user.create(data=create_data)
            break
        except UniqueViolationError as exc:
            if attempt:
                raise LdapIdentityResolutionError("LDAP identity changed concurrently") from exc

    if user is None:
        raise RuntimeError("Failed to upsert user profile")

    await _sync_user_auth_groups(
        user_id=user.id,
        source_provider=provider,
        group_identifiers=profile.groups,
        expires_at=expires_at,
    )

    if not (auth_config.manual_role_override_wins and user.roleManuallySet):
        effective_role = await _apply_local_group_role(user, user.role)
        if effective_role != user.role:
            user = await db.user.update(
                where={"id": user.id},
                data={"role": effective_role},
            )
            if user is None:
                raise RuntimeError("Failed to update user role")

    await _record_auth_sync_event(
        username=profile.username,
        source_provider=provider,
        action="upsert_profile",
        status="success",
        user_id=user.id,
    )
    return user


async def _mark_existing_ldap_login(profile: AuthUserProfile) -> Any | None:
    """Record a non-lazy LDAP login while still enforcing identity resolution."""
    db = await get_db()
    for attempt in range(2):
        user = await _resolve_ldap_profile_user(profile, db=db)
        if user is None:
            return None
        try:
            if not await _claim_legacy_ldap_identity_key(db=db, user=user, profile=profile):
                continue
            update_data: types.UserUpdateInput = {
                "username": profile.username,
                "lastLoginAt": datetime.now(timezone.utc),
            }
            if profile.ldap_identity_key:
                update_data["ldapIdentityKey"] = profile.ldap_identity_key  # type: ignore[typeddict-unknown-key]
            return await db.user.update(where={"id": user.id}, data=update_data)
        except UniqueViolationError as exc:
            if attempt:
                raise LdapIdentityResolutionError("LDAP identity changed concurrently") from exc
    return None


def _discover_ldap_structure_sync(
    server_url: str,
    bind_dn: str,
    bind_password: str,
    allow_self_signed: bool = False,
) -> LdapDiscoveryResult:
    """
    Synchronous LDAP discovery - runs in executor.

    This is the blocking part that must run in a thread pool.
    """
    conn = _get_ldap_connection(server_url, bind_dn, bind_password, allow_self_signed)
    if not conn:
        return LdapDiscoveryResult(success=False, error="Failed to connect to LDAP server")

    try:
        # Get base DN from server info
        base_dn = ""
        if conn.server.info and conn.server.info.naming_contexts:
            # Use the first naming context as base DN
            base_dn = str(conn.server.info.naming_contexts[0])
        elif conn.server.info and conn.server.info.other:
            # Try rootDomainNamingContext for AD
            root_nc = conn.server.info.other.get("rootDomainNamingContext")
            if root_nc:
                base_dn = str(root_nc[0])

        if not base_dn:
            return LdapDiscoveryResult(success=False, error="Could not determine base DN")

        # Discover user OUs and containers
        ous_and_containers: list[str] = []

        # Search for organizational units
        try:
            conn.search(
                search_base=base_dn,
                search_filter="(objectClass=organizationalUnit)",
                search_scope=SUBTREE,
                attributes=["distinguishedName", "ou"],
            )
            for entry in conn.entries:
                ous_and_containers.append(str(entry.entry_dn))
        except LDAPException as e:
            logger.debug(f"OU search failed (may not be supported): {e}")

        # Also check for CN=Users container (common in AD, may not exist on OpenLDAP)
        try:
            conn.search(
                search_base=base_dn,
                search_filter="(&(objectClass=container)(cn=Users))",
                search_scope=SUBTREE,
                attributes=["distinguishedName"],
            )
            for entry in conn.entries:
                dn = str(entry.entry_dn)
                if dn not in ous_and_containers:
                    ous_and_containers.append(dn)
        except LDAPException as e:
            # container objectClass doesn't exist on OpenLDAP/UCS - this is expected
            logger.debug(f"Container search failed (may not be supported): {e}")

        # Sort by DN depth (fewer components = higher in hierarchy)
        # This creates a tree-like order: DC=..., then OU=...,DC=..., etc.
        def dn_depth(dn: str) -> tuple[int, str]:
            """Return (depth, dn) for sorting - fewer commas = higher level."""
            return (dn.count(","), dn.lower())

        ous_and_containers.sort(key=dn_depth)

        # Always include the base DN as the first/top-level option
        user_ous: list[str] = [base_dn]
        for dn in ous_and_containers:
            if dn != base_dn and dn not in user_ous:
                user_ous.append(dn)

        # Discover groups - search each objectClass separately to handle servers
        # that don't support all objectClasses (AD uses 'group', OpenLDAP uses
        # 'groupOfNames'/'groupOfUniqueNames', POSIX systems use 'posixGroup')
        groups = []
        seen_dns: set[str] = set()

        # List of group objectClasses to try - each searched separately
        # to avoid "invalid class in objectClass" errors on servers that
        # don't have a particular schema
        group_classes = [
            "group",  # Active Directory
            "groupOfNames",  # Standard LDAP
            "groupOfUniqueNames",  # Standard LDAP variant
            "posixGroup",  # POSIX/Unix
        ]

        for obj_class in group_classes:
            try:
                conn.search(
                    search_base=base_dn,
                    search_filter=f"(objectClass={obj_class})",
                    search_scope=SUBTREE,
                    attributes=["distinguishedName", "cn", "displayName"],
                    size_limit=200,  # Limit per search to avoid timeouts
                )
                for entry in conn.entries:
                    dn = str(entry.entry_dn)
                    if dn not in seen_dns:
                        seen_dns.add(dn)
                        groups.append(_format_ldap_group_entry(entry))
            except LDAPException as e:
                # This objectClass doesn't exist on this server - expected
                logger.debug(f"Group search for {obj_class} failed: {e}")

        conn.unbind()

        return LdapDiscoveryResult(
            success=True,
            base_dn=base_dn,
            user_ous=user_ous[:100],  # Limit to 100 for larger directories
            groups=groups[:200],  # Limit to 200
        )

    except LDAPException as e:
        logger.error(f"LDAP discovery error: {e}")
        return LdapDiscoveryResult(success=False, error=str(e))
    finally:
        if conn.bound:
            conn.unbind()


async def discover_ldap_structure(
    server_url: str,
    bind_dn: str,
    bind_password: str,
    allow_self_signed: bool = False,
) -> LdapDiscoveryResult:
    """
    Discover LDAP structure: base DN, user OUs, and groups.

    This auto-discovers the LDAP structure so users don't need to manually
    configure search bases and filters.

    Uses asyncio executor with timeout to prevent blocking the event loop.
    """
    # Parse host and port from server URL for pre-check
    match = re.match(r"ldaps?://([^:]+)(?::(\d+))?", server_url)
    if not match:
        return LdapDiscoveryResult(success=False, error="Invalid LDAP server URL")

    host = match.group(1)
    default_port = 636 if server_url.startswith("ldaps://") else 389
    port = int(match.group(2)) if match.group(2) else default_port

    # Quick socket check to fail fast if server is unreachable
    try:
        _reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5.0)
        writer.close()
        await writer.wait_closed()
    except asyncio.TimeoutError:
        return LdapDiscoveryResult(success=False, error=f"Connection timeout to {host}:{port}")
    except ConnectionRefusedError:
        return LdapDiscoveryResult(success=False, error=f"Connection refused: {host}:{port}")
    except OSError as e:
        return LdapDiscoveryResult(success=False, error=f"Cannot reach {host}:{port}: {e}")

    # Run blocking LDAP discovery in executor with timeout
    try:
        loop = asyncio.get_event_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                lambda: _discover_ldap_structure_sync(server_url, bind_dn, bind_password, allow_self_signed),
            ),
            timeout=15.0,  # 15 second timeout for full discovery
        )
        return result
    except asyncio.TimeoutError:
        return LdapDiscoveryResult(success=False, error="LDAP discovery timed out (15s)")


class BindDnLookupResult(BaseModel):
    """Result of bind DN lookup."""

    success: bool
    bind_dn: Optional[str] = None
    display_name: Optional[str] = None
    error: Optional[str] = None


async def lookup_bind_dn(
    server_url: str,
    username: str,
    password: str,
) -> BindDnLookupResult:
    """
    Look up the full DN for a user given their username.

    This attempts to bind with the username directly (works for AD UPN and
    domain\\username formats), and then tries directory searches using
    LDAP/AD-compatible filters.
    """
    try:
        # Parse server URL
        use_ssl = server_url.startswith("ldaps://")
        server = Server(server_url, get_info=ALL, use_ssl=use_ssl)

        # First, try direct bind with username (AD supports this)
        # Try formats: username@domain, domain\username, or just username
        auto_bind = AUTO_BIND_TLS_BEFORE_BIND if use_ssl else AUTO_BIND_NO_TLS

        # Attempt 1: Direct bind (works if username is already a DN or AD-style)
        try:
            conn = Connection(
                server,
                user=username,
                password=password,
                auto_bind=auto_bind,
                raise_exceptions=True,
            )
            # If we get here, bind succeeded - now find the actual DN
            if conn.extend.standard.who_am_i():
                who = conn.extend.standard.who_am_i()
                # Response is like "u:DOMAIN\username" or "dn:CN=..."
                if who and who.startswith("dn:"):
                    bind_dn = who[3:]
                    conn.unbind()
                    return BindDnLookupResult(success=True, bind_dn=bind_dn)

            # Search for our own entry with compatibility fallback filters.
            entry = _search_first_matching_entry(
                conn=conn,
                search_base="",
                search_filters=_build_user_search_filters("", username),
                attributes=["*"],
                context="bind DN lookup (direct bind)",
            )
            if entry:
                bind_dn = str(entry.entry_dn)
                display_name = str(entry.displayName) if hasattr(entry, "displayName") and entry.displayName else None
                conn.unbind()
                return BindDnLookupResult(success=True, bind_dn=bind_dn, display_name=display_name)

            conn.unbind()
        except LDAPBindError:
            pass  # Direct bind failed, will try other methods
        except LDAPException as e:
            logger.debug(f"Direct bind attempt failed: {e}")

        # Attempt 2: Try with rootDSE to get base DN, then search
        try:
            # Connect without binding to get server info
            conn = Connection(server, auto_bind=auto_bind)
            base_dn = ""
            if conn.server.info and conn.server.info.naming_contexts:
                base_dn = str(conn.server.info.naming_contexts[0])

            if base_dn:
                # Now try to bind with username and search
                conn.rebind(user=username, password=password)
                entry = _search_first_matching_entry(
                    conn=conn,
                    search_base=base_dn,
                    search_filters=_build_user_search_filters("", username),
                    attributes=["*"],
                    context="bind DN lookup (base DN)",
                )
                if entry:
                    bind_dn = str(entry.entry_dn)
                    display_name = str(entry.displayName) if hasattr(entry, "displayName") and entry.displayName else None
                    conn.unbind()
                    return BindDnLookupResult(success=True, bind_dn=bind_dn, display_name=display_name)
            conn.unbind()
        except LDAPException as e:
            logger.debug(f"Base DN search attempt failed: {e}")

        return BindDnLookupResult(
            success=False,
            error="Could not discover bind DN. Please enter the full DN manually.",
        )

    except LDAPException as e:
        logger.error(f"Bind DN lookup error: {e}")
        return BindDnLookupResult(success=False, error=str(e))


async def authenticate_ldap(username: str, password: str) -> AuthResult:
    """
    Authenticate user against LDAP.

    Steps:
    1. Bind with service account
    2. Search for user by configured filter + LDAP/AD fallback attributes
    3. Attempt bind with user's credentials
    4. Check group membership for role assignment
    5. Sync user to database
    """
    ldap_config = await get_ldap_config()

    if not ldap_config.serverUrl or not ldap_config.bindDn:
        return _ldap_failure(AuthFailureCode.NOT_CONFIGURED, phase="configuration")

    conn: Connection | None = None
    try:
        # Decrypt bind password if encrypted and establish the legacy service connection.
        bind_password = decrypt_secret(ldap_config.bindPassword)
        conn = _get_ldap_connection(
            ldap_config.serverUrl,
            ldap_config.bindDn,
            bind_password,
            ldap_config.allowSelfSigned,
        )
        if not conn:
            return _ldap_failure(AuthFailureCode.DIRECTORY_UNAVAILABLE, phase="service_bind")

        # Build search base
        search_base = ldap_config.userSearchBase or ldap_config.baseDn
        if not search_base:
            return _ldap_failure(AuthFailureCode.DIRECTORY_CONFIGURATION_ERROR, phase="lookup")

        search_filters = _build_user_search_filters(
            ldap_config.userSearchFilter or "(uid={username})",
            username,
        )
        user_entry = _search_first_matching_entry(
            conn=conn,
            search_base=search_base,
            search_filters=search_filters,
            attributes=_get_user_entry_search_attributes(),
            context="LDAP authentication",
            strict=True,
        )

        if not user_entry:
            return _ldap_failure(AuthFailureCode.INVALID_CREDENTIALS, phase="lookup")

        user_dn = str(user_entry.entry_dn)

        conn.unbind()

        # Verify user's password by binding as the user
        bind_failure = _bind_ldap_user(ldap_config.serverUrl, user_dn, password, ldap_config.allowSelfSigned)
        if bind_failure is not None:
            return _ldap_failure(bind_failure, phase="user_bind")

        # Determine role based on group membership
        try:
            role = _determine_ldap_role_for_entry(
                ldap_config=ldap_config,
                bind_password=bind_password,
                user_entry=user_entry,
                ldap_username=username,
                strict=True,
            )
        except ValueError:
            logger.warning(f"User {username} not in authorized group. required userGroupDns={ldap_config.userGroupDns}")
            return _ldap_failure(AuthFailureCode.ACCESS_DENIED, phase="group_check")

        profile = _ldap_profile_from_entry(
            user_entry=user_entry,
            input_username=username,
            role=role,
        )

        # Sync user to database as a short-lived LDAP cache projection.
        auth_config = await get_auth_provider_config()
        if auth_config.ldap_lazy_sync_enabled:
            user = await _upsert_provider_user_profile(
                profile,
                provider=AuthProvider.ldap,
                mark_login=True,
            )
        else:
            user = await _mark_existing_ldap_login(profile)
            if user is None:
                user = await _upsert_provider_user_profile(
                    profile,
                    provider=AuthProvider.ldap,
                    mark_login=True,
                )

        if not user:
            return _ldap_failure(AuthFailureCode.INTERNAL_ERROR, phase="sync")

        return AuthResult(
            success=True,
            user_id=user.id,
            username=user.username,
            display_name=user.displayName,
            email=user.email,
            role=user.role,
        )

    except LdapIdentityResolutionError as exc:
        logger.warning(f"LDAP identity resolution rejected for {username}: {exc}")
        return _ldap_failure(AuthFailureCode.IDENTITY_CONFLICT, phase="sync")
    except LDAPException as exc:
        return _ldap_failure(classify_directory_failure(exc), phase="directory", exc=exc)
    except Exception as exc:
        return _ldap_failure(AuthFailureCode.INTERNAL_ERROR, phase="internal", exc=exc)
    finally:
        if conn is not None and conn.bound:
            try:
                conn.unbind()
            except Exception:
                pass


async def refresh_ldap_user_groups_if_expired(user_id: str) -> bool:
    """Refresh expired LDAP memberships without granting access on failure."""
    try:
        db = await get_db()
        user = await db.user.find_unique(where={"id": user_id})
        if not user or _provider_value(user.authProvider) != "ldap":
            return False
        now = datetime.now(timezone.utc)
        expires = user.sourceExpiresAt
        if expires is not None and expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        expired_membership = await db.authgroupmembership.find_first(where={"userId": user_id, "sourceProvider": AuthProvider.ldap, "expiresAt": {"lte": now}})
        if (expires is None or expires > now) and not expired_membership:
            return False
        ldap_config = await get_ldap_config()
        if not ldap_config.serverUrl or not ldap_config.bindDn:
            return False
        profile = await search_ldap_user_profile(user.username)
        if profile is None:
            return False
        if user.ldapDn and (not profile.source_dn or user.ldapDn.casefold() != profile.source_dn.casefold()):
            return False
        config = await get_auth_provider_config()
        expires_at = now + timedelta(minutes=config.cache_ttl_minutes)
        await _sync_user_auth_groups(user_id=user_id, source_provider=AuthProvider.ldap, group_identifiers=profile.groups, expires_at=expires_at)
        await db.user.update(
            where={"id": user_id},
            data={"cachedGroups": Json(list(profile.groups)), "sourceSyncedAt": now, "sourceExpiresAt": expires_at},
        )
        return True
    except Exception as exc:
        logger.warning(f"LDAP group refresh failed for {user_id}: {exc}")
        return False


async def search_ldap_user_profile(username: str) -> AuthUserProfile | None:
    """Search LDAP for one user and return the provider-neutral profile."""
    ldap_config = await get_ldap_config()
    if not ldap_config.serverUrl or not ldap_config.bindDn:
        return None

    bind_password = decrypt_secret(ldap_config.bindPassword)
    conn = _get_ldap_connection(
        ldap_config.serverUrl,
        ldap_config.bindDn,
        bind_password,
        ldap_config.allowSelfSigned,
    )
    if not conn:
        return None

    try:
        search_base = ldap_config.userSearchBase or ldap_config.baseDn
        if not search_base:
            return None

        user_entry = _search_first_matching_entry(
            conn=conn,
            search_base=search_base,
            search_filters=_build_user_search_filters(
                ldap_config.userSearchFilter or "(uid={username})",
                username,
            ),
            attributes=_get_user_entry_search_attributes(),
            context="LDAP user search",
        )
        if not user_entry:
            return None

        role = _determine_ldap_role_for_entry(
            ldap_config=ldap_config,
            bind_password=bind_password,
            user_entry=user_entry,
            ldap_username=username,
        )
        return _ldap_profile_from_entry(
            user_entry=user_entry,
            input_username=username,
            role=role,
        )
    finally:
        if conn.bound:
            conn.unbind()


async def search_ldap_user_profiles(query: str, *, limit: int = 8) -> list[AuthUserProfile]:
    """Search LDAP for multiple user profiles for admin typeahead workflows."""
    ldap_config = await get_ldap_config()
    if not ldap_config.serverUrl or not ldap_config.bindDn:
        return []

    bind_password = decrypt_secret(ldap_config.bindPassword)
    conn = _get_ldap_connection(
        ldap_config.serverUrl,
        ldap_config.bindDn,
        bind_password,
        ldap_config.allowSelfSigned,
    )
    if not conn:
        return []

    try:
        search_base = ldap_config.userSearchBase or ldap_config.baseDn
        if not search_base:
            return []

        safe_limit = max(1, min(int(limit), 25))
        entries_by_dn: dict[str, Any] = {}

        for search_filter in _build_ldap_typeahead_filters(query):
            try:
                _search_with_attribute_fallback(
                    conn,
                    search_base=search_base,
                    search_filter=search_filter,
                    search_scope=SUBTREE,
                    attributes=_get_user_entry_search_attributes(),
                    size_limit=max(safe_limit * 3, 20),
                )
            except LDAPException as e:
                if _is_invalid_attribute_error(e):
                    logger.debug(f"LDAP typeahead filter skipped due to unsupported attribute: {search_filter} ({e})")
                    continue
                logger.debug(f"LDAP typeahead search failed for filter {search_filter}: {e}")
                continue

            for entry in conn.entries:
                dn = str(entry.entry_dn)
                if dn not in entries_by_dn:
                    entries_by_dn[dn] = entry
                if len(entries_by_dn) >= safe_limit:
                    break

            if len(entries_by_dn) >= safe_limit:
                break

        profiles: list[AuthUserProfile] = []
        for entry in entries_by_dn.values():
            try:
                role = _determine_ldap_role_for_entry(
                    ldap_config=ldap_config,
                    bind_password=bind_password,
                    user_entry=entry,
                    ldap_username=query,
                )
            except ValueError:
                # Skip users outside configured authorization group constraints.
                continue

            profiles.append(
                _ldap_profile_from_entry(
                    user_entry=entry,
                    input_username=query,
                    role=role,
                )
            )
            if len(profiles) >= safe_limit:
                break

        return profiles
    finally:
        if conn.bound:
            conn.unbind()


async def import_ldap_user_profile(username: str) -> Any | None:
    """Import one LDAP identity into the local user cache without storing a password."""
    profile = await search_ldap_user_profile(username)
    if profile is None:
        return None
    return await _upsert_provider_user_profile(
        profile,
        provider=AuthProvider.ldap,
        mark_login=False,
    )


def _determine_ldap_role_for_entry(
    *,
    ldap_config: Any,
    bind_password: str,
    user_entry: Any,
    ldap_username: str,
    strict: bool = False,
) -> UserRole:
    """Resolve LDAP role for a user entry using configured group mappings."""
    role: UserRole = UserRole.user
    admin_group_dns = [dn for dn in (getattr(ldap_config, "adminGroupDns", []) or []) if str(dn).strip()]
    user_group_dns = [dn for dn in (getattr(ldap_config, "userGroupDns", []) or []) if str(dn).strip()]

    def is_member_of_group(group_dn: str, *, require_verification: bool) -> bool:
        return _ldap_entry_has_group_dn(
            user_entry=user_entry,
            group_dn=group_dn,
            ldap_config=ldap_config,
            bind_password=bind_password,
            strict=strict and require_verification,
        )

    def has_any_group(group_dns: list[str], *, require_verification: bool) -> bool:
        retained_error: LDAPException | None = None
        for group_dn in group_dns:
            try:
                if is_member_of_group(group_dn, require_verification=require_verification):
                    return True
            except LDAPException as exc:
                if not strict:
                    raise
                retained_error = exc
        if strict and require_verification and retained_error is not None:
            raise retained_error
        return False

    member_of = _entry_group_dns(user_entry)
    primary_group_id = _entry_primary_group_id(user_entry)

    logger.debug(
        f"Group membership check for {ldap_username}: "
        f"memberOf={member_of}, primaryGroupID={primary_group_id}, "
        f"adminGroupDns={admin_group_dns}, userGroupDns={user_group_dns}"
    )

    if user_group_dns and not has_any_group(user_group_dns, require_verification=True):
        raise ValueError("User not in authorized group")

    if has_any_group(admin_group_dns, require_verification=False):
        return UserRole.admin

    return role


async def resolve_ldap_role_for_user_dn(
    user_dn: str,
    *,
    ldap_username_hint: str | None = None,
) -> tuple[UserRole | None, str | None]:
    """Resolve current LDAP-derived role for a specific LDAP DN."""
    ldap_config = await get_ldap_config()
    if not ldap_config.serverUrl or not ldap_config.bindDn:
        return None, "LDAP not configured"

    bind_password = decrypt_secret(ldap_config.bindPassword)
    conn = _get_ldap_connection(
        ldap_config.serverUrl,
        ldap_config.bindDn,
        bind_password,
        ldap_config.allowSelfSigned,
    )
    if not conn:
        return None, "Failed to connect to LDAP server"

    try:
        _search_with_attribute_fallback(
            conn,
            search_base=user_dn,
            search_filter="(objectClass=*)",
            search_scope="BASE",
            attributes=_get_user_entry_search_attributes(),
        )
        if not conn.entries:
            return None, "User not found"

        user_entry = conn.entries[0]
        ldap_username = ldap_username_hint or user_dn
        if hasattr(user_entry, "sAMAccountName") and user_entry.sAMAccountName:
            ldap_username = str(user_entry.sAMAccountName)
        elif hasattr(user_entry, "uid") and user_entry.uid:
            ldap_username = str(user_entry.uid)

        try:
            role = _determine_ldap_role_for_entry(
                ldap_config=ldap_config,
                bind_password=bind_password,
                user_entry=user_entry,
                ldap_username=ldap_username,
            )
        except ValueError as exc:
            return None, str(exc)

        return role, None
    except LDAPException as e:
        logger.error(f"LDAP role resolution error for {user_dn}: {e}")
        return None, f"LDAP error: {str(e)}"
    finally:
        if conn.bound:
            conn.unbind()


async def ldap_user_is_member_of_group_strict(user_dn: str, group_dn: str) -> bool:
    """Live LDAP membership check that raises when membership cannot be verified.

    Returns True/False only when the directory answered authoritatively. Raises
    when LDAP is unconfigured, unreachable, or the search fails, so callers
    that must distinguish "not a member" from "unverifiable" can fail closed.
    """
    ldap_config = await get_ldap_config()
    if not ldap_config.serverUrl or not ldap_config.bindDn or not group_dn:
        raise RuntimeError("LDAP is not configured for group membership verification")

    bind_password = decrypt_secret(ldap_config.bindPassword)
    conn = _get_ldap_connection(
        ldap_config.serverUrl,
        ldap_config.bindDn,
        bind_password,
        ldap_config.allowSelfSigned,
    )
    if not conn:
        raise RuntimeError("Failed to connect to LDAP server")

    try:
        _search_with_attribute_fallback(
            conn,
            search_base=user_dn,
            search_filter="(objectClass=*)",
            search_scope="BASE",
            attributes=_get_user_entry_search_attributes(),
        )
        if not conn.entries:
            return False

        entry = conn.entries[0]
        return _ldap_entry_has_group_dn(
            user_entry=entry,
            group_dn=group_dn,
            ldap_config=ldap_config,
            bind_password=bind_password,
        )
    finally:
        if conn.bound:
            conn.unbind()


async def ldap_user_is_member_of_group(user_dn: str, group_dn: str) -> bool:
    """Check live LDAP membership for a user DN, including AD primary groups."""
    try:
        return await ldap_user_is_member_of_group_strict(user_dn, group_dn)
    except Exception as exc:
        logger.debug(f"LDAP membership check failed for {user_dn}: {exc}")
        return False


# =============================================================================
# Local Authentication (Fallback)
# =============================================================================


async def authenticate_local(username: str, password: str) -> AuthResult:
    """
    Authenticate against local admin account.

    The local admin username is prefixed with "local:" in the database
    to avoid collision with LDAP usernames.
    """
    # Check if local admin is configured
    if not settings.local_admin_password:
        return AuthResult(success=False, error="Local admin not configured")

    # Verify credentials
    if username != settings.local_admin_user or password != settings.local_admin_password:
        return AuthResult(success=False, error="Invalid credentials")

    # Internal username has "local:" prefix
    internal_username = f"local:{username}"

    # Sync local admin to database
    db = await get_db()
    existing_user = await db.user.find_unique(where={"username": internal_username})

    if existing_user:
        user = await db.user.update(
            where={"id": existing_user.id},
            data={"lastLoginAt": datetime.now(timezone.utc)},
        )
    else:
        user = await db.user.create(
            data={
                "username": internal_username,
                "authProvider": AuthProvider.local,
                "displayName": "Local Admin",
                "role": UserRole.admin,
                "lastLoginAt": datetime.now(timezone.utc),
            }
        )

    if not user:
        return AuthResult(success=False, error="Failed to sync user to database")

    return AuthResult(
        success=True,
        user_id=user.id,
        username=user.username,
        display_name=user.displayName,
        role="admin",
    )


async def authenticate_local_managed(username: str, password: str) -> AuthResult:
    """Authenticate an internally managed local user."""
    auth_config = await get_auth_provider_config()
    if not auth_config.local_users_enabled:
        return AuthResult(success=False, error="Internal users are disabled")

    db = await get_db()
    user = await db.user.find_unique(where={"username": username})
    if not user or _provider_value(user.authProvider) != "local_managed":
        return AuthResult(success=False, error="Invalid credentials")

    if not verify_local_password(password, getattr(user, "passwordHash", None)):
        return AuthResult(success=False, error="Invalid credentials")

    if not await _passes_local_logon_gate(user):
        return AuthResult(success=False, error="User not in authorized group")

    role = await resolve_user_effective_role(user, auth_config=auth_config)
    update_data: types.UserUpdateInput = {"lastLoginAt": datetime.now(timezone.utc)}
    if not (auth_config.manual_role_override_wins and user.roleManuallySet):
        update_data["role"] = role
    user = await db.user.update(where={"id": user.id}, data=update_data)
    if user is None:
        return AuthResult(success=False, error="Failed to update user session")

    return AuthResult(
        success=True,
        user_id=user.id,
        username=user.username,
        display_name=user.displayName,
        email=user.email,
        role=user.role,
    )


async def create_or_update_local_managed_user(
    *,
    username: str,
    password: str | None = None,
    display_name: str | None = None,
    email: str | None = None,
    role: UserRole = UserRole.user,
    user_id: str | None = None,
    role_manually_set: bool | None = None,
) -> Any:
    """Create or update an internal managed user."""
    normalized_username = username.strip()
    if not normalized_username:
        raise ValueError("Username is required")

    db = await get_db()
    existing = None
    if user_id:
        existing = await db.user.find_unique(where={"id": user_id})
    else:
        existing = await db.user.find_unique(where={"username": normalized_username})

    data: types.UserCreateInput = {
        "username": normalized_username,
        "authProvider": AuthProvider.local_managed,
        "ldapDn": None,
        "sourceProvider": AuthProvider.local_managed,
        "sourceId": normalized_username,
        "cachedGroups": Json([]),
        "sourceSyncedAt": None,
        "sourceExpiresAt": None,
        "displayName": display_name or normalized_username,
        "email": email,
        "role": role,
    }
    if role_manually_set is not None:
        data["roleManuallySet"] = role_manually_set
    if password:
        data["passwordHash"] = hash_local_password(password)

    if existing:
        if _provider_value(existing.authProvider) not in {"local_managed", "ldap"}:
            raise ValueError("Cannot convert this account type")
        update_data: types.UserUpdateInput = {
            "username": normalized_username,
            "authProvider": AuthProvider.local_managed,
            "ldapDn": None,
            "sourceProvider": AuthProvider.local_managed,
            "sourceId": normalized_username,
            "cachedGroups": Json([]),
            "sourceSyncedAt": None,
            "sourceExpiresAt": None,
            "displayName": display_name or normalized_username,
            "email": email,
            "role": role,
        }
        if role_manually_set is not None:
            update_data["roleManuallySet"] = role_manually_set
        if password:
            update_data["passwordHash"] = hash_local_password(password)
        if not password:
            update_data.pop("passwordHash", None)
        user = await db.user.update(where={"id": existing.id}, data=update_data)
    else:
        if not password:
            raise ValueError("Password is required for new internal users")
        user = await db.user.create(data=data)

    if user is None:
        raise RuntimeError("Failed to upsert local managed user")

    await _record_auth_sync_event(
        username=user.username,
        source_provider=AuthProvider.local_managed,
        action="upsert_local_user",
        status="success",
        user_id=user.id,
    )
    return user


async def user_matches_group_identifier(user: Any, group_identifier: str) -> bool:
    """Return whether a user matches a provider-neutral group key or LDAP DN."""
    normalized_identifier = str(group_identifier or "").strip()
    if not normalized_identifier:
        return True

    if _provider_value(user.authProvider) == "local" and user.role == "admin":
        return True

    identifier_lower = normalized_identifier.lower()
    cached_groups = getattr(user, "cachedGroups", None)
    if isinstance(cached_groups, list) and _expires_at_is_active(getattr(user, "sourceExpiresAt", None)):
        if identifier_lower in {str(group).lower() for group in cached_groups}:
            return True

    db = await get_db()
    candidate_groups = await db.authgroup.find_many(
        where={
            "OR": [
                {"key": normalized_identifier},
                {"sourceDn": normalized_identifier},
                {"sourceId": normalized_identifier},
            ]
        }
    )
    for group in candidate_groups:
        membership = await db.authgroupmembership.find_unique(where={"userId_groupId": {"userId": user.id, "groupId": group.id}})
        if membership and _expires_at_is_active(getattr(membership, "expiresAt", None)):
            return True

    if getattr(user, "ldapDn", None):
        return await ldap_user_is_member_of_group(user.ldapDn, normalized_identifier)

    return False


async def validate_session_and_fetch_user(
    token: Optional[str],
) -> tuple[Optional[TokenData], Any | None]:
    """Validate a session token and fetch its backing user record."""
    if not token:
        return None, None

    token_data = await validate_session(token)
    if not token_data:
        return None, None

    db = await get_db()
    user = await db.user.find_unique(where={"id": token_data.user_id})
    if user and not token_data.mfa_verified:
        from ragtime.core.mfa import mfa_needed_for_user

        if await mfa_needed_for_user(user):
            return None, None
    return token_data, user


# =============================================================================
# Combined Authentication
# =============================================================================


async def authenticate(username: str, password: str) -> AuthResult:
    """
    Authenticate user via local managed, LDAP, or local admin fallback.

    Order:
    1. Local admin env account when the username matches it
    2. Internal managed user database
    3. LDAP live password verification and lazy identity/group sync
    4. Local admin fallback for legacy behavior
    """
    # Check for local admin login first (username matches local admin)
    if username == settings.local_admin_user and settings.local_admin_password:
        local_result = await authenticate_local(username, password)
        if local_result.success:
            return local_result

    local_managed_result = await authenticate_local_managed(username, password)
    if local_managed_result.success:
        return local_managed_result

    # Try LDAP if configured in database (serverUrl is set)
    ldap_config = await get_ldap_config()
    if ldap_config.serverUrl:
        ldap_result = await authenticate_ldap(username, password)
        if ldap_result.success:
            return ldap_result
        # Preserve the configured local-admin fallback when LDAP is unavailable.
        if ldap_result.failure_code != AuthFailureCode.NOT_CONFIGURED:
            # Still try local fallback for local admin
            if username == settings.local_admin_user:
                return await authenticate_local(username, password)
            return ldap_result

    # Fallback to local admin
    if username == settings.local_admin_user:
        return await authenticate_local(username, password)

    return AuthResult(success=False, error="Authentication failed")


# =============================================================================
# Session Management
# =============================================================================


async def create_session(
    user_id: str,
    token: str,
    user_agent: Optional[str] = None,
    ip_address: Optional[str] = None,
    *,
    mfa_verified_at: datetime | None = None,
    auth_methods: list[str] | None = None,
    expires_at: datetime | None = None,
):
    """Create a session record in the database."""
    db = await get_db()
    expires_at = expires_at or (datetime.now(timezone.utc) + timedelta(hours=settings.jwt_expire_hours))

    await db.session.create(
        data={
            "userId": user_id,
            "tokenHash": hash_token(token),
            "expiresAt": expires_at,
            "mfaVerifiedAt": mfa_verified_at,
            "authMethods": Json(auth_methods or ["password"]),
            "userAgent": user_agent,
            "ipAddress": ip_address,
        }
    )


def set_session_cookie(response: Response, token: str, *, max_age: int | None = None) -> None:
    """Set the app session cookie using the central auth cookie policy."""
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        httponly=settings.session_cookie_httponly,
        secure=settings.session_cookie_secure,
        samesite=settings.session_cookie_samesite,
        max_age=max_age if max_age is not None else settings.jwt_expire_hours * 3600,
        path="/",
    )


async def issue_authenticated_session(
    response: Response,
    *,
    user_id: str,
    username: str,
    role: str,
    user_agent: str | None = None,
    ip_address: str | None = None,
    mfa_verified: bool = False,
    auth_methods: list[str] | None = None,
    security_generation: int | None = None,
) -> str:
    """Create a JWT, persist its session row, and set the app session cookie."""
    config = await get_auth_provider_config()
    db = await get_db()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=resolve_web_session_hours(config, settings.jwt_expire_hours))
    max_age = max(0, int((expires_at - now).total_seconds()))
    resolved_methods = auth_methods or ["password"]
    mfa_verified_at = now if mfa_verified else None
    async with db.tx() as tx:
        current_generation = await lock_user_security_generation(tx, user_id)
        if security_generation is not None and int(security_generation) != current_generation:
            raise AuthenticationInvalidatedError("Authentication has been invalidated")
        issued_generation = current_generation if security_generation is None else int(security_generation)
        token = create_access_token(
            user_id,
            username,
            role,
            mfa_verified=mfa_verified,
            auth_methods=resolved_methods,
            security_generation=issued_generation,
            expires_at=expires_at,
        )
        await tx.session.create(
            data={
                "userId": user_id,
                "tokenHash": hash_token(token),
                "expiresAt": expires_at,
                "mfaVerifiedAt": mfa_verified_at,
                "authMethods": Json(resolved_methods),
                "userAgent": user_agent,
                "ipAddress": ip_address,
            }
        )
    set_session_cookie(response, token, max_age=max_age)
    return token


async def validate_session(token: str) -> Optional[TokenData]:
    """Validate a session token against the database."""
    token_data = decode_access_token(token)
    if not token_data:
        return None

    # Check if session exists and is not expired
    db = await get_db()
    session = await db.session.find_first(
        where={
            "tokenHash": hash_token(token),
            "expiresAt": {"gt": datetime.now(timezone.utc)},
        }
    )

    if not session:
        return None

    return token_data


async def invalidate_session(token: str):
    """Invalidate a session (logout)."""
    db = await get_db()
    await db.session.delete_many(where={"tokenHash": hash_token(token)})


async def invalidate_all_sessions(user_id: str, *, expected_generation: int | None = None) -> int:
    """Atomically invalidate a user's web sessions and OAuth grants."""
    try:
        return await revoke_user_auth(user_id, expected_generation=expected_generation)
    except OAuthGrantError as exc:
        if exc.reason == "security_generation_mismatch":
            raise AuthenticationInvalidatedError("Authentication has been invalidated") from exc
        raise


async def cleanup_expired_sessions():
    """Remove expired sessions from the database."""
    db = await get_db()
    result = await db.session.delete_many(where={"expiresAt": {"lt": datetime.now(timezone.utc)}})
    if result:
        logger.info(f"Cleaned up {result} expired sessions")
