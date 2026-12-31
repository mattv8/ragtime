"""OpenAI Codex subscription OAuth helpers."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import weakref
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from ragtime.core.logging import get_logger

logger = get_logger(__name__)

OPENAI_CODEX_ISSUER = "https://auth.openai.com"
OPENAI_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
OPENAI_CODEX_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api/codex"
OPENAI_CODEX_RESPONSES_ENDPOINT = f"{OPENAI_CODEX_DEFAULT_BASE_URL}/responses"
OPENAI_CODEX_MODELS_ENDPOINT = f"{OPENAI_CODEX_DEFAULT_BASE_URL}/models"
OPENAI_CODEX_MODELS_CLIENT_VERSION = "1.0.0"
OPENAI_CODEX_ACCOUNT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,256}")
_refresh_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
_refresh_tasks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, asyncio.Task[str]]] = weakref.WeakKeyDictionary()


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    payload = parts[1]
    payload += "=" * (-len(payload) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload.encode("ascii"))
        value = json.loads(decoded.decode("utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


_OPENAI_AUTH_CLAIM_KEY = "https://api.openai.com/auth"
_OPENAI_AUTH_ACCOUNT_FLAT_KEY = "https://api.openai.com/auth.chatgpt_account_id"


def _non_empty_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def is_valid_openai_codex_account_id(value: Any) -> bool:
    return isinstance(value, str) and bool(OPENAI_CODEX_ACCOUNT_ID_PATTERN.fullmatch(value))


def _valid_account_id(value: Any) -> str:
    return value if is_valid_openai_codex_account_id(value) else ""


def _account_id_from_mapping(mapping: dict[str, Any]) -> str:
    auth_claim = mapping.get(_OPENAI_AUTH_CLAIM_KEY)
    nested = auth_claim.get("chatgpt_account_id") if isinstance(auth_claim, dict) else None
    return (
        _valid_account_id(mapping.get("chatgpt_account_id"))
        or _valid_account_id(nested)
        or _valid_account_id(mapping.get(_OPENAI_AUTH_ACCOUNT_FLAT_KEY))
    )


def _organization_id_from_list(organizations: Any) -> str:
    if not isinstance(organizations, list):
        return ""
    first = ""
    for entry in organizations:
        if isinstance(entry, dict):
            account = _valid_account_id(entry.get("id"))
            if account and entry.get("is_default") is True:
                return account
            first = first or account
    return first


def _organization_id_from_claims(claims: dict[str, Any]) -> str:
    auth_claim = claims.get(_OPENAI_AUTH_CLAIM_KEY)
    nested = auth_claim.get("organizations") if isinstance(auth_claim, dict) else None
    return _organization_id_from_list(nested) or _organization_id_from_list(claims.get("organizations"))


def extract_openai_codex_account_id(tokens: dict[str, Any]) -> str:
    """Extract the ChatGPT account identifier from OpenAI OAuth token claims."""
    account = _account_id_from_mapping(tokens)
    if account:
        return account
    claims = [_decode_jwt_payload(token) for key in ("id_token", "access_token") if (token := _non_empty_str(tokens.get(key)))]
    for payload in claims:
        account = _account_id_from_mapping(payload)
        if account:
            return account
    for payload in claims:
        account = _organization_id_from_claims(payload)
        if account:
            return account
    return ""


def resolve_openai_codex_account_id(account_id: Any, access_token: Any) -> str:
    """Resolve an account using only a credential snapshot."""
    if isinstance(account_id, str) and account_id:
        return account_id
    if account_id not in (None, ""):
        return ""
    if isinstance(access_token, str) and access_token.strip():
        return extract_openai_codex_account_id({"access_token": access_token.strip()})
    return ""


async def refresh_openai_codex_tokens(refresh_token: str) -> dict[str, Any]:
    """Refresh OpenAI Codex OAuth tokens."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            f"{OPENAI_CODEX_ISSUER}/oauth/token",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": OPENAI_CODEX_CLIENT_ID,
            },
        )
        response.raise_for_status()
        data = response.json()
    return data if isinstance(data, dict) else {}


async def ensure_openai_codex_token_fresh(settings: Any | None = None, repository: Any | None = None) -> str:
    """Return a usable Codex access token, refreshing persisted credentials when needed."""
    repo = repository
    if repo is None:
        from ragtime.indexer.repository import repository as default_repository

        repo = default_repository

    if settings is None:
        settings = await repo.get_settings()
    if _token_is_fresh(settings):
        return _access_token(settings)

    loop = asyncio.get_running_loop()
    tasks = _refresh_tasks.setdefault(loop, {})
    repository_key = id(repo)
    task = tasks.get(repository_key)
    if task is None or task.done():
        task = asyncio.create_task(_refresh_openai_codex_token(repo, settings))
        tasks[repository_key] = task
    try:
        return await asyncio.shield(task)
    finally:
        if task.done() and tasks.get(repository_key) is task:
            tasks.pop(repository_key, None)


async def _refresh_openai_codex_token(repository: Any, fallback_settings: Any) -> str:
    loop = asyncio.get_running_loop()
    lock = _refresh_locks.setdefault(loop, asyncio.Lock())
    async with lock:
        settings = await _read_current_settings(repository, fallback_settings)
        if _token_is_fresh(settings):
            return _access_token(settings)
        access_token = _access_token(settings)
        refresh_token = str(getattr(settings, "openai_codex_refresh_token", "") or "").strip()
        if not refresh_token:
            return access_token
        try:
            tokens = await refresh_openai_codex_tokens(refresh_token)
        except (httpx.HTTPError, ValueError) as exc:
            detail = f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            logger.warning("OpenAI Codex token refresh failed (%s). Reconnect OpenAI Codex in Settings.", detail)
            current_settings = await _read_current_settings(repository, settings)
            return _access_token(current_settings) if _token_is_currently_valid(current_settings) else ""

        current_settings = await _read_current_settings(repository, settings)
        if str(getattr(current_settings, "openai_codex_refresh_token", "") or "").strip() != refresh_token:
            return _access_token(current_settings) if _token_is_currently_valid(current_settings) else ""
        refreshed_access = str(tokens.get("access_token") or "").strip()
        if not refreshed_access:
            return _access_token(current_settings)

        refreshed_refresh = str(tokens.get("refresh_token") or refresh_token).strip()
        refreshed_expires_at = datetime.now(timezone.utc) + timedelta(seconds=max(int(tokens.get("expires_in") or 3600), 60))
        account_id = extract_openai_codex_account_id(tokens) or str(getattr(current_settings, "openai_codex_account_id", "") or "").strip()
        updates = {
            "openai_codex_access_token": refreshed_access,
            "openai_codex_refresh_token": refreshed_refresh,
            "openai_codex_token_expires_at": refreshed_expires_at,
            "openai_codex_account_id": account_id,
        }
        persisted = await repository.rotate_openai_codex_tokens_if_refresh_token_matches(refresh_token, updates)
        if not persisted:
            winning_settings = await _read_current_settings(repository, current_settings)
            return _access_token(winning_settings) if _token_is_currently_valid(winning_settings) else ""
        from ragtime.core.app_settings import invalidate_settings_cache

        invalidate_settings_cache()
        return refreshed_access


def _access_token(settings: Any) -> str:
    return str(getattr(settings, "openai_codex_access_token", "") or "").strip()


def _token_is_fresh(settings: Any) -> bool:
    expires_at = getattr(settings, "openai_codex_token_expires_at", None)
    if not _access_token(settings) or not isinstance(expires_at, datetime):
        return False
    expires_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
    return expires_utc > datetime.now(timezone.utc) + timedelta(minutes=5)


def _token_is_currently_valid(settings: Any) -> bool:
    expires_at = getattr(settings, "openai_codex_token_expires_at", None)
    if not _access_token(settings) or not isinstance(expires_at, datetime):
        return False
    expires_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
    return expires_utc > datetime.now(timezone.utc)


async def _read_current_settings(repository: Any, fallback: Any) -> Any:
    get_settings: Callable[[], Awaitable[Any]] | None = getattr(repository, "get_settings", None)
    if not callable(get_settings):
        return fallback
    return await get_settings()
