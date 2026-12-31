"""Profile-bound, live discovery for Desktop subscription providers."""

import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

import httpx

from ragtime import desktop_claude_executable
from ragtime.core import claude_code, model_limits
from ragtime.core.copilot_api import COPILOT_DEFAULT_BASE_URL
from ragtime.core.openai_codex_auth import (
    OPENAI_CODEX_DEFAULT_BASE_URL,
    OPENAI_CODEX_MODELS_CLIENT_VERSION,
    OPENAI_CODEX_MODELS_ENDPOINT,
    is_valid_openai_codex_account_id,
    resolve_openai_codex_account_id,
)
from ragtime.core.profiles import desktop_launch
from ragtime.desktop_models import ProviderModel, ProviderModels, _provider_model
from ragtime.desktop_provider_catalog import connection_identity

CLAUDE_MODELS_ENDPOINT = "https://api.anthropic.com/v1/models"


class SubscriptionIdentityChangedError(ValueError):
    """Raised when the profile credential or executable changed during discovery."""


@dataclass(frozen=True)
class VerifiedModels:
    identity: str
    models: ProviderModels


def _connection(provider: str, settings: Mapping[str, Any]) -> tuple[str, str, str, datetime]:
    if provider not in {"github_copilot", "openai_codex"}:
        raise ValueError("Unsupported subscription provider")
    endpoint = COPILOT_DEFAULT_BASE_URL if provider == "github_copilot" else OPENAI_CODEX_DEFAULT_BASE_URL
    public_deployment = "github.com" if provider == "github_copilot" else "openai.com"
    if settings.get(f"{provider}_deployment_type") not in (None, "", public_deployment):
        raise ValueError("Only public deployments are supported")
    if settings.get(f"{provider}_base_url") not in (None, "", endpoint):
        raise ValueError("Only the official public endpoint is supported")
    if provider == "github_copilot" and settings.get("github_copilot_enterprise_url"):
        raise ValueError("Enterprise deployments are not supported")
    token = settings.get(f"{provider}_access_token")
    if not isinstance(token, str) or not token.strip():
        raise ValueError("Subscription credential is unavailable")
    token = token.strip()
    expiry = settings.get(f"{provider}_token_expires_at")
    if isinstance(expiry, str):
        try:
            expiry = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
        except ValueError:
            expiry = None
    if not isinstance(expiry, datetime) or expiry.utcoffset() is None or expiry <= datetime.now(timezone.utc):
        raise ValueError("Subscription credential is expired or invalid")
    account = ""
    if provider == "openai_codex":
        raw_account = resolve_openai_codex_account_id(settings.get("openai_codex_account_id"), token)
        if not is_valid_openai_codex_account_id(raw_account):
            raise ValueError("Codex account is unavailable")
        account = raw_account
    return endpoint, token, account, expiry


def identity_for_snapshot(provider: str, settings: Mapping[str, Any]) -> str:
    if provider == "claude_code":
        token, executable = _claude_connection()
        return _claude_identity(token, executable)
    endpoint, token, account, _ = _connection(provider, settings)
    credential = json.dumps([token, account], separators=(",", ":")) if account else token
    return connection_identity(provider, endpoint, credential)


def _claude_connection() -> tuple[str, claude_code.ClaudeCodeExecutableLookup]:
    launch = desktop_launch()
    profile = claude_code._host_profile
    if launch is None or profile is None or profile.config_dir != launch.profile_root / desktop_claude_executable.CLAUDE_CONFIG_DIR_NAME:
        raise ValueError("Claude profile binding is unavailable")
    executable = desktop_claude_executable.resolve(launch.profile_root)
    if not executable.command or not executable.identity or profile.resolve_executable() != executable:
        raise ValueError("Claude approved executable is unavailable")
    login = claude_code.read_stored_claude_code_login()
    if login is None or not claude_code.is_usable_desktop_claude_login(login):
        raise ValueError("Claude profile credential is unavailable or expired")
    return login.access_token, executable


def _claude_identity(token: str, executable: claude_code.ClaudeCodeExecutableLookup) -> str:
    credential = json.dumps([token, executable.command, executable.identity], ensure_ascii=True, separators=(",", ":"))
    return connection_identity("claude_code", CLAUDE_MODELS_ENDPOINT, credential)


async def _claude_fetch(token: str) -> list[ProviderModel]:
    from ragtime.indexer.routes import _build_anthropic_models_from_payload  # inline-import: keep; defer loading the indexer routes until discovery.

    async with httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False) as client:
        response = await client.get(CLAUDE_MODELS_ENDPOINT, headers=claude_code.build_claude_code_oauth_headers(token))
        response.raise_for_status()
        payload = response.json()
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Invalid Claude model response")
    safe_rows = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,256}", model_id) or token in model_id:
            continue
        safe_rows.append({**row, "display_name": model_id})
    built = await _build_anthropic_models_from_payload({"data": safe_rows}, "claude_code")
    return [
        ProviderModel(
            id=row.id,
            name=model_limits.resolve_model_presentation("claude_code", row.id).friendly_name,
            context_limit=row.context_limit,
            max_output_tokens=row.max_output_tokens,
        )
        for row in built
        if isinstance(row.id, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,256}", row.id) and token not in row.id
    ]


def _identity_changed_since(expected_identity: str) -> bool:
    """True when the Claude profile no longer yields the identity captured before discovery.

    A credential that became unusable, missing, or expired counts as changed.
    """
    try:
        current = identity_for_snapshot("claude_code", {})
    except ValueError:
        return True
    return not hmac.compare_digest(current, expected_identity)


async def _discover_claude() -> VerifiedModels:
    token, executable = _claude_connection()
    identity = _claude_identity(token, executable)
    try:
        models = await _claude_fetch(token)
    except Exception:
        if _identity_changed_since(identity):
            raise SubscriptionIdentityChangedError("Subscription identity changed during discovery") from None
        raise ValueError("Subscription model discovery failed") from None
    if _identity_changed_since(identity):
        raise SubscriptionIdentityChangedError("Subscription identity changed during discovery")
    if not models:
        raise ValueError("Subscription model discovery failed")
    return VerifiedModels(
        identity,
        ProviderModels(
            models=models,
            needs_context_size=any(not model.context_limit for model in models),
        ),
    )


async def _copilot_fetch(token: str, endpoint: str) -> Any:
    from ragtime.indexer.routes import _fetch_github_copilot_models  # inline-import: keep; defer loading the indexer routes until discovery.

    return await _fetch_github_copilot_models(token, endpoint, force_refresh=True)


async def _codex_fetch(token: str, account: str) -> list[ProviderModel]:
    async with httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False) as client:
        response = await client.get(
            OPENAI_CODEX_MODELS_ENDPOINT,
            params={"client_version": OPENAI_CODEX_MODELS_CLIENT_VERSION},
            headers={"Authorization": f"Bearer {token}", "ChatGPT-Account-Id": account},
        )
        response.raise_for_status()
        payload = response.json()
    rows = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Invalid Codex model response")
    models = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_slug = row.get("slug")
        if not isinstance(raw_slug, str):
            continue
        slug = raw_slug.strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,256}", slug) or token in slug:
            continue
        presentation = model_limits.resolve_model_presentation("openai_codex", slug)
        context = row.get("max_context_window") or row.get("context_window")
        output = row.get("max_output_tokens")
        models.append(
            ProviderModel(
                id=slug,
                name=presentation.friendly_name,
                context_limit=context if type(context) is int and context > 0 else None,
                max_output_tokens=output if type(output) is int and output > 0 else None,
            )
        )
    return models


async def discover(provider: str, settings: Mapping[str, Any]) -> VerifiedModels:
    if provider == "claude_code":
        return await _discover_claude()
    snapshot = dict(settings)
    endpoint, token, account, expiry = _connection(provider, snapshot)
    identity = identity_for_snapshot(provider, snapshot)
    try:
        if provider == "github_copilot":
            response = await _copilot_fetch(token, endpoint)
            if not response.success:
                raise ValueError("Subscription model discovery failed")
            models = [model for row in response.models if (model := _provider_model(row, provider="github_copilot")) is not None]
        else:
            models = await _codex_fetch(token, account)
    except Exception:
        raise ValueError("Subscription model discovery failed") from None
    if not models or expiry <= datetime.now(timezone.utc):
        raise ValueError("Subscription model discovery failed")
    return VerifiedModels(
        identity,
        ProviderModels(
            models=models,
            needs_context_size=any(not model.context_limit for model in models),
        ),
    )
