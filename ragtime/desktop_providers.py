"""Explicit desktop chat provider setup, separate from server discovery."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from copy import copy
from dataclasses import dataclass, field
from ipaddress import ip_address
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from ragtime import desktop_device_auth, desktop_models, desktop_provider_catalog, desktop_subscription_models
from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.core.database import get_db
from ragtime.core.encryption import encryption_key_mismatch_detected
from ragtime.core.model_limits import resolve_model_presentation
from ragtime.core.model_providers import LLM_PROVIDER_NAMES, MODEL_PROVIDERS
from ragtime.desktop_models import HOSTED, ProviderModels, discover, failure_code, openai_address
from ragtime.indexer.repository import IndexerRepository, repository
from ragtime.rag import rag

if TYPE_CHECKING:
    from ragtime.indexer.routes import AvailableModelsResponse

Provider = str
_SUBSCRIPTION_PROVIDERS = frozenset({"openai_codex", "claude_code", "github_copilot"})
_SUBSCRIPTION_FIELDS = {
    "github_copilot": (
        "github_copilot_access_token",
        "github_copilot_refresh_token",
        "github_copilot_oauth_refresh_token",
        "github_copilot_token_expires_at",
        "github_copilot_enterprise_url",
        "github_copilot_base_url",
    ),
    "openai_codex": (
        "openai_codex_access_token",
        "openai_codex_refresh_token",
        "openai_codex_token_expires_at",
        "openai_codex_account_id",
        "openai_codex_base_url",
    ),
}


def _settings_dict(settings: Any) -> dict[str, Any]:
    return settings.model_dump() if hasattr(settings, "model_dump") else vars(settings).copy()


_ERRORS = {
    "invalid_settings": "Check the provider settings.",
    "catalog_full": "Too many saved models across providers. Disconnect an unused provider and try again.",
    "choose_openai": "Select OpenAI instead of OpenAI-compatible.",
    "key_required": "Enter an API key for this provider.",
    "context_size_required": "Enter the model's documented context size.",
    "model_unavailable": "Select a model returned by this provider.",
    "credentials": "Check your API key in Settings > AI Models.",
    "quota": "Check your AI provider's available credit.",
    "rate_limited": "The provider is rate limited. Try again shortly.",
    "unreachable": "Check your connection and the provider address.",
    "provider_error": "Unable to use this provider. Check Settings > AI Models.",
    "settings_changed": "The AI provider settings changed during this save. Check them and save again.",
    "key_store": "Unable to store the API key securely. Check your desktop key store.",
    "subscription_unavailable": "This subscription provider requires verification before it can be saved.",
    "disconnect_partial": "Claude Code was disconnected from Ragtime, but the saved credential file could not be removed. Check the profile directory.",
}

_SAVE_ATTEMPTS = 3
_REBUILD_TIMEOUT_SECONDS = 2.0
_REFRESH_ATTEMPT_TIMEOUT_SECONDS = 1.5
_REFRESH_FALLBACK_TIMEOUT_SECONDS = 4.0
_PROVIDER_WIDE_FAILURE_CODES = frozenset({"authentication", "payment_required", "rate_limited", "unreachable", "unavailable"})


def _error(code: str, status: int = 422) -> HTTPException:
    return HTTPException(status, {"code": code, "message": _ERRORS[code]})


class _ProviderRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await handler(request)
            except RequestValidationError:
                # FastAPI's default 422 includes raw inputs, including malformed credentials.
                raise _error("invalid_settings") from None

        return handle


class _DesktopChatLogFilter(logging.Filter):
    """Keep shared diagnostics out of desktop output; provider codes have a separate safe logger."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.INFO and not record.exc_info and record.name != "ragtime.rag.components":
            return True
        kind = type(record.exc_info[1]).__name__ if record.exc_info else record.levelname
        record.msg, record.args = "Desktop chat: %s (%s)", (record.funcName, kind)
        record.exc_info = record.exc_text = record.stack_info = None
        return True


@asynccontextmanager
async def _provider_lifetime(app: FastAPI) -> AsyncIterator[None]:
    app.state.provider_stopping = False
    modules = (
        "rag.components",
        "indexer.routes",
        "indexer.background_tasks",
        "indexer.chat_attachments",
        "indexer.repository",
        "core.app_settings",
        "core.encryption",
        "core.model_limits",
        "core.ollama",
        "core.tokenization",
        "core.usage_accounting",
        "core.vision_models",
    )
    loggers = [logging.getLogger(f"ragtime.{name}") for name in modules]
    privacy = _DesktopChatLogFilter()
    for logger in loggers:
        logger.addFilter(privacy)
    try:
        yield
    finally:
        app.state.provider_stopping = True
        try:
            # Drain an in-flight commit before the outer lifespan closes the database.
            async with desktop_models.selection_lock:
                pass
        finally:
            for logger in loggers:
                logger.removeFilter(privacy)


router = APIRouter(prefix="/desktop/provider", route_class=_ProviderRoute, lifespan=_provider_lifetime)


class ProviderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Provider
    base_url: str = ""
    api_key: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def validate_endpoint(self) -> ProviderRequest:
        if self.provider not in LLM_PROVIDER_NAMES:
            raise ValueError("Unknown provider")
        if self.api_key.get_secret_value().startswith("enc::"):
            raise ValueError("Expected an unencrypted key")
        descriptor = MODEL_PROVIDERS[self.provider]
        if self.provider in _SUBSCRIPTION_PROVIDERS and "api_key" in self.model_fields_set:
            raise ValueError("Subscription credentials are managed separately")
        if descriptor.llm_api_key_field is None and self.provider != "lmstudio" and self.api_key.get_secret_value():
            raise ValueError("Provider does not accept an API key")
        if descriptor.llm_connection is None:
            if "base_url" in self.model_fields_set:
                raise ValueError("Hosted providers have a fixed API root")
            return self
        if any(c in "\\?#" or c.isspace() or not c.isprintable() for c in self.base_url):
            raise ValueError("Invalid API root")
        url = urlsplit(self.base_url)
        if not url.hostname or url.username is not None or url.port == 0 or url.netloc.endswith(":"):
            raise ValueError("Invalid API authority")
        if self.provider == "openai_compatible" and openai_address(self.base_url):
            raise _error("choose_openai")
        if url.scheme == "http":
            if url.hostname != "localhost" and not ip_address(url.hostname).is_loopback:
                raise ValueError("HTTP requires loopback")
        elif url.scheme != "https" or self.provider == "ollama":
            raise ValueError("Invalid scheme")
        path = url.path.rstrip("/")
        if self.provider == "ollama":
            if path or self.api_key.get_secret_value():
                raise ValueError("Ollama requires a local server root without credentials")
        elif self.provider == "openai_compatible" and not path.endswith("/v1"):
            raise ValueError("Enter the full /v1 API root")
        self.base_url = self.base_url.rstrip("/")
        return self


class SaveProviderRequest(ProviderRequest):
    model: str | None = Field(default=None, min_length=1)
    context_limit: int | None = Field(None, strict=True, ge=1024, le=10000000)
    set_default: bool = True


class ProviderSelection(BaseModel):
    configured: bool = False
    provider: Provider | None = None
    base_url: str | None = None
    model: str | None = None
    context_limit: int | None = None
    needs: Literal["openai_key"] | None = None
    has_key: bool = False


class ProviderPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_model: str = Field(min_length=1, max_length=512)
    allowed_models: list[str] | None = Field(default=None, min_length=1, max_length=2048)
    known_models: list[str] | None = Field(default=None, max_length=2048)


@dataclass
class _CheckedProvider:
    catalog: ProviderModels
    api_key: str = ""
    subscription_identity: str | None = None
    snapshot_fields: dict[str, Any] = field(default_factory=dict)


async def _request_key(config: ProviderRequest, settings: Any = None) -> str:
    key = config.api_key.get_secret_value()
    descriptor = MODEL_PROVIDERS[config.provider]
    key_field = (
        ("lmstudio_api_key" if config.provider == "lmstudio" else descriptor.llm_api_key_field) if config.provider not in _SUBSCRIPTION_PROVIDERS else None
    )
    if "api_key" not in config.model_fields_set and key_field:
        saved = settings if settings is not None else await repository.get_settings()
        connection = descriptor.llm_connection
        if connection is None:
            key = getattr(saved, key_field, "") or ""
        else:
            previous = urlsplit(getattr(saved, connection.base_url_field, "") or "")
            requested = urlsplit(config.base_url)
            if previous._replace(netloc=previous.netloc.lower(), path=previous.path.rstrip("/")) == requested._replace(
                netloc=requested.netloc.lower(), path=requested.path.rstrip("/")
            ):
                key = getattr(saved, key_field, "") or ""
    if config.provider in (*HOSTED, "openrouter") and not key.strip():
        raise _error("key_required")
    return key


@router.get("")
async def current_provider() -> ProviderSelection:
    async with desktop_models.selection_lock:
        return await _read_selection()


def _safe_endpoint_url(settings: Any, provider: str) -> str | None:
    descriptor = MODEL_PROVIDERS.get(provider)
    if not descriptor or not descriptor.llm_connection:
        return None
    endpoint = str(getattr(settings, descriptor.llm_connection.base_url_field, "") or "").strip()
    try:
        return endpoint.rstrip("/") if desktop_provider_catalog._canonical_endpoint(endpoint) else None
    except ValueError:
        return None


async def _read_selection() -> ProviderSelection:
    settings = await repository.get_settings()
    provider = settings.llm_provider
    model = settings.llm_model
    if provider not in LLM_PROVIDER_NAMES or not model:
        return ProviderSelection()
    scoped = f"{provider}::{model}"
    disabled = getattr(settings, "default_chat_model", "") is None and not getattr(settings, "allowed_chat_models", [])
    if disabled:
        descriptor = MODEL_PROVIDERS[provider]
        key_field = "lmstudio_api_key" if provider == "lmstudio" else descriptor.llm_api_key_field
        return ProviderSelection(
            provider=provider,
            model=model,
            base_url=_safe_endpoint_url(settings, provider),
            has_key=bool(key_field and provider not in _SUBSCRIPTION_PROVIDERS and getattr(settings, key_field, "")),
        )
    if not disabled and provider == "openai_compatible" and openai_address(settings.openai_compatible_base_url):
        return ProviderSelection(provider="openai", model=model, needs="openai_key")
    if not disabled and (settings.default_chat_model != scoped or scoped not in settings.allowed_chat_models):
        return ProviderSelection()
    fields = {"provider": provider}
    descriptor = MODEL_PROVIDERS[provider]
    if descriptor.llm_connection:
        fields["base_url"] = getattr(settings, descriptor.llm_connection.base_url_field, "")
    try:
        config = ProviderRequest.model_validate(fields)
    except ValidationError:
        return ProviderSelection()
    limits = (settings.openai_compatible_model_limits or {}).get(model) if provider == "openai_compatible" else None
    context_limit = limits.get("context_limit") if isinstance(limits, dict) else getattr(limits, "context_limit", None)
    verified = (rag._app_settings or {}).get("_desktop_verified_models")
    if provider == "openai" and isinstance(verified, dict):
        context_limit = verified.get(scoped)
    key_field = "lmstudio_api_key" if provider == "lmstudio" else descriptor.llm_api_key_field
    has_key = bool(key_field and provider not in _SUBSCRIPTION_PROVIDERS and getattr(settings, key_field, ""))
    sub_valid = False
    if provider in _SUBSCRIPTION_PROVIDERS:
        try:
            desktop_subscription_models.identity_for_snapshot(provider, _settings_dict(settings))
            sub_valid = True
        except ValueError:
            pass
    return ProviderSelection(
        configured=not disabled and (sub_valid if provider in _SUBSCRIPTION_PROVIDERS else (provider not in (*HOSTED, "openrouter") or has_key)),
        provider=config.provider,
        base_url=config.base_url or None,
        model=model,
        context_limit=context_limit,
        has_key=has_key,
    )


async def _check(config: ProviderRequest) -> _CheckedProvider:
    if config.provider in _SUBSCRIPTION_PROVIDERS:
        snapshot = _settings_dict(await repository.get_settings())
        try:
            desktop_subscription_models.identity_for_snapshot(config.provider, snapshot)
        except ValueError:
            raise _error("credentials", 502) from None
        try:
            verified = await desktop_subscription_models.discover(config.provider, snapshot)
        except ValueError as exc:
            changed = getattr(desktop_subscription_models, "SubscriptionIdentityChangedError", None)
            if changed is not None and isinstance(exc, changed):
                raise _error("settings_changed", 409) from None
            try:
                desktop_subscription_models.identity_for_snapshot(config.provider, snapshot)
            except ValueError:
                raise _error("credentials", 502) from None
            raise _error("provider_error", 502) from None
        return _CheckedProvider(
            verified.models,
            subscription_identity=verified.identity,
            snapshot_fields={field: snapshot.get(field) for field in _SUBSCRIPTION_FIELDS.get(config.provider, ())},
        )
    try:
        key = await _request_key(config)
        if config.provider in (*HOSTED, "ollama", "openai_compatible"):
            return _CheckedProvider(await discover(config.provider, config.base_url, key), api_key=key)
        settings = copy(await repository.get_settings())
        if config.provider in {"lmstudio", "omlx"}:
            setattr(settings, f"{config.provider}_api_key", key)
        return _CheckedProvider(await discover(config.provider, config.base_url, key, settings=settings), api_key=key)
    except HTTPException:
        raise
    except Exception as exc:
        reason = failure_code(exc)
        code = {"authentication": "credentials", "payment_required": "quota", "unavailable": "unreachable"}.get(reason, reason)
        raise _error(code, 502) from None


@router.post("/test")
async def test_provider(config: ProviderRequest) -> ProviderModels:
    catalog = (await _check(config)).catalog
    host_name = None
    if config.provider == "openai_compatible":
        saved = await repository.get_settings()
        try:
            saved_endpoint = getattr(saved, "openai_compatible_base_url", None)
            if saved_endpoint is not None and desktop_provider_catalog._canonical_endpoint(config.base_url) == desktop_provider_catalog._canonical_endpoint(
                saved_endpoint
            ):
                host_name = getattr(saved, "openai_compatible_provider_name", None)
        except (TypeError, ValueError):
            pass
    return ProviderModels(
        models=desktop_models.enrich_provider_models(config.provider, catalog.models, host_provider_name=host_name),
        needs_context_size=catalog.needs_context_size,
    )


class _SettingsTransaction(IndexerRepository):
    def __init__(self, tx: Any) -> None:
        super().__init__()
        self.tx = tx

    async def _get_db(self) -> Any:
        return self.tx


def _connection_fields(settings: Any, provider: str) -> tuple[str, str]:
    descriptor = MODEL_PROVIDERS[provider]
    endpoint = getattr(settings, descriptor.llm_connection.base_url_field, "") or "" if descriptor.llm_connection else ""
    key_field = "lmstudio_api_key" if provider == "lmstudio" else descriptor.llm_api_key_field
    key = getattr(settings, key_field, "") or "" if key_field else ""
    return endpoint, key


def _valid_catalog(entries: dict[str, Any], settings: Any) -> dict[str, Any]:
    valid = {}
    for provider, entry in entries.items():
        if provider in _SUBSCRIPTION_PROVIDERS:
            try:
                expected = desktop_subscription_models.identity_for_snapshot(provider, _settings_dict(settings))
            except ValueError:
                continue
            identity = entry.get("identity")
            if isinstance(identity, str) and hmac.compare_digest(identity, expected):
                valid[provider] = entry
            continue
        endpoint, key = _connection_fields(settings, provider)
        if provider in (*HOSTED, "openrouter") and not key.strip():
            continue
        if desktop_provider_catalog.identity_matches(entry["identity"], provider, endpoint, key):
            valid[provider] = entry
    return valid


async def read_verified_state(tx: Any, settings: Any) -> tuple[dict[str, int], dict[str, str]] | None:
    """Return identity-checked contexts and identities, or None for an unmigrated catalog."""
    rows = await tx.query_raw("SELECT id FROM desktop_verified_models WHERE id = 1 FOR SHARE")
    if not rows:
        return None
    entries = _valid_catalog(await desktop_provider_catalog.load(tx), settings)
    return (
        {model: limit for entry in entries.values() for model, limit in entry["models"].items()},
        {provider: entry["identity"] for provider, entry in entries.items()},
    )


async def read_verified_models(tx: Any, settings: Any) -> dict[str, int] | None:
    state = await read_verified_state(tx, settings)
    return state[0] if state is not None else None


async def _resolve_discovered_verified_models(
    provider: str, base_url: str, catalog: ProviderModels, *, refresh_ollama: bool = False
) -> tuple[dict[str, int], set[str]]:
    enriched = desktop_models.enrich_provider_models(provider, catalog.models)
    latest = {f"{provider}::{row.id}" for row in enriched if row.is_latest}
    semaphore = asyncio.Semaphore(4)

    resolved: dict[str, int] = {}

    async def resolve(row: Any, client: httpx.AsyncClient | None = None) -> None:
        scoped = f"{provider}::{row.id}"
        if not row.id or row.id != row.id.strip() or len(scoped) > 512 or any(ord(char) < 32 for char in scoped):
            return
        context = row.context_limit
        if provider == "ollama":
            try:
                async with semaphore:
                    context = await desktop_models.ollama_context(base_url, row.id, refresh=refresh_ollama, client=client)
            except Exception:
                context = None
        if type(context) is int and 0 < context < 2**63:
            resolved[scoped] = context

    if provider == "ollama":
        async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
            try:
                async with asyncio.timeout(15.0):
                    await asyncio.gather(*(resolve(row, client) for row in enriched))
            except TimeoutError:
                pass
    else:
        await asyncio.gather(*(resolve(row) for row in enriched))
    return resolved, latest


def _fit_catalog_limits(
    entries: dict[str, dict[str, Any]], provider: str, *, required_models: set[str], allowed_models: set[str], latest_models: set[str]
) -> None:
    models = entries[provider]["models"]
    count = sum(len(entry["models"]) for entry in entries.values())
    size = len(
        json.dumps(
            {"version": desktop_provider_catalog._VERSION, "providers": entries},
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode()
    )
    candidates = [
        model
        for tier in (
            [m for m in reversed(models) if m not in required_models and m not in allowed_models and m not in latest_models],
            [m for m in reversed(models) if m not in required_models and m not in allowed_models and m in latest_models],
            [m for m in reversed(models) if m not in required_models and m in allowed_models],
        )
        for model in tier
    ]
    for model in candidates:
        if count <= desktop_provider_catalog._MAX_MODELS and size <= desktop_provider_catalog._MAX_BYTES:
            break
        value = models.pop(model)
        size -= len(json.dumps(model, ensure_ascii=True).encode()) + 1 + len(str(value))
        if models:
            size -= 1
        count -= 1
    if count > desktop_provider_catalog._MAX_MODELS or size > desktop_provider_catalog._MAX_BYTES:
        raise _error("catalog_full")


def _merge_allowed_models(
    prev_allowed: list[str],
    all_models: dict[str, int],
    new_provider_models: dict[str, int],
    prior_provider_models: set[str],
    *,
    force_include: Iterable[str] = (),
) -> list[str]:
    allowed = [model for model in prev_allowed if model in all_models]
    seen = set(allowed)
    for model in new_provider_models:
        if model in all_models and model not in prior_provider_models and model not in seen:
            allowed.append(model)
            seen.add(model)
    for model in force_include:
        if model in all_models and model not in seen:
            allowed.append(model)
            seen.add(model)
    return allowed


def _limit_override_context(entry: Any) -> int | None:
    context = entry.get("context_limit") if isinstance(entry, dict) else getattr(entry, "context_limit", None)
    return context if type(context) is int and 0 < context < 2**63 else None


@dataclass
class _SavePlan:
    entries: dict[str, Any]
    all_models: dict[str, int]
    connection_settings: dict[str, Any]
    selected: str


@dataclass
class _StagedDefault:
    """The previous default model, built outside the locks before a save that keeps it selected."""

    model: str
    context: int | None
    staged: Any | None
    failed: bool = False


def _connection_identity_for(config: ProviderRequest, checked: _CheckedProvider) -> str | None:
    if config.provider in _SUBSCRIPTION_PROVIDERS:
        return checked.subscription_identity
    return desktop_provider_catalog.connection_identity(config.provider, config.base_url, checked.api_key)


def _plan_save(
    locked: Any,
    raw_entries: dict[str, Any],
    config: SaveProviderRequest,
    identity: str | None,
    checked: _CheckedProvider,
    verified: dict[str, int],
    latest_models: set[str],
    updates: dict[str, Any],
) -> _SavePlan:
    """Compute the saved catalog and selection without database access; ``updates`` is updated in place."""
    entries = _valid_catalog(raw_entries, locked)
    existing = entries.get(config.provider)
    same_endpoint = config.provider in (*HOSTED, "openrouter", *_SUBSCRIPTION_PROVIDERS)
    if not same_endpoint:
        saved_endpoint, _ = _connection_fields(locked, config.provider)
        try:
            same_endpoint = bool(saved_endpoint) and (
                desktop_provider_catalog._canonical_endpoint(config.base_url) == desktop_provider_catalog._canonical_endpoint(saved_endpoint)
            )
        except (TypeError, ValueError):
            same_endpoint = False
    models = {}
    previous_limits = getattr(locked, "openai_compatible_model_limits", None) or {}
    prior_provider_models: set[str] = set()
    if existing and existing["identity"] == identity and same_endpoint:
        prior_provider_models = set(existing["models"])
        live_ids = {row.id for row in checked.catalog.models}
        for previous, prior_context in existing["models"].items():
            raw_id = previous.partition("::")[2]
            if raw_id not in live_ids:
                continue
            if config.provider == "ollama":
                models[previous] = prior_context
            elif config.provider == "openai_compatible":
                manual = _limit_override_context(previous_limits.get(raw_id))
                if manual is not None:
                    models[previous] = manual
    elif same_endpoint and config.provider in raw_entries:
        prior_provider_models = set(raw_entries[config.provider]["models"])
        live_by_id = {row.id: row for row in checked.catalog.models}
        for previous, prior_context in raw_entries[config.provider]["models"].items():
            row = live_by_id.get(previous.partition("::")[2])
            if row is None or (config.provider == "anthropic" and not row.context_limit):
                continue
            context = row.context_limit or (prior_context if type(prior_context) is int and prior_context > 0 else None)
            if context:
                models[previous] = context
    models.update(verified)
    entries[config.provider] = {"identity": identity, "models": models}
    scoped = updates["default_chat_model"]
    anchor_model = updates["llm_model"]
    prev_allowed = getattr(locked, "allowed_chat_models", None) or []
    previous_default = getattr(locked, "default_chat_model", None)
    required = {scoped}
    if previous_default:
        required.add(previous_default)
    _fit_catalog_limits(entries, config.provider, required_models=required, allowed_models=set(prev_allowed), latest_models=latest_models)
    if scoped not in models:
        raise _error("model_unavailable")
    all_models = {model: limit for entry in entries.values() for model, limit in entry["models"].items()}
    connection_settings: dict[str, Any] = {}
    for provider in entries:
        descriptor = MODEL_PROVIDERS[provider]
        key_field = "lmstudio_api_key" if provider == "lmstudio" else descriptor.llm_api_key_field
        fields = [key_field]
        fields.extend(_SUBSCRIPTION_FIELDS.get(provider, ()))
        if descriptor.llm_connection:
            connection = descriptor.llm_connection
            fields.extend((connection.base_url_field, connection.host_field, connection.port_field, connection.protocol_field))
        for field in fields:
            if field and hasattr(locked, field):
                connection_settings[field] = getattr(locked, field)
    allowed = _merge_allowed_models(
        prev_allowed,
        all_models,
        models,
        prior_provider_models,
        force_include=[scoped] if config.model is not None else [],
    )
    if config.model is None and (previous_default not in all_models or previous_default not in allowed):
        raise _error("settings_changed", 409)
    selected = previous_default if not config.set_default and previous_default in all_models and previous_default in allowed else scoped
    if selected not in allowed:
        allowed.append(selected)
    provider, _, model = selected.partition("::")
    updates.update(llm_provider=provider, llm_model=model, default_chat_model=selected)
    updates["allowed_chat_models"] = allowed
    if config.provider == "openai_compatible":
        updates["openai_compatible_model_limits"] = {
            **({mid: limit for mid, limit in previous_limits.items() if f"openai_compatible::{mid}" in models} if same_endpoint else {}),
            **updates.get("openai_compatible_model_limits", {}),
        }
    connection_settings["_desktop_verified_identities"] = {name: entry["identity"] for name, entry in entries.items()}
    return _SavePlan(entries=entries, all_models=all_models, connection_settings=connection_settings, selected=selected)


async def _stage_save_default(
    config: SaveProviderRequest,
    checked: _CheckedProvider,
    updates: dict[str, Any],
    verified: dict[str, int],
    latest_models: set[str],
) -> _StagedDefault | None:
    """Rebuild the kept default outside the locks when this save would keep it selected."""
    db = await get_db()
    async with db.tx() as tx:
        await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR SHARE")
        locked = await _SettingsTransaction(tx).get_settings()
        raw_entries = await desktop_provider_catalog.load(tx)
    scoped = updates["default_chat_model"]
    previous_default = getattr(locked, "default_chat_model", None)
    if not previous_default or previous_default == scoped:
        return None
    if previous_default.partition("::")[0] != config.provider and rag.llm is not None:
        return None
    projected_updates = dict(updates)
    plan = _plan_save(
        locked,
        raw_entries,
        config,
        _connection_identity_for(config, checked),
        checked,
        verified,
        latest_models,
        projected_updates,
    )
    if plan.selected != previous_default:
        return None
    context = plan.all_models[previous_default]
    snapshot = {**plan.connection_settings, **projected_updates, "_desktop_verified_models": plan.all_models}
    try:
        staged = await asyncio.wait_for(_prepare_client(snapshot), timeout=_REBUILD_TIMEOUT_SECONDS)
    except Exception:
        return _StagedDefault(model=previous_default, context=context, staged=None, failed=True)
    return _StagedDefault(model=previous_default, context=context, staged=staged)


async def _persist(
    config: SaveProviderRequest,
    checked: _CheckedProvider,
    updates: dict[str, Any],
    verified: dict[str, int],
    latest_models: set[str],
    staged_default: _StagedDefault | None,
) -> tuple[dict[str, int], dict[str, Any], Any]:
    db = await get_db()
    async with db.tx() as tx:
        await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR UPDATE")
        settings = _SettingsTransaction(tx)
        locked = await settings.get_settings()
        if config.provider in _SUBSCRIPTION_PROVIDERS:
            try:
                identity = desktop_subscription_models.identity_for_snapshot(config.provider, _settings_dict(locked))
            except ValueError:
                raise _error("settings_changed", 409) from None
            if checked.subscription_identity is None or not hmac.compare_digest(identity, checked.subscription_identity):
                raise _error("settings_changed", 409)
        else:
            saved_key = await _request_key(config, locked)
            if saved_key != checked.api_key:
                if not saved_key:
                    raise _error("key_required")
                raise _SavedKeyChanged
            identity = desktop_provider_catalog.connection_identity(config.provider, config.base_url, checked.api_key)
        raw_entries = await desktop_provider_catalog.load(tx)
        scoped = updates["default_chat_model"]
        anchor_model = updates["llm_model"]
        plan = _plan_save(locked, raw_entries, config, identity, checked, verified, latest_models, updates)
        selected = plan.selected
        provider = selected.partition("::")[0]
        allowed = updates["allowed_chat_models"]
        rebuilt = None
        if selected != scoped and (provider == config.provider or rag.llm is None):
            if staged_default is None or (staged_default.model, staged_default.context) != (selected, plan.all_models.get(selected)):
                raise _error("settings_changed", 409)
            if not staged_default.failed:
                rebuilt = staged_default.staged
            elif config.model is None:
                raise _error("settings_changed", 409)
            else:
                selected = scoped
                updates.update(llm_provider=config.provider, llm_model=anchor_model, default_chat_model=scoped)
                if scoped not in allowed:
                    allowed.append(scoped)
        await settings.update_settings(updates)
        await desktop_provider_catalog.save(tx, plan.entries)
        if (
            config.provider == "openai"
            and selected == scoped
            and locked.llm_provider == "openai_compatible"
            and locked.llm_model == anchor_model
            and openai_address(locked.openai_compatible_base_url)
            and (not locked.openai_compatible_api_key or desktop_models.canonical_openai_root(locked.openai_compatible_base_url))
        ):
            old = f"openai_compatible::{locked.llm_model}"
            await tx.execute_raw("UPDATE conversations SET model=$1 WHERE model=$2", selected, old)
            await tx.execute_raw("UPDATE users SET default_chat_model=$1 WHERE default_chat_model=$2", selected, old)
    return plan.all_models, plan.connection_settings, rebuilt


async def _prepare_client(updates: dict[str, Any]) -> Any:
    staged = copy(rag)
    staged._app_settings = {**(rag._app_settings or {}), **updates}
    if "_desktop_verified_models" not in updates:
        staged._app_settings.pop("_desktop_verified_models", None)
    staged.desktop_context = None
    provider, model = updates["llm_provider"], updates["llm_model"]
    maximum = await staged._resolve_llm_max_tokens(provider, model)
    staged.llm = await staged._build_llm(provider, model, maximum)
    if staged.llm is None:
        raise ValueError("Provider unavailable")
    return staged


class _SavedKeyChanged(Exception):
    """Another save replaced the key that this one was reusing."""


async def _check_subscription_identity(provider: str, identity: str | None) -> None:
    try:
        live = _settings_dict(await repository.get_settings())
        current = desktop_subscription_models.identity_for_snapshot(provider, live)
    except ValueError:
        raise _error("settings_changed", 409) from None
    if current != identity:
        raise _error("settings_changed", 409)


async def _commit_selection(
    app: FastAPI,
    config: SaveProviderRequest,
    checked: _CheckedProvider,
    updates: dict[str, Any],
    staged: Any,
    staged_default: _StagedDefault | None,
) -> None:
    async with desktop_models.selection_lock:
        if getattr(app.state, "provider_stopping", False) or getattr(app.state, "quiescing", False):
            raise RuntimeError("Desktop is stopping")
        anchor_scoped = updates["default_chat_model"]
        verified, connections, rebuilt = await _persist(config, checked, updates, staged.verified_models, staged.latest_models, staged_default)
        settings = {**(rag._app_settings or {}), **connections, **updates, "_desktop_verified_models": verified}
        selected = updates["default_chat_model"]
        if selected == anchor_scoped:
            client, context = staged.llm, staged.desktop_context
        elif rebuilt is not None:
            client, context = rebuilt.llm, rebuilt.desktop_context
        else:
            client, context = rag.llm, rag.desktop_context
        # No await between the committed write and publishing the complete snapshot.
        rag._app_settings, rag.llm, rag.desktop_context = settings, client, context
        rag.agent_executor = rag.agent_executor_ui = None
        rag._request_prompt_cache.clear()
        invalidate_settings_cache()
        if rag.desktop_tools is not None:
            rag.desktop_tools.clear()


async def _finish_commit(
    app: FastAPI,
    config: SaveProviderRequest,
    checked: _CheckedProvider,
    updates: dict[str, Any],
    staged: Any,
    staged_default: _StagedDefault | None,
) -> None:
    commit = asyncio.create_task(_commit_selection(app, config, checked, updates, staged, staged_default))
    interrupted = False
    try:
        while not commit.done():
            try:
                await asyncio.shield(commit)
            except asyncio.CancelledError:
                interrupted = True
        commit.result()
    finally:
        if interrupted:
            raise asyncio.CancelledError


@router.put("")
async def save_provider(config: SaveProviderRequest, request: Request) -> ProviderSelection:
    if config.model is None and config.set_default:
        raise _error("invalid_settings")
    for attempt in range(_SAVE_ATTEMPTS):
        checked = await _check(config)
        if attempt and not checked.api_key:
            # The saved key this save was reusing is gone. Never fall back to saving without one.
            raise _error("key_required")
        try:
            return await _save_checked(request.app, config, checked)
        except _SavedKeyChanged:
            continue
    raise _error("settings_changed", 409)


async def _save_checked(app: FastAPI, config: SaveProviderRequest, checked: _CheckedProvider) -> ProviderSelection:
    catalog, key = checked.catalog, checked.api_key
    verified_models, latest_models = await _resolve_discovered_verified_models(config.provider, config.base_url, catalog)
    limits: dict[str, int] = {}
    if config.model is not None:
        selected = next((row for row in catalog.models if row.id == config.model), None)
        if not selected or (config.provider == "anthropic" and not selected.context_limit):
            raise _error("model_unavailable")
        scoped = f"{config.provider}::{config.model}"
        if config.model != config.model.strip() or len(scoped) > 512 or any(ord(char) < 32 for char in scoped):
            raise _error("model_unavailable")
        if config.provider == "ollama":
            context = verified_models.get(scoped) or selected.context_limit or config.context_limit
            if context is None:
                try:
                    context = await desktop_models.ollama_context(config.base_url, config.model)
                except Exception:
                    context = None
        else:
            context = selected.context_limit or config.context_limit
        if type(context) is not int or not 0 < context < 2**63:
            raise _error("context_size_required")
        verified_models[scoped] = context
        if config.provider == "openai" or (catalog.needs_context_size and not selected.context_limit):
            limits["context_limit"] = context
            if selected.max_output_tokens:
                limits["max_output_tokens"] = selected.max_output_tokens
        anchor_model = config.model
    else:
        if not verified_models:
            raise _error("context_size_required" if catalog.models else "model_unavailable")
        saved_default = getattr(await repository.get_settings(), "default_chat_model", None)
        anchor_scoped = (
            saved_default
            if saved_default in verified_models
            else next((model for model in verified_models if model in latest_models), next(iter(verified_models)))
        )
        anchor_model = anchor_scoped.partition("::")[2]
    scoped = f"{config.provider}::{anchor_model}"
    updates: dict[str, Any] = {
        "llm_provider": config.provider,
        "llm_model": anchor_model,
        "default_chat_model": scoped,
        "allowed_chat_models": [scoped],
    }
    if config.provider == "openai_compatible" and limits:
        updates["openai_compatible_model_limits"] = {config.model: limits}
    descriptor = MODEL_PROVIDERS[config.provider]
    key_field = "lmstudio_api_key" if config.provider == "lmstudio" else descriptor.llm_api_key_field
    if key_field and config.provider not in _SUBSCRIPTION_PROVIDERS:
        updates[key_field] = key
    if config.provider == "openai_compatible":
        updates["openai_compatible_catalog_provider"] = ""
    if descriptor.llm_connection:
        url = urlsplit(config.base_url)
        connection = descriptor.llm_connection
        updates[connection.base_url_field] = config.base_url
        if config.provider != "openai_compatible":
            updates.update(
                {
                    connection.protocol_field: url.scheme,
                    connection.host_field: url.hostname,
                    connection.port_field: url.port or (443 if url.scheme == "https" else 80),
                }
            )
    if key and config.provider not in _SUBSCRIPTION_PROVIDERS and encryption_key_mismatch_detected():
        raise _error("key_store", 503)
    try:
        staged_updates = {**checked.snapshot_fields, **updates, "_desktop_verified_models": verified_models}
        if checked.subscription_identity is not None:
            staged_updates["_desktop_verified_identities"] = {config.provider: checked.subscription_identity}
        if config.provider == "openai_compatible":
            active = rag._app_settings or {}
            requested_identity = desktop_provider_catalog.connection_identity(config.provider, config.base_url, key)
            try:
                active_identity = desktop_provider_catalog.connection_identity(
                    config.provider, active.get("openai_compatible_base_url") or "", active.get("openai_compatible_api_key") or ""
                )
            except (TypeError, ValueError):
                active_identity = None
            if requested_identity != active_identity:
                staged_updates["openai_compatible_model_limits"] = {config.model: limits} if limits else {}
        if config.provider in _SUBSCRIPTION_PROVIDERS:
            await _check_subscription_identity(config.provider, checked.subscription_identity)
        try:
            staged = await _prepare_client(staged_updates)
        except Exception:
            if config.model is None:
                raise _error("settings_changed", 409) from None
            raise
        staged.verified_models = verified_models
        staged.latest_models = latest_models
        staged_default = None if config.set_default else await _stage_save_default(config, checked, updates, verified_models, latest_models)
        await _finish_commit(app, config, checked, updates, staged, staged_default)
    except (HTTPException, _SavedKeyChanged):
        raise
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc) == "Encryption failed":
            raise _error("key_store", 503) from None
        if config.provider in _SUBSCRIPTION_PROVIDERS:
            await _check_subscription_identity(config.provider, checked.subscription_identity)
            raise _error("subscription_unavailable", 409) from None
        raise _error("provider_error", 502) from None
    return ProviderSelection(
        configured=True,
        provider=config.provider,
        base_url=config.base_url or None,
        model=anchor_model,
        context_limit=limits.get("context_limit"),
        has_key=bool(key) and config.provider not in _SUBSCRIPTION_PROVIDERS,
    )


def _desktop_available_model(provider: str, model_id: str, context: int | None, settings: Any = None) -> Any:
    from ragtime.indexer.routes import AvailableModel  # inline-import: keep

    host_provider_name = getattr(settings, "openai_compatible_provider_name", "") if provider == "openai_compatible" else None
    presentation = resolve_model_presentation(provider, model_id, host_provider_name=host_provider_name)
    return AvailableModel(
        id=model_id,
        name=presentation.friendly_name,
        provider=provider,
        context_limit=context,
        group=presentation.group,
        model_provider=presentation.model_provider,
        model_provider_label=presentation.model_provider_label,
        model_family=presentation.model_family,
        display_name=presentation.display_name,
        selector_label=presentation.selector_label,
        host_provider_label=presentation.host_provider_label,
        model_variant=presentation.model_variant,
        freshness_rank=presentation.freshness_rank,
    )


async def _catalog_response(settings: Any, verified: dict[str, int], *, allowed_only: bool) -> AvailableModelsResponse:
    from ragtime.indexer.routes import AvailableModelsResponse, ProviderModelState, _mark_latest_models  # inline-import: keep

    allowed = [model for model in (getattr(settings, "allowed_chat_models", None) or []) if model in verified]
    default = getattr(settings, "default_chat_model", None)
    default = default if default in allowed else None
    selected = {model: context for model, context in verified.items() if not allowed_only or model in allowed}
    if allowed_only and default in selected:
        selected = {default: selected[default], **{model: context for model, context in selected.items() if model != default}}
    models = []
    for scoped, context in selected.items():
        provider, _, model = scoped.partition("::")
        models.append(_desktop_available_model(provider, model, context, settings))
    _mark_latest_models(models, "")
    states = []
    model_providers = set(row.provider for row in models)
    for provider in LLM_PROVIDER_NAMES:
        _, key = _connection_fields(settings, provider)
        has_key = bool(key.strip()) and provider not in _SUBSCRIPTION_PROVIDERS
        connected = provider in model_providers
        configured = connected
        if not allowed_only and not configured:
            if provider in (*HOSTED, "openrouter"):
                configured = has_key
            elif provider == "openai_compatible":
                configured = has_key and bool(_safe_endpoint_url(settings, provider))
            elif provider in _SUBSCRIPTION_PROVIDERS:
                try:
                    desktop_subscription_models.identity_for_snapshot(provider, _settings_dict(settings))
                    configured = True
                except ValueError:
                    pass
        if configured:
            states.append(
                ProviderModelState(
                    provider=provider,
                    base_url=_safe_endpoint_url(settings, provider),
                    configured=True,
                    connected=connected,
                    available=connected,
                    has_key=has_key,
                )
            )
    return AvailableModelsResponse(
        models=models,
        default_model=default,
        automatic_default_model=default,
        current_model=default,
        discovered_model_identifiers=list(verified),
        allowed_models=allowed,
        provider_states=states,
    )


@router.get("/catalog", response_model=None)
async def provider_catalog() -> AvailableModelsResponse:
    async with desktop_models.selection_lock:
        db = await get_db()
        async with db.tx() as tx:
            await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR SHARE")
            settings = await _SettingsTransaction(tx).get_settings()
            verified = await read_verified_models(tx, settings)
        return await _catalog_response(settings, verified or {}, allowed_only=False)


async def _commit_preferences(app: FastAPI, preferences: ProviderPreferences) -> AvailableModelsResponse:
    async with desktop_models.selection_lock:
        if getattr(app.state, "provider_stopping", False) or getattr(app.state, "quiescing", False):
            raise _error("settings_changed", 409)
        db = await get_db()
        async with db.tx() as tx:
            await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR UPDATE")
            repository_tx = _SettingsTransaction(tx)
            locked = await repository_tx.get_settings()
            state = await read_verified_state(tx, locked)
            verified, identities = state if state is not None else (None, {})
            if preferences.allowed_models is None:
                if not verified or preferences.default_model not in verified:
                    raise _error("model_unavailable")
                allowed = [model for model in (getattr(locked, "allowed_chat_models", None) or []) if model in verified]
                if preferences.default_model not in allowed:
                    allowed.append(preferences.default_model)
            else:
                raw_allowed = preferences.allowed_models
                if (
                    not verified
                    or len(set(raw_allowed)) != len(raw_allowed)
                    or preferences.default_model not in raw_allowed
                    or any(model not in verified for model in raw_allowed)
                ):
                    raise _error("model_unavailable")
                allowed = list(raw_allowed)
                if preferences.known_models is not None:
                    known = set(preferences.known_models)
                    allowed_set = set(allowed)
                    for model in getattr(locked, "allowed_chat_models", None) or []:
                        if model in verified and model not in known and model not in allowed_set:
                            allowed.append(model)
                            allowed_set.add(model)
            provider, _, model = preferences.default_model.partition("::")
            values = locked.model_dump() if hasattr(locked, "model_dump") else vars(locked).copy()
            updates = {
                "llm_provider": provider,
                "llm_model": model,
                "default_chat_model": preferences.default_model,
                "allowed_chat_models": allowed,
            }
            snapshot = {**values, **updates, "_desktop_verified_models": verified, "_desktop_verified_identities": identities}
            staged = await _prepare_client(snapshot)
            await repository_tx.update_settings(updates)
        rag._app_settings, rag.llm, rag.desktop_context = snapshot, staged.llm, staged.desktop_context
        rag.agent_executor = rag.agent_executor_ui = None
        rag._request_prompt_cache.clear()
        invalidate_settings_cache()
        if rag.desktop_tools is not None:
            rag.desktop_tools.clear()
        for field, value in updates.items():
            setattr(locked, field, value)
        return await _catalog_response(locked, verified, allowed_only=False)


@router.patch("/preferences", response_model=None)
async def update_provider_preferences(preferences: ProviderPreferences, request: Request) -> AvailableModelsResponse:
    commit = asyncio.create_task(_commit_preferences(request.app, preferences))
    interrupted = False
    try:
        while not commit.done():
            try:
                await asyncio.shield(commit)
            except asyncio.CancelledError:
                interrupted = True
        return commit.result()
    except HTTPException:
        raise
    except Exception:
        raise _error("provider_error", 502) from None
    finally:
        if interrupted:
            raise asyncio.CancelledError


async def _commit_disconnect(app: FastAPI, provider: str) -> AvailableModelsResponse:
    async with AsyncExitStack() as stack:
        device_auth = getattr(app.state, "desktop_device_auth", None)
        if provider in {"github_copilot", "openai_codex"} and device_auth is not None and hasattr(device_auth, "hold_for_disconnect"):
            await stack.enter_async_context(device_auth.hold_for_disconnect(provider))
        claude_auth = getattr(app.state, "claude_code_auth", None)
        if provider == "claude_code" and claude_auth is not None and hasattr(claude_auth, "hold_for_disconnect"):
            await stack.enter_async_context(claude_auth.hold_for_disconnect())
        async with desktop_models.selection_lock:
            if getattr(app.state, "provider_stopping", False) or getattr(app.state, "quiescing", False):
                raise _error("settings_changed", 409)
            db = await get_db()
            async with db.tx() as tx:
                await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR UPDATE")
                repository_tx = _SettingsTransaction(tx)
                locked = await repository_tx.get_settings()
                entries = _valid_catalog(await desktop_provider_catalog.load(tx), locked)
                entries.pop(provider, None)
                updates: dict[str, Any]
                if provider in {"github_copilot", "openai_codex"}:
                    updates = dict(desktop_device_auth._CLEAR_FIELDS[provider])
                elif provider == "openai_compatible":
                    updates = {"openai_compatible_api_key": "", "openai_compatible_model_limits": {}}
                else:
                    descriptor = MODEL_PROVIDERS[provider]
                    key_field = "lmstudio_api_key" if provider == "lmstudio" else descriptor.llm_api_key_field
                    updates = {key_field: ""} if key_field and provider not in _SUBSCRIPTION_PROVIDERS else {}
                verified = {model: limit for entry in entries.values() for model, limit in entry["models"].items()}
                identities = {name: entry["identity"] for name, entry in entries.items()}
                allowed = [model for model in (getattr(locked, "allowed_chat_models", None) or []) if model in verified]
                updates["allowed_chat_models"] = allowed
                staged_llm, staged_context = rag.llm, rag.desktop_context
                if getattr(locked, "default_chat_model", None) not in allowed:
                    for new_default in allowed:
                        new_provider, _, new_model = new_default.partition("::")
                        updates.update(llm_provider=new_provider, llm_model=new_model, default_chat_model=new_default)
                        candidate = {**_settings_dict(locked), **updates, "_desktop_verified_models": verified, "_desktop_verified_identities": identities}
                        try:
                            staged = await _prepare_client(candidate)
                            staged_llm, staged_context = staged.llm, staged.desktop_context
                            break
                        except Exception:
                            updates.pop("llm_provider", None)
                            updates.pop("llm_model", None)
                    else:
                        updates.update(default_chat_model=None)
                        staged_llm = staged_context = None
                snapshot = {**_settings_dict(locked), **updates, "_desktop_verified_models": verified, "_desktop_verified_identities": identities}
                await repository_tx.update_settings(updates)
                await desktop_provider_catalog.save(tx, entries)
            remove_error = None
            if provider == "claude_code" and claude_auth is not None and hasattr(claude_auth, "remove_credentials"):
                try:
                    claude_auth.remove_credentials()
                except OSError as exc:
                    remove_error = exc
            rag._app_settings, rag.llm, rag.desktop_context = snapshot, staged_llm, staged_context
            rag.agent_executor = rag.agent_executor_ui = None
            rag._request_prompt_cache.clear()
            invalidate_settings_cache()
            if rag.desktop_tools is not None:
                rag.desktop_tools.clear()
            if remove_error is not None:
                raise _error("disconnect_partial", 500) from None
            for field, value in updates.items():
                setattr(locked, field, value)
            return await _catalog_response(locked, verified, allowed_only=False)


class RefreshProviderResponse(BaseModel):
    catalog: AvailableModelsResponse
    added_count: int
    removed_count: int
    missing_context_count: int
    default_changed: bool


@dataclass
class _StagedRefreshClient:
    """A client built outside the locks for a refresh; commit revalidates it against the locked state."""

    mode: Literal["none", "default", "promote", "clear"]
    model: str | None = None
    context: int | None = None
    identity: str | None = None
    staged: Any | None = None
    projected_candidates: frozenset[tuple[str, int | None, str | None]] = frozenset()


@dataclass
class _RefreshPlan:
    entries: dict[str, Any]
    final_models: dict[str, int]
    prior_models: set[str]
    verified: dict[str, int]
    identities: dict[str, str]
    allowed: list[str]
    updates: dict[str, Any]
    missing: int
    identity_changed: bool
    old_models: dict[str, int]
    previous_default: str | None
    default_changed: bool


def _compute_refresh_plan(
    locked: Any,
    raw_entries: dict[str, Any],
    provider: str,
    identity: str | None,
    checked: _CheckedProvider,
    discovered: dict[str, int],
    latest: set[str],
) -> _RefreshPlan:
    """Compute the refreshed catalog and selection without database writes or client builds."""
    entries = _valid_catalog(raw_entries, locked)
    identity_changed = provider not in entries and provider in raw_entries
    old_models = entries.get(provider, {}).get("models", {})
    prior_visibility_ids = set(old_models)
    if provider not in entries and provider in raw_entries:
        prior_visibility_ids = set(raw_entries[provider]["models"])
    prior_models = set(old_models) if provider in entries else prior_visibility_ids
    refreshed = dict(discovered)
    previous_limits = getattr(locked, "openai_compatible_model_limits", None) or {}
    for row in checked.catalog.models:
        scoped = f"{provider}::{row.id}"
        if not row.id or len(scoped) > 512 or any(ord(char) < 32 for char in scoped) or row.id != row.id.strip() or scoped in refreshed:
            continue
        context = None
        if provider == "openai_compatible":
            context = _limit_override_context(previous_limits.get(row.id))
        elif provider == "ollama":
            context = old_models.get(scoped)
        if type(context) is int and 0 < context < 2**63:
            refreshed[scoped] = context
    missing = sum(f"{provider}::{row.id}" not in refreshed for row in checked.catalog.models)
    if checked.catalog.models and not refreshed:
        raise _error("context_size_required")
    entries[provider] = {"identity": identity, "models": refreshed}
    prev_allowed = getattr(locked, "allowed_chat_models", None) or []
    previous_default = getattr(locked, "default_chat_model", None)
    priority = set(prev_allowed)
    if previous_default:
        priority.add(previous_default)
    _fit_catalog_limits(entries, provider, required_models={previous_default} if previous_default else set(), allowed_models=priority, latest_models=latest)
    final_models = entries[provider]["models"]
    verified = {model: limit for entry in entries.values() for model, limit in entry["models"].items()}
    identities = {name: entry["identity"] for name, entry in entries.items()}
    allowed = _merge_allowed_models(prev_allowed, verified, final_models, prior_visibility_ids)
    updates: dict[str, Any] = {"allowed_chat_models": allowed}
    if provider == "openai_compatible":
        live_ids = {row.id for row in checked.catalog.models}
        updates["openai_compatible_model_limits"] = {model: limit for model, limit in previous_limits.items() if model in live_ids}
    return _RefreshPlan(
        entries=entries,
        final_models=final_models,
        prior_models=prior_models,
        verified=verified,
        identities=identities,
        allowed=allowed,
        updates=updates,
        missing=missing,
        identity_changed=identity_changed,
        old_models=old_models,
        previous_default=previous_default,
        default_changed=previous_default not in allowed,
    )


def _refresh_snapshot(settings: Any, plan: _RefreshPlan) -> dict[str, Any]:
    return {
        **_settings_dict(settings),
        **plan.updates,
        "_desktop_verified_models": plan.verified,
        "_desktop_verified_identities": plan.identities,
    }


def _refresh_needs_rebuild(plan: _RefreshPlan, provider: str) -> bool:
    previous = plan.previous_default
    return bool(
        previous
        and previous.startswith(f"{provider}::")
        and (rag.llm is None or plan.identity_changed or plan.old_models.get(previous) != plan.final_models.get(previous))
    )


def _selection_for(model: str) -> dict[str, Any]:
    provider, _, raw_model = model.partition("::")
    return {"llm_provider": provider, "llm_model": raw_model, "default_chat_model": model}


def _is_provider_wide_failure(exc: Exception) -> bool:
    return isinstance(exc, httpx.ConnectError) or (isinstance(exc, desktop_models.ProviderFailure) and exc.code in _PROVIDER_WIDE_FAILURE_CODES)


def _candidate_key(model: str, plan: _RefreshPlan) -> tuple[str, int | None, str | None]:
    return model, plan.verified.get(model), plan.identities.get(model.partition("::")[0])


def _projected_candidates(plan: _RefreshPlan) -> frozenset[tuple[str, int | None, str | None]]:
    return frozenset(_candidate_key(model, plan) for model in plan.allowed)


async def _promote_refresh_default(saved: Any, plan: _RefreshPlan, provider: str, latest: set[str]) -> _StagedRefreshClient:
    candidates = sorted((model for model in plan.allowed if model.startswith(f"{provider}::")), key=lambda model: model not in latest)
    candidates.extend(model for model in plan.allowed if not model.startswith(f"{provider}::"))
    attempted_providers: set[str] = set()
    deadline = asyncio.timeout(_REFRESH_FALLBACK_TIMEOUT_SECONDS)
    try:
        async with deadline:
            for candidate in candidates:
                candidate_provider = candidate.partition("::")[0]
                if candidate_provider in attempted_providers:
                    continue
                snapshot = {
                    **_refresh_snapshot(saved, plan),
                    **_selection_for(candidate),
                }
                try:
                    staged = await asyncio.wait_for(_prepare_client(snapshot), timeout=_REFRESH_ATTEMPT_TIMEOUT_SECONDS)
                except TimeoutError:
                    # Per-attempt timeout: only this model failed, so try the next model of the same provider.
                    if deadline.expired():
                        raise
                    continue
                except Exception as exc:
                    if _is_provider_wide_failure(exc):
                        attempted_providers.add(candidate_provider)
                    continue
                return _StagedRefreshClient(
                    mode="promote",
                    model=candidate,
                    context=plan.verified.get(candidate),
                    identity=plan.identities.get(candidate_provider),
                    staged=staged,
                    projected_candidates=_projected_candidates(plan),
                )
    except TimeoutError:
        # The shared deadline expired before every viable candidate was tried: keep the saved default, do not clear it.
        raise _error("provider_error", 502) from None
    return _StagedRefreshClient(mode="clear", projected_candidates=_projected_candidates(plan))


async def _stage_refresh(
    saved: Any,
    raw_entries: dict[str, Any],
    config: ProviderRequest,
    checked: _CheckedProvider,
    discovered: dict[str, int],
    latest: set[str],
) -> _StagedRefreshClient:
    """Build the refreshed default client outside the locks; commit validates it."""
    provider = config.provider
    plan = _compute_refresh_plan(saved, raw_entries, provider, _connection_identity_for(config, checked), checked, discovered, latest)
    if plan.default_changed:
        return await _promote_refresh_default(saved, plan, provider, latest)
    if _refresh_needs_rebuild(plan, provider):
        staged = await asyncio.wait_for(_prepare_client(_refresh_snapshot(saved, plan)), timeout=_REBUILD_TIMEOUT_SECONDS)
        return _StagedRefreshClient(
            mode="default",
            model=plan.previous_default,
            context=plan.verified.get(plan.previous_default) if plan.previous_default is not None else None,
            identity=plan.identities.get(provider),
            staged=staged,
        )
    return _StagedRefreshClient(mode="none")


def _promotion_is_current(pre_staged: _StagedRefreshClient, plan: _RefreshPlan) -> bool:
    model = pre_staged.model
    return (
        pre_staged.mode == "promote"
        and model is not None
        and model in plan.allowed
        and pre_staged.context == plan.verified.get(model)
        and pre_staged.identity == plan.identities.get(model.partition("::")[0])
    )


def _clear_is_current(pre_staged: _StagedRefreshClient, plan: _RefreshPlan) -> bool:
    """Clearing is safe only if staging's failed attempts still describe the locked state, not just the survivors."""
    if pre_staged.mode != "clear":
        return False
    survivors_unchanged = all(_candidate_key(model, plan) in pre_staged.projected_candidates for model in plan.allowed)
    attempted_identities_unchanged = all(plan.identities.get(model.partition("::")[0]) == identity for model, _, identity in pre_staged.projected_candidates)
    return survivors_unchanged and attempted_identities_unchanged


def _default_rebuild_is_current(pre_staged: _StagedRefreshClient, plan: _RefreshPlan, provider: str) -> bool:
    return (
        pre_staged.mode == "default"
        and pre_staged.model == plan.previous_default
        and pre_staged.context == (plan.verified.get(plan.previous_default) if plan.previous_default is not None else None)
        and pre_staged.identity == plan.identities.get(provider)
    )


async def _commit_refresh(
    app: FastAPI,
    config: ProviderRequest,
    checked: _CheckedProvider,
    discovered: dict[str, int],
    latest: set[str],
    had_catalog_entry: bool,
    pre_staged: _StagedRefreshClient,
) -> RefreshProviderResponse:
    provider = config.provider
    async with desktop_models.selection_lock:
        if getattr(app.state, "provider_stopping", False) or getattr(app.state, "quiescing", False):
            raise _error("settings_changed", 409)
        db = await get_db()
        async with db.tx() as tx:
            await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR UPDATE")
            settings = _SettingsTransaction(tx)
            locked = await settings.get_settings()
            if provider in _SUBSCRIPTION_PROVIDERS:
                try:
                    identity = desktop_subscription_models.identity_for_snapshot(provider, _settings_dict(locked))
                except ValueError:
                    raise _error("settings_changed", 409) from None
                if checked.subscription_identity is None or not hmac.compare_digest(identity, checked.subscription_identity):
                    raise _error("settings_changed", 409)
            else:
                endpoint = _safe_endpoint_url(locked, provider)
                if MODEL_PROVIDERS[provider].llm_connection and (
                    not endpoint or desktop_provider_catalog._canonical_endpoint(endpoint) != desktop_provider_catalog._canonical_endpoint(config.base_url)
                ):
                    raise _error("settings_changed", 409)
                _, saved_key = _connection_fields(locked, provider)
                if saved_key != checked.api_key:
                    raise _error("settings_changed", 409)
                identity = desktop_provider_catalog.connection_identity(provider, config.base_url, checked.api_key)
            raw_entries = await desktop_provider_catalog.load(tx)
            if (provider in {"ollama", "llama_cpp", "lmstudio", "omlx"} or had_catalog_entry) and provider not in raw_entries:
                raise _error("settings_changed", 409)
            plan = _compute_refresh_plan(locked, raw_entries, provider, identity, checked, discovered, latest)
            updates = plan.updates
            staged_llm, staged_context = rag.llm, rag.desktop_context
            if plan.default_changed:
                if _promotion_is_current(pre_staged, plan):
                    if pre_staged.staged is None:
                        raise _error("settings_changed", 409)
                    updates.update(_selection_for(str(pre_staged.model)))
                    staged_llm, staged_context = pre_staged.staged.llm, pre_staged.staged.desktop_context
                elif not plan.allowed or _clear_is_current(pre_staged, plan):
                    updates["default_chat_model"] = None
                    staged_llm = staged_context = None
                else:
                    raise _error("settings_changed", 409)
            elif _refresh_needs_rebuild(plan, provider):
                if not _default_rebuild_is_current(pre_staged, plan, provider) or pre_staged.staged is None:
                    raise _error("settings_changed", 409)
                staged_llm, staged_context = pre_staged.staged.llm, pre_staged.staged.desktop_context
            snapshot = _refresh_snapshot(locked, plan)
            await settings.update_settings(updates)
            await desktop_provider_catalog.save(tx, plan.entries)
        rag._app_settings, rag.llm, rag.desktop_context = snapshot, staged_llm, staged_context
        rag.agent_executor = rag.agent_executor_ui = None
        rag._request_prompt_cache.clear()
        invalidate_settings_cache()
        if rag.desktop_tools is not None:
            rag.desktop_tools.clear()
        for field, value in updates.items():
            setattr(locked, field, value)
        from ragtime.indexer.routes import AvailableModelsResponse  # inline-import: keep

        RefreshProviderResponse.model_rebuild(_types_namespace={"AvailableModelsResponse": AvailableModelsResponse})
        return RefreshProviderResponse(
            catalog=await _catalog_response(locked, plan.verified, allowed_only=False),
            added_count=len(set(plan.final_models) - plan.prior_models),
            removed_count=len(plan.prior_models - set(plan.final_models)),
            missing_context_count=plan.missing,
            default_changed=plan.default_changed,
        )


@router.post("/{provider}/refresh", response_model=None)
async def refresh_provider(provider: str, request: Request) -> RefreshProviderResponse:
    if provider not in LLM_PROVIDER_NAMES:
        raise _error("invalid_settings", 404)
    async with desktop_models.selection_lock:
        db = await get_db()
        async with db.tx() as tx:
            await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR SHARE")
            saved = await _SettingsTransaction(tx).get_settings()
            raw_entries = await desktop_provider_catalog.load(tx)
            valid_entries = _valid_catalog(raw_entries, saved)
    had_catalog_entry = provider in raw_entries
    descriptor = MODEL_PROVIDERS[provider]
    endpoint = _safe_endpoint_url(saved, provider) if descriptor.llm_connection else ""
    if endpoint is None:
        raise _error("invalid_settings")
    if provider not in valid_entries:
        _, key = _connection_fields(saved, provider)
        configured = provider in (*HOSTED, "openrouter") and bool(key.strip())
        configured = configured or (provider == "openai_compatible" and bool(key.strip()) and bool(endpoint))
        if provider in _SUBSCRIPTION_PROVIDERS:
            try:
                desktop_subscription_models.identity_for_snapshot(provider, _settings_dict(saved))
                configured = True
            except ValueError:
                pass
        if not configured:
            raise _error("invalid_settings")
    try:
        config = ProviderRequest(provider=provider, base_url=endpoint) if descriptor.llm_connection else ProviderRequest(provider=provider)
    except ValueError:
        raise _error("invalid_settings") from None
    checked = await _check(config)
    discovered, latest = await _resolve_discovered_verified_models(provider, config.base_url, checked.catalog, refresh_ollama=True)
    try:
        pre_staged = await _stage_refresh(saved, raw_entries, config, checked, discovered, latest)
    except HTTPException:
        raise
    except Exception:
        raise _error("provider_error", 502) from None
    commit = asyncio.create_task(_commit_refresh(request.app, config, checked, discovered, latest, had_catalog_entry, pre_staged))
    interrupted = False
    try:
        while not commit.done():
            try:
                await asyncio.shield(commit)
            except asyncio.CancelledError:
                interrupted = True
        return commit.result()
    except HTTPException:
        raise
    except Exception:
        raise _error("provider_error", 502) from None
    finally:
        if interrupted:
            raise asyncio.CancelledError


@router.delete("/{provider}", response_model=None)
async def disconnect_provider(provider: str, request: Request) -> AvailableModelsResponse:
    if provider not in LLM_PROVIDER_NAMES:
        raise _error("invalid_settings", 404)
    commit = asyncio.create_task(_commit_disconnect(request.app, provider))
    interrupted = False
    try:
        while not commit.done():
            try:
                await asyncio.shield(commit)
            except asyncio.CancelledError:
                interrupted = True
        return commit.result()
    except HTTPException:
        raise
    except Exception:
        raise _error("provider_error", 502) from None
    finally:
        if interrupted:
            raise asyncio.CancelledError


async def desktop_available_models() -> AvailableModelsResponse:
    from ragtime.indexer.routes import AvailableModelsResponse, ProviderModelState, _mark_latest_models  # inline-import: keep

    async with desktop_models.selection_lock:
        db = await get_db()
        async with db.tx() as tx:
            await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR SHARE")
            settings = await _SettingsTransaction(tx).get_settings()
            catalog = await read_verified_models(tx, settings)
        if catalog is not None:
            response = await _catalog_response(settings, catalog, allowed_only=True)
            if response.default_model:
                response.default_model = response.default_model.partition("::")[2]
                response.current_model = response.default_model
            return response
        selection = await _read_selection()
        verified = rag.desktop_context
    if not selection.configured or not selection.provider or not selection.model:
        return AvailableModelsResponse()
    provider, model = selection.provider, selection.model
    scoped = f"{provider}::{model}"
    context = (verified[1] if verified and verified[0] == scoped else None) or selection.context_limit
    models = [_desktop_available_model(provider, model, context, settings)]
    _mark_latest_models(models, provider)
    return AvailableModelsResponse(
        models=models,
        default_model=model,
        automatic_default_model=scoped,
        current_model=model,
        discovered_model_identifiers=[scoped],
        allowed_models=[scoped],
        provider_states=[
            ProviderModelState(
                provider=provider, base_url=_safe_endpoint_url(settings, provider), configured=True, connected=True, available=True, has_key=selection.has_key
            )
        ],
    )
