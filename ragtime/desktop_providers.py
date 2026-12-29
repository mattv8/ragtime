"""Explicit desktop chat provider setup, separate from server discovery."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import copy
from ipaddress import ip_address
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from ragtime import desktop_models
from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.core.database import get_db
from ragtime.core.encryption import encryption_key_mismatch_detected
from ragtime.desktop_models import HOSTED, ProviderModels, discover, failure_code, openai_address
from ragtime.indexer.repository import IndexerRepository, repository
from ragtime.rag import rag

if TYPE_CHECKING:
    from ragtime.indexer.routes import AvailableModelsResponse

Provider = Literal["ollama", "openai_compatible", "openai", "anthropic"]

_ERRORS = {
    "invalid_settings": "Check the provider settings.",
    "choose_openai": "Select OpenAI instead of OpenAI-compatible.",
    "key_required": "Enter an API key for this provider.",
    "context_size_required": "Enter the model's documented context size.",
    "model_unavailable": "Select a model returned by this provider.",
    "credentials": "Check your API key in Settings > AI provider.",
    "quota": "Check your AI provider's available credit.",
    "rate_limited": "The provider is rate limited. Try again shortly.",
    "unreachable": "Check your connection and the provider address.",
    "provider_error": "Unable to use this provider. Check Settings > AI provider.",
    "settings_changed": "The AI provider settings changed during this save. Check them and save again.",
    "key_store": "Unable to store the API key securely. Check your desktop key store.",
}

_SAVE_ATTEMPTS = 3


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
        if self.api_key.get_secret_value().startswith("enc::"):
            raise ValueError("Expected an unencrypted key")
        if self.provider in HOSTED:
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
        elif not path.endswith("/v1"):
            raise ValueError("Enter the full /v1 API root")
        self.base_url = self.base_url.rstrip("/")
        return self


class SaveProviderRequest(ProviderRequest):
    model: str = Field(min_length=1)
    context_limit: int | None = Field(None, strict=True, ge=1024, le=10000000)


class ProviderSelection(BaseModel):
    configured: bool = False
    provider: Provider | None = None
    base_url: str | None = None
    model: str | None = None
    context_limit: int | None = None
    needs: Literal["openai_key"] | None = None
    has_key: bool = False


async def _request_key(config: ProviderRequest) -> str:
    key = config.api_key.get_secret_value()
    if "api_key" not in config.model_fields_set and config.provider != "ollama":
        saved = await repository.get_settings()
        if saved.llm_provider == config.provider:
            if config.provider in HOSTED:
                key = getattr(saved, f"{config.provider}_api_key", "")
            else:
                previous = urlsplit(saved.openai_compatible_base_url or "")
                requested = urlsplit(config.base_url)
                if previous._replace(netloc=previous.netloc.lower(), path=previous.path.rstrip("/")) == requested._replace(netloc=requested.netloc.lower()):
                    key = saved.openai_compatible_api_key
    if config.provider in HOSTED and not key.strip():
        raise _error("key_required")
    return key


@router.get("")
async def current_provider() -> ProviderSelection:
    async with desktop_models.selection_lock:
        return await _read_selection()


async def _read_selection() -> ProviderSelection:
    settings = await repository.get_settings()
    provider = settings.llm_provider
    model = settings.llm_model
    if provider not in (*HOSTED, "ollama", "openai_compatible") or not model:
        return ProviderSelection()
    if provider == "openai_compatible" and openai_address(settings.openai_compatible_base_url):
        return ProviderSelection(provider="openai", model=model, needs="openai_key")
    scoped = f"{provider}::{model}"
    if settings.default_chat_model != scoped or settings.allowed_chat_models != [scoped]:
        return ProviderSelection()
    fields = {"provider": provider}
    if provider not in HOSTED:
        fields["base_url"] = settings.llm_ollama_base_url if provider == "ollama" else settings.openai_compatible_base_url
    try:
        config = ProviderRequest.model_validate(fields)
    except ValidationError:
        return ProviderSelection()
    limits = (settings.openai_compatible_model_limits or {}).get(model)
    context_limit = limits.get("context_limit") if isinstance(limits, dict) else getattr(limits, "context_limit", None)
    has_key = bool(getattr(settings, f"{provider}_api_key", ""))
    return ProviderSelection(
        configured=provider not in HOSTED or has_key,
        provider=config.provider,
        base_url=config.base_url or None,
        model=model,
        context_limit=context_limit,
        has_key=has_key,
    )


async def _check(config: ProviderRequest) -> tuple[ProviderModels, str]:
    try:
        key = await _request_key(config)
        return await discover(config.provider, config.base_url, key), key
    except HTTPException:
        raise
    except Exception as exc:
        reason = failure_code(exc)
        code = {"authentication": "credentials", "payment_required": "quota", "unavailable": "unreachable"}.get(reason, reason)
        raise _error(code, 502) from None


@router.post("/test")
async def test_provider(config: ProviderRequest) -> ProviderModels:
    catalog, _ = await _check(config)
    return catalog


class _SettingsTransaction(IndexerRepository):
    def __init__(self, tx: Any) -> None:
        super().__init__()
        self.tx = tx

    async def _get_db(self) -> Any:
        return self.tx


async def _persist(updates: dict[str, Any]) -> None:
    if updates["llm_provider"] == "openai":
        previous = await repository.get_settings()
        if previous.llm_provider == "openai_compatible" and openai_address(previous.openai_compatible_base_url) and previous.llm_model == updates["llm_model"]:
            db = await get_db()
            async with db.tx() as tx:
                await tx.query_raw("SELECT id FROM app_settings WHERE id='default' FOR UPDATE")
                settings = _SettingsTransaction(tx)
                locked = await settings.get_settings()
                await settings.update_settings(updates)
                if (
                    locked.llm_provider == "openai_compatible"
                    and locked.llm_model == updates["llm_model"]
                    and openai_address(locked.openai_compatible_base_url)
                    and (not locked.openai_compatible_api_key or desktop_models.canonical_openai_root(locked.openai_compatible_base_url))
                ):
                    old = f"openai_compatible::{locked.llm_model}"
                    await tx.execute_raw("UPDATE conversations SET model=$1 WHERE model=$2", updates["default_chat_model"], old)
                    await tx.execute_raw("UPDATE users SET default_chat_model=$1 WHERE default_chat_model=$2", updates["default_chat_model"], old)
            return
    await repository.update_settings(updates)


async def _prepare_client(updates: dict[str, Any]) -> Any:
    staged = copy(rag)
    staged._app_settings = {**(rag._app_settings or {}), **updates}
    staged.desktop_context = None
    provider, model = updates["llm_provider"], updates["llm_model"]
    maximum = await staged._resolve_llm_max_tokens(provider, model)
    staged.llm = await staged._build_llm(provider, model, maximum)
    if staged.llm is None:
        raise ValueError("Provider unavailable")
    return staged


class _SavedKeyChanged(Exception):
    """Another save replaced the key that this one was reusing."""


async def _commit_selection(app: FastAPI, config: SaveProviderRequest, key: str, updates: dict[str, Any], staged: Any) -> None:
    async with desktop_models.selection_lock:
        if getattr(app.state, "provider_stopping", False) or getattr(app.state, "quiescing", False):
            raise RuntimeError("Desktop is stopping")
        saved_key = await _request_key(config)
        if saved_key != key:
            if not saved_key:
                raise _error("key_required")
            raise _SavedKeyChanged
        settings = {**(rag._app_settings or {}), **updates}
        await _persist(updates)
        # No await between the committed write and publishing the complete snapshot.
        rag._app_settings, rag.llm, rag.desktop_context = settings, staged.llm, staged.desktop_context
        rag.agent_executor = rag.agent_executor_ui = None
        rag._request_prompt_cache.clear()
        invalidate_settings_cache()
        if rag.desktop_tools is not None:
            rag.desktop_tools.clear()


async def _finish_commit(app: FastAPI, config: SaveProviderRequest, key: str, updates: dict[str, Any], staged: Any) -> None:
    commit = asyncio.create_task(_commit_selection(app, config, key, updates, staged))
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
    for attempt in range(_SAVE_ATTEMPTS):
        catalog, key = await _check(config)
        if attempt and not key:
            # The saved key this save was reusing is gone. Never fall back to saving without one.
            raise _error("key_required")
        try:
            return await _save_checked(request.app, config, catalog, key)
        except _SavedKeyChanged:
            continue
    raise _error("settings_changed", 409)


async def _save_checked(app: FastAPI, config: SaveProviderRequest, catalog: ProviderModels, key: str) -> ProviderSelection:
    selected = next((row for row in catalog.models if row.id == config.model), None)
    if not selected or (config.provider == "anthropic" and not selected.context_limit):
        raise _error("model_unavailable")
    limits: dict[str, int] = {}
    if config.provider == "openai" or (catalog.needs_context_size and not selected.context_limit):
        context = selected.context_limit or config.context_limit
        if not context:
            raise _error("context_size_required")
        limits["context_limit"] = context
        if selected.max_output_tokens:
            limits["max_output_tokens"] = selected.max_output_tokens
    scoped = f"{config.provider}::{config.model}"
    updates: dict[str, Any] = {
        "llm_provider": config.provider,
        "llm_model": config.model,
        "default_chat_model": scoped,
        "allowed_chat_models": [scoped],
        "openai_compatible_api_key": key if config.provider == "openai_compatible" else "",
        "openai_api_key": key if config.provider == "openai" else "",
        "anthropic_api_key": key if config.provider == "anthropic" else "",
        "openai_compatible_base_url": config.base_url if config.provider == "openai_compatible" else "",
        "openai_compatible_model_limits": {config.model: limits} if limits else {},
        "openai_compatible_catalog_provider": "",
    }
    if config.provider == "ollama":
        url = urlsplit(config.base_url)
        updates.update(llm_ollama_base_url=config.base_url, llm_ollama_protocol=url.scheme, llm_ollama_host=url.hostname, llm_ollama_port=url.port or 80)
    if key and encryption_key_mismatch_detected():
        raise _error("key_store", 503)
    try:
        staged = await _prepare_client(updates)
        await _finish_commit(app, config, key, updates, staged)
    except (HTTPException, _SavedKeyChanged):
        raise
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc) == "Encryption failed":
            raise _error("key_store", 503) from None
        raise _error("provider_error", 502) from None
    return ProviderSelection(
        configured=True,
        provider=config.provider,
        base_url=config.base_url or None,
        model=config.model,
        context_limit=limits.get("context_limit"),
        has_key=bool(key),
    )


async def desktop_available_models() -> AvailableModelsResponse:
    from ragtime.indexer.routes import AvailableModel, AvailableModelsResponse, ProviderModelState  # inline-import: keep

    async with desktop_models.selection_lock:
        selection = await _read_selection()
        verified = rag.desktop_context
    if not selection.configured or not selection.provider or not selection.model:
        return AvailableModelsResponse()
    provider, model = selection.provider, selection.model
    scoped = f"{provider}::{model}"
    context = (verified[1] if verified and verified[0] == scoped else None) or selection.context_limit
    return AvailableModelsResponse(
        models=[AvailableModel(id=model, name=model, provider=provider, context_limit=context)],
        default_model=model,
        automatic_default_model=scoped,
        current_model=model,
        discovered_model_identifiers=[scoped],
        allowed_models=[scoped],
        provider_states=[ProviderModelState(provider=provider, configured=True, available=True)],
    )
