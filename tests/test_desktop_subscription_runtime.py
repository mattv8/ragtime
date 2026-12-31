from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from ragtime.rag import components


def copilot_settings():
    scoped = "github_copilot::model"
    return {
        "llm_provider": "github_copilot",
        "llm_model": "model",
        "default_chat_model": scoped,
        "allowed_chat_models": [scoped],
        "_desktop_verified_models": {scoped: 32000},
        "github_copilot_access_token": "snapshot-token",
        "github_copilot_token_expires_at": datetime.now(timezone.utc) + timedelta(hours=1),
    }


@pytest.mark.anyio
async def test_verified_copilot_builds_with_snapshot_and_safe_fixed_endpoint(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global refresh"))
    monkeypatch.setattr(components, "ensure_copilot_token_fresh", refresh)
    rag = components.RAGComponents()
    rag._app_settings = copilot_settings()
    model = await rag._build_llm("github_copilot", "model", 100)

    assert model is not None
    assert model.openai_api_key.get_secret_value() == "snapshot-token"
    assert model.openai_api_base == components.COPILOT_DEFAULT_BASE_URL
    assert model.http_client.follow_redirects is False
    assert model.http_async_client.follow_redirects is False
    assert model.max_retries == 0
    assert "token_expires_at" not in model._get_request_payload([])
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        {"github_copilot_access_token": ""},
        {"github_copilot_token_expires_at": None},
        {"github_copilot_token_expires_at": "invalid"},
        {"github_copilot_token_expires_at": "2030-01-01T00:00:00"},
        {"github_copilot_token_expires_at": "2000-01-01T00:00:00+00:00"},
        {"github_copilot_enterprise_url": "enterprise.example"},
        {"github_copilot_base_url": "https://evil.example"},
        {"allowed_chat_models": []},
        {"_desktop_verified_models": {}},
    ],
)
async def test_copilot_rejects_unverified_or_unsafe_snapshot(monkeypatch, change):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = {**copilot_settings(), **change}
    assert await rag._build_llm("github_copilot", "model", 100) is None


@pytest.mark.anyio
async def test_copilot_uses_verified_output_budget_without_global_metadata(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components, "get_output_limit", AsyncMock(side_effect=AssertionError("global metadata")))
    rag = components.RAGComponents()
    rag._app_settings = {**copilot_settings(), "llm_max_tokens": 100000}
    assert await rag._resolve_chat_request_max_tokens("github_copilot", "model") == 32000


@pytest.mark.anyio
async def test_expired_copilot_resolution_requests_reconnect(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = {**copilot_settings(), "github_copilot_token_expires_at": "2000-01-01T00:00:00Z"}
    resolution = await rag._get_request_scoped_llm(None)
    assert resolution.llm is None
    assert "reconnect" in resolution.error_message.lower()


@pytest.mark.anyio
@pytest.mark.parametrize("finish,complete", [("stop", True), ("length", False), (None, False)])
async def test_copilot_stream_requires_confirmed_finish(monkeypatch, finish, complete):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())

    async def stream(*args, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="reply"), generation_info={"finish_reason": finish})

    monkeypatch.setattr(components.ChatOpenAI, "_astream", stream)
    rag = components.RAGComponents()
    rag._app_settings = copilot_settings()
    model = await rag._build_llm("github_copilot", "model", 100)
    assert model is not None
    chunks = [chunk async for chunk in model._astream_attempt([])]
    assert any(chunk.message.additional_kwargs.get("desktop_complete") for chunk in chunks) is complete
    assert any(chunk.message.additional_kwargs.get("desktop_incomplete") for chunk in chunks) is not complete
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_copilot_nonstream_generation_uses_guarded_stream(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components, "require_generation", AsyncMock())

    async def stream(*args, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="reply"), generation_info={"finish_reason": "length"})

    monkeypatch.setattr(components.ChatOpenAI, "_astream", stream)
    rag = components.RAGComponents()
    rag._app_settings = copilot_settings()
    model = await rag._build_llm("github_copilot", "model", 100)
    assert model is not None
    result = await model._agenerate([])
    assert result.generations[0].message.additional_kwargs["desktop_incomplete"]
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_expired_cached_copilot_cannot_send_or_refresh(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global refresh"))
    monkeypatch.setattr(components, "ensure_copilot_token_fresh", refresh)
    rag = components.RAGComponents()
    rag._app_settings = copilot_settings()
    model = await rag._build_llm("github_copilot", "model", 100)
    assert model is not None
    model.token_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(components.desktop_models.ProviderFailure) as error:
        _ = [chunk async for chunk in model._astream_attempt([])]
    assert error.value.code == "authentication"
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_rejected_copilot_credential_does_not_retry_and_reports_reconnect(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components, "require_generation", AsyncMock())
    refresh = AsyncMock(side_effect=AssertionError("global refresh"))
    monkeypatch.setattr(components, "ensure_copilot_token_fresh", refresh)
    calls = 0

    async def stream(*args, **kwargs):
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", components.COPILOT_DEFAULT_BASE_URL)
        raise httpx.HTTPStatusError("rejected", request=request, response=httpx.Response(401, request=request))
        yield

    monkeypatch.setattr(components.ChatOpenAI, "_astream", stream)
    rag = components.RAGComponents()
    rag._app_settings = copilot_settings()
    model = await rag._build_llm("github_copilot", "model", 100)
    assert model is not None
    with pytest.raises(components.desktop_models.ProviderFailure) as error:
        _ = [chunk async for chunk in model._astream([])]
    resolution = components.RequestLLMResolution(llm=model, provider="github_copilot", model="model")
    event = rag._provider_error_stream_event(error.value, resolution)
    assert event is not None
    assert calls == 1
    assert event["code"] == "authentication"
    assert "reconnect" in event["content"].lower()
    assert "reconnect" in rag._chat_runtime_error_message(error.value, resolution).lower()
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_copilot_sync_entrypoints_fail_closed(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = copilot_settings()
    model = await rag._build_llm("github_copilot", "model", 100)
    assert model is not None
    with pytest.raises(components.desktop_models.ProviderFailure):
        model._stream([])
    with pytest.raises(components.desktop_models.ProviderFailure):
        model._generate([])
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_desktop_cached_copilot_never_refreshes_from_global_repository(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global credential refresh"))
    monkeypatch.setattr(components, "ensure_copilot_token_fresh", refresh)
    rag = components.RAGComponents()
    rag._app_settings = {"llm_provider": "github_copilot"}
    rag.llm = object()

    await rag._ensure_copilot_llm_fresh()

    refresh.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("adapter", "refresh_name"),
    [
        ("_CopilotChatOpenAI", "ensure_copilot_token_fresh"),
        ("_OpenAICodexChatOpenAI", "ensure_openai_codex_token_fresh"),
    ],
)
async def test_desktop_adapter_never_refreshes_global_credentials(monkeypatch, adapter, refresh_name):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global credential refresh"))
    monkeypatch.setattr(components, refresh_name, refresh)
    model = getattr(components, adapter)(model="model", api_key="synthetic")

    assert await model._refresh_expired_copilot_token() is False
    refresh.assert_not_awaited()
