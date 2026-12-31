import base64
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import HumanMessage

from ragtime.rag import components
from tests.desktop_provider_fakes import _responses


def codex_jwt(account):
    payload = base64.urlsafe_b64encode(json.dumps({"chatgpt_account_id": account}).encode()).decode().rstrip("=")
    return f"header.{payload}.signature"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stored,claim,expected", [("", "recovered", "recovered"), ("bad\nid", "valid", None), ("", "bad\nid", None), ("", "Valid_Id\r\n", None)]
)
async def test_codex_snapshot_account_recovery_and_validation(monkeypatch, stored, claim, expected):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = codex_settings() | {"openai_codex_access_token": codex_jwt(claim), "openai_codex_account_id": stored}
    model = await rag._build_llm("openai_codex", "model", 100)
    if expected is None:
        assert model is None
    else:
        assert model is not None
        assert model.default_headers["ChatGPT-Account-Id"] == expected
        await model.http_async_client.aclose()
        model.http_client.close()


def codex_settings():
    scoped = "openai_codex::model"
    return {
        "llm_provider": "openai_codex",
        "llm_model": "model",
        "default_chat_model": scoped,
        "allowed_chat_models": [scoped],
        "_desktop_verified_models": {scoped: 32000},
        "openai_codex_access_token": "snapshot-token",
        "openai_codex_account_id": "snapshot-account",
        "openai_codex_token_expires_at": datetime.now(timezone.utc) + timedelta(hours=1),
        "openai_codex_base_url": components.OPENAI_CODEX_DEFAULT_BASE_URL,
    }


@pytest.mark.anyio
async def test_codex_uses_verified_snapshot_and_isolated_transport(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global credential refresh"))
    monkeypatch.setattr(components, "ensure_openai_codex_token_fresh", refresh)
    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    assert model.openai_api_key.get_secret_value() == "snapshot-token"
    assert model.openai_api_base == components.OPENAI_CODEX_DEFAULT_BASE_URL
    assert model.default_headers["ChatGPT-Account-Id"] == "snapshot-account"
    assert not model.http_client.follow_redirects
    assert not model.http_async_client.follow_redirects
    assert not model.http_client.trust_env
    assert not model.http_async_client.trust_env
    assert model.http_async_client.timeout.read == components.LLM_REQUEST_TIMEOUT_SECONDS
    assert model.max_retries == 0
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        {"openai_codex_access_token": ""},
        {"openai_codex_account_id": ""},
        {"openai_codex_token_expires_at": None},
        {"openai_codex_token_expires_at": "invalid"},
        {"openai_codex_token_expires_at": "2000-01-01T00:00:00Z"},
        {"openai_codex_token_expires_at": "2030-01-01T00:00:00"},
        {"openai_codex_base_url": "https://evil.example"},
        {"allowed_chat_models": []},
        {"_desktop_verified_models": {}},
    ],
)
async def test_codex_rejects_unsafe_snapshot(monkeypatch, change):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = {**codex_settings(), **change}
    assert await rag._build_llm("openai_codex", "model", 100) is None


@pytest.mark.anyio
async def test_codex_output_budget_uses_verified_snapshot(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components, "get_output_limit", AsyncMock(side_effect=AssertionError("global metadata")))
    rag = components.RAGComponents()
    rag._app_settings = {**codex_settings(), "llm_max_tokens": 100000}
    assert await rag._resolve_chat_request_max_tokens("openai_codex", "model") == 32000


@pytest.mark.anyio
@pytest.mark.parametrize("terminal", ["completed", "false", "missing_status", "disconnected", "incomplete"])
async def test_codex_responses_require_real_completed_event_and_protocol_payload(monkeypatch, terminal):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global refresh"))
    monkeypatch.setattr(components, "ensure_openai_codex_token_fresh", refresh)
    captured = []
    events = list(_responses("model", False, "disconnected" if terminal == "disconnected" else "empty" if terminal == "incomplete" else ""))
    if terminal == "false":
        events[-1]["response"]["status"] = "in_progress"
    elif terminal == "missing_status":
        events[-1]["response"].pop("status")

    async def handle(request):
        captured.append(request)
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    await model.http_async_client._transport._delegate.aclose()
    model.http_async_client._transport._delegate = httpx.MockTransport(handle)
    chunks = [chunk async for chunk in model._astream_attempt([HumanMessage(content="hello")])]
    assert any(chunk.message.additional_kwargs.get("desktop_complete") for chunk in chunks) is (terminal == "completed")
    assert any(chunk.message.additional_kwargs.get("desktop_incomplete") for chunk in chunks) is (terminal != "completed")
    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == f"{components.OPENAI_CODEX_DEFAULT_BASE_URL}/responses"
    assert request.headers["authorization"] == "Bearer snapshot-token"
    assert request.headers["chatgpt-account-id"] == "snapshot-account"
    payload = json.loads(request.content)
    assert payload["store"] is False
    assert payload["stream"] is True
    assert payload["model"] == "model"
    assert "max_output_tokens" not in payload
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
@pytest.mark.parametrize("complete", [True, False])
async def test_codex_releases_tool_calls_only_after_true_completed_event(monkeypatch, complete):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    events = list(_responses("model", True, ""))
    if not complete:
        events[-1]["response"]["status"] = "in_progress"

    async def handle(request):
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    await model.http_async_client._transport._delegate.aclose()
    model.http_async_client._transport._delegate = httpx.MockTransport(handle)
    chunks = [chunk async for chunk in model._astream_attempt([HumanMessage(content="hello")])]
    assert any(getattr(chunk.message, "tool_call_chunks", None) for chunk in chunks) is complete
    assert any(chunk.message.additional_kwargs.get("desktop_incomplete") for chunk in chunks) is not complete
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_expired_cached_codex_fails_before_sending_or_refresh(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    refresh = AsyncMock(side_effect=AssertionError("global refresh"))
    monkeypatch.setattr(components, "ensure_openai_codex_token_fresh", refresh)
    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    model.token_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(components.desktop_models.ProviderFailure) as error:
        _ = [chunk async for chunk in model._astream_attempt([HumanMessage(content="hello")])]
    assert error.value.code == "authentication"
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_codex_sync_generation_fails_closed(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    for method in (model._stream, model._generate, model._stream_responses):
        with pytest.raises(components.desktop_models.ProviderFailure):
            method([])
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_codex_http_client_refuses_other_origins_before_sending(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    requests = []
    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    await model.http_async_client._transport._delegate.aclose()
    model.http_async_client._transport._delegate = httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(200))
    with pytest.raises(components.desktop_models.ProviderFailure):
        await model.http_async_client.post("https://evil.example/responses", headers={"Authorization": "Bearer snapshot-token"})
    assert not requests
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_codex_payload_normalization_runs_after_sdk_merges_extra_body(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    captured = []

    async def handle(request):
        captured.append(json.loads(request.content))
        events = _responses("model", False, "")
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    await model.http_async_client._transport._delegate.aclose()
    model.http_async_client._transport._delegate = httpx.MockTransport(handle)
    _ = [
        chunk
        async for chunk in model._astream_attempt(
            [HumanMessage(content="hello")], extra_body={"instructions": "test instructions", "unexpected": "drop", "store": True}
        )
    ]
    assert captured[0]["instructions"] == "test instructions"
    assert captured[0]["store"] is False
    assert "unexpected" not in captured[0]
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_codex_async_generation_preserves_incomplete_guard(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components, "require_generation", AsyncMock())

    async def handle(request):
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in _responses("model", False, "empty")) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    await model.http_async_client._transport._delegate.aclose()
    model.http_async_client._transport._delegate = httpx.MockTransport(handle)
    result = await model._agenerate([HumanMessage(content="hello")])
    assert result.generations[0].message.additional_kwargs["desktop_incomplete"]
    await model.http_async_client.aclose()
    model.http_client.close()


@pytest.mark.anyio
async def test_codex_auth_rejection_requires_reconnect_without_retry(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components, "require_generation", AsyncMock())
    refresh = AsyncMock(side_effect=AssertionError("global refresh"))
    monkeypatch.setattr(components, "ensure_openai_codex_token_fresh", refresh)
    requests = []

    async def handle(request):
        requests.append(request)
        return httpx.Response(401, json={"error": {"message": "private provider detail"}})

    rag = components.RAGComponents()
    rag._app_settings = codex_settings()
    model = await rag._build_llm("openai_codex", "model", 100)
    assert model is not None
    await model.http_async_client._transport._delegate.aclose()
    model.http_async_client._transport._delegate = httpx.MockTransport(handle)
    with pytest.raises(components.desktop_models.ProviderFailure) as error:
        _ = [chunk async for chunk in model._astream([HumanMessage(content="hello")])]
    resolution = components.RequestLLMResolution(llm=model, provider="openai_codex", model="model")
    event = rag._provider_error_stream_event(error.value, resolution)
    assert event is not None
    assert len(requests) == 1
    assert event["code"] == "authentication"
    assert "reconnect" in event["content"].lower()
    assert "private provider detail" not in event["content"]
    refresh.assert_not_awaited()
    await model.http_async_client.aclose()
    model.http_client.close()
