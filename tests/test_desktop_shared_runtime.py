from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from pydantic import SecretStr

from ragtime.rag import components


@pytest.mark.anyio
@pytest.mark.parametrize("provider", ["llama_cpp", "lmstudio", "omlx", "openrouter"])
async def test_verified_shared_provider_uses_guarded_client_and_isolated_transport(monkeypatch, provider):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    scoped = f"{provider}::model"
    rag._app_settings = {
        "allowed_chat_models": [scoped],
        "_desktop_verified_models": {scoped: 32000},
        "openrouter_api_key": "synthetic",
        "omlx_api_key": "synthetic",
    }
    monkeypatch.setattr(rag, "_resolve_provider_base_url", lambda *args: "http://localhost:1234")
    monkeypatch.setattr(components, "supports_reasoning", AsyncMock(return_value=False))
    monkeypatch.setattr(components, "supports_reasoning_effort", AsyncMock(return_value=False))
    monkeypatch.setattr(components, "supports_thinking_budget", AsyncMock(return_value=False))
    options = []
    monkeypatch.setattr(components, "_CopilotChatOpenAI", lambda **kwargs: options.append(kwargs) or kwargs)
    client = await rag._build_llm(provider, "model", 100)
    assert client is not None
    assert client["http_client"].follow_redirects is False
    assert client["http_async_client"].follow_redirects is False
    assert client["base_url"] == ("https://openrouter.ai/api/v1" if provider == "openrouter" else "http://localhost:1234/v1")
    assert await rag._resolve_chat_context_limit(provider, "model") == 32000
    rag._app_settings["llm_max_tokens"] = 1000000
    assert await rag._resolve_llm_max_tokens(provider, "model") == 32000
    await client["http_async_client"].aclose()
    client["http_client"].close()


@pytest.mark.anyio
async def test_new_provider_without_verified_snapshot_is_not_built(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    rag = components.RAGComponents()
    rag._app_settings = {"default_chat_model": "openrouter::model", "openrouter_api_key": "synthetic"}
    assert await rag._build_llm("openrouter", "model", 100) is None


@pytest.mark.anyio
@pytest.mark.parametrize("finish,complete", [("stop", True), ("length", False), (None, False)])
async def test_shared_adapter_applies_desktop_finish_guard(monkeypatch, finish, complete):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())

    async def stream(*args, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="reply"), generation_info={"finish_reason": finish})

    monkeypatch.setattr(components.ChatOpenAI, "_astream", stream)
    model = components._CopilotChatOpenAI(model="model", api_key=SecretStr("synthetic"))
    chunks = [chunk async for chunk in model._astream_attempt([])]
    assert any(chunk.message.additional_kwargs.get("desktop_complete") for chunk in chunks) is complete
    assert any(chunk.message.additional_kwargs.get("desktop_incomplete") for chunk in chunks) is not complete
