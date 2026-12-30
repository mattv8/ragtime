from unittest.mock import AsyncMock

import pytest

from ragtime.rag import components


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: object())
    monkeypatch.setattr(components.desktop_models, "snapshot", AsyncMock(side_effect=lambda rag: rag))
    rag = components.RAGComponents()
    rag._app_settings = {
        "llm_provider": "openai",
        "llm_model": "shared",
        "default_chat_model": "openai::shared",
        "allowed_chat_models": ["openai::shared", "anthropic::shared"],
        "_desktop_verified_models": {"openai::shared": 8000, "anthropic::shared": 16000},
    }
    return rag


@pytest.mark.asyncio
async def test_verified_scoped_selection_does_not_fall_back_to_same_named_provider(runtime, monkeypatch):
    client = object()
    build = AsyncMock(return_value=client)
    monkeypatch.setattr(runtime, "_build_llm", build)
    monkeypatch.setattr(runtime, "_resolve_chat_request_max_tokens", AsyncMock(return_value=100))
    result = await runtime._get_request_scoped_llm("anthropic::shared")
    assert result.llm is client
    assert result.provider == "anthropic"
    build.assert_awaited_once_with("anthropic", "shared", 100)


@pytest.mark.asyncio
async def test_builder_rejects_unverified_or_hidden_selection(runtime, monkeypatch):
    monkeypatch.setattr(components.desktop_models, "openai_options", AsyncMock(side_effect=AssertionError("unexpected builder")))
    runtime._app_settings["openai_api_key"] = "synthetic"
    runtime._app_settings["allowed_chat_models"] = ["anthropic::shared"]
    assert await runtime._build_llm("openai", "shared", 100) is None
    runtime._app_settings["allowed_chat_models"] = ["openai::shared"]
    runtime._app_settings["_desktop_verified_models"] = {}
    assert await runtime._build_llm("openai", "shared", 100) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1, True, "8000", None])
async def test_invalid_verified_context_fails_closed(runtime, limit):
    runtime._app_settings["_desktop_verified_models"]["openai::shared"] = limit
    result = await runtime._get_request_scoped_llm("openai::shared")
    assert result.llm is None
    with pytest.raises(components.ChatContextWindowExceededError):
        await runtime._resolve_chat_context_limit("openai", "shared")


@pytest.mark.asyncio
async def test_verified_context_is_used_without_provider_lookup(runtime, monkeypatch):
    monkeypatch.setattr(components.desktop_models, "hosted_limits", AsyncMock(side_effect=AssertionError("network")))
    assert await runtime._resolve_chat_context_limit("anthropic", "shared") == 16000


@pytest.mark.asyncio
async def test_absent_map_preserves_exact_default_only(runtime, monkeypatch):
    del runtime._app_settings["_desktop_verified_models"]
    monkeypatch.setattr(runtime, "_build_llm", AsyncMock(return_value=object()))
    monkeypatch.setattr(runtime, "_resolve_chat_request_max_tokens", AsyncMock(return_value=100))
    assert (await runtime._get_request_scoped_llm("openai::shared")).llm is not None
    assert (await runtime._get_request_scoped_llm("anthropic::shared")).llm is None
    runtime._app_settings["default_chat_model"] = "anthropic::shared"
    assert (await runtime._get_request_scoped_llm("anthropic::shared")).llm is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mapping", [None, [], "invalid", {}])
async def test_present_invalid_map_never_falls_back_to_default(runtime, mapping, monkeypatch):
    runtime._app_settings["_desktop_verified_models"] = mapping
    build = AsyncMock(return_value=object())
    monkeypatch.setattr(runtime, "_build_llm", build)
    assert (await runtime._get_request_scoped_llm("openai::shared")).llm is None
    build.assert_not_awaited()


@pytest.mark.asyncio
async def test_builder_accepts_verified_nondefault_model(runtime, monkeypatch):
    runtime._app_settings["anthropic_api_key"] = "synthetic"
    client = object()
    monkeypatch.setattr(components.desktop_models, "hosted_limits", AsyncMock(return_value=components.desktop_models.ProviderModel(id="shared", name="shared")))
    monkeypatch.setattr(components.desktop_models, "DesktopChatAnthropic", lambda **kwargs: client)
    assert await runtime._build_llm("anthropic", "shared", 100) is client


@pytest.mark.asyncio
async def test_unscoped_nondefault_model_is_not_admitted(runtime, monkeypatch):
    runtime._app_settings["allowed_chat_models"].append("openai::other")
    runtime._app_settings["_desktop_verified_models"]["openai::other"] = 8000
    build = AsyncMock(return_value=object())
    monkeypatch.setattr(runtime, "_build_llm", build)
    assert (await runtime._get_request_scoped_llm("other")).llm is None
    build.assert_not_awaited()
