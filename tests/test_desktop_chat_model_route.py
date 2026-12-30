from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from ragtime import desktop_models
from ragtime.indexer import routes
from ragtime.rag.components import RAGComponents


@pytest.mark.anyio
@pytest.mark.parametrize("model,admitted", [("anthropic::shared", True), ("ollama::shared", False)])
async def test_send_preserves_verified_scope_and_rejects_unavailable_scope(monkeypatch, model, admitted):
    settings = {
        "llm_provider": "openai",
        "llm_model": "shared",
        "default_chat_model": "openai::shared",
        "allowed_chat_models": ["openai::shared", "anthropic::shared"],
        "_desktop_verified_models": {"openai::shared": 8000, "anthropic::shared": 16000},
    }
    runtime = RAGComponents()
    runtime._app_settings = settings
    runtime._core_ready = True
    runtime.process_query = AsyncMock(return_value="answer")
    now = datetime.now(timezone.utc)
    conversation = SimpleNamespace(
        id="chat",
        user_id="owner",
        model=model,
        title="Chat",
        workspace_id=None,
        disabled_builtin_tool_ids=[],
        messages=[SimpleNamespace(role="user", content="hello", timestamp=now)],
    )
    user = SimpleNamespace(id="owner", username="owner", displayName="Owner", role="user")
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(routes, "rag", runtime)
    monkeypatch.setattr(desktop_models, "snapshot", AsyncMock(return_value=runtime))
    monkeypatch.setattr(routes.repository, "get_settings", AsyncMock(return_value=SimpleNamespace(**settings)))
    monkeypatch.setattr(routes.repository, "check_conversation_access", AsyncMock(return_value=True))
    monkeypatch.setattr(routes.repository, "get_conversation", AsyncMock(return_value=conversation))
    monkeypatch.setattr(routes.repository, "add_message", AsyncMock(return_value=conversation))
    monkeypatch.setattr(routes, "_assert_workspace_access", AsyncMock())
    monkeypatch.setattr(routes, "_assert_conversation_mutable", lambda *_: None)
    monkeypatch.setattr(routes, "_resolve_workspace_runtime_scope", AsyncMock(return_value=(None, set(), None)))
    monkeypatch.setattr(routes, "authorize_inbound", AsyncMock())
    monkeypatch.setattr(routes, "require_chat_generation", AsyncMock())
    monkeypatch.setattr(routes, "_persist_generation_failure_message", AsyncMock())
    monkeypatch.setattr(routes, "schedule_title_generation", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "create_usage_attempt", AsyncMock(return_value="attempt"))
    monkeypatch.setattr(routes, "finalize_usage_attempt", AsyncMock())
    monkeypatch.setattr(routes, "_to_conversation_response", lambda conv: conv)

    if admitted:
        await routes.send_message("chat", routes.SendMessageRequest(message="hello"), user=cast(Any, user))
        assert runtime.process_query.await_args is not None
        assert runtime.process_query.await_args.kwargs["conversation_model"] == model
        assert conversation.model == model
    else:
        with pytest.raises(HTTPException) as error:
            await routes.send_message("chat", routes.SendMessageRequest(message="hello"), user=cast(Any, user))
        detail = cast(object, error.value.detail)
        assert isinstance(detail, dict)
        assert detail["code"] == "model_unavailable"
        assert "Reconnect" in detail["message"]
        runtime.process_query.assert_not_awaited()


@pytest.mark.anyio
async def test_desktop_selection_uses_snapshot_and_legacy_checks(monkeypatch):
    runtime = RAGComponents()
    runtime._app_settings = {
        "llm_provider": "openai",
        "llm_model": "shared",
        "default_chat_model": "openai::shared",
        "allowed_chat_models": ["openai::shared", "anthropic::shared"],
        "_desktop_verified_models": {"openai::shared": 8000, "anthropic::shared": 16000},
    }
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(desktop_models, "snapshot", AsyncMock(return_value=runtime))
    settings = SimpleNamespace(**runtime._app_settings)
    await routes._validate_conversation_model_selection(provider="anthropic", model_id="shared", settings=settings)
    del runtime._app_settings["_desktop_verified_models"]
    await routes._validate_conversation_model_selection(provider="openai", model_id="shared", settings=settings)
    runtime._app_settings["default_chat_model"] = "anthropic::shared"
    with pytest.raises(HTTPException):
        await routes._validate_conversation_model_selection(provider="anthropic", model_id="shared", settings=settings)
