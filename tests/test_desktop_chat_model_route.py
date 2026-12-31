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


@pytest.mark.anyio
async def test_desktop_create_conversation_clears_stale_personal_default(monkeypatch):
    settings = {
        "llm_provider": "openai_codex",
        "llm_model": "gpt-6.2-sol",
        "default_chat_model": "openai_codex::gpt-6.2-sol",
        "allowed_chat_models": ["openai_codex::gpt-6.2-sol"],
        "_desktop_verified_models": {"openai_codex::gpt-6.2-sol": 272000},
    }
    runtime = RAGComponents()
    runtime._app_settings = settings
    clear_default = AsyncMock()
    created_models: list[str] = []

    async def create_conv(**kwargs):
        created_models.append(kwargs["model"])
        return SimpleNamespace(id="new-chat", model=kwargs["model"])

    fake_prefs = SimpleNamespace(
        get_user_default_model=AsyncMock(return_value="ollama::stale"),
        clear_matching_personal_defaults=clear_default,
    )
    user = SimpleNamespace(id="owner", username="owner", displayName="Owner", role="user")
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(routes, "rag", runtime)
    monkeypatch.setattr(desktop_models, "snapshot", AsyncMock(return_value=runtime))
    monkeypatch.setattr(routes.repository, "get_settings", AsyncMock(return_value=SimpleNamespace(**settings)))
    monkeypatch.setattr(routes.repository, "create_conversation", create_conv)
    monkeypatch.setattr(routes, "_get_model_preferences_module", lambda: fake_prefs)
    monkeypatch.setattr(routes, "_assert_workspace_access", AsyncMock())
    monkeypatch.setattr(routes, "_to_conversation_response", lambda conv: conv)

    await routes.create_conversation(None, user=cast(Any, user))
    clear_default.assert_awaited_once_with("owner", None, "ollama::stale")
    assert created_models == ["openai_codex::gpt-6.2-sol"]


@pytest.mark.anyio
async def test_desktop_compaction_accepts_non_default_verified_model(monkeypatch):
    from ragtime.rag import components as rag_components

    runtime = RAGComponents()
    runtime._app_settings = {
        "llm_provider": "openai",
        "llm_model": "shared",
        "default_chat_model": "openai::shared",
        "allowed_chat_models": ["openai::shared", "openai_codex::gpt-6.2-sol"],
        "_desktop_verified_models": {"openai::shared": 64000, "openai_codex::gpt-6.2-sol": 272000},
    }
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(rag_components, "desktop_launch", lambda: object())
    lookup = AsyncMock(side_effect=AssertionError("unexpected global context lookup"))
    monkeypatch.setattr(rag_components, "get_context_limit", lookup)
    split_index, to_summarize = await routes._find_compaction_split_index_for_context(
        [],
        0,
        model="openai_codex::gpt-6.2-sol",
        desktop_view=runtime,
    )
    assert (split_index, to_summarize) == (0, [])
    lookup.assert_not_awaited()
    with pytest.raises(HTTPException) as error:
        await routes._find_compaction_split_index_for_context([], 0, model="ollama::unverified", desktop_view=runtime)
    assert error.value.status_code == 400


@pytest.mark.anyio
async def test_desktop_codex_context_headroom_uses_verified_catalog(monkeypatch):
    from ragtime.rag import components as rag_components

    runtime = RAGComponents()
    runtime._app_settings = {
        "llm_provider": "openai_codex",
        "llm_model": "gpt-6.2-sol",
        "default_chat_model": "openai_codex::gpt-6.2-sol",
        "allowed_chat_models": ["openai_codex::gpt-6.2-sol"],
        "_desktop_verified_models": {"openai_codex::gpt-6.2-sol": 272000},
    }
    monkeypatch.setattr(rag_components, "desktop_launch", lambda: object())
    lookup = AsyncMock(side_effect=AssertionError("unexpected global context lookup"))
    monkeypatch.setattr(rag_components, "get_context_limit", lookup)
    prompt = await runtime._build_context_headroom_prompt(
        chat_history=[],
        user_content="hello",
        model_id="gpt-6.2-sol",
        provider="openai_codex",
    )
    assert "272" in prompt or "272,000" in prompt or "272000" in prompt
    lookup.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("replace_marker", [False, True])
@pytest.mark.parametrize(
    "conv_model,admitted",
    [
        ("openai_codex::gpt-6.2-sol", True),
        ("ollama::llama3", False),
    ],
)
async def test_desktop_compact_route_preserves_model_and_rejects_unavailable(monkeypatch, replace_marker, conv_model, admitted):
    from ragtime.rag import components as rag_components

    runtime = RAGComponents()
    runtime._app_settings = {
        "llm_provider": "openai",
        "llm_model": "shared",
        "default_chat_model": "openai::shared",
        "allowed_chat_models": ["openai::shared", "openai_codex::gpt-6.2-sol"],
        "_desktop_verified_models": {"openai::shared": 64000, "openai_codex::gpt-6.2-sol": 272000},
    }
    now = datetime.now(timezone.utc)
    messages = [
        routes.ChatMessage(role="user", content="u1", message_id="m1", timestamp=now, events=[]),
        routes.ChatMessage(role="assistant", content="a1", message_id="m2", timestamp=now, events=[]),
        routes.ChatMessage(role="compaction", content="summary", message_id="m0", timestamp=now, events=[]),
        routes.ChatMessage(role="user", content="u2", message_id="m3", timestamp=now, events=[]),
        routes.ChatMessage(role="assistant", content="a2", message_id="m4", timestamp=now, events=[]),
    ]
    conversation = SimpleNamespace(
        id="chat-compact",
        user_id="owner",
        model=conv_model,
        active_task_id=None,
        active_branch_id=None,
        messages=messages,
    )
    start_compaction = AsyncMock(return_value="task-1")
    user = SimpleNamespace(id="owner", username="owner", displayName="Owner", role="user")
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(rag_components, "desktop_launch", lambda: object())
    monkeypatch.setattr(routes, "rag", runtime)
    monkeypatch.setattr(desktop_models, "snapshot", AsyncMock(return_value=runtime))
    monkeypatch.setattr(routes.repository, "check_conversation_access", AsyncMock(return_value=True))
    monkeypatch.setattr(routes.repository, "get_conversation", AsyncMock(return_value=conversation))
    monkeypatch.setattr(routes.repository, "get_chat_task", AsyncMock(return_value=SimpleNamespace(id="task-1")))
    monkeypatch.setattr(routes, "_assert_workspace_access", AsyncMock())
    monkeypatch.setattr(routes, "_assert_conversation_mutable", lambda *_: None)
    monkeypatch.setattr(routes, "_to_chat_task_response", lambda task: task)
    monkeypatch.setattr(routes.background_task_service, "start_compaction_async", start_compaction)
    monkeypatch.setattr(routes, "_find_compaction_split_index", lambda msgs, _keep: (2, msgs[:2]))

    request = routes.CompactConversationRequest(
        keep_recent_pairs=1,
        replace_message_index=2 if replace_marker else None,
        replace_message_id="m0" if replace_marker else None,
    )
    if admitted:
        await routes.compact_conversation("chat-compact", request=request, user=cast(Any, user))
        assert start_compaction.await_args is not None
        assert start_compaction.await_args.kwargs["model"] == "openai_codex::gpt-6.2-sol"
    else:
        with pytest.raises(HTTPException) as error:
            await routes.compact_conversation("chat-compact", request=request, user=cast(Any, user))
        assert error.value.status_code == 400
        detail = cast(object, error.value.detail)
        assert isinstance(detail, dict) and detail["code"] == "model_unavailable"
        start_compaction.assert_not_awaited()


@pytest.mark.anyio
async def test_desktop_update_model_reconciliation_atomic_and_explicit_preserved(monkeypatch):
    from contextlib import asynccontextmanager

    from ragtime.indexer.repository import IndexerRepository

    runtime = RAGComponents()
    runtime._app_settings = {
        "llm_provider": "openai_codex",
        "llm_model": "gpt-6.2-sol",
        "default_chat_model": "openai_codex::gpt-6.2-sol",
        "allowed_chat_models": ["openai_codex::gpt-6.2-sol"],
        "_desktop_verified_models": {"openai_codex::gpt-6.2-sol": 272000},
    }
    user = SimpleNamespace(id="owner", username="owner", displayName="Owner", role="user")
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(desktop_models, "snapshot", AsyncMock(return_value=runtime))
    monkeypatch.setattr(routes.repository, "get_settings", AsyncMock(return_value=SimpleNamespace(**runtime._app_settings)))
    monkeypatch.setattr(routes.repository, "check_conversation_access", AsyncMock(return_value=True))
    monkeypatch.setattr(routes.repository, "get_conversation", AsyncMock(return_value=SimpleNamespace(id="c1", model="gpt-4-turbo")))
    monkeypatch.setattr(routes, "_assert_workspace_access", AsyncMock())
    monkeypatch.setattr(routes, "_assert_conversation_mutable", lambda *_: None)
    monkeypatch.setattr(routes, "_to_conversation_response", lambda conv: conv)

    with pytest.raises(HTTPException) as missing_provider:
        await routes.update_conversation_model("c1", {"model": "gpt-6.2-sol"}, user=cast(Any, user))
    assert missing_provider.value.status_code == 400

    reconcile = AsyncMock(return_value=(SimpleNamespace(id="c1", model="openai_codex::gpt-6.2-sol"), True))
    monkeypatch.setattr(routes.repository, "reconcile_empty_conversation_model", reconcile)
    await routes.update_conversation_model(
        "c1",
        {"model": "gpt-6.2-sol", "provider": "openai_codex", "only_if_empty": True, "expected_model": "gpt-4-turbo"},
        user=cast(Any, user),
    )
    reconcile.assert_awaited_once_with("c1", expected_model="gpt-4-turbo", new_model="openai_codex::gpt-6.2-sol")

    reconcile.return_value = (SimpleNamespace(id="c1", model="ollama::chosen"), False)
    with pytest.raises(HTTPException) as conflict:
        await routes.update_conversation_model(
            "c1",
            {"model": "gpt-6.2-sol", "provider": "openai_codex", "only_if_empty": True, "expected_model": "gpt-4-turbo"},
            user=cast(Any, user),
        )
    assert conflict.value.status_code == 409

    explicit_update = AsyncMock(return_value=SimpleNamespace(id="c1", model="openai_codex::gpt-6.2-sol"))
    monkeypatch.setattr(routes.repository, "update_conversation_model", explicit_update)
    await routes.update_conversation_model("c1", {"model": "gpt-6.2-sol", "provider": "openai_codex"}, user=cast(Any, user))
    explicit_update.assert_awaited_once_with("c1", "openai_codex::gpt-6.2-sol")

    # Verify repository atomic lock and conflict guards directly.
    state = {"model": "gpt-4-turbo", "messages": [], "active_task_id": None}
    tx_updates = 0

    class FakeTx:
        async def query_raw(self, _sql, *args):
            assert args == ("c1",)
            return [{"id": "c1"}]

        class conversation:
            @staticmethod
            async def find_unique(**_kwargs):
                return SimpleNamespace(**state)

            @staticmethod
            async def update(*, data, **_kwargs):
                nonlocal tx_updates
                tx_updates += 1
                state["model"] = data["model"]
                return SimpleNamespace(**state)

    class FakeDb:
        @asynccontextmanager
        async def tx(self):
            yield FakeTx()

    repo = IndexerRepository()
    monkeypatch.setattr(repo, "_get_db", AsyncMock(return_value=FakeDb()))
    monkeypatch.setattr(repo, "_prisma_conversation_to_model", lambda row: SimpleNamespace(model=row.model, messages=row.messages, active_task_id=row.active_task_id))

    conv, ok = await repo.reconcile_empty_conversation_model("c1", expected_model="gpt-4-turbo", new_model="openai_codex::gpt-6.2-sol")
    assert ok and conv is not None and conv.model == "openai_codex::gpt-6.2-sol" and tx_updates == 1

    # Delayed request with old expected model, message added, or active task must refuse.
    for mutated in (
        {"model": "ollama::chosen", "messages": [], "active_task_id": None},
        {"model": "gpt-4-turbo", "messages": [{"role": "user"}], "active_task_id": None},
        {"model": "gpt-4-turbo", "messages": [], "active_task_id": "t1"},
    ):
        state.update(mutated)
        conv, ok = await repo.reconcile_empty_conversation_model("c1", expected_model="gpt-4-turbo", new_model="openai_codex::gpt-6.2-sol")
        assert not ok and conv is not None and tx_updates == 1
