import asyncio
import itertools
import json
import logging
import os
import ssl
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import FastAPI, HTTPException
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import StructuredTool

from ragtime import desktop_data, desktop_models
from ragtime import desktop_providers as providers
from ragtime.core.encryption import reset_key_mismatch_state
from ragtime.desktop_models import _openai_limits
from ragtime.indexer import background_tasks, routes, title_generation
from ragtime.indexer.models import ChatTaskStatus
from ragtime.indexer.task_policy import make_execution_policy
from ragtime.rag import components
from tests import test_background_task_outcomes as outcomes
from tests.content_protection_support import use_disabled_content_protection
from tests.desktop_provider_fakes import (
    CLASSIC,
    CLAUDE,
    KEY,
    PSEUDO_CALL,
    REASONING,
    THINKING,
    ProviderServer,
    _messages,
    _responses,
    chat_event,
    unconfirmed_replies,
)
from tests.generation_policy_test_support import enabled_generation_policy
from tests.test_desktop_providers import CatalogDatabase, CatalogSettings

ROOT = "/desktop/provider"
CASES = (("openai", CLASSIC, "/v1/chat/completions"), ("openai", REASONING, "/v1/responses"), ("anthropic", CLAUDE, "/v1/messages"))
TOOLS = [{"name": "lookup", "description": "Look up data", "parameters": {"type": "object", "properties": {}}}]


class StartupSettings(SimpleNamespace):
    def model_dump(self) -> dict[str, Any]:
        return vars(self).copy()


class StartupTransaction:
    """Synthetic startup transaction: locked settings, and no verified-model catalog row (legacy fallback)."""

    def __init__(self, settings: StartupSettings) -> None:
        self.settings = settings
        self.active = False
        self.queries: list[str] = []

    async def query_raw(self, query: str, *args: Any) -> list[dict[str, Any]]:
        assert self.active
        self.queries.append(query)
        return [] if "desktop_verified_models" in query else [{"id": "default"}]


class StartupDatabase:
    def __init__(self, transaction: StartupTransaction) -> None:
        self.transaction = transaction

    @asynccontextmanager
    async def tx(self) -> AsyncIterator[StartupTransaction]:
        self.transaction.active = True
        try:
            yield self.transaction
        finally:
            self.transaction.active = False


class HostedModelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = ProviderServer()
        self.enterContext(enabled_generation_policy("user-1"))
        await self.enterAsyncContext(self.server.serve())
        self.saved = SimpleNamespace(llm_provider="ollama", llm_model="", openai_compatible_api_key="previous", openai_compatible_model_limits={})
        self.enterContext(patch.object(providers.repository, "get_settings", return_value=self.saved))
        update = self.enterContext(patch.object(providers.repository, "update_settings", side_effect=lambda data: vars(self.saved).update(data)))
        self.enterContext(patch.object(providers, "get_db", return_value=CatalogDatabase(self.saved, update)))
        self.enterContext(patch.object(providers, "_SettingsTransaction", CatalogSettings))
        self.enterContext(
            patch.object(providers.desktop_provider_catalog, "desktop_launch", return_value=SimpleNamespace(encryption_key="synthetic-profile-key"))
        )
        self.rag = components.RAGComponents()
        self.enterContext(patch.object(providers, "rag", self.rag))
        # Another suite may have left the process-wide key mismatch flag set.
        reset_key_mismatch_state()
        self.enterContext(patch.object(components, "desktop_launch", return_value=object()))
        self.enterContext(patch.object(desktop_models, "selection_lock", asyncio.Lock()))
        app = FastAPI()
        app.include_router(providers.router)
        self.app = app
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))

    async def test_saved_selection_and_provider_scoped_credentials(self) -> None:
        for provider, model, _ in CASES:
            request = {"provider": provider, "api_key": KEY}
            tested = (await self.client.post(ROOT + "/test", json=request)).json()
            if provider == "anthropic":
                self.assertEqual(
                    tested,
                    {
                        "needs_context_size": False,
                        "models": [
                            {
                                "id": CLAUDE,
                                "name": "Claude Fixture",
                                "context_limit": 32000,
                                "provider": "anthropic",
                                "group": "Claude",
                                "host_provider_label": "Anthropic",
                                "model_provider": "anthropic",
                                "model_provider_label": "Anthropic",
                                "model_family": "Claude",
                                "model_variant": "Fixture",
                                "display_name": "Fixture",
                                "selector_label": "Anthropic Claude Fixture",
                                "freshness_rank": None,
                                "is_latest": False,
                            }
                        ],
                    },
                )
                self.assertEqual(self.server.requests[-1][1], "/v1/models?after_id=retired")
            else:
                self.assertEqual([row["id"] for row in tested["models"]], [CLASSIC, REASONING, "ft:gpt-audio:fixture"])
                self.assertTrue(tested["needs_context_size"])
            saved = await self.client.put(ROOT, json={**request, "model": model, "context_limit": 4096})
            self.assertNotIn(KEY, saved.text)
            context = {CLASSIC: 64000, REASONING: 128000, CLAUDE: None}[model]
            self.assertEqual(
                saved.json(),
                {"configured": True, "provider": provider, "model": model, "base_url": None, "needs": None, "context_limit": context, "has_key": True},
            )
            self.assertEqual(saved.json(), (await self.client.get(ROOT)).json())
            self.assertEqual(self.saved.openai_compatible_api_key, "previous")
            self.assertEqual(self.saved.openai_api_key, KEY)
            self.assertEqual(getattr(self.saved, "anthropic_api_key", ""), KEY if provider == "anthropic" else "")
            self.assertEqual(self.saved.openai_compatible_model_limits, {})
            for body in ({"provider": provider, "api_key": ""},):
                before = len(self.server.requests)
                response = await self.client.post(ROOT + "/test", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"]["code"], "key_required")
                self.assertEqual(len(self.server.requests), before)
            self.assertEqual((await self.client.post(ROOT + "/test", json={"provider": provider})).status_code, 200)
            self.assertEqual((await self.client.put(ROOT, json={"provider": provider, "model": model})).json(), saved.json())

    async def test_compatible_live_overrides_and_filters_without_catalog(self) -> None:
        for path, model, context in (("router", "chat", 32768), ("lm", "lm", None)):
            config = {"provider": "openai_compatible", "base_url": f"{self.server.url}/{path}/v1"}
            result = await self.client.post(ROOT + "/test", json=config)
            self.assertEqual(
                result.json(),
                {
                    "models": [
                        {
                            "id": model,
                            "name": model,
                            "context_limit": context,
                            "provider": "openai_compatible",
                            "group": "OpenAI-compatible",
                            "host_provider_label": "OpenAI-compatible",
                            "model_provider": None,
                            "model_provider_label": None,
                            "model_family": None,
                            "model_variant": model,
                            "display_name": model,
                            "selector_label": f"{model} (OpenAI-compatible)",
                            "freshness_rank": None,
                            "is_latest": False,
                        }
                    ],
                    "needs_context_size": True,
                },
            )
            saved = await self.client.put(ROOT, json={**config, "model": model, "context_limit": 5000})
            self.assertEqual(saved.json()["context_limit"], None if context else 5000)
            self.assertEqual(self.saved.openai_compatible_model_limits, {} if context else {"lm": {"context_limit": 5000}})
        self.assertNotIn("/api.json", [req[1] for req in self.server.requests])

    async def test_provider_failures_are_static_and_distinct(self) -> None:
        for provider in ("openai", "anthropic"):
            for key, code in (
                ("bad", "credentials"),
                ("rate", "rate_limited"),
                ("payment", "quota"),
                ("quota" if provider == "openai" else "billing", "quota"),
                ("failure", "provider_error"),
            ):
                result = await self.client.post(ROOT + "/test", json={"provider": provider, "api_key": key})
                self.assertEqual(result.status_code, 502)
                self.assertEqual(result.json()["detail"]["code"], code)
                self.assertNotIn(KEY, result.text)
            with patch("httpx.AsyncClient.get", side_effect=httpx.ConnectError(KEY)):
                result = await self.client.post(ROOT + "/test", json={"provider": provider, "api_key": KEY})
                self.assertEqual(result.json()["detail"]["code"], "unreachable")
                self.assertNotIn(KEY, result.text)

    async def test_unknown_anthropic_size_cannot_be_guessed_or_overridden(self) -> None:
        config = {"provider": "anthropic", "api_key": KEY, "model": CLAUDE, "context_limit": 5000}
        for size in (0, None):
            with patch("ragtime.desktop_models._pages", return_value=[{"id": CLAUDE, "max_input_tokens": size, "max_tokens": size}]):
                result = await self.client.put(ROOT, json=config)
                self.assertEqual(result.status_code, 422)
                self.assertEqual(result.json()["detail"]["code"], "model_unavailable")
                self.rag._app_settings = {"anthropic_api_key": KEY}
                with self.assertRaisesRegex(components.ChatContextWindowExceededError, "Settings > AI Models"):
                    await self.rag._resolve_chat_context_limit("anthropic", CLAUDE)

    async def test_ollama_unknown_size_does_not_contact_catalog(self) -> None:
        with patch.object(self.rag, "_resolve_local_context_limit", return_value=None):
            with self.assertRaisesRegex(components.ChatContextWindowExceededError, "Settings > AI Models"):
                await self.rag._resolve_chat_context_limit("ollama", "local")
        self.assertFalse(self.server.requests)

    async def test_discovery_failure_before_first_chat_preserves_termination_reason(self) -> None:
        with patch.object(background_tasks, "desktop_launch", return_value=object()):
            for provider in ("anthropic", "openai_compatible"):
                scoped = f"{provider}::{CLAUDE}"
                self.rag._app_settings = {
                    "llm_provider": provider,
                    "llm_model": CLAUDE,
                    "default_chat_model": scoped,
                    "allowed_chat_models": [scoped],
                    f"{provider}_api_key": KEY,
                    "openai_compatible_base_url": self.server.url + "/v1",
                }
                for error, reason in (("bad", "authentication"), ("payment", "payment_required"), ("rate", "rate_limited")):
                    self.server.error = error
                    with self.assertRaises(components.CompatibleProviderError) as failure:
                        await self.rag._get_request_scoped_llm(scoped)
                    actual = background_tasks._generic_exception_error(failure.exception, provider)
                    assert actual
                    self.assertEqual(actual[0], reason)
        self.assertNotIn("/api.json", [req[1] for req in self.server.requests])

    async def test_stale_conversation_does_not_trigger_other_provider_discovery(self) -> None:
        self.rag._app_settings = {"llm_provider": "anthropic", "llm_model": CLAUDE, "default_chat_model": f"anthropic::{CLAUDE}", "anthropic_api_key": KEY}
        resolved = await self.rag._get_request_scoped_llm("openai::old")
        self.assertIsNone(resolved.llm)
        self.assertFalse(self.server.requests)

    async def test_sending_never_uses_server_model_discovery_for_hosted_providers(self) -> None:
        for scoped in (f"openai::{REASONING}", f"anthropic::{CLAUDE}", "openai_compatible::chat", "ollama::local"):
            provider, model = scoped.split("::")
            settings = SimpleNamespace(llm_provider=provider, llm_model=model, default_chat_model=scoped, allowed_chat_models=[scoped])
            self.rag._app_settings = {
                "llm_provider": provider,
                "llm_model": model,
                "default_chat_model": scoped,
                "allowed_chat_models": [scoped],
                "_desktop_verified_models": {scoped: 32000},
            }
            with (
                patch.object(routes, "desktop_launch", return_value=object()),
                patch.object(routes, "rag", self.rag),
                patch.object(routes.repository, "get_settings", AsyncMock(return_value=settings)),
                patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(side_effect=AssertionError("server discovery"))),
            ):
                self.assertEqual(await routes._validate_conversation_model_before_send(scoped), scoped)
                with self.assertRaises(HTTPException) as raised:
                    await routes._validate_conversation_model_selection(provider=provider, model_id="other")
                self.assertEqual(raised.exception.status_code, 400)
                detail = cast(object, raised.exception.detail)
                assert isinstance(detail, dict)
                self.assertEqual(detail["code"], "model_unavailable")

    async def test_older_chat_continues_with_the_saved_model(self) -> None:
        scoped = f"anthropic::{CLAUDE}"
        settings = SimpleNamespace(llm_provider="anthropic", llm_model=CLAUDE, default_chat_model=scoped, allowed_chat_models=[scoped])
        self.rag._app_settings = {
            "llm_provider": "anthropic",
            "llm_model": CLAUDE,
            "default_chat_model": scoped,
            "allowed_chat_models": [scoped, "anthropic::unverified"],
            "_desktop_verified_models": {scoped: 32000},
        }
        with (
            patch.object(routes, "desktop_launch", return_value=object()),
            patch.object(routes, "rag", self.rag),
            patch.object(routes.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(side_effect=AssertionError("server discovery"))),
        ):
            # An admitted saved model continues unchanged, scoped or bare.
            self.assertEqual(await routes._validate_conversation_model_before_send(scoped), scoped)
            self.assertEqual(await routes._validate_conversation_model_before_send(CLAUDE), CLAUDE)
            # Removed, unverified, and different-provider selections are refused, never redirected.
            for stored in (f"openai::{CLASSIC}", "openai_compatible::gone", "anthropic::unverified", CLASSIC):
                with self.subTest(stored=stored), self.assertRaises(HTTPException) as raised:
                    await routes._validate_conversation_model_before_send(stored)
                self.assertEqual(raised.exception.status_code, 400)
                detail = cast(object, raised.exception.detail)
                assert isinstance(detail, dict)
                self.assertEqual(detail["code"], "model_unavailable")

        # Without a verified catalog only the original default is admitted; a cleared default refuses it.
        legacy: dict[str, Any] = {"llm_provider": "ollama", "llm_model": "local", "default_chat_model": "ollama::local", "allowed_chat_models": []}
        self.rag._app_settings = legacy
        ollama = SimpleNamespace(llm_provider="ollama", llm_model="local", default_chat_model="ollama::local", allowed_chat_models=[])
        with (
            patch.object(routes, "desktop_launch", return_value=object()),
            patch.object(routes, "rag", self.rag),
            patch.object(routes.repository, "get_settings", AsyncMock(return_value=ollama)),
        ):
            self.assertEqual(await routes._validate_conversation_model_before_send("ollama::local"), "ollama::local")
            legacy["default_chat_model"] = None
            with self.assertRaises(HTTPException) as raised:
                await routes._validate_conversation_model_before_send("ollama::local")
            self.assertEqual(raised.exception.status_code, 400)
            detail = cast(object, raised.exception.detail)
            assert isinstance(detail, dict)
            self.assertEqual(detail["code"], "model_unavailable")

    async def test_complete_tool_call_that_ends_with_stop_is_released(self) -> None:
        self.server.limit = "stop"
        client = await self.build("openai", CLASSIC)
        reply = await self.collect(client.bind_tools(TOOLS), [HumanMessage("question")])
        self.assertEqual([call["name"] for call in reply.tool_calls], ["lookup"])
        self.assertNotIn("interrupted", reply.text())

    async def test_strict_parallel_tool_arguments(self) -> None:
        self.saved.openai_compatible_base_url = self.server.url + "/one/v1"
        for provider, model, _ in (*CASES, ("openai_compatible", "chat", "/one/v1/chat/completions")):
            client = (await self.build(provider, model)).bind_tools(TOOLS)
            for finish in ("stop", "tool_calls") if model in (CLASSIC, "chat") else ("tool_use" if model == CLAUDE else "response.completed",):
                self.server.finish = finish
                for raw in ('{"value":"ok"}', "", '{"value":', '{"value":4', "[]", "true", '{"value":NaN}', '{"value":null} trailing'):
                    with self.subTest(model=model, finish=finish, raw=raw):
                        self.server.arguments = ['{"many":"split chunks"}', raw, "{}"]
                        chunks = [chunk async for chunk in client.astream("question")]
                        text = "".join(chunk.text() for chunk in chunks)
                        self.assertIn("kept" if model == CLAUDE else "first", text)
                        if raw in ('{"value":"ok"}', ""):
                            combined = chunks[0]
                            for part in chunks[1:]:
                                combined = combined + part
                            self.assertEqual([call["args"] for call in combined.tool_calls], [{"many": "split chunks"}, json.loads(raw or "{}"), {}])
                            self.assertNotIn("interrupted", text)
                        else:
                            self.assertFalse(any(chunk.tool_calls or chunk.tool_call_chunks for chunk in chunks))
                            self.assertEqual(text.count("interrupted"), 1)

    async def test_ollama_parsed_tool_is_held_until_normal_completion(self) -> None:
        async def wire(*args: Any, **kwargs: Any):
            yield {
                "model": "local",
                "message": {"role": "assistant", "content": "visible", "tool_calls": [{"function": {"name": "lookup", "arguments": {"x": 42}}}]},
                "done": False,
            }
            yield {"model": "local", "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": finish}

        with patch.object(desktop_models.DesktopOllama, "_acreate_chat_stream", wire):
            client = desktop_models.DesktopOllama(model="local", base_url=self.server.url).bind_tools(TOOLS)
            for finish in ("length", "stop"):
                with self.subTest(finish=finish):
                    chunks = [chunk async for chunk in client.astream("question")]
                    text = "".join(chunk.text() for chunk in chunks)
                    self.assertTrue(text.startswith("visible"))
                    self.assertEqual(any(isinstance(chunk, AIMessage) and chunk.tool_calls for chunk in chunks), finish == "stop")
                    self.assertEqual("output limit" in text, finish == "length")
                    response = await client.ainvoke("question")
                    assert isinstance(response, AIMessage)
                    self.assertEqual(bool(response.tool_calls), finish == "stop")

    async def test_only_calls_that_assemble_unambiguously_are_released(self) -> None:
        def call(index: int | None, identifier: str | None, name: str | None, args: str) -> dict[str, Any]:
            return {"index": index, "id": identifier, "name": name, "args": args, "type": "tool_call_chunk"}

        rejected = {
            "unindexed split": [call(None, "a", "lookup", '{"x": "sam'), call(None, None, None, 'ple"}')],
            "two calls on one index": [call(0, "a", "lookup", '{"x": '), call(0, "b", "lookup", "1}")],
            "nameless": [call(0, "a", None, "{}")],
            "empty identifier": [call(0, "", "lookup", "{}")],
            "no identifier": [call(0, None, "lookup", "{}")],
            "one call with two names": [call(0, "a", "lookup", '{"x": '), call(0, "a", "delete", "1}")],
            "one identifier for two calls, repeated": [call(0, "a", "lookup", "{"), call(1, "a", "lookup", "{}"), call(0, "a", None, "}")],
            "one identifier for two calls": [call(0, "a", "lookup", "{}"), call(1, "a", "lookup", "{}")],
        }
        released = {
            "indexed split": [call(0, "a", "lookup", '{"x": "sam'), call(0, None, None, 'ple"}')],
            "separate complete calls without an index": [call(None, "a", "lookup", '{"x": 1}'), call(None, "b", "lookup", "{}")],
        }
        for expected, cases in ((False, rejected), (True, released)):
            for name, calls in cases.items():
                with self.subTest(name):

                    async def stream(parts: list[dict[str, Any]] = calls) -> AsyncIterator[ChatGenerationChunk]:
                        for part in parts:
                            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[cast(Any, part)]))
                        yield ChatGenerationChunk(message=AIMessageChunk(content=""), generation_info={"finish_reason": "tool_calls"})

                    chunks = [chunk async for chunk in desktop_models.guarded_stream(stream())]
                    self.assertEqual(any(cast(AIMessageChunk, chunk.message).tool_call_chunks for chunk in chunks), expected)
                    self.assertEqual("interrupted" in "".join(chunk.text for chunk in chunks), not expected)

    async def test_dispatched_calls_are_exactly_the_validated_ones(self) -> None:
        def fragment(args: str, name: str | None = None) -> Any:
            return {"index": 0, "id": "a" if name else None, "name": name, "args": args, "type": "tool_call_chunk"}

        async def stream() -> AsyncIterator[ChatGenerationChunk]:
            bundled = [fragment('{"path": "one', "lookup"), fragment('/two"}')]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=bundled), generation_info={"finish_reason": "tool_calls"})

        chunks = [cast(AIMessageChunk, chunk.message) async for chunk in desktop_models.guarded_stream(stream())]
        combined = chunks[0]
        for part in chunks[1:]:
            combined = cast(AIMessageChunk, combined + part)
        self.assertEqual([(call["id"], call["args"]) for call in combined.tool_calls], [("a", {"path": "one/two"})])

    async def test_save_reusing_a_key_stops_when_the_saved_server_changes(self) -> None:
        address = "http://127.0.0.1:9/v1"
        vars(self.saved).update(llm_provider="openai_compatible", llm_model="chat", openai_compatible_api_key=KEY, openai_compatible_base_url=address)

        async def switched(updates: dict[str, Any]) -> Any:
            vars(self.saved).update(llm_provider="anthropic", llm_model=CLAUDE, anthropic_api_key="new", openai_compatible_api_key="")
            return SimpleNamespace(llm=object(), desktop_context=None)

        catalog = desktop_models.ProviderModels(models=[desktop_models.ProviderModel(id="chat", name="chat", context_limit=64000)])
        with patch.object(providers, "_prepare_client", side_effect=switched), patch.object(providers, "discover", return_value=catalog) as discover:
            result = await self.client.put(ROOT, json={"provider": "openai_compatible", "base_url": address, "model": "chat"})
        self.assertEqual((result.status_code, result.json()["detail"]["code"]), (422, "key_required"))
        self.assertEqual((self.saved.llm_provider, self.saved.anthropic_api_key), ("anthropic", "new"))
        self.assertEqual(discover.await_count, 1)

    async def test_save_gives_up_when_the_saved_key_keeps_changing(self) -> None:
        vars(self.saved).update(llm_provider="openai", llm_model=CLASSIC, openai_api_key=KEY)
        attempts = 0

        async def rotated(updates: dict[str, Any]) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts > 10:
                raise AssertionError("unbounded retry")
            self.saved.openai_api_key = f"rotated-{attempts}"
            return SimpleNamespace(llm=object(), desktop_context=None)

        catalog = desktop_models.ProviderModels(models=[desktop_models.ProviderModel(id=CLASSIC, name=CLASSIC, context_limit=64000)])
        with patch.object(providers, "_prepare_client", side_effect=rotated), patch.object(providers, "discover", return_value=catalog):
            result = await self.client.put(ROOT, json={"provider": "openai", "model": CLASSIC})
        self.assertEqual((result.status_code, result.json()["detail"]["code"]), (409, "settings_changed"))
        self.assertEqual((attempts, self.saved.openai_api_key), (3, "rotated-3"))

    async def test_save_without_a_key_never_restores_one_that_was_just_replaced(self) -> None:
        vars(self.saved).update(llm_provider="openai", llm_model=CLASSIC, openai_api_key=KEY)
        reached, resume = asyncio.Event(), asyncio.Event()
        prepare = providers._prepare_client

        async def paused(updates: dict[str, Any]) -> Any:
            staged = await prepare(updates)
            if not reached.is_set():
                reached.set()
                await resume.wait()
            return staged

        with patch.object(providers, "_prepare_client", side_effect=paused), patch.object(providers, "discover") as discover:
            discover.return_value = desktop_models.ProviderModels(models=[desktop_models.ProviderModel(id=CLASSIC, name=CLASSIC, context_limit=64000)])
            first = asyncio.create_task(self.client.put(ROOT, json={"provider": "openai", "model": CLASSIC}))
            await reached.wait()
            rotated = await self.client.put(ROOT, json={"provider": "openai", "model": CLASSIC, "api_key": "rotated-key"})
            resume.set()
            self.assertEqual((rotated.status_code, (await first).status_code), (200, 200))
        self.assertEqual(self.saved.openai_api_key, "rotated-key")
        live = cast(Any, providers.rag.llm)
        self.assertEqual(live.openai_api_key.get_secret_value(), "rotated-key")

    async def test_settings_and_client_publish_together(self) -> None:
        previous = await self.build("openai", CLASSIC)
        self.rag.llm = previous
        old = self.rag._app_settings
        new = {"llm_provider": "anthropic", "llm_model": CLAUDE, "anthropic_api_key": KEY, "default_chat_model": f"anthropic::{CLAUDE}"}
        building, proceed = asyncio.Event(), asyncio.Event()

        async def delayed(*args: Any) -> Any:
            building.set()
            await proceed.wait()
            return SimpleNamespace(max_tokens=256)

        startup = StartupTransaction(StartupSettings(**new))
        with (
            patch.object(components, "get_app_settings", return_value=new),
            patch.object(components, "get_tool_configs", return_value=[]),
            patch.object(components, "get_db", AsyncMock(return_value=StartupDatabase(startup))),
            patch.object(self.rag, "_refresh_system_prompts"),
            patch.object(self.rag, "_build_llm", side_effect=delayed),
            patch.object(self.rag, "_create_agent"),
        ):
            change = asyncio.create_task(self.rag._do_initialize())
            try:
                await asyncio.wait_for(building.wait(), 5)
                self.assertIs(self.rag._app_settings, old)
                during = await self.rag._get_request_scoped_llm(None)
                self.assertEqual((during.provider, during.llm), ("openai", previous))
            finally:
                proceed.set()
                await change
        after = await self.rag._get_request_scoped_llm(None)
        self.assertEqual(after.provider, "anthropic")
        self.assertIsNot(after.llm, previous)
        self.assertTrue(any("app_settings" in query and "FOR SHARE" in query for query in startup.queries))

    async def test_save_race_routes_chat_titles_and_compaction_to_exact_saved_destination(self) -> None:
        openai = {"provider": "openai", "model": CLASSIC, "api_key": KEY}
        anthropic = {"provider": "anthropic", "model": CLAUDE, "api_key": KEY + "-new"}
        compatible = {"provider": "openai_compatible", "model": "chat", "api_key": KEY}
        one = {**compatible, "base_url": self.server.url + "/one/v1"}
        two = {**compatible, "base_url": self.server.url + "/two/v1"}
        persist = providers._persist
        self.rag._core_ready = True

        async def send() -> None:
            resolved = await self.rag._get_request_scoped_llm(None)
            assert resolved.llm
            await self.collect(resolved.llm, [HumanMessage("race chat")])

        async def compact() -> None:
            await self.rag.summarize_for_compaction([SimpleNamespace(role="user", content="race history", events=[])], None)

        with (
            patch.object(providers, "rag", self.rag),
            patch.object(title_generation, "rag", self.rag),
            patch.object(title_generation, "desktop_launch", return_value=object(), create=True),
            patch.object(components, "get_app_settings", side_effect=lambda: dict(vars(self.saved))),
            patch.object(components, "get_tool_configs", return_value=[]),
            patch.object(self.rag, "_refresh_system_prompts"),
            patch.object(self.rag, "_create_agent"),
            patch.object(self.rag, "_count_text_tokens_for_chat_budget", return_value=10),
        ):
            for before, after, path in (
                (openai, anthropic, "/v1/messages"),
                (anthropic, openai, "/v1/chat/completions"),
                (openai, {**openai, "api_key": KEY + "-new"}, "/v1/chat/completions"),
                (one, two, "/two/v1/chat/completions"),
            ):
                with self.subTest(path=path, change_key=before["provider"] == after["provider"]):
                    self.assertEqual((await self.client.put(ROOT, json=before)).status_code, 200)
                    building, proceed = asyncio.Event(), asyncio.Event()

                    async def pause(*args: Any) -> Any:
                        result = await persist(*args)
                        building.set()
                        await proceed.wait()
                        return result

                    with patch.object(providers, "_persist", pause):
                        save = asyncio.create_task(self.client.put(ROOT, json=after))
                        try:
                            await asyncio.wait_for(building.wait(), 5)
                            self.assertEqual(self.saved.llm_model, after["model"])
                            self.server.requests.clear()
                            turns = [asyncio.create_task(job) for job in (send(), title_generation._generate_title("race title", user_id="user-1"), compact())]
                            await asyncio.sleep(0.05)
                        finally:
                            proceed.set()
                        self.assertEqual((await save).status_code, 200)
                        await asyncio.gather(*turns)
                    posts = [r for r in self.server.requests if r[0] == "POST"]
                    self.assertGreaterEqual(len(posts), 3)
                    for operation in ("race chat", "race title", "race history"):
                        self.assertTrue(any(operation in json.dumps(row[3]) for row in posts), operation)
                    for _, endpoint, headers, body in posts:
                        self.assertEqual(endpoint, path)
                        self.assertEqual(body["model"], after["model"])
                        self.assertEqual(headers.get("x-api-key") or headers["authorization"].removeprefix("Bearer "), after["api_key"])

    async def test_commit_cancellation_and_shutdown(self) -> None:
        self.rag.llm = await self.build("openai", CLASSIC)
        vars(self.saved).update(self.rag._app_settings or {}, allowed_chat_models=[f"openai::{CLASSIC}"])
        written, publish = asyncio.Event(), asyncio.Event()
        persist = providers._persist

        async def pause(*args: Any) -> Any:
            result = await persist(*args)
            written.set()
            await publish.wait()
            return result

        with patch.object(providers, "rag", self.rag), patch.object(providers, "_persist", pause):
            lifetime = self.app.router.lifespan_context(self.app)
            await lifetime.__aenter__()
            save = asyncio.create_task(self.client.put(ROOT, json={"provider": "openai", "model": CLASSIC, "api_key": KEY + "-new"}))
            await asyncio.wait_for(written.wait(), 5)
            read = asyncio.create_task(self.client.get(ROOT))
            stop = asyncio.create_task(lifetime.__aexit__(None, None, None))
            await asyncio.sleep(0.02)
            early = read.done(), stop.done()
            save.cancel()
            await asyncio.sleep(0)
            save.cancel()
            publish.set()
            with self.assertRaises(asyncio.CancelledError):
                await save
            result = await read
            await stop
            self.assertEqual(self.saved.openai_api_key, KEY + "-new")
            self.assertTrue(result.json()["has_key"])
            resolved = await self.rag._get_request_scoped_llm(None)
            await self.collect(resolved.llm, [HumanMessage("after cancellation")])
            self.assertEqual(self.server.requests[-1][2]["authorization"], "Bearer " + KEY + "-new")
            self.assertEqual(early, (False, False))

    async def test_preparation_is_unlocked_and_overlapping_saves_publish_in_commit_order(self) -> None:
        self.rag.llm = await self.build("openai", CLASSIC)
        vars(self.saved).update(self.rag._app_settings or {}, allowed_chat_models=[f"openai::{CLASSIC}"])
        entered, release = asyncio.Event(), asyncio.Event()
        build = components.RAGComponents._build_llm

        async def pause(instance: Any, provider: str, model: str, limit: int) -> Any:
            if model == CLAUDE:
                entered.set()
                await release.wait()
            return await build(instance, provider, model, limit)

        with (
            patch.object(providers, "rag", self.rag),
            patch.object(components.RAGComponents, "_build_llm", pause),
            patch.object(components, "get_app_settings", side_effect=lambda: dict(vars(self.saved))),
            patch.object(components, "get_tool_configs", return_value=[]),
            patch.object(self.rag, "_create_agent"),
        ):
            first = asyncio.create_task(self.client.put(ROOT, json={"provider": "anthropic", "model": CLAUDE, "api_key": KEY}))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                self.assertEqual((await asyncio.wait_for(self.client.get(ROOT), 1)).json()["model"], CLASSIC)
                old = await asyncio.wait_for(self.rag._get_request_scoped_llm(None), 1)
                self.assertEqual(old.model, CLASSIC)
                second = await asyncio.wait_for(self.client.put(ROOT, json={"provider": "openai", "api_key": KEY + "-new", "model": REASONING}), 2)
                self.assertEqual(second.status_code, 200)
                self.assertEqual(self.saved.llm_model, REASONING)
            finally:
                release.set()
                result = await first
            self.assertEqual(result.status_code, 200)
            live = await self.rag._get_request_scoped_llm(None)
            self.assertEqual(live.model, self.saved.llm_model)
            self.assertEqual(live.model, CLAUDE)
            await self.collect(live.llm, [HumanMessage("overlap")])
            self.assertEqual(self.server.requests[-1][2]["x-api-key"], KEY)

    async def test_build_or_write_failure_never_changes_live_client(self) -> None:
        self.rag.llm = previous = await self.build("openai", CLASSIC)
        vars(self.saved).update(self.rag._app_settings or {}, allowed_chat_models=[f"openai::{CLASSIC}"])
        request = {"provider": "anthropic", "model": CLAUDE, "api_key": KEY}
        with (
            patch.object(providers, "rag", self.rag),
            patch.object(components, "get_app_settings", side_effect=lambda: dict(vars(self.saved))),
            patch.object(components, "get_tool_configs", return_value=[]),
        ):
            for target in (
                patch.object(components.RAGComponents, "_build_llm", side_effect=RuntimeError(KEY)),
                patch.object(providers, "_persist", side_effect=RuntimeError(KEY)),
            ):
                with target:
                    result = await self.client.put(ROOT, json=request)
                    self.assertEqual(result.status_code, 502)
                    self.assertNotIn(KEY, result.text)
                    self.assertIs(self.rag.llm, previous)
                    self.assertEqual(self.saved.llm_model, CLASSIC)

    async def test_shutdown_while_building_prevents_any_late_write(self) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def wait(*args: Any) -> Any:
            entered.set()
            await release.wait()
            return object()

        with (
            patch.object(providers, "rag", self.rag),
            patch.object(components.RAGComponents, "_build_llm", wait),
            patch.object(components, "get_app_settings", side_effect=lambda: dict(vars(self.saved))),
            patch.object(components, "get_tool_configs", return_value=[]),
            patch.object(self.rag, "_create_agent"),
        ):
            async with self.app.router.lifespan_context(self.app):
                save = asyncio.create_task(self.client.put(ROOT, json={"provider": "openai", "model": CLASSIC, "api_key": KEY}))
                await asyncio.wait_for(entered.wait(), 5)
            release.set()
            response = await save
            self.assertFalse(self.saved.llm_model)
            self.assertGreaterEqual(response.status_code, 500)

    async def test_archive_rejects_invalid_provider_fields_before_transaction(self) -> None:
        valid = {
            "llm_provider": "openai_compatible",
            "llm_model": "chat",
            "llm_ollama_protocol": "http",
            "llm_ollama_host": "localhost",
            "llm_ollama_port": 11434,
            "llm_ollama_base_url": "http://localhost:11434",
            "openai_compatible_base_url": "https://compatible.example/v1",
            "default_chat_model": "openai_compatible::chat",
            "allowed_chat_models": ["openai_compatible::chat"],
            "default_theme_pack": "default",
            "openai_api_key": "",
            "anthropic_api_key": "",
            "openai_compatible_api_key": "",
            "openai_compatible_model_limits": {},
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            service = desktop_data.BackupService(root, root, "s" * 32)
            for field, value in (
                ("openai_compatible_base_url", "invalid"),
                ("openai_compatible_base_url", "http://example.org/v1"),
                ("openai_compatible_base_url", "https://x.invalid/v2"),
                ("openai_compatible_base_url", "https://user@example.org/v1"),
                ("llm_provider", "unknown"),
                ("llm_model", ""),
                ("llm_ollama_protocol", "ftp"),
                ("llm_ollama_host", "other.example"),
                ("llm_ollama_port", 65536),
                ("llm_ollama_port", True),
                ("llm_ollama_base_url", "http://other.example:11434"),
                ("allowed_chat_models", ["other"]),
                ("default_chat_model", "openai::other"),
                ("default_theme_pack", "bad"),
                ("openai_compatible_api_key", []),
                ("openai_compatible_model_limits", {"chat": {"context_limit": "8192"}}),
            ):
                with self.subTest(field=field, value=value):
                    (root / "provider.json").write_text(json.dumps({**valid, field: value}))
                    with patch.object(desktop_data, "history_import", side_effect=AssertionError("import started")), self.assertRaises(ValueError):
                        service._restore_portable_data("", root, "s" * 32, Mock())

    async def test_desktop_ocr_and_context_fit_logs_hide_model_and_messages(self) -> None:
        with (
            patch.object(self.rag, "_ocr_images_in_content", return_value="text"),
            patch.object(self.rag, "_request_supports_reference_images", return_value=False),
            patch.object(components.logger, "info") as log,
        ):
            await self.rag._ocr_images_if_model_lacks_support(
                [{"type": "image_url", "image_url": {"url": "https://example.invalid/" + KEY}}], KEY, context=KEY, provider="anthropic"
            )
            self.assertNotIn(KEY, str(log.call_args_list))

    async def test_desktop_shared_chat_logs_strip_arguments_and_tracebacks_only_during_lifespan(self) -> None:
        shared = logging.getLogger("ragtime.indexer.chat_attachments")
        with self.assertLogs(shared, "WARNING") as logs:
            async with self.app.router.lifespan_context(self.app):
                try:
                    raise ValueError(KEY)
                except ValueError:
                    shared.exception("OCR failed: %s", "https://example.invalid/" + KEY)
            shared.warning("outside: %s", KEY)
        self.assertNotIn(KEY, logs.output[0])
        self.assertIn("ValueError", logs.output[0])
        self.assertIn(KEY, logs.output[1])

    async def test_recovery_does_not_move_noncanonical_credentials(self) -> None:
        for url in (
            "http://api.openai.com/v1",
            "https://api.openai.com:9443/v1",
            "https://api.openai.com/custom/v1",
            "https://user@api.openai.com/v1",
            "https://api.openai.com/v1?test=1",
        ):
            with self.subTest(url=url):
                db = Mock()
                db.execute.return_value.fetchone.return_value = {"llm_model": CLASSIC, "openai_compatible_base_url": url}
                desktop_data._recover_openai(db)
                db.execute.assert_called_once()
                vars(self.saved).update(llm_provider="openai_compatible", llm_model=CLASSIC, openai_compatible_base_url=url, openai_compatible_api_key=KEY)
                self.assertEqual((await providers.current_provider()).needs, "openai_key")
                self.assertFalse(self.server.requests)

    async def test_title_and_initialization_do_not_log_sensitive_data(self) -> None:
        client = AsyncMock()
        client.with_structured_output = Mock(side_effect=RuntimeError(KEY))
        client.ainvoke.side_effect = RuntimeError(KEY)
        with (
            patch.object(title_generation, "rag", SimpleNamespace(llm=client, is_ready=True)),
            patch.object(title_generation, "desktop_launch", return_value=object(), create=True),
            self.assertLogs("ragtime", "WARNING") as logs,
        ):
            self.assertIsNone(await title_generation._generate_title("question", user_id="user-1"))
        self.assertNotIn(KEY, str(logs.output))
        self.rag._app_settings = {"llm_provider": "openai", "llm_model": KEY, "default_chat_model": f"openai::{KEY}"}
        with patch.object(self.rag, "_build_llm", return_value=SimpleNamespace(model_name=KEY)), patch.object(components.logger, "info") as info:
            await self.rag._init_llm()
        self.assertNotIn(KEY, str(info.call_args_list))

    async def test_compaction_failure_is_safe_in_logs_database_and_events(self) -> None:
        use_disabled_content_protection(self)
        repo = AsyncMock()
        repo.get_conversation.return_value = SimpleNamespace(user_id="user-1", workspace_id=None)
        with (
            patch.object(background_tasks, "repository", repo),
            patch.object(background_tasks, "desktop_launch", return_value=object()),
            patch.object(background_tasks.task_event_bus, "publish") as publish,
            patch.object(background_tasks.rag, "summarize_for_compaction", side_effect=RuntimeError(KEY)),
            self.assertLogs("ragtime", "WARNING") as logs,
        ):
            await background_tasks.BackgroundTaskService()._run_compaction_task(
                "task",
                "conversation",
                model="openai::chat",
                messages_to_summarize=[],
                compaction_index=1,
                snapshot_message_count=1,
                snapshot_tail_message_id=None,
                snapshot_user_id="user-1",
                snapshot_parent_branch_id=None,
            )
        self.assertNotIn(KEY, str((logs.output, repo.mock_calls, publish.mock_calls)))
        self.assertEqual(repo.update_chat_task_status.await_args.kwargs["termination_reason"], "provider_error")
        assert publish.await_args
        self.assertEqual(publish.await_args.args[1]["termination_reason"], "provider_error")

    async def test_untrusted_tool_exceptions_are_not_provider_credentials_or_connectivity(self) -> None:
        resolution = components.RequestLLMResolution(object(), "openai", CLASSIC)
        for exc in (TimeoutError(KEY), httpx.HTTPStatusError(KEY, request=httpx.Request("GET", "https://tool.invalid"), response=httpx.Response(401))):
            self.assertIsNone(self.rag._provider_error_stream_event(exc, resolution))
        self.assertNotIn(KEY, self.rag._chat_runtime_error_message(RuntimeError(KEY), resolution))
        with patch.object(routes, "desktop_launch", return_value=object()):
            self.assertNotIn(KEY, routes._generation_failure_message(RuntimeError(KEY)))

    async def test_incomplete_reasoning_cannot_be_promoted_to_a_tool(self) -> None:
        message = desktop_models.output_limit_notice().message
        assert isinstance(message, AIMessageChunk)
        message.additional_kwargs["reasoning_content"] = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
        self.assertFalse(self.rag._promote_thinking_tool_calls(message).tool_calls)

    async def test_no_network_on_composer_render_after_saving_another_probe(self) -> None:
        request = {"provider": "anthropic", "api_key": KEY, "model": CLAUDE}
        self.assertEqual((await self.client.put(ROOT, json=request)).status_code, 200)
        await self.client.post(ROOT + "/test", json={"provider": "anthropic", "api_key": KEY + "-new"})
        self.server.requests.clear()
        listed = await providers.desktop_available_models()
        self.assertEqual(listed.models[0].context_limit, 32000)
        self.assertFalse(self.server.requests)

    async def test_compaction_resolves_bare_model_against_snapshot_and_reports_failure(self) -> None:
        await self.build("anthropic", CLAUDE)
        with patch.object(routes, "desktop_launch", return_value=object()), patch.object(routes, "rag", self.rag):
            await routes._find_compaction_split_index_for_context([], 0, model=CLAUDE)
            self.assertNotIn("/api.json", [row[1] for row in self.server.requests])
            with patch.object(self.rag, "_resolve_chat_context_limit", side_effect=RuntimeError(KEY)), self.assertRaises(HTTPException) as failure:
                await routes._find_compaction_split_index_for_context([], 0, model=CLAUDE)
            detail: Any = failure.exception.detail
            self.assertEqual(detail["code"], "provider_error")
            self.assertNotIn(KEY, str(failure.exception))

    async def test_composer_reports_real_limits_without_repeated_discovery(self) -> None:
        for provider, model, context in (("anthropic", CLAUDE, 32000), ("openai", CLASSIC, 64000), ("openai_compatible", "chat", 32768)):
            request = {"provider": provider, "api_key": KEY, "model": model}
            if provider == "openai_compatible":
                request["base_url"] = self.server.url + "/router/v1"
            self.assertEqual((await self.client.put(ROOT, json=request)).status_code, 200)
            count = len(self.server.requests)
            for _ in range(2):
                listing = await providers.desktop_available_models()
                self.assertEqual(listing.models[0].context_limit, context)
            self.assertEqual(len(self.server.requests), count)

    async def test_single_catalog_decision(self) -> None:
        with patch.object(desktop_models, "_catalog", return_value={}) as lookup:
            await desktop_models.openai_options({}, CLASSIC, 1234)
            lookup.assert_awaited_once()

    async def test_proxy_and_tls_policy(self) -> None:
        real = httpx.AsyncClient
        with patch.object(httpx, "AsyncClient", wraps=real) as factory:
            with patch.object(httpx.AsyncClient, "get", create=True, new=AsyncMock(side_effect=httpx.ConnectError("tls"))):
                with (
                    patch.object(desktop_models, "OPENAI_API_ROOT", "https://api.openai.com/v1"),
                    patch.object(real, "get", side_effect=httpx.ConnectError("tls")),
                ):
                    await self.client.post(ROOT + "/test", json={"provider": "openai", "api_key": KEY})
                    self.assertTrue(factory.call_args.kwargs.get("trust_env", True))
        with patch.dict(os.environ, {"ALL_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
            for provider, model, _ in CASES:
                client = await self.build(provider, model)
                await self.collect(client, [HumanMessage("test")])
            response = await self.client.post(ROOT + "/test", json={"provider": "openai_compatible", "base_url": self.server.url + "/lm/v1"})
            self.assertEqual(response.status_code, 200)
        with patch.object(httpx.AsyncClient, "get", side_effect=ssl.SSLCertVerificationError(KEY)):
            result = await self.client.post(ROOT + "/test", json={"provider": "anthropic", "api_key": KEY})
            self.assertEqual(result.json()["detail"]["code"], "unreachable")

    async def test_invalid_archive_does_not_start_import(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            service = desktop_data.BackupService(root, root, "s" * 32)
            data: dict[str, Any] = dict.fromkeys(desktop_data._SETTINGS, "")
            data["openai_compatible_model_limits"] = {}
            for field, invalid in (
                ("openai_compatible_model_limits", []),
                ("openai_compatible_model_limits", {"x": {"context_limit": 1}}),
                ("openai_compatible_model_limits", {"x": {"context_limit": 10000001}}),
                ("openai_api_key", None),
                ("anthropic_api_key", False),
            ):
                (root / "provider.json").write_text(json.dumps({**data, field: invalid}))
                with patch.object(desktop_data, "history_import", side_effect=AssertionError("started import")), self.assertRaises(ValueError):
                    service._restore_portable_data("", root, "s" * 32, Mock())

    async def test_responses_failure_and_incomplete_usage(self) -> None:
        client = await self.build("openai", REASONING)
        for mode, code in (("failed", "payment_required"), ("error", "authentication")):
            self.server.limit = mode
            visible = ""
            with self.assertRaises(Exception) as failure:
                async for chunk in client.astream("question"):
                    visible += chunk.text()
            self.assertEqual(visible, "first second")
            event = self.rag._provider_error_stream_event(failure.exception, components.RequestLLMResolution(client, "openai", REASONING))
            assert event
            self.assertEqual(event["code"], code)
            self.assertNotIn(KEY, str(event))
        self.server.limit = "partial"
        result = await self.collect(client, [HumanMessage("question")])
        self.assertEqual(result.usage_metadata["total_tokens"], 26)
        self.assertEqual(result.usage_metadata["output_token_details"]["reasoning"], 15)

    async def test_cutoff_never_dispatches_tool_calls(self) -> None:
        calls: list[str] = []

        def lookup() -> str:
            """Lookup a fixture."""
            calls.append("executed")
            return "fixture"

        tool = StructuredTool.from_function(lookup)
        for provider, model, _ in CASES:
            client = await self.build(provider, model)
            use_disabled_content_protection(self)
            for limit in ("partial", "arguments", "disconnected"):
                self.server.limit = limit
                with self.subTest(model=model, limit=limit, path="direct"):
                    chunks = [chunk async for chunk in client.bind_tools([tool]).astream([HumanMessage("question")])]
                    self.assertFalse(any(chunk.tool_calls or chunk.tool_call_chunks for chunk in chunks))
                    if model == CLASSIC:
                        self.assertTrue("".join(chunk.text() for chunk in chunks).startswith("visible"))
                    self.assertIn("output limit" if limit != "disconnected" else "interrupted", "".join(chunk.text() for chunk in chunks))
                with self.subTest(model=model, limit=limit, path="agent"):
                    calls.clear()
                    await self.run_agent(client, tool)
                    self.assertEqual(calls, [])

    async def test_parallel_calls_each_run_once_and_return_unchanged(self) -> None:
        ran: list[str] = []

        def sent(body: dict[str, Any]) -> tuple[list[Any], list[Any]]:
            if "input" in body:
                items = body["input"]
                calls = [(item["call_id"], item["name"], json.loads(item["arguments"])) for item in items if item.get("type") == "function_call"]
                return calls, [(item["call_id"], item["output"]) for item in items if item.get("type") == "function_call_output"]
            messages = body["messages"]
            if "tool_calls" in str(messages):
                calls = [
                    (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"]))
                    for row in messages
                    for call in row.get("tool_calls") or ()
                ]
                return calls, [(row["tool_call_id"], row["content"]) for row in messages if row["role"] == "tool"]
            blocks = [block for row in messages if isinstance(row["content"], list) for block in row["content"]]
            calls = [(block["id"], block["name"], block["input"]) for block in blocks if block["type"] == "tool_use"]
            return calls, [(block["tool_use_id"], block["content"]) for block in blocks if block["type"] == "tool_result"]

        tool = self.lookup_tool(ran)
        self.saved.openai_compatible_base_url = self.server.url + "/one/v1"
        for provider, model, _ in (*CASES, ("openai_compatible", "chat", "")):
            client = await self.build(provider, model)
            use_disabled_content_protection(self)
            with self.subTest(provider=provider, model=model):
                ran.clear()
                self.server.requests.clear()
                self.server.arguments = ['{"value":"one"}', '{"value":"two"}']
                await self.run_agent(client, tool)
                self.assertEqual(sorted(ran), ["one", "two"])
                calls, results = sent([row for row in self.server.requests if row[0] == "POST"][-1][3])
                self.assertEqual(calls, [("call_1", "lookup", {"value": "one"}), ("call_2", "lookup", {"value": "two"})])
                self.assertEqual(results, [("call_1", "found one"), ("call_2", "found two")])

    async def test_calls_whose_results_cannot_be_matched_never_run(self) -> None:
        ran: list[str] = []

        tool = self.lookup_tool(ran)
        self.saved.openai_compatible_base_url = self.server.url + "/one/v1"
        for provider, model in (("openai", CLASSIC), ("openai_compatible", "chat")):
            client = await self.build(provider, model)
            use_disabled_content_protection(self)
            for identifiers, style in product((["", ""], ["call_1", ""], ["call_1", "call_1"], ["call_1", "call_\ud800"]), ("", "repeated", "bundled")):
                with self.subTest(provider=provider, identifiers=identifiers, style=style):
                    self.server.call_style = style
                    ran.clear()
                    self.server.requests.clear()
                    self.server.arguments, self.server.chat_ids = ['{"value":"one"}', '{"value":"two"}'], identifiers
                    await self.run_agent(client, tool)
                    self.assertEqual(ran, [])
                    self.assertEqual(len([row for row in self.server.requests if row[0] == "POST"]), 1)

    async def test_repeated_identifiers_and_names_are_kept_once(self) -> None:
        ran: list[str] = []

        tool = self.lookup_tool(ran)
        self.saved.openai_compatible_base_url = self.server.url + "/one/v1"
        for provider, model in (("openai", CLASSIC), ("openai_compatible", "chat")):
            client = await self.build(provider, model)
            use_disabled_content_protection(self)
            for style in ("repeated", "bundled"):
                with self.subTest(provider=provider, style=style):
                    ran.clear()
                    self.server.requests.clear()
                    self.server.arguments, self.server.call_style = ['{"value":"one"}', '{"value":"two"}'], style
                    await self.run_agent(client, tool)
                    self.assertEqual(sorted(ran), ["one", "two"])
                    messages = [row for row in self.server.requests if row[0] == "POST"][-1][3]["messages"]
                    calls = [(call["id"], call["function"]["name"]) for row in messages for call in row.get("tool_calls") or ()]
                    results = [(row["tool_call_id"], row["content"]) for row in messages if row["role"] == "tool"]
                    self.assertEqual(calls, [("call_1", "lookup"), ("call_2", "lookup")])
                    self.assertEqual(results, [("call_1", "found one"), ("call_2", "found two")])

    async def test_reasoning_beside_calls_is_accepted(self) -> None:
        ran: list[str] = []
        client = await self.build("openai", REASONING)
        use_disabled_content_protection(self)
        self.server.arguments, self.server.call_style = ['{"value":"one"}', '{"value":"two"}'], "reasoning"
        await self.run_agent(client, self.lookup_tool(ran))
        self.assertEqual(sorted(ran), ["one", "two"])
        self.assertEqual(len([row for row in self.server.requests if row[0] == "POST"]), 2)

    async def test_events_after_completion_are_ignored(self) -> None:
        ran: list[str] = []
        client = await self.build("openai", REASONING)
        use_disabled_content_protection(self)
        self.server.arguments, self.server.call_style = ['{"value":"one"}'], "trailing events"
        await self.run_agent(client, self.lookup_tool(ran))
        self.assertEqual(ran, ["one"])
        requests = [row for row in self.server.requests if row[0] == "POST"]
        self.assertEqual(len(requests), 2)
        calls = [(item["call_id"], item["name"]) for item in requests[-1][3]["input"] if item.get("type") == "function_call"]
        self.assertEqual(calls, [("call_1", "lookup")])

    async def test_ollama_first_ending_is_final(self) -> None:
        async def wire(*args: Any, **kwargs: Any) -> Any:
            calls = [{"function": {"name": "lookup", "arguments": {}}}]
            yield {"model": "local", "message": {"role": "assistant", "content": "", "tool_calls": calls}, "done": False}
            for reason, late in endings:
                yield {
                    "model": "local",
                    "message": {"role": "assistant", "content": "", "tool_calls": calls if late else []},
                    "done": True,
                    "done_reason": reason,
                }

        with patch.object(desktop_models.DesktopOllama, "_acreate_chat_stream", wire):
            client = desktop_models.DesktopOllama(model="local", base_url=self.server.url).bind_tools(TOOLS)
            for endings, runs in (
                ([("length", False), ("stop", False)], False),
                ([("stop", False), ("stop", True)], False),
                ([("stop", False), ("stop", False)], True),
            ):
                with self.subTest(endings=endings):
                    chunks = [chunk async for chunk in client.astream("question")]
                    self.assertEqual(any(isinstance(chunk, AIMessage) and chunk.tool_calls for chunk in chunks), runs)

    async def test_calls_that_cannot_be_resent_exactly_never_run(self) -> None:
        ran: list[Any] = []
        tool = self.lookup_tool(ran)
        self.saved.openai_compatible_base_url = self.server.url + "/one/v1"
        every = [(provider, model) for provider, model, _ in CASES] + [("openai_compatible", "chat")]
        unsendable = ("", '{"value":1e400}'), ("", '{"value":[-1e400]}'), ("", '{"value":"\\ud800"}')
        cases = [(*target, *case) for target in every for case in unsendable]
        cases += [("openai", REASONING, "repeated", '{"value":"one"}'), ("anthropic", CLAUDE, "repeated", '{"value":"one"}')]
        cases += [("anthropic", CLAUDE, "prefilled", '{"value":"one"}'), ("anthropic", CLAUDE, "surrogate", '{"value":"one"}')]
        cases += [(*target, "surrogate text", '{"value":"one"}') for target in every]
        cases += [(*target, "cut off", '{"value":"one"}') for target in every if target[1] != REASONING]
        cases += [(*target, "after success", '{"value":"one"}') for target in every if target[1] != REASONING]
        cases += [(*target, style, '{"value":"one"}') for target in every if target[1] in (CLASSIC, "chat") for style in ("second choice", "without index")]
        cases.append(("anthropic", CLAUDE, "after block", '{"value":"one"}'))
        for style in ("incomplete item", "incomplete response", "changed item", "after arguments", "after item"):
            cases.append(("openai", REASONING, style, '{"value":"one"}'))
        for style in ("swapped items", "shared item", "unnamed start", "different final", "surrogate", "renamed", "moved", "surrogate reasoning"):
            cases.append(("openai", REASONING, style, '{"value":"one"}'))
        for provider, model, style, arguments in cases:
            with self.subTest(provider=provider, model=model, style=style, arguments=arguments):
                client = await self.build(provider, model)
                use_disabled_content_protection(self)
                ran.clear()
                self.server.requests.clear()
                self.server.arguments, self.server.call_style = [arguments, '{"value":"two"}'], style
                await self.run_agent(client, tool)
                self.assertEqual(ran, [])
                self.assertEqual(len([row for row in self.server.requests if row[0] == "POST"]), 1)

    async def test_calls_in_contradicted_or_unconfirmed_replies_never_run(self) -> None:
        ran: list[Any] = []
        tool = self.lookup_tool(ran)
        self.saved.openai_compatible_base_url = self.server.url + "/one/v1"
        for provider, model, name, events in unconfirmed_replies():
            with self.subTest(provider=provider, name=name):
                client = await self.build(provider, model)
                use_disabled_content_protection(self)
                ran.clear()
                self.server.requests.clear()
                self.server.scripts = [events]
                text = await self.run_agent(client, tool)
                self.assertEqual(ran, [])
                self.assertEqual(len([row for row in self.server.requests if row[0] == "POST"]), 1)
                # The compatible client drops reasoning text, so there is no hidden call to report.
                dropped = provider == "openai_compatible" and "reasoning" in name
                self.assertEqual(text.count("The reply was interrupted."), 0 if dropped else 1)

    async def test_filtered_reply_without_a_call_gets_no_notice(self) -> None:
        client = (await self.build("openai", CLASSIC)).bind_tools(TOOLS)
        self.server.scripts = [[chat_event({"reasoning_content": "thinking"}), chat_event({"content": "No."}), chat_event({}, "content_filter")]]
        self.assertEqual("".join([chunk.text() async for chunk in client.astream("question")]), "No.")

    async def test_calls_in_confirmed_reasoning_still_run(self) -> None:
        ran: list[Any] = []
        tool = self.lookup_tool(ran)
        reasoning = chat_event({"reasoning_content": PSEUDO_CALL})
        usage = {**chat_event({}), "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        client = await self.build("openai", CLASSIC)
        use_disabled_content_protection(self)
        self.server.scripts = [[reasoning, chat_event({}, "stop"), usage], [chat_event({"content": "done"}), chat_event({}, "stop")]]
        await self.run_agent(client, tool)
        self.assertEqual(ran, ["reasoned"])

    async def test_calls_in_reasoning_need_sendable_arguments(self) -> None:
        ran: list[Any] = []
        tool = self.lookup_tool(ran)
        use_disabled_content_protection(self)
        client = await self.build("openai", CLASSIC)
        deep = '{"value":' + "[" * 100_000 + "]" * 100_000 + "}"
        refused = [
            '{"value":1e999}',
            '{"value":-1e999}',
            '{"value":NaN}',
            '{"value":Infinity}',
            '{"value":-Infinity}',
            '{"value":{"items":[1,{"size":1e400}]}}',
            '{"value":"\\ud800"}',
            '["one"]',
            '"one"',
            "null",
            deep,
        ]
        cases: list[tuple[str, list[Any]]] = [(arguments, []) for arguments in refused]
        # The structured path also keeps the last of two equal keys.
        cases += [('{"value":"one"}', ["one"]), ('{"value":1.5e10}', [1.5e10]), ('{"value":"one","value":"two"}', ["two"])]
        for arguments, expected in cases:
            for key in ("arguments", "args"):
                with self.subTest(arguments=arguments[:40], key=key):
                    ran.clear()
                    self.server.requests.clear()
                    reasoning = f'<tool_call>{{"name":"lookup","{key}":{arguments}}}</tool_call>'
                    ending = [chat_event({"content": "done"}), chat_event({}, "stop")]
                    self.server.scripts = [[chat_event({"reasoning_content": reasoning}), chat_event({}, "stop")], ending]
                    text = await self.run_agent(client, tool)
                    self.assertEqual(ran, expected)
                    self.assertEqual(len([row for row in self.server.requests if row[0] == "POST"]), 1 + len(expected))
                    self.assertEqual(text.count("The reply was interrupted."), 1 - len(expected))

    async def test_one_unsendable_call_in_reasoning_refuses_the_whole_reply(self) -> None:
        ran: list[Any] = []
        use_disabled_content_protection(self)
        client = await self.build("openai", CLASSIC)
        bad = '<tool_call>{"name":"lookup","arguments":{"value":1e999}}</tool_call>'
        self.server.scripts = [[chat_event({"reasoning_content": PSEUDO_CALL + bad}), chat_event({}, "stop")]]
        await self.run_agent(client, self.lookup_tool(ran))
        self.assertEqual(ran, [])

    async def test_responses_reasoning_calls_need_sendable_arguments(self) -> None:
        ran: list[Any] = []
        tool = self.lookup_tool(ran)
        use_disabled_content_protection(self)
        client = await self.build("openai", REASONING)
        for arguments, expected in (('{"value":1e999}', []), ('{"value":"one"}', ["one"])):
            with self.subTest(arguments=arguments):
                ran.clear()
                text = f'<tool_call>{{"name":"lookup","arguments":{arguments}}}</tool_call>'
                # Summaries are never read for calls; only a reasoning item with its own text is.
                item = {"type": "reasoning", "id": "rs_1", "summary": [], "text": text}
                *events, completed = _responses(REASONING, False, "")
                added = {"type": "response.output_item.added", "output_index": 1, "item": item}
                self.server.scripts = [[*events, added, completed], list(_responses(REASONING, False, ""))]
                await self.run_agent(client, tool)
                self.assertEqual(ran, expected)

    async def test_promotion_itself_refuses_unsendable_arguments(self) -> None:
        reasoning = '<tool_call>{"name":"lookup","arguments":{"value":1e999}}</tool_call>'
        message = AIMessage("", additional_kwargs={"desktop_complete": True, "reasoning_content": reasoning})
        self.assertFalse(self.rag._promote_thinking_tool_calls(message).tool_calls)
        with patch.object(components, "desktop_launch", return_value=None):
            self.assertTrue(self.rag._promote_thinking_tool_calls(message).tool_calls)

    async def test_ollama_reasoning_calls_need_a_clean_ending(self) -> None:
        ran: list[Any] = []
        tool = self.lookup_tool(ran)
        use_disabled_content_protection(self)
        replies: list[list[dict[str, Any]]] = []

        def line(thinking: str = "", reason: str = "") -> dict[str, Any]:
            message = {"role": "assistant", "content": "", "thinking": thinking}
            return {"model": "local", "message": message, "done": bool(reason), **({"done_reason": reason} if reason else {})}

        async def wire(*args: Any, **kwargs: Any) -> Any:
            for row in replies.pop(0):
                yield row

        half = len(PSEUDO_CALL) // 2
        with patch.object(desktop_models.DesktopOllama, "_acreate_chat_stream", wire):
            client = desktop_models.DesktopOllama(model="local", base_url=self.server.url, reasoning=True)
            for name, reply, expected in (
                ("clean", [line(PSEUDO_CALL), line(reason="stop")], ["reasoned"]),
                ("unloaded", [line(PSEUDO_CALL), line(reason="unload")], []),
                ("after the ending", [line(reason="stop"), line(PSEUDO_CALL)], []),
                ("around the ending", [line(PSEUDO_CALL[:half]), line(reason="stop"), line(PSEUDO_CALL[half:])], []),
            ):
                with self.subTest(name=name):
                    ran.clear()
                    replies[:] = [reply, [line(reason="stop")]]
                    text = await self.run_agent(client, tool)
                    self.assertEqual(ran, expected)
                    self.assertEqual("The reply was interrupted." in text, not expected)

    async def test_anthropic_error_during_a_reply_is_classified(self) -> None:
        client = await self.build("anthropic", CLAUDE)
        events = [*itertools.takewhile(lambda row: row["type"] != "message_delta", _messages(False, ""))]
        self.server.scripts = [[*events, {"type": "error", "error": {"type": "overloaded_error", "message": KEY}}]]
        with self.assertRaises(desktop_models.ProviderFailure) as caught:
            async for _ in client.bind_tools(TOOLS).astream("question"):
                pass
        self.assertEqual(caught.exception.code, "provider_error")
        self.assertNotIn(KEY, str(caught.exception))

    async def test_reasoning_without_high_and_direct_anthropic_output_cap(self) -> None:
        with patch("ragtime.desktop_models._catalog", return_value={REASONING: {"reasoning": True, "reasoning_effort": ["low"]}}):
            client = await self.build("openai", REASONING)
            await self.collect(client, [HumanMessage("private message")])
            self.assertEqual(self.server.requests[-1][-1]["reasoning"], {"summary": "auto"})
        await self.build("anthropic", CLAUDE)
        client = await self.rag._build_llm("anthropic", CLAUDE, 9999)
        assert client is not None
        self.assertEqual(client.max_tokens, 256)

    def lookup_tool(self, ran: list[Any]) -> StructuredTool:
        def lookup(value: Any) -> str:
            """Lookup a fixture."""
            ran.append(value)
            self.server.arguments = None
            return f"found {value}"

        return StructuredTool.from_function(lookup)

    async def run_agent(self, client: Any, tool: StructuredTool) -> str:
        executor = self.rag._build_runtime_executor([tool], "Use the tool.", llm=client)
        assert executor
        text = ""
        async for event in executor.astream_events({"user_input": [HumanMessage("question")], "chat_history": []}, version="v2"):
            if event["event"] == "on_chat_model_stream" and "chunk" in event["data"]:
                text += event["data"]["chunk"].text()
        return text

    async def build(self, provider: str, model: str) -> Any:
        self.rag._app_settings = {
            **vars(self.saved),
            "llm_provider": provider,
            "llm_model": model,
            "default_chat_model": f"{provider}::{model}",
            f"{provider}_api_key": KEY,
            "llm_max_tokens": 4096,
        }
        limit = await self.rag._resolve_chat_request_max_tokens(provider, model)
        client = await self.rag._build_llm(provider, model, limit)
        assert client is not None
        return client

    async def test_offline_catalog_requires_documented_size_and_uses_responses(self) -> None:
        self.server.catalog_down = True
        config = {"provider": "openai", "api_key": KEY, "model": CLASSIC}
        missing = await self.client.put(ROOT, json=config)
        self.assertEqual(missing.json()["detail"]["code"], "context_size_required")
        self.assertEqual((await self.client.put(ROOT, json={**config, "context_limit": 20000})).status_code, 200)
        client = self.rag.llm
        self.assertEqual(await self.rag._resolve_chat_context_limit("openai", CLASSIC), 20000)
        with self.assertRaisesRegex(components.ChatContextWindowExceededError, "Settings > AI Models"):
            await self.rag._resolve_chat_context_limit("openai", "missing")
        await self.collect(client, [HumanMessage("private message")])
        _, path, _, body = self.server.requests[-1]
        self.assertEqual(path, "/v1/responses")
        self.assertFalse({"reasoning", "temperature", "max_output_tokens"} & body.keys())

    async def test_failed_catalog_is_shared_across_message_checks_but_setup_can_retry(self) -> None:
        self.server.catalog_down = True
        self.saved.openai_compatible_model_limits = {CLASSIC: {"context_limit": 16000}}
        for _ in range(2):
            await self.build("openai", CLASSIC)
            self.assertFalse(await self.rag._request_supports_reference_images(CLASSIC, "openai"))
            self.assertEqual(await self.rag._resolve_chat_context_limit("openai", CLASSIC), 16000)
        self.assertEqual([request[1] for request in self.server.requests], ["/api.json"])
        self.server.catalog_down = False
        result = await self.client.post(ROOT + "/test", json={"provider": "openai", "api_key": KEY})
        self.assertEqual(result.json()["models"][0]["context_limit"], 64000)

    async def test_hosted_output_budget_and_history_fit(self) -> None:
        self.server.anthropic_output = 64000
        for provider, model, _ in CASES:
            with (
                self.subTest(model=model),
                patch("ragtime.desktop_models._catalog", return_value={model: {"reasoning": model == REASONING, "limit": {"context": 64000, "output": 64000}}}),
            ):
                client = await self.build(provider, model)
                self.assertEqual(client.max_tokens, 32000)
                await self.collect(client, [HumanMessage("private message")])
                token_field = {CLASSIC: "max_completion_tokens", REASONING: "max_output_tokens", CLAUDE: "max_tokens"}[model]
                self.assertEqual(self.server.requests[-1][-1][token_field], 32000)

        def count(**kwargs: Any) -> int:
            return 200 + 1000 * len(kwargs["chat_history"])

        with (
            patch("ragtime.desktop_models._catalog", return_value={CLASSIC: {"reasoning": False, "limit": {"context": 4096, "output": 8000}}}),
            patch.object(self.rag, "_count_chat_request_input_tokens", side_effect=count),
        ):
            client = await self.build("openai", CLASSIC)
            for length, expected in ((0, 2872), (8, 896)):
                resolution, history, _ = await self.rag._prepare_chat_context_window(
                    llm_resolution=components.RequestLLMResolution(client, "openai", CLASSIC),
                    system_prompt="",
                    tool_scope_prompt="",
                    turn_system_content="",
                    chat_history=[HumanMessage("old")] * length,
                    user_content="new",
                    tools=[],
                )
                self.assertEqual(len(history), min(length, 3))
                assert resolution.llm
                await self.collect(resolution.llm, [*history, HumanMessage("new")])
                self.assertEqual(self.server.requests[-1][-1]["max_completion_tokens"], expected)

    async def test_limit_notice_even_when_reasoning_consumes_every_token(self) -> None:
        for provider, model, _ in CASES:
            client = await self.build(provider, model)
            for limit in ("partial", "empty"):
                with self.subTest(model=model, limit=limit):
                    self.server.limit = limit
                    chunks = [chunk async for chunk in client.astream("private message")]
                    text = "".join(chunk.text() for chunk in chunks)
                    if limit == "partial":
                        self.assertTrue(text.startswith("first second"))
                    self.assertEqual(text.lower().count("output limit"), 1, f"{model} {limit}: {text!r}")
                    # The agent and streaming callbacks both aggregate the same chunks.
                    for _ in range(2):
                        combined = chunks[0]
                        for chunk in chunks[1:]:
                            combined = combined + chunk
                        self.assertEqual(combined.text(), text)

    async def test_rejections_are_not_connectivity_errors_and_logs_are_safe(self) -> None:
        for provider, model, _ in CASES:
            self.server.error = ""
            client = await self.build(provider, model)
            for failure, expected in (("rejected", "provider_error"), ("failure", "provider_error")):
                self.server.error = failure
                with self.assertRaises(Exception) as caught:
                    await self.collect(client, [HumanMessage("private message")])
                with self.assertLogs("ragtime", level="WARNING") as logs:
                    event = self.rag._provider_error_stream_event(caught.exception, components.RequestLLMResolution(client, provider, model))
                assert event
                self.assertEqual(event["code"], expected)
                if failure == "failure":
                    self.assertEqual(event["content"], "The AI provider had a problem. Try again shortly.")
                self.assertIn(getattr(caught.exception, "origin", type(caught.exception).__name__), str(logs.output))
                self.assertIn(expected, str(logs.output))
                self.assertNotIn(KEY, str(logs.output))
                self.assertNotIn(self.server.url, str(logs.output))

    async def collect(self, client: Any, messages: list[Any]) -> Any:
        chunks = [chunk async for chunk in client.astream(messages)]
        self.assertGreater(len(chunks), 1)
        return sum(chunks[1:], chunks[0])

    async def test_stream_tools_then_reply_and_catalog_privacy(self) -> None:
        for provider, model, endpoint in CASES:
            with self.subTest(model=model):
                self.server.requests.clear()
                client = (await self.build(provider, model)).bind_tools(TOOLS)
                self.assertEqual(await self.rag._resolve_chat_context_limit(provider, model), {CLASSIC: 64000, REASONING: 128000, CLAUDE: 32000}[model])
                await self.rag._request_supports_reference_images(model, provider)
                question = HumanMessage("private message")
                call = await self.collect(client, [question])
                self.assertEqual(call.tool_calls[0]["name"], "lookup")
                answer = await self.collect(client, [question, call, ToolMessage("found it", tool_call_id=call.tool_calls[0]["id"])])
                self.assertIn("first second", answer.text())
                posts = [req for req in self.server.requests if req[0] == "POST"]
                self.assertEqual([req[1] for req in posts], [endpoint, endpoint])
                body = posts[-1][3]
                self.assertIn("found it", json.dumps(body))
                self.assertIn("call_1", json.dumps(body))
                self.assertEqual(body["model"], model)
                self.assertTrue(body["tools"])
                if model == CLASSIC:
                    self.assertEqual(body["max_completion_tokens"], 512)
                    self.assertEqual(body["temperature"], 0)
                elif model == REASONING:
                    self.assertEqual(body["max_output_tokens"], 1024)
                    self.assertEqual(body["reasoning"], {"summary": "auto", "effort": "high"})
                else:
                    self.assertEqual(body["max_tokens"], 256)
                    self.assertEqual(body["messages"][1]["content"][0], THINKING)
                gets = [req for req in self.server.requests if req[0] == "GET"]
                if model == CLASSIC:
                    (catalog,) = gets
                    self.assertEqual((catalog[1], catalog[3]), ("/api.json", {}))
                    self.assertFalse({"authorization", "x-api-key", "cookie"} & catalog[2].keys())
                    for private in (KEY, "private message", model):
                        self.assertNotIn(private, str(catalog))
                elif model == CLAUDE:
                    self.assertTrue(all(req[1].startswith("/v1/models") for req in gets))
                else:
                    self.assertEqual(gets, [])

    async def test_cancel_while_waiting_for_next_chunk_closes_stream(self) -> None:
        self.server.hold = True
        for provider, model, _ in CASES:
            client = await self.build(provider, model)
            self.server.closed.clear()
            started = asyncio.Event()

            async def consume() -> None:
                async for chunk in client.astream("private message"):
                    if "first" in chunk.text():
                        started.set()

            task = asyncio.create_task(consume())
            try:
                await asyncio.wait_for(started.wait(), 5)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            await asyncio.wait_for(self.server.closed.wait(), 5)

    async def test_stream_failure_reasons_hide_provider_body(self) -> None:
        for provider, model, _ in CASES:
            self.server.error = ""
            client = await self.build(provider, model)
            resolution = components.RequestLLMResolution(client, provider, model)
            for error, reason in (("bad", "authentication"), ("billing" if model == CLAUDE else "quota", "payment_required"), ("rate", "rate_limited")):
                self.server.error = error
                with self.assertRaises(Exception) as failure:
                    await self.collect(client, [HumanMessage("private message")])
                event = self.rag._provider_error_stream_event(failure.exception, resolution)
                self.assertEqual((event or {}).get("code"), reason)
                self.assertNotIn(KEY, str(event))
            with self.assertRaises(desktop_models.ProviderFailure) as network:
                with desktop_models.provider_call():
                    raise httpx.ConnectError(KEY)
            offline = self.rag._provider_error_stream_event(network.exception, resolution)
            self.assertEqual((offline or {}).get("code"), "unavailable")

    async def test_chat_redirect_never_receives_credentials_or_messages(self) -> None:
        self.server.redirect = True
        for provider, model, endpoint in CASES:
            with self.subTest(model=model):
                client = await self.build(provider, model)
                self.server.requests.clear()
                with self.assertRaises(Exception):
                    await self.collect(client, [HumanMessage("private message")])
                self.assertEqual([req[1] for req in self.server.requests], [endpoint])

    async def test_terminal_reasons_survive_background_and_reopen_only_on_desktop(self) -> None:
        use_disabled_content_protection(self)
        runner = outcomes.BackgroundTaskOutcomeExecutionTests(methodName="run")
        original = runner._dependencies

        def dependencies(*args: Any, **kwargs: Any) -> Any:
            repository, rag, settings = original(*args, **kwargs)
            rag.desktop_tools = SimpleNamespace(can_dispatch=lambda *_: True)
            return repository, rag, settings

        self.enterContext(patch.object(runner, "_dependencies", side_effect=dependencies))
        policy = make_execution_policy("general", source="workspace_agent")
        for provider in ("openai", "anthropic", "openai_compatible"):
            for status, reason in ((401, "authentication"), (402, "payment_required"), (429, "rate_limited"), (0, "unavailable"), (400, "provider_error")):
                request = httpx.Request("POST", "http://fixture")
                exc = (
                    httpx.HTTPStatusError(KEY, request=request, response=httpx.Response(status, json={"error": {"message": KEY}}))
                    if status
                    else httpx.ConnectError(KEY)
                )
                with self.assertRaises(desktop_models.ProviderFailure) as marked:
                    with desktop_models.provider_call():
                        raise exc
                event = self.rag._provider_error_stream_event(marked.exception, components.RequestLLMResolution(object(), provider, CLASSIC))
                assert event

                async def stream():
                    yield event

                with patch.object(background_tasks, "desktop_launch", return_value=object()), patch.object(routes, "desktop_launch", return_value=object()):
                    repository, _ = await runner._run(stream(), policy, model=f"{provider}::{CLASSIC}")
                    update = repository.update_chat_task_status.await_args
                    self.assertEqual(update.args[1], ChatTaskStatus.failed)
                    self.assertEqual(update.kwargs["termination_reason"], reason)
                    task = SimpleNamespace(status=update.args[1], termination_reason=reason)
                    frame = routes._completion_frame(task)
                    self.assertIn(reason, frame)
                    self.assertNotIn(KEY, str(update))
                self.assertNotIn("termination_reason", routes._completion_frame(task))
        with patch.object(background_tasks, "desktop_launch", return_value=None):
            event = {"type": "error", "code": "authentication", "provider": "anthropic", "content": "fixture"}
            repository, _ = await runner._run(stream(), policy, model="anthropic::fixture")
            repository.complete_chat_task.assert_awaited_once()

    async def test_server_clients_and_limits_unchanged(self) -> None:
        with (
            patch.object(components, "desktop_launch", return_value=None),
            patch.object(components, "get_context_limit", return_value=12345),
            patch.object(components, "get_output_limit", return_value=345),
            patch.object(httpx.AsyncClient, "get", side_effect=httpx.ConnectError("fixture")),
            patch.object(components, "get_compatible_model", return_value=SimpleNamespace(id="chat", context_limit=32100, max_output_tokens=345)),
        ):
            for provider in ("openai", "anthropic", "openai_compatible"):
                self.rag._app_settings = {"llm_max_tokens": 1024, f"{provider}_api_key": KEY, "openai_compatible_base_url": self.server.url + "/v1"}
                self.assertEqual(await self.rag._resolve_chat_request_max_tokens(provider, "chat"), 345)
                self.assertEqual(await self.rag._resolve_chat_context_limit(provider, "chat"), 32100 if provider == "openai_compatible" else 12345)
                client = await self.rag._build_llm(provider, "chat", 345)
                assert client
                self.assertEqual(client.temperature, 0)
                self.assertEqual(client.max_tokens, 345)
                resolution = components.RequestLLMResolution(client, provider, "chat")
                event = self.rag._provider_error_stream_event(httpx.ConnectError("fixture"), resolution)
                self.assertEqual((event or {}).get("code"), "unavailable" if provider == "openai_compatible" else None)


def test_openai_limits_ignore_compatible_limits_when_verified_snapshot_exists():
    settings = {
        "_desktop_verified_models": {"openai::shared": 8192},
        "openai_compatible_model_limits": {
            "shared": {"context_limit": 4096, "max_output_tokens": 512},
        },
    }
    model = _openai_limits(settings, "shared", {})
    assert model.context_limit == 8192
    assert model.max_output_tokens is None
