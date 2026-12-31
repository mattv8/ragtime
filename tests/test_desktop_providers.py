import asyncio
import hashlib
import json
import unittest
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from ragtime import desktop_providers as providers
from ragtime.core.encryption import reset_key_mismatch_state
from ragtime.rag import components

ROOT = "/desktop/provider"
SECRET = "synthetic-provider-key"


class CatalogDatabase:
    def __init__(self, saved, commit=None):
        self.saved = saved
        self.catalog = None
        self.commit = commit
        self.in_tx = False

    @asynccontextmanager
    async def tx(self):
        tx = CatalogTransaction(deepcopy(self.saved), deepcopy(self.catalog))
        self.in_tx = True
        try:
            yield tx
        finally:
            self.in_tx = False
        if tx.dirty:
            if self.commit:
                await self.commit(vars(tx.settings))
            else:
                cast(dict[str, Any], vars(self.saved)).update(vars(tx.settings))
            self.catalog = tx.catalog


class CatalogTransaction:
    def __init__(self, settings, catalog):
        self.settings = settings
        self.catalog = catalog
        self.dirty = False

    async def query_raw(self, query, *args):
        if "desktop_verified_models" in query:
            return [] if self.catalog is None else [{"catalog": self.catalog}]
        return [{"id": "default"}]

    async def execute_raw(self, query, *args):
        if "desktop_verified_models" in query:
            self.catalog = json.loads(args[0])
            self.dirty = True


class CatalogSettings:
    def __init__(self, tx):
        self.tx = tx

    async def get_settings(self):
        return self.tx.settings

    async def update_settings(self, updates):
        vars(self.tx.settings).update(updates)
        self.tx.dirty = True


class DesktopProvidersTest(unittest.IsolatedAsyncioTestCase):
    async def test_reopened_desktop_stream_reports_the_safe_provider_failure_category(self) -> None:
        from ragtime.indexer import routes
        from ragtime.indexer.models import ChatTaskStatus

        task = SimpleNamespace(
            conversation_id="owner-chat",
            status=ChatTaskStatus.failed,
            streaming_state=None,
            termination_reason="authentication",
            error_message="sensitive provider detail",
        )
        user = SimpleNamespace(id="owner", role="user")
        with (
            patch.object(routes.repository, "get_chat_task", return_value=task),
            patch.object(routes.repository, "check_conversation_access", return_value=True),
            patch.object(routes, "desktop_launch", return_value=object()),
        ):
            stream = await routes.stream_chat_task("task", user=cast(Any, user))
            chunks = [str(chunk) async for chunk in stream.body_iterator]
            self.assertEqual(json.loads(chunks[0].removeprefix("data: "))["termination_reason"], "authentication")
            self.assertNotIn(task.error_message, chunks[0])

    async def asyncSetUp(self):
        # Another suite may have left the process-wide flag set.
        reset_key_mismatch_state()
        self.requests: list[bytes] = []
        self.status = 200
        self.payload = {"data": [{"id": "chat", "display_name": "Chat"}]}
        server = await asyncio.start_server(self.respond, "127.0.0.1", 0)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        self.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        self.config = {"provider": "openai_compatible", "base_url": self.url + "/v1", "api_key": SECRET}
        self.saved = SimpleNamespace(llm_provider="openai", llm_model="", openai_compatible_api_key="old")
        self.enterContext(patch.object(providers.repository, "get_settings", return_value=self.saved))
        self.update = self.enterContext(patch.object(providers.repository, "update_settings", side_effect=self.persist))
        self.db = CatalogDatabase(self.saved, self.update)
        self.enterContext(patch.object(providers, "get_db", return_value=self.db))
        self.enterContext(patch.object(providers, "_SettingsTransaction", CatalogSettings))
        self.enterContext(
            patch.object(providers.desktop_provider_catalog, "desktop_launch", return_value=SimpleNamespace(encryption_key="synthetic-profile-key"))
        )
        self.invalidate = self.enterContext(patch.object(providers, "invalidate_settings_cache"))
        self.enterContext(patch.object(providers, "rag", components.RAGComponents()))
        self.enterContext(patch.object(components, "desktop_launch", return_value=object()))
        app = FastAPI()
        app.include_router(providers.router)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))

    async def persist(self, values):
        vars(self.saved).update(values)
        return self.saved

    async def respond(self, reader, writer):
        self.requests.append(await reader.readuntil(b"\r\n\r\n"))
        body = json.dumps(self.payload).encode()
        writer.write(f"HTTP/1.1 {self.status} Fixture\r\nLocation: /redirected\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def test_catalog_exposes_only_safe_nondefault_compatible_endpoint(self):
        self.saved.llm_provider = "lmstudio"
        self.saved.llm_model = "local"
        self.saved.default_chat_model = "lmstudio::local"
        self.saved.allowed_chat_models = ["lmstudio::local", "openai_compatible::chat"]
        verified = {"lmstudio::local": 8192, "openai_compatible::chat": 8192}
        for endpoint, expected in [
            (" http://localhost:8088/v1/ ", "http://localhost:8088/v1"),
            ("http://user:secret@localhost:8088/v1", None),
            ("http://localhost:8088/v1?key=secret", None),
            ("http://localhost:8088/v1#secret", None),
        ]:
            with self.subTest(endpoint=endpoint), patch.object(providers, "read_verified_models", return_value=verified):
                self.saved.openai_compatible_base_url = endpoint
                catalog = (await self.client.get(ROOT + "/catalog")).json()
                available = (await providers.desktop_available_models()).model_dump()
                for response in (catalog, available):
                    state = next(row for row in response["provider_states"] if row["provider"] == "openai_compatible")
                    self.assertEqual(state["base_url"], expected)

    async def test_save_retests_exact_model_and_reads_only_saved_selection(self):
        self.assertFalse((await self.client.get(ROOT)).json()["configured"])
        self.assertEqual((await providers.desktop_available_models()).models, [])
        tested = await self.client.post(ROOT + "/test", json=self.config)
        self.assertTrue(tested.json()["needs_context_size"])
        self.assertEqual(tested.json()["models"][0]["id"], "chat")
        self.assertEqual(tested.json()["models"][0]["provider"], "openai_compatible")
        rejected = await self.client.put(ROOT, json={**self.config, "model": "CHAT"})
        self.assertEqual(rejected.status_code, 422)
        self.update.assert_not_awaited()
        self.assertEqual(rejected.json()["detail"]["code"], "model_unavailable")
        missing = await self.client.put(ROOT, json={**self.config, "model": "chat"})
        self.assertEqual(missing.status_code, 422)
        self.assertEqual(missing.json()["detail"]["code"], "context_size_required")
        self.update.assert_not_awaited()
        saved = await self.client.put(ROOT, json={**self.config, "model": "chat", "context_limit": 16384})
        expected = {
            "configured": True,
            "provider": "openai_compatible",
            "base_url": self.url + "/v1",
            "model": "chat",
            "context_limit": 16384,
            "needs": None,
            "has_key": True,
        }
        self.assertEqual(self.saved.openai_compatible_model_limits, {"chat": {"context_limit": 16384}})
        self.assertEqual(saved.json(), expected)
        self.assertEqual((await self.client.get(ROOT)).json(), expected)
        self.update.assert_awaited_once()
        self.invalidate.assert_called_once()
        self.assertEqual(getattr(providers.rag.llm, "model_name", None), "chat")
        self.assertEqual(self.saved.openai_compatible_api_key, SECRET)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::chat")
        self.assertEqual(self.saved.allowed_chat_models, ["openai_compatible::chat"])
        catalog = await providers.desktop_available_models()
        self.assertEqual([(row.provider, row.id) for row in catalog.models], [("openai_compatible", "chat")])
        self.assertEqual(catalog.allowed_models, ["openai_compatible::chat"])
        self.assertEqual(catalog.default_model, "chat")
        self.assertEqual(catalog.current_model, "chat")
        self.assertEqual(len(self.requests), 4)
        for request in self.requests:
            self.assertIn(b"GET /v1/models ", request)
            self.assertIn(f"Authorization: Bearer {SECRET}".encode(), request)

    async def test_new_provider_uses_registry_fields_and_verified_context(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            result = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.saved.llm_lmstudio_base_url, self.url)
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"lmstudio::chat": 8192})

    async def test_bulk_save_and_hidden_model_diff(self):
        def catalog(ids):
            return providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id=model, name=model, context_limit=8192) for model in ids])

        staged = SimpleNamespace(llm=object(), desktop_context=None)
        config = {"provider": "lmstudio", "base_url": self.url, "model": "one"}
        with (
            patch.object(providers, "discover", side_effect=[catalog(["one", "two", "three"]), catalog(["one", "two", "three", "four"])]),
            patch.object(providers, "_prepare_client", return_value=staged),
        ):
            first = await self.client.put(ROOT, json=config)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(self.saved.allowed_chat_models, ["lmstudio::one", "lmstudio::two", "lmstudio::three"])
            self.saved.allowed_chat_models = ["lmstudio::one", "lmstudio::three"]
            second = await self.client.put(ROOT, json=config)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(self.saved.allowed_chat_models, ["lmstudio::one", "lmstudio::three", "lmstudio::four"])

    async def test_refresh_preserves_hidden_models_and_promotes_default(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "hidden")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("hidden", "new")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial, live]), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
            self.assertEqual(saved.status_code, 200, saved.text)
            self.saved.allowed_chat_models = ["lmstudio::one"]
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual((result.json()["added_count"], result.json()["removed_count"]), (1, 1))
        self.assertTrue(result.json()["default_changed"])
        self.assertEqual(self.saved.allowed_chat_models, ["lmstudio::new"])
        self.assertEqual(self.saved.default_chat_model, "lmstudio::new")
        self.assertIs(providers.rag.llm, staged.llm)

    async def test_refresh_preserves_manual_limit_and_counts_missing(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id="keep", name="keep"), row(id="gone", name="gone", context_limit=8192)], needs_context_size=True)
        live = providers.ProviderModels(models=[row(id="keep", name="keep"), row(id="missing", name="missing")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial, live]), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={**self.config, "model": "keep", "context_limit": 16384})
            self.assertEqual(saved.status_code, 200, saved.text)
            result = await self.client.post(ROOT + "/openai_compatible/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["missing_context_count"], 1)
        self.assertEqual(result.json()["removed_count"], 1)
        self.assertEqual(self.saved.openai_compatible_model_limits["keep"]["context_limit"], 16384)

    async def test_refresh_clears_default_when_only_hidden_model_survives(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "hidden")])
        live = providers.ProviderModels(models=[row(id="hidden", name="hidden", context_limit=8192)])
        with (
            patch.object(providers, "discover", side_effect=[initial, live]),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
            self.saved.allowed_chat_models = ["lmstudio::one"]
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertTrue(result.json()["default_changed"])
        self.assertIsNone(self.saved.default_chat_model)
        self.assertIsNone(providers.rag.llm)

    async def test_refresh_rejects_changed_key_and_unconfigured_providers(self):
        self.assertEqual((await self.client.post(ROOT + "/unknown/refresh")).status_code, 404)
        self.assertEqual((await self.client.post(ROOT + "/ollama/refresh")).status_code, 422)
        row = providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)
        models = providers.ProviderModels(models=[row])

        async def changed(*args, **kwargs):
            self.saved.openai_compatible_api_key = "changed"
            return models

        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
        with patch.object(providers, "discover", side_effect=changed):
            result = await self.client.post(ROOT + "/openai_compatible/refresh")
        self.assertEqual(result.status_code, 409, result.text)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")

    async def test_refresh_rejects_factory_default_ollama(self):
        self.saved.llm_ollama_base_url = "http://localhost:11434"
        with patch.object(providers, "discover") as discover:
            result = await self.client.post(ROOT + "/ollama/refresh")
        self.assertEqual(result.status_code, 422)
        discover.assert_not_called()
        self.assertIsNone(self.db.catalog)

    async def test_refresh_rejects_disconnect_during_discovery(self):
        row = providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)
        models = providers.ProviderModels(models=[row])
        with (
            patch.object(providers, "discover", return_value=models),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})

            async def disconnect(*args, **kwargs):
                assert self.db.catalog is not None
                self.db.catalog["providers"].pop("lmstudio")
                return models

            with patch.object(providers, "discover", side_effect=disconnect):
                result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 409)
        assert self.db.catalog is not None
        self.assertNotIn("lmstudio", self.db.catalog["providers"])

    async def test_refresh_empty_discovery_clears_default(self):
        row = providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)
        with (
            patch.object(providers, "discover", side_effect=[providers.ProviderModels(models=[row]), providers.ProviderModels(models=[])]),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["removed_count"], 1)
        self.assertTrue(result.json()["default_changed"])
        self.assertEqual(self.saved.allowed_chat_models, [])
        self.assertIsNone(self.saved.default_chat_model)
        self.assertIsNone(providers.rag.llm)

    async def test_loopback_empty_response_removes_last_model_on_refresh(self):
        payloads = {
            "llama_cpp": ({"data": [{"id": "chat", "context_length": 8192}]}, {"data": []}),
            "lmstudio": ({"models": [{"key": "chat", "type": "llm", "max_context_length": 8192}]}, {"models": []}),
            "omlx": ({"models": [{"id": "chat", "model_type": "llm", "max_context_window": 8192}]}, {"models": []}),
        }
        for provider, (initial, empty) in payloads.items():
            with self.subTest(provider=provider):
                self.payload = initial
                with patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)):
                    saved = await self.client.put(ROOT, json={"provider": provider, "base_url": self.url, "model": "chat"})
                    self.assertEqual(saved.status_code, 200, saved.text)
                    self.payload = empty
                    result = await self.client.post(ROOT + f"/{provider}/refresh")
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["removed_count"], 1)
                self.assertTrue(result.json()["default_changed"])
                self.assertIsNone(self.saved.default_chat_model)
                self.assertIsNone(providers.rag.llm)

    async def test_loopback_lmstudio_refresh_with_only_embedding_model_clears_chat_models(self):
        self.payload = {"models": [{"key": "chat", "type": "llm", "max_context_length": 8192}]}
        with patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
            self.assertEqual(saved.status_code, 200, saved.text)
            self.payload = {"models": [{"key": "embed", "type": "embedding"}]}
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["removed_count"], 1)
        self.assertTrue(result.json()["default_changed"])
        self.assertEqual(self.saved.allowed_chat_models, [])
        self.assertIsNone(self.saved.default_chat_model)

    async def test_refresh_ollama_bypasses_cache_and_preserves_transient_context(self):
        row = providers.desktop_models.ProviderModel
        models = providers.ProviderModels(models=[row(id=name, name=name) for name in ("one", "two")])
        failed = False
        calls = []

        async def context(_base, model, **kwargs):
            calls.append(kwargs["refresh"])
            return None if failed and model == "two" else 8192

        with (
            patch.object(providers, "discover", return_value=models),
            patch.object(providers.desktop_models, "ollama_context", side_effect=context),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            await self.client.put(ROOT, json={"provider": "ollama", "base_url": self.url, "model": "one"})
            failed = True
            calls.clear()
            result = await self.client.post(ROOT + "/ollama/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(calls, [True, True])
        assert self.db.catalog is not None
        self.assertEqual(self.db.catalog["providers"]["ollama"]["models"]["ollama::two"], 8192)

    async def test_refresh_typed_override_does_not_trust_stale_limits(self):
        from ragtime.core.openai_compatible import ModelLimitOverride

        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(
            models=[
                row(id="stale", name="stale", context_limit=8192),
                row(id="selected", name="selected", context_limit=8192),
            ]
        )
        live = providers.ProviderModels(models=[row(id=name, name=name) for name in ("stale", "manual")])
        with (
            patch.object(providers, "discover", side_effect=[initial, live]),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            await self.client.put(ROOT, json={**self.config, "model": "selected"})
            self.saved.openai_compatible_model_limits = {"manual": ModelLimitOverride(context_limit=16384)}
            result = await self.client.post(ROOT + "/openai_compatible/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        assert self.db.catalog is not None
        self.assertEqual(self.db.catalog["providers"]["openai_compatible"]["models"], {"openai_compatible::manual": 16384})
        self.assertEqual(result.json()["missing_context_count"], 1)

    async def test_refresh_rotated_key_preserves_hidden_models(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "hidden")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "hidden", "new")])
        with (
            patch.object(providers, "discover", side_effect=[initial, live]),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            await self.client.put(ROOT, json={**self.config, "model": "one"})
            self.saved.allowed_chat_models = ["openai_compatible::one"]
            self.saved.openai_compatible_api_key = "rotated"
            result = await self.client.post(ROOT + "/openai_compatible/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.saved.allowed_chat_models, ["openai_compatible::one", "openai_compatible::new"])

    async def test_refresh_fallback_attempts_only_one_model_per_provider(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "two", "three")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("two", "three")])
        with (
            patch.object(providers, "discover", side_effect=[initial, live]),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)) as prepare,
        ):
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
            prepare.reset_mock()
            prepare.side_effect = httpx.ConnectError("provider unreachable")
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(prepare.await_count, 1)
        self.assertIsNone(self.saved.default_chat_model)

    async def test_refresh_fallback_retries_same_provider_after_model_failure(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "two", "three")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("two", "three")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial, live]), patch.object(providers, "_prepare_client", return_value=staged) as prepare:
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
            self.assertEqual(saved.status_code, 200, saved.text)
            prepare.reset_mock()
            prepare.side_effect = [ValueError("model unavailable"), staged]
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(prepare.await_count, 2)
        self.assertEqual(self.saved.default_chat_model, "lmstudio::three")
        self.assertIs(providers.rag.llm, staged.llm)

    async def test_refresh_fallback_per_model_timeout_still_tries_same_provider(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "two", "three")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("two", "three")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial]), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
        self.assertEqual(saved.status_code, 200, saved.text)

        async def slow_first_model(snapshot):
            if snapshot["default_chat_model"] == "lmstudio::two":
                await asyncio.sleep(0.2)
            return staged

        with (
            patch.object(providers, "discover", return_value=live),
            patch.object(providers, "_prepare_client", side_effect=slow_first_model) as prepare,
            patch.object(providers, "_REFRESH_ATTEMPT_TIMEOUT_SECONDS", 0.01),
        ):
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(prepare.await_count, 2)
        self.assertEqual(self.saved.default_chat_model, "lmstudio::three")
        self.assertIs(providers.rag.llm, staged.llm)

    async def test_refresh_rejects_clear_when_fallback_identity_changes_during_staging(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "two", "three")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("two", "three")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial]), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
        self.assertEqual(saved.status_code, 200, saved.text)
        catalog_module = providers.desktop_provider_catalog
        fallback_url = "https://fallback.example.test/v1"
        old_identity = catalog_module.connection_identity("openai_compatible", fallback_url, "old-key")
        new_identity = catalog_module.connection_identity("openai_compatible", fallback_url, "new-key")
        assert self.db.catalog is not None
        self.db.catalog["providers"]["openai_compatible"] = {"identity": old_identity, "models": {"openai_compatible::fallback": 8192}}
        self.saved.openai_compatible_base_url = fallback_url
        self.saved.openai_compatible_api_key = "old-key"
        self.saved.allowed_chat_models = ["lmstudio::one", "lmstudio::two", "openai_compatible::fallback"]

        async def fail_while_fallback_reconnects(snapshot):
            if snapshot["llm_provider"] == "openai_compatible":
                # The fallback provider is reconnected with a new key while the old-key attempt is failing.
                assert self.db.catalog is not None
                self.db.catalog["providers"]["openai_compatible"]["identity"] = new_identity
            raise ValueError("model unavailable")

        with patch.object(providers, "discover", return_value=live), patch.object(providers, "_prepare_client", side_effect=fail_while_fallback_reconnects):
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 409, result.text)
        self.assertIn("settings_changed", result.text)
        self.assertEqual(self.saved.default_chat_model, "lmstudio::one")

    async def test_refresh_rejects_subscription_identity_change(self):
        self.saved.github_copilot_access_token = "first"
        models = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)])

        def identity(_provider, settings):
            return settings["github_copilot_access_token"]

        async def discover(_provider, snapshot):
            self.saved.github_copilot_access_token = "second"
            return SimpleNamespace(identity=snapshot["github_copilot_access_token"], models=models)

        with (
            patch.object(providers.desktop_subscription_models, "identity_for_snapshot", side_effect=identity),
            patch.object(providers.desktop_subscription_models, "discover", side_effect=discover),
        ):
            result = await self.client.post(ROOT + "/github_copilot/refresh")
        self.assertEqual(result.status_code, 409, result.text)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")

    async def test_omitted_model_preserves_existing_default(self):
        catalog = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)])
        client = object()
        staged = SimpleNamespace(llm=client, desktop_context=None)
        with patch.object(providers, "discover", return_value=catalog), patch.object(providers, "_prepare_client", return_value=staged):
            first = await self.client.put(ROOT, json={**self.config, "model": "chat"})
            second = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "set_default": False})
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::chat")
        self.assertIs(providers.rag.llm, client)

    async def test_omitted_model_requires_discovered_context(self):
        catalog = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat")])
        with patch.object(providers, "discover", return_value=catalog):
            result = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "set_default": False})
        self.assertEqual(result.json()["detail"]["code"], "context_size_required")

    async def test_omitted_model_never_changes_missing_default(self):
        catalog = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)])
        with (
            patch.object(providers, "discover", return_value=catalog),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            invalid = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "set_default": True})
            missing = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "set_default": False})
        self.assertEqual((invalid.status_code, missing.status_code), (422, 409))
        self.assertEqual(missing.json()["detail"]["code"], "settings_changed")
        self.assertFalse(getattr(self.saved, "default_chat_model", None))

    async def test_unsaved_endpoint_does_not_inherit_provider_name(self):
        self.saved.openai_compatible_base_url = self.url + "/different"
        self.saved.openai_compatible_provider_name = "Saved host"
        catalog = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat")])
        with patch.object(providers, "discover", return_value=catalog):
            result = await self.client.post(ROOT + "/test", json=self.config)
        self.assertEqual(result.status_code, 200)
        self.assertNotIn("Saved host", result.text)

    async def test_ollama_resave_drops_vanished_and_keeps_live_transient_failure(self):
        def catalog(*names):
            return providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id=name, name=name) for name in names])

        async def context(_base, model, **_kwargs):
            return None if model == "transient" and failed else 8192

        failed = False
        with (
            patch.object(providers, "discover", side_effect=[catalog("selected", "transient", "gone"), catalog("selected", "transient")]),
            patch.object(providers.desktop_models, "ollama_context", side_effect=context),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            first = await self.client.put(ROOT, json={"provider": "ollama", "base_url": self.url, "model": "selected"})
            failed = True
            second = await self.client.put(ROOT, json={"provider": "ollama", "base_url": self.url, "model": "selected"})
        self.assertEqual((first.status_code, second.status_code), (200, 200), second.text)
        assert self.db.catalog is not None
        models = self.db.catalog["providers"]["ollama"]["models"]
        self.assertEqual(set(models), {"ollama::selected", "ollama::transient"})
        self.assertEqual(models["ollama::transient"], 8192)

    async def test_ollama_bulk_resolution_isolates_failures(self):
        catalog = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id=model, name=model) for model in ("good", "bad", "also-good")])

        async def context(_base, model, **_kwargs):
            if model == "bad":
                raise ValueError("failed")
            return 8192

        with (
            patch.object(providers, "discover", return_value=catalog),
            patch.object(providers.desktop_models, "ollama_context", side_effect=context),
            patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)),
        ):
            good = await self.client.put(ROOT, json={"provider": "ollama", "base_url": self.url, "model": "good"})
            bad = await self.client.put(ROOT, json={"provider": "ollama", "base_url": self.url, "model": "bad"})
        self.assertEqual(good.status_code, 200, good.text)
        self.assertEqual(set(self.saved.allowed_chat_models), {"ollama::good", "ollama::also-good"})
        self.assertEqual(bad.json()["detail"]["code"], "context_size_required")

    def test_catalog_cap_keeps_priority_and_latest(self):
        models = {f"lmstudio::{i}": 8192 for i in range(6)}
        entries = {"lmstudio": {"identity": "a" * 64, "models": models}}
        with patch.object(providers.desktop_provider_catalog, "_MAX_MODELS", 4):
            providers._fit_catalog_limits(
                entries, "lmstudio", required_models={"lmstudio::0"}, allowed_models={"lmstudio::1", "lmstudio::2"}, latest_models={"lmstudio::3"}
            )
        self.assertEqual(set(models), {f"lmstudio::{i}" for i in range(4)})
        entries = {"lmstudio": {"identity": "a" * 64, "models": {f"lmstudio::{i}": 8192 for i in range(6)}}}
        with patch.object(providers.desktop_provider_catalog, "_MAX_BYTES", 180):
            providers._fit_catalog_limits(entries, "lmstudio", required_models={"lmstudio::0"}, allowed_models=set(), latest_models={"lmstudio::1"})
        self.assertTrue({"lmstudio::0", "lmstudio::1"} <= set(entries["lmstudio"]["models"]))

    def test_catalog_cap_protects_required_across_providers(self):
        entries = {
            "openai": {"identity": "a" * 64, "models": {"openai::other": 8192}},
            "lmstudio": {"identity": "b" * 64, "models": {f"lmstudio::{name}": 8192 for name in ("selected", "allowed", "latest", "other")}},
        }
        with patch.object(providers.desktop_provider_catalog, "_MAX_MODELS", 2):
            providers._fit_catalog_limits(
                entries, "lmstudio", required_models={"lmstudio::selected"}, allowed_models={"lmstudio::allowed"}, latest_models={"lmstudio::latest"}
            )
        self.assertEqual(set(entries["lmstudio"]["models"]), {"lmstudio::selected"})
        with patch.object(providers.desktop_provider_catalog, "_MAX_MODELS", 1):
            with self.assertRaises(providers.HTTPException) as error:
                providers._fit_catalog_limits(entries, "lmstudio", required_models={"lmstudio::selected"}, allowed_models=set(), latest_models=set())
        detail: object = getattr(error.exception, "detail")
        assert isinstance(detail, dict)
        self.assertEqual((error.exception.status_code, detail["code"]), (422, "catalog_full"))

    async def test_nondefault_save_preserves_other_provider_and_falls_back_without_default(self):
        models = providers.ProviderModels(
            models=[providers.desktop_models.ProviderModel(id=name, name=name, context_limit=8192) for name in ("first", "second")]
        )
        staged = SimpleNamespace(llm=object(), desktop_context=object())
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "first"})
            original = providers.rag.llm
            for model in ("first", "second"):
                response = await self.client.put(ROOT, json={**self.config, "model": model, "set_default": False})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(self.saved.default_chat_model, "lmstudio::first")
                self.assertIs(providers.rag.llm, original)
            self.saved.default_chat_model = "missing::model"
            response = await self.client.put(ROOT, json={**self.config, "model": "second", "set_default": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::second")

    async def test_rotated_active_provider_rebuilds_or_falls_back(self):
        models = providers.ProviderModels(
            models=[providers.desktop_models.ProviderModel(id=name, name=name, context_limit=8192) for name in ("first", "second")]
        )
        first = SimpleNamespace(llm=object(), desktop_context=object())
        rebuilt = SimpleNamespace(llm=object(), desktop_context=object())
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", return_value=first):
            await self.client.put(ROOT, json={**self.config, "model": "first"})
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", side_effect=[first, rebuilt]) as prepare:
            response = await self.client.put(ROOT, json={**self.config, "api_key": "rotated", "model": "second", "set_default": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::first")
        self.assertIs(providers.rag.llm, rebuilt.llm)
        snapshot = prepare.await_args_list[-1].args[0]
        self.assertEqual(snapshot["openai_compatible_api_key"], "rotated")
        self.assertEqual(snapshot["llm_model"], "first")
        self.assertEqual(set(snapshot["_desktop_verified_models"]), {"openai_compatible::first", "openai_compatible::second"})
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", side_effect=[first, ValueError("secret")]):
            response = await self.client.put(ROOT, json={**self.config, "api_key": "again", "model": "second", "set_default": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::second")
        self.assertIs(providers.rag.llm, first.llm)

    def guarded_prepare(self, results):
        """Record each client build and whether it ran inside db.tx() or while selection_lock was held."""
        violations: list[str] = []
        calls: list[dict[str, Any]] = []

        async def prepare(snapshot):
            calls.append(snapshot)
            if self.db.in_tx:
                violations.append("inside db.tx()")
            if providers.desktop_models.selection_lock.locked():
                violations.append("under selection_lock")
            return results.pop(0)

        return prepare, calls, violations

    async def test_save_rebuilds_kept_default_outside_transaction_and_lock(self):
        models = providers.ProviderModels(
            models=[providers.desktop_models.ProviderModel(id=name, name=name, context_limit=8192) for name in ("first", "second")]
        )
        first = SimpleNamespace(llm=object(), desktop_context=object())
        rebuilt = SimpleNamespace(llm=object(), desktop_context=object())
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", return_value=first):
            await self.client.put(ROOT, json={**self.config, "model": "first"})
        prepare, calls, violations = self.guarded_prepare([first, rebuilt])
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", side_effect=prepare):
            response = await self.client.put(ROOT, json={**self.config, "api_key": "rotated", "model": "second", "set_default": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(violations, [])
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::first")
        self.assertIs(providers.rag.llm, rebuilt.llm)

    async def test_refresh_rebuilds_default_outside_transaction_and_lock(self):
        models = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="one", name="one", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
        self.assertEqual(saved.status_code, 200, saved.text)
        rebuilt = SimpleNamespace(llm=object(), desktop_context=None)
        providers.rag.llm = None
        prepare, calls, violations = self.guarded_prepare([rebuilt])
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", side_effect=prepare):
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(violations, [])
        self.assertEqual(len(calls), 1)
        self.assertIs(providers.rag.llm, rebuilt.llm)

    async def test_refresh_promotion_builds_outside_transaction_and_lock(self):
        row = providers.desktop_models.ProviderModel
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("one", "two", "three")])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("two", "three")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial]), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
        self.assertEqual(saved.status_code, 200, saved.text)
        prepare, calls, violations = self.guarded_prepare([staged])
        with patch.object(providers, "discover", return_value=live), patch.object(providers, "_prepare_client", side_effect=prepare):
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(violations, [])
        self.assertEqual(self.saved.default_chat_model, "lmstudio::two")
        self.assertIs(providers.rag.llm, staged.llm)

    async def test_refresh_fallback_shares_one_deadline_across_candidates(self):
        row = providers.desktop_models.ProviderModel
        names = ("one", "two", "three", "four", "five")
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in names])
        live = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in names[1:]])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", side_effect=[initial]), patch.object(providers, "_prepare_client", return_value=staged):
            saved = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "one"})
        self.assertEqual(saved.status_code, 200, saved.text)

        async def slow_model_failure(_snapshot):
            await asyncio.sleep(0.1)
            raise ValueError("model unavailable")

        with (
            patch.object(providers, "discover", return_value=live),
            patch.object(providers, "_prepare_client", side_effect=slow_model_failure) as prepare,
            patch.object(providers, "_REFRESH_FALLBACK_TIMEOUT_SECONDS", 0.25),
        ):
            result = await self.client.post(ROOT + "/lmstudio/refresh")
        # Four candidates at 0.1s each would take 0.4s; a shared 0.25s deadline must stop the loop early.
        self.assertEqual(result.status_code, 502, result.text)
        self.assertLess(prepare.await_count, 4)
        # Hitting the deadline with untried candidates must not commit a cleared default.
        self.assertEqual(self.saved.default_chat_model, "lmstudio::one")

    async def test_refresh_rejects_error_payload_and_keeps_saved_catalog(self):
        self.payload = {"data": [{"id": "chat", "context_length": 8192}]}
        with patch.object(providers, "_prepare_client", return_value=SimpleNamespace(llm=object(), desktop_context=None)):
            saved = await self.client.put(ROOT, json={"provider": "llama_cpp", "base_url": self.url, "model": "chat"})
            self.assertEqual(saved.status_code, 200, saved.text)
            self.payload = {"error": "warming up"}
            result = await self.client.post(ROOT + "/llama_cpp/refresh")
        self.assertEqual(result.status_code, 502, result.text)
        self.assertEqual(self.saved.default_chat_model, "llama_cpp::chat")
        self.assertIn("llama_cpp::chat", self.saved.allowed_chat_models)

    async def test_rotation_retains_only_live_models_and_limits(self):
        row = providers.desktop_models.ProviderModel
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        initial = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("keep", "remove", "new")])
        live = providers.ProviderModels(models=[row(id="keep", name="keep", context_limit=16384), row(id="new", name="new", context_limit=8192)])
        with patch.object(providers, "discover", return_value=initial), patch.object(providers, "_prepare_client", return_value=staged):
            for model in ("keep", "remove"):
                await self.client.put(ROOT, json={**self.config, "model": model})
        self.saved.openai_compatible_model_limits = {"keep": {"context_limit": 8192}, "remove": {"context_limit": 8192}}
        with patch.object(providers, "discover", return_value=live), patch.object(providers, "_prepare_client", return_value=staged):
            response = await self.client.put(ROOT, json={**self.config, "api_key": "rotated", "model": "new"})
        self.assertEqual(response.status_code, 200, response.text)
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"openai_compatible::keep": 16384, "openai_compatible::new": 8192})
        self.assertNotIn("remove", self.saved.openai_compatible_model_limits)

    async def test_catalog_credential_only_states_are_safe_and_not_available(self):
        self.saved.openai_api_key = SECRET
        self.saved.openai_compatible_api_key = SECRET
        self.saved.openai_compatible_base_url = self.url

        def identity(provider, snapshot):
            if provider == "github_copilot":
                return "signed-in"
            raise ValueError("not signed in")

        with patch.object(providers.desktop_subscription_models, "identity_for_snapshot", side_effect=identity):
            catalog = (await self.client.get(ROOT + "/catalog")).json()
            available = (await providers.desktop_available_models()).model_dump()
        states = {state["provider"]: state for state in catalog["provider_states"]}
        self.assertEqual(set(states), {"openai", "openai_compatible", "github_copilot"})
        self.assertTrue(states["openai"]["has_key"])
        self.assertTrue(states["openai_compatible"]["has_key"])
        self.assertFalse(states["github_copilot"]["has_key"])
        self.assertTrue(all(not state["connected"] and not state["available"] for state in states.values()))
        self.assertNotIn(SECRET, json.dumps(catalog))
        self.assertEqual(available["provider_states"], [])

    async def test_legacy_available_models_preserves_key_state(self):
        selection = providers.ProviderSelection(configured=True, provider="openai", model="chat", has_key=True)
        with patch.object(providers, "read_verified_models", return_value=None), patch.object(providers, "_read_selection", return_value=selection):
            response = await providers.desktop_available_models()
        self.assertTrue(response.provider_states[0].has_key)

    async def test_timed_out_default_rebuild_falls_back_to_saved_model(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=object())
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            first = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        self.assertEqual(first.status_code, 200, first.text)
        providers.rag.llm = None

        async def prepare(snapshot):
            if snapshot["llm_provider"] == "lmstudio":
                await asyncio.sleep(0.2)
            return staged

        with (
            patch.object(providers, "discover", return_value=model),
            patch.object(providers, "_prepare_client", side_effect=prepare),
            patch.object(providers, "_REBUILD_TIMEOUT_SECONDS", 0.05),
        ):
            response = await self.client.put(ROOT, json={**self.config, "model": "chat", "set_default": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::chat")
        self.assertEqual(self.saved.llm_provider, "openai_compatible")
        self.assertIs(providers.rag.llm, staged.llm)
        self.assertIs(providers.rag.desktop_context, staged.desktop_context)

    async def test_missing_runtime_rebuilds_preserved_other_provider(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        rebuilt = SimpleNamespace(llm=object(), desktop_context=object())
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        providers.rag.llm = None
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", side_effect=[staged, rebuilt]) as prepare:
            response = await self.client.put(ROOT, json={**self.config, "model": "chat", "set_default": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved.default_chat_model, "lmstudio::chat")
        self.assertIs(providers.rag.llm, rebuilt.llm)
        self.assertEqual(prepare.await_args_list[-1].args[0]["llm_provider"], "lmstudio")

    async def test_subscription_rotation_intersects_live_catalog(self):
        row = providers.desktop_models.ProviderModel
        models = providers.ProviderModels(models=[row(id=name, name=name, context_limit=8192) for name in ("keep", "remove", "new")])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        self.saved.github_copilot_access_token = "first"

        def identity(provider, settings):
            return hashlib.sha256(settings["github_copilot_access_token"].encode()).hexdigest()

        async def discover(provider, settings):
            return SimpleNamespace(identity=identity(provider, settings), models=models)

        with (
            patch.object(providers.desktop_subscription_models, "identity_for_snapshot", side_effect=identity),
            patch.object(providers.desktop_subscription_models, "discover", side_effect=discover),
            patch.object(providers, "_prepare_client", return_value=staged),
        ):
            for model in ("keep", "remove"):
                response = await self.client.put(ROOT, json={"provider": "github_copilot", "model": model})
                self.assertEqual(response.status_code, 200, response.text)
            self.saved.github_copilot_access_token = "second"
            models = providers.ProviderModels(models=[row(id="keep", name="keep", context_limit=16384), row(id="new", name="new", context_limit=8192)])
            response = await self.client.put(ROOT, json={"provider": "github_copilot", "model": "new"})
        self.assertEqual(response.status_code, 200, response.text)
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"github_copilot::keep": 16384, "github_copilot::new": 8192})

    async def test_save_persists_verified_context_in_same_transaction(self):
        from ragtime import desktop_provider_catalog

        db = CatalogDatabase(self.saved)
        launch = SimpleNamespace(encryption_key="synthetic-profile-key")
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with (
            patch.object(providers, "get_db", return_value=db),
            patch.object(providers, "_SettingsTransaction", CatalogSettings),
            patch.object(desktop_provider_catalog, "desktop_launch", return_value=launch),
            patch.object(providers, "discover", return_value=model),
            patch.object(providers, "_prepare_client", return_value=staged),
        ):
            result = await self.client.put(ROOT, json={**self.config, "model": "chat"})
            self.assertEqual(result.status_code, 200, result.text)
            assert db.catalog is not None
            self.assertEqual(db.catalog["providers"]["openai_compatible"]["models"], {"openai_compatible::chat": 8192})
            self.assertEqual(self.saved.default_chat_model, "openai_compatible::chat")
            assert providers.rag._app_settings is not None
            self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"openai_compatible::chat": 8192})
            self.assertNotIn(SECRET, json.dumps(db.catalog))

    async def test_switch_keeps_scoped_models_and_hydration_invalidates_changed_key(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            first = await self.client.put(ROOT, json={**self.config, "model": "chat"})
            second = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"openai_compatible::chat": 8192, "lmstudio::chat": 8192})
        self.assertEqual(self.saved.allowed_chat_models, ["openai_compatible::chat", "lmstudio::chat"])
        async with self.db.tx() as tx:
            self.assertEqual(await providers.read_verified_models(tx, self.saved), {"openai_compatible::chat": 8192, "lmstudio::chat": 8192})
            self.saved.openai_compatible_api_key = "different-key"
            self.assertEqual(await providers.read_verified_models(tx, self.saved), {"lmstudio::chat": 8192})
            self.saved.llm_lmstudio_base_url = self.url + "/changed"
            self.assertEqual(await providers.read_verified_models(tx, self.saved), {})

    async def test_all_non_subscription_providers_save_verified_context(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        cases = (
            {"provider": "openai", "api_key": SECRET},
            {"provider": "anthropic", "api_key": SECRET},
            {"provider": "openrouter", "api_key": SECRET},
            {"provider": "ollama", "base_url": self.url},
            {"provider": "llama_cpp", "base_url": self.url},
            {"provider": "lmstudio", "base_url": self.url, "api_key": SECRET},
            {"provider": "omlx", "base_url": self.url, "api_key": SECRET},
            self.config,
        )
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            for config in cases:
                response = await self.client.put(ROOT, json={**config, "model": "chat"})
                self.assertEqual(response.status_code, 200, response.text)
        assert self.db.catalog is not None
        assert providers.rag._app_settings is not None
        self.assertEqual(len(self.db.catalog["providers"]), 8)
        self.assertEqual(len(providers.rag._app_settings["_desktop_verified_models"]), 8)
        self.assertEqual(self.saved.lmstudio_api_key, SECRET)

    async def test_catalog_lists_all_verified_models_and_scoped_default(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        response = await self.client.get(ROOT + "/catalog")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual({(row["provider"], row["id"]) for row in body["models"]}, {("openai_compatible", "chat"), ("lmstudio", "chat")})
        self.assertEqual(body["default_model"], "lmstudio::chat")
        self.assertEqual(set(body["allowed_models"]), {"openai_compatible::chat", "lmstudio::chat"})

    async def test_preferences_switches_exact_default_and_filters_chat_models(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
            bad = await self.client.patch(ROOT + "/preferences", json={"default_model": "chat", "allowed_models": ["chat"]})
            self.assertEqual(bad.status_code, 422)
            bad = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai_compatible::chat",
                    "allowed_models": ["lmstudio::chat"],
                },
            )
            self.assertEqual(bad.status_code, 422)
            result = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai_compatible::chat",
                    "allowed_models": ["openai_compatible::chat"],
                },
            )
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["default_model"], "openai_compatible::chat")
        self.assertEqual(len(result.json()["models"]), 2)
        self.assertEqual(self.saved.llm_provider, "openai_compatible")
        self.assertEqual(self.saved.allowed_chat_models, ["openai_compatible::chat"])
        available = await providers.desktop_available_models()
        self.assertEqual([(row.provider, row.id) for row in available.models], [("openai_compatible", "chat")])

    async def test_preferences_default_only_preserves_server_allowed_models(self):
        initial = providers.ProviderModels(
            models=[
                providers.desktop_models.ProviderModel(id="one", name="One", context_limit=8192),
                providers.desktop_models.ProviderModel(id="two", name="Two", context_limit=8192),
                providers.desktop_models.ProviderModel(id="new", name="New", context_limit=8192),
            ]
        )
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=initial), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={"provider": "openai", "api_key": SECRET, "model": "one"})
            hidden = await self.client.patch(
                ROOT + "/preferences",
                json={"default_model": "openai::one", "allowed_models": ["openai::one", "openai::new"]},
            )
            self.assertEqual(hidden.status_code, 200, hidden.text)
            # Switching default without allowed_models preserves newly auto-shown "new" and keeps "two" hidden.
            result = await self.client.patch(ROOT + "/preferences", json={"default_model": "openai::two"})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(self.saved.default_chat_model, "openai::two")
            self.assertEqual(self.saved.allowed_chat_models, ["openai::one", "openai::new", "openai::two"])
            self.assertEqual(result.json()["default_model"], "openai::two")
            self.assertEqual(result.json()["allowed_models"], ["openai::one", "openai::new", "openai::two"])
            bad = await self.client.patch(ROOT + "/preferences", json={"default_model": "openai::missing"})
            self.assertEqual(bad.status_code, 422)

    async def test_preferences_known_models_preserves_unseen_server_allowed_models(self):
        initial = providers.ProviderModels(
            models=[
                providers.desktop_models.ProviderModel(id="one", name="One", context_limit=8192),
                providers.desktop_models.ProviderModel(id="two", name="Two", context_limit=8192),
                providers.desktop_models.ProviderModel(id="hidden", name="Hidden", context_limit=8192),
                providers.desktop_models.ProviderModel(id="new", name="New", context_limit=8192),
            ]
        )
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=initial), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={"provider": "openai", "api_key": SECRET, "model": "one"})
            setup = await self.client.patch(
                ROOT + "/preferences",
                json={"default_model": "openai::one", "allowed_models": ["openai::one", "openai::two", "openai::new"]},
            )
            self.assertEqual(setup.status_code, 200, setup.text)
            # Client only knew about one, two, and hidden; "new" was added by a late refresh and must stay allowed.
            result = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai::one",
                    "allowed_models": ["openai::one"],
                    "known_models": ["openai::one", "openai::two", "openai::hidden"],
                },
            )
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.saved.allowed_chat_models, ["openai::one", "openai::new"])
        self.assertEqual(result.json()["allowed_models"], ["openai::one", "openai::new"])

    async def test_stale_key_prevents_preferences_and_catalog_exposure(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
            self.saved.openai_compatible_api_key = "changed"
            response = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai_compatible::chat",
                    "allowed_models": ["openai_compatible::chat"],
                },
            )
        self.assertEqual(response.status_code, 422)
        self.assertEqual((await self.client.get(ROOT + "/catalog")).json()["models"], [])
        self.assertEqual((await providers.desktop_available_models()).models, [])

    async def test_disabled_selection_retains_restore_destination(self):
        vars(self.saved).update(
            llm_provider="openai_compatible",
            llm_model="chat",
            openai_compatible_base_url=self.url + "/v1",
            default_chat_model=None,
            allowed_chat_models=[],
        )
        result = (await self.client.get(ROOT)).json()
        self.assertFalse(result["configured"])
        self.assertEqual((result["provider"], result["model"], result["base_url"]), ("openai_compatible", "chat", self.url + "/v1"))

    async def test_preferences_failed_build_does_not_publish_or_save(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
        before = providers.rag._app_settings
        with patch.object(providers, "_prepare_client", side_effect=ValueError("secret")):
            result = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai_compatible::chat",
                    "allowed_models": ["openai_compatible::chat"],
                },
            )
        self.assertEqual(result.status_code, 502)
        self.assertNotIn("secret", result.text)
        self.assertIs(providers.rag._app_settings, before)
        self.assertEqual(self.saved.default_chat_model, "openai_compatible::chat")

    async def test_preferences_failed_write_keeps_old_client_and_settings(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        before = providers.rag._app_settings
        with (
            patch.object(CatalogSettings, "update_settings", side_effect=RuntimeError("synthetic")),
            patch.object(providers, "_prepare_client", return_value=staged),
        ):
            result = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai_compatible::chat",
                    "allowed_models": ["openai_compatible::chat"],
                },
            )
        self.assertEqual(result.status_code, 502)
        self.assertEqual(self.saved.llm_provider, "lmstudio")
        self.assertIs(providers.rag._app_settings, before)

    async def test_preferences_cancellation_during_commit_drains_before_publication(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            await self.client.put(ROOT, json={**self.config, "model": "chat"})
            await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        entered, resume = asyncio.Event(), asyncio.Event()

        async def paused(updates):
            entered.set()
            await resume.wait()
            return staged

        with patch.object(providers, "_prepare_client", side_effect=paused):
            task = asyncio.create_task(
                self.client.patch(
                    ROOT + "/preferences",
                    json={
                        "default_model": "openai_compatible::chat",
                        "allowed_models": ["openai_compatible::chat"],
                    },
                )
            )
            await entered.wait()
            task.cancel()
            self.assertEqual(self.saved.llm_provider, "lmstudio")
            resume.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.saved.llm_provider, "openai_compatible")
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["llm_provider"], "openai_compatible")

    async def test_openai_save_does_not_replace_compatible_limit_for_same_id(self):
        self.saved.openai_compatible_model_limits = {"chat": {"context_limit": 4096}}
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            response = await self.client.put(ROOT, json={"provider": "openai", "api_key": SECRET, "model": "chat"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved.openai_compatible_model_limits, {"chat": {"context_limit": 4096}})
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"]["openai::chat"], 8192)

    async def test_changed_endpoint_discards_old_models_and_limits(self):
        models = providers.ProviderModels(
            models=[providers.desktop_models.ProviderModel(id="chat", name="Chat")],
            needs_context_size=True,
        )
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=models), patch.object(providers, "_prepare_client", return_value=staged):
            first = await self.client.put(ROOT, json={**self.config, "model": "chat", "context_limit": 4096})
            second = await self.client.put(ROOT, json={**self.config, "base_url": self.url + "/other/v1", "model": "chat", "context_limit": 8192})
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual(self.saved.openai_compatible_model_limits, {"chat": {"context_limit": 8192}})
        assert providers.rag._app_settings is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"openai_compatible::chat": 8192})

    async def test_failed_catalog_write_preserves_settings_and_runtime(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        previous = providers.rag._app_settings
        with (
            patch.object(providers, "discover", return_value=model),
            patch.object(providers, "_prepare_client", return_value=staged),
            patch.object(providers.desktop_provider_catalog, "save", side_effect=RuntimeError("synthetic")),
        ):
            result = await self.client.put(ROOT, json={**self.config, "model": "chat"})
        self.assertEqual(result.status_code, 502)
        self.assertEqual(self.saved.llm_model, "")
        self.assertIsNone(self.db.catalog)
        self.assertIs(providers.rag._app_settings, previous)

    async def test_cancel_during_commit_publishes_only_after_commit(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        entered, resume = asyncio.Event(), asyncio.Event()
        save = providers.desktop_provider_catalog.save

        async def paused(tx, entries):
            await save(tx, entries)
            entered.set()
            await resume.wait()

        with (
            patch.object(providers, "discover", return_value=model),
            patch.object(providers, "_prepare_client", return_value=staged),
            patch.object(providers.desktop_provider_catalog, "save", side_effect=paused),
        ):
            task = asyncio.create_task(self.client.put(ROOT, json={**self.config, "model": "chat"}))
            await entered.wait()
            task.cancel()
            self.assertEqual(self.saved.llm_model, "")
            self.assertIsNone(self.db.catalog)
            resume.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.saved.llm_model, "chat")
        assert providers.rag._app_settings is not None
        assert self.db.catalog is not None
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {"openai_compatible::chat": 8192})
        self.assertEqual(self.db.catalog["providers"]["openai_compatible"]["models"], {"openai_compatible::chat": 8192})

    async def test_saving_other_provider_preserves_compatible_model_limits(self):
        self.saved.openai_compatible_model_limits = {"existing": {"context_limit": 4096}}
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            result = await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.saved.openai_compatible_model_limits, {"existing": {"context_limit": 4096}})

    async def test_omlx_key_reuse_is_bound_to_its_endpoint(self):
        self.saved.omlx_api_key = SECRET
        self.saved.llm_omlx_base_url = self.url
        self.saved.llm_provider = "openai"
        with patch.object(providers, "discover", return_value=providers.ProviderModels(models=[])) as discover:
            same = await self.client.post(ROOT + "/test", json={"provider": "omlx", "base_url": self.url + "/"})
            changed = await self.client.post(ROOT + "/test", json={"provider": "omlx", "base_url": self.url + "/other"})
        self.assertEqual((same.status_code, changed.status_code), (200, 200))
        self.assertEqual(discover.await_args_list[0].args[2], SECRET)
        self.assertEqual(discover.await_args_list[1].args[2], "")

    async def test_subscription_credentials_cannot_be_submitted_as_api_keys(self):
        for provider in ("openai_codex", "claude_code", "github_copilot"):
            result = await self.client.post(ROOT + "/test", json={"provider": provider, "api_key": SECRET})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn(SECRET, result.text)

    async def test_subscription_discovery_save_and_rotation(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)

        def identity(provider, settings):
            return hashlib.sha256((provider + ":" + settings.get("test_token", "")).encode()).hexdigest()

        async def discover_subscription(provider, settings):
            return SimpleNamespace(identity=identity(provider, settings), models=model)

        self.saved.test_token = "one"
        self.saved.openai_codex_access_token = "codex-token"
        self.saved.github_copilot_access_token = "copilot-token"
        with (
            patch.object(providers.desktop_subscription_models, "identity_for_snapshot", side_effect=identity),
            patch.object(providers.desktop_subscription_models, "discover", side_effect=discover_subscription),
            patch.object(providers, "discover") as discover,
            patch.object(providers, "_prepare_client", return_value=staged),
        ):
            for provider in ("openai_codex", "claude_code", "github_copilot"):
                tested = await self.client.post(ROOT + "/test", json={"provider": provider})
                self.assertEqual(tested.status_code, 200)
                result = await self.client.put(ROOT, json={"provider": provider, "model": "chat"})
                self.assertEqual(result.status_code, 200, result.text)
                selection = (await self.client.get(ROOT)).json()
                self.assertTrue(selection["configured"])
                self.assertFalse(selection["has_key"])
            self.assertEqual(len((await self.client.get(ROOT + "/catalog")).json()["models"]), 3)
            assert providers.rag._app_settings is not None
            self.assertEqual(providers.rag._app_settings["openai_codex_access_token"], "codex-token")
            self.assertEqual(providers.rag._app_settings["github_copilot_access_token"], "copilot-token")
            self.saved.test_token = "rotated"
            self.assertEqual((await self.client.get(ROOT + "/catalog")).json()["models"], [])
            discover.assert_not_awaited()

    async def test_disconnect_key_and_compatible_clear_and_disable(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged):
            for config, key_field in (
                ({"provider": "openai", "api_key": SECRET, "model": "chat"}, "openai_api_key"),
                ({**self.config, "model": "chat"}, "openai_compatible_api_key"),
            ):
                self.assertEqual((await self.client.put(ROOT, json=config)).status_code, 200)
                result = await self.client.delete(ROOT + "/" + config["provider"])
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(getattr(self.saved, key_field), "")
                self.assertIsNone(self.saved.default_chat_model)
                self.assertEqual(self.saved.allowed_chat_models, [])
                self.assertEqual(result.json()["models"], [])
            self.assertEqual(self.saved.openai_compatible_model_limits, {})
        self.assertEqual((await self.client.delete(ROOT + "/unknown")).status_code, 404)

    async def test_disconnect_promotes_or_disables_on_staging_failure(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged) as prepare:
            for fail in (False, True):
                await self.client.put(ROOT, json={**self.config, "model": "chat"})
                await self.client.put(ROOT, json={"provider": "lmstudio", "base_url": self.url, "model": "chat"})
                if fail:
                    prepare.side_effect = RuntimeError("synthetic")
                result = await self.client.delete(ROOT + "/lmstudio")
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(self.saved.default_chat_model, None if fail else "openai_compatible::chat")
                if fail:
                    self.assertIsNone(providers.rag.llm)
                    self.assertEqual(self.saved.allowed_chat_models, ["openai_compatible::chat"])
                prepare.side_effect = None

    async def test_disconnect_tries_next_model_and_publishes_identities(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged) as prepare:
            for config in (
                {**self.config, "model": "chat"},
                {"provider": "lmstudio", "base_url": self.url, "model": "chat"},
                {"provider": "openai", "api_key": SECRET, "model": "chat"},
            ):
                response = await self.client.put(ROOT, json=config)
                self.assertEqual(response.status_code, 200, response.text)
            assert providers.rag._app_settings is not None
            self.assertEqual(set(providers.rag._app_settings["_desktop_verified_identities"]), {"openai_compatible", "lmstudio", "openai"})
            preferences = await self.client.patch(
                ROOT + "/preferences",
                json={
                    "default_model": "openai::chat",
                    "allowed_models": ["openai_compatible::chat", "lmstudio::chat", "openai::chat"],
                },
            )
            self.assertEqual(preferences.status_code, 200, preferences.text)
            self.assertEqual(set(providers.rag._app_settings["_desktop_verified_identities"]), {"openai_compatible", "lmstudio", "openai"})

            async def prepare_next(snapshot):
                if snapshot["llm_provider"] == "openai_compatible":
                    raise RuntimeError("unavailable")
                return staged

            prepare.side_effect = prepare_next
            result = await self.client.delete(ROOT + "/openai")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.saved.default_chat_model, "lmstudio::chat")
        self.assertEqual(self.saved.allowed_chat_models, ["openai_compatible::chat", "lmstudio::chat"])
        assert providers.rag._app_settings is not None
        self.assertEqual(set(providers.rag._app_settings["_desktop_verified_identities"]), {"openai_compatible", "lmstudio"})

    async def test_claude_disconnect_deletes_only_after_commit_and_publishes_on_failure(self):
        removed = []
        assert isinstance(self.client._transport, httpx.ASGITransport)
        app = self.client._transport.app

        @asynccontextmanager
        async def hold():
            yield

        def remove():
            removed.append(True)
            raise OSError("synthetic")

        app.state.claude_code_auth = SimpleNamespace(hold_for_disconnect=hold, remove_credentials=remove)
        providers.rag._app_settings = {"llm_provider": "claude_code", "_desktop_verified_models": {"claude_code::chat": 8192}}
        providers.rag.llm = object()
        self.update.side_effect = RuntimeError("database failure")
        failed = await self.client.delete(ROOT + "/claude_code")
        self.assertEqual(failed.status_code, 502)
        self.assertEqual(removed, [])
        self.update.side_effect = self.persist
        result = await self.client.delete(ROOT + "/claude_code")
        self.assertEqual(result.status_code, 500)
        self.assertEqual(result.json()["detail"]["code"], "disconnect_partial")
        self.assertEqual(removed, [True])
        self.assertIsNone(providers.rag.llm)
        self.assertEqual(providers.rag._app_settings["_desktop_verified_models"], {})

    async def test_new_compatible_endpoint_does_not_stage_old_limits(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        providers.rag._app_settings = {
            "openai_compatible_base_url": self.url + "/old",
            "openai_compatible_api_key": SECRET,
            "openai_compatible_model_limits": {"chat": {"context_limit": 8192, "max_output_tokens": 123}},
        }
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with patch.object(providers, "discover", return_value=model), patch.object(providers, "_prepare_client", return_value=staged) as prepare:
            result = await self.client.put(ROOT, json={**self.config, "model": "chat"})
        self.assertEqual(result.status_code, 200, result.text)
        assert prepare.await_args is not None
        self.assertEqual(prepare.await_args.args[0]["openai_compatible_model_limits"], {})
        self.assertEqual(self.saved.openai_compatible_model_limits, {})

    async def test_disconnect_coordinates_subscription_auth(self):
        calls = []

        @asynccontextmanager
        async def hold(provider):
            calls.append(provider)
            yield

        @asynccontextmanager
        async def hold_claude():
            calls.append("claude_code")
            yield

        assert isinstance(self.client._transport, httpx.ASGITransport)
        app = self.client._transport.app
        app.state.desktop_device_auth = SimpleNamespace(hold_for_disconnect=hold)
        app.state.claude_code_auth = SimpleNamespace(hold_for_disconnect=hold_claude)
        for provider in ("github_copilot", "openai_codex", "claude_code"):
            result = await self.client.delete(ROOT + "/" + provider)
            self.assertEqual(result.status_code, 200, result.text)
            for field, value in providers.desktop_device_auth._CLEAR_FIELDS.get(provider, {}).items():
                self.assertEqual(getattr(self.saved, field), value)
        self.assertEqual(calls, ["github_copilot", "openai_codex", "claude_code"])

    async def test_subscription_save_rejects_identity_rotated_during_discovery(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        self.saved.test_token = "initial"

        def identity(provider, settings):
            return hashlib.sha256(settings["test_token"].encode()).hexdigest()

        async def discover_subscription(provider, settings):
            checked = identity(provider, settings)
            self.saved.test_token += "x"
            return SimpleNamespace(identity=checked, models=model)

        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with (
            patch.object(providers.desktop_subscription_models, "identity_for_snapshot", side_effect=identity),
            patch.object(providers.desktop_subscription_models, "discover", side_effect=discover_subscription) as discovery,
            patch.object(providers, "_prepare_client", return_value=staged),
        ):
            result = await self.client.put(ROOT, json={"provider": "openai_codex", "model": "chat"})
        self.assertEqual(result.status_code, 409)
        self.assertEqual(discovery.await_count, 1)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")
        self.assertIsNone(self.db.catalog)

    async def test_claude_identity_change_during_discovery_is_settings_changed(self):
        class IdentityChanged(ValueError):
            pass

        with (
            patch.object(providers.desktop_subscription_models, "SubscriptionIdentityChangedError", IdentityChanged, create=True),
            patch.object(providers.desktop_subscription_models, "identity_for_snapshot", return_value="initial"),
            patch.object(providers.desktop_subscription_models, "discover", side_effect=IdentityChanged()) as discovery,
        ):
            result = await self.client.put(ROOT, json={"provider": "claude_code", "model": "chat"})
        self.assertEqual(result.status_code, 409)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")
        self.assertEqual(discovery.await_count, 1)

    async def test_claude_identity_change_before_staging_is_settings_changed(self):
        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        with (
            patch.object(providers.desktop_subscription_models, "identity_for_snapshot", side_effect=["initial", "rotated"]),
            patch.object(providers.desktop_subscription_models, "discover", return_value=SimpleNamespace(identity="initial", models=model)) as discovery,
            patch.object(providers, "_prepare_client") as prepare,
        ):
            result = await self.client.put(ROOT, json={"provider": "claude_code", "model": "chat"})
        self.assertEqual(result.status_code, 409)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")
        self.assertEqual(discovery.await_count, 1)
        prepare.assert_not_awaited()

    def _claude_profile_double(self):
        """A rotatable Claude profile: state["token"] None models a missing, expired, or unusable login."""
        state: dict[str, Any] = {"token": "account-a"}

        def connection():
            if state["token"] is None:
                raise ValueError("Claude profile credential is unavailable or expired")
            return state["token"], SimpleNamespace(command="/approved/claude", identity="approved")

        connection_patch = patch.object(providers.desktop_subscription_models, "_claude_connection", side_effect=connection)
        identity_patch = patch.object(
            providers.desktop_subscription_models,
            "_claude_identity",
            side_effect=lambda token, executable: "identity:" + token,
        )
        return state, connection_patch, identity_patch

    async def test_claude_fetch_failure_after_rotation_is_settings_changed(self):
        state, connection_patch, identity_patch = self._claude_profile_double()
        calls = []

        async def failing_fetch(token):
            calls.append(token)
            state["token"] = "account-b"
            raise RuntimeError("upstream rejected the request")

        with (
            connection_patch,
            identity_patch,
            patch.object(providers.desktop_subscription_models, "_claude_fetch", failing_fetch),
            patch.object(providers, "_prepare_client") as prepare,
        ):
            result = await self.client.put(ROOT, json={"provider": "claude_code", "model": "chat"})
        self.assertEqual(result.status_code, 409)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")
        self.assertEqual(calls, ["account-a"])
        prepare.assert_not_called()

    async def test_claude_successful_fetch_with_unusable_rotation_is_settings_changed(self):
        state, connection_patch, identity_patch = self._claude_profile_double()
        calls = []
        model = providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)

        async def fetch_then_rotate(token):
            calls.append(token)
            state["token"] = None
            return [model]

        with (
            connection_patch,
            identity_patch,
            patch.object(providers.desktop_subscription_models, "_claude_fetch", fetch_then_rotate),
            patch.object(providers, "_prepare_client") as prepare,
        ):
            result = await self.client.put(ROOT, json={"provider": "claude_code", "model": "chat"})
        self.assertEqual(result.status_code, 409)
        self.assertEqual(result.json()["detail"]["code"], "settings_changed")
        self.assertEqual(calls, ["account-a"])
        prepare.assert_not_called()

    async def test_claude_fetch_failure_with_unchanged_credential_stays_provider_error(self):
        _, connection_patch, identity_patch = self._claude_profile_double()
        calls = []

        async def failing_fetch(token):
            calls.append(token)
            raise RuntimeError("upstream rejected the request")

        with (
            connection_patch,
            identity_patch,
            patch.object(providers.desktop_subscription_models, "_claude_fetch", failing_fetch),
        ):
            result = await self.client.put(ROOT, json={"provider": "claude_code", "model": "chat"})
        self.assertEqual(result.status_code, 502)
        self.assertEqual(result.json()["detail"]["code"], "provider_error")
        self.assertEqual(calls, ["account-a"])

    async def test_disconnect_does_not_update_history(self):
        queries = []
        execute = CatalogTransaction.execute_raw

        async def capture(tx, query, *args):
            queries.append(query.lower())
            return await execute(tx, query, *args)

        model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="chat", name="Chat", context_limit=8192)])
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        with (
            patch.object(providers, "discover", return_value=model),
            patch.object(providers, "_prepare_client", return_value=staged),
            patch.object(CatalogTransaction, "execute_raw", capture),
        ):
            await self.client.put(ROOT, json={"provider": "openai", "api_key": SECRET, "model": "chat"})
            queries.clear()
            self.assertEqual((await self.client.delete(ROOT + "/openai")).status_code, 200)
        self.assertFalse(any("conversations" in query or "users" in query for query in queries))

    async def test_ollama_lists_tags_and_prepares_client_before_save(self):
        self.payload = {"models": [{"name": "local:1"}]}
        config = {"provider": "ollama", "base_url": self.url, "model": "local:1"}
        result = await self.client.put(ROOT, json={**config, "context_limit": 4096})
        self.assertEqual(result.json(), {"configured": True, **config, "context_limit": None, "needs": None, "has_key": False})
        self.assertEqual(self.saved.llm_ollama_base_url, self.url)
        self.assertEqual(self.saved.openai_compatible_api_key, "old")
        self.assertEqual(self.saved.allowed_chat_models, ["ollama::local:1"])
        self.assertEqual(len(self.requests), 2)
        self.assertIn(b"GET /api/tags ", self.requests[0])
        self.assertIn(b"POST /api/show ", self.requests[1])
        self.assertNotIn(b"Authorization", b"".join(self.requests))

    async def test_rejects_unknown_inputs_and_unsafe_endpoints_without_echo(self):
        for change in (
            {"provider": "openai"},
            {"model": "chat"},
            {"other": SECRET},
            {"api_key": [SECRET]},
            {"api_key": "enc::" + SECRET},
            {"provider": "ollama", "base_url": self.url},
            {"provider": "ollama", "api_key": "", "base_url": "https://example.invalid"},
            {"base_url": "http://example.invalid/v1"},
            {"base_url": self.url},
            {"base_url": f"https://user:{SECRET}@example.invalid/v1"},
            {"base_url": f"{self.url}/v1?key={SECRET}"},
        ):
            with self.subTest(change=change):
                result = await self.client.post(ROOT + "/test", json={**self.config, **change})
                self.assertEqual(result.status_code, 422)
                self.assertEqual(result.json()["detail"]["code"], "invalid_settings")
                self.assertNotIn(SECRET, result.text)
        self.assertFalse(self.requests)
        self.update.assert_not_awaited()

    async def test_omitted_key_never_reuses_another_providers_credentials(self):
        result = await self.client.put(ROOT, json={"provider": "openai_compatible", "base_url": self.url + "/v1", "model": "chat", "context_limit": 1024})
        self.assertEqual(result.status_code, 200)
        self.assertNotIn(b"Authorization", self.requests[0])
        self.assertEqual(self.saved.openai_compatible_api_key, "")

    async def test_saving_compatible_provider_preserves_other_provider_credentials(self):
        self.saved.openai_api_key = "synthetic-openai-key"
        self.saved.anthropic_api_key = "synthetic-anthropic-key"
        result = await self.client.put(ROOT, json={**self.config, "model": "chat", "context_limit": 1024})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.saved.openai_api_key, "synthetic-openai-key")
        self.assertEqual(self.saved.anthropic_api_key, "synthetic-anthropic-key")
        self.assertNotIn(SECRET, result.text)

    async def test_saved_key_bound_to_exact_origin_and_path_on_test_and_save(self) -> None:
        recorded: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            recorded.append(request)
            return httpx.Response(200, json=self.payload)

        self.saved.llm_provider = "openai_compatible"
        with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", side_effect=record):
            for url, sent in (
                ("https://STORE.example:8443/chat/v1", True),
                ("https://store.example:8444/chat/v1", False),
                ("https://store.example:8443/Chat/v1", False),
                ("https://store.example:8443/other/v1", False),
                ("https://store.example.invalid:8443/chat/v1", False),
                ("https://notstore.example:8443/chat/v1", False),
                ("http://127.0.0.1:8443/chat/v1", False),
            ):
                self.saved.openai_compatible_api_key = SECRET
                self.saved.openai_compatible_base_url = "https://127.0.0.1:8443/chat/v1" if url.startswith("http:") else "https://store.example:8443/chat/v1/"
                config = {"provider": "openai_compatible", "base_url": url}
                tested = await self.client.post(ROOT + "/test", json=config)
                saved = await self.client.put(ROOT, json={**config, "model": "chat", "context_limit": 4000})
                self.assertEqual((tested.status_code, saved.status_code), (200, 200))
                self.assertEqual(len(recorded), 2)
                for request in recorded:
                    self.assertEqual(request.url, httpx.URL(url + "/models"))
                    self.assertEqual(request.headers.get("authorization"), f"Bearer {SECRET}" if sent else None)
                self.assertNotIn(SECRET, saved.text)
                self.assertEqual(self.saved.openai_compatible_api_key, SECRET if sent else "")
                recorded.clear()
            self.saved.openai_compatible_api_key = SECRET
            await self.client.post(ROOT + "/test", json={**config, "api_key": ""})
            self.assertNotIn("authorization", recorded[0].headers)
            await self.client.put(ROOT, json={**config, "api_key": "", "model": "chat", "context_limit": 4000})
            self.assertNotIn("authorization", recorded[1].headers)
            self.assertFalse(self.saved.openai_compatible_api_key)

    async def test_save_error_categories_hide_cause(self) -> None:
        for error, status, code in ((ValueError("Encryption failed"), 503, "key_store"), (RuntimeError(SECRET), 502, "provider_error")):
            self.update.side_effect = error
            response = await self.client.put(ROOT, json={**self.config, "model": "chat", "context_limit": 4096})
            self.assertEqual(response.status_code, status)
            self.assertEqual(response.json()["detail"]["code"], code)
            self.assertNotIn(SECRET, response.text)

    async def test_refuses_only_exact_openai_host_before_discovery(self) -> None:
        with patch("ragtime.core.openai_compatible.list_models", return_value=[]) as discover:
            for host in ("api.openai.com", "API.OpenAI.com.:443", "api.openai.com:1234", "api.openai.com."):
                result = await self.client.post(ROOT + "/test", json={**self.config, "base_url": f"https://{host}/v1"})
                self.assertEqual(result.status_code, 422)
                self.assertEqual(result.json()["detail"]["code"], "choose_openai")
            discover.assert_not_awaited()
            for host in ("notapi.openai.com", "api.openai.com.invalid", "proxy.api.openai.com"):
                result = await self.client.post(ROOT + "/test", json={**self.config, "base_url": f"https://{host}/v1"})
                self.assertEqual(result.status_code, 200)

    async def test_size_must_be_bounded_integer(self) -> None:
        for size in (1023, 10000001, 3000.5, "4096", True):
            result = await self.client.put(ROOT, json={**self.config, "model": "chat", "context_limit": size})
            self.assertEqual(result.status_code, 422)
            self.assertEqual(result.json()["detail"]["code"], "invalid_settings")
        self.assertFalse(self.requests)

    async def test_provider_errors_and_redirects_are_not_forwarded(self):
        cases = ((401, "", "credentials"), (307, "", "provider_error"), (429, "insufficient_quota", "quota"), (429, "", "rate_limited"), (402, "", "quota"))
        for self.status, upstream, expected in cases:
            self.payload = {"error": {"message": SECRET, "code": upstream}}
            result = await self.client.put(ROOT, json={**self.config, "model": "chat"})
            self.assertEqual(result.status_code, 502)
            self.assertEqual(result.json()["detail"]["code"], expected)
            self.assertNotIn(SECRET, result.text)
        self.assertEqual(len(self.requests), len(cases))
        self.update.assert_not_awaited()

    async def test_catalog_and_available_models_resolve_friendly_names_without_network(self):
        from ragtime.core import model_limits

        codex_model = providers.ProviderModels(models=[providers.desktop_models.ProviderModel(id="gpt-6.2-sol", name="GPT 6.2 Sol", context_limit=272000)])
        claude_model = providers.ProviderModels(
            models=[providers.desktop_models.ProviderModel(id="claude-opus-4-6", name="Claude Opus 4 6", context_limit=200000)]
        )
        ollama_model = providers.ProviderModels(
            models=[providers.desktop_models.ProviderModel(id="llama3.2:latest", name="Llama3.2 Latest", context_limit=128000)]
        )
        staged = SimpleNamespace(llm=object(), desktop_context=None)
        self.saved.openai_codex_access_token = "codex-token"
        self.saved.openai_codex_account_id = "acct_1"
        model_limits.invalidate_cache()
        try:
            with (
                patch.object(providers.desktop_subscription_models, "identity_for_snapshot", return_value="a" * 64),
                patch.object(
                    providers.desktop_subscription_models,
                    "discover",
                    side_effect=[
                        SimpleNamespace(identity="a" * 64, models=codex_model),
                        SimpleNamespace(identity="a" * 64, models=claude_model),
                    ],
                ),
                patch.object(providers, "discover", return_value=ollama_model),
                patch.object(providers, "_prepare_client", return_value=staged),
                patch("ragtime.core.model_limits._fetch_models_dev_data", side_effect=AssertionError("unexpected models.dev fetch")),
            ):
                self.assertEqual((await self.client.put(ROOT, json={"provider": "openai_codex", "model": "gpt-6.2-sol"})).status_code, 200)
                self.assertEqual((await self.client.put(ROOT, json={"provider": "claude_code", "model": "claude-opus-4-6"})).status_code, 200)
                self.assertEqual((await self.client.put(ROOT, json={"provider": "ollama", "base_url": self.url, "model": "llama3.2:latest"})).status_code, 200)
                catalog = (await self.client.get(ROOT + "/catalog")).json()
                available = await providers.desktop_available_models()
            by_key = {(row["provider"], row["id"]): row for row in catalog["models"]}
            self.assertEqual(by_key[("openai_codex", "gpt-6.2-sol")]["name"], "GPT 6.2 Sol")
            self.assertEqual(by_key[("openai_codex", "gpt-6.2-sol")]["display_name"], "6.2 Sol")
            self.assertEqual(by_key[("openai_codex", "gpt-6.2-sol")]["selector_label"], "OpenAI Codex GPT 6.2 Sol")
            self.assertEqual(by_key[("openai_codex", "gpt-6.2-sol")]["model_provider_label"], "OpenAI Codex")
            self.assertEqual(by_key[("openai_codex", "gpt-6.2-sol")]["host_provider_label"], "OpenAI Codex")
            self.assertEqual(by_key[("claude_code", "claude-opus-4-6")]["name"], "Claude Opus 4 6")
            self.assertEqual(by_key[("claude_code", "claude-opus-4-6")]["selector_label"], "Claude Code Claude Opus 4 6")
            self.assertEqual(by_key[("ollama", "llama3.2:latest")]["name"], "Llama3.2 Latest")
            self.assertEqual(by_key[("ollama", "llama3.2:latest")]["selector_label"], "Llama3.2 Latest")
            self.assertEqual(len(available.models), 3)
            self.assertTrue(all(row.selector_label for row in available.models))
        finally:
            model_limits.invalidate_cache()

    async def test_catalog_marks_latest_without_reordering_default(self):
        from ragtime.core import model_limits

        older = "claude-opus-4-5"
        newer = "claude-opus-4-6"
        self.saved.allowed_chat_models = [f"anthropic::{older}", f"anthropic::{newer}"]
        self.saved.default_chat_model = f"anthropic::{older}"
        verified = {f"anthropic::{newer}": 200000, f"anthropic::{older}": 200000}
        with (
            patch.object(providers, "read_verified_models", return_value=verified),
            patch.dict(model_limits._model_freshness_cache, {older: 20251101, newer: 20260201}, clear=True),
        ):
            response = await self.client.get(ROOT + "/catalog")
            self.assertEqual(response.status_code, 200)
            catalog = response.json()
            available = await providers.desktop_available_models()

        for models in (catalog["models"], [row.model_dump() for row in available.models]):
            by_id = {row["id"]: row for row in models}
            self.assertLess(by_id[older]["freshness_rank"], by_id[newer]["freshness_rank"])
            self.assertFalse(by_id[older]["is_latest"])
            self.assertTrue(by_id[newer]["is_latest"])
        self.assertEqual(available.models[0].id, older)

    async def test_available_models_single_selection_fallback_marks_latest(self):
        from ragtime.core import model_limits

        model_id = "claude-opus-4-6"
        selection = providers.ProviderSelection(
            configured=True,
            provider="anthropic",
            model=model_id,
            context_limit=200000,
        )
        with (
            patch.object(providers, "read_verified_models", return_value=None),
            patch.object(providers, "_read_selection", return_value=selection),
            patch.dict(model_limits._model_freshness_cache, {model_id: 20260201}, clear=True),
        ):
            available = await providers.desktop_available_models()

        self.assertEqual(len(available.models), 1)
        self.assertEqual(available.models[0].id, model_id)
        self.assertTrue(available.models[0].is_latest)
