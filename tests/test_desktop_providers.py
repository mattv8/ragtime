import asyncio
import json
import unittest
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

    async def test_save_retests_exact_model_and_reads_only_saved_selection(self):
        self.assertFalse((await self.client.get(ROOT)).json()["configured"])
        self.assertEqual((await providers.desktop_available_models()).models, [])
        tested = await self.client.post(ROOT + "/test", json=self.config)
        self.assertEqual(tested.json(), {"models": [{"id": "chat", "name": "Chat", "context_limit": None}], "needs_context_size": True})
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

    async def test_ollama_lists_tags_and_prepares_client_before_save(self):
        self.payload = {"models": [{"name": "local:1"}]}
        config = {"provider": "ollama", "base_url": self.url, "model": "local:1"}
        result = await self.client.put(ROOT, json=config)
        self.assertEqual(result.json(), {"configured": True, **config, "context_limit": None, "needs": None, "has_key": False})
        self.assertEqual(self.saved.llm_ollama_base_url, self.url)
        self.assertEqual(self.saved.openai_compatible_api_key, "")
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
