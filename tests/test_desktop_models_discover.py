"""Synthetic checks for desktop discovery of the provider families added beyond the original four."""

import unittest
from collections.abc import Mapping
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ragtime import desktop_models
from ragtime.core import openai_compatible
from ragtime.indexer import routes

SECRET = "synthetic-discovery-secret"


def _response(*, success: bool = True, models: list | None = None) -> routes.LLMModelsResponse:
    return routes.LLMModelsResponse(success=success, message="synthetic", models=models or [])


class DiscoverNewFamilyTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_family_uses_supplied_arguments_and_maps_models(self) -> None:
        settings = SimpleNamespace(openrouter_api_key="")
        response = _response(
            models=[
                routes.LLMModel(id="vendor/alpha", name="Alpha", context_limit=32000, max_output_tokens=4096),
                routes.LLMModel(id="vendor/beta", name="", context_limit=None),
            ]
        )
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=response)) as fetch:
            result = await desktop_models.discover("openrouter", "https://router.example.test/v1", SECRET, settings=settings)

        fetch.assert_awaited_once_with(
            "openrouter",
            settings=settings,
            api_key=SECRET,
            base_url="https://router.example.test/v1",
            force_refresh=True,
        )
        self.assertEqual(
            result.models,
            [
                desktop_models.ProviderModel(id="vendor/alpha", name="Vendor Alpha", raw_name="Alpha", context_limit=32000, max_output_tokens=4096),
                desktop_models.ProviderModel(id="vendor/beta", name="Vendor Beta", raw_name="vendor/beta"),
            ],
        )
        self.assertTrue(result.needs_context_size)
        self.assertNotIn(SECRET, result.model_dump_json())

    async def test_missing_settings_use_empty_stand_in_and_complete_context_skips_size_prompt(self) -> None:
        response = _response(models=[routes.LLMModel(id="local-model", name="Local", context_limit=8192)])
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=response)) as fetch:
            result = await desktop_models.discover("lmstudio", "https://remote.example.test/v1", "")

        assert fetch.await_args is not None
        passed = fetch.await_args.kwargs["settings"]
        self.assertIsInstance(passed, desktop_models._UnconfiguredSettings)
        self.assertEqual(passed.lmstudio_api_key, "")
        self.assertEqual(getattr(passed, "anything", None), "")
        with self.assertRaises(AttributeError):
            _ = passed.__deepcopy__
        self.assertFalse(result.needs_context_size)
        self.assertEqual(result.models, [desktop_models.ProviderModel(id="local-model", name="Local", raw_name="Local", context_limit=8192)])

    async def test_unsuccessful_response_raises_redacted_error(self) -> None:
        response = _response(success=False)
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=response)):
            with self.assertRaises(openai_compatible.CompatibleProviderError) as caught:
                await desktop_models.discover("omlx", "https://remote.example.test/v1", SECRET)
        self.assertEqual(caught.exception.code, "unavailable")
        self.assertNotIn(SECRET, str(caught.exception))

    async def test_missing_response_raises_redacted_error(self) -> None:
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=None)):
            with self.assertRaises(openai_compatible.CompatibleProviderError):
                await desktop_models.discover("llama_cpp", "https://remote.example.test", SECRET)

    async def test_malformed_rows_are_dropped_or_normalized(self) -> None:
        malformed = [
            SimpleNamespace(id="  ", name="blank id"),
            SimpleNamespace(id=None, name="none id"),
            SimpleNamespace(id="ok", name=None, context_limit=-5, max_output_tokens="12"),
            SimpleNamespace(id=" spaced ", name=" Spaced ", context_limit=True, max_output_tokens=2048),
        ]
        response = _response()
        response.models = malformed  # type: ignore[assignment]
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=response)):
            result = await desktop_models.discover("github_copilot", "", SECRET)

        self.assertEqual(
            result.models,
            [
                desktop_models.ProviderModel(id="ok", name="Ok", raw_name="ok"),
                desktop_models.ProviderModel(id="spaced", name="Spaced", raw_name="Spaced", max_output_tokens=2048),
            ],
        )
        self.assertTrue(result.needs_context_size)

    async def test_helper_exception_propagates_for_redacted_mapping(self) -> None:
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(side_effect=RuntimeError(SECRET))):
            with self.assertRaises(RuntimeError):
                await desktop_models.discover("claude_code", "", SECRET)


class DiscoverOriginalBranchesTests(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_families_accept_empty_lists(self) -> None:
        cases: tuple[tuple[str, dict[str, list[object]]], ...] = (
            ("llama_cpp", {"data": []}),
            ("lmstudio", {"models": []}),
            ("omlx", {"models": []}),
        )
        for provider, payload in cases:
            with self.subTest(provider=provider):
                response = SimpleNamespace(status_code=200, json=lambda: payload, raise_for_status=lambda: None)
                client = AsyncMock()
                client.get.return_value = response
                manager = AsyncMock()
                manager.__aenter__.return_value = client
                with patch.object(desktop_models.httpx, "AsyncClient", return_value=manager):
                    result = await desktop_models.discover(provider, "http://127.0.0.1:1234", "")
                self.assertEqual(result.models, [])
                self.assertFalse(result.needs_context_size)

    async def test_enrichment_preserves_upstream_label(self) -> None:
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"data": [{"id": "custom-xyz", "display_name": "My Custom Label"}]},
        )
        client = AsyncMock()
        client.get.return_value = response
        manager = AsyncMock()
        manager.__aenter__.return_value = client
        with patch.object(desktop_models.httpx, "AsyncClient", return_value=manager):
            rows = await desktop_models._compatible_models("http://127.0.0.1:1234", "", refresh=True)
        enriched = desktop_models.enrich_provider_models("openai_compatible", rows)
        self.assertIn("My Custom Label", enriched[0].name)
        self.assertNotIn("raw_name", enriched[0].model_dump())

    async def test_loopback_families_disable_environment_proxies(self) -> None:
        payloads = {
            "llama_cpp": {"data": [{"id": "local", "context_length": 8192}]},
            "lmstudio": {"models": [{"key": "local", "type": "llm", "max_context_length": 8192}]},
            "omlx": {"models": [{"id": "local", "model_type": "llm", "max_context_window": 8192}]},
        }
        for provider, payload in payloads.items():
            with self.subTest(provider=provider):
                response = SimpleNamespace(status_code=200, json=lambda: payload, raise_for_status=lambda: None)
                client = AsyncMock()
                client.get.return_value = response
                manager = AsyncMock()
                manager.__aenter__.return_value = client
                with (
                    patch.dict("os.environ", {"HTTP_PROXY": "http://proxy.invalid", "HTTPS_PROXY": "http://proxy.invalid"}),
                    patch.object(desktop_models.httpx, "AsyncClient", return_value=manager) as factory,
                ):
                    result = await desktop_models.discover(provider, "http://127.0.0.1:1234", SECRET)
                factory.assert_called_once_with(timeout=10, trust_env=False, follow_redirects=False)
                self.assertEqual([row.id for row in result.models], ["local"])
                self.assertFalse(result.needs_context_size)
                if provider == "lmstudio":
                    self.assertEqual(client.get.await_args.kwargs["headers"], {"Authorization": f"Bearer {SECRET}"})

    async def test_ollama_refresh_reuses_client_and_updates_cache(self) -> None:
        desktop_models._ollama_cache.clear()
        client = AsyncMock()
        client.post.return_value = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"value": "fresh"})
        desktop_models._ollama_cache[("http://localhost", "model")] = (float("inf"), {"value": "old"})
        result = await desktop_models.ollama_details("http://localhost", "model", refresh=True, client=client)
        self.assertEqual(result, {"value": "fresh"})
        self.assertEqual(await desktop_models.ollama_details("http://localhost", "model"), result)
        client.post.assert_awaited_once_with("http://localhost/api/show", json={"name": "model"})
        desktop_models._ollama_cache.clear()

    async def test_openai_default_branch_does_not_use_shared_helper(self) -> None:
        with (
            patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(side_effect=AssertionError("shared helper"))),
            patch.object(desktop_models, "_pages", AsyncMock(return_value=[{"id": "gpt-4.1"}])),
            patch.object(desktop_models, "_catalog", AsyncMock(return_value={})),
        ):
            result = await desktop_models.discover("openai", desktop_models.OPENAI_API_ROOT, SECRET, settings=None)

        self.assertEqual([model.id for model in result.models], ["gpt-4.1"])

    async def test_anthropic_branch_does_not_use_shared_helper(self) -> None:
        with (
            patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(side_effect=AssertionError("shared helper"))),
            patch.object(desktop_models, "_anthropic_models", AsyncMock(return_value=[desktop_models.ProviderModel(id="claude-x", name="X")])),
        ):
            result = await desktop_models.discover("anthropic", desktop_models.ANTHROPIC_API_ROOT, SECRET)

        self.assertEqual([model.id for model in result.models], ["claude-x"])


if __name__ == "__main__":
    unittest.main()


class _FakeResponse:
    status_code = 200

    def __init__(self, payload: object) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self._payload


class _FakeClient:
    def __init__(self, routes: Mapping[str, object]) -> None:
        self._routes = routes

    async def __aenter__(self) -> "_FakeClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def get(self, url: str, headers: dict | None = None) -> _FakeResponse:
        return _FakeResponse(self._routes[url])


class LocalFamilyDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def _client(self, routes: Mapping[str, object]):
        return patch.object(desktop_models.httpx, "AsyncClient", lambda **_kwargs: _FakeClient(routes))

    async def test_omlx_empty_status_falls_back_to_live_models(self) -> None:
        routes = {
            "http://omlx.test/v1/models/status": {"models": []},
            "http://omlx.test/v1/models": {"data": [{"id": "chat-model"}]},
        }
        with self._client(routes):
            result = await desktop_models._local_family_models("omlx", "http://omlx.test/v1", "")
        self.assertEqual([model.id for model in result.models], ["chat-model"])

    async def test_omlx_empty_status_and_empty_list_returns_empty(self) -> None:
        routes = {
            "http://omlx.test/v1/models/status": {"models": []},
            "http://omlx.test/v1/models": [],
        }
        with self._client(routes):
            result = await desktop_models._local_family_models("omlx", "http://omlx.test/v1", "")
        self.assertEqual(result.models, [])
        self.assertFalse(result.needs_context_size)

    async def test_llama_cpp_bare_empty_list_returns_empty(self) -> None:
        with (
            self._client({"http://llama.test/v1/models": []}),
            patch("ragtime.core.llama_cpp.fetch_props", AsyncMock(return_value={})),
        ):
            result = await desktop_models._local_family_models("llama_cpp", "http://llama.test/v1", "")
        self.assertEqual(result.models, [])

    async def test_error_payload_raises_unavailable_instead_of_empty_catalog(self) -> None:
        for provider in ("llama_cpp", "lmstudio", "omlx"):
            with self.subTest(provider=provider):
                routes = {
                    "http://127.0.0.1:9/v1/models": {"error": "warming up"},
                    "http://127.0.0.1:9/v1/models/status": {"error": "warming up"},
                    "http://127.0.0.1:9/api/v1/models": {"error": "warming up"},
                    "http://127.0.0.1:9/api/v0/models": {"error": "warming up"},
                    "http://127.0.0.1:9/models": {"error": "warming up"},
                }
                with (
                    self._client(routes),
                    patch("ragtime.core.llama_cpp.fetch_props", AsyncMock(return_value={})),
                ):
                    with self.assertRaises(openai_compatible.CompatibleProviderError) as caught:
                        await desktop_models._local_family_models(provider, "http://127.0.0.1:9/v1", "")
                self.assertEqual(caught.exception.code, "unavailable")

    async def test_lmstudio_embedding_only_catalog_is_empty_chat_catalog(self) -> None:
        embedding_routes = {"http://lmstudio.test/api/v1/models": {"models": [{"key": "embed", "type": "embedding"}]}}
        with self._client(embedding_routes):
            result = await desktop_models._local_family_models("lmstudio", "http://lmstudio.test/v1", "")
        self.assertEqual(result.models, [])
        self.assertFalse(result.needs_context_size)

        warming_routes = {"http://lmstudio.test/api/v1/models": {"error": "warming up"}, "http://lmstudio.test/api/v0/models": {"error": "warming up"}}
        with self._client(warming_routes):
            with self.assertRaises(openai_compatible.CompatibleProviderError) as caught:
                await desktop_models._local_family_models("lmstudio", "http://lmstudio.test/v1", "")
        self.assertEqual(caught.exception.code, "unavailable")

    async def test_omlx_embedding_only_catalog_is_empty_chat_catalog(self) -> None:
        routes = {"http://omlx.test/v1/models/status": {"models": [{"id": "embed", "model_type": "embedding"}]}}
        with self._client(routes):
            result = await desktop_models._local_family_models("omlx", "http://omlx.test/v1", "")
        self.assertEqual(result.models, [])
        self.assertFalse(result.needs_context_size)

    async def test_numeric_upstream_display_name_falls_back_to_model_id(self) -> None:
        routes = {"http://127.0.0.1:9/v1/models": {"data": [{"id": "numeric", "display_name": 123}, {"id": "named", "name": 456}]}}
        with self._client(routes):
            rows = await desktop_models._compatible_models("http://127.0.0.1:9/v1", "", refresh=True)
        self.assertEqual([(row.id, row.raw_name) for row in rows], [("numeric", None), ("named", None)])
