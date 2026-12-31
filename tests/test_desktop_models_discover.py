"""Synthetic checks for desktop discovery of the provider families added beyond the original four."""

import unittest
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
                desktop_models.ProviderModel(id="vendor/alpha", name="Vendor Alpha", context_limit=32000, max_output_tokens=4096),
                desktop_models.ProviderModel(id="vendor/beta", name="Vendor Beta"),
            ],
        )
        self.assertTrue(result.needs_context_size)
        self.assertNotIn(SECRET, result.model_dump_json())

    async def test_missing_settings_use_empty_stand_in_and_complete_context_skips_size_prompt(self) -> None:
        response = _response(models=[routes.LLMModel(id="local-model", name="Local", context_limit=8192)])
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=response)) as fetch:
            result = await desktop_models.discover("lmstudio", "http://127.0.0.1:1234/v1", "")

        assert fetch.await_args is not None
        passed = fetch.await_args.kwargs["settings"]
        self.assertIsInstance(passed, desktop_models._UnconfiguredSettings)
        self.assertEqual(passed.lmstudio_api_key, "")
        self.assertEqual(getattr(passed, "anything", None), "")
        with self.assertRaises(AttributeError):
            _ = passed.__deepcopy__
        self.assertFalse(result.needs_context_size)
        self.assertEqual(result.models, [desktop_models.ProviderModel(id="local-model", name="Local", context_limit=8192)])

    async def test_unsuccessful_response_raises_redacted_error(self) -> None:
        response = _response(success=False)
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=response)):
            with self.assertRaises(openai_compatible.CompatibleProviderError) as caught:
                await desktop_models.discover("omlx", "http://127.0.0.1:9/v1", SECRET)
        self.assertEqual(caught.exception.code, "unavailable")
        self.assertNotIn(SECRET, str(caught.exception))

    async def test_missing_response_raises_redacted_error(self) -> None:
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(return_value=None)):
            with self.assertRaises(openai_compatible.CompatibleProviderError):
                await desktop_models.discover("llama_cpp", "http://127.0.0.1:8080", SECRET)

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
                desktop_models.ProviderModel(id="ok", name="Ok"),
                desktop_models.ProviderModel(id="spaced", name="Spaced", max_output_tokens=2048),
            ],
        )
        self.assertTrue(result.needs_context_size)

    async def test_helper_exception_propagates_for_redacted_mapping(self) -> None:
        with patch.object(routes, "_fetch_llm_models_for_provider", AsyncMock(side_effect=RuntimeError(SECRET))):
            with self.assertRaises(RuntimeError):
                await desktop_models.discover("claude_code", "", SECRET)


class DiscoverOriginalBranchesTests(unittest.IsolatedAsyncioTestCase):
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
