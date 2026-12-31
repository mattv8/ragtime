import asyncio
import unittest
from types import SimpleNamespace
from typing import cast
from unittest import mock

from prisma.models import User
from pydantic import SecretStr

import ragtime.core.model_limits as model_limits
import ragtime.indexer.routes as indexer_routes
from ragtime.api.routes import (
    _apply_openapi_model_name_prefix,
    _build_openapi_model_entry,
    _ensure_unique_openapi_model_ids,
    _normalize_openapi_model_id,
    _normalize_runtime_model,
    _resolve_effective_model,
)
from ragtime.core.model_limits import (
    clean_model_display_name,
    clean_model_variant_label,
    compose_model_display_label,
    extract_openrouter_model_limits,
    format_model_display_label,
    get_model_freshness_rank,
    resolve_model_family_label,
    resolve_model_provider_label,
)
from ragtime.core.model_providers import (
    get_provider_label,
    normalize_provider_name,
    resolve_model_family_from_metadata,
)
from ragtime.indexer import model_preferences
from ragtime.indexer.models import AppSettings, Conversation
from ragtime.indexer.routes import (
    AvailableModel,
    AvailableModelsResponse,
    LLMModel,
    LLMModelsResponse,
    _assign_model_groups,
    _group_models,
    _identifier_in_allowed_models,
    _merge_llm_model_results,
    _normalize_conversation_model_provider,
    _parse_model_identifier,
    _prune_stale_allowed_models,
)
from ragtime.rag.components import RAGComponents, _CopilotChatOpenAI


class FakeProviderError(Exception):
    def __init__(self, body: dict):
        super().__init__(str(body))
        self.body = body


class FakeHTTPResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class FakeAsyncClient:
    def __init__(self, payload: dict):
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url: str, headers: dict | None = None) -> FakeHTTPResponse:
        return FakeHTTPResponse(self._payload)


class ModelResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        """Isolate fallback grouping tests from the process-global live catalog."""
        self._metadata_cache_patchers = [
            mock.patch.dict(model_limits._model_family_labels_cache, {}, clear=True),
            mock.patch.dict(model_limits._model_freshness_cache, {}, clear=True),
        ]
        for patcher in self._metadata_cache_patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_parse_model_identifier_cases(self) -> None:
        cases = [
            ("llama_cpp::my-chat-model", ("llama_cpp", "my-chat-model")),
            ("lmstudio::gemma-4-31b-it-mlx", ("lmstudio", "gemma-4-31b-it-mlx")),
            ("omlx::qwen3-coder-next-8bit", ("omlx", "qwen3-coder-next-8bit")),
            ("openrouter::anthropic/claude-sonnet-4.5", ("openrouter", "anthropic/claude-sonnet-4.5")),
            ("or::openai/gpt-4o", ("openrouter", "openai/gpt-4o")),
        ]

        for identifier, expected in cases:
            with self.subTest(identifier=identifier):
                self.assertEqual(_parse_model_identifier(identifier), expected)

    def test_conversation_model_provider_accepts_registered_values(self) -> None:
        for provider in ("omlx", "openrouter"):
            with self.subTest(provider=provider):
                self.assertEqual(_normalize_conversation_model_provider(provider), provider)

    def test_shared_provider_metadata_resolves_api_aliases_and_labels(self) -> None:
        self.assertEqual(normalize_provider_name("llama.cpp"), "llama_cpp")
        self.assertEqual(normalize_provider_name("lm-studio"), "lmstudio")
        self.assertEqual(normalize_provider_name("github"), "github_copilot")
        self.assertEqual(get_provider_label("github"), "GitHub Copilot")

    def test_openai_embedding_model_returns_none_without_api_key(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "openai_api_key": "",
        }

        result = asyncio.run(rag._get_embedding_model())

        self.assertIsNone(result)

    def test_provider_reasoning_metadata_can_disable_effort_parameter(self) -> None:
        model_limits.invalidate_cache()
        try:
            model_limits._model_supports_reasoning_effort["claude-haiku-4.5"] = True
            model_limits.register_model_reasoning_capabilities(
                "claude-haiku-4.5",
                reasoning_supported=True,
                reasoning_effort_supported=False,
            )

            with mock.patch.object(
                model_limits,
                "_ensure_cache_loaded",
                new=mock.AsyncMock(),
            ):
                self.assertTrue(asyncio.run(model_limits.supports_reasoning("claude-haiku-4.5")))
                self.assertFalse(asyncio.run(model_limits.supports_reasoning_effort("claude-haiku-4.5")))
        finally:
            model_limits.invalidate_cache()

    def test_copilot_retries_without_unsupported_direct_reasoning_effort(self) -> None:
        llm = _CopilotChatOpenAI(
            model="claude-haiku-4.5",
            api_key=SecretStr("test-token"),
            base_url="https://api.githubcopilot.com",
            reasoning_effort="high",
        )
        error = FakeProviderError(
            {
                "error": {
                    "message": 'reasoning_effort "high" was provided, but model claude-haiku-4.5 does not support reasoning effort',
                    "code": "invalid_reasoning_effort",
                }
            }
        )

        self.assertTrue(llm._downgrade_reasoning_parameters(error))
        self.assertIsNone(getattr(llm, "reasoning_effort", None))

    def test_chat_tools_reasoning_effort_error_probes_responses(self) -> None:
        llm = _CopilotChatOpenAI(
            model="gpt-5.4-mini",
            api_key=SecretStr("test-token"),
            reasoning_effort="high",
        )
        error = FakeProviderError(
            {
                "error": {
                    "message": "Function tools with reasoning_effort are not supported for gpt-5.4-mini in /v1/chat/completions. Please use /v1/responses instead.",
                    "param": "reasoning_effort",
                }
            }
        )

        self.assertFalse(llm._downgrade_reasoning_parameters(error))
        self.assertTrue(llm._should_probe_responses_fallback(error))

    def test_unsupported_api_error_normalizes_v1_endpoint_hints(self) -> None:
        error = FakeProviderError(
            {
                "error": {
                    "supported_endpoints": ["v1/responses"],
                }
            }
        )

        self.assertTrue(_CopilotChatOpenAI._is_unsupported_api_error(error))

    def test_conversation_model_provider_rejects_unknown_provider(self) -> None:
        with self.assertRaises(indexer_routes.HTTPException) as raised:
            _normalize_conversation_model_provider("not_a_provider")

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("omlx", str(raised.exception.detail))

    def test_openapi_normalization_uses_pretty_ids(self) -> None:
        cases = [
            ("llama_cpp", "llama_cpp::my-chat-model", "llama.cpp My Chat Model"),
            ("lmstudio", "lmstudio::gemma-4-31b-it-mlx", "LM Studio Gemma 4 31B It MLX"),
            ("omlx", "omlx::qwen3-coder-next-8bit", "oMLX Qwen3 Coder Next 8bit"),
            (
                "openrouter",
                "openrouter::anthropic/claude-sonnet-4.5",
                "OpenRouter Claude Sonnet 4.5",
            ),
        ]

        for provider, model_id, expected in cases:
            with self.subTest(provider=provider, model_id=model_id):
                self.assertEqual(_normalize_openapi_model_id(provider, model_id), expected)

    def test_openapi_model_entry_uses_model_provider_label_for_display(self) -> None:
        entry = _build_openapi_model_entry(
            AvailableModel(
                id="claude-haiku-4.5",
                name="Claude Haiku 4.5",
                provider="github_copilot",
                model_provider_label="Anthropic",
                model_family="Claude Haiku",
                display_name="4.5",
            ),
            "openai",
        )

        self.assertEqual(entry.id, "Anthropic Claude Haiku 4.5")
        self.assertEqual(entry.runtime_model, "github_copilot::claude-haiku-4.5")
        self.assertEqual(entry.owned_by, "Anthropic")
        self.assertNotIn("gh::", entry.id)

    def test_openapi_model_entry_strips_github_catalog_publisher_for_runtime(
        self,
    ) -> None:
        entry = _build_openapi_model_entry(
            AvailableModel(
                id="openai/gpt-4o",
                name="OpenAI: GPT-4o",
                provider="github_copilot",
                model_provider_label="OpenAI",
                model_family="GPT",
                display_name="4o",
            ),
            "openai",
        )

        self.assertEqual(entry.id, "OpenAI GPT 4o")
        self.assertEqual(entry.runtime_model, "github_copilot::gpt-4o")

    def test_openapi_model_entry_reuses_shared_prefix_cleanup(self) -> None:
        cases = [
            (
                AvailableModel(
                    id="z-ai/glm-4.5-air",
                    name="Z.ai: GLM 4.5 Air",
                    provider="openrouter",
                    model_provider_label="Z AI",
                    model_family="GLM Air",
                    display_name="Z.ai: GLM 4.5 Air",
                ),
                "Z AI GLM Air 4.5",
            ),
            (
                AvailableModel(
                    id="nousresearch/hermes-4-70b",
                    name="Nous: Hermes 4 70B",
                    provider="openrouter",
                    model_provider_label="Nous Research",
                    model_family="Hermes",
                    display_name="Nous: Hermes 4 70B",
                ),
                "Nous Research Hermes 4 70B",
            ),
            (
                AvailableModel(
                    id="mistralai/mistral-small-2603",
                    name="Mistral: Mistral Small 4",
                    provider="openrouter",
                    model_provider_label="Mistral",
                    model_family="Mistral Small",
                    display_name="Mistral Small 4",
                ),
                "Mistral Small 4",
            ),
            (
                AvailableModel(
                    id="inclusionai/ring-2.6-1t-free",
                    name="Ring 2.6 1T (free)",
                    provider="openrouter",
                    model_provider_label="Inclusion AI",
                    model_family="Ring 1T Free",
                    display_name="Ring 2.6 1T (free)",
                ),
                "Inclusion AI Ring 2.6 1T (free)",
            ),
        ]

        for model, expected_id in cases:
            with self.subTest(model_id=model.id):
                entry = _build_openapi_model_entry(model, "openai")
                self.assertEqual(entry.id, expected_id)

    def test_shared_display_formatter_preserves_versions_and_acronyms(self) -> None:
        self.assertEqual(
            clean_model_display_name(
                "Google: Gemini 3.1 Flash Lite",
                provider_label="Google",
                family_label="Gemini 3",
            ),
            "Gemini 3.1 Flash Lite",
        )
        self.assertEqual(
            format_model_display_label("qwen3-35b-a3b-2026-04-20"),
            "Qwen3 35B A3B 2026-04-20",
        )
        self.assertEqual(
            format_model_display_label("Venice: Uncensored (free)"),
            "Venice Uncensored (free)",
        )
        self.assertEqual(
            compose_model_display_label(
                model_id="inclusionai/ring-2.6-1t-free",
                provider_label="Inclusion AI",
                family_label="Ring 1T Free",
                display_name="Ring 2.6 1T (free)",
            ),
            "Inclusion AI Ring 2.6 1T (free)",
        )

    def test_prune_stale_allowed_models_preserves_github_publisher_variants(self) -> None:
        reconciled, removed = _prune_stale_allowed_models(
            [
                "github_copilot::gpt-4.1",
                "github_copilot::gemini-3-flash-preview",
                "openai::gpt-4.1",
            ],
            [
                "github_copilot::openai/gpt-4.1",
                "github_copilot::gemini-3.5-flash",
            ],
            {"github_copilot"},
        )

        self.assertEqual(
            reconciled,
            ["github_copilot::gpt-4.1", "openai::gpt-4.1"],
        )
        self.assertEqual(removed, ["github_copilot::gemini-3-flash-preview"])

    def test_prune_stale_allowed_models_only_prunes_refreshed_providers(self) -> None:
        reconciled, removed = _prune_stale_allowed_models(
            ["openai::gpt-4.1"],
            ["github_copilot::openai/gpt-4.1"],
            {"github_copilot"},
        )

        self.assertEqual(reconciled, ["openai::gpt-4.1"])
        self.assertEqual(removed, [])

    def test_openapi_model_entry_disambiguates_duplicate_display_ids(self) -> None:
        openai_entry = _build_openapi_model_entry(
            AvailableModel(
                id="gpt-4o",
                name="GPT-4o",
                provider="openai",
                model_provider_label="OpenAI",
                model_family="GPT",
                display_name="4o",
            ),
            "openai",
        )
        copilot_entry = _build_openapi_model_entry(
            AvailableModel(
                id="openai/gpt-4o",
                name="OpenAI: GPT-4o",
                provider="github_copilot",
                model_provider_label="OpenAI",
                model_family="GPT",
                display_name="4o",
            ),
            "openai",
        )

        deduped = _ensure_unique_openapi_model_ids([openai_entry, copilot_entry])

        self.assertEqual(deduped[0].id, "OpenAI GPT 4o (via OpenAI)")
        self.assertEqual(deduped[1].id, "OpenAI GPT 4o (via GitHub Copilot)")

    def test_openapi_pretty_model_id_resolves_to_runtime_model(self) -> None:
        entry = _build_openapi_model_entry(
            AvailableModel(
                id="claude-haiku-4.5",
                name="Claude Haiku 4.5",
                provider="github_copilot",
                model_provider_label="Anthropic",
                model_family="Claude Haiku",
                display_name="4.5",
            ),
            "openai",
        )

        with mock.patch(
            "ragtime.api.routes._get_openapi_model_entries",
            new=mock.AsyncMock(return_value=[entry]),
        ):
            runtime_model, response_model = asyncio.run(_resolve_effective_model(entry.id, {}, "openai"))

        self.assertEqual(runtime_model, "github_copilot::claude-haiku-4.5")
        self.assertEqual(response_model, "Anthropic Claude Haiku 4.5")

    def test_openapi_model_name_prefix_uses_server_name(self) -> None:
        entry = _build_openapi_model_entry(
            AvailableModel(
                id="claude-haiku-4.5",
                name="Claude Haiku 4.5",
                provider="github_copilot",
                model_provider_label="Anthropic",
                model_family="Claude Haiku",
                display_name="4.5",
            ),
            "openai",
        )

        prefixed = _apply_openapi_model_name_prefix(
            [entry],
            {"server_name": "Staging Ragtime", "openapi_model_prefix_enabled": True},
        )[0]

        self.assertEqual(prefixed.id, "Staging Ragtime Anthropic Claude Haiku 4.5")
        self.assertEqual(prefixed.root, "Staging Ragtime Anthropic Claude Haiku 4.5")
        self.assertIn("Anthropic Claude Haiku 4.5", prefixed.selection_keys)

    def test_openapi_prefixed_model_id_resolves_to_runtime_model(self) -> None:
        entry = _build_openapi_model_entry(
            AvailableModel(
                id="claude-haiku-4.5",
                name="Claude Haiku 4.5",
                provider="github_copilot",
                model_provider_label="Anthropic",
                model_family="Claude Haiku",
                display_name="4.5",
            ),
            "openai",
        )
        prefixed = _apply_openapi_model_name_prefix(
            [entry],
            {"server_name": "Staging Ragtime", "openapi_model_prefix_enabled": True},
        )[0]

        with mock.patch(
            "ragtime.api.routes._get_openapi_model_entries",
            new=mock.AsyncMock(return_value=[prefixed]),
        ):
            runtime_model, response_model = asyncio.run(
                _resolve_effective_model(
                    "Anthropic Claude Haiku 4.5",
                    {"server_name": "Staging Ragtime", "openapi_model_prefix_enabled": True},
                    "openai",
                )
            )

        self.assertEqual(runtime_model, "github_copilot::claude-haiku-4.5")
        self.assertEqual(response_model, "Staging Ragtime Anthropic Claude Haiku 4.5")

    def test_openapi_compact_provider_tokens_are_not_runtime_aliases(self) -> None:
        self.assertEqual(
            _normalize_runtime_model("openai", "gh::claude-haiku-4.5"),
            "gh::claude-haiku-4.5",
        )

    def test_allowed_model_matching_accepts_provider_alias_and_publisher_prefix(
        self,
    ) -> None:
        self.assertTrue(
            _identifier_in_allowed_models(
                "github_copilot::openai/gpt-5.3-codex",
                ["openai::gpt-5.3-codex"],
            )
        )

    def test_allowed_model_matching_rejects_filtered_model(self) -> None:
        self.assertFalse(
            _identifier_in_allowed_models(
                "github_copilot::openai/gpt-5.3-codex",
                ["github_copilot::claude-sonnet-4.6"],
            )
        )

    def test_group_models_marks_opus_47_as_latest(self) -> None:
        models = [
            LLMModel(id="claude-opus-4", name="Claude Opus 4", created=100),
            LLMModel(id="claude-opus-4.7", name="Claude Opus 4", created=200),
        ]

        grouped = _group_models(models, "github_copilot")
        latest = [model for model in grouped if model.is_latest]

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].id, "claude-opus-4.7")
        self.assertTrue(all(model.group == "Claude Opus" for model in grouped))

    def test_group_models_marks_sonnet_46_as_latest(self) -> None:
        models = [
            LLMModel(
                id="anthropic/claude-sonnet-4",
                name="Claude Sonnet 4",
                created=100,
            ),
            LLMModel(
                id="anthropic/claude-sonnet-4.6",
                name="Claude Sonnet 4",
                created=200,
            ),
        ]

        grouped = _group_models(models, "github_copilot")
        latest = [model for model in grouped if model.is_latest]

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].id, "anthropic/claude-sonnet-4.6")
        self.assertTrue(all(model.group == "Claude Sonnet" for model in grouped))

    def test_group_models_dynamic_family_cases(self) -> None:
        cases = [
            (
                "dynamic claude major",
                [
                    LLMModel(id="claude-mythos-5", name="Claude Mythos 5", created=100),
                    LLMModel(id="claude-mythos-5.1", name="Claude Mythos 5.1", created=200),
                ],
                "anthropic",
                "claude-mythos-5.1",
                {
                    "claude-mythos-5": "Claude",
                    "claude-mythos-5.1": "Claude",
                },
            ),
            (
                "dynamic gpt minor",
                [
                    LLMModel(id="gpt-5.5", name="GPT-5.5", created=100),
                    LLMModel(id="gpt-5.5-mini", name="GPT-5.5 Mini", created=200),
                ],
                "openai",
                "gpt-5.5-mini",
                {"gpt-5.5": "GPT", "gpt-5.5-mini": "GPT"},
            ),
            (
                "dynamic gpt major",
                [
                    LLMModel(id="gpt-6", name="GPT-6", created=100),
                    LLMModel(id="gpt-6.0-mini", name="GPT-6.0 Mini", created=200),
                ],
                "openai",
                "__skip_latest_assertion__",
                {"gpt-6": "GPT", "gpt-6.0-mini": "GPT"},
            ),
            (
                "dynamic gemini family",
                [
                    LLMModel(id="google/gemini-3", name="Gemini 3", created=100),
                    LLMModel(id="google/gemini-3.1-flash", name="Gemini 3.1 Flash", created=200),
                ],
                "github_copilot",
                "google/gemini-3.1-flash",
                {
                    "google/gemini-3": "Gemini 3",
                    "google/gemini-3.1-flash": "Gemini 3",
                },
            ),
        ]

        for label, models, provider, expected_latest_id, expected_groups in cases:
            with self.subTest(label=label):
                grouped = _group_models(models, provider)
                latest = [model for model in grouped if model.is_latest]
                self.assertEqual({model.id: model.group for model in grouped}, expected_groups)
                if expected_latest_id == "__skip_latest_assertion__":
                    continue
                if expected_latest_id is None:
                    self.assertEqual(latest, [])
                else:
                    self.assertEqual(len(latest), 1)
                    self.assertEqual(latest[0].id, expected_latest_id)

    def test_group_models_keeps_legacy_claude_groups(self) -> None:
        models = [
            LLMModel(id="claude-3-opus", name="Claude 3 Opus", created=100),
            LLMModel(id="claude-3.5-sonnet", name="Claude 3.5 Sonnet", created=200),
        ]

        grouped = _group_models(models, "anthropic")
        grouped_by_id = {model.id: model.group for model in grouped}

        self.assertEqual(grouped_by_id["claude-3-opus"], "Claude Opus")
        self.assertEqual(grouped_by_id["claude-3.5-sonnet"], "Claude Sonnet")

    def test_assign_model_groups_marks_newest_available_model(self) -> None:
        models = [
            AvailableModel(
                id="claude-opus-4",
                name="Claude Opus 4",
                provider="github_copilot",
                created=100,
            ),
            AvailableModel(
                id="claude-opus-4.7",
                name="Claude Opus 4",
                provider="github_copilot",
                created=200,
            ),
        ]

        grouped = _assign_model_groups(models)
        latest = [model for model in grouped if model.is_latest]

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].id, "claude-opus-4.7")

    def test_assign_model_groups_handles_dynamic_claude_families_for_copilot(self) -> None:
        models = [
            AvailableModel(
                id="anthropic/claude-mythos-5",
                name="Claude Mythos 5",
                provider="github_copilot",
                created=100,
            ),
            AvailableModel(
                id="anthropic/claude-mythos-5.1",
                name="Claude Mythos 5.1",
                provider="github_copilot",
                created=200,
            ),
        ]

        grouped = _assign_model_groups(models)
        latest = [model for model in grouped if model.is_latest]

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].id, "anthropic/claude-mythos-5.1")
        self.assertTrue(all(model.group == "Claude" for model in grouped))

    def test_group_models_openrouter_without_metadata_uses_general_family(self) -> None:
        models = [
            LLMModel(id="openai/gpt-5.5", name="GPT-5.5", created=100),
            LLMModel(id="openai/gpt-5.5-mini", name="GPT-5.5 Mini", created=200),
        ]

        grouped = _group_models(models, "openrouter")
        latest = [model for model in grouped if model.is_latest]

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].id, "openai/gpt-5.5-mini")
        self.assertTrue(all(model.group == "GPT" for model in grouped))

    def test_openrouter_hierarchy_uses_live_api_metadata_shape(self) -> None:
        metadata: dict[str, object] = {
            "id": "google/gemini-3.1-flash-lite",
            "name": "Google: Gemini 3.1 Flash Lite",
            "canonical_slug": "google/gemini-3.1-flash-lite-20260507",
            "created": 1778168828,
            "architecture": {"tokenizer": "Gemini"},
        }

        self.assertEqual(
            resolve_model_provider_label(
                "google/gemini-3.1-flash-lite",
                "Google: Gemini 3.1 Flash Lite",
                provider="openrouter",
                metadata=metadata,
            ),
            "Google",
        )
        self.assertEqual(
            resolve_model_family_label(
                "google/gemini-3.1-flash-lite",
                "Google: Gemini 3.1 Flash Lite",
                provider="openrouter",
                metadata=metadata,
            ),
            "Gemini 3",
        )
        self.assertEqual(
            clean_model_display_name(
                "Google: Gemini 3.1 Flash Lite",
                provider_label="Google",
                family_label="Gemini 3",
            ),
            "Gemini 3.1 Flash Lite",
        )

    def test_openrouter_openai_o_models_use_single_o_series_family(self) -> None:
        metadata: dict[str, object] = {
            "id": "openai/o3-pro",
            "name": "OpenAI: o3 Pro",
            "canonical_slug": "openai/o3-pro-2025-06-10",
            "architecture": {"tokenizer": "GPT"},
        }

        with mock.patch.dict(
            model_limits._model_family_labels_cache,
            {"openai/o3-pro": "o-pro"},
            clear=True,
        ):
            self.assertEqual(
                resolve_model_family_label(
                    "openai/o3-pro",
                    "OpenAI: o3 Pro",
                    provider="openrouter",
                    metadata=metadata,
                ),
                "O-Series",
            )

    def test_openrouter_openai_gpt_oss_family_is_all_caps(self) -> None:
        metadata: dict[str, object] = {
            "id": "openai/gpt-oss-20b",
            "name": "OpenAI: gpt-oss-20b",
            "canonical_slug": "openai/gpt-oss-20b",
            "architecture": {"tokenizer": "GPT"},
        }

        with mock.patch.dict(
            model_limits._model_family_labels_cache,
            {"openai/gpt-oss-20b": "gpt-oss"},
            clear=True,
        ):
            self.assertEqual(
                resolve_model_family_label(
                    "openai/gpt-oss-20b",
                    "OpenAI: gpt-oss-20b",
                    provider="openrouter",
                    metadata=metadata,
                ),
                "GPT OSS",
            )

    def test_openrouter_openai_codex_overrides_cached_gpt_family(self) -> None:
        metadata: dict[str, object] = {
            "id": "openai/gpt-5.3-codex",
            "name": "OpenAI: GPT-5.3-Codex",
            "canonical_slug": "openai/gpt-5.3-codex-20260224",
            "architecture": {"tokenizer": "GPT"},
        }

        with mock.patch.dict(
            model_limits._model_family_labels_cache,
            {"openai/gpt-5.3-codex": "gpt"},
            clear=True,
        ):
            self.assertEqual(
                resolve_model_family_label(
                    "openai/gpt-5.3-codex",
                    "OpenAI: GPT-5.3-Codex",
                    provider="openrouter",
                    metadata=metadata,
                ),
                "Codex",
            )

    def test_direct_providers_force_distinct_provider_labels(self) -> None:
        # Single-publisher direct providers must stay separate so users can tell
        # which provider their token spend comes from, even when the same model
        # family is served by multiple providers (Anthropic API vs Claude Code,
        # OpenAI vs OpenAI Codex).
        cases = [
            ("claude-sonnet-4-5", None, "anthropic", None, "Anthropic"),
            ("claude-sonnet-4-5", None, "claude_code", None, "Claude Code"),
            ("gpt-5.5", None, "openai", None, "OpenAI"),
            ("gpt-5.5", None, "openai_codex", None, "OpenAI Codex"),
        ]

        for model_id, name, provider, metadata, expected in cases:
            with self.subTest(model_id=model_id, provider=provider):
                self.assertEqual(
                    resolve_model_provider_label(model_id, name, provider=provider, metadata=metadata),
                    expected,
                )

    def test_direct_provider_label_wins_over_id_and_metadata_heuristics(self) -> None:
        # The explicit provider is authoritative: a slashed id or catalog name
        # prefix must not collapse Claude Code back to Anthropic (or Codex to
        # OpenAI).
        cases: list[tuple[str, str, str, dict[str, object], str]] = [
            (
                "anthropic/claude-sonnet-4-5",
                "Anthropic: Claude Sonnet 4.5",
                "claude_code",
                {"name": "Anthropic: Claude Sonnet 4.5"},
                "Claude Code",
            ),
            (
                "openai/gpt-5.5",
                "OpenAI: GPT-5.5",
                "openai_codex",
                {"name": "OpenAI: GPT-5.5"},
                "OpenAI Codex",
            ),
        ]

        for model_id, name, provider, metadata, expected in cases:
            with self.subTest(model_id=model_id, provider=provider):
                self.assertEqual(
                    resolve_model_provider_label(model_id, name, provider=provider, metadata=metadata),
                    expected,
                )

    def test_model_variant_label_grouping_cases(self) -> None:
        cases = [
            (
                "gpt-5.4-mini-2026-03-17",
                "gpt-5.4-mini-2026-03-17",
                "OpenAI",
                "GPT",
                "5.4 Mini",
            ),
            (
                "gpt-5.1-codex-mini",
                "gpt-5.1-codex-mini",
                "OpenAI",
                "Codex",
                "5.1 Mini",
            ),
            (
                "OpenAI: GPT-5.3-Codex",
                "openai/gpt-5.3-codex",
                "OpenAI",
                "Codex",
                "5.3",
            ),
        ]

        for display_name, model_id, provider_label, family_label, expected in cases:
            with self.subTest(model_id=model_id, family_label=family_label):
                self.assertEqual(
                    clean_model_variant_label(
                        display_name,
                        model_id=model_id,
                        provider_label=provider_label,
                        family_label=family_label,
                    ),
                    expected,
                )

    def test_repeated_openrouter_patterns_get_specific_families(self) -> None:
        cases = [
            (
                "bytedance-seed/seed-2.0-lite",
                "ByteDance Seed: Seed-2.0-Lite",
                "Seed",
            ),
            (
                "baidu/qianfan-ocr-fast:free",
                "Baidu: Qianfan-OCR-Fast (free)",
                "Qianfan",
            ),
            (
                "liquid/lfm-2.5-1.2b-thinking:free",
                "LiquidAI: LFM2.5-1.2B-Thinking (free)",
                "LFM",
            ),
            (
                "poolside/laguna-xs.2:free",
                "Poolside: Laguna XS.2 (free)",
                "Laguna",
            ),
            (
                "rekaai/reka-flash-3",
                "Reka Flash 3",
                "Reka",
            ),
            (
                "relace/relace-search",
                "Relace: Relace Search",
                "Relace",
            ),
            (
                "ibm-granite/granite-4.1-8b",
                "IBM: Granite 4.1 8B",
                "Granite",
            ),
            (
                "xiaomi/mimo-v2.5-pro",
                "Xiaomi: MiMo-V2.5-Pro",
                "MiMo",
            ),
        ]

        for model_id, name, expected_family in cases:
            with self.subTest(model_id=model_id):
                self.assertEqual(
                    resolve_model_family_label(model_id, name, provider="openrouter"),
                    expected_family,
                )

    def test_high_confidence_patterns_override_generic_cached_family(self) -> None:
        with mock.patch.dict(
            model_limits._model_family_labels_cache,
            {
                "inflection/inflection-3-pi": "gpt",
                "liquid/lfm-2-24b-a2b": "liquid",
            },
            clear=True,
        ):
            self.assertEqual(
                resolve_model_family_label(
                    "inflection/inflection-3-pi",
                    "Inflection: Inflection 3 Pi",
                    provider="openrouter",
                ),
                "Inflection",
            )
            self.assertEqual(
                resolve_model_family_label(
                    "liquid/lfm-2-24b-a2b",
                    "LiquidAI: LFM2-24B-A2B",
                    provider="openrouter",
                ),
                "LFM",
            )

    def test_lfm_family_prefix_strips_when_followed_by_version_digit(self) -> None:
        self.assertEqual(
            resolve_model_provider_label(
                "liquid/lfm-2-24b-a2b",
                "LiquidAI: LFM2-24B-A2B",
                provider="openrouter",
            ),
            "LiquidAI",
        )
        self.assertEqual(
            clean_model_display_name(
                "LiquidAI: LFM2-24B-A2B",
                provider_label="LiquidAI",
                family_label="LFM",
            ),
            "2-24B-A2B",
        )

    def test_provider_label_does_not_fuzzy_match_host_catalogs(self) -> None:
        with mock.patch.dict(
            model_limits._model_provider_labels_cache,
            {"claude-haiku-4.5": "Vercel"},
            clear=True,
        ):
            self.assertEqual(
                resolve_model_provider_label(
                    "claude-haiku-4.5",
                    "Claude Haiku 4.5",
                    provider="anthropic",
                ),
                "Anthropic",
            )
            self.assertEqual(
                resolve_model_provider_label(
                    "anthropic/claude-haiku-4.5",
                    "Anthropic: Claude Haiku 4.5",
                    provider="openrouter",
                ),
                "Anthropic",
            )

    def test_mistral_small_latest_uses_provider_freshness(self) -> None:
        models = [
            AvailableModel(
                id="mistralai/mistral-small-3.2-24b-instruct",
                name="Mistral: Mistral Small 3.2 24B",
                provider="openrouter",
                created=1750443016,
            ),
            AvailableModel(
                id="mistralai/mistral-small-2603",
                name="Mistral: Mistral Small 4",
                provider="openrouter",
                created=1773695685,
            ),
        ]

        grouped = _assign_model_groups(models)
        latest = [model for model in grouped if model.is_latest]

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].id, "mistralai/mistral-small-2603")
        self.assertTrue(all(model.group == "Mistral Small" for model in grouped))
        self.assertEqual(latest[0].display_name, "4")
        self.assertEqual(latest[0].selector_label, "Mistral Small 4")
        self.assertEqual(latest[0].host_provider_label, "OpenRouter")
        latest_rank = get_model_freshness_rank(latest[0].id, latest[0].created)
        comparison_model = next(model for model in grouped if model.id != latest[0].id)
        comparison_rank = get_model_freshness_rank(
            comparison_model.id,
            comparison_model.created,
        )
        assert latest_rank is not None
        assert comparison_rank is not None
        self.assertGreater(latest_rank, comparison_rank)

    def test_latest_is_not_inferred_without_freshness(self) -> None:
        models = [
            LLMModel(id="openai/gpt-6", name="GPT-6"),
            LLMModel(id="openai/gpt-6.1", name="GPT-6.1"),
        ]

        with mock.patch.dict(model_limits._model_freshness_cache, {}, clear=True):
            grouped = _group_models(models, "openrouter")

        self.assertEqual([model for model in grouped if model.is_latest], [])
        self.assertTrue(all(model.group == "GPT" for model in grouped))

    def test_latest_is_not_marked_for_ambiguous_freshness(self) -> None:
        models = [
            AvailableModel(
                id="anthropic/claude-haiku-4.5",
                name="Anthropic: Claude Haiku 4.5",
                provider="openrouter",
                created=200,
            ),
            AvailableModel(
                id="anthropic/claude-haiku-4.5-fast",
                name="Anthropic: Claude Haiku 4.5 Fast",
                provider="openrouter",
                created=200,
            ),
        ]

        grouped = _assign_model_groups(models)

        self.assertEqual([model for model in grouped if model.is_latest], [])

    def test_latest_is_scoped_by_model_provider(self) -> None:
        models = [
            AvailableModel(
                id="anthropic/claude-haiku-4.5",
                name="Anthropic: Claude Haiku 4.5",
                provider="openrouter",
                created=100,
            ),
            AvailableModel(
                id="vercel/claude-haiku-4.5",
                name="Vercel: Claude Haiku 4.5",
                provider="openrouter",
                created=200,
            ),
        ]

        grouped = _assign_model_groups(models)
        latest_ids = {model.id for model in grouped if model.is_latest}

        self.assertEqual(
            latest_ids,
            {"anthropic/claude-haiku-4.5", "vercel/claude-haiku-4.5"},
        )

    def test_openrouter_family_uses_structured_tokenizer_metadata(self) -> None:
        self.assertEqual(
            resolve_model_family_from_metadata(
                "openrouter",
                {"architecture": {"tokenizer": "Mistral"}},
            ),
            "Mistral",
        )
        self.assertEqual(
            resolve_model_family_from_metadata(
                "openrouter",
                {"architecture": {"tokenizer": "Qwen3"}},
            ),
            "Qwen",
        )

    def test_openrouter_group_models_preserves_structured_family(self) -> None:
        models = [
            LLMModel(
                id="mistralai/mistral-medium-3-5",
                name="Mistral Medium 3.5",
                group="Mistral",
                created=100,
            )
        ]

        grouped = _group_models(models, "openrouter")

        self.assertEqual(grouped[0].group, "Mistral Medium")
        self.assertTrue(grouped[0].is_latest)

    def test_openrouter_limits_use_structured_api_fields(self) -> None:
        context_limit, output_limit = extract_openrouter_model_limits(
            {
                "context_length": 1_000_000,
                "top_provider": {
                    "context_length": 999_000,
                    "max_completion_tokens": 128_000,
                },
            }
        )

        self.assertEqual(context_limit, 1_000_000)
        self.assertEqual(output_limit, 128_000)

    def test_openrouter_limits_fall_back_to_top_provider_context(self) -> None:
        context_limit, output_limit = extract_openrouter_model_limits(
            {
                "top_provider": {
                    "context_length": 262_144,
                    "max_completion_tokens": 65_536,
                },
            }
        )

        self.assertEqual(context_limit, 262_144)
        self.assertEqual(output_limit, 65_536)

    def test_group_models_keeps_legacy_gemini_25_group(self) -> None:
        models = [
            LLMModel(id="google/gemini-2.5-pro", name="Gemini 2.5 Pro", created=100),
        ]

        grouped = _group_models(models, "github_copilot")

        self.assertEqual(grouped[0].group, "Gemini 2")

    def test_merge_prefers_primary_metadata_for_duplicates(self) -> None:
        primary = LLMModelsResponse(
            success=True,
            message="primary",
            models=[
                LLMModel(
                    id="claude-opus-4.7",
                    name="Claude Opus 4.7",
                    created=200,
                    max_output_tokens=32000,
                    capabilities=["reasoning"],
                )
            ],
            default_model="claude-opus-4.7",
        )
        extra = LLMModelsResponse(
            success=True,
            message="extra",
            models=[
                LLMModel(
                    id="claude-opus-4.7",
                    name="Claude Opus 4",
                    created=100,
                    max_output_tokens=16000,
                    capabilities=["text"],
                    supported_endpoints=["/chat/completions"],
                )
            ],
        )

        merged = _merge_llm_model_results(primary, extra)

        self.assertEqual(len(merged.models), 1)
        model = merged.models[0]
        self.assertEqual(model.name, "Claude Opus 4.7")
        self.assertEqual(model.created, 200)
        self.assertEqual(model.max_output_tokens, 32000)
        self.assertEqual(model.capabilities, ["reasoning"])
        self.assertEqual(model.supported_endpoints, ["/chat/completions"])
        self.assertEqual(merged.default_model, "claude-opus-4.7")


class ModelSendEligibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_send_validation_falls_back_when_allowlist_contains_only_removed_models(self) -> None:
        settings = SimpleNamespace(
            allowed_chat_models=["openai_codex::gpt-5.4-mini", "claude_code::claude-sonnet-4-6"],
            llm_provider="omlx",
        )
        fallback_response = AvailableModelsResponse(
            models=[
                AvailableModel(id="Qwen3.6-27B-MLX-8bit", name="Qwen", provider="omlx"),
                AvailableModel(id="GLM-5.2-Demolition-q4a4-soul-MLX", name="GLM", provider="omlx"),
            ],
            default_model="Qwen3.6-27B-MLX-8bit",
            automatic_default_model="omlx::GLM-5.2-Demolition-q4a4-soul-MLX",
        )

        with (
            mock.patch.object(
                indexer_routes.repository,
                "get_settings",
                mock.AsyncMock(return_value=settings),
            ),
            mock.patch.object(
                indexer_routes,
                "_build_available_models_response",
                mock.AsyncMock(return_value=fallback_response),
            ),
            mock.patch.object(
                indexer_routes,
                "_validate_conversation_model_selection",
                mock.AsyncMock(),
            ) as validate_live_model,
        ):
            resolved_model = await indexer_routes._validate_conversation_model_before_send("openrouter::google/gemini-3.1-pro-preview")

        self.assertEqual(resolved_model, "omlx::Qwen3.6-27B-MLX-8bit")
        validate_live_model.assert_not_awaited()

    async def test_send_validation_falls_back_when_live_catalog_says_model_removed(self) -> None:
        settings = SimpleNamespace(
            allowed_chat_models=["openrouter::google/gemini-3.1-pro-preview"],
            llm_provider="openrouter",
        )
        fallback_response = AvailableModelsResponse(
            models=[AvailableModel(id="Qwen3.6-27B-MLX-8bit", name="Qwen", provider="omlx")],
            default_model="Qwen3.6-27B-MLX-8bit",
            automatic_default_model="omlx::Qwen3.6-27B-MLX-8bit",
        )

        with (
            mock.patch.object(
                indexer_routes.repository,
                "get_settings",
                mock.AsyncMock(return_value=settings),
            ),
            mock.patch.object(
                indexer_routes,
                "_validate_conversation_model_selection",
                mock.AsyncMock(side_effect=indexer_routes.HTTPException(status_code=400, detail="gone")),
            ),
            mock.patch.object(
                indexer_routes,
                "_build_available_models_response",
                mock.AsyncMock(return_value=fallback_response),
            ),
        ):
            resolved_model = await indexer_routes._validate_conversation_model_before_send("openrouter::google/gemini-3.1-pro-preview")

        self.assertEqual(resolved_model, "omlx::Qwen3.6-27B-MLX-8bit")

    async def test_send_validation_preserves_transient_provider_refresh_failure(self) -> None:
        settings = SimpleNamespace(
            allowed_chat_models=["openrouter::google/gemini-3.1-pro-preview"],
            llm_provider="openrouter",
        )
        build_fallback = mock.AsyncMock(return_value=AvailableModelsResponse(models=[]))

        with (
            mock.patch.object(
                indexer_routes.repository,
                "get_settings",
                mock.AsyncMock(return_value=settings),
            ),
            mock.patch.object(
                indexer_routes,
                "_validate_conversation_model_selection",
                mock.AsyncMock(side_effect=indexer_routes.HTTPException(status_code=503, detail="retry")),
            ),
            mock.patch.object(indexer_routes, "_build_available_models_response", build_fallback),
        ):
            with self.assertRaises(indexer_routes.HTTPException) as raised:
                await indexer_routes._validate_conversation_model_before_send("openrouter::google/gemini-3.1-pro-preview")

        self.assertEqual(raised.exception.status_code, 503)
        build_fallback.assert_not_awaited()

    async def test_apply_validated_conversation_model_persists_fallback(self) -> None:
        conv = cast(Conversation, SimpleNamespace(id="conv-1", model="openrouter::old"))
        updated = SimpleNamespace(id="conv-1", model="omlx::new")

        with mock.patch.object(
            indexer_routes.repository,
            "update_conversation_model",
            mock.AsyncMock(return_value=updated),
        ) as update_model:
            result = await indexer_routes._apply_validated_conversation_model(
                "conv-1",
                conv,
                "omlx::new",
            )

        self.assertIs(result, updated)
        update_model.assert_awaited_once_with("conv-1", "omlx::new")

    async def test_send_validation_rejects_model_removed_from_chat_models(self) -> None:
        settings = SimpleNamespace(
            allowed_chat_models=["github_copilot::claude-sonnet-4.6"],
            llm_provider="github_copilot",
        )

        with (
            mock.patch.object(
                indexer_routes.repository,
                "get_settings",
                mock.AsyncMock(return_value=settings),
            ),
            mock.patch.object(
                indexer_routes,
                "_build_available_models_response",
                mock.AsyncMock(return_value=AvailableModelsResponse(models=[])),
            ),
            mock.patch.object(
                indexer_routes,
                "_validate_conversation_model_selection",
                mock.AsyncMock(),
            ) as validate_live_model,
        ):
            with self.assertRaises(indexer_routes.HTTPException) as raised:
                await indexer_routes._validate_conversation_model_before_send("github_copilot::openai/gpt-5.3-codex")

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Select another model", str(raised.exception.detail))
        validate_live_model.assert_not_awaited()

    async def test_send_validation_allows_allowed_provider_alias_variant(self) -> None:
        settings = SimpleNamespace(
            allowed_chat_models=["openai::gpt-5.3-codex"],
            llm_provider="github_copilot",
        )

        with (
            mock.patch.object(
                indexer_routes.repository,
                "get_settings",
                mock.AsyncMock(return_value=settings),
            ),
            mock.patch.object(
                indexer_routes,
                "_validate_conversation_model_selection",
                mock.AsyncMock(),
            ) as validate_live_model,
        ):
            await indexer_routes._validate_conversation_model_before_send("github_copilot::openai/gpt-5.3-codex")

        validate_live_model.assert_awaited_once()

    async def test_send_validation_clears_matching_owner_defaults_after_authoritative_fallback(self) -> None:
        settings = SimpleNamespace(
            allowed_chat_models=["openrouter::google/gemini-3.1-pro-preview", "openai::gpt-5"],
            llm_provider="openrouter",
            default_chat_model="openai::gpt-5",
        )
        available = AvailableModelsResponse(
            models=[AvailableModel(id="gpt-5", name="GPT-5", provider="openai")],
            provider_states=[
                indexer_routes.ProviderModelState(provider="openrouter", configured=True, connected=True, available=True),
                indexer_routes.ProviderModelState(provider="openai", configured=True, connected=True, available=True),
            ],
        )
        fake_module = SimpleNamespace(
            ModelAvailabilitySnapshot=SimpleNamespace,
            resolve_new_conversation_model=mock.AsyncMock(return_value="openai::gpt-5"),
            clear_matching_personal_defaults=mock.AsyncMock(),
        )

        with (
            mock.patch.object(indexer_routes.repository, "get_settings", mock.AsyncMock(return_value=settings)),
            mock.patch.object(
                indexer_routes,
                "_validate_conversation_model_selection",
                mock.AsyncMock(side_effect=indexer_routes.HTTPException(status_code=400, detail="gone")),
            ),
            mock.patch.object(indexer_routes, "get_available_chat_models", mock.AsyncMock(return_value=available)),
            mock.patch.object(indexer_routes, "_get_model_preferences_module", return_value=fake_module),
        ):
            resolved_model = await indexer_routes._validate_conversation_model_before_send(
                "openrouter::google/gemini-3.1-pro-preview",
                user_id="owner-1",
                workspace_id="ws-1",
            )

        self.assertEqual(resolved_model, "openai::gpt-5")
        fake_module.resolve_new_conversation_model.assert_awaited_once()
        fake_module.clear_matching_personal_defaults.assert_awaited_once_with(
            "owner-1",
            "ws-1",
            "openrouter::google/gemini-3.1-pro-preview",
        )


class ConversationCreationPreferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_create_conversation_preserves_explicit_model_precedence(self) -> None:
        user = cast(User, SimpleNamespace(id="user-1", role="user"))
        created = SimpleNamespace(id="conv-1", model="anthropic::claude-4")

        with (
            mock.patch.object(indexer_routes, "_assert_workspace_access", mock.AsyncMock()),
            mock.patch.object(indexer_routes.repository, "get_settings", mock.AsyncMock(return_value=SimpleNamespace())),
            mock.patch.object(indexer_routes.repository, "create_conversation", mock.AsyncMock(return_value=created)) as create_mock,
            mock.patch.object(indexer_routes, "_to_conversation_response", return_value={"id": "conv-1"}),
            mock.patch.object(indexer_routes, "get_available_chat_models", mock.AsyncMock()) as available_mock,
            mock.patch.object(indexer_routes, "_get_model_preferences_module") as preferences_mock,
        ):
            result = await indexer_routes.create_conversation(
                indexer_routes.CreateConversationRequest(model="anthropic::claude-4", workspace_id="ws-1"),
                user,
            )

        create_mock.assert_awaited_once_with(
            title="Untitled Chat",
            model="anthropic::claude-4",
            user_id="user-1",
            workspace_id="ws-1",
        )
        available_mock.assert_not_awaited()
        preferences_mock.assert_not_called()
        self.assertEqual(result, {"id": "conv-1"})

    async def test_create_conversation_with_explicit_model_skips_settings_and_catalog(self) -> None:
        user = cast(User, SimpleNamespace(id="user-1", role="user"))
        created = SimpleNamespace(id="conv-1", model="anthropic::claude-4")

        with (
            mock.patch.object(indexer_routes, "_assert_workspace_access", mock.AsyncMock()),
            mock.patch.object(indexer_routes.repository, "get_settings", mock.AsyncMock()) as get_settings,
            mock.patch.object(indexer_routes, "get_available_chat_models", mock.AsyncMock()) as available_models,
            mock.patch.object(indexer_routes.repository, "create_conversation", mock.AsyncMock(return_value=created)),
            mock.patch.object(indexer_routes, "_to_conversation_response", return_value={"id": "conv-1"}),
        ):
            await indexer_routes.create_conversation(indexer_routes.CreateConversationRequest(model="anthropic::claude-4"), user)

        get_settings.assert_not_awaited()
        available_models.assert_not_awaited()

    async def test_implicit_global_default_skips_catalog_availability(self) -> None:
        settings = AppSettings()
        loader = mock.AsyncMock()
        with (
            mock.patch.object(model_preferences, "get_user_default_model", mock.AsyncMock(return_value=None)),
            mock.patch.object(model_preferences, "_resolve_default_conversation_model", return_value="openai::gpt-5"),
        ):
            resolved = await model_preferences.resolve_new_conversation_model(
                settings,
                user_id="user-1",
                availability_loader=loader,
            )

        self.assertEqual(resolved, "openai::gpt-5")
        loader.assert_not_awaited()

    async def test_personal_default_loads_availability_once_and_clears_stale_value(self) -> None:
        availability = model_preferences.ModelAvailabilitySnapshot(
            available_model_ids=frozenset({"openai::gpt-5"}),
            authoritative_providers=frozenset({"openai"}),
        )
        loader = mock.AsyncMock(return_value=availability)
        with (
            mock.patch.object(model_preferences, "get_user_default_model", mock.AsyncMock(return_value="openai::gone")),
            mock.patch.object(model_preferences, "clear_matching_personal_defaults", mock.AsyncMock()) as clear_defaults,
            mock.patch.object(model_preferences, "_resolve_default_conversation_model", return_value="openai::gpt-5"),
        ):
            resolved = await model_preferences.resolve_new_conversation_model(AppSettings(), user_id="user-1", availability_loader=loader)

        self.assertEqual(resolved, "openai::gpt-5")
        loader.assert_awaited_once()
        clear_defaults.assert_awaited_once_with("user-1", None, "openai::gone")

    async def test_builder_availability_loader_failure_propagates(self) -> None:
        loader = mock.AsyncMock(side_effect=RuntimeError("catalog unavailable"))
        with self.assertRaisesRegex(RuntimeError, "catalog unavailable"):
            await model_preferences.resolve_new_conversation_model(
                AppSettings(userspace_build_model="openai::gpt-5"),
                user_id="user-1",
                workspace_id="ws-1",
                availability_loader=loader,
            )

    async def test_create_conversation_uses_cached_availability_and_authoritative_providers(self) -> None:
        user = cast(User, SimpleNamespace(id="user-1", role="user"))
        created = SimpleNamespace(id="conv-1", model="openai::gpt-5")
        available = AvailableModelsResponse(
            models=[
                AvailableModel(id="gpt-5", name="GPT-5", provider="openai"),
                AvailableModel(id="claude-4", name="Claude 4", provider="anthropic"),
            ],
            provider_states=[
                indexer_routes.ProviderModelState(provider="openai", configured=True, connected=True, available=True),
                indexer_routes.ProviderModelState(provider="anthropic", configured=True, connected=True, loading=True),
                indexer_routes.ProviderModelState(provider="github_copilot", configured=True, connected=True, error="failed"),
            ],
        )

        async def resolve_new_conversation_model(app_settings, **kwargs):
            snapshot = await kwargs["availability_loader"]()
            self.assertEqual(snapshot.available_model_ids, frozenset({"openai::gpt-5", "anthropic::claude-4"}))
            self.assertEqual(snapshot.authoritative_providers, frozenset({"openai"}))
            self.assertEqual(kwargs["user_id"], "user-1")
            self.assertEqual(kwargs["workspace_id"], "ws-1")
            return "openai::gpt-5"

        fake_module = SimpleNamespace(
            ModelAvailabilitySnapshot=lambda **kwargs: SimpleNamespace(**kwargs),
            resolve_new_conversation_model=mock.AsyncMock(side_effect=resolve_new_conversation_model),
        )

        with (
            mock.patch.object(indexer_routes, "_assert_workspace_access", mock.AsyncMock()),
            mock.patch.object(indexer_routes.repository, "get_settings", mock.AsyncMock(return_value=SimpleNamespace())),
            mock.patch.object(indexer_routes, "get_available_chat_models", mock.AsyncMock(return_value=available)),
            mock.patch.object(indexer_routes, "_get_model_preferences_module", return_value=fake_module),
            mock.patch.object(indexer_routes.repository, "create_conversation", mock.AsyncMock(return_value=created)) as create_mock,
            mock.patch.object(indexer_routes, "_to_conversation_response", return_value={"id": "conv-1"}),
        ):
            await indexer_routes.create_conversation(
                indexer_routes.CreateConversationRequest(workspace_id="ws-1"),
                user,
            )

        create_mock.assert_awaited_once_with(
            title="Untitled Chat",
            model="openai::gpt-5",
            user_id="user-1",
            workspace_id="ws-1",
        )


class RequestScopedLLMResolutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_claude_code_authenticated_cli_resolves_a_chat_model_without_env_token(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {"claude_code_oauth_token": ""}

        with mock.patch(
            "ragtime.rag.components.get_claude_code_status",
            new=mock.AsyncMock(return_value=SimpleNamespace(available=True, command="claude")),
        ):
            llm = await rag._build_llm("claude_code", "claude-opus-5-5", 4096)

        self.assertIsNotNone(llm)
        from langchain_core.language_models.chat_models import BaseChatModel

        self.assertIsInstance(llm, BaseChatModel)
        self.assertTrue(callable(getattr(llm, "bind_tools", None)))

    def test_explicit_claude_code_provider_does_not_fall_back_to_anthropic(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {"anthropic_api_key": "paid-key"}

        with mock.patch("ragtime.rag.components.shutil.which", return_value="/usr/local/bin/claude"):
            candidates = rag._ordered_llm_candidate_providers(
                requested_provider="claude_code",
                model_id="claude-opus-5-5",
                provider_override="claude_code",
            )

        self.assertEqual(candidates, ["claude_code"])

    def test_explicit_non_claude_provider_excludes_allowlisted_claude_code(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "anthropic_api_key": "paid-key",
            "allowed_chat_models": ["claude_code::claude-opus-4-6"],
        }

        with mock.patch("ragtime.rag.components.shutil.which", return_value="/usr/local/bin/claude"):
            candidates = rag._ordered_llm_candidate_providers(
                requested_provider="anthropic",
                model_id="claude-opus-4-6",
                provider_override="anthropic",
            )

        self.assertEqual(candidates, ["anthropic"])

    def test_explicit_openai_override_keeps_copilot_fallback_when_claude_code_allowed(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": ["github_copilot::gpt-5.4", "openai::gpt-5.4", "claude_code::gpt-5.4"],
        }

        with mock.patch("ragtime.rag.components.shutil.which", return_value="/usr/local/bin/claude"):
            candidates = rag._ordered_llm_candidate_providers(
                requested_provider="openai",
                model_id="gpt-5.4",
                provider_override="openai",
            )

        self.assertEqual(candidates, ["openai", "github_copilot"])

    def test_explicit_copilot_override_keeps_openai_fallback_when_claude_code_allowed(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": ["github_copilot::gpt-5.4", "openai::gpt-5.4", "claude_code::gpt-5.4"],
        }

        with mock.patch("ragtime.rag.components.shutil.which", return_value="/usr/local/bin/claude"):
            candidates = rag._ordered_llm_candidate_providers(
                requested_provider="github_copilot",
                model_id="gpt-5.4",
                provider_override="github_copilot",
            )

        self.assertEqual(candidates, ["github_copilot", "openai"])

    async def test_configured_claude_code_cached_client_rechecks_live_status_and_recovers(self) -> None:
        rag = RAGComponents()
        rag.llm = object()
        rag._app_settings = {
            "llm_provider": "claude_code",
            "llm_model": "claude-opus-5-5",
        }
        unavailable = SimpleNamespace(available=False, command="claude")
        available = SimpleNamespace(available=True, command="claude")

        with mock.patch(
            "ragtime.rag.components.get_claude_code_status",
            new=mock.AsyncMock(side_effect=[unavailable, available]),
        ) as get_status:
            failed_resolution = await rag._get_request_scoped_llm(None)
            recovered_resolution = await rag._get_request_scoped_llm(None)

        self.assertIsNone(failed_resolution.llm)
        self.assertIn("unavailable or not authenticated", failed_resolution.error_message or "")
        self.assertIsNotNone(recovered_resolution.llm)
        self.assertEqual(recovered_resolution.provider, "claude_code")
        self.assertEqual(get_status.await_count, 2)

    async def test_openai_model_discovery_uses_live_token_limits(self) -> None:
        payload = {
            "data": [
                {
                    "id": "gpt-astra",
                    "object": "model",
                    "created": 1_790_000_000,
                    "owned_by": "openai",
                    "context_window": 1_000_000,
                    "max_output_tokens": 128_000,
                }
            ]
        }

        with (
            mock.patch(
                "ragtime.indexer.routes.httpx.AsyncClient",
                return_value=FakeAsyncClient(payload),
            ),
            mock.patch(
                "ragtime.indexer.routes.supports_function_calling",
                new=mock.AsyncMock(return_value=True),
            ),
            mock.patch(
                "ragtime.indexer.routes.supports_reasoning",
                new=mock.AsyncMock(return_value=False),
            ),
            mock.patch(
                "ragtime.indexer.routes.supports_reasoning_effort",
                new=mock.AsyncMock(return_value=False),
            ),
            mock.patch(
                "ragtime.indexer.routes.get_output_limit",
                new=mock.AsyncMock(return_value=64_000),
            ),
            mock.patch(
                "ragtime.indexer.routes.get_context_limit",
                new=mock.AsyncMock(return_value=200_000),
            ),
            mock.patch(
                "ragtime.indexer.routes.ensure_model_metadata_loaded",
                new=mock.AsyncMock(),
            ),
            mock.patch("ragtime.indexer.routes.update_model_limit"),
            mock.patch("ragtime.indexer.routes.update_model_output_limit"),
        ):
            result = await indexer_routes._fetch_openai_models("openai-key")

        self.assertTrue(result.success)
        self.assertEqual(len(result.models), 1)
        self.assertEqual(result.models[0].context_limit, 1_000_000)
        self.assertEqual(result.models[0].max_output_tokens, 128_000)

    async def test_anthropic_model_discovery_uses_live_token_limits(self) -> None:
        payload = {
            "data": [
                {
                    "type": "model",
                    "id": "claude-fable-5-1",
                    "display_name": "Claude Fable 5.1",
                    "created_at": "2026-09-01T00:00:00Z",
                    "max_input_tokens": 1_000_000,
                    "max_tokens": 128_000,
                }
            ],
            "first_id": "claude-fable-5-1",
            "has_more": False,
            "last_id": "claude-fable-5-1",
        }

        with (
            mock.patch(
                "ragtime.indexer.routes.get_output_limit",
                new=mock.AsyncMock(return_value=64_000),
            ),
            mock.patch(
                "ragtime.indexer.routes.get_context_limit",
                new=mock.AsyncMock(return_value=200_000),
            ),
            mock.patch(
                "ragtime.indexer.routes.ensure_model_metadata_loaded",
                new=mock.AsyncMock(),
            ),
            mock.patch("ragtime.indexer.routes.update_model_limit"),
            mock.patch("ragtime.indexer.routes.update_model_output_limit"),
        ):
            models = await indexer_routes._build_anthropic_models_from_payload(
                payload,
                "anthropic",
            )

        self.assertEqual(len(models), 1)
        self.assertEqual(models[0].context_limit, 1_000_000)
        self.assertEqual(models[0].max_output_tokens, 128_000)

    async def test_openai_model_discovery_skips_completions_only_rows(self) -> None:
        payload = {
            "data": [
                {
                    "id": "gpt-5.3-codex",
                    "supported_endpoints": ["/v1/completions"],
                },
                {
                    "id": "gpt-5.4-mini",
                    "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
                },
            ]
        }

        model_limits.invalidate_cache()
        try:
            with (
                mock.patch(
                    "ragtime.indexer.routes.httpx.AsyncClient",
                    return_value=FakeAsyncClient(payload),
                ),
                mock.patch(
                    "ragtime.indexer.routes.supports_function_calling",
                    new=mock.AsyncMock(return_value=True),
                ),
            ):
                result = await indexer_routes._fetch_openai_models("openai-key")

            self.assertTrue(result.success)
            self.assertEqual([model.id for model in result.models], ["gpt-5.4-mini"])
            self.assertEqual(result.models[0].supported_endpoints, ["/chat/completions", "/responses"])
        finally:
            model_limits.invalidate_cache()

    async def test_openai_model_discovery_keeps_sparse_reasoning_rows_as_responses(self) -> None:
        payload = {
            "data": [
                {
                    "id": "gpt-5.3-codex",
                    "object": "model",
                    "owned_by": "system",
                },
                {
                    "id": "gpt-5.3-chat-latest",
                    "object": "model",
                    "owned_by": "system",
                },
            ]
        }

        model_limits.invalidate_cache()
        try:
            with (
                mock.patch(
                    "ragtime.indexer.routes.httpx.AsyncClient",
                    return_value=FakeAsyncClient(payload),
                ),
                mock.patch(
                    "ragtime.indexer.routes.supports_function_calling",
                    new=mock.AsyncMock(return_value=True),
                ),
                mock.patch(
                    "ragtime.indexer.routes.supports_reasoning",
                    new=mock.AsyncMock(side_effect=lambda model_id: model_id == "gpt-5.3-codex"),
                ),
                mock.patch(
                    "ragtime.indexer.routes.supports_reasoning_effort",
                    new=mock.AsyncMock(side_effect=lambda model_id: model_id == "gpt-5.3-codex"),
                ),
            ):
                result = await indexer_routes._fetch_openai_models("openai-key")

            self.assertTrue(result.success)
            self.assertEqual({model.id for model in result.models}, {"gpt-5.3-codex", "gpt-5.3-chat-latest"})
            codex_model = next(model for model in result.models if model.id == "gpt-5.3-codex")
            self.assertEqual(codex_model.supported_endpoints, ["/responses"])
            self.assertTrue(codex_model.reasoning_supported)
            self.assertEqual(codex_model.effort_levels, ["high"])
            self.assertTrue(await model_limits.requires_responses_api("gpt-5.3-codex"))
        finally:
            model_limits.invalidate_cache()

    async def test_available_models_uses_refresh_aware_copilot_oauth_fetch(self) -> None:
        settings = AppSettings(
            llm_provider="github_copilot",
            llm_model="gpt-5.3-codex",
            ollama_base_url="",
            llama_cpp_base_url="",
            lmstudio_base_url="",
            omlx_base_url="",
            llm_ollama_base_url="",
            llm_llama_cpp_base_url="",
            llm_lmstudio_base_url="",
            llm_omlx_base_url="",
            github_copilot_access_token="",
            github_copilot_refresh_token="github-oauth-token",
            allowed_chat_models=[],
            allowed_openapi_models=[],
        )
        copilot_result = LLMModelsResponse(
            success=True,
            message="ok",
            models=[
                LLMModel(
                    id="gpt-5.3-codex",
                    name="gpt-5.3-codex",
                    supported_endpoints=["/responses"],
                )
            ],
            default_model="gpt-5.3-codex",
        )

        model_limits.invalidate_cache()
        try:
            with (
                mock.patch.object(
                    indexer_routes.repository,
                    "get_settings",
                    mock.AsyncMock(return_value=settings),
                ),
                mock.patch(
                    "ragtime.indexer.routes.ensure_copilot_token_fresh",
                    new=mock.AsyncMock(return_value=None),
                ),
                mock.patch(
                    "ragtime.indexer.routes.is_copilot_token_refresh_in_progress",
                    return_value=False,
                ),
                mock.patch(
                    "ragtime.indexer.routes._resolve_ollama_chat_base_url",
                    return_value="",
                ),
                mock.patch(
                    "ragtime.indexer.routes._resolve_llama_cpp_chat_base_url",
                    return_value="",
                ),
                mock.patch(
                    "ragtime.indexer.routes._resolve_lmstudio_chat_base_url",
                    return_value="",
                ),
                mock.patch(
                    "ragtime.indexer.routes._resolve_omlx_chat_base_url",
                    return_value="",
                ),
                mock.patch(
                    "ragtime.indexer.routes._fetch_github_provider_models",
                    new=mock.AsyncMock(return_value=copilot_result),
                ) as fetch_copilot,
                mock.patch(
                    "ragtime.indexer.routes._is_model_discovery_loading",
                    new=mock.AsyncMock(return_value=False),
                ),
                mock.patch(
                    "ragtime.indexer.routes._reconcile_allowed_models_with_discovery",
                    new=mock.AsyncMock(return_value=[]),
                ),
                mock.patch(
                    "ragtime.indexer.routes.ensure_model_metadata_loaded",
                    new=mock.AsyncMock(),
                ),
                mock.patch(
                    "ragtime.indexer.routes.get_claude_code_status",
                    new=mock.AsyncMock(
                        return_value=SimpleNamespace(
                            installed=True,
                            has_oauth_token=False,
                            has_cli_auth=False,
                            available=False,
                            error=None,
                        )
                    ),
                ),
            ):
                response = await indexer_routes.get_available_chat_models()

            fetch_copilot.assert_awaited_once()
            await_args = fetch_copilot.await_args
            self.assertIsNotNone(await_args)
            assert await_args is not None
            fetch_kwargs = await_args.kwargs
            self.assertEqual(fetch_kwargs["provider"], "github_copilot")
            self.assertIs(fetch_kwargs["settings"], settings)
            self.assertEqual([model.provider for model in response.models], ["github_copilot"])
            copilot_state = next(state for state in response.provider_states if state.provider == "github_copilot")
            self.assertTrue(copilot_state.available)
        finally:
            model_limits.invalidate_cache()

    async def test_github_provider_oauth_fetch_refreshes_before_missing_access_token_error(self) -> None:
        settings = AppSettings(
            github_copilot_access_token="",
            github_copilot_refresh_token="github-oauth-token",
        )
        copilot_result = LLMModelsResponse(success=True, message="ok", models=[])

        with (
            mock.patch(
                "ragtime.indexer.routes.ensure_copilot_token_fresh",
                new=mock.AsyncMock(return_value="fresh-copilot-token"),
            ) as refresh_token,
            mock.patch(
                "ragtime.indexer.routes._fetch_github_copilot_models",
                new=mock.AsyncMock(return_value=copilot_result),
            ) as fetch_models,
        ):
            result = await indexer_routes._fetch_github_provider_models(
                provider="github_copilot",
                settings=settings,
            )

        self.assertIs(result, copilot_result)
        refresh_token.assert_awaited_once()
        fetch_models.assert_awaited_once_with(
            "fresh-copilot-token",
            indexer_routes.COPILOT_DEFAULT_BASE_URL,
            force_refresh=False,
        )

    async def test_models_dev_reasoning_flag_routes_openai_codex_to_responses(self) -> None:
        model_limits.invalidate_cache()
        try:
            model_limits._model_supports_reasoning["gpt-5.3-codex"] = True
            model_limits._model_supports_reasoning_effort["gpt-5.3-codex"] = True
            model_limits._cache_loaded = True

            rag = RAGComponents()
            rag._app_settings = {"openai_api_key": "openai-key"}

            with mock.patch(
                "ragtime.rag.components.httpx.AsyncClient.get",
                new=mock.AsyncMock(side_effect=RuntimeError("metadata fetch disabled in test")),
            ):
                llm = await rag._build_llm("openai", "gpt-5.3-codex", 4096)

            self.assertIsInstance(llm, _CopilotChatOpenAI)
            self.assertTrue(getattr(llm, "use_responses_api", False))
            self.assertEqual(getattr(llm, "output_version", None), "responses/v1")
            self.assertEqual(
                getattr(llm, "reasoning", None),
                {"summary": "auto", "effort": "high"},
            )
        finally:
            model_limits.invalidate_cache()

    async def test_openai_reasoning_model_prefers_responses_api(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {"openai_api_key": "openai-key"}

        with (
            mock.patch(
                "ragtime.rag.components.httpx.AsyncClient.get",
                new=mock.AsyncMock(side_effect=RuntimeError("metadata fetch disabled in test")),
            ),
            mock.patch(
                "ragtime.rag.components.supports_reasoning",
                new=mock.AsyncMock(return_value=True),
            ),
            mock.patch(
                "ragtime.rag.components.supports_reasoning_effort",
                new=mock.AsyncMock(return_value=True),
            ),
            mock.patch(
                "ragtime.rag.components.supports_responses_api",
                new=mock.AsyncMock(return_value=True),
            ),
            mock.patch(
                "ragtime.rag.components.requires_responses_api",
                new=mock.AsyncMock(return_value=False),
            ),
        ):
            llm = await rag._build_llm("openai", "gpt-5.4-mini", 4096)

        self.assertIsInstance(llm, _CopilotChatOpenAI)
        self.assertTrue(getattr(llm, "use_responses_api", False))
        self.assertEqual(getattr(llm, "output_version", None), "responses/v1")
        self.assertEqual(
            getattr(llm, "reasoning", None),
            {"summary": "auto", "effort": "high"},
        )

    async def test_unscoped_allowed_copilot_model_uses_copilot_despite_openai_first(
        self,
    ) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "llm_provider": "openai",
            "llm_model": "gpt-4.1",
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": ["github_copilot::claude-haiku-4.5"],
        }
        copilot_llm = object()

        async def build_llm(provider: str, model: str, max_tokens: int):
            self.assertEqual(provider, "github_copilot")
            self.assertEqual(model, "claude-haiku-4.5")
            return copilot_llm

        with (
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("claude-haiku-4.5")

        self.assertIs(resolution.llm, copilot_llm)
        self.assertEqual(resolution.provider, "github_copilot")
        self.assertEqual(resolution.attempted_providers, ("github_copilot",))

    async def test_candidate_order_falls_back_when_first_provider_unavailable(
        self,
    ) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "llm_provider": "openai",
            "llm_model": "gpt-5.1-codex-mini",
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": [],
        }
        copilot_llm = object()
        attempted: list[str] = []

        async def build_llm(provider: str, model: str, max_tokens: int):
            attempted.append(provider)
            return copilot_llm if provider == "github_copilot" else None

        with (
            mock.patch("ragtime.rag.components.shutil.which", return_value="/usr/local/bin/claude"),
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("gpt-5.1-codex-mini")

        self.assertEqual(attempted, ["openai", "github_copilot"])
        self.assertIs(resolution.llm, copilot_llm)
        self.assertEqual(resolution.provider, "github_copilot")
        self.assertEqual(resolution.attempted_providers, ("openai", "github_copilot"))

    async def test_openai_scoped_model_prefers_openai_when_configured(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "llm_provider": "github_copilot",
            "llm_model": "claude-haiku-4.5",
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": ["github_copilot::gpt-5.4"],
        }
        openai_llm = object()
        attempted: list[str] = []

        async def build_llm(provider: str, model: str, max_tokens: int):
            attempted.append(provider)
            return openai_llm

        with (
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("openai::gpt-5.4")

        self.assertEqual(attempted, ["openai"])
        self.assertIs(resolution.llm, openai_llm)
        self.assertEqual(resolution.provider, "openai")
        self.assertEqual(resolution.model, "gpt-5.4")
        self.assertEqual(resolution.attempted_providers, ("openai",))

    async def test_github_scoped_model_prefers_github_when_openai_allowed_first(
        self,
    ) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "llm_provider": "openai",
            "llm_model": "gpt-5.4",
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": [
                "openai::gpt-5.4",
                "github_copilot::gpt-5.4",
            ],
        }
        copilot_llm = object()
        attempted: list[str] = []

        async def build_llm(provider: str, model: str, max_tokens: int):
            attempted.append(provider)
            return copilot_llm

        with (
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("github_copilot::gpt-5.4")

        self.assertEqual(attempted, ["github_copilot"])
        self.assertIs(resolution.llm, copilot_llm)
        self.assertEqual(resolution.provider, "github_copilot")
        self.assertEqual(resolution.model, "gpt-5.4")
        self.assertEqual(resolution.attempted_providers, ("github_copilot",))

    async def test_explicit_provider_does_not_reuse_equivalent_cached_llm(
        self,
    ) -> None:
        rag = RAGComponents()
        rag.llm = object()
        rag._app_settings = {
            "llm_provider": "github_copilot",
            "llm_model": "gpt-5.4",
            "openai_api_key": "openai-key",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": [],
        }
        openai_llm = object()
        attempted: list[str] = []

        async def build_llm(provider: str, model: str, max_tokens: int):
            attempted.append(provider)
            return openai_llm

        with (
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("openai::gpt-5.4")

        self.assertEqual(attempted, ["openai"])
        self.assertIs(resolution.llm, openai_llm)
        self.assertEqual(resolution.provider, "openai")

    async def test_allowed_openai_alias_uses_configured_copilot_equivalent(
        self,
    ) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "llm_provider": "github_copilot",
            "llm_model": "claude-haiku-4.5",
            "openai_api_key": "",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": ["openai::gpt-5.4"],
        }
        copilot_llm = object()
        attempted: list[str] = []

        async def build_llm(provider: str, model: str, max_tokens: int):
            attempted.append(provider)
            return copilot_llm

        with (
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("github_copilot::openai/gpt-5.4")

        self.assertEqual(attempted, ["github_copilot"])
        self.assertIs(resolution.llm, copilot_llm)
        self.assertEqual(resolution.provider, "github_copilot")
        self.assertEqual(resolution.model, "openai/gpt-5.4")
        self.assertEqual(resolution.attempted_providers, ("github_copilot",))

    async def test_no_llm_error_names_attempted_providers(self) -> None:
        rag = RAGComponents()
        rag._app_settings = {
            "llm_provider": "openai",
            "llm_model": "gpt-4.1",
            "openai_api_key": "",
            "allowed_chat_models": [],
        }

        with (
            mock.patch.object(rag, "_build_llm", new=mock.AsyncMock(return_value=None)),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm("gpt-4.1")

        message = rag._no_llm_configured_message(resolution)
        self.assertIn("Tried providers for model 'gpt-4.1'", message)
        self.assertIn("OpenAI", message)
        self.assertIn("API key is missing", message)

    async def test_missing_cached_llm_refreshes_settings_before_resolution(self) -> None:
        rag = RAGComponents()
        rag._core_ready = True
        rag._app_settings = {
            "llm_provider": "openai",
            "llm_model": "gpt-4.1",
            "openai_api_key": "",
        }
        fresh_settings = {
            "llm_provider": "github_copilot",
            "llm_model": "claude-haiku-4.5",
            "github_copilot_access_token": "copilot-token",
            "allowed_chat_models": ["github_copilot::claude-haiku-4.5"],
        }
        copilot_llm = object()

        async def build_llm(provider: str, model: str, max_tokens: int):
            self.assertEqual(provider, "github_copilot")
            self.assertEqual(model, "claude-haiku-4.5")
            return copilot_llm

        with (
            mock.patch(
                "ragtime.rag.components.get_app_settings",
                new=mock.AsyncMock(return_value=fresh_settings),
            ),
            mock.patch.object(rag, "_build_llm", side_effect=build_llm),
            mock.patch.object(
                rag,
                "_resolve_chat_request_max_tokens",
                new=mock.AsyncMock(return_value=4096),
            ),
        ):
            resolution = await rag._get_request_scoped_llm(None)

        self.assertIs(resolution.llm, copilot_llm)
        self.assertEqual(resolution.provider, "github_copilot")
        self.assertEqual(rag._app_settings, fresh_settings)

    def test_resolve_model_presentation_all_providers_without_network(self) -> None:
        cases = [
            ("openai", "gpt-4.1", None, "GPT 4.1", "OpenAI GPT 4.1", "OpenAI"),
            ("openai_codex", "gpt-6.2-sol", None, "GPT 6.2 Sol", "OpenAI Codex GPT 6.2 Sol", "OpenAI Codex"),
            ("openai_codex", "gpt-5.3", None, "GPT 5.3", "OpenAI Codex GPT 5.3", "OpenAI Codex"),
            ("openai_codex", "gpt-5.3-codex", None, "GPT 5.3 Codex", "OpenAI Codex GPT 5.3 Codex", "OpenAI Codex"),
            ("anthropic", "claude-sonnet-4-5-20250929", "Claude Sonnet 4.5", "Claude Sonnet 4.5", "Anthropic Claude Sonnet 4.5", "Anthropic"),
            ("claude_code", "claude-opus-4-6", None, "Claude Opus 4 6", "Claude Code Claude Opus 4 6", "Claude Code"),
            ("github_copilot", "gemini-2.5-pro", None, "Google Gemini 2.5 Pro", "Google Gemini 2.5 Pro", "GitHub Copilot"),
            ("openrouter", "anthropic/claude-sonnet-4.5", None, "Anthropic Claude Sonnet 4.5", "Anthropic Claude Sonnet 4.5", "OpenRouter"),
            ("ollama", "llama3.2:latest", None, "Llama3.2 Latest", "Llama3.2 Latest", "Ollama"),
            ("llama_cpp", "mistral-small-24b-instruct", None, "Mistral Small 24B Instruct", "Mistral Small 24B Instruct", "llama.cpp"),
            ("lmstudio", "deepseek-r1-distill-qwen-7b", None, "Qwen Deepseek R1 Distill Qwen 7B", "Qwen Deepseek R1 Distill Qwen 7B", "LM Studio"),
            ("omlx", "mlx-community/Qwen3-30B-A3B-4bit", None, "Mlx Community Qwen3 30B A3B 4bit", "Mlx Community Qwen3 30B A3B 4bit", "oMLX"),
            ("openai_compatible", "gpt-4o", None, "gpt-4o", "gpt-4o (OpenAI-compatible)", "OpenAI-compatible"),
        ]
        model_limits.invalidate_cache()
        try:
            with mock.patch("ragtime.core.model_limits._fetch_models_dev_data", side_effect=AssertionError("unexpected fetch")):
                for provider, model_id, raw_name, expected_friendly, expected_selector, expected_host in cases:
                    with self.subTest(provider=provider, model_id=model_id):
                        resolved = model_limits.resolve_model_presentation(provider, model_id, raw_name)
                        self.assertEqual(resolved.friendly_name, expected_friendly)
                        self.assertEqual(resolved.selector_label, expected_selector)
                        self.assertEqual(resolved.host_provider_label, expected_host)
                compatible = model_limits.resolve_model_presentation("openai_compatible", "custom-id", None, host_provider_name="My Gateway")
                self.assertEqual(compatible.friendly_name, "custom-id")
                self.assertEqual(compatible.selector_label, "custom-id (My Gateway)")
                self.assertIsNone(compatible.model_provider_label)
                self.assertEqual(format_model_display_label("Claude Sonnet 4.5 (2025-09-29)"), "Claude Sonnet 4.5 (2025-09-29)")
                with (
                    mock.patch.dict(
                        model_limits._models_dev_provider_snapshots,
                        {
                            "openai": {"models": {"gpt-6.2-sol": {"name": "GPT-6.2 Sol"}}},
                            "anthropic": {"models": {"claude-opus-4-6": {"name": "Claude Opus 4.6"}}},
                            "amazon-bedrock": {"models": {"claude-opus-4-6": {"name": "Claude Opus 4.6 (AWS Bedrock)"}}},
                        },
                        clear=True,
                    ),
                    mock.patch.dict(
                        model_limits._model_display_names_cache,
                        {"claude-opus-4-6": "Claude Opus 4.6 (AWS Bedrock)"},
                        clear=True,
                    ),
                    mock.patch.dict(
                        model_limits._model_family_labels_cache,
                        {"phonellm-mini-alpha": "phonellm-mini"},
                        clear=True,
                    ),
                    mock.patch.dict(
                        model_limits._model_freshness_cache,
                        {"phonellm-mini-alpha": 1792022400},
                        clear=True,
                    ),
                ):
                    cached_codex = model_limits.resolve_model_presentation("openai_codex", "gpt-6.2-sol")
                    self.assertEqual(cached_codex.friendly_name, "GPT 6.2 Sol")
                    cached_claude = model_limits.resolve_model_presentation("claude_code", "claude-opus-4-6")
                    self.assertEqual(cached_claude.friendly_name, "Claude Opus 4.6")
                    self.assertNotIn("Bedrock", cached_claude.selector_label)
                    no_fuzzy = model_limits.resolve_model_presentation("openrouter", "vendor/alpha", "Alpha")
                    self.assertEqual(no_fuzzy.friendly_name, "Vendor Alpha")
                    self.assertIsNone(no_fuzzy.freshness_rank)
        finally:
            model_limits.invalidate_cache()


if __name__ == "__main__":
    unittest.main()
