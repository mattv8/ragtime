"""Offline admission tests for automatic source refreshes."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

from ragtime.git_webhooks.repository import GitWebhookRepository, build_stored_git_index_config
from ragtime.indexer import llm_exclusions
from ragtime.indexer.models import OcrMode, PdmIndexStatus, ToolType, VectorStoreType
from ragtime.pdm_automation.service import PdmAutomationService


class AutomaticSearchPolicyTests(unittest.IsolatedAsyncioTestCase):
    def test_webhook_restores_storage_without_replaying_manual_adoption(self) -> None:
        row = SimpleNamespace(
            id="git-id",
            name="engineering",
            source="https://example.invalid/docs.git",
            webhookId="hook",
            webhookSecret="fixture",
            vectorStoreType="pgvector",
            configSnapshot={"search_mode": "text", "adopt_search_settings": True, "enable_ocr": True},
        )
        with mock.patch("ragtime.git_webhooks.repository.decrypt_secret", return_value="fixture"):
            target = GitWebhookRepository()._index_target_from_row(row)
        config = build_stored_git_index_config(name=row.name, description=None, config_snapshot=target.config_snapshot)
        self.assertEqual(config.vector_store_type, VectorStoreType.PGVECTOR)
        self.assertEqual(config.search_mode, "text")
        self.assertFalse(config.adopt_search_settings)
        self.assertEqual(config.ocr_mode, OcrMode.TESSERACT)
        self.assertNotIn("vector_store_type", row.configSnapshot)

    def test_webhook_keeps_legacy_mode_absent_and_restores_snapshot_backend(self) -> None:
        config = build_stored_git_index_config(name="legacy", description=None, config_snapshot={"vector_store_type": "pgvector"})
        self.assertEqual(config.vector_store_type, VectorStoreType.PGVECTOR)
        self.assertIsNone(config.search_mode)
        self.assertFalse(config.adopt_search_settings)

    async def test_automatic_pdm_text_job_admits_and_finishes_without_vector_preflight(self) -> None:
        config = {"host": "fixture", "database": "vault", "user": "reader", "search_mode": "text"}
        tool = SimpleNamespace(name="PDM", enabled=True, tool_type=ToolType.SOLIDWORKS_PDM, connection_config=config)
        tools = SimpleNamespace(get_tool_config=mock.AsyncMock(return_value=tool))
        repo = SimpleNamespace(
            clear_schedule_pending=mock.AsyncMock(),
            ready_generation=mock.AsyncMock(return_value=4),
            claim_for_admission=mock.AsyncMock(return_value=4),
            consume_preflight_failure=mock.AsyncMock(),
            finish_job=mock.AsyncMock(),
        )
        job = SimpleNamespace(id="job", status=PdmIndexStatus.COMPLETED)
        transaction = object()

        async def trigger(tool_id, connection_config, *, full_reindex, tool_name, admission_hook):
            self.assertEqual((tool_id, connection_config["search_mode"], full_reindex), ("pdm", "text", False))
            return job if await admission_hook(transaction, job) else None

        indexer = SimpleNamespace(trigger_index=trigger, get_job_status=mock.AsyncMock(return_value=job))
        service = PdmAutomationService(repo=repo, tools=tools, indexer=indexer)
        with mock.patch("ragtime.indexer.vector_utils.get_db", side_effect=AssertionError("unexpected vector preflight")) as vector_db:
            await service._dispatch_tool("pdm")
            await asyncio.gather(*service._monitor_tasks)
        vector_db.assert_not_called()
        repo.claim_for_admission.assert_awaited_once_with(transaction, "pdm", "job")
        repo.finish_job.assert_awaited_once_with("pdm", "job", True, None)
        repo.consume_preflight_failure.assert_not_called()


class AnalysisExclusionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.files = {".exe": {"file_count": 1}, ".txt": {"file_count": 3}}
        self.settings = {
            "search_mode": "hybrid",
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "llm_provider": "openai",
            "llm_model": "gpt-4o-mini",
            "openai_api_key": "fixture",
            "anthropic_api_key": "fixture",
        }
        self.load = self.enterContext(mock.patch.object(llm_exclusions, "get_app_settings", return_value=self.settings))
        self.openai = self.enterContext(mock.patch.object(llm_exclusions, "_get_llm_exclusions_openai", side_effect=AssertionError("unexpected chat call")))
        self.anthropic = self.enterContext(
            mock.patch.object(llm_exclusions, "_get_llm_exclusions_anthropic", side_effect=AssertionError("unexpected chat call"))
        )
        self.enterContext(mock.patch("socket.socket.connect", side_effect=AssertionError("unexpected network access")))

    async def test_default_preview_and_text_analysis_do_not_load_chat_settings(self) -> None:
        self.assertEqual(await llm_exclusions.get_smart_exclusion_suggestions(self.files), (["**/*.exe"], False))
        self.assertEqual(await llm_exclusions.get_smart_exclusion_suggestions(self.files, search_mode="text"), (["**/*.exe"], False))
        self.load.assert_not_awaited()

    async def test_explicit_hybrid_analysis_stays_local_for_builtin_or_ambiguous_settings(self) -> None:
        for chat in ("openai", "anthropic"):
            for overrides in (
                {"embedding_provider": "builtin"},
                {"embedding_provider": "ollama"},
                {"embedding_provider": "unknown"},
                {"embedding_provider": ""},
                {"embedding_model": ""},
                {"search_mode": "text"},
                {"search_mode": ""},
            ):
                with self.subTest(chat=chat, overrides=overrides):
                    self.load.return_value = {**self.settings, "llm_provider": chat, **overrides}
                    result = await llm_exclusions.get_smart_exclusion_suggestions(self.files, search_mode="hybrid")
                    self.assertEqual(result, (["**/*.exe"], False))
        self.openai.assert_not_awaited()
        self.anthropic.assert_not_awaited()

    async def test_explicit_external_hybrid_preserves_optional_suggestions_and_document_safeguards(self) -> None:
        for chat, call in (("openai", self.openai), ("anthropic", self.anthropic)):
            with self.subTest(chat=chat):
                self.settings["llm_provider"] = chat
                call.side_effect = None
                call.return_value = llm_exclusions.ExclusionAnalysis(
                    suggested_patterns=[
                        llm_exclusions.ExclusionSuggestion(pattern=pattern, reason="generated", category="generated")
                        for pattern in ("**/vendor/**", "**/*.txt")
                    ],
                    reasoning_summary="synthetic",
                )
                result = await llm_exclusions.get_smart_exclusion_suggestions(self.files, "example", search_mode="hybrid")
                self.assertEqual(result, (["**/vendor/**"], True))
                call.assert_awaited_once()
