"""A retry may replay only the original tool operation, not the latest defaults."""

import json
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from ragtime.indexer import filesystem_service, pdm_service, schema_service
from ragtime.indexer.models import AppSettings, ToolConfig, ToolType
from ragtime.search import job_intent
from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchScope
from ragtime.search.job_intent import JobIntentError, check_source, load_retry_intent, prepare_job, verify_job


class ToolJobIntentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scope = SearchScope("pdm", "tool-1")
        self.tool = ToolConfig(
            id=self.scope.index_id,
            name="Drawings",
            tool_type=ToolType.SOLIDWORKS_PDM,
            connection_config={
                "host": "vault.example.invalid",
                "database": "vault-7",
                "user": "reader",
                "password": "fixture-password",
                "exclude_deleted": True,
            },
        )
        self.settings = AppSettings(
            embedding_provider="ollama",
            embedding_model="local-model",
            ollama_base_url="http://example.invalid:11434",
            embedding_config_hash="raw-private-settings-hash",
        )
        policy = SearchPolicy("hybrid", "ollama", "local-model", 768, "pgvector", "raw-private-policy")
        self.generation = SearchGeneration(self.scope, "published", policy)
        self.tools = self.enterContext(patch.object(job_intent.repository, "get_tool_config", return_value=self.tool))
        self.enterContext(patch.object(job_intent.repository, "get_settings", return_value=self.settings))
        self.enterContext(patch.object(job_intent, "get_db", return_value=object()))
        self.active = self.enterContext(patch.object(job_intent.SearchStore, "active", return_value=self.generation))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network access")))

    async def test_text_adoption_survives_round_trip_without_binding_or_leaking_external_settings(self) -> None:
        original = await prepare_job(self.scope, full_reindex=True, search_mode="text", adopt_search_settings=True)
        self.assertEqual(original.settings.search_mode, "text")
        self.assertEqual(self.settings.search_mode, "hybrid")
        payload = original.intent.model_dump(mode="json")
        encoded = json.dumps(payload)
        for private in ("vault-7", "fixture-password", "example.invalid", "local-model", "raw-private"):
            self.assertNotIn(private, encoded)
        self.assertIsNone(payload["provider_digest"])
        self.settings.embedding_model = "different"
        self.tool.connection_config["password"] = "rotated"
        row = SimpleNamespace(toolConfigId="tool-1", searchIntent=json.loads(encoded))
        replay = await verify_job(load_retry_intent(row, self.scope))
        self.assertTrue(replay.intent.full_reindex)
        self.assertTrue(replay.intent.adopt_search_settings)
        self.assertEqual(replay.settings.search_mode, "text")
        self.assertEqual(replay.connection_config["password"], "rotated")
        self.assertEqual(original.connection_config["password"], "fixture-password")

    async def test_invalid_or_unknown_intent_never_reaches_configuration_or_a_provider(self) -> None:
        saved = (await prepare_job(self.scope, full_reindex=False)).intent.model_dump(mode="json")
        self.tools.reset_mock()
        payloads: tuple[Any, ...] = (
            None,
            {},
            "not JSON",
            saved | {"full_reindex": "false"},
            saved | {"secret": "fixture-password"},
            saved | {"source": "filesystem"},
        )
        for payload in payloads:
            with self.subTest(payload=type(payload)), self.assertRaises(JobIntentError) as failure:
                load_retry_intent(SimpleNamespace(toolConfigId="tool-1", searchIntent=payload), self.scope)
            self.assertNotIn("fixture-password", str(failure.exception))
            self.assertIn("rebuild", str(failure.exception).lower())
        with self.assertRaises(JobIntentError):
            load_retry_intent(SimpleNamespace(toolConfigId="tool-2", searchIntent=saved), self.scope)
        self.tools.assert_not_awaited()

    async def test_changed_source_filters_tool_owner_or_generation_block_replay(self) -> None:
        original = await prepare_job(self.scope, full_reindex=False)
        self.assertFalse(original.intent.full_reindex)
        for change in ({"exclude_deleted": False}, {"file_extensions": ["SLDDRW"]}, {"database": "other"}, {"max_documents": 1}):
            with self.subTest(change=change), patch.dict(self.tool.connection_config, change), self.assertRaises(JobIntentError):
                await verify_job(original.intent)
        for tool in (
            None,
            self.tool.model_copy(update={"enabled": False}),
            self.tool.model_copy(update={"id": "other"}),
            self.tool.model_copy(update={"tool_type": ToolType.POSTGRES}),
        ):
            self.tools.return_value = tool
            with self.assertRaises(JobIntentError):
                await verify_job(original.intent)
        self.tools.return_value = self.tool
        self.active.return_value = SearchGeneration(self.scope, "newer", self.generation.policy)
        with self.assertRaises(JobIntentError):
            await verify_job(original.intent)
        self.active.return_value = None
        with self.assertRaises(JobIntentError):
            await verify_job(original.intent)

    async def test_hybrid_rejects_provider_change_or_replay_as_full(self) -> None:
        saved = (await prepare_job(self.scope, full_reindex=False)).intent
        self.assertNotIn("example.invalid", saved.model_dump_json())
        with self.assertRaises(JobIntentError):
            await prepare_job(self.scope, full_reindex=True, retry_intent=saved)
        for update in ({"embedding_model": "new"}, {"embedding_provider": "openai"}, {"ollama_base_url": "http://other.invalid"}, {"search_mode": "text"}):
            with self.subTest(update=update), patch.object(job_intent.repository, "get_settings", return_value=self.settings.model_copy(update=update)):
                with self.assertRaises(JobIntentError):
                    await verify_job(saved)

    async def test_first_run_and_active_text_refresh_are_distinct_from_a_new_hybrid_default(self) -> None:
        self.active.return_value = None
        self.tool.connection_config["search_mode"] = "text"
        first = await prepare_job(self.scope, full_reindex=False)
        self.assertEqual(first.intent.effective_mode, "text")
        self.active.return_value = SearchGeneration(self.scope, "new", SearchPolicy("text", "", "", 0, "pgvector"))
        with self.assertRaises(JobIntentError):
            await verify_job(first.intent)
        del self.tool.connection_config["search_mode"]
        refresh = await prepare_job(self.scope, full_reindex=True)
        self.assertFalse(refresh.intent.adopt_search_settings)
        self.assertEqual(refresh.intent.effective_mode, "text")

    async def test_global_text_blocks_saved_hybrid_but_not_an_explicit_request(self) -> None:
        self.active.return_value = None
        self.settings.search_mode = "text"
        self.tool.connection_config["search_mode"] = "hybrid"
        refresh = await prepare_job(self.scope, full_reindex=False)
        self.assertEqual(refresh.intent.effective_mode, "text")
        self.assertEqual(refresh.settings.search_mode, "text")
        self.assertIsNone(refresh.intent.provider_digest)
        requested = await prepare_job(self.scope, full_reindex=True, search_mode="hybrid", adopt_search_settings=True)
        self.assertEqual(requested.intent.effective_mode, "hybrid")
        self.assertIsNotNone(requested.intent.provider_digest)

    async def test_folder_and_schema_sources_bind_path_filter_and_host(self) -> None:
        self.active.return_value = None
        cases: tuple[tuple[str, ToolType, dict[str, Any], dict[str, Any]], ...] = (
            ("filesystem", ToolType.FILESYSTEM_INDEXER, {"base_path": "/docs", "index_name": "docs"}, {"exclude_patterns": ["**/*.md"]}),
            ("filesystem", ToolType.FILESYSTEM_INDEXER, {"base_path": "/docs", "index_name": "docs"}, {"base_path": "/other"}),
            ("schema", ToolType.POSTGRES, {"host": "warehouse.invalid", "database": "sales"}, {"host": "other.invalid"}),
        )
        for source, kind, config, update in cases:
            with self.subTest(source=source, update=update):
                self.tools.return_value = self.tool.model_copy(update={"tool_type": kind, "connection_config": config})
                intent = (await prepare_job(SearchScope(source, "tool-1"), full_reindex=True, search_mode="text")).intent
                config.update(update)
                with self.assertRaises(JobIntentError):
                    await verify_job(intent)

    async def test_publication_check_reads_the_current_tool_in_the_callers_transaction(self) -> None:
        self.active.return_value = None
        tx = object()
        for source, kind, config, change in (
            ("filesystem", ToolType.FILESYSTEM_INDEXER, {"base_path": "/docs", "index_name": "docs"}, {"base_path": "/other"}),
            ("schema", ToolType.POSTGRES, {"host": "warehouse.invalid", "database": "sales"}, {"database": "other"}),
            ("pdm", ToolType.SOLIDWORKS_PDM, {"host": "vault.invalid", "database": "vault"}, {"database": "other"}),
        ):
            with self.subTest(source=source):
                tool = self.tool.model_copy(update={"tool_type": kind, "connection_config": config})
                self.tools.return_value = tool
                intent = (await prepare_job(SearchScope(source, "tool-1"), full_reindex=False)).intent
                self.tools.reset_mock()
                tool.connection_config["password"] = "rotated"
                await check_source(tx, intent)
                self.tools.assert_awaited_once_with("tool-1", tx=tx)
                self.active.reset_mock()
                for current in (None, tool.model_copy(update={"enabled": False}), tool.model_copy(update={"connection_config": config | change})):
                    self.tools.return_value = current
                    with self.assertRaises(JobIntentError):
                        await check_source(tx, intent)
                self.active.assert_not_called()


class ToolRetryRefusalTests(unittest.IsolatedAsyncioTestCase):
    """The real retry methods must refuse a stale choice before they create a job."""

    def setUp(self) -> None:
        self.enterContext(patch.object(job_intent.SearchStore, "active", return_value=None))
        self.enterContext(patch.object(job_intent.repository, "get_settings", side_effect=lambda: self.settings))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network access")))

    async def _retry(self, source: str, *, source_change: dict[str, Any] | None = None, provider_change: dict[str, Any] | None = None) -> AsyncMock:
        self.settings = AppSettings(embedding_provider="ollama", embedding_model="local-model", ollama_base_url="http://example.invalid:11434")
        service: Any
        module, service, kind, config = {
            "filesystem": (
                filesystem_service,
                filesystem_service.FilesystemIndexerService(),
                ToolType.FILESYSTEM_INDEXER,
                {"base_path": "/docs", "index_name": "docs"},
            ),
            "schema": (schema_service, schema_service.SchemaIndexerService(), ToolType.POSTGRES, {"host": "warehouse.invalid", "database": "sales"}),
            "pdm": (pdm_service, pdm_service.PdmIndexerService(), ToolType.SOLIDWORKS_PDM, {"host": "vault.invalid", "database": "vault", "user": "reader"}),
        }[source]
        tool = ToolConfig(id="tool-1", name="Drawings", tool_type=kind, connection_config=config)
        db = MagicMock()
        table = getattr(db, f"{source}indexjob")
        table.create = AsyncMock()
        tx = db.tx.return_value.__aenter__.return_value
        getattr(tx, f"{source}indexjob").create = table.create
        with (
            patch.object(job_intent.repository, "get_tool_config", return_value=tool),
            patch.object(job_intent, "get_db", return_value=db),
            patch.object(module, "get_db", return_value=db),
            patch.object(service, "_process_index", new=AsyncMock()) as worker,
        ):
            saved = (await prepare_job(SearchScope(source, "tool-1"), full_reindex=False)).intent
            row = SimpleNamespace(id="failed-job", status="failed", toolConfigId="tool-1", searchIntent=saved.model_dump(mode="json"))
            table.find_unique = AsyncMock(return_value=row)
            if source_change is None and provider_change is None:
                with patch.object(service, "trigger_index", new=AsyncMock()) as trigger:
                    await service.retry_job("failed-job")
                return trigger
            tool.connection_config.update(source_change or {})
            self.settings = self.settings.model_copy(update=provider_change or {})
            with patch.object(service, "trigger_index", wraps=service.trigger_index) as trigger:
                with self.assertRaises(JobIntentError):
                    await service.retry_job("failed-job")
            table.create.assert_not_called()
            worker.assert_not_called()
            return trigger

    async def test_unchanged_job_reaches_admission(self) -> None:
        for source in ("filesystem", "schema", "pdm"):
            with self.subTest(source=source):
                trigger = await self._retry(source)
                trigger.assert_awaited_once()
                self.assertFalse(trigger.await_args_list[0].kwargs["full_reindex"])

    async def test_source_change_refuses_retry_without_a_new_job(self) -> None:
        for source, change in (("filesystem", {"base_path": "/other"}), ("schema", {"database": "other"}), ("pdm", {"database": "other"})):
            with self.subTest(source=source):
                (await self._retry(source, source_change=change)).assert_not_called()

    async def test_provider_change_refuses_retry_without_a_new_job(self) -> None:
        for source in ("filesystem", "schema", "pdm"):
            for change in ({"embedding_model": "other-model"}, {"ollama_base_url": "http://other.invalid:11434"}):
                with self.subTest(source=source, change=change):
                    (await self._retry(source, provider_change=change)).assert_not_called()
