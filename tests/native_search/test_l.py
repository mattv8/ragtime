import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from ragtime.indexer import pdm_service as pdm
from ragtime.indexer.models import AppSettings, PdmDocumentStateModel, PdmIndexJob, PdmIndexStatus, ToolConfig, ToolType
from ragtime.indexer.pdm_source import PdmBomChild, PdmConfigurationRef, PdmDocumentRecord
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchScope
from ragtime.search.job_intent import JobIntentError, load_retry_intent
from ragtime.search.policy import policy_from_settings
from ragtime.search.retrieval import SearchResult, server
from ragtime.search.storage import SearchStore
from ragtime.solidworks import pdm_link

SCOPE = SearchScope("pdm", "tool")
TEXT = SearchPolicy("text", "", "", 0, "pgvector")
ACTIVE = SearchGeneration(SCOPE, "published", TEXT)


def _hit(doc_id: int, extension: str) -> SearchHit:
    state = PdmDocumentStateModel(document_id=doc_id, filename=f"Gear.{extension}", document_type=extension, target_revision=3, folder_paths=["\\Parts"])
    record = pdm._pdm_record(state, state.to_embedding_text(), "Parts")
    return SearchHit(SCOPE, record, 1.0, "text")


class PdmRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.db = MagicMock()
        self.tx = AsyncMock()
        self.db.tx.return_value.__aenter__.return_value = self.tx
        self.tx.query_raw.return_value = []
        self.db.pdmindexjob.find_unique = AsyncMock()
        self.config: dict = {"host": "example.invalid", "user": "fixture", "password": "fixture-password", "database": "Parts"}
        self.tool = ToolConfig(id="tool", name="Parts", tool_type=ToolType.SOLIDWORKS_PDM, connection_config=self.config)
        self.config = self.tool.connection_config
        self.settings = AppSettings(search_mode="hybrid", embedding_provider="openai", embedding_model="text-embedding-3-small")
        self.active = SearchGeneration(SCOPE, "prior", policy_from_settings(self.settings, dimension=1536))
        self.enterContext(patch.object(pdm, "get_db", return_value=self.db))
        self.enterContext(patch("ragtime.search.job_intent.get_db", return_value=self.db))
        self.enterContext(patch.object(pdm.repository, "get_tool_config", return_value=self.tool))
        self.enterContext(patch.object(pdm.repository, "get_settings", return_value=self.settings))
        self.enterContext(patch.object(SearchStore, "active", return_value=self.active))

    async def _admit(self, *, full: bool, status: str) -> dict:
        service = pdm.PdmIndexerService()
        hook = None if full else AsyncMock(return_value=True)
        with patch.object(service, "_process_index"):
            job = await service.trigger_index(
                "tool", self.config, full_reindex=full, admission_hook=hook, search_mode="text" if full else None, adopt_search_settings=full
            )
            await service._running_tasks[job.id]
        if hook:
            hook.assert_awaited_once_with(self.tx, job)
        data = self.tx.pdmindexjob.create.await_args_list[0].kwargs["data"]
        self.assertIn("searchIntent", data)
        payload = json.loads(json.dumps(data["searchIntent"].data))
        self.assertNotIn("fixture-password", json.dumps(payload))
        self.assertNotIn("example.invalid", json.dumps(payload))
        self.db.pdmindexjob.find_unique.return_value = SimpleNamespace(toolConfigId="tool", status=status, searchIntent=payload)
        return payload

    async def test_fresh_retry_replays_failed_text_adoption_without_provider(self) -> None:
        original = await self._admit(full=True, status="failed")
        service = pdm.PdmIndexerService()
        record = PdmDocumentRecord(7, "Gear.SLDASM", 4, [], [], {}, [], False, False)

        async def batches(**kwargs):
            yield [record]

        self.db.execute_raw = AsyncMock(return_value=1)
        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(pdm, "get_external_embedding_dimension", side_effect=AssertionError("unexpected probe")) as probe,
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")) as provider,
            patch.object(SearchStore, "begin", return_value=ACTIVE) as begin,
            patch.object(SearchStore, "stage") as stage,
            patch.object(SearchStore, "publish") as publish,
            patch.object(SearchStore, "abort"),
        ):
            retry = await service.retry_job("failed-job")
            assert retry is not None
            await service._running_tasks[retry.id]
        self.assertEqual(retry.status, PdmIndexStatus.COMPLETED, retry.error_message)
        self.assertEqual(self.tx.pdmindexjob.create.await_args_list[1].kwargs["data"]["searchIntent"].data, original)
        begin.assert_awaited_once_with(SCOPE, TEXT, rebuild=True)
        stage.assert_awaited_once()
        publish.assert_awaited_once()
        probe.assert_not_awaited()
        provider.assert_not_awaited()

    async def test_cancelled_automatic_retry_stays_incremental(self) -> None:
        original = await self._admit(full=False, status="cancelled")
        service = pdm.PdmIndexerService()
        with patch.object(service, "_process_index") as worker:
            retry = await service.retry_job("cancelled-job")
            assert retry is not None
            await service._running_tasks[retry.id]
        intent = worker.await_args_list[0].kwargs["intent"]
        self.assertFalse(intent.full_reindex)
        self.assertFalse(intent.adopt_search_settings)
        self.assertEqual(intent.model_dump(mode="json"), original)

    async def test_unknown_or_malformed_retry_cannot_create_a_job(self) -> None:
        service = pdm.PdmIndexerService()
        for row in (
            SimpleNamespace(status="failed", toolConfigId="tool", searchIntent=None),
            SimpleNamespace(status="cancelled", toolConfigId="tool", searchIntent={"full_reindex": True}),
            SimpleNamespace(status="failed", toolConfigId=None),
        ):
            self.db.pdmindexjob.find_unique.return_value = row
            with self.assertRaises(JobIntentError):
                await service.retry_job("unknown-intent")
        self.tx.pdmindexjob.create.assert_not_awaited()
        self.db.tx.assert_not_called()

    async def test_retry_rejects_active_job_and_changed_filters(self) -> None:
        await self._admit(full=True, status="failed")
        service = pdm.PdmIndexerService()
        self.tx.query_raw.return_value = [{"id": "other", "status": "pending", "index_name": "pdm_parts"}]
        with self.assertRaises(JobIntentError):
            await service.retry_job("prior")
        self.tx.query_raw.return_value = []
        self.config["file_extensions"] = ["SLDDRW"]
        with self.assertRaises(JobIntentError):
            await service.retry_job("prior")
        self.tx.pdmindexjob.create.assert_awaited_once()

    async def test_worker_revalidates_after_slow_source_read_before_vector_setup(self) -> None:
        await self._admit(full=False, status="cancelled")
        intent = load_retry_intent(self.db.pdmindexjob.find_unique.return_value, SCOPE)
        service = pdm.PdmIndexerService()
        job = PdmIndexJob(id="prior", tool_config_id="tool", index_name="pdm_parts")

        async def count(config):
            self.assertEqual(config.database, "Parts")
            self.tool.enabled = False
            return 1

        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", side_effect=count) as counted,
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")) as provider,
            patch.object(SearchStore, "begin") as begin,
            patch.object(service, "extract_documents_batched", side_effect=AssertionError("unexpected extraction")) as extract,
        ):
            await service._process_index(job, {"database": "wrong"}, True, intent=intent)
        counted.assert_awaited_once()
        self.assertEqual(job.status, PdmIndexStatus.FAILED)
        self.assertEqual(job.error_message, str(JobIntentError()))
        provider.assert_not_awaited()
        begin.assert_not_awaited()
        extract.assert_not_called()

    async def _refresh_with_global_text_and_saved_hybrid(self, inventory: list[dict]) -> tuple[PdmIndexJob, AsyncMock]:
        self.settings.search_mode = "text"
        self.config["search_mode"] = "hybrid"
        self.db.query_raw = AsyncMock(return_value=inventory)
        self.db.execute_raw = AsyncMock(return_value=1)
        self.tx.execute_raw.return_value = 1
        service = pdm.PdmIndexerService()

        async def batches(**kwargs):
            yield [PdmDocumentRecord(7, "Gear.SLDASM", 4, [], [], {}, [], False, False)]

        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(pdm, "get_external_embedding_dimension", side_effect=AssertionError("unexpected probe")) as probe,
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")) as provider,
            patch.object(SearchStore, "active", return_value=None),
            patch.object(SearchStore, "begin", return_value=ACTIVE) as begin,
            patch.object(SearchStore, "stage"),
            patch.object(SearchStore, "publish") as publish,
            patch.object(SearchStore, "abort"),
        ):
            job = await service.trigger_index("tool", self.config)
            await service._running_tasks[job.id]
        probe.assert_not_awaited()
        provider.assert_not_awaited()
        self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
        self.assertEqual(publish.await_count, begin.await_count)
        return job, begin

    async def test_new_vault_follows_admitted_text_over_saved_hybrid(self) -> None:
        _, begin = await self._refresh_with_global_text_and_saved_hybrid([])
        begin.assert_awaited_once_with(SCOPE, TEXT, rebuild=False)

    async def test_legacy_vault_stays_legacy_and_keeps_untouched_documents(self) -> None:
        job, begin = await self._refresh_with_global_text_and_saved_hybrid([{"index_name": "pdm_legacy"}])
        begin.assert_not_awaited()
        staging = f"pdm:staging:{job.id}"
        statements = [call.args for call in self.tx.execute_raw.await_args_list]
        deletes = [args for args in statements if args[0].startswith("DELETE")]
        self.assertEqual(len(deletes), 3)
        for query, *names in deletes:
            self.assertIn("document_id IN", query)
            self.assertEqual(names, ["pdm_legacy", staging])
        self.assertIn(("UPDATE pdm_document_state SET index_name = $1 WHERE index_name = $2", "pdm_legacy", staging), statements)

    async def test_plain_full_reindex_under_global_text_preserves_unchanged_vectors(self) -> None:
        service = pdm.PdmIndexerService()
        unchanged = PdmDocumentRecord(1, "Same.SLDPRT", 1, [], [], {}, [], False, False)
        changed_before = PdmDocumentRecord(2, "Edit.SLDPRT", 1, [], [], {}, [], False, False)
        changed_after = PdmDocumentRecord(2, "Edit.SLDPRT", 2, [], [], {}, [], False, False)
        unchanged_hash = service._state_from_record(unchanged, {}, {}).compute_metadata_hash()
        changed_hash = service._state_from_record(changed_before, {}, {}).compute_metadata_hash()
        prior_rows = [
            {"document_id": 1, "metadata_hash": unchanged_hash},
            {"document_id": 2, "metadata_hash": changed_hash},
            {"document_id": 3, "metadata_hash": "removed-hash"},
        ]
        builtin_policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
        cases = (
            ("external", self.active, "pdm_tool"),
            ("builtin", SearchGeneration(SCOPE, "prior", builtin_policy), "pdm_tool"),
            ("legacy", None, "pdm_legacy"),
        )
        for label, active_gen, expected_index in cases:
            with self.subTest(case=label):
                self.settings.search_mode = "text"
                self.tx.execute_raw.reset_mock()
                self.tx.execute_raw.return_value = 1
                self.db.execute_raw = AsyncMock(return_value=1)

                async def query(sql: str, *args: object, _rows: list[dict] = prior_rows, _legacy: bool = active_gen is None) -> list[dict]:
                    if "state_json->>'_vault'" in sql:
                        return [{"vault": "Parts"}]
                    if "metadata_hash FROM pdm_document_metadata" in sql:
                        return _rows
                    if _legacy and "UNION ALL" in sql:
                        return [{"index_name": "pdm_legacy"}]
                    return []

                self.db.query_raw = AsyncMock(side_effect=query)

                async def batches(**kwargs: object):
                    yield [unchanged, changed_after]

                async def publish(generation: SearchGeneration, *, before_publish: object, tx: object = None) -> None:
                    await before_publish(self.tx)  # type: ignore[operator]

                with (
                    patch.object(service, "_update_job"),
                    patch.object(service, "_count_documents", return_value=2),
                    patch.object(service, "_get_variable_map", return_value={}),
                    patch.object(service, "extract_documents_batched", batches),
                    patch.object(pdm, "get_external_embedding_dimension", side_effect=AssertionError("unexpected probe")) as probe,
                    patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")) as provider,
                    patch.object(SearchStore, "active", return_value=active_gen),
                    patch.object(SearchStore, "begin", return_value=active_gen or ACTIVE) as begin,
                    patch.object(SearchStore, "stage") as stage,
                    patch.object(SearchStore, "remove") as remove,
                    patch.object(SearchStore, "publish", side_effect=publish),
                    patch.object(SearchStore, "abort"),
                ):
                    job = PdmIndexJob(id=f"full-{label}", tool_config_id="tool", index_name="pdm_parts")
                    await service._process_index(job, self.config, True)
                self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
                probe.assert_not_awaited()
                provider.assert_not_awaited()
                self.assertEqual(job.skipped_documents, 1)
                self.assertEqual(job.processed_documents, 1)
                if active_gen is not None:
                    begin.assert_awaited_once_with(SCOPE, active_gen.policy, rebuild=False)
                    assert stage.await_args is not None
                    staged = stage.await_args.args[1]
                    self.assertEqual([record.path for record in staged], ["2"])
                    if label == "builtin":
                        self.assertIsNone(staged[0].embedding)
                    remove.assert_awaited_once_with(active_gen, ["3"])
                else:
                    begin.assert_not_awaited()
                statements = [call.args for call in self.tx.execute_raw.await_args_list]
                blanket = [args for args in statements if args[0].strip().endswith("WHERE index_name = $1") and args[0].startswith("DELETE")]
                self.assertEqual(blanket, [])
                changed_deletes = [args for args in statements if "document_id IN (SELECT document_id FROM pdm_document_metadata" in args[0]]
                removed_deletes = [args for args in statements if "jsonb_array_elements_text" in args[0]]
                self.assertEqual(len(changed_deletes), 3)
                self.assertEqual(len(removed_deletes), 3)
                for args in changed_deletes:
                    self.assertEqual(args[1], expected_index)
                for args in removed_deletes:
                    self.assertEqual(args[1], expected_index)
                    self.assertEqual(json.loads(args[2]), [3])

    async def test_cross_vault_plain_full_reindex_under_global_text_clears_old_vault(self) -> None:
        self.settings.search_mode = "text"
        self.tx.execute_raw.return_value = 1
        self.db.execute_raw = AsyncMock(return_value=1)
        service = pdm.PdmIndexerService()
        doc = PdmDocumentRecord(1, "Part.SLDPRT", 1, [], [], {}, [], False, False)

        async def query(sql: str, *args: object) -> list[dict]:
            if "state_json->>'_vault'" in sql:
                return [{"vault": "OldVault"}]
            return []

        self.db.query_raw = AsyncMock(side_effect=query)

        async def batches(**kwargs: object):
            yield [doc]

        async def publish(generation: SearchGeneration, *, before_publish: object, tx: object = None) -> None:
            await before_publish(self.tx)  # type: ignore[operator]

        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")),
            patch.object(SearchStore, "begin", return_value=self.active) as begin,
            patch.object(SearchStore, "stage"),
            patch.object(SearchStore, "publish", side_effect=publish),
            patch.object(SearchStore, "abort"),
        ):
            job = PdmIndexJob(id="cross-vault", tool_config_id="tool", index_name="pdm_parts")
            await service._process_index(job, self.config, True)
        self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
        begin.assert_awaited_once_with(SCOPE, self.active.policy, rebuild=True)
        blanket = [call.args for call in self.tx.execute_raw.await_args_list if call.args[0] == "DELETE FROM pdm_embeddings WHERE index_name = $1"]
        self.assertEqual(blanket, [("DELETE FROM pdm_embeddings WHERE index_name = $1", "pdm_tool")])

    async def test_explicit_text_adoption_drops_all_vectors(self) -> None:
        self.settings.search_mode = "text"
        self.tx.execute_raw.return_value = 1
        self.db.execute_raw = AsyncMock(return_value=1)
        self.db.query_raw = AsyncMock(return_value=[{"vault": "Parts"}])
        service = pdm.PdmIndexerService()
        doc = PdmDocumentRecord(1, "Part.SLDPRT", 1, [], [], {}, [], False, False)

        async def batches(**kwargs: object):
            yield [doc]

        async def publish(generation: SearchGeneration, *, before_publish: object, tx: object = None) -> None:
            await before_publish(self.tx)  # type: ignore[operator]

        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(pdm, "get_external_embedding_dimension", side_effect=AssertionError("unexpected probe")),
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")),
            patch.object(SearchStore, "begin", return_value=ACTIVE) as begin,
            patch.object(SearchStore, "stage"),
            patch.object(SearchStore, "publish", side_effect=publish),
            patch.object(SearchStore, "abort"),
        ):
            job = PdmIndexJob(id="adopt-text", tool_config_id="tool", index_name="pdm_parts")
            await service._process_index(job, self.config, True, search_mode="text", adopt_search_settings=True)
        self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
        begin.assert_awaited_once_with(SCOPE, TEXT, rebuild=True)
        blanket = [call.args for call in self.tx.execute_raw.await_args_list if call.args[0] == "DELETE FROM pdm_embeddings WHERE index_name = $1"]
        self.assertEqual(blanket, [("DELETE FROM pdm_embeddings WHERE index_name = $1", "pdm_tool")])

    async def test_empty_vault_plain_full_reindex_under_global_text_removes_prior_docs(self) -> None:
        self.settings.search_mode = "text"
        self.tx.execute_raw.return_value = 0
        self.db.execute_raw = AsyncMock(return_value=0)
        service = pdm.PdmIndexerService()

        async def query(sql: str, *args: object) -> list[dict]:
            if "state_json->>'_vault'" in sql:
                return [{"vault": "Parts"}]
            if "metadata_hash FROM pdm_document_metadata" in sql:
                return [{"document_id": 1, "metadata_hash": "h1"}, {"document_id": 2, "metadata_hash": "h2"}]
            return []

        self.db.query_raw = AsyncMock(side_effect=query)

        async def publish(generation: SearchGeneration, *, before_publish: object, tx: object = None) -> None:
            await before_publish(self.tx)  # type: ignore[operator]

        async def empty_batches(**kwargs: object):
            if False:
                yield []

        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=0),
            patch.object(service, "extract_documents_batched", empty_batches),
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")),
            patch.object(SearchStore, "begin", return_value=self.active) as begin,
            patch.object(SearchStore, "remove") as remove,
            patch.object(SearchStore, "publish", side_effect=publish),
            patch.object(SearchStore, "abort"),
        ):
            job = PdmIndexJob(id="empty-full", tool_config_id="tool", index_name="pdm_parts")
            await service._process_index(job, self.config, True)
        self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
        begin.assert_awaited_once_with(SCOPE, self.active.policy, rebuild=False)
        remove.assert_awaited_once_with(self.active, ["1", "2"])
        removed_deletes = [call.args for call in self.tx.execute_raw.await_args_list if "jsonb_array_elements_text" in call.args[0]]
        self.assertEqual(len(removed_deletes), 3)
        for args in removed_deletes:
            self.assertEqual(json.loads(args[2]), [1, 2])

    async def test_repointed_vault_inside_publish_tx_blocks_promotion(self) -> None:
        self.settings.search_mode = "text"
        payload = await self._admit(full=True, status="failed")
        self.tx.execute_raw.reset_mock()
        intent = load_retry_intent(SimpleNamespace(toolConfigId="tool", searchIntent=payload), SCOPE)
        self.db.query_raw = AsyncMock(return_value=[{"vault": "Parts"}])
        self.db.execute_raw = AsyncMock(return_value=1)
        service = pdm.PdmIndexerService()
        doc = PdmDocumentRecord(7, "Gear.SLDASM", 4, [], [], {}, [], False, False)

        async def batches(**kwargs: object):
            yield [doc]

        async def publish(generation: SearchGeneration, *, before_publish: object, tx: object = None) -> None:
            self.config["database"] = "OtherVault"
            await before_publish(self.tx)  # type: ignore[operator]

        with (
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(service, "_external_embeddings", side_effect=AssertionError("unexpected provider")),
            patch.object(SearchStore, "begin", return_value=ACTIVE),
            patch.object(SearchStore, "stage"),
            patch.object(SearchStore, "publish", side_effect=publish),
            patch.object(SearchStore, "abort"),
            patch.object(pdm.repository, "get_tool_config", wraps=pdm.repository.get_tool_config) as get_tool,
        ):
            job = PdmIndexJob(id="race-pdm", tool_config_id="tool", index_name="pdm_parts")
            await service._process_index(job, self.config, True, intent=intent)
        self.assertEqual(job.status, PdmIndexStatus.FAILED)
        self.assertEqual(job.error_message, str(JobIntentError()))
        get_tool.assert_awaited_with("tool", tx=self.tx)
        self.tx.execute_raw.assert_not_awaited()


class PdmNativeTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_job_stages_checked_in_state_without_vector_setup(self) -> None:
        service = pdm.PdmIndexerService()
        job = PdmIndexJob(id="job", tool_config_id="tool", index_name="pdm_parts")
        record = PdmDocumentRecord(7, "Gear.SLDASM", 4, ["\\Parts"], [PdmConfigurationRef(1, "Steel")], {}, [PdmBomChild(8, "Pin.SLDPRT", "")], False, True)

        async def batches(**kwargs):
            yield [record]

        db = AsyncMock()
        db.query_raw.return_value = []
        db.execute_raw.return_value = 1
        settings = SimpleNamespace(search_mode="text", embedding_provider="builtin")
        config = {"host": "example.invalid", "user": "u", "password": "p", "database": "Parts"}

        async def publish(generation, *, before_publish, tx=None):
            await before_publish(db)

        with (
            patch.object(pdm, "get_db", return_value=db),
            patch.object(SearchStore, "begin", return_value=ACTIVE) as begin,
            patch.object(SearchStore, "stage") as stage,
            patch.object(SearchStore, "publish", side_effect=publish),
            patch.object(pdm.repository, "get_settings", return_value=settings),
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(service, "_ensure_pgvector", side_effect=AssertionError("vector setup")) as vector,
            patch.object(service, "_get_embeddings", side_effect=AssertionError("model setup")) as model,
        ):
            await service._process_index(job, config, False)
        self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
        vector.assert_not_awaited()
        model.assert_not_awaited()
        begin.assert_awaited_once_with(SCOPE, TEXT, rebuild=False)
        stage.assert_awaited_once()
        staged = stage.await_args_list[0].args[1][0]
        self.assertEqual((staged.path, staged.ordinal, staged.embedding), ("7", 0, None))
        self.assertIn("Steel", staged.identifiers)
        self.assertEqual(staged.metadata["bom_count"], 1)
        self.assertEqual(job.processed_documents, 1)
        state = next(call for call in db.execute_raw.await_args_list if "INSERT INTO pdm_document_state" in call.args[0])
        self.assertEqual(state.args[2:6], (7, "Gear.SLDASM", "", 4))
        self.assertIn("Pin.SLDPRT", state.args[6])
        self.assertFalse(any("INSERT INTO pdm_embeddings" in call.args[0] for call in db.execute_raw.await_args_list))

    async def test_native_search_and_linked_lookup_recheck_scope_and_vault(self) -> None:
        tool = SimpleNamespace(enabled=True, name="Parts", tool_type="solidworks_pdm", connection_config={"database": "Parts"})
        db = AsyncMock()
        db.query_raw.return_value = [{"vault": "Parts"}]
        link = pdm_link.PdmLink("tool", "Parts", "pdm_tool", "Parts")
        stored = {"enabled": True, "pdm_links": [{"pdm_tool_id": "tool"}]}
        auth = AsyncMock(return_value=True)
        with (
            patch.object(pdm, "get_db", return_value=db),
            patch.object(server, "get_db", return_value=db),
            patch.object(server, "get_app_settings", return_value={"search_mode": "text"}),
            patch.object(pdm.repository, "get_tool_config", return_value=tool),
            patch.object(pdm_link, "load_stored_pdm_settings", return_value=stored),
            patch.object(pdm, "get_pdm_index_summary", return_value={"document_count": 2}),
            patch.object(SearchStore, "active", return_value=ACTIVE),
            patch.object(SearchStore, "candidates", return_value=[_hit(1, "SLDASM"), _hit(2, "SLDPRT")]) as candidates,
            patch.object(pdm, "_search_pdm_rows", side_effect=AssertionError("legacy fallback")) as legacy,
        ):
            text = await pdm.search_pdm_index("gear", "pdm_parts", "SLDPRT", tool_config_id="tool", reauthorize=auth)
            self.assertIn("Gear.SLDPRT", text)
            self.assertNotIn("Gear.SLDASM", text)
            result = await pdm_link.execute_index_operation({}, link, "pdm.search", {"query": "gear", "document_type": "SLDASM"})
            self.assertEqual([item["document_id"] for item in result["items"]], [1])
            self.assertEqual(result["items"][0]["revision"], 3)
            self.assertEqual(result["index"]["vault"], "Parts")
            candidates.return_value = []
            self.assertEqual((await pdm.search_pdm_documents("gear", "pdm_parts", tool_config_id="tool")).items, [])
            auth.return_value = False
            denied = await pdm.search_pdm_index("gear", "pdm_parts", tool_config_id="tool", reauthorize=auth)
            self.assertNotIn("Gear", denied)
            db.query_raw.return_value = [{"vault": "Other"}]
            with self.assertRaises(ValueError):
                await pdm_link.execute_index_operation({}, link, "pdm.lookup", {"document_id": 1})
        legacy.assert_not_awaited()
        auth.assert_awaited_with(SCOPE)
        self.assertTrue(all(call.kwargs["embedding"] is None for call in candidates.await_args_list))

    async def test_delta_removes_vectors_only_for_replaced_ids_and_rejects_incomplete_state(self) -> None:
        tx = AsyncMock()
        tx.execute_raw.return_value = 1
        await pdm._promote_snapshot(tx, "staged", "pdm_tool", False, 1)
        deletes = [call for call in tx.execute_raw.await_args_list if call.args[0].startswith("DELETE")]
        self.assertEqual(len(deletes), 3)
        for call in deletes:
            self.assertIn("document_id IN", call.args[0])
            self.assertEqual(call.args[1:], ("pdm_tool", "staged"))
        with self.assertRaises(RuntimeError):
            await pdm._promote_snapshot(tx, "staged", "pdm_tool", True, 2)

    async def test_empty_scan_only_clears_on_full_rebuild_without_external_provider(self) -> None:
        service = pdm.PdmIndexerService()
        settings = SimpleNamespace(search_mode="hybrid", embedding_provider="openai", embedding_model="text-embedding-3-small", model_dump=lambda: {})
        policy = policy_from_settings(settings, dimension=1536)
        active = SearchGeneration(SCOPE, "live", policy)
        pending = SearchGeneration(SCOPE, "empty", policy)
        config = {"host": "example.invalid", "user": "u", "database": "Parts", "file_extensions": ["SLDDRW"]}
        db = AsyncMock()
        db.query_raw.return_value = [{"vault": "Parts"}]
        db.execute_raw.return_value = 0

        async def publish(generation, *, before_publish):
            self.assertEqual(generation, pending)
            await before_publish(db)

        with (
            patch.object(pdm, "get_db", return_value=db),
            patch.object(pdm.repository, "get_settings", return_value=settings),
            patch.object(SearchStore, "active", return_value=active),
            patch.object(SearchStore, "begin", return_value=pending) as begin,
            patch.object(SearchStore, "publish", side_effect=publish) as commit,
            patch.object(SearchStore, "abort"),
            patch.object(service, "_update_job"),
            patch.object(pdm.PdmSqlSource, "_count_documents_sync", return_value=0) as count,
            patch.object(service, "_external_embeddings", side_effect=RuntimeError("provider offline")) as setup,
        ):
            for full in (False, True):
                job = PdmIndexJob(id=f"job-{full}", tool_config_id="tool", index_name="pdm_parts")
                await service._process_index(job, config, full)
                self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
                if not full:
                    begin.assert_not_awaited()
                    db.execute_raw.assert_not_awaited()
        count.assert_called_with(None, "d.Filename LIKE '%SLDDRW'", " AND d.Deleted = 0")
        setup.assert_not_awaited()
        begin.assert_awaited_once_with(SCOPE, policy, rebuild=True)
        commit.assert_awaited_once()
        deletes = [call.args for call in db.execute_raw.await_args_list if call.args[0].startswith("DELETE")]
        for table in ("pdm_document_state", "pdm_document_metadata", "pdm_embeddings"):
            self.assertIn((f"DELETE FROM {table} WHERE index_name = $1", "pdm_tool"), deletes)

    async def test_cancelled_full_adoption_leaves_legacy_snapshot_in_place(self) -> None:
        service = pdm.PdmIndexerService()
        job = PdmIndexJob(id="job", tool_config_id="tool", index_name="pdm_parts")
        db = AsyncMock()
        db.query_raw.return_value = [{"index_name": "pdm_parts"}]
        config = {"host": "example.invalid", "user": "u", "password": "p", "database": "Parts"}

        async def batches(**kwargs):
            yield [PdmDocumentRecord(7, "Gear.SLDASM", 4, [], [], {}, [], False, False)]

        async def cancel(*args):
            service._cancellation_flags[job.id] = True

        with (
            patch.object(pdm, "get_db", return_value=db),
            patch.object(pdm.repository, "get_settings", return_value=SimpleNamespace(search_mode="text")),
            patch.object(SearchStore, "active", return_value=None),
            patch.object(SearchStore, "begin", return_value=ACTIVE) as begin,
            patch.object(SearchStore, "stage", side_effect=cancel),
            patch.object(SearchStore, "publish") as publish,
            patch.object(SearchStore, "abort") as abort,
            patch.object(service, "_update_job"),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
        ):
            await service._process_index(job, config, True, search_mode="text", adopt_search_settings=True)
        self.assertEqual(job.status, PdmIndexStatus.CANCELLED)
        begin.assert_awaited_once_with(SCOPE, TEXT, rebuild=True)
        publish.assert_not_awaited()
        abort.assert_awaited_once_with(ACTIVE)
        for call in db.execute_raw.await_args_list:
            self.assertNotIn("pdm_parts", call.args)
            self.assertNotIn("pdm_tool", call.args)

    async def test_unchanged_hybrid_only_repairs_missing_embeddings(self) -> None:
        active = SearchGeneration(SCOPE, "live", SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "bound"))
        service = pdm.PdmIndexerService()
        record = PdmDocumentRecord(7, "Gear.SLDASM", 4, [], [], {}, [], False, False)
        state = service._state_from_record(record, {}, {})
        db = AsyncMock()
        db.query_raw.return_value = [{"vault": "Parts"}]
        config = {"host": "example.invalid", "user": "u", "password": "p", "database": "Parts"}
        writer = AsyncMock()
        writer.__aenter__.return_value = writer

        async def batches(**kwargs):
            yield [record]

        with (
            patch.object(pdm, "get_db", return_value=db),
            patch.object(pdm.repository, "get_settings", return_value=SimpleNamespace(search_mode="hybrid", embedding_provider="builtin")),
            patch.object(SearchStore, "active", return_value=active),
            patch.object(SearchStore, "missing_embeddings", side_effect=[[], [_hit(7, "SLDASM").record]]) as missing,
            patch.object(service, "_get_stored_hashes", return_value={7: state.compute_metadata_hash()}),
            patch.object(service, "_count_documents", return_value=1),
            patch.object(service, "_get_variable_map", return_value={}),
            patch.object(service, "extract_documents_batched", batches),
            patch.object(service, "_update_job"),
            patch.object(pdm, "begin_index", return_value=writer) as begin,
        ):
            for job_id in ("complete", "incomplete"):
                job = PdmIndexJob(id=job_id, tool_config_id="tool", index_name="pdm_parts")
                await service._process_index(job, config, False)
                self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
                self.assertEqual(job.skipped_documents, 1)
                if job_id == "complete":
                    begin.assert_not_awaited()
        missing.assert_awaited_with(active, limit=1)
        begin.assert_awaited_once()
        writer.stage.assert_not_awaited()
        writer.publish.assert_awaited_once_with()
        db.execute_raw.assert_not_awaited()

    async def test_partial_coverage_warns_once_only_for_authorized_hybrid_search(self) -> None:
        generation = SearchGeneration(SCOPE, "live", SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "bound"))
        access = pdm._PdmAccess(SCOPE, "pdm_tool", "Parts", generation, None)
        hits = (_hit(1, "SLDPRT"), _hit(2, "SLDASM"))
        partial = SearchResult(hits, True, (), coverage={SCOPE: "partial"})
        link = pdm_link.PdmLink("tool", "Parts", "pdm_tool", "Parts")
        with (
            patch.object(pdm, "_access", return_value=access) as load,
            patch.object(pdm._PdmAccess, "allowed", return_value=True) as allowed,
            patch.object(pdm, "search_server", return_value=partial) as search,
            patch.object(pdm, "get_pdm_index_summary", return_value={"document_count": 2}),
        ):
            text = await pdm.search_pdm_index("gear", "pdm_parts", tool_config_id="tool")
            self.assertIn("Gear.SLDPRT", text)
            self.assertEqual(text.lower().count("partial"), 1)
            result = await pdm_link.execute_index_operation({}, link, "pdm.search", {"query": "gear"})
            self.assertEqual(result["note"].lower().count("partial"), 1)
            self.assertNotIn("unavailable", result["note"].lower())
            self.assertIn("checked-in", result["note"])
            self.assertEqual(len(result["items"]), 2)
            search.return_value = SearchResult((), True, (), coverage={SCOPE: "partial"})
            empty = await pdm.search_pdm_index("unknown", "pdm_parts", tool_config_id="tool")
            self.assertIn("partial", empty.lower())
            search.return_value = SearchResult(hits, True, (), coverage={SearchScope("pdm", "restricted"): "partial", SCOPE: "complete"})
            complete = await pdm.search_pdm_index("gear", "pdm_parts", tool_config_id="tool")
            self.assertNotIn("partial", complete.lower())
            search.return_value = partial
            load.return_value = pdm._PdmAccess(SCOPE, "pdm_tool", "Parts", ACTIVE, None)
            self.assertEqual(await pdm.search_pdm_index("gear", "pdm_parts", tool_config_id="tool"), complete)
            load.return_value = access
            allowed.return_value = False
            denied = await pdm.search_pdm_index("gear", "pdm_parts", tool_config_id="tool")
            self.assertNotIn("partial", denied.lower())
            self.assertNotIn("Gear", denied)

    async def test_multiple_partial_vaults_share_one_notice(self) -> None:
        links = [pdm_link.PdmLink(name, name, f"pdm_{name}", name) for name in ("Parts", "Drawings")]

        async def access(tool_config_id, reauthorize):
            scope = SearchScope("pdm", tool_config_id)
            generation = SearchGeneration(scope, "live", SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "bound"))
            return pdm._PdmAccess(scope, f"pdm_{tool_config_id}", tool_config_id, generation, reauthorize)

        async def search(query, *, scopes, **kwargs):
            return SearchResult((), True, (), coverage={scopes[0]: "partial"})

        with (
            patch.object(pdm, "_access", side_effect=access),
            patch.object(pdm._PdmAccess, "allowed", return_value=True),
            patch.object(pdm, "search_server", side_effect=search),
            patch.object(pdm, "get_pdm_index_summary", return_value={}),
        ):
            result = await pdm_link.execute_index_operation({}, links, "pdm.search", {"query": "gear"})
        self.assertEqual(len(result["indexes"]), 2)
        self.assertEqual(result["note"].lower().count("partial"), 1)
        self.assertNotIn("unavailable", result["note"].lower())
        self.assertNotIn("pdm_", result["note"])

    async def test_rare_document_type_is_selected_before_rank_cutoff(self) -> None:
        access = pdm._PdmAccess(SCOPE, "pdm_tool", "Parts", ACTIVE, None)
        ranked = [_hit(i, "SLDPRT") for i in range(201)] + [_hit(201, "SLDDRW")]

        async def search(query, *, scopes, reauthorize, limit, document_type=None, **kwargs):
            self.assertEqual(scopes, [SCOPE])
            self.assertTrue(await reauthorize(SCOPE))
            matches = [hit for hit in ranked if not document_type or hit.record.metadata["document_type"] == document_type]
            return SearchResult(tuple(matches[:limit]), False, ())

        with (
            patch.object(pdm._PdmAccess, "allowed", return_value=True) as allowed,
            patch.object(pdm, "search_server", side_effect=search) as retrieve,
        ):
            result = await pdm._native_rows(access, "gear", "slddrw", 1)
        self.assertEqual([row["document_id"] for row in result.items], [201])
        self.assertEqual(retrieve.await_args_list[0].kwargs["limit"], 1)
        allowed.assert_awaited_once_with(SCOPE)

    async def test_external_candidates_join_only_active_document_paths(self) -> None:
        generation = SearchGeneration(SCOPE, "live", SearchPolicy("hybrid", "external", "model", 2, "pgvector", "bound"))
        access = pdm._PdmAccess(SCOPE, "pdm_tool", "Parts", generation, None)
        hit = _hit(7, "SLDASM")

        async def search(query, **kwargs):
            hits = await kwargs["semantic"](generation, [0.1, 0.2], 20)
            return SearchResult(tuple(hits), True, ())

        with (
            patch.object(pdm, "get_db", return_value=AsyncMock()),
            patch.object(pdm._PdmAccess, "allowed", return_value=True),
            patch.object(pdm, "search_server", side_effect=search),
            patch.object(
                pdm, "search_pgvector_embeddings", return_value=[{"document_id": 7, "similarity": 0.8}, {"document_id": 8, "similarity": 0.7}]
            ) as vectors,
            patch.object(SearchStore, "lookup", return_value=[hit.record]) as lookup,
        ):
            result = await pdm._native_rows(access, "gear", "sldasm", 10)
        lookup.assert_awaited_once_with(generation, [("7", 0), ("8", 0)])
        vectors.assert_awaited_once()
        self.assertEqual(vectors.await_args_list[0].kwargs["extra_where"], "document_type = 'SLDASM'")
        self.assertEqual(vectors.await_args_list[0].kwargs["index_name"], "pdm_tool")
        self.assertEqual([row["document_id"] for row in result.items], [7])
        self.assertFalse(result.semantic_unavailable)

    async def test_legacy_text_and_incompatible_provider_use_snapshot_only(self) -> None:
        settings = {"embedding_provider": "openai", "embedding_model": "text-embedding-3-small", "embedding_dimension": 1536, "embedding_config_hash": "other"}
        row = {"document_id": 7, "state_json": {"document_id": 7, "filename": "Gear.SLDASM"}}
        with (
            patch("ragtime.core.app_settings.get_app_settings", side_effect=[{"search_mode": "text"}, settings]),
            patch.object(pdm, "_lookup_pdm_rows", return_value=[row]),
            patch.object(pdm, "get_embeddings_model", side_effect=AssertionError("unexpected model")) as model,
        ):
            for _ in range(2):
                result = await pdm.search_pdm_index("Gear", "pdm_legacy")
                self.assertIn("Gear.SLDASM", result)
        model.assert_not_awaited()
