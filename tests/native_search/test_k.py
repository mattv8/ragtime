import unittest
from types import SimpleNamespace
from unittest import mock

from ragtime.indexer import schema_service as schema
from ragtime.indexer.models import AppSettings, SchemaIndexJob, SchemaIndexStatus, TableSchemaInfo, ToolType
from ragtime.search import job_intent
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import SearchResult, server
from ragtime.search.storage import SearchStore


class NativeSchemaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.service = schema.SchemaIndexerService()
        self.job = SchemaIndexJob(id="job", tool_config_id="tool-1", index_name="schema_orders")
        self.table = TableSchemaInfo(
            table_schema="sales",
            table_name="orders",
            full_name="sales.orders",
            columns=[{"name": "id", "type": "integer"}, {"name": "buyer_id", "type": "integer"}],
            primary_key=["id"],
            foreign_keys=[{"name": "order_buyer", "columns": ["buyer_id"], "references_table": "sales.buyers", "references_columns": ["id"]}],
        )
        self.enterContext(mock.patch.object(self.service, "_update_job"))
        self.enterContext(mock.patch.object(self.service, "test_connection", return_value=(True, None)))
        self.settings = self.enterContext(mock.patch.object(schema.repository, "get_settings", return_value=SimpleNamespace(search_mode="text")))
        self.embeddings = self.enterContext(mock.patch.object(schema, "get_embeddings_model", side_effect=AssertionError))
        self.dimension = self.enterContext(mock.patch.object(schema, "get_external_embedding_dimension", return_value=384))
        self.db = mock.AsyncMock()
        self.db.query_raw.return_value = []
        self.enterContext(mock.patch.object(schema, "get_db", return_value=self.db))
        self.update_hash = self.enterContext(mock.patch.object(self.service, "_update_schema_hash"))
        self.scope = SearchScope("schema", "tool-1")
        self.store = mock.AsyncMock()
        self.store.active.return_value = None
        self.store.begin.side_effect = lambda scope, policy, **kwargs: SearchGeneration(scope, "generation", policy)
        self.enterContext(mock.patch.object(schema, "SearchStore", return_value=self.store))

    def _retry_fixture(self) -> None:
        self.config = {"schema_index_enabled": True, "host": "fixture.invalid", "password": "private-fixture", "database": "sales"}
        tool = SimpleNamespace(id="tool-1", name="Orders", enabled=True, tool_type=ToolType.POSTGRES, connection_config=self.config)
        self.enterContext(mock.patch.object(schema.repository, "get_tool_config", return_value=tool))
        self.enterContext(mock.patch.object(job_intent, "get_db", return_value=self.db))
        self.settings.return_value = AppSettings(embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimensions=1536)
        policy = schema.resolve_policy(self.settings.return_value)
        assert policy is not None
        self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
        self.enterContext(mock.patch.object(SearchStore, "active", self.store.active))
        self.active_job = self.enterContext(mock.patch.object(schema.SchemaIndexerService, "get_active_job", return_value=None))

    async def test_schema_retry_preserves_text_adoption_and_incremental_action(self) -> None:
        self._retry_fixture()
        for status, full, adopt in (("failed", True, True), ("cancelled", True, True), ("cancelled", False, False), ("failed", True, False)):
            with self.subTest(status=status, full=full, adopt=adopt), mock.patch.object(self.service, "_process_index"):
                if not adopt:
                    self.store.active.return_value = SearchGeneration(self.scope, "active", SearchPolicy("text", "", "", 0, "pgvector"))
                original = await self.service.trigger_index(
                    "tool-1", "postgres", self.config, full_reindex=full, search_mode="text" if adopt else None, adopt_search_settings=adopt
                )
                await self.service._active_tasks[original.id]
                data = self.db.schemaindexjob.create.await_args.kwargs["data"]
                self.assertIn("searchIntent", data)
                intent = data["searchIntent"].data
                self.assertEqual(intent["full_reindex"], full)
                self.assertEqual(intent["adopt_search_settings"], adopt)
                self.assertEqual(intent["search_mode"], "text" if adopt else None)
                self.assertNotIn("private-fixture", str(intent))
                self.assertNotIn("fixture.invalid", str(intent))
                self.db.schemaindexjob.find_unique.return_value = SimpleNamespace(**(data | {"status": status, "searchIntent": intent}))
                fresh = schema.SchemaIndexerService()
                with (
                    mock.patch.object(fresh, "_update_job"),
                    mock.patch.object(fresh, "_update_schema_hash"),
                    mock.patch.object(fresh, "test_connection", return_value=(True, None)),
                    mock.patch.object(fresh, "introspect_schema", return_value=[self.table]),
                    mock.patch.object(fresh, "_external_embeddings", side_effect=AssertionError) as setup,
                ):
                    retry = await fresh.retry_job(original.id)
                    assert retry is not None
                    await fresh._active_tasks[retry.id]
                self.assertEqual(retry.status, SchemaIndexStatus.COMPLETED, retry.error_message)
                self.assertEqual(self.db.schemaindexjob.create.await_args.kwargs["data"]["searchIntent"].data, intent)
                self.assertEqual(self.store.begin.await_args.kwargs["rebuild"], full)
                self.assertEqual(self.store.begin.await_args.args[1].mode, "text")
                setup.assert_not_awaited()
                self.dimension.assert_not_awaited()

    async def test_schema_admission_failure_never_starts_worker(self) -> None:
        self._retry_fixture()
        self.db.schemaindexjob.create.side_effect = RuntimeError("insert unavailable")
        with mock.patch.object(self.service, "_process_index") as worker:
            with self.assertRaisesRegex(RuntimeError, "insert unavailable"):
                await self.service.trigger_index("tool-1", "postgres", self.config)
            worker.assert_not_called()

    async def test_schema_retry_rejects_legacy_rows_and_missing_tool_before_admission(self) -> None:
        for tool_id in ("tool-1", "", None):
            self.db.schemaindexjob.find_unique.return_value = SimpleNamespace(toolConfigId=tool_id, status="failed", searchIntent=None)
            with self.subTest(tool_id=tool_id), self.assertRaises(job_intent.JobIntentError):
                await self.service.retry_job("failed-job")
        self.settings.assert_not_awaited()
        self.db.schemaindexjob.create.assert_not_awaited()

    async def test_schema_retry_rejects_coalescing_and_newer_generation(self) -> None:
        self._retry_fixture()
        with mock.patch.object(self.service, "_process_index"):
            original = await self.service.trigger_index("tool-1", "postgres", self.config)
            await self.service._active_tasks[original.id]
        data = self.db.schemaindexjob.create.await_args.kwargs["data"]
        self.db.schemaindexjob.find_unique.return_value = SimpleNamespace(**(data | {"status": "failed", "searchIntent": data["searchIntent"].data}))
        self.active_job.return_value = self.job
        fresh = schema.SchemaIndexerService()
        with self.assertRaises(job_intent.JobIntentError):
            await fresh.retry_job(original.id)
        self.active_job.return_value = None
        self.store.active.return_value = SearchGeneration(self.scope, "newer", self.store.active.return_value.policy)
        with self.assertRaises(job_intent.JobIntentError):
            await fresh.retry_job(original.id)
        self.db.schemaindexjob.create.assert_awaited_once()
        self.dimension.assert_not_awaited()

    async def test_schema_worker_revalidates_source_before_setup_and_after_introspection(self) -> None:
        self._retry_fixture()
        with mock.patch.object(self.service, "_process_index") as worker:
            original = await self.service.trigger_index("tool-1", "postgres", self.config)
            await self.service._active_tasks[original.id]
        intent = worker.await_args_list[0].kwargs["intent"]
        self.config["database"] = "changed"
        with mock.patch.object(self.service, "test_connection", return_value=(True, None)) as connect:
            await self.service._process_index(self.job, "postgres", {}, False, intent=intent)
            self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
            connect.assert_not_awaited()
        self.config["database"] = "sales"

        async def change_source(*args: object, **kwargs: object) -> list[TableSchemaInfo]:
            self.config["database"] = "changed"
            return [self.table]

        with mock.patch.object(self.service, "introspect_schema", side_effect=change_source) as introspect:
            await self.service._process_index(self.job, "postgres", {}, False, intent=intent)
            introspect.assert_awaited_once()
        self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
        self.store.begin.assert_not_awaited()
        self.embeddings.assert_not_awaited()
        self.dimension.assert_not_awaited()

    async def test_introspection_failure_precedes_provider_setup(self) -> None:
        with (
            mock.patch.object(self.service, "introspect_schema", side_effect=ValueError("schema unavailable")),
            mock.patch.object(schema, "ensure_pgvector_extension", return_value=False),
        ):
            await self.service._process_index(self.job, "postgres", {}, False)
        self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
        self.assertEqual(self.job.error_message, "schema unavailable")
        self.settings.assert_not_awaited()
        self.embeddings.assert_not_awaited()

    async def test_supported_databases_publish_structured_text_without_vectors(self) -> None:
        for engine in ("postgres", "mssql", "mysql"):
            with (
                self.subTest(engine=engine),
                mock.patch.object(self.service, f"_introspect_{engine}", return_value=[self.table]),
                mock.patch.object(schema, "ensure_pgvector_extension", side_effect=AssertionError) as vector,
            ):
                await self.service._process_index(self.job, engine, {}, False)
                self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
                generation, records = self.store.stage.await_args.args
                self.assertEqual(generation.scope, self.scope)
                self.assertEqual(generation.policy.mode, "text")
                (record,) = records
                self.assertEqual((record.path, record.ordinal), ("sales.orders", 0))
                self.assertTrue({"orders", "buyer_id", "order_buyer", "sales.buyers"}.issubset(record.identifiers))
                self.assertEqual(record.metadata["primary_key"], ["id"])
                self.assertEqual(record.metadata["foreign_keys"], self.table.foreign_keys)
                self.assertIn("sales.buyers(id)", record.content)
                self.assertIsNone(record.embedding)
                self.assertEqual(self.store.publish.await_args.args[0], generation)
                vector.assert_not_awaited()
                self.embeddings.assert_not_awaited()
                self.dimension.assert_not_awaited()

    async def test_cancel_during_final_stage_never_publishes(self) -> None:
        def cancel(*args: object) -> None:
            self.service._cancellation_flags[self.job.id] = True

        self.store.stage.side_effect = cancel
        with mock.patch.object(self.service, "introspect_schema", return_value=[self.table]):
            await self.service._process_index(self.job, "postgres", {}, True)
        self.assertEqual(self.job.status, SchemaIndexStatus.CANCELLED)
        self.store.abort.assert_awaited_once()
        self.store.publish.assert_not_awaited()
        self.update_hash.assert_not_awaited()

    async def test_native_schema_queries_never_fall_back_on_empty_or_denied_results(self) -> None:
        hit = SearchHit(self.scope, SearchRecord("sales.orders", "buyer_id"), 1.0, "exact")
        for hits in ((hit,), ()):
            result = SearchResult(hits=hits, semantic_available=False, missing_scopes=())
            with mock.patch.object(schema, "search_server", return_value=result) as search:
                output = await schema.search_schema_index("buyer_id", "schema_orders", tool_config_id="tool-1", reauthorize=mock.AsyncMock(return_value=True))
                self.assertEqual(list(search.await_args_list[0].kwargs["scopes"]), [self.scope])
                self.assertEqual("sales.orders" in output, bool(hits))
                self.assertEqual("buyer_id" in output, bool(hits))
        self.settings.assert_not_awaited()
        self.embeddings.assert_not_awaited()

    async def test_partial_coverage_warns_once_for_requested_scope_without_changing_citations(self) -> None:
        hits = tuple(SearchHit(self.scope, SearchRecord(path, "buyer_id"), 1.0, "exact") for path in ("sales.orders", "sales.buyers"))
        other = SearchScope("schema", "restricted")
        for mode, state in (("hybrid", "partial"), ("text", "partial"), ("hybrid", "complete"), ("hybrid", "none"), ("hybrid", "empty")):
            with self.subTest(mode=mode, state=state):
                result = SearchResult(hits, True, (), coverage={self.scope: state, other: "partial"})
                with mock.patch.object(schema, "search_server", return_value=result):
                    output = await schema.search_schema_index(
                        "buyer_id", "schema_orders", tool_config_id="tool-1", reauthorize=mock.AsyncMock(return_value=True), mode=mode
                    )
                self.assertEqual(output.lower().count("partial"), int(mode == "hybrid" and state == "partial"))
                self.assertIn("[schema | sales.orders | chunk 0]\nbuyer_id", output)
                self.assertIn("[schema | sales.buyers | chunk 0]\nbuyer_id", output)
                self.assertNotIn("restricted", output)
                self.assertNotIn("tool-1", output)

    async def test_text_query_rechecks_access_before_returning_structured_hit(self) -> None:
        self.store.active.return_value = SearchGeneration(self.scope, "active", SearchPolicy("text", "", "", 0, "pgvector"))
        self.store.candidates.return_value = [SearchHit(self.scope, SearchRecord("sales.orders", "buyer_id"), 1.0, "structure")]
        with (
            mock.patch.object(server, "get_db", return_value=self.db),
            mock.patch.object(server, "get_app_settings", return_value={"search_mode": "text"}),
            mock.patch.object(server, "SearchStore", return_value=self.store),
            mock.patch.object(server, "get_embeddings_model", side_effect=AssertionError) as model,
        ):
            for allowed in (True, False):
                check = mock.AsyncMock(side_effect=[True, allowed])
                output = await schema.search_schema_index("buyer_id", "schema_orders", tool_config_id="tool-1", reauthorize=check)
                self.assertEqual("sales.orders" in output, allowed)
                self.assertEqual("buyer_id" in output, allowed)
                check.assert_awaited_with(self.scope)
            model.assert_not_awaited()
        self.settings.assert_not_awaited()

    async def test_legacy_text_setting_does_not_convert_without_adoption(self) -> None:
        self.db.query_raw.return_value = [{"index_name": "schema_orders"}]
        with mock.patch.object(self.service, "introspect_schema", return_value=[self.table]):
            await self.service._process_index(self.job, "mysql", {}, True)
            self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
            self.store.begin.assert_not_awaited()
            await self.service._process_index(self.job, "mysql", {}, False, adopt_search_settings=True)
        self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
        self.assertTrue(self.store.begin.await_args.kwargs["rebuild"])
        self.embeddings.assert_not_awaited()

    async def test_delta_removes_dropped_tables_and_only_stages_changes(self) -> None:
        self.store.active.return_value = SearchGeneration(self.scope, "active", SearchPolicy("text", "", "", 0, "pgvector"))
        self.settings.return_value = AppSettings()
        second = TableSchemaInfo(table_schema="sales", table_name="buyers", full_name="sales.buyers")
        with mock.patch.object(self.service, "introspect_schema", return_value=[self.table, second]):
            await self.service._process_index(self.job, "postgres", {}, False)
            self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
            prior = [call.args[1][0] for call in self.store.stage.await_args_list]
            self.assertEqual(len(prior), 2)
            self.db.query_raw.return_value = [{"path": r.path, "schema_hash": r.metadata["schema_hash"]} for r in prior]
            self.db.query_raw.return_value.append({"path": "sales.retired"})
            second.table_comment = "Updated details"
            self.store.stage.reset_mock()
            await self.service._process_index(self.job, "postgres", {}, False)
        self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
        self.store.stage.assert_awaited_once()
        self.assertEqual(self.store.stage.await_args.args[1][0].path, "sales.buyers")
        self.assertEqual(self.store.remove.await_args.args[1], ["sales.retired"])
        self.embeddings.assert_not_awaited()

    async def test_external_hits_require_current_record_and_identity(self) -> None:
        generation = SearchGeneration(self.scope, "active", SearchPolicy("hybrid", "ollama", "orders", 2, "pgvector", "cfg"))
        self.store.lookup.return_value = [SearchRecord("sales.orders", "current"), SearchRecord("sales.buyers", "changed")]
        rows = [
            {"index_name": "schema_tool-1", "table_name": path, "content": "current", "similarity": 0.9, "metadata": {"config_hash": "cfg"}}
            for path in ("sales.orders", "sales.buyers", "sales.deleted")
        ]
        with mock.patch.object(schema, "search_pgvector_embeddings", return_value=rows):
            hits = await schema._schema_semantic(generation, [0.1, 0.2], 5)
        self.assertEqual([hit.identity for hit in hits], [(self.scope, "sales.orders", 0)])

    async def test_external_failure_does_not_publish_or_clear_active_index(self) -> None:
        self.settings.return_value = AppSettings(embedding_provider="ollama", embedding_model="orders", embedding_dimensions=384)
        self.embeddings.side_effect = None
        self.embeddings.return_value.aembed_documents.side_effect = RuntimeError("offline")
        with (
            mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
            mock.patch.object(self.service, "_ensure_pgvector", return_value=True),
            mock.patch.object(self.service, "_ensure_embedding_column"),
        ):
            await self.service._process_index(self.job, "postgres", {}, False)
        self.assertEqual(self.job.error_message, "offline")
        self.dimension.assert_awaited_once()
        self.store.abort.assert_awaited_once()
        self.store.publish.assert_not_awaited()
        self.assertEqual(self.db.execute_raw.await_args.args[1], "schema-stage:job")

    async def test_text_runtime_preserves_existing_hybrid_policy_and_skips_missing_check(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
        self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
        with mock.patch.object(self.service, "introspect_schema", return_value=[self.table]):
            await self.service._process_index(self.job, "postgres", {}, False)
            self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
            generation, records = self.store.stage.await_args.args
            self.assertEqual(generation.policy, policy)
            self.assertIsNone(records[0].embedding)
            self.db.query_raw.return_value = [{"path": "sales.orders", "schema_hash": records[0].metadata["schema_hash"]}]
            self.store.begin.reset_mock()
            await self.service._process_index(self.job, "postgres", {}, False)
        self.store.missing_embeddings.assert_not_awaited()
        self.store.begin.assert_not_awaited()
        self.embeddings.assert_not_awaited()

    async def test_denied_access_cannot_read_legacy_rows(self) -> None:
        missing = SimpleNamespace(hits=(), semantic_available=False, missing_scopes=(self.scope,))
        with mock.patch.object(schema, "search_server", return_value=missing):
            await schema.search_schema_index("orders", "schema_orders", tool_config_id="tool-1", reauthorize=mock.AsyncMock(return_value=False))
        self.settings.assert_not_awaited()
        self.embeddings.assert_not_awaited()

    async def test_delete_targets_only_authorized_schema_scope(self) -> None:
        ok, _ = await self.service.delete_index("tool-1", "orders")
        self.assertTrue(ok)
        self.store.delete.assert_awaited_once_with(self.scope)
        self.assertEqual({call.args[1] for call in self.db.execute_raw.await_args_list}, {"schema_tool-1", "schema_orders"})

    async def test_unchanged_builtin_only_retries_incomplete_enrichment(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
        active = SearchGeneration(self.scope, "active", policy)
        self.store.active.return_value = active
        self.settings.return_value = AppSettings()
        record = SearchRecord("sales.orders", "current", metadata={"schema_hash": schema._table_hash(self.table)})
        self.db.query_raw.return_value = [{"path": record.path, "schema_hash": record.metadata["schema_hash"]}]
        self.store.missing_embeddings.side_effect = [[], [record]]
        with (
            mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
            mock.patch.object(schema, "begin_index") as begin,
        ):
            await self.service._process_index(self.job, "postgres", {}, False)
            self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
            begin.assert_not_awaited()
            await self.service._process_index(self.job, "postgres", {}, False)
            self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
        self.store.missing_embeddings.assert_awaited_with(active, limit=1)
        begin.assert_awaited_once_with(self.store, self.scope, policy, rebuild=False, search_mode=None)
        begin.return_value.stage.assert_not_awaited()
        begin.return_value.publish.assert_awaited_once()
        self.dimension.assert_not_awaited()

    async def test_external_dimensions_resolved_after_discovery_and_vectors_promoted_together(self) -> None:
        settings = AppSettings(embedding_provider="ollama", embedding_model="orders")
        self.settings.return_value = settings
        self.embeddings.side_effect = None
        self.embeddings.return_value.aembed_documents.return_value = [[0.2] * 384]
        tx = mock.AsyncMock()
        tx.execute_raw.return_value = 1

        async def publish(generation: SearchGeneration, *, before_publish, **kwargs: object) -> None:
            self.assertEqual(generation.scope, self.scope)
            await before_publish(tx)

        self.store.publish.side_effect = publish
        with (
            mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
            mock.patch.object(self.service, "_ensure_pgvector", return_value=True),
            mock.patch.object(self.service, "_ensure_embedding_column"),
        ):
            await self.service._process_index(self.job, "postgres", {}, False)
        self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
        self.dimension.assert_awaited_once_with(settings, search_mode=None)
        self.assertEqual(tx.execute_raw.await_args.args[1:], ("schema_tool-1", "schema-stage:job"))
        self.assertEqual(self.db.execute_raw.await_args_list[0].args[3], "sales.orders")

    async def _admitted_intent(self) -> job_intent.JobIntent:
        with mock.patch.object(self.service, "_process_index") as worker:
            admitted = await self.service.trigger_index("tool-1", "postgres", self.config)
            await self.service._active_tasks[admitted.id]
        return worker.await_args_list[0].kwargs["intent"]

    async def test_global_text_overrides_saved_hybrid_without_external_setup(self) -> None:
        self._retry_fixture()
        self.config["search_mode"] = "hybrid"
        self.settings.return_value = self.settings.return_value.model_copy(update={"search_mode": "text"})
        self.store.active.return_value = None
        for legacy in ([], [{"index_name": "schema_orders"}]):
            self.db.query_raw.return_value = legacy
            self.store.begin.reset_mock()
            with (
                self.subTest(legacy=bool(legacy)),
                mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
                mock.patch.object(self.service, "_external_embeddings", side_effect=AssertionError) as setup,
            ):
                intent = await self._admitted_intent()
                await self.service._process_index(self.job, "postgres", {}, False, intent=intent)
                setup.assert_not_awaited()
                if legacy:
                    self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
                    self.store.begin.assert_not_awaited()
                else:
                    self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
                    self.assertEqual(self.store.begin.await_args.args[1].mode, "text")
        self.dimension.assert_not_awaited()
        self.embeddings.assert_not_awaited()
        self.db.execute_raw.assert_not_awaited()
        self.db.tx.assert_not_called()

    async def test_source_change_after_staging_blocks_publication(self) -> None:
        self._retry_fixture()
        intent = await self._admitted_intent()
        self.assertEqual(intent.effective_mode, "hybrid")
        model = mock.AsyncMock()
        model.aembed_documents.return_value = [[0.1] * 1536]

        def change_source(*args: object) -> None:
            self.config["database"] = "changed"

        self.store.stage.side_effect = change_source
        with (
            mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
            mock.patch.object(self.service, "_external_embeddings", return_value=model),
        ):
            await self.service._process_index(self.job, "postgres", {}, False, intent=intent)
        self.store.stage.assert_awaited_once()
        self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
        self.assertEqual(self.job.error_message, str(job_intent.JobIntentError()))
        self.store.publish.assert_not_awaited()
        self.store.abort.assert_awaited_once()
        self.update_hash.assert_not_awaited()
        self.assertEqual({call.args[1] for call in self.db.execute_raw.await_args_list if call.args[0].startswith("DELETE")}, {"schema-stage:job"})
        self.assertFalse(any("schema_tool-1" in call.args for call in self.db.execute_raw.await_args_list))

    async def test_plain_full_reindex_under_global_text_preserves_unchanged_vectors(self) -> None:
        self.settings.return_value = AppSettings(
            search_mode="text", embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimensions=1536
        )
        unchanged = self.table
        changed_before = TableSchemaInfo(table_schema="sales", table_name="buyers", full_name="sales.buyers", table_comment="old")
        changed_after = TableSchemaInfo(table_schema="sales", table_name="buyers", full_name="sales.buyers", table_comment="new")
        ext_policy = SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "pgvector", "cfg")
        builtin_policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
        for label, policy in (("external", ext_policy), ("builtin", builtin_policy)):
            with self.subTest(policy=label):
                self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
                self.store.begin.reset_mock()
                self.store.stage.reset_mock()
                self.store.remove.reset_mock()
                self.store.publish.reset_mock()
                self.db.query_raw.return_value = [
                    {"path": unchanged.full_name, "schema_hash": schema._table_hash(unchanged), "vector_id": "v1"},
                    {"path": changed_before.full_name, "schema_hash": schema._table_hash(changed_before), "vector_id": "v2"},
                    {"path": "sales.dropped", "schema_hash": "gone", "vector_id": "v3"},
                ]
                with (
                    mock.patch.object(self.service, "introspect_schema", return_value=[unchanged, changed_after]),
                    mock.patch.object(self.service, "_external_embeddings", side_effect=AssertionError("unexpected provider")) as setup,
                    mock.patch.object(self.service, "_promote_vectors", new_callable=mock.AsyncMock) as promote,
                ):

                    async def run_publish(generation: SearchGeneration, *, before_publish=None, **kwargs: object) -> None:
                        if before_publish is not None:
                            await before_publish(mock.AsyncMock())

                    self.store.publish.side_effect = run_publish
                    await self.service._process_index(self.job, "postgres", {}, True)
                self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
                setup.assert_not_awaited()
                self.assertEqual(self.store.begin.await_args.args, (self.scope, policy))
                self.assertFalse(self.store.begin.await_args.kwargs["rebuild"])
                self.store.stage.assert_awaited_once()
                self.assertEqual([r.path for r in self.store.stage.await_args.args[1]], ["sales.buyers"])
                self.store.remove.assert_awaited_once()
                self.assertEqual(self.store.remove.await_args.args[1], ["sales.dropped"])
                if label == "external":
                    promote.assert_awaited_once()
                    assert promote.await_args is not None
                    self.assertEqual(promote.await_args.args[3], ["sales.dropped", "sales.buyers"])
                    self.assertEqual(promote.await_args.args[4], 0)
                else:
                    promote.assert_not_awaited()

    async def test_explicit_text_adoption_drops_all_external_vectors(self) -> None:
        self.settings.return_value = AppSettings(
            search_mode="text", embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimensions=1536
        )
        policy = SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "pgvector", "cfg")
        self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
        tx = mock.AsyncMock()
        tx.execute_raw.return_value = 0

        async def run_publish(generation: SearchGeneration, *, before_publish=None, **kwargs: object) -> None:
            if before_publish is not None:
                await before_publish(tx)

        self.store.publish.side_effect = run_publish
        with (
            mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
            mock.patch.object(self.service, "_external_embeddings", side_effect=AssertionError("unexpected provider")) as setup,
        ):
            await self.service._process_index(self.job, "postgres", {}, True, search_mode="text", adopt_search_settings=True)
        self.assertEqual(self.job.status, SchemaIndexStatus.COMPLETED, self.job.error_message)
        setup.assert_not_awaited()
        self.assertTrue(self.store.begin.await_args.kwargs["rebuild"])
        self.assertEqual(self.store.begin.await_args.args[1].mode, "text")
        self.assertIn(("DELETE FROM schema_embeddings WHERE index_name = $1", "schema_tool-1"), [call.args for call in tx.execute_raw.await_args_list])

    async def test_in_tx_source_check_blocks_text_only_and_external_publish(self) -> None:
        self._retry_fixture()
        for mode in ("text", "hybrid"):
            with self.subTest(mode=mode):
                if mode == "text":
                    self.store.active.return_value = SearchGeneration(self.scope, "active", SearchPolicy("text", "", "", 0, "pgvector"))
                else:
                    policy = schema.resolve_policy(self.settings.return_value)
                    assert policy is not None
                    self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
                intent = await self._admitted_intent()
                tx = mock.AsyncMock()
                self.store.publish.reset_mock()
                self.store.abort.reset_mock()
                self.update_hash.reset_mock()

                async def run_publish(generation: SearchGeneration, *, before_publish=None, **kwargs: object) -> None:
                    assert before_publish is not None
                    self.config["database"] = "repointed"
                    await before_publish(tx)

                self.store.publish.side_effect = run_publish
                model = mock.AsyncMock()
                model.aembed_documents.return_value = [[0.1] * 1536]
                with (
                    mock.patch.object(self.service, "introspect_schema", return_value=[self.table]),
                    mock.patch.object(self.service, "_external_embeddings", return_value=model),
                ):
                    await self.service._process_index(self.job, "postgres", {}, False, intent=intent)
                self.assertEqual(self.job.status, SchemaIndexStatus.FAILED)
                self.assertEqual(self.job.error_message, str(job_intent.JobIntentError()))
                self.store.abort.assert_awaited_once()
                tx.execute_raw.assert_not_awaited()
                self.update_hash.assert_not_awaited()
                self.config["database"] = "sales"
