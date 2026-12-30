import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ragtime.indexer.models import AppSettings
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import SearchResult
from ragtime.userspace import workspace_code_index_service as code


class WorkspaceSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        userspace = SimpleNamespace(
            _workspace_files_dir=lambda _: self.root,
            _list_workspace_mount_target_repo_paths=mock.AsyncMock(return_value=["mounted"]),
        )
        self.service = code.WorkspaceCodeIndexService(userspace_service=userspace)
        self.db = mock.AsyncMock()
        self.enterContext(mock.patch.object(code, "get_db", return_value=self.db))
        self.enterContext(mock.patch.object(code, "get_app_settings", return_value={"search_mode": "text"}))
        self.model = self.enterContext(mock.patch.object(code, "get_embeddings_model", side_effect=AssertionError("text loaded a model")))
        self.scope = SearchScope("userspace", "ws")
        self.policy = SearchPolicy("text", "", "", 0, "pgvector")
        self.active = SearchGeneration(self.scope, "active", self.policy)
        self.store = self.enterContext(mock.patch.object(code, "SearchStore")).return_value
        self.store.active = mock.AsyncMock(return_value=self.active)
        self.store.begin = mock.AsyncMock(return_value=SearchGeneration(self.scope, "pending", self.policy))
        self.store.stage = mock.AsyncMock()
        self.store.publish = mock.AsyncMock()
        self.store.abort = mock.AsyncMock()
        self.db.tx = mock.Mock(return_value=mock.MagicMock(__aenter__=mock.AsyncMock(return_value=self.db)))
        self.db.query_raw.return_value = [{"status": "ready"}]

    async def test_viewer_filters_symbols_that_became_mounts(self) -> None:
        self.db.query_raw.side_effect = [
            [{"status": "ready"}],
            [{"path": path, "name": "example"} for path in ("mounted/a.py", "app.py", "../outside.py")],
        ]
        result = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example", mode="symbols")
        self.assertEqual([row["path"] for row in result["results"]], ["app.py"])
        self.db.execute_raw.assert_not_awaited()
        self.model.assert_not_awaited()

    async def test_native_viewer_returns_body_but_never_claims_semantic_matches_in_text_mode(self) -> None:
        record = SearchRecord("app.py", "example body", ordinal=2, start_line=8, end_line=9)
        hits = (
            SearchHit(self.scope, record, 0.9, "text"),
            SearchHit(SearchScope("userspace", "other"), record, 0.8, "text"),
            SearchHit(self.scope, SearchRecord("mounted/a.py", "example"), 0.7, "text"),
        )
        with mock.patch.object(code, "search_server", return_value=SimpleNamespace(hits=hits, semantic_available=False)) as search:
            result = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example", mode="text")
            assert search.await_args is not None
            self.assertEqual(search.await_args.kwargs["scopes"], [self.scope])
            self.assertEqual(result["result_count"], 1)
            self.assertEqual(result["results"][0]["snippet"], "example body")
            self.assertEqual(result["results"][0]["start_line"], 8)
            semantic = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example", mode="semantic")
            self.assertEqual(semantic["results"], [])
            self.assertEqual(semantic["error"], "semantic search unavailable")
        self.db.execute_raw.assert_not_awaited()

    async def test_partial_semantic_coverage_warns_once_without_discarding_matches(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "fingerprint")
        self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
        hits = (
            SearchHit(self.scope, SearchRecord("app.py", "example"), 0.9, "exact"),
            SearchHit(self.scope, SearchRecord("lib.py", "related"), 0.7, "semantic"),
        )
        response = SearchResult(hits, True, (), coverage={self.scope: "partial", SearchScope("userspace", "private"): "partial"})
        with mock.patch.object(code, "search_server", return_value=response):
            result = await self.service.search_workspace_code(workspace_id="ws", query="example")
            self.assertEqual([item["source"] for item in result["results"]], ["exact", "semantic"])
            self.assertNotIn("error", result)
            self.assertEqual(len(result.get("warnings", [])), 1)
            self.assertIn("partial", result["warnings"][0].lower())
            self.assertNotIn("private", str(result))
            semantic = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example", mode="semantic")
            self.assertEqual([item["source"] for item in semantic["results"]], ["semantic"])
            self.assertEqual(semantic["warnings"], result["warnings"])
            text = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example", mode="text")
            self.assertNotIn("warnings", text)
            response.coverage[self.scope] = "complete"
            complete = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example")
            self.assertNotIn("warnings", complete)

    async def test_dirty_text_publish_preserves_symbols_and_acknowledges_only_original_edit(self) -> None:
        (self.root / "app.py").write_text("def example():\n    return 42\n")
        self.db.query_raw.return_value = [{"id": "dirty", "path": "app.py", "operation": "upsert"}]
        with mock.patch.object(code.IndexerRepository, "get_settings", return_value=SimpleNamespace(search_mode="text")):
            await self.service._process_dirty_workspace_for_job("ws", "job")
        statements = [call.args[0] for call in self.db.execute_raw.await_args_list]
        self.assertTrue(any("INSERT INTO workspace_code_symbols" in sql and "example" in sql for sql in statements))
        self.assertTrue(any("DELETE FROM workspace_code_index_dirty_paths" in sql and "dirty_at <=" in sql for sql in statements))
        self.store.publish.assert_awaited_once()
        self.assertIs(self.store.publish.await_args.kwargs["tx"], self.db)
        self.assertIn("return 42", self.store.stage.await_args.args[1][0].content)
        self.model.assert_not_awaited()

    async def test_cancelled_dirty_delete_does_not_publish_or_acknowledge(self) -> None:
        self.db.query_raw.return_value = [{"id": "dirty", "path": "app.py", "operation": "delete"}]
        self.store.remove = mock.AsyncMock(side_effect=lambda *_: self.service._cancellation_flags.update(job=True))
        with mock.patch.object(code.IndexerRepository, "get_settings", return_value=SimpleNamespace(search_mode="text")):
            with self.assertRaises(code.WorkspaceCodeIndexCancelled):
                await self.service._process_dirty_workspace_for_job("ws", "job")
        self.store.publish.assert_not_awaited()
        self.store.abort.assert_awaited_once()
        self.assertFalse(any("DELETE FROM workspace_code_index_dirty_paths" in call.args[0] for call in self.db.execute_raw.await_args_list))

    async def test_viewer_access_revoked_after_symbol_read(self) -> None:
        check = mock.AsyncMock(side_effect=[True, False])
        self.db.query_raw.side_effect = [[{"status": "ready"}], [{"path": "app.py", "name": "example"}]]
        result = await self.service.search_workspace_code_read_only(workspace_id="ws", query="example", mode="symbols", reauthorize=check)
        self.assertEqual(result["results"], [])
        self.assertEqual(check.await_args_list, [mock.call(self.scope), mock.call(self.scope)])
        self.db.execute_raw.assert_not_awaited()

    async def test_external_hits_require_current_ordinal_and_matching_body(self) -> None:
        rows = [
            {"file_path": "app.py", "chunk_index": 7, "content": "current", "similarity": 0.8},
            {"file_path": "app.py", "chunk_index": 1, "content": "stale", "similarity": 0.9},
        ]
        generation = SearchGeneration(self.scope, "ext", SearchPolicy("hybrid", "ollama", "model", 2, "pgvector", "key"))
        self.store.lookup = mock.AsyncMock(return_value=[SearchRecord("app.py", "new", 1), SearchRecord("app.py", "current", 7)])
        with mock.patch.object(code, "search_pgvector_embeddings", return_value=rows):
            hits = await self.service._external_hits(generation, [1, 0], 10)
        self.assertEqual([hit.identity for hit in hits], [(self.scope, "app.py", 7)])

    async def test_full_adoption_is_explicit_and_durable(self) -> None:
        self.db.query_raw.return_value = []
        with mock.patch.object(self.service, "schedule_workspace"):
            await self.service.mark_dirty("ws", operation="reindex", search_mode="text", adopt_search_settings=True)
        self.assertTrue(any("'reindex_text', NOW()" in call.args[0] for call in self.db.execute_raw.await_args_list))
        self.db.query_raw.return_value = [{"id": "dirty", "path": "", "operation": "reindex_text"}]
        with mock.patch.object(self.service, "reindex_workspace") as reindex:
            await self.service._process_dirty_workspace_for_job("ws", "job")
        assert reindex.await_args is not None
        self.assertEqual(reindex.await_args.kwargs["search_mode"], "text")
        self.assertTrue(reindex.await_args.kwargs["adopt_search_settings"])

    async def test_legacy_inventory_is_not_converted_by_default(self) -> None:
        self.store.active.return_value = None
        self.db.query_raw.return_value = [{"existing": True}]
        with mock.patch.object(code.IndexerRepository, "get_settings", return_value=SimpleNamespace(search_mode="text")):
            with self.assertRaises(ValueError):
                await self.service.index_file("ws", "app.py")
        self.store.begin.assert_not_awaited()
        self.model.assert_not_awaited()

    async def test_unchanged_job_repairs_only_missing_builtin_embeddings(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "fingerprint")
        self.store.active.return_value = SearchGeneration(self.scope, "active", policy)
        self.store.missing_embeddings = mock.AsyncMock(side_effect=[[], [SearchRecord("app.py", "missing")]])
        self.db.query_raw.return_value = []
        writer = mock.MagicMock(generation=SearchGeneration(self.scope, "pending", policy), publish=mock.AsyncMock())
        writer.__aenter__.return_value = writer
        with (
            mock.patch.object(code, "get_app_settings", return_value={"search_mode": "hybrid"}),
            mock.patch.object(code, "begin_index", return_value=writer) as begin,
        ):
            await self.service._process_dirty_workspace_for_job("ws", "first")
            begin.assert_not_awaited()
            await self.service._process_dirty_workspace_for_job("ws", "second")
            begin.assert_awaited_once_with(self.store, self.scope, policy)
            writer.publish.assert_awaited_once()

    async def test_ordinary_rebuild_preserves_active_text_policy_without_external_probe(self) -> None:
        (self.root / "app.py").write_text("def example():\n    return 42\n")
        settings = SimpleNamespace(search_mode="hybrid", embedding_provider="ollama")
        with (
            mock.patch.object(code.IndexerRepository, "get_settings", return_value=settings),
            mock.patch.object(code, "get_external_embedding_dimension", side_effect=AssertionError("unexpected probe")),
        ):
            await self.service.reindex_workspace("ws", job_id="job")
        self.store.begin.assert_awaited_once_with(self.scope, self.policy, rebuild=True)
        self.store.publish.assert_awaited_once()
        self.model.assert_not_awaited()

    async def test_explicit_external_adoption_uses_selected_dimension_and_stages_aligned_vectors(self) -> None:
        (self.root / "app.py").write_text("def example():\n    return 42\n")
        settings = AppSettings(embedding_provider="ollama", embedding_model="test-model", search_mode="hybrid")
        self.store.begin.side_effect = lambda scope, policy, **_: SearchGeneration(scope, "new", policy)
        backend = mock.AsyncMock()
        backend._insert_rows = mock.AsyncMock()
        with (
            mock.patch.object(code.IndexerRepository, "get_settings", return_value=settings),
            mock.patch.object(code, "get_external_embedding_dimension", return_value=2) as dimension,
            mock.patch.object(code, "get_embeddings_model", new=mock.AsyncMock(return_value=object())),
            mock.patch.object(code, "embed_documents_subbatched", return_value=[[0.9, 0.2]]),
            mock.patch.object(code, "get_pgvector_backend", return_value=backend),
        ):
            await self.service.reindex_workspace("ws", job_id="job", search_mode="hybrid", adopt_search_settings=True)
        dimension.assert_awaited_once_with(settings, search_mode="hybrid")
        generation, records = self.store.stage.await_args.args
        self.assertEqual(generation.policy.dimension, 2)
        self.assertEqual(generation.scope, self.scope)
        _, staging, path, chunks, _, metadata, _ = backend._insert_rows.await_args.args
        self.assertNotEqual(staging, self.service.index_name_for_workspace("ws"))
        self.assertEqual(metadata["workspace_id"], "ws")
        self.assertEqual((path, chunks), ("app.py", [records[0].content]))

    async def test_failure_aborts_writer_and_retains_dirty_row_for_retry(self) -> None:
        (self.root / "app.py").write_text("def example():\n    return 42\n")
        self.db.query_raw.return_value = [{"id": "dirty", "path": "app.py", "operation": "upsert"}]
        self.store.publish.side_effect = RuntimeError("publish failed")
        with mock.patch.object(code.IndexerRepository, "get_settings", return_value=SimpleNamespace(search_mode="text")):
            await self.service._process_dirty_workspace_for_job("ws", "job")
        self.store.abort.assert_awaited_once()
        statements = [call.args[0] for call in self.db.execute_raw.await_args_list]
        self.assertTrue(any("attempt_count = attempt_count + 1" in sql and "dirty_at <=" in sql for sql in statements))
        self.assertFalse(any("DELETE FROM workspace_code_index_dirty_paths" in sql for sql in statements))
