import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ragtime.indexer.faiss_refresh import embedding_config_hash
from ragtime.mcp import server, tools
from ragtime.rag.components import RAGComponents
from ragtime.search.contracts import SearchHit, SearchRecord, SearchScope
from ragtime.search.retrieval import SearchResult
from ragtime.tools.filesystem_indexer import search_filesystem_index
from ragtime.tools.git_history import create_aggregate_git_history_tool


class NativeEntryPointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.rag = RAGComponents()
        self.rag.is_ready = True
        self.rag._app_settings = {"search_mode": "text"}
        self.rag._index_metadata = [
            {"name": name, "id": name, "enabled": name != "off", "source_type": "git", "vector_store_type": "pgvector"}
            for name in ("docs", "unselected", "off", "userspace_workspace_private", "__filesystem_staging__temp")
        ]
        self.enterContext(patch.object(tools, "rag", self.rag))
        self.adapter = tools.MCPToolAdapter()

    async def test_chat_discovers_documents_before_faiss_load(self) -> None:
        aggregate = self.rag._create_knowledge_search_tool()
        self.assertIn("docs", aggregate.description)
        self.assertNotIn("private", aggregate.description)
        indexes = self.rag._create_per_index_search_tools()
        self.assertEqual([tool.name for tool in indexes], ["search_docs", "search_unselected"])
        with patch("ragtime.search.retrieval.server.search_documents", AsyncMock(return_value=([], []))) as search:
            for tool in (aggregate, indexes[0]):
                result = json.loads(await tool.ainvoke({"query": "symbol", "mode": "text"}))
                self.assertEqual(result["status"], "no_results")
                self.assertEqual(search.call_args.kwargs["mode"], "text")
            self.assertEqual([row["name"] for row in search.call_args.kwargs["metadata"]], ["docs"])

    async def test_mcp_aggregate_limits_selection_and_drops_revoked_hits(self) -> None:
        selected = ["docs"]
        route = tools.McpRouteFilter([], selected_document_indexes=selected, include_git_history=False)
        with (
            patch.object(tools, "get_tool_configs", AsyncMock(return_value=[])),
            patch.object(tools, "get_app_settings", AsyncMock(return_value={"aggregate_search": True})),
        ):
            definitions = await self.adapter.get_available_tools(route_filter=route)
        self.assertEqual([tool.name for tool in definitions], ["search_knowledge"])
        tool = definitions[0]
        self.assertNotIn("unselected", tool.description)

        async def revoke(query, *, metadata, dbs, reauthorize, **kwargs):
            self.assertEqual([item["name"] for item in metadata], ["docs"])
            self.assertEqual(dbs, {})
            scope = SearchScope("git", "docs")
            self.assertTrue(await reauthorize(scope))
            selected.clear()
            self.assertFalse(await reauthorize(scope))
            return [{"index_name": "docs", "content": "revoked", "source": "a", "truncated": False}], []

        with patch("ragtime.search.retrieval.server.search_documents", AsyncMock(side_effect=revoke)) as search:
            await tool.execute_fn(query="symbol", index_name="unknown")
            search.assert_not_awaited()
            self.assertNotIn("revoked", await tool.execute_fn(query="symbol"))
            search.assert_awaited_once()

    async def test_route_execution_does_not_reuse_unrestricted_cache(self) -> None:
        route = tools.McpRouteFilter([], selected_document_indexes=["docs"])
        with (
            patch.object(tools, "get_enabled_tool_configs", AsyncMock(return_value=[])),
            patch.object(tools, "get_app_settings", AsyncMock(return_value={"aggregate_search": True})),
            patch("ragtime.search.retrieval.server.search_documents", AsyncMock(return_value=([], []))) as search,
        ):
            await self.adapter.execute_tool("search_knowledge", {"query": "symbol"})
            self.assertTrue(await self.adapter.is_tool_allowed_by_route_filter("search_knowledge", route))
            await self.adapter.execute_tool("search_knowledge", {"query": "symbol"}, route_filter=route)
            self.assertEqual([item["name"] for item in search.call_args.kwargs["metadata"]], ["docs"])
            route.selected_document_indexes = []
            self.assertFalse(await self.adapter.is_tool_allowed_by_route_filter("search_knowledge", route))

    async def test_mcp_per_index_rejects_replaced_identity(self) -> None:
        indexes = await self.adapter._create_per_index_search_tools(["docs"])
        self.assertEqual(len(indexes), 1)
        assert self.rag._index_metadata
        self.rag._index_metadata[0]["id"] = "replacement"
        with patch("ragtime.search.retrieval.server.search_documents", AsyncMock()) as search:
            await indexes[0].execute_fn(query="symbol")
            search.assert_not_awaited()

    async def _saved_route(self, *, custom: bool, aggregate: bool, documents: list[str], include: bool = True):
        record = SimpleNamespace(
            id="route",
            name="selection",
            enabled=True,
            toolSelections=[SimpleNamespace(toolConfigId="folder"), SimpleNamespace(toolConfigId="database")],
            includeKnowledgeSearch=include,
            includeGitHistory=False,
            selectedDocumentIndexes=documents,
            selectedFilesystemIndexes=[],
            selectedSchemaIndexes=[],
            requireAuth=True,
            authMethod="oauth2",
            authPassword=None,
            allowedLdapGroup=None,
        )
        db = AsyncMock()
        db.mcprouteconfig.find_unique.return_value = record
        db.mcpdefaultroutefilter.find_unique.return_value = record
        with (
            patch.object(server, "_custom_route_servers", {}),
            patch.object(server, "_custom_route_adapters", {}),
            patch.object(server, "_default_filter_servers", {}),
            patch.object(server, "_default_filter_adapters", {}),
            patch.object(server, "get_db", return_value=db),
            patch.object(server, "get_app_settings", return_value={"aggregate_search": aggregate}),
            patch.object(server, "_register_handlers") as register,
        ):
            if custom:
                await server.get_custom_route_server("route")
            else:
                await server.get_default_route_filtered_server("route")
            self.assertTrue(register.called)
            return register.call_args.args[1:3]

    async def test_empty_filtered_selections_cannot_initialize_or_read_an_index(self) -> None:
        for custom in (False, True):
            adapter, route = await self._saved_route(custom=custom, aggregate=False, documents=[])
            self.assertFalse(route.permits("filesystem", "folder"))
            self.assertFalse(route.permits("schema", "database"))
            with (
                patch.object(tools, "get_enabled_tool_configs", return_value=[]),
                patch.object(tools, "get_app_settings", return_value={"aggregate_search": False}),
                patch("ragtime.search.retrieval.server.search_documents") as search,
            ):
                self.assertFalse(await adapter.is_tool_allowed_by_route_filter("search_docs", route))
                self.assertEqual(await adapter._create_per_index_search_tools(route_filter=route), [])
                await adapter.execute_tool("search_docs", {"query": "find"})
                search.assert_not_awaited()

    async def test_combined_toggle_and_default_route_never_include_hidden_documents(self) -> None:
        for custom in (False, True):
            adapter, combined = await self._saved_route(custom=custom, aggregate=True, documents=[])
            for route in (combined, None):
                definition = await self.adapter._create_knowledge_search_tool(route_filter=route)
                assert definition
                self.assertIn("docs", definition.description)
                self.assertIn("unselected", definition.description)
                self.assertNotIn("private", definition.description)
            adapter, disabled = await self._saved_route(custom=custom, aggregate=True, documents=[], include=False)
            self.assertIsNone(await adapter._create_knowledge_search_tool(route_filter=disabled))

    async def test_disabled_routes_do_not_bind_search_tools(self) -> None:
        db = AsyncMock()
        db.mcprouteconfig.find_unique.return_value = SimpleNamespace(enabled=False)
        db.mcpdefaultroutefilter.find_unique.return_value = SimpleNamespace(enabled=False)
        with (
            patch.object(server, "_custom_route_servers", {}),
            patch.object(server, "_default_filter_servers", {}),
            patch.object(server, "get_db", return_value=db),
        ):
            self.assertIsNone(await server.get_custom_route_server("route"))
            self.assertIsNone(await server.get_default_route_filtered_server("route"))

    async def test_saved_selection_never_expands_across_aggregate_mode_changes(self) -> None:
        for custom in (False, True):
            for aggregate in (True, False, True):
                adapter, route = await self._saved_route(custom=custom, aggregate=aggregate, documents=["docs"])
                if aggregate:
                    definition = await adapter._create_knowledge_search_tool(route_filter=route)
                    assert definition
                    self.assertIn("docs", definition.description)
                    self.assertNotIn("unselected", definition.description)
                else:
                    per_index = await adapter._create_per_index_search_tools(route_filter=route)
                    self.assertEqual([item.name for item in per_index], ["search_docs"])

    async def test_cached_combined_route_cannot_widen_on_switch_to_per_index(self) -> None:
        adapter, route = await self._saved_route(custom=True, aggregate=True, documents=[])
        with (
            patch.object(tools, "get_enabled_tool_configs", return_value=[]),
            patch.object(tools, "get_app_settings", return_value={"aggregate_search": False}),
        ):
            self.assertFalse(await adapter.is_tool_allowed_by_route_filter("search_docs", route))
            self.assertEqual(await adapter._create_per_index_search_tools(route_filter=route), [])

    async def test_route_invalidation_revokes_an_inflight_search(self) -> None:
        for custom in (False, True):
            adapter, route = await self._saved_route(custom=custom, aggregate=True, documents=["docs"])
            definition = await adapter._create_knowledge_search_tool(route_filter=route)
            assert definition

            async def invalidate(query, *, reauthorize, **kwargs):
                self.assertTrue(await reauthorize(SearchScope("git", "docs")))
                adapter.invalidate_cache()
                return [{"index_name": "docs", "content": "retired", "source": "a", "truncated": False}], []

            with patch("ragtime.search.retrieval.server.search_documents", side_effect=invalidate):
                self.assertNotIn("retired", await definition.execute_fn(query="symbol"))
            self.assertIsNone(await adapter._create_knowledge_search_tool(route_filter=route))

    async def test_chat_drops_results_if_store_is_replaced_during_search(self) -> None:
        self.rag.faiss_dbs["docs"] = object()
        tool = self.rag._create_knowledge_search_tool()

        async def replace_store(query, *, reauthorize, **kwargs):
            scope = SearchScope("git", "docs")
            self.assertTrue(await reauthorize(scope))
            self.rag.faiss_dbs["docs"] = object()
            self.assertFalse(await reauthorize(scope))
            return [{"index_name": "docs", "content": "stale", "source": "a", "truncated": False}], []

        with patch("ragtime.search.retrieval.server.search_documents", AsyncMock(side_effect=replace_store)):
            output = await tool.ainvoke({"query": "symbol", "index_name": "docs"})
            self.assertNotIn("stale", output)

    async def test_text_startup_skips_embedding_factory(self) -> None:
        with patch("ragtime.rag.components.get_embeddings_model", AsyncMock()) as factory:
            self.assertIsNone(await self.rag._get_embedding_model())
            await self.rag._load_faiss_indexes_background()
            factory.assert_not_awaited()

    async def test_hybrid_startup_skips_text_and_unavailable_faiss(self) -> None:
        self.rag._app_settings = {"search_mode": "hybrid"}
        self.rag._tool_configs = [
            {"tool_type": "filesystem_indexer", "connection_config": {"index_name": "folder", "vector_store_type": "faiss", "search_mode": "text"}}
        ]
        rows = [
            SimpleNamespace(
                id=name,
                name=name,
                sourceType="upload",
                vectorStoreType="faiss",
                enabled=True,
                path=name,
                documentCount=1,
                chunkCount=1,
                sizeBytes=10,
                configSnapshot=snapshot,
            )
            for name, snapshot in (("docs", {"search_mode": "text"}), ("pending", {"search_mode": "hybrid", "semantic_available": False}))
        ]
        with (
            patch("ragtime.indexer.repository.repository.list_index_metadata", AsyncMock(return_value=rows)),
            patch.object(self.rag, "_get_embedding_model", AsyncMock(return_value=None)) as factory,
            patch.object(self.rag, "_create_agent", AsyncMock()),
            patch("ragtime.rag.components.get_app_settings", AsyncMock(return_value=self.rag._app_settings)),
            patch("ragtime.rag.components.get_tool_configs", AsyncMock(return_value=self.rag._tool_configs)),
            patch.object(self.rag, "_refresh_system_prompts"),
        ):
            self.rag._index_metadata = await self.rag._load_index_metadata()
            await self.rag._load_faiss_indexes_background()
            await self.rag.load_faiss_index_from_metadata("pending")
            self.assertEqual(set(self.rag.document_indexes()), {"docs", "pending"})
            self.assertEqual(self.rag._faiss_metadata(), [])
            factory.assert_not_awaited()

    async def test_missing_folder_name_never_embeds(self) -> None:
        with (
            patch("ragtime.tools.filesystem_indexer.get_app_settings", AsyncMock(return_value={})),
            patch("ragtime.tools.filesystem_indexer._get_query_embedding", AsyncMock(return_value=([0.2], "fixture"))) as embed,
        ):
            await search_filesystem_index("symbol")
            embed.assert_not_awaited()

    async def test_legacy_folder_checks_identity_and_only_queries_bound_backend(self) -> None:
        scope = SearchScope("filesystem", "tool")
        config = SimpleNamespace(enabled=True, tool_type="filesystem_indexer", connection_config={"index_name": "folder", "vector_store_type": "pgvector"})
        settings = {"embedding_provider": "ollama", "embedding_model": "fixture", "embedding_config_hash": "changed"}
        with (
            patch("ragtime.indexer.repository.repository.get_tool_config", AsyncMock(return_value=config)),
            patch("ragtime.search.retrieval.server.search_server", AsyncMock(return_value=SearchResult((), False, (scope,)))),
            patch("ragtime.tools.filesystem_indexer.get_app_settings", AsyncMock(return_value=settings)),
            patch("ragtime.tools.filesystem_indexer._get_query_embedding", AsyncMock(return_value=([0.2], "fixture"))) as embed,
            patch("ragtime.tools.filesystem_indexer.get_pgvector_backend") as pg,
            patch("ragtime.tools.filesystem_indexer.get_faiss_backend") as faiss,
            patch("ragtime.core.database.get_db", AsyncMock()),
            patch("ragtime.search.storage.SearchStore.active", AsyncMock(return_value=None)) as active,
        ):
            pg.return_value.search = AsyncMock(return_value=[{"index_name": "folder", "file_path": "doc", "content": "returned", "similarity": 0.5}])
            await search_filesystem_index("symbol", "folder", tool_config_id="tool")
            embed.assert_not_awaited()
            settings["embedding_config_hash"] = embedding_config_hash(settings)
            self.assertIn("returned", await search_filesystem_index("symbol", "folder", tool_config_id="tool"))
            faiss.assert_not_called()
            active.return_value = object()
            self.assertNotIn("returned", await search_filesystem_index("symbol", "folder", tool_config_id="tool"))
            embed.assert_awaited_once()

    async def test_metadata_discovery_keeps_durable_backend_identity(self) -> None:
        row = SimpleNamespace(
            id="upload-id", name="docs", sourceType="upload", vectorStoreType="pgvector", enabled=True, path="docs", documentCount=1, chunkCount=1, sizeBytes=10
        )
        with patch("ragtime.indexer.repository.repository.list_index_metadata", AsyncMock(return_value=[row])):
            metadata = await self.rag._load_index_metadata()
        self.assertEqual((metadata[0]["id"], metadata[0]["source_type"], metadata[0]["vector_store_type"]), ("upload-id", "upload", "pgvector"))

    async def test_folder_maps_tool_scope_and_semantic_unavailability(self) -> None:
        scope = SearchScope("filesystem", "tool")
        config = SimpleNamespace(enabled=True, tool_type="filesystem_indexer", connection_config={"index_name": "folder"})
        with (
            patch("ragtime.indexer.repository.repository.get_tool_config", AsyncMock(return_value=config)),
            patch("ragtime.search.retrieval.server.search_server", AsyncMock(return_value=SearchResult((), False, ()))) as search,
            patch("ragtime.tools.filesystem_indexer._get_query_embedding", AsyncMock()) as embed,
        ):
            result = await search_filesystem_index("symbol", "folder", tool_config_id="tool", mode="semantic", reauthorize=AsyncMock(return_value=True))
            self.assertIn("unavailable", result.lower())
            self.assertEqual(search.call_args.kwargs["index_names"], {scope: "folder"})
            embed.assert_not_awaited()

    async def test_folder_revocation_discards_hits_without_legacy_retry(self) -> None:
        scope = SearchScope("filesystem", "tool")
        hit = SearchHit(scope, SearchRecord("a", "revoked"), 1, "text")
        config = SimpleNamespace(enabled=True, tool_type="filesystem_indexer", connection_config={"index_name": "folder"})
        with (
            patch("ragtime.indexer.repository.repository.get_tool_config", AsyncMock(return_value=config)),
            patch("ragtime.search.retrieval.server.search_server", AsyncMock(return_value=SearchResult((hit,), False, ()))),
            patch("ragtime.tools.filesystem_indexer._get_query_embedding", AsyncMock()) as embed,
        ):
            result = await search_filesystem_index("symbol", "folder", tool_config_id="tool", reauthorize=AsyncMock(side_effect=[True, False]))
            self.assertNotIn("revoked", result)
            embed.assert_not_awaited()

    async def test_folder_partial_notice_is_deduplicated_and_hidden_on_revocation(self) -> None:
        scope = SearchScope("filesystem", "tool")
        config = SimpleNamespace(enabled=True, tool_type="filesystem_indexer", connection_config={"index_name": "folder"})
        hits = tuple(SearchHit(scope, SearchRecord(name, "match"), 1, "semantic") for name in ("a.py", "b.py"))
        result = SearchResult(hits, True, (), coverage={scope: "partial"})
        with (
            patch("ragtime.indexer.repository.repository.get_tool_config", return_value=config),
            patch("ragtime.search.retrieval.server.search_server", return_value=result),
        ):
            text = await search_filesystem_index("symbol", "folder", tool_config_id="tool", mode="semantic", reauthorize=AsyncMock(return_value=True))
            self.assertEqual(text.count("match"), 2)
            self.assertEqual(text.lower().count("partial"), 1)
            stale = await search_filesystem_index("symbol", "folder", tool_config_id="tool", reauthorize=AsyncMock(side_effect=[True, False]))
            self.assertNotIn("partial", stale.lower())
            self.assertNotIn("match", stale)

    async def test_git_tool_searches_only_advertised_native_repo(self) -> None:
        scope = SearchScope("git", "docs")
        record = SearchRecord("commit", "Subject: fix symbol", metadata={"type": "git_commit", "commit_hash": "abcdef123456"})
        hit = SearchHit(scope, record, 1, "exact")
        tool = create_aggregate_git_history_tool(["docs"])
        with (
            patch("ragtime.rag.components.rag", self.rag),
            patch(
                "ragtime.indexer.repository.repository.get_index_metadata", AsyncMock(return_value=SimpleNamespace(enabled=True, sourceType="git", id="docs"))
            ),
            patch("ragtime.tools.git_history._find_git_repos", AsyncMock(return_value=[("docs", Path("docs")), ("other", Path("other"))])),
            patch("ragtime.tools.git_history._search_commits_fuzzy", AsyncMock(return_value=(None, []))),
            patch("ragtime.search.retrieval.server.search_server", AsyncMock(return_value=SearchResult((hit,), False, ()))) as search,
            patch("ragtime.indexer.vector_utils.get_embeddings_model", AsyncMock()) as factory,
        ):
            output = await tool.ainvoke({"action": "search_commits", "query": "symbol"})
            self.assertIn("abcdef1", output)
            self.assertEqual(list(search.call_args.kwargs["scopes"]), [scope])
            factory.assert_not_awaited()
