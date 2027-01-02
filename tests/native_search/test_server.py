"""Exercise native search through the server boundary without a provider or live database."""

import json
import unittest
from contextlib import AsyncExitStack
from types import SimpleNamespace
from typing import Any
from unittest import mock

from fastapi import HTTPException

from ragtime.indexer.embedding_errors import EmbeddingFailureKind, EmbeddingOperationError
from ragtime.indexer.faiss_refresh import embedding_config_hash
from ragtime.search import ownership
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import server
from ragtime.search.retrieval.legacy import legacy_embedding_identity

DOCS = SearchScope("upload", "manuals")
GIT = SearchScope("git", "docs")
FOLDER = SearchScope("filesystem", "folder-id")
BUILTIN = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
TEXT = SearchPolicy("text", "", "", 0, "faiss")
RECORD = SearchRecord("guide.py", "def greet():", 2, 8, 9)


class ServerSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.settings: dict[str, Any] = {"search_mode": "hybrid", "embedding_provider": "builtin", "search_use_mmr": False}
        self.db = mock.AsyncMock()
        self.store = mock.AsyncMock()
        self.store.active.return_value = SearchGeneration(DOCS, "current", BUILTIN)
        self.store.candidates.return_value = [SearchHit(DOCS, RECORD, 1, "exact")]
        self.store.embedding_coverage.return_value = "complete"
        self.db.indexmetadata.find_unique.return_value = SimpleNamespace(name="manuals", id="d1", enabled=True, sourceType="upload", vectorStoreType="pgvector")
        self.enterContext(mock.patch.object(server, "SearchStore", return_value=self.store))
        self.enterContext(mock.patch.object(server, "get_db", return_value=self.db))
        self.enterContext(mock.patch.object(server, "get_app_settings", return_value=self.settings))
        self.provider = self.enterContext(mock.patch.object(server, "get_embeddings_model"))
        self.fingerprint = self.enterContext(mock.patch.object(server, "builtin_fingerprint", return_value="pack"))
        self.allowed = mock.AsyncMock(return_value=True)
        self.metadata = [{"name": "manuals", "id": "d1", "enabled": True, "source_type": "upload"}]

    async def test_text_policy_remains_searchable_without_loaded_faiss_or_assets(self) -> None:
        self.store.active.return_value = SearchGeneration(DOCS, "current", TEXT)
        entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=1, max_chars_per_result=4)
        self.assertEqual(errors, [])
        self.assertEqual(entries[0]["index_name"], "manuals")
        self.assertIn("guide.py", entries[0]["source"])
        self.assertIn("8-9", entries[0]["source"])
        self.assertTrue(entries[0]["truncated"])
        self.assertTrue(entries[0]["content"].startswith("def "))
        self.provider.assert_not_called()
        self.fingerprint.assert_not_called()

    async def test_text_override_suppresses_semantic_queries_and_asset_probes(self) -> None:
        self.settings["search_mode"] = "text"
        hybrid = await server.search_server("greet", scopes=[DOCS], reauthorize=self.allowed)
        semantic = await server.search_server("greet", scopes=[DOCS], reauthorize=self.allowed, mode="semantic")
        self.assertEqual(hybrid.hits[0].record, RECORD)
        self.assertEqual(semantic.hits, ())
        self.assertFalse(semantic.semantic_available)
        self.provider.assert_not_called()
        self.fingerprint.assert_not_called()

    async def test_pdm_filter_reaches_candidate_selection_before_the_query_limit(self) -> None:
        scope = SearchScope("pdm", "parts")
        self.store.active.return_value = SearchGeneration(scope, "current", TEXT)
        drawing = SearchRecord("20", "drawing", metadata={"document_type": "SLDDRW"})
        part = SearchRecord("1", "part", metadata={"document_type": "SLDPRT"})

        async def candidates(source, query, *, limit, embedding, document_type=None):
            self.assertEqual((source, query), (scope, "gear"))
            rows = [part] * (limit + 1) + [drawing]
            return [SearchHit(scope, row, 1, "text") for row in rows if not document_type or row.metadata["document_type"] == document_type][:limit]

        self.store.candidates.side_effect = candidates
        response = await server.search_server("gear", scopes=[scope], reauthorize=self.allowed, limit=1, document_type="SLDDRW")
        self.assertEqual([hit.record for hit in response.hits], [drawing])
        self.provider.assert_not_called()

    async def test_pdm_filter_rejects_mixed_sources_before_search(self) -> None:
        with self.assertRaises(ValueError):
            await server.search_server("gear", scopes=[SearchScope("pdm", "parts"), GIT], reauthorize=self.allowed, document_type="SLDDRW")
        self.store.active.assert_not_awaited()
        self.provider.assert_not_called()

    async def test_stale_pack_supplies_lexical_only_and_never_falls_back_to_hosted_model(self) -> None:
        self.settings["embedding_provider"] = "openai"
        self.fingerprint.return_value = "new-pack"
        result = await server.search_server("greet", scopes=[DOCS], reauthorize=self.allowed)
        self.assertFalse(result.semantic_available)
        self.assertEqual(result.hits[0].channel, "exact")
        self.provider.assert_not_called()

    async def test_active_empty_and_replaced_sources_cannot_fall_back_to_stale_faiss(self) -> None:
        self.store.active.return_value = SearchGeneration(DOCS, "current", TEXT)
        self.store.candidates.return_value = []
        for current_id in ("d1", "replacement"):
            self.db.indexmetadata.find_unique.return_value.id = current_id
            entries, errors = await server.search_documents(
                "greet", metadata=self.metadata, dbs={"manuals": object()}, reauthorize=self.allowed, limit=3, max_chars_per_result=0
            )
            self.assertEqual((entries, errors), ([], []))
        self.store.candidates.assert_awaited_once()
        self.provider.assert_not_called()

    async def test_semantic_only_reports_unavailable_but_never_discloses_a_revoked_index(self) -> None:
        self.settings["search_mode"] = "text"
        for enabled in (True, False):
            self.db.indexmetadata.find_unique.return_value.enabled = enabled
            entries, errors = await server.search_documents(
                "greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0, mode="semantic"
            )
            self.assertEqual(entries, [])
            self.assertEqual([error["index_name"] for error in errors], ["manuals"] if enabled else [])
        self.fingerprint.assert_not_called()
        self.provider.assert_not_called()

    async def test_missing_active_native_generation_is_not_a_legacy_index(self) -> None:
        self.store.active.return_value = None
        self.settings.update(embedding_provider="ollama", embedding_model="test", embedding_dimension=3)
        self.db.indexmetadata.find_unique.return_value.configSnapshot = {"search_mode": "text"}
        entries, _ = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual(entries, [])
        self.provider.assert_not_called()

    async def test_document_backend_reselection_suppresses_outdated_advertisement(self) -> None:
        self.metadata[0]["vector_store_type"] = "faiss"
        entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual((entries, errors), ([], []))
        self.store.active.assert_not_awaited()

    async def test_legacy_provider_failure_is_sanitized_and_only_released_while_authorized(self) -> None:
        self.settings.update(embedding_provider="ollama", embedding_model="local", embedding_dimension=3, embedding_config_hash="ollama:local:default")
        self.db.indexmetadata.find_unique.return_value.configSnapshot = {"embedding_config_hash": "ollama:local:default"}
        self.db.indexmetadata.find_unique.return_value.embeddingDimension = 3
        self.store.active.return_value = None
        self.provider.side_effect = EmbeddingOperationError(
            kind=EmbeddingFailureKind.CONNECTION, provider="ollama", model="local", operation="query", endpoint="https://internal.invalid"
        )
        entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual(entries, [])
        self.assertIn("Ollama", errors[0]["message"])
        self.assertNotIn("internal.invalid", str(errors))
        self.allowed.side_effect = [True, False]
        entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual((entries, errors), ([], []))

    async def test_native_faiss_without_a_live_artifact_still_returns_text_without_probing(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss", "pack")
        self.store.active.return_value = SearchGeneration(DOCS, "current", policy)
        self.db.indexmetadata.find_unique.return_value.vectorStoreType = "faiss"
        self.db.indexmetadata.find_unique.return_value.configSnapshot = {"search_mode": "hybrid", "semantic_available": False}
        entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual(entries[0]["content"], "def greet():")
        self.assertEqual([item["code"] for item in errors], ["semantic_unavailable"])
        self.fingerprint.assert_not_called()
        self.provider.assert_not_called()

    async def test_chat_and_mcp_report_partial_coverage_once_and_recover_without_scope_leakage(self) -> None:
        from ragtime.mcp import tools
        from ragtime.rag.components import RAGComponents

        rag = RAGComponents()
        rag.is_ready = True
        rag._index_metadata = self.metadata
        rag._app_settings = self.settings
        self.provider.return_value = SimpleNamespace(
            provider="builtin",
            model=BUILTIN.model,
            endpoint="builtin",
            dimension=384,
            fingerprint="pack",
            aembed_query=mock.AsyncMock(return_value=[1.0] * 384),
        )
        self.store.candidates.return_value = [SearchHit(DOCS, RECORD, 0.5, "semantic")]
        with mock.patch.object(tools, "rag", rag):
            mcp = await tools.MCPToolAdapter()._create_knowledge_search_tool()
            assert mcp
            chat = rag._create_knowledge_search_tool()
            for call in (chat.coroutine, mcp.execute_fn):
                assert call
                self.store.embedding_coverage.return_value = "partial"
                payload = json.loads(await call(query="greet", mode="semantic"))
                self.assertEqual(payload["total_results"], 1)
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["errors"], [])
                self.assertEqual([(item["index_name"], item["code"]) for item in payload["warnings"]], [("manuals", "partial_semantic_coverage")])
                self.store.embedding_coverage.return_value = "complete"
                self.assertFalse(json.loads(await call(query="greet", mode="semantic")).get("warnings"))

        self.store.embedding_coverage.return_value = "partial"
        self.allowed.side_effect = [True, False]
        entries, issues = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual((entries, issues), ([], []))

    async def test_document_disabled_while_reading_is_omitted(self) -> None:
        self.store.active.return_value = SearchGeneration(DOCS, "current", TEXT)

        async def revoke(*_args, **_kwargs):
            self.db.indexmetadata.find_unique.return_value.enabled = False
            return [SearchHit(DOCS, RECORD, 1, "exact")]

        self.store.candidates.side_effect = revoke
        entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs={}, reauthorize=self.allowed, limit=2, max_chars_per_result=0)
        self.assertEqual((entries, errors), ([], []))

    async def test_folder_semantics_use_requested_physical_index_and_only_live_exact_content(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss", "pack")
        generation = SearchGeneration(FOLDER, "g1", policy)
        self.store.active.return_value = generation
        self.store.candidates.return_value = []
        self.store.lookup.return_value = [RECORD, SearchRecord("replaced.py", "new", 0)]
        self.provider.return_value = SimpleNamespace(
            provider="builtin", model=policy.model, endpoint="builtin", dimension=384, fingerprint="pack", aembed_query=mock.AsyncMock(return_value=[1.0] * 384)
        )
        backend = mock.AsyncMock()
        backend.search.return_value = [
            {"file_path": "replaced.py", "chunk_index": 0, "content": "old", "index_name": "folder"},
            {"file_path": "removed.py", "chunk_index": 0, "content": "removed", "index_name": "folder"},
            {"file_path": "wrong.py", "chunk_index": 2, "content": "foreign", "index_name": "another"},
            {"file_path": "guide.py", "chunk_index": 2, "content": "def greet():", "index_name": "folder"},
        ]
        with mock.patch.object(server, "get_faiss_backend", return_value=backend):
            result = await server.search_server("welcome", scopes=[FOLDER], reauthorize=self.allowed, index_names={FOLDER: "folder"}, mode="semantic")
        self.assertEqual([h.record for h in result.hits], [RECORD])
        self.assertEqual(backend.search.await_args.kwargs["index_name"], "folder")
        self.assertNotIn(("wrong.py", 2), self.store.lookup.await_args.args[1])

    async def test_mixed_folder_generations_reuse_one_external_query_without_cross_request_caching(self) -> None:
        from ragtime.tools import filesystem_indexer as folders

        self.settings.update(embedding_provider="ollama", embedding_model="test", embedding_dimension=3)
        self.settings["embedding_config_hash"] = embedding_config_hash(self.settings)
        policy = SearchPolicy("hybrid", "ollama", "test", 3, "pgvector", self.settings["embedding_config_hash"])
        legacy = SearchScope("filesystem", "legacy-id")
        self.store.active.side_effect = lambda scope: SearchGeneration(scope, "native", policy) if scope == FOLDER else None
        self.store.candidates.return_value = []
        self.store.lookup.return_value = [RECORD]
        model = SimpleNamespace(provider="ollama", model="test", endpoint="offline", aembed_query=mock.AsyncMock(return_value=[0.1, 0.2, 0.3]))
        self.provider.return_value = model
        binding = {FOLDER: folders._Folder("current", "pgvector", "hybrid", self.allowed), legacy: folders._Folder("prior", "pgvector", None, self.allowed)}
        configs = {
            scope.index_id: SimpleNamespace(
                enabled=True,
                tool_type="filesystem_indexer",
                connection_config={"index_name": item.name, "vector_store_type": item.backend, "search_mode": item.mode},
            )
            for scope, item in binding.items()
        }

        async def candidates(*, index_name, **kwargs):
            return [{"index_name": index_name, "content": RECORD.content, "file_path": "guide.py", "chunk_index": 2, "similarity": 1}]

        backend = SimpleNamespace(search=candidates)
        with (
            mock.patch.object(folders, "SearchStore", return_value=self.store),
            mock.patch.object(folders.database, "get_db", return_value=self.db),
            mock.patch.object(folders, "get_app_settings", return_value=self.settings),
            mock.patch.object(folders.repository, "get_tool_config", side_effect=configs.get),
            mock.patch.object(folders, "get_embeddings_model", return_value=model),
            mock.patch.object(folders, "get_pgvector_backend", return_value=backend),
            mock.patch.object(server, "get_pgvector_backend", return_value=backend),
        ):
            for calls in (1, 2):
                result = await folders._search_folders("greet", binding, 10, 0, "hybrid")
                self.assertEqual(result.count("def greet():"), 2)
                self.assertEqual(model.aembed_query.await_count, calls)

    async def test_unknown_or_private_document_name_cannot_start_retrieval(self) -> None:
        metadata = [{"name": name, "source_type": source, "enabled": True} for source, name in (("userspace", "private"), ("upload", "userspace_workspace_x"))]
        entries, errors = await server.search_documents("greet", metadata=metadata, dbs={}, reauthorize=self.allowed, limit=8, max_chars_per_result=0)
        self.assertEqual((entries, errors), ([], []))
        self.store.active.assert_not_awaited()
        self.provider.assert_not_called()

    async def test_git_history_binds_the_current_faiss_handle_and_hydrates_the_commit(self) -> None:
        from ragtime.rag import rag

        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss", "pack")
        self.provider.return_value = SimpleNamespace(
            provider="builtin", model=policy.model, endpoint="builtin", dimension=384, fingerprint="pack", aembed_query=mock.AsyncMock(return_value=[1.0] * 384)
        )
        self.store.active.return_value = SearchGeneration(GIT, "g2", policy)
        commit = SearchRecord("git:commit:deadbeef", "add welcome", metadata={"commit_hash": "deadbeef"})
        self.store.lookup.return_value = [commit]
        raw = SimpleNamespace(page_content="add welcome", metadata={"source": "git:commit:deadbeef", "chunk_index": 0})
        with mock.patch.object(rag, "faiss_dbs", {"docs": mock.Mock()}), mock.patch.object(server.faiss_search_coordinator, "run", return_value=[raw]):
            result = await server.search_server("greet", scopes=[GIT], reauthorize=self.allowed, mode="semantic")
        self.assertEqual([hit.record for hit in result.hits], [commit])

    async def test_native_and_legacy_share_compatible_query_and_reject_retired_legacy_source(self) -> None:
        self.settings.update(embedding_provider="ollama", embedding_model="test", embedding_dimension=3)
        external = SearchPolicy("hybrid", "ollama", "test", 3, "faiss", embedding_config_hash(self.settings))
        self.settings["embedding_config_hash"] = external.config_hash
        self.metadata.append({"name": "docs", "id": "g1", "source_type": "git"})
        model = SimpleNamespace(provider="ollama", model="test", endpoint="offline", aembed_query=mock.AsyncMock(return_value=[0.1, 0.2, 0.3]))
        self.provider.return_value = model
        serving = {"manuals": SearchGeneration(DOCS, "native", external)}
        self.store.active.side_effect = lambda scope: serving.get(scope.index_id)
        self.store.lookup.return_value = [RECORD]
        self.db.indexmetadata.find_unique.side_effect = lambda where: SimpleNamespace(
            name=where["name"],
            enabled=True,
            sourceType="git" if where["name"] == "docs" else "upload",
            id="g1" if where["name"] == "docs" else "d1",
            vectorStoreType="faiss",
            embeddingDimension=3,
            configSnapshot={"embedding_config_hash": external.config_hash},
        )
        native = SimpleNamespace(page_content="def greet():", metadata={"file_path": "guide.py", "chunk_index": 2})
        old = SimpleNamespace(page_content="hello", metadata={"source": "intro.md"})
        dbs = {"manuals": mock.Mock(), "docs": mock.Mock()}

        async def retrieve(name, _fn, vector, **_kwargs):
            self.assertEqual(vector, [0.1, 0.2, 0.3])
            return [old] if name == "docs" else [native]

        with mock.patch.object(server.faiss_search_coordinator, "run", side_effect=retrieve):
            entries, errors = await server.search_documents("greet", metadata=self.metadata, dbs=dbs, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual(errors, [])
        self.assertEqual([entry["content"] for entry in entries], ["def greet():", "hello"])
        model.aembed_query.assert_awaited_once_with("greet")

        async def publishing(name, *_args, **_kwargs):
            if name == "docs":
                serving["docs"] = SearchGeneration(GIT, "adopted", TEXT)
                serving["manuals"] = SearchGeneration(DOCS, "replacement", TEXT)
            return [old]

        with mock.patch.object(server.faiss_search_coordinator, "run", side_effect=publishing):
            entries, _ = await server.search_documents("greet", metadata=self.metadata, dbs=dbs, reauthorize=self.allowed, limit=5, max_chars_per_result=0)
        self.assertEqual(entries, [])

    async def test_legacy_git_uses_only_observed_provider_and_filter_before_pgvector_limit(self) -> None:
        self.settings.update(embedding_provider="ollama", embedding_model="nomic-embed-text")
        model = SimpleNamespace(provider="ollama", model="nomic-embed-text", endpoint="offline", aembed_query=mock.AsyncMock(return_value=[0.1, 0.2, 0.3]))
        observed = legacy_embedding_identity(self.settings, model, 3)
        self.provider.return_value = model
        self.store.active.return_value = None
        self.db.indexmetadata.find_unique.return_value = SimpleNamespace(
            name="docs",
            id="git-id",
            enabled=True,
            sourceType="git",
            vectorStoreType="pgvector",
            embeddingDimension=3,
            configSnapshot={"embedding_identity": observed, "embedding_model": "text-embedding-3-small"},
        )
        row = {
            "index_name": "docs",
            "file_path": "git:commit:deadbeef",
            "chunk_index": 0,
            "content": "release revision",
            "metadata": {"type": "git_commit", "commit_hash": "deadbeef" * 5, "subject": "release revision"},
        }

        async def lookup(**kwargs):
            self.assertEqual(kwargs["index_name"], "docs")
            self.assertEqual(kwargs["extra_where"], "metadata->>'type' = 'git_commit'")
            return [row]

        async def query():
            return await server.search_server("release", scopes=[GIT], reauthorize=self.allowed, mode="semantic", record_type="git_commit")

        with mock.patch.object(server, "search_pgvector_embeddings", side_effect=lookup):
            result = await query()
            self.assertEqual([hit.record.content for hit in result.hits], ["release revision"])
            self.assertEqual(result.missing_scopes, (GIT,))
            model.endpoint = "other"
            self.assertEqual((await query()).unavailable_scopes, (GIT,))
            self.settings["embedding_model"] = "different"
            self.assertEqual((await query()).hits, ())
            self.assertEqual((await query()).unavailable_scopes, (GIT,))
        model.aembed_query.assert_awaited_once_with("release")


class ServerGrantTests(unittest.IsolatedAsyncioTestCase):
    async def test_granted_document_search_uses_only_live_scope_and_discards_revoked_response(self) -> None:
        from ragtime.userspace import development_service as development
        from ragtime.userspace.development_access import DevelopmentPrincipal

        principal = DevelopmentPrincipal(user_id="reader", is_admin=False, scopes=frozenset({"read"}))
        args = {"index_name": "manuals", "query": "greet"}
        grant = {"source_type": "upload", "name": "manuals", "enabled": True}
        service = development.development_service
        db = mock.AsyncMock()
        db.workspaceindexgrant.find_unique.return_value = SimpleNamespace(id="grant", indexName="manuals")
        db.indexmetadata.find_unique.return_value = SimpleNamespace(id="d1", sourceType="upload", name="manuals", enabled=True)

        async def read_documents(query, *, metadata, reauthorize, **kwargs):
            self.assertEqual(query, "greet")
            self.assertEqual([item["name"] for item in metadata], ["manuals"])
            self.assertTrue(await reauthorize(DOCS))
            self.assertFalse(await reauthorize(GIT))
            db.workspaceindexgrant.find_unique.return_value = None
            return [{"source": "guide.py", "content": "revoked"}], []

        with (
            mock.patch.object(service, "_workspace", mock.AsyncMock(return_value=SimpleNamespace(owner_user_id=None))),
            mock.patch.object(service, "_audit_operation", mock.AsyncMock()),
            mock.patch.object(service, "_resources", mock.AsyncMock(return_value={"indexes": [grant]})),
            mock.patch.object(ownership, "index_owner", return_value=ownership.IndexOwner("upload", "d1")),
            mock.patch.object(development, "get_db", return_value=db),
            mock.patch.object(development, "resolve_index_access", mock.AsyncMock(return_value={"manuals": "read"})),
            mock.patch.object(development, "search_filesystem_index", side_effect=AssertionError("document grant cannot search all folders")),
            mock.patch.object(development, "search_documents", read_documents, create=True),
            self.assertRaises(HTTPException) as denied,
        ):
            await service._execute_unprotected(principal, "workspace", "index_search", args)
        self.assertEqual(denied.exception.status_code, 403)
        self.assertIsNone(db.workspaceindexgrant.find_unique.return_value)

    async def test_backing_tool_acl_revoked_during_read_suppresses_its_results(self) -> None:
        from ragtime.userspace import development_service as development
        from ragtime.userspace.development_access import DevelopmentPrincipal

        principal = DevelopmentPrincipal(user_id="reader", is_admin=False, scopes=frozenset({"read"}))
        service = development.development_service
        db = mock.AsyncMock()
        db.workspaceindexgrant.find_unique.return_value = SimpleNamespace(id="grant", indexName="items")
        db.toolconfig.find_unique.return_value = SimpleNamespace(
            id="tool", enabled=True, name="inventory", toolType="postgres", description="", connectionConfig={"schema_index_enabled": True}
        )
        db.schemaindexjob.find_first.return_value = SimpleNamespace(toolConfigId="tool")
        grant = {"source_type": "schema", "name": "items", "backing_tool_id": "tool", "enabled": True}
        levels = {"tool": "read"}

        async def read_schema(*, reauthorize, tool_config_id, **kwargs):
            self.assertEqual(tool_config_id, "tool")
            self.assertTrue(await reauthorize(SearchScope("schema", "tool")))
            levels["tool"] = "deny"
            return "revoked"

        with (
            mock.patch.object(service, "_workspace", mock.AsyncMock()),
            mock.patch.object(service, "_audit_operation", mock.AsyncMock()),
            mock.patch.object(service, "_resources", mock.AsyncMock(return_value={"indexes": [grant]})),
            mock.patch.object(ownership, "index_owner", return_value=ownership.IndexOwner("schema", "tool")),
            mock.patch.object(development, "get_db", return_value=db),
            mock.patch.object(development, "resolve_tool_access", return_value=levels),
            mock.patch.object(development, "search_schema_index", side_effect=read_schema),
            self.assertRaises(HTTPException) as denied,
        ):
            await service._execute_unprotected(principal, "workspace", "index_search", {"index_name": "items", "query": "invoice"})
        self.assertEqual(denied.exception.status_code, 403)
        self.assertEqual(levels["tool"], "deny")


class ShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def test_initialization_failure_drains_indexers_before_closing_builtin_and_governor(self) -> None:
        from ragtime import main

        order = []
        for name in ("indexer", "filesystem_indexer", "pdm_indexer", "schema_indexer"):
            self.enterContext(mock.patch.object(getattr(main, name), "shutdown", side_effect=lambda name=name: order.append(name)))
        with (
            mock.patch.object(main.resource_governor, "start", mock.AsyncMock()),
            mock.patch.object(main.resource_governor, "stop", side_effect=lambda: order.append("governor")),
            mock.patch.object(main, "close_builtin_embeddings", mock.AsyncMock(side_effect=lambda: order.append("runtime")), create=True),
            mock.patch.object(main.rag, "initialize", side_effect=RuntimeError("failed to start")),
            self.assertRaisesRegex(RuntimeError, "failed to start"),
        ):
            async with AsyncExitStack() as cleanup:
                await main._start_indexing(cleanup)
        self.assertEqual(set(order[:-2]), {"indexer", "filesystem_indexer", "pdm_indexer", "schema_indexer"})
        self.assertEqual(order[-2:], ["runtime", "governor"])
