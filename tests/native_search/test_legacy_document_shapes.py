"""Search documents through the server using metadata rows written before native indexing."""

import copy
import json
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from ragtime.indexer import vector_utils
from ragtime.mcp import tools as mcp_tools
from ragtime.rag import rag as global_rag
from ragtime.rag.components import RAGComponents
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import SearchResult, server
from ragtime.search.retrieval.legacy import LEGACY_RECOVERY, legacy_embedding_identity

NAME = "manual"
WIDTH = 3
VECTOR = [1.0, 0.0, 0.0]
TRACKED_HASH = "ollama:nomic-embed-text:default"
EDITABLE = {
    "file_patterns": ["**/*"],
    "exclude_patterns": [],
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "max_file_size_kb": 500,
    "ocr_mode": "disabled",
    "ocr_provider": None,
    "ocr_vision_model": None,
    "git_clone_timeout_minutes": 5,
    "git_history_depth": 1,
    "reindex_interval_hours": 0,
    "reindex_start_minute": None,
    "reindex_timezone": None,
}
COMPLETED = {**EDITABLE, "name": NAME, "description": "", "embedding_model": "text-embedding-3-small"}
IMPORTED = {
    key: EDITABLE[key]
    for key in ("file_patterns", "exclude_patterns", "chunk_size", "chunk_overlap", "max_file_size_kb", "ocr_mode", "ocr_provider", "ocr_vision_model")
}
BEFORE_BACKEND_CHOICE = {
    **{key: value for key, value in COMPLETED.items() if key not in {"ocr_provider", "reindex_start_minute", "reindex_timezone"}},
    "enable_ocr": False,
}
# (label, source, backend, snapshot). Only FAISS loading recorded a row's width.
SHAPES: tuple[tuple[str, str, str, dict[str, Any] | None], ...] = (
    ("completed upload", "upload", "faiss", {**COMPLETED, "vector_store_type": "faiss"}),
    ("completed git", "git", "faiss", {**COMPLETED, "vector_store_type": "faiss"}),
    ("pgvector upload", "upload", "pgvector", {**COMPLETED, "vector_store_type": "pgvector"}),
    ("pgvector git", "git", "pgvector", {**COMPLETED, "vector_store_type": "pgvector"}),
    ("before backend choice", "upload", "faiss", BEFORE_BACKEND_CHOICE),
    ("edited git", "git", "faiss", EDITABLE),
    ("edited pgvector git", "git", "pgvector", EDITABLE),
    ("imported", "upload", "faiss", IMPORTED),
    ("null upload", "upload", "faiss", None),
    ("null git", "git", "faiss", None),
    ("null pgvector", "git", "pgvector", None),
)


def _client(provider: str = "ollama", model: str = "nomic-embed-text", endpoint: str = "https://fixture.invalid") -> Any:
    return SimpleNamespace(provider=provider, model=model, endpoint=endpoint, aembed_query=mock.AsyncMock(return_value=VECTOR))


class LegacyDocumentShapeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.settings: dict[str, Any] = {"embedding_provider": "ollama", "embedding_model": "nomic-embed-text", "search_use_mmr": False}
        self.rows: dict[str, Any] = {}
        self.client = _client()
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = mock.AsyncMock()
        self.db.indexmetadata.find_unique.side_effect = lambda where: self.rows.get(where["name"])
        self.db.query_raw.side_effect = self._query_raw
        for module in (server, vector_utils):
            self.enterContext(mock.patch.object(module, "get_db", return_value=self.db))
        self.enterContext(mock.patch.object(server, "get_app_settings", return_value=self.settings))
        self.enterContext(mock.patch("ragtime.core.faiss_concurrency.get_app_settings", return_value={}))
        self.factory = self.enterContext(mock.patch.object(server, "get_embeddings_model", side_effect=lambda *_args, **_kwargs: self.client))
        self.fingerprint = self.enterContext(mock.patch.object(server, "builtin_fingerprint", side_effect=AssertionError("no local model probe")))

    async def _query_raw(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
        if "native_search_scopes" in sql:
            return []
        self.assertIn(f"index_name = '{NAME}'", sql)
        metadata = {"source": "motor.txt", "file_path": "motor.txt", "type": "git_commit", "commit_hash": "deadbeef"}
        return [{"index_name": NAME, "file_path": "motor.txt", "chunk_index": 0, "content": "servo manual", "metadata": metadata, "similarity": 1.0}]

    def _row(self, source: str, backend: str, snapshot: Mapping[str, Any] | None, *, width: int | None = None) -> Any:
        row = SimpleNamespace(
            id="index-id",
            name=NAME,
            enabled=True,
            sourceType=source,
            vectorStoreType=backend,
            embeddingDimension=width,
            configSnapshot=copy.deepcopy(snapshot),
            path=str(self.directory),
        )
        self.rows[NAME] = row
        return row

    def _artifact(self, *, index_name: str = NAME, chunk_index: int | None = None) -> FAISS:
        metadata: dict[str, Any] = {"source": "motor.txt", "index_name": index_name, "type": "git_commit", "commit_hash": "deadbeef"}
        if chunk_index is not None:
            metadata["chunk_index"] = chunk_index
        embeddings = mock.Mock(spec=Embeddings)
        FAISS.from_embeddings([("servo manual", VECTOR)], embeddings, metadatas=[metadata]).save_local(str(self.directory))
        return FAISS.load_local(str(self.directory), embeddings, allow_dangerous_deserialization=True)

    def _state(self, handle: FAISS | None) -> tuple[Any, ...]:
        files = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        vectors = (handle.index.ntotal, handle.index.reconstruct(0).tolist()) if handle else None
        return copy.deepcopy(self.rows), files, vectors

    def _assert_unchanged(self, before: tuple[Any, ...], handle: FAISS | None) -> None:
        self.assertEqual(self._state(handle), before)
        for name, args, _kwargs in self.db.mock_calls:
            self.assertIn(name, {"indexmetadata.find_unique", "query_raw"})
            if name == "query_raw":
                self.assertRegex(args[0].strip(), r"^SELECT\b")

    async def _documents(self, handle: FAISS | None, *, mode: str = "hybrid") -> tuple[list[dict], list[dict]]:
        row = self.rows[NAME]
        before = self._state(handle)
        result = await server.search_documents(
            "drive",
            metadata=[{"name": NAME, "id": row.id, "source_type": row.sourceType, "enabled": True, "vector_store_type": row.vectorStoreType}],
            dbs={NAME: handle} if handle else {},
            reauthorize=mock.AsyncMock(return_value=True),
            limit=5,
            max_chars_per_result=0,
            mode=mode,
        )
        self._assert_unchanged(before, handle)
        return result

    async def _commits(self, handle: FAISS | None) -> SearchResult:
        before = self._state(handle)
        with mock.patch.object(global_rag, "faiss_dbs", {NAME: handle} if handle else {}):
            result = await server.search_server(
                "drive", scopes=[SearchScope("git", NAME)], reauthorize=mock.AsyncMock(return_value=True), mode="semantic", record_type="git_commit"
            )
        self._assert_unchanged(before, handle)
        return result

    async def _assert_refused(self, handle: FAISS | None) -> None:
        entries, errors = await self._documents(handle)
        self.assertEqual((entries, errors), ([], [{"index_name": NAME, "message": LEGACY_RECOVERY}]))
        self.assertRegex(errors[0]["message"], r"(?i)may charge")
        if self.rows[NAME].sourceType == "git":
            result = await self._commits(handle)
            self.assertEqual((result.hits, result.unavailable_scopes), ((), (SearchScope("git", NAME),)))
        self.client.aembed_query.assert_not_awaited()

    def _observed(self, width: int = WIDTH) -> dict[str, Any]:
        identity = legacy_embedding_identity(self.settings, self.client, width)
        assert identity is not None
        return {**COMPLETED, "embedding_model": self.client.model, "embedding_identity": identity}

    async def test_pre_upgrade_rows_never_prove_their_embedding_model(self) -> None:
        width_only = {"embedding_dimension": WIDTH}
        evidence: tuple[tuple[str, dict[str, Any], int | None], ...] = (
            ("placeholder model only", {}, None),
            ("placeholder names the selected model", {"embedding_provider": "openai", "embedding_model": "text-embedding-3-small"}, None),
            ("matching width only", width_only, WIDTH),
            ("global tracked hash only", {"embedding_config_hash": TRACKED_HASH}, None),
            ("global tracked hash and width", {**width_only, "embedding_config_hash": TRACKED_HASH}, WIDTH),
        )
        original = dict(self.settings)
        for shape, source, backend, snapshot in SHAPES:
            for label, settings, width in evidence:
                with self.subTest(shape=shape, evidence=label):
                    self.settings.clear()
                    self.settings.update(original, **settings)
                    self._row(source, backend, snapshot, width=width if backend == "faiss" else None)
                    await self._assert_refused(self._artifact() if backend == "faiss" else None)
        self.factory.assert_not_called()

    async def test_observed_identity_returns_hits_for_one_query_embedding(self) -> None:
        for source, backend in (("upload", "faiss"), ("git", "faiss"), ("upload", "pgvector"), ("git", "pgvector")):
            with self.subTest(source=source, backend=backend):
                self.client = _client()
                self._row(source, backend, self._observed(), width=WIDTH if backend == "faiss" else None)
                handle = self._artifact() if backend == "faiss" else None
                entries, errors = await self._documents(handle)
                self.assertEqual(errors, [])
                self.assertEqual([(entry["index_name"], entry["content"]) for entry in entries], [(NAME, "servo manual")])
                self.client.aembed_query.assert_awaited_once_with("drive")
                if source == "git":
                    self.client.aembed_query.reset_mock()
                    self.assertEqual([hit.record.content for hit in (await self._commits(handle)).hits], ["servo manual"])
                    self.client.aembed_query.assert_awaited_once_with("drive")

    async def test_changed_provider_model_or_endpoint_is_refused_without_a_query(self) -> None:
        observed = self._observed()
        original = dict(self.settings)
        changes: tuple[tuple[str, dict[str, Any], Any], ...] = (
            ("provider", {"embedding_provider": "lmstudio"}, _client(provider="lmstudio")),
            ("model", {"embedding_model": "mxbai-embed-large"}, _client(model="mxbai-embed-large")),
            ("endpoint", {}, _client(endpoint="https://other.invalid")),
        )
        for backend in ("faiss", "pgvector"):
            for label, settings, client in changes:
                with self.subTest(changed=label, backend=backend):
                    self.settings.clear()
                    self.settings.update(original, **settings)
                    self.client = client
                    self._row("git", backend, observed, width=WIDTH if backend == "faiss" else None)
                    await self._assert_refused(self._artifact() if backend == "faiss" else None)

    async def test_width_conflicts_are_refused_before_loading_a_model(self) -> None:
        cases = (("row and artifact", "faiss", 768, WIDTH), ("identity and artifact", "faiss", None, 768), ("identity and row", "pgvector", 768, WIDTH))
        for label, backend, row_width, identity_width in cases:
            with self.subTest(conflict=label):
                self._row("git", backend, self._observed(identity_width), width=row_width)
                await self._assert_refused(self._artifact() if backend == "faiss" else None)
        self.factory.assert_not_called()

    async def test_text_mode_never_loads_or_probes_a_model(self) -> None:
        for snapshot in (self._observed(), None):
            for global_mode, mode in (("text", "hybrid"), ("text", "semantic"), ("hybrid", "text")):
                with self.subTest(bound=snapshot is not None, global_mode=global_mode, mode=mode):
                    self.settings["search_mode"] = global_mode
                    self._row("upload", "faiss", snapshot, width=WIDTH)
                    entries, errors = await self._documents(self._artifact(), mode=mode)
                    self.assertEqual(entries, [])
                    self.assertEqual([error["index_name"] for error in errors], [NAME])
        self.factory.assert_not_called()
        self.fingerprint.assert_not_called()
        self.client.aembed_query.assert_not_awaited()

    async def test_renamed_index_keeps_its_hits(self) -> None:
        # Renaming moves the handle but leaves the prior name inside each FAISS document.
        renamed = RAGComponents()
        renamed.faiss_dbs = {"previous": self._artifact(index_name="previous")}
        renamed.retrievers = {"previous": mock.Mock()}
        self.assertTrue(renamed.rename_index("previous", NAME))
        self._row("upload", "faiss", self._observed(), width=WIDTH)
        entries, errors = await self._documents(renamed.faiss_dbs[NAME])
        self.client.aembed_query.assert_awaited_once_with("drive")
        self.assertEqual(errors, [])
        self.assertEqual([entry["content"] for entry in entries], ["servo manual"])

    async def test_code_summary_chunks_remain_searchable(self) -> None:
        # The code splitter numbers a file's summary chunk -1.
        self._row("upload", "faiss", self._observed(), width=WIDTH)
        entries, errors = await self._documents(self._artifact(chunk_index=-1))
        self.assertEqual(errors, [])
        self.assertEqual([entry["content"] for entry in entries], ["servo manual"])

    async def test_unknown_source_type_reports_legacy_recovery_without_provider_or_owner_guess(self) -> None:
        row = self._row("unknown", "faiss", None, width=WIDTH)
        handle = self._artifact()
        meta = {"name": NAME, "id": row.id, "source_type": "unknown", "vector_store_type": "faiss", "enabled": True, "chunk_count": 1}

        for mode in ("hybrid", "semantic", "text"):
            with self.subTest(mode=mode):
                entries, errors = await self._documents(handle, mode=mode)
                self.assertEqual((entries, errors), ([], [{"index_name": NAME, "message": LEGACY_RECOVERY}]))
        self.db.query_raw.assert_not_awaited()

        rag = RAGComponents()
        rag.is_ready = True
        rag._app_settings = dict(self.settings)
        rag._index_metadata = [meta]
        rag.faiss_dbs = {NAME: handle}
        self.assertEqual(rag._faiss_metadata(), [])
        self.assertIn(NAME, rag.document_indexes())

        chat_agg = rag._create_knowledge_search_tool()
        chat_per = rag._create_per_index_search_tools()
        self.assertEqual([tool.name for tool in chat_per], [f"search_{NAME}"])
        with mock.patch.object(mcp_tools, "rag", rag):
            adapter = mcp_tools.MCPToolAdapter()
            mcp_agg = await adapter._create_knowledge_search_tool()
            mcp_per = await adapter._create_per_index_search_tools([NAME])
            assert mcp_agg is not None
            self.assertEqual([tool.name for tool in mcp_per], [f"search_{NAME}"])
            calls = (
                ("chat_agg", lambda: chat_agg.ainvoke({"query": "drive"})),
                ("chat_per", lambda: chat_per[0].ainvoke({"query": "drive"})),
                ("mcp_agg", lambda: mcp_agg.execute_fn(query="drive")),
                ("mcp_per", lambda: mcp_per[0].execute_fn(query="drive")),
            )
            for label, invoke in calls:
                with self.subTest(entrypoint=label):
                    payload = json.loads(await invoke())
                    self.assertEqual(payload["status"], "error")
                    self.assertFalse(payload["ok"])
                    self.assertEqual(payload["results"], [])
                    self.assertEqual(payload["errors"], [LEGACY_RECOVERY])
                    self.assertEqual(payload["error_details"], [{"index_name": NAME, "message": LEGACY_RECOVERY}])

        healthy_row = SimpleNamespace(
            id="healthy-id",
            name="healthy",
            enabled=True,
            sourceType="upload",
            vectorStoreType="pgvector",
            embeddingDimension=None,
            configSnapshot={"search_mode": "text"},
            path=str(self.directory),
        )
        self.rows["healthy"] = healthy_row
        healthy_scope = SearchScope("upload", "healthy")
        store = mock.AsyncMock()
        store.active.return_value = SearchGeneration(healthy_scope, "g1", SearchPolicy("text", "", "", 0, "pgvector"))
        store.candidates.return_value = [SearchHit(healthy_scope, SearchRecord("ok.txt", "healthy body", 0), 1.0, "exact")]
        healthy_meta = {"name": "healthy", "id": "healthy-id", "source_type": "upload", "vector_store_type": "pgvector", "enabled": True}
        with mock.patch.object(server, "SearchStore", return_value=store):
            entries, errors = await server.search_documents(
                "drive",
                metadata=[healthy_meta, meta],
                dbs={NAME: handle},
                reauthorize=mock.AsyncMock(return_value=True),
                limit=5,
                max_chars_per_result=0,
                mode="hybrid",
            )
        self.assertEqual([(entry["index_name"], entry["content"]) for entry in entries], [("healthy", "healthy body")])
        self.assertEqual(errors, [{"index_name": NAME, "message": LEGACY_RECOVERY}])
        self.assertTrue(all(call.args == (healthy_scope,) for call in store.active.await_args_list))
        self.factory.assert_not_called()
        self.fingerprint.assert_not_called()
        self.client.aembed_query.assert_not_awaited()

    async def test_unknown_source_type_discloses_nothing_without_access(self) -> None:
        orphan = "orphan"
        row = SimpleNamespace(
            id="orphan-id",
            name=orphan,
            enabled=True,
            sourceType="unknown",
            vectorStoreType="faiss",
            embeddingDimension=WIDTH,
            configSnapshot=None,
            path=str(self.directory),
        )
        self.rows[orphan] = row
        handle = self._artifact(index_name=orphan)
        meta = {"name": orphan, "id": row.id, "source_type": "unknown", "vector_store_type": "faiss", "enabled": True, "chunk_count": 1}

        denied = await server.search_documents(
            "drive", metadata=[meta], dbs={orphan: handle}, reauthorize=mock.AsyncMock(return_value=False), limit=5, max_chars_per_result=0
        )
        self.assertEqual(denied, ([], []))
        self.db.indexmetadata.find_unique.assert_not_awaited()

        revoked = await server.search_documents(
            "drive", metadata=[meta], dbs={orphan: handle}, reauthorize=mock.AsyncMock(side_effect=[True, False]), limit=5, max_chars_per_result=0
        )
        self.assertEqual(revoked, ([], []))

        for label, field, value in (("disabled", "enabled", False), ("replaced", "id", "replacement"), ("source_changed", "sourceType", "upload")):
            with self.subTest(change=label):
                original = getattr(row, field)
                setattr(row, field, value)
                try:
                    result = await server.search_documents(
                        "drive", metadata=[meta], dbs={orphan: handle}, reauthorize=mock.AsyncMock(return_value=True), limit=5, max_chars_per_result=0
                    )
                    self.assertEqual(result, ([], []))
                finally:
                    setattr(row, field, original)

        other = {"name": "other", "id": "other-id", "source_type": "upload", "vector_store_type": "pgvector", "enabled": True}
        rag = RAGComponents()
        rag.is_ready = True
        rag._app_settings = dict(self.settings)
        rag._index_metadata = [other, meta]
        rag.faiss_dbs = {orphan: handle}
        route = mcp_tools.McpRouteFilter([], selected_document_indexes=["other"], include_git_history=False)
        with (
            mock.patch.object(mcp_tools, "rag", rag),
            mock.patch.object(mcp_tools, "get_enabled_tool_configs", mock.AsyncMock(return_value=[])),
            mock.patch.object(mcp_tools, "get_app_settings", mock.AsyncMock(return_value={"aggregate_search": False})),
        ):
            adapter = mcp_tools.MCPToolAdapter()
            tool = await adapter._create_knowledge_search_tool(route_filter=route)
            assert tool is not None
            self.assertNotIn(orphan, tool.description)
            self.assertFalse(await adapter.is_tool_allowed_by_route_filter(f"search_{orphan}", route))
            per_index = await adapter._create_per_index_search_tools(route_filter=route)
            self.assertEqual([item.name for item in per_index], ["search_other"])
            for expected_status, query_args in (("no_results", {"query": "drive"}), ("no_indexes", {"query": "drive", "index_name": orphan})):
                payload = json.loads(await tool.execute_fn(**query_args))
                self.assertEqual(payload["status"], expected_status)
                self.assertEqual(payload["results"], [])
                self.assertEqual(payload["errors"], [])
                self.assertEqual(payload["error_details"], [])
                self.assertEqual(payload["indexes_searched"], [])
                disclosed = {key: value for key, value in payload.items() if key != "index_name"}
                self.assertNotIn(orphan, json.dumps(disclosed))
                self.assertNotIn(LEGACY_RECOVERY, json.dumps(disclosed))

        self.factory.assert_not_called()
        self.fingerprint.assert_not_called()
        self.client.aembed_query.assert_not_awaited()
