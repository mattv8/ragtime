"""Offline commit candidate selection across mixed Git vector indexes."""

import unittest
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from ragtime.indexer import vector_utils
from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import server

GIT = SearchScope("git", "repo")
COMMIT = SearchRecord(
    "git:commit:abcdef12",
    "[Commit abcdef12] Update docs",
    metadata={"type": "git_commit", "commit_hash": "abcdef12", "subject": "Update docs", "author": "A", "date": "2026-01-01"},
)
METADATA = {**COMMIT.metadata, "source": COMMIT.path, "internal": "not for delivery", "chunk_index": 0}
FILES: list[dict[str, Any]] = [{"type": "file", "source": f"{i}.py", "chunk_index": 0} for i in range(250)]


class GitCandidateTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_faiss_filters_before_limit_for_similarity_and_mmr(self) -> None:
        self.enterContext(patch("ragtime.core.faiss_concurrency.get_app_settings", return_value={}))
        vectors = [(item["source"], [1.0, 0.0]) for item in FILES] + [(COMMIT.content, [0.0, 1.0])]
        handle = FAISS.from_embeddings(vectors, Mock(spec=Embeddings), metadatas=[*FILES, METADATA])
        for mmr in (False, True):
            request = server._ServerQuery(None, {"search_use_mmr": mmr}, {})
            request.dbs = {GIT.index_id: handle}
            request.record_type = "git_commit"
            records = await request._documents(GIT.index_id, [1.0, 0.0], 1, legacy=True)
            self.assertEqual(records, [COMMIT])

    async def test_pgvector_scopes_and_filters_before_limit_with_real_query_builder(self) -> None:
        db = AsyncMock()

        async def query_raw(sql: str):
            predicate, _, limit = sql.partition("ORDER BY")
            rows = [*FILES, METADATA]
            if "metadata->>'type' = 'git_commit'" in predicate:
                rows = [item for item in rows if item["type"] == "git_commit"]
            return [
                dict(index_name="repo", metadata=item, content=COMMIT.content, file_path=item["source"], chunk_index=0)
                for item in rows[: int(limit.split("LIMIT")[1])]
            ]

        db.query_raw.side_effect = query_raw
        generation = SearchGeneration(GIT, "g", SearchPolicy("hybrid", "external", "test", 2, "pgvector", "settings"))
        request = server._ServerQuery(db, {}, {})
        request.record_type = "git_commit"
        with patch.object(vector_utils, "get_db", return_value=db):
            records = await request._records(generation, [1.0, 0.0], 1)
        self.assertIn("index_name = 'repo'", db.query_raw.await_args.args[0])
        self.assertEqual(records, [COMMIT])

    async def test_server_forwards_commit_filter_through_run_to_native_store(self) -> None:
        store = AsyncMock()
        store.active.return_value = SearchGeneration(GIT, "g", SearchPolicy("text", "", "", 0, "pgvector"))
        store.candidates.return_value = []
        with (
            patch.object(server, "get_db", return_value=None),
            patch.object(server, "get_app_settings", return_value={}),
            patch.object(server, "SearchStore", return_value=store),
        ):
            await server.search_server("docs", scopes=[GIT], reauthorize=AsyncMock(return_value=True), semantic=AsyncMock(), record_type="git_commit")
        self.assertEqual(store.candidates.await_args.kwargs["record_type"], "git_commit")
