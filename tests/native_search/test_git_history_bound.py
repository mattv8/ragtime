"""Git history delivery through the scoped server adapter, without running Git."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ragtime.rag.components import RAGComponents
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import SearchResult, server
from ragtime.tools import git_history

FIRST = SearchScope("git", "first")
SECOND = SearchScope("git", "second")
TEXT = SearchPolicy("text", "", "", 0, "pgvector")


def commit(scope: SearchScope, subject: str, channel: str = "semantic") -> SearchHit:
    metadata = {"type": "git_commit", "commit_hash": "0123456789abcdef", "subject": subject}
    return SearchHit(scope, SearchRecord("git:commit:01234567", subject, metadata=metadata), 1, channel)


class BoundGitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.repos = [(scope.index_id, Path(scope.index_id)) for scope in (FIRST, SECOND)]
        self.generations: dict[SearchScope, SearchGeneration] = {}
        self.enterContext(patch.object(git_history, "_find_git_repos", AsyncMock(return_value=self.repos)))
        self.enterContext(patch.object(git_history, "_run_git_command", AsyncMock(side_effect=AssertionError("unexpected Git invocation"))))
        self.fuzzy = self.enterContext(patch.object(git_history, "_search_commits_fuzzy", AsyncMock(return_value=(None, []))))
        self.enterContext(patch("ragtime.core.database.get_db", AsyncMock()))
        self.enterContext(patch("ragtime.search.storage.SearchStore.active", AsyncMock(side_effect=self.generations.get)))
        self.enterContext(patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"embedding_provider": "changed"})))
        self.direct_provider = self.enterContext(patch("ragtime.indexer.vector_utils.get_embeddings_model", AsyncMock(return_value=None)))
        self.allowed = {FIRST, SECOND}

    async def search(self, mode: str = "hybrid", name: str | None = None) -> str:
        return await git_history.search_git_history(
            "search_commits",
            "symbol",
            index_name=name,
            k=1,
            available_repos=["first", "second"],
            reauthorize=AsyncMock(side_effect=lambda scope: scope in self.allowed),
            mode=mode,
        )

    async def test_commit_filter_precedes_candidate_limit(self) -> None:
        self.generations[FIRST] = SearchGeneration(FIRST, "native", TEXT)
        files = [SearchHit(FIRST, SearchRecord(f"file-{i}", "distractor", metadata={"type": "file"}), 1, "exact") for i in range(250)]
        rows = files + [commit(FIRST, "needle", "exact")]

        async def select(scope, query, *, limit, record_type=None, **kwargs):
            self.assertEqual(scope, FIRST)
            candidates = [hit for hit in rows if not record_type or hit.record.metadata["type"] == record_type]
            return candidates[:limit]

        db = AsyncMock()
        db.indexmetadata.find_unique.return_value = SimpleNamespace(
            name="first", id="git-id", enabled=True, sourceType="git", vectorStoreType="pgvector", configSnapshot={"search_mode": "text"}
        )
        with (
            patch.object(server, "get_db", AsyncMock(return_value=db)),
            patch.object(server, "get_app_settings", AsyncMock(return_value={"search_mode": "text"})),
            patch.object(server, "search_server", AsyncMock(wraps=server.search_server)) as adapter,
            patch("ragtime.search.storage.SearchStore.candidates", AsyncMock(side_effect=select)),
        ):
            response = await self.search("text", "first")
        self.assertIn("needle", response)
        self.assertNotIn("distractor", response)
        self.assertEqual(adapter.call_args.kwargs["record_type"], "git_commit")
        self.assertEqual(adapter.call_args.kwargs["query_cache"], {})
        self.direct_provider.assert_not_awaited()

    async def test_legacy_semantic_hit_and_unbound_scope_are_independent(self) -> None:
        result = SearchResult((commit(FIRST, "approved"),), True, (FIRST, SECOND), (SECOND,))
        with patch.object(server, "search_server", AsyncMock(return_value=result)):
            response = await self.search("semantic")
        self.assertIn("approved", response)
        self.assertEqual(response.lower().count("unavailable"), 1)
        self.assertIn("rebuild", response.lower())
        self.direct_provider.assert_not_awaited()
        self.fuzzy.assert_not_awaited()

    async def test_provider_change_does_not_retry_unbound_legacy_or_suppress_fuzzy(self) -> None:
        self.fuzzy.return_value = (None, [{"commit_hash": "89abcdef", "subject": "local match", "fuzzy_score": 2.0}])
        with patch.object(server, "search_server", AsyncMock(return_value=SearchResult((), False, (FIRST,), (FIRST,)))):
            response = await self.search(name="first")
        self.direct_provider.assert_not_awaited()
        self.assertIn("local match", response)
        self.assertIn("rebuild", response.lower())

    async def test_changed_provider_cannot_embed_an_old_git_index_even_at_same_width(self) -> None:
        db = AsyncMock()
        db.indexmetadata.find_unique.return_value = SimpleNamespace(
            name="first",
            id="git-id",
            enabled=True,
            sourceType="git",
            vectorStoreType="pgvector",
            embeddingDimension=3,
            configSnapshot={"embedding_provider": "ollama", "embedding_model": "original", "embedding_config_hash": "ollama:original:default"},
        )
        settings = {"embedding_provider": "openai", "embedding_model": "changed", "embedding_dimension": 3, "embedding_config_hash": "openai:changed:default"}
        with (
            patch.object(server, "get_db", AsyncMock(return_value=db)),
            patch.object(server, "get_app_settings", AsyncMock(return_value=settings)),
            patch.object(server, "get_embeddings_model", AsyncMock(return_value=None)) as provider,
        ):
            response = await self.search("semantic", "first")
        provider.assert_not_awaited()
        self.direct_provider.assert_not_awaited()
        self.fuzzy.assert_not_awaited()
        self.assertIn("unavailable", response.lower())
        self.assertIn("rebuild", response.lower())

    async def test_native_and_legacy_are_rechecked_after_later_repository(self) -> None:
        self.generations[FIRST] = SearchGeneration(FIRST, "old", TEXT)

        async def publish(*args):
            self.generations[FIRST] = SearchGeneration(FIRST, "new", TEXT)
            self.generations[SECOND] = SearchGeneration(SECOND, "adopted", TEXT)
            return None, []

        self.fuzzy.side_effect = publish
        result = SearchResult((commit(FIRST, "old native", "exact"), commit(SECOND, "old legacy")), True, (SECOND,), coverage={FIRST: "partial"})
        with patch.object(server, "search_server", AsyncMock(return_value=result)):
            response = await self.search()
        self.fuzzy.assert_awaited_once()
        self.assertEqual(response, "")

    async def test_revoked_scope_loses_hit_and_coverage_notice(self) -> None:
        self.generations[FIRST] = SearchGeneration(FIRST, "native", TEXT)
        result = SearchResult((commit(FIRST, "private"),), True, (), coverage={FIRST: "partial"})
        with patch.object(server, "search_server", AsyncMock(return_value=result)) as adapter:
            live = await self.search("semantic", "first")
            self.assertIn("private", live)
            self.assertEqual(live.lower().count("partial"), 1)

            async def revoke(*args, **kwargs):
                self.allowed.clear()
                return result

            adapter.side_effect = revoke
            self.assertEqual(await self.search("semantic", "first"), "")

    async def test_uninitialized_discovery_does_not_admit_disk_repositories(self) -> None:
        with (
            patch("ragtime.rag.components.rag", RAGComponents()),
            patch.object(server, "search_server", AsyncMock()) as adapter,
        ):
            await git_history.search_git_history("search_commits", "symbol")
        self.direct_provider.assert_not_awaited()
        self.fuzzy.assert_not_awaited()
        adapter.assert_not_awaited()

    async def test_low_level_helper_cannot_infer_a_query_vector(self) -> None:
        with patch("ragtime.rag.components.rag", SimpleNamespace(faiss_dbs={})):
            self.assertEqual(await git_history._search_commits_semantic("first", "symbol", 1), [])
        self.direct_provider.assert_not_awaited()
