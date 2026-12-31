import os
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

from prisma import Prisma

from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.storage import SearchStore

_DATABASE = os.getenv("NATIVE_SEARCH_TEST_DATABASE_URL", "")
_POLICY = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "fixture")
_VECTOR = [1.0] * 384


class GitFilterTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_filters_fail_before_queries_or_early_returns(self) -> None:
        store = SearchStore(None)
        for source, kind, document_type in (
            ("upload", "git_commit", None),
            ("pdm", "git_commit", "SLDASM"),
            ("git", "git_commit", "SLDASM"),
            ("git", "GIT_COMMIT", None),
            ("git", "", None),
            ("git", "file", None),
        ):
            scope = SearchScope(source, "fixture")
            with self.subTest(source=source, kind=kind, document_type=document_type):
                with self.assertRaises(ValueError):
                    await store.candidates(scope, "", record_type=kind, document_type=document_type)
                with self.assertRaises(ValueError):
                    await store.embedding_coverage(SearchGeneration(scope, "active", _POLICY), record_type=kind, document_type=document_type)

    async def test_commit_filter_is_bound_before_channel_limits_and_coverage_probes(self) -> None:
        db = AsyncMock()
        db.query_raw.return_value = []
        store = SearchStore(db)
        scope = SearchScope("git", "fixture")
        for semantic_only in (False, True):
            await store.candidates(scope, "needle", embedding=_VECTOR, semantic_only=semantic_only, record_type="git_commit")
            query, *args = db.query_raw.await_args.args
            self.assertIn("r.metadata->>'type' = $6", query.partition("LIMIT")[0])
            self.assertNotIn("git_commit", query)
            self.assertEqual(args[-1], "git_commit")
            self.assertEqual("exact_terms" in query, not semantic_only)
        await store.embedding_coverage(SearchGeneration(scope, "active", _POLICY), record_type="git_commit")
        query, *args = db.query_raw.await_args.args
        self.assertIn("r.metadata->>'type' = $5", query.partition("EXISTS")[0])
        self.assertNotIn("git_commit", query)
        self.assertEqual(args[-1], "git_commit")


@unittest.skipUnless(_DATABASE, "Requires migrated disposable NATIVE_SEARCH_TEST_DATABASE_URL")
class GitFilterDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_commit_visibility_precedes_all_limits_and_excludes_pending_and_foreign_records(self) -> None:
        db = Prisma(datasource={"url": _DATABASE})
        await db.connect()
        self.addAsyncCleanup(db.disconnect)
        store = SearchStore(db)
        scope = SearchScope("git", uuid4().hex)
        foreign = SearchScope("git", uuid4().hex)
        self.addAsyncCleanup(store.delete, scope)
        self.addAsyncCleanup(store.delete, foreign)

        file = SearchRecord("file", "needle needle", identifiers=("needle",), metadata={"structure": "needle needle"}, embedding=_VECTOR)
        commit = SearchRecord("z/commit", "needle", identifiers=("needle",), metadata={"type": "git_commit", "structure": "needle"})
        other = await store.begin(foreign, _POLICY)
        await store.stage(other, [replace(commit, path="foreign", embedding=_VECTOR)])
        await store.publish(other)
        active = await store.begin(scope, _POLICY)
        await store.stage(active, [replace(file, path=f"a/{i}/needle") for i in range(205)] + [commit])
        await store.publish(active)
        self.assertEqual(await store.embedding_coverage(active, record_type="git_commit"), "none")
        self.assertEqual(await store.embedding_coverage(active), "partial")
        await store.fill_embeddings(active, [replace(commit, embedding=[-1.0] * 384)])
        pending = await store.begin(scope, _POLICY)
        await store.stage(pending, [replace(commit, path="pending")])
        await store.remove(pending, [commit.path])
        self.assertEqual(await store.embedding_coverage(active, record_type="git_commit"), "complete")
        self.assertIsNone(await store.embedding_coverage(pending, record_type="git_commit"))
        self.assertIsNone(await store.embedding_coverage(replace(active, scope=foreign), record_type="git_commit"))
        unfiltered = await store.candidates(scope, "needle", embedding=_VECTOR, limit=200)
        self.assertNotIn(commit.path, {hit.record.path for hit in unfiltered})
        for semantic_only in (False, True):
            hits = await store.candidates(scope, "needle", embedding=_VECTOR, limit=200, semantic_only=semantic_only, record_type="git_commit")
            self.assertEqual({hit.record.path for hit in hits}, {commit.path})
            self.assertEqual({hit.channel for hit in hits}, {"semantic"} if semantic_only else {"exact", "text", "structure", "semantic"})
        await store.remove(pending, ["pending"])
        await store.publish(pending)
        self.assertIsNone(await store.embedding_coverage(active, record_type="git_commit"))
        self.assertEqual(await store.embedding_coverage(pending, record_type="git_commit"), "empty")
        self.assertFalse(await store.candidates(scope, "needle", embedding=_VECTOR, record_type="git_commit"))
