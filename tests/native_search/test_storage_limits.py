import asyncio
import json
import os
import random
import unittest
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from prisma import Prisma

from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.indexing import begin_index
from ragtime.search.retrieval import SearchResult, search
from ragtime.search.storage import SearchStore

_DATABASE = os.getenv("NATIVE_SEARCH_TEST_DATABASE_URL", "")
_BUILTIN = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "fixture")
_GENERATION = SearchGeneration(SearchScope("pdm", "fixture"), "active", _BUILTIN)
_VECTOR = [1.0] * 384


class _OffLoopMetadata(dict[str, Any]):
    def items(self) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return super().items()
        raise AssertionError("Serialized search metadata on the event loop")


class StorageLimitsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.db = MagicMock()
        self.tx = AsyncMock()
        self.tx.query_raw.return_value = [{"id": 12}]
        self.db.tx.return_value.__aenter__.return_value = self.tx
        self.db.query_raw = AsyncMock(return_value=[])
        self.store = SearchStore(self.db)
        self.payloads: list[str] = []

        async def insert(statement: str, scope_id: int, payload: str | None = None) -> int:
            if payload is None:
                return 0
            self.payloads.append(payload)
            return len(json.loads(payload))

        self.tx.execute_raw.side_effect = insert

    async def test_bounds_rows_and_encoded_bytes_including_json_escaping(self) -> None:
        large = SearchRecord("a", '界"\n' * 90_000)
        records = [replace(large, ordinal=i) for i in range(3)] + [SearchRecord("b", "small", i) for i in range(101)]
        await self.store.stage(_GENERATION, records)
        for payload in self.payloads:
            self.assertLessEqual(len(payload.encode()), 1024 * 1024)
            self.assertLessEqual(len(json.loads(payload)), 100)
        self.assertEqual([(r["path"], r["ordinal"]) for payload in self.payloads for r in json.loads(payload)], [(r.path, r.ordinal) for r in records])

    async def test_serializes_metadata_off_loop(self) -> None:
        await self.store.stage(_GENERATION, [SearchRecord("a", "body", metadata=_OffLoopMetadata(value="fixture"))])
        self.assertEqual(json.loads(self.payloads[0])[0]["metadata"], {"value": "fixture"})

    async def test_normalizes_declarations_separately_from_references(self) -> None:
        metadata = {"structure": {"definitions": [{"name": "Straße", "qualified_name": "A.Straße"}]}}
        await self.store.stage(_GENERATION, [SearchRecord("Dir\\Ａ.py", "body", identifiers=("read",), metadata=metadata)])
        row = json.loads(self.payloads[0])[0]
        self.assertEqual(set(row["exact_terms"]), {"dir", "dir/a.py", "a.py", "read", "strasse", "a.strasse"})
        self.assertEqual(set(row["primary_terms"]), {"dir/a.py", "a.py", "strasse", "a.strasse"})

    async def test_oversized_single_row_aborts_without_insert(self) -> None:
        with patch.object(self.store, "abort", new_callable=AsyncMock) as abort, self.assertRaises(ValueError):
            await self.store.stage(_GENERATION, [SearchRecord("a", "small", metadata={"escaped": "\n" * 524288})])
        self.assertFalse(self.payloads)
        abort.assert_awaited_once_with(_GENERATION)

    async def test_semantic_only_has_no_lexical_work_and_retains_pdm_filter(self) -> None:
        self.assertEqual(await self.store.candidates(_GENERATION.scope, "a", semantic_only=True), [])
        self.db.query_raw.assert_not_awaited()
        await self.store.candidates(_GENERATION.scope, "a", embedding=_VECTOR, semantic_only=True, document_type=" sLdAsM ")
        statement, *params = self.db.query_raw.await_args.args
        self.assertNotIn("tsquery", statement)
        self.assertNotIn("exact_terms", statement)
        self.assertIn("<=>", statement)
        self.assertEqual(params[-1], "SLDASM")

    async def test_coverage_rejects_non_pdm_filter_and_missing_generation(self) -> None:
        with self.assertRaises(ValueError):
            await self.store.embedding_coverage(replace(_GENERATION, scope=SearchScope("git", "fixture")), document_type="part")
        self.assertIsNone(await self.store.embedding_coverage(_GENERATION, document_type=" slDprt "))
        statement, *params = self.db.query_raw.await_args.args
        self.assertNotIn("count(", statement.lower())
        self.assertEqual(params[:3], ["pdm", "fixture", "active"])
        self.assertEqual(params[-1], "SLDPRT")


@unittest.skipUnless(_DATABASE, "Requires migrated disposable NATIVE_SEARCH_TEST_DATABASE_URL")
class StorageLimitDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        db = Prisma(datasource={"url": _DATABASE})
        await db.connect()
        self.addAsyncCleanup(db.disconnect)
        self.store = SearchStore(db)
        self.scope = SearchScope("pdm", uuid4().hex)
        self.addAsyncCleanup(self.store.delete, self.scope)

    async def authorize(self, scope: SearchScope) -> bool:
        return scope == self.scope

    async def test_declaration_and_filename_beat_more_than_channel_limit_of_references(self) -> None:
        records = [SearchRecord(f"a/{i:03}.py", f"return Widget({i})", identifiers=("Widget", "A.Widget", "Widget.py"), embedding=_VECTOR) for i in range(220)]
        records.extend(
            [
                SearchRecord(
                    "z/Widget.py",
                    "class Widget: pass",
                    metadata={"structure": {"definitions": [{"name": "Widget", "qualified_name": "A.Widget"}]}},
                    embedding=[0.0] + [1.0] * 383,
                ),
                SearchRecord("z/Widget.py/child", "body"),
            ]
        )
        for seed in (1, 2):
            random.Random(seed).shuffle(records)
            generation = await self.store.begin(self.scope, _BUILTIN, rebuild=True)
            await self.store.stage(generation, records)
            await self.store.publish(generation)
            for query in ("widget", "A.Widget", "Widget.py", "Z\\Ｗidget.py"):
                exact = [h for h in await self.store.candidates(self.scope, query, limit=2) if h.channel == "exact"]
                self.assertEqual((exact[0].record.path, exact[0].score), ("z/Widget.py", 2.0))
                if "\\" not in query:
                    self.assertEqual((exact[1].record.path, exact[1].score), ("a/000.py", 1.0))
            self.assertFalse(await self.store.candidates(self.scope, "definitions"))
            self.assertIn("structure", {h.channel for h in await self.store.candidates(self.scope, "widget")})
            best = await search("widget", store=self.store, scopes=[self.scope], reauthorize=self.authorize, mode="text", limit=1)
            self.assertEqual([hit.record.path for hit in best.hits], ["z/Widget.py"])
            self.assertEqual(best.coverage, {})
            nearest = await self.store.candidates(self.scope, "widget", limit=200, embedding=_VECTOR, semantic_only=True)
            self.assertEqual(len(nearest), 200)
            self.assertNotIn("z/Widget.py", [hit.record.path for hit in nearest])
            hybrid = await search(
                "widget", store=self.store, scopes=[self.scope], reauthorize=self.authorize, limit=1, embed_query=AsyncMock(return_value=_VECTOR)
            )
            self.assertTrue(hybrid.semantic_available)
            self.assertEqual([(hit.channel, hit.record.path) for hit in hybrid.hits], [("exact", "z/Widget.py")])

    async def test_coverage_and_semantic_only_follow_active_filtered_generation(self) -> None:
        active = await self.store.begin(self.scope, _BUILTIN)
        records = [
            SearchRecord("a", "needle", metadata={"document_type": "sldasm"}, embedding=_VECTOR),
            SearchRecord("b", "needle", metadata={"document_type": "SLDPRT"}),
        ]
        await self.store.stage(active, records)
        self.assertIsNone(await self.store.embedding_coverage(active))
        await self.store.publish(active)
        pending = await self.store.begin(self.scope, _BUILTIN)
        await self.store.stage(pending, [replace(records[1], embedding=_VECTOR)])
        self.assertEqual(await self.store.embedding_coverage(active), "partial")
        self.assertEqual(await self.store.embedding_coverage(active, document_type="sldprt"), "none")
        self.assertEqual(await self.store.embedding_coverage(active, document_type="SLDASM"), "complete")
        self.assertEqual(await self.store.embedding_coverage(active, document_type="SLDDRW"), "empty")
        self.assertIsNone(await self.store.embedding_coverage(replace(active, policy=replace(_BUILTIN, config_hash="other"))))
        for kind, expected in (("sldasm", ["semantic"]), ("sldprt", [])):
            hits = await self.store.candidates(self.scope, "needle", semantic_only=True, embedding=_VECTOR, document_type=kind)
            self.assertEqual([h.channel for h in hits], expected)
        await self.store.publish(pending)
        self.assertIsNone(await self.store.embedding_coverage(active))
        self.assertEqual(await self.store.embedding_coverage(pending), "complete")

    async def test_inference_failure_partial_repair_and_empty_inventory_have_distinct_results(self) -> None:
        parts = SearchRecord("1", "bearing parts", metadata={"document_type": "SLDPRT"})
        assembly = SearchRecord("2", "bearing assembly", metadata={"document_type": "SLDASM"})
        query_model = AsyncMock(return_value=_VECTOR)

        async def query(mode: str = "semantic", kind: str | None = None) -> SearchResult:
            return await search(
                "bearing", store=self.store, scopes=[self.scope], reauthorize=self.authorize, mode=mode, document_type=kind, embed_query=query_model
            )

        down = AsyncMock(side_effect=RuntimeError("pack unavailable"))
        async with await begin_index(self.store, self.scope, _BUILTIN, embed_documents=down) as writer:
            await writer.stage([parts, assembly])
            await writer.publish()
        unavailable = await query()
        self.assertEqual(unavailable.coverage, {self.scope: "none"})
        self.assertEqual(unavailable.unavailable_scopes, (self.scope,))
        self.assertFalse(unavailable.semantic_available)
        hybrid = await query("hybrid")
        self.assertCountEqual([hit.record for hit in hybrid.hits], [parts, assembly])
        query_model.assert_not_awaited()

        await self.store.fill_embeddings(writer.generation, [replace(parts, embedding=_VECTOR)])
        partial = await query()
        self.assertEqual(partial.coverage, {self.scope: "partial"})
        self.assertEqual([hit.record for hit in partial.hits], [parts])
        self.assertEqual((await query(kind="sldprt")).coverage, {self.scope: "complete"})
        self.assertEqual((await query(kind="sldasm")).coverage, {self.scope: "none"})

        repair = AsyncMock(return_value=[_VECTOR])
        async with await begin_index(self.store, self.scope, _BUILTIN, embed_documents=repair) as retry:
            await retry.publish()
        repair.assert_awaited_once_with(["bearing assembly"])
        complete = await query()
        self.assertEqual(complete.coverage, {self.scope: "complete"})
        self.assertCountEqual([hit.record for hit in complete.hits], [parts, assembly])

        async with await begin_index(self.store, self.scope, _BUILTIN, embed_documents=repair) as empty:
            await empty.remove([parts.path, assembly.path])
            await empty.publish()
        query_model.reset_mock()
        result = await query()
        self.assertEqual(result.coverage, {self.scope: "empty"})
        self.assertTrue(result.semantic_available)
        self.assertEqual((result.hits, result.missing_scopes, result.unavailable_scopes), ((), (), ()))
        query_model.assert_not_awaited()

    async def test_oversize_failure_and_unpublished_exit_preserve_last_generation(self) -> None:
        active = await self.store.begin(self.scope, _BUILTIN)
        original = SearchRecord("a", "before")
        await self.store.stage(active, [original])
        await self.store.publish(active)
        pending = await self.store.begin(self.scope, _BUILTIN)
        await self.store.stage(pending, [replace(original, content="replacement")])
        with self.assertRaises(ValueError):
            await self.store.stage(pending, [SearchRecord("b", "large", metadata={"body": "界" * 350_000})])
        with self.assertRaises(RuntimeError):
            await self.store.publish(pending)
        async with await begin_index(self.store, self.scope, _BUILTIN, search_mode="text") as idle:
            await idle.remove([original.path])
        with self.assertRaises(RuntimeError):
            await self.store.publish(idle.generation)
        self.assertEqual(await self.store.lookup(active, [(original.path, 0)]), [original])
