import asyncio
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch

from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.indexing import begin_index, records_for_chunks, records_for_text

_SCOPE = SearchScope("userspace", "workspace-3")
_BUILTIN = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack-1")
_VECTOR = [1.0] + [0.0] * 383


class RecordTests(unittest.TestCase):
    def test_text_has_global_ranges_and_distinct_symbol_identifiers(self) -> None:
        records = records_for_text("source.py", "class Data:\n    def load(self): return 3", metadata={"revision": 42})
        self.assertEqual([(record.ordinal, record.start_line, record.end_line) for record in records], [(0, 1, 1), (1, 2, 2)])
        self.assertIn("Data.load", records[1].identifiers)
        self.assertEqual(records[1].metadata["revision"], 42)

    def test_spooled_chunks_keep_exact_content_ordinals_and_adapter_metadata(self) -> None:
        metadata = {"table_name": "orders", "table_schema": "erp", "identifiers": ["erp.orders"]}
        records = records_for_chunks(
            "erp.orders",
            [" order_id ", "customer_id"],
            metadata=metadata,
            chunk_metadata=[{"start_line": 10, "end_line": 11, "identifiers": ["order_id"]}, {"identifiers": ["customer_id"]}],
            start_ordinal=12,
        )
        self.assertEqual([record.ordinal for record in records], [12, 13])
        self.assertEqual((records[0].content, records[0].start_line, records[0].end_line), (" order_id ", 10, 11))
        self.assertTrue({"erp.orders", "order_id", "orders"} <= set(records[0].identifiers))
        self.assertIn("customer_id", records[1].identifiers)
        self.assertNotIn("order_id", records[1].identifiers)
        self.assertEqual(metadata["identifiers"], ["erp.orders"])
        with self.assertRaises(ValueError):
            records_for_chunks("x", ["data"], chunk_metadata=[])

    def test_structured_chunks_and_text_have_the_same_secret_exclusions(self) -> None:
        self.assertEqual(records_for_chunks(".env.test", ["sensitive"]), [])
        self.assertEqual(records_for_chunks("settings.txt", ["safe", "password = fixture"]), [])
        self.assertEqual(records_for_text("config.py", "api_key = 'fixture'"), [])


class IndexingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = AsyncMock()
        self.store.begin.side_effect = lambda scope, policy, **kwargs: SearchGeneration(scope, "fresh", policy)
        self.store.missing_embeddings.return_value = []
        self.record = SearchRecord("src.py", "return result")

    async def test_model_free_and_external_backends_never_touch_the_local_runtime(self) -> None:
        for policy, mode in (
            (_BUILTIN, "text"),
            (SearchPolicy("text", "", "", 0, "pgvector"), None),
            (SearchPolicy("hybrid", "ollama", "example", 8, "faiss", "external"), None),
        ):
            with self.subTest(policy=policy), patch("ragtime.search.indexing.builtin_fingerprint") as fingerprint:
                embed = AsyncMock()
                async with await begin_index(self.store, _SCOPE, policy, search_mode=mode, embed_documents=embed) as writer:
                    await writer.stage([replace(self.record, embedding=_VECTOR)])
                    await writer.publish()
                self.assertIsNone(self.store.stage.await_args.args[1][0].embedding)
                fingerprint.assert_not_called()
                embed.assert_not_awaited()
        self.store.missing_embeddings.assert_not_awaited()

    async def test_pack_failure_and_mismatch_publish_text_without_relabeling_prior_vectors(self) -> None:
        for identity in ("", "pack-1"):
            with self.subTest(identity=identity), patch("ragtime.search.indexing.builtin_fingerprint", side_effect=OSError("missing")):
                async with await begin_index(self.store, _SCOPE, replace(_BUILTIN, config_hash=identity)) as writer:
                    self.assertFalse(writer.semantic_available)
                    self.assertEqual(writer.generation.policy.config_hash, identity)
                    await writer.stage([self.record])
                    await writer.publish()
                    self.assertIsNone(self.store.stage.await_args.args[1][0].embedding)
        with patch("ragtime.search.indexing.builtin_fingerprint", return_value="different"):
            async with await begin_index(self.store, _SCOPE, _BUILTIN) as writer:
                self.assertFalse(writer.semantic_available)
                self.assertEqual(writer.generation.policy, _BUILTIN)

    async def test_inference_failure_retries_only_on_another_generation(self) -> None:
        embed = AsyncMock(side_effect=RuntimeError("unavailable"))
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=embed) as writer:
            await writer.stage([self.record])
            await writer.stage([replace(self.record, ordinal=1)])
            await writer.publish()
        self.assertFalse(writer.semantic_available)
        self.assertEqual(embed.await_count, 1)
        self.assertEqual(self.store.publish.await_count, 1)
        self.store.missing_embeddings.assert_not_awaited()

    async def test_default_runtime_binds_pending_pack_and_repairs_only_missing_rows(self) -> None:
        pending = replace(_BUILTIN, config_hash="")
        self.store.missing_embeddings.side_effect = [[self.record], []]
        self.store.fill_embeddings.return_value = 1
        with (
            patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack-1"),
            patch("ragtime.search.indexing.get_builtin_embeddings") as model,
        ):
            model.return_value.aembed_documents = AsyncMock(return_value=[_VECTOR])
            async with await begin_index(self.store, _SCOPE, pending) as writer:
                await writer.publish()
            model.return_value.aembed_documents.assert_awaited_once_with(["return result"])
        self.assertEqual(writer.generation.policy, _BUILTIN)
        self.store.fill_embeddings.assert_awaited_once_with(writer.generation, [replace(self.record, embedding=_VECTOR)])

    async def test_stale_generation_stops_repairs_on_first_lost_update(self) -> None:
        self.store.missing_embeddings.return_value = [self.record]
        self.store.fill_embeddings.return_value = 0
        embed = AsyncMock(return_value=[_VECTOR])
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=embed) as writer:
            await writer.publish()
        self.assertEqual(embed.await_count, 1)

    async def test_repair_pages_advance_past_the_last_ordinal_even_with_many_rows_in_one_file(self) -> None:
        records = [replace(self.record, ordinal=i, content=f"row {i}") for i in range(73)]

        async def page(generation: SearchGeneration, *, limit: int, after: tuple[str, int] | None = None) -> list[SearchRecord]:
            return [record for record in records if after is None or (record.path, record.ordinal) > after][:limit]

        embedded: list[str] = []

        async def embed(texts: list[str]) -> list[list[float]]:
            embedded.extend(texts)
            return [_VECTOR for _ in texts]

        self.store.missing_embeddings.side_effect = page
        self.store.fill_embeddings.side_effect = lambda generation, rows: len(rows)
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=embed) as writer:
            await writer.publish()
        self.assertEqual(embedded, [f"row {i}" for i in range(73)])

    async def test_caller_transaction_defers_repair_until_commit_and_skips_on_rollback(self) -> None:
        embed = AsyncMock(return_value=[_VECTOR])
        self.store.active.return_value = None
        self.store.missing_embeddings.side_effect = [[self.record], []]
        self.store.fill_embeddings.return_value = 1
        with self.assertRaises(RuntimeError):
            async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=embed) as writer:
                await writer.publish(tx=object())
                raise RuntimeError("Caller rolled back")
        self.store.abort.assert_awaited_once_with(writer.generation)
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=embed) as writer:
            await writer.publish(tx=object())
            embed.assert_not_awaited()
            self.store.active.return_value = writer.generation
        embed.assert_awaited_once_with(["return result"])

    async def test_async_exit_stack_does_not_assume_caller_transaction_committed(self) -> None:
        self.store.active.return_value = None
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=AsyncMock()) as writer:
            await writer.publish(tx=object())
        self.store.abort.assert_awaited_once_with(writer.generation)
        self.store.missing_embeddings.assert_not_awaited()

    async def test_lost_commit_acknowledgement_requires_positive_generation_evidence(self) -> None:
        self.store.publish.side_effect = ConnectionError("uncertain")
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=AsyncMock()) as writer:
            self.store.active.return_value = writer.generation
            await writer.publish()
        self.store.abort.assert_not_awaited()
        self.store.active.return_value = None
        with self.assertRaises(ConnectionError):
            async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=AsyncMock()) as writer:
                await writer.publish()
        self.store.abort.assert_awaited_once_with(writer.generation)

    async def test_repair_failure_does_not_reverse_successful_publication(self) -> None:
        for error in (ConnectionError("offline"), asyncio.CancelledError()):
            with self.subTest(error=type(error)):
                self.store.missing_embeddings.side_effect = error
                writer = await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=AsyncMock())
                if isinstance(error, asyncio.CancelledError):
                    with self.assertRaises(asyncio.CancelledError):
                        async with writer:
                            await writer.publish()
                else:
                    async with writer:
                        await writer.publish()
                    self.assertFalse(writer.semantic_available)
                self.store.abort.assert_not_awaited()

    async def test_stages_bounded_batches_reusing_existing_vectors_and_exact_identity(self) -> None:
        async def embed(texts: list[str]) -> list[list[float]]:
            self.assertLessEqual(len(texts), 50)
            self.assertNotIn("precomputed", texts)
            return [_VECTOR for _ in texts]

        records = [replace(self.record, content="precomputed", embedding=_VECTOR)]
        records.extend(replace(self.record, ordinal=i) for i in range(1, 90))
        async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=embed) as writer:
            self.assertEqual(await writer.stage(records), 90)
            await writer.remove(["retired.py"])
            await writer.publish()
        written = [record for call in self.store.stage.await_args_list for record in call.args[1]]
        self.assertEqual([record.ordinal for record in written], list(range(90)))
        self.assertTrue(all(record.embedding == _VECTOR for record in written))
        self.store.remove.assert_awaited_once_with(writer.generation, ["retired.py"])
        self.store.abort.assert_not_awaited()
        with self.assertRaises(RuntimeError):
            await writer.stage(records)

    async def test_cancellation_and_failed_staging_never_publish(self) -> None:
        for error in (asyncio.CancelledError(), RuntimeError("staging failed")):
            with self.subTest(error=type(error)), self.assertRaises(type(error)):
                self.store.stage.side_effect = error
                async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=AsyncMock(return_value=[_VECTOR])) as writer:
                    await writer.stage([self.record])
                    await writer.publish()
        self.assertEqual(self.store.abort.await_count, 2)
        self.store.publish.assert_not_awaited()

    async def test_corrupt_vectors_do_not_enter_storage(self) -> None:
        for vector in ([1.0], [float("nan")] * 384):
            with self.subTest(size=len(vector)), self.assertRaises(ValueError):
                async with await begin_index(self.store, _SCOPE, _BUILTIN, embed_documents=AsyncMock()) as writer:
                    await writer.stage([replace(self.record, embedding=vector)])
        self.store.stage.assert_not_awaited()
