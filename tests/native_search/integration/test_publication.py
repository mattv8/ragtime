"""Cross-boundary publication, search and vector compatibility against real pgvector."""

from __future__ import annotations

import asyncio
import os
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ragtime.search import local
from ragtime.search.contracts import SearchScope
from ragtime.search.policy import policy_from_settings
from ragtime.search.retrieval.server import search_server
from tests.native_search.integration.database import PACK, DatabaseCase


class PublicationTests(DatabaseCase):
    async def test_cancel_and_failed_promotion_keep_prior_inventory_and_search_results(self) -> None:
        from ragtime.search.indexing import begin_index, records_for_text  # inline-import: keep; opt-in writer

        scope = self.scope("filesystem")
        self.addAsyncCleanup(self.db.execute_raw, "DELETE FROM filesystem_embeddings WHERE id=$1", self.name)
        policy = policy_from_settings(self.settings)
        async with await begin_index(self.store, scope, policy) as writer:
            await writer.stage(records_for_text("guide.txt", "Lakeside overhaul"))
            await writer.stage(records_for_text("obsolete.txt", "Lakeside bearings"))
            await writer.publish()
        original = await self.active(scope)

        async def fail(tx: Any) -> None:
            await tx.execute_raw(
                "INSERT INTO filesystem_embeddings (id, index_name, file_path, chunk_index, content) VALUES ($1, $1, 'marker', 0, 'partial')", self.name
            )
            raise RuntimeError("inventory promotion interrupted")

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        for exception in (asyncio.CancelledError, RuntimeError):
            with self.subTest(failure=exception), self.assertRaisesRegex(exception, "inventory promotion interrupted" if exception is RuntimeError else ""):
                async with await begin_index(self.store, scope, policy) as writer:
                    await writer.stage(records_for_text("guide.txt", "Replacement guide"))
                    await writer.remove(["obsolete.txt"])
                    if exception is asyncio.CancelledError:
                        raise asyncio.CancelledError
                    await writer.publish(before_publish=fail)
            self.assertEqual(await self.active(scope), original)
            self.assertFalse(await self.db.query_raw("SELECT id FROM filesystem_embeddings WHERE id=$1", self.name))
            result = await search_server("Lakeside", scopes=[scope], reauthorize=allowed)
            self.assertCountEqual([hit.record.path for hit in result.hits], ["guide.txt", "obsolete.txt"])

    @unittest.skipUnless(os.getenv(PACK), "Requires the pinned offline embedding pack")
    async def test_unchanged_retry_repairs_vectors_beside_legacy_and_rejects_stale_pack_identity(self) -> None:
        from ragtime.search.indexing import begin_index, records_for_text  # inline-import: keep; opt-in writer

        assets = Path(os.environ[PACK])
        self.addAsyncCleanup(local.close_builtin_embeddings)
        self.enterContext(patch.object(local, "_SERVER_ASSETS", assets))
        self.settings.search_mode = "hybrid"
        scope = self.scope("filesystem")
        self.addAsyncCleanup(self.db.execute_raw, "DELETE FROM filesystem_embeddings WHERE id=$1", self.name)
        await self.db.execute_raw(
            """INSERT INTO filesystem_embeddings (id, index_name, file_path, chunk_index, content, embedding)
               VALUES ($1, $1, 'legacy.txt', 0, 'legacy', array_fill(1::real, ARRAY[1536])::vector)""",
            self.name,
        )
        policy = policy_from_settings(self.settings)
        async with await begin_index(self.store, scope, policy, asset_dir=self.root / "missing") as writer:
            await writer.stage(records_for_text("electrical.txt", "Disconnect mains power before replacing a blown fuse."))
            await writer.stage(records_for_text("garden.txt", "The best time to plant lettuce is in early spring."))
            await writer.publish()
        pending = await self.active(scope)
        self.assertFalse(pending.policy.config_hash)
        self.assertEqual(len(await self.store.missing_embeddings(pending, limit=1)), 1)

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        lexical = await search_server("lettuce", scopes=[scope], reauthorize=allowed)
        self.assertFalse(lexical.semantic_available)
        self.assertEqual([hit.record.path for hit in lexical.hits], ["garden.txt"])
        async with await begin_index(self.store, scope, pending.policy, asset_dir=assets) as writer:
            await writer.publish()
        repaired = await self.active(scope)
        self.assertEqual(repaired.policy.config_hash, local.builtin_fingerprint(asset_dir=assets))
        self.assertFalse(await self.store.missing_embeddings(repaired))
        result = await search_server("How can I safely change a circuit protector?", mode="semantic", scopes=[scope], reauthorize=allowed)
        self.assertTrue(result.semantic_available)
        self.assertEqual(result.hits[0].record.path, "electrical.txt")
        self.assertEqual(result.hits[0].channel, "semantic")
        self.assertEqual(
            await self.db.query_raw("SELECT vector_dims(embedding) AS dims, content FROM filesystem_embeddings WHERE id=$1", self.name),
            [{"dims": 1536, "content": "legacy"}],
        )

        stale = self.scope("git")
        old_policy = replace(repaired.policy, config_hash="0" * 64)
        generation = await self.store.begin(stale, old_policy)
        (catalog,) = records_for_text("stale.txt", "Obsolete fuse catalog")
        await self.store.stage(generation, [replace(catalog, embedding=[1.0] + [0.0] * 383)])
        await self.store.publish(generation)

        async def allow_stale(candidate: SearchScope) -> bool:
            return candidate == stale

        mismatch = await search_server("fuse", scopes=[stale], reauthorize=allow_stale)
        self.assertFalse(mismatch.semantic_available)
        self.assertEqual([hit.record.path for hit in mismatch.hits], ["stale.txt"])
        self.assertFalse((await search_server("fuse", mode="semantic", scopes=[stale], reauthorize=allow_stale)).hits)
