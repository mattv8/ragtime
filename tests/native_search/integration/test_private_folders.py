"""Production folder DDL and private grant lifecycle, using only the explicitly selected disposable database."""

from __future__ import annotations

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from ragtime.search import local
from tests.native_search.integration.database import PACK, DatabaseCase


class DesktopTests(DatabaseCase):
    def bootstrap(self) -> None:
        import psycopg  # inline-import: keep; only Desktop DB checks need psycopg

        from ragtime.desktop_storage import ensure_folder_schema  # inline-import: keep

        with psycopg.connect(self.url) as db:
            identity = db.execute("SELECT current_database(), current_schema()").fetchone()
            self.assertEqual(identity, (self.database_name, "public"))
            ensure_folder_schema(db)

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from ragtime.desktop_folders import DesktopFolders  # inline-import: keep; opt-in Desktop surface

        await asyncio.to_thread(self.bootstrap)
        self.notes = self.root / "notes"
        self.notes.mkdir()
        payload = Path(os.environ[PACK]).parent if os.getenv(PACK) else self.root
        self.folders = DesktopFolders(self.root / "profile", payload, self.url)
        self.addAsyncCleanup(self.folders.close)

    async def rows(self, grant: str) -> dict[str, dict]:
        rows = await self.db.query_raw(
            """SELECT path, xmin::text AS version, ctid::text AS location, source_hash, content, fingerprint, vector_dims(embedding) AS dims
               FROM desktop_folder_chunks WHERE grant_id = $1 ORDER BY path""",
            grant,
        )
        return {row["path"]: row for row in rows}

    async def test_repeated_folder_bootstrap_preserves_a_legacy_unbound_vector(self) -> None:
        self.addCleanup(self.folders.store.remove, self.name)
        await self.db.execute_raw(
            """INSERT INTO desktop_folder_chunks(grant_id, path, ordinal, source_hash, content, fingerprint, embedding)
               VALUES ($1, 'manual.txt', 0, 'previous', 'Archive manual', 'prior-pack', array_fill(1::real, ARRAY[384])::vector)""",
            self.name,
        )
        before = await self.rows(self.name)
        await asyncio.to_thread(self.bootstrap)
        self.assertEqual(await self.rows(self.name), before)
        self.assertEqual(before["manual.txt"]["dims"], 384)
        self.assertFalse(self.folders.store.has_vectors([self.name], "other-pack"))
        self.assertTrue(self.folders.store.has_vectors([self.name], "prior-pack"))

    async def test_text_grant_excludes_code_from_chat_and_preserves_unchanged_rows(self) -> None:
        (self.notes / "manual.txt").write_text("Hightower procedures", encoding="utf-8")
        (self.notes / "service.py").write_text("def rebuild_rotor():\n    return 7\n", encoding="utf-8")
        (self.notes / "draft.txt").write_text("Old fixture", encoding="utf-8")
        with (
            patch.object(local, "builtin_fingerprint", side_effect=AssertionError("text read a pack")) as fingerprint,
            patch.object(local, "get_builtin_embeddings", side_effect=AssertionError("text loaded a model")) as model,
        ):
            grant = await self.folders.grant(self.notes, search_mode="text", include_code=True)
            await self.folders.wait(grant)
            self.addCleanup(self.folders.store.remove, grant)
            before = await self.rows(grant)
            self.assertEqual(set(before), {"manual.txt", "service.py", "draft.txt"})
            self.assertTrue(all(row["dims"] is None for row in before.values()))
            self.assertFalse(await self.folders.search("rebuild_rotor", grant))
            (hit,) = await self.folders.search("rebuild_rotor", grant, local=True)
            self.assertEqual((hit["path"], hit["start_line"]), ("service.py", 1))
            (self.notes / "manual.txt").write_text("Revised procedures", encoding="utf-8")
            (self.notes / "draft.txt").unlink()
            self.assertFalse(await self.folders.search("Hightower", grant))
            await self.folders.scan(grant)
            await self.folders.wait(grant)
            after = await self.rows(grant)
            self.assertEqual(set(after), {"manual.txt", "service.py"})
            self.assertEqual(before["service.py"], after["service.py"])
            (hit,) = await self.folders.search("Revised", grant)
            self.assertEqual(hit["path"], "manual.txt")
            fingerprint.assert_not_called()
            model.assert_not_called()
        await self.folders.remove(grant)
        self.assertFalse(await self.folders.search("Revised", grant))
        self.assertFalse(await self.rows(grant))
        self.assertFalse(await self.db.query_raw("SELECT 1 FROM desktop_folder_indexes WHERE grant_id=$1", grant))

    @unittest.skipUnless(os.getenv(PACK), "Requires the pinned offline embedding pack")
    async def test_hybrid_grant_persists_real_vectors_and_ranks_a_paraphrase(self) -> None:
        assets = Path(os.environ[PACK])
        if assets != self.folders.assets:
            self.enterContext(patch.object(self.folders, "assets", assets))
        (self.notes / "first.txt").write_text("Keep garden vegetables cool after harvesting.", encoding="utf-8")
        (self.notes / "second.txt").write_text("Disconnect mains power before replacing a blown fuse.", encoding="utf-8")
        grant = await self.folders.grant(self.notes, search_mode="hybrid")
        await self.folders.wait(grant)
        self.addCleanup(self.folders.store.remove, grant)
        (status,) = await self.folders.list_folders()
        self.assertEqual(status["state"], "ready")
        self.assertTrue(status["semantic_available"])
        stored = await self.rows(grant)
        self.assertEqual(len(stored), 2)
        identity = local.builtin_fingerprint(asset_dir=assets)
        self.assertEqual({(r["fingerprint"], r["dims"]) for r in stored.values()}, {(identity, 384)})
        query = "How can I safely change a circuit protector?"
        (hit,) = await self.folders.search(query, grant, limit=1)
        self.assertEqual(hit["path"], "second.txt")
        await self.folders.scan(grant)
        await self.folders.wait(grant)
        self.assertEqual(await self.rows(grant), stored)
        await self.folders.scan(grant, search_mode="text")
        await self.folders.wait(grant)
        self.assertFalse(await self.folders.search(query, grant))
