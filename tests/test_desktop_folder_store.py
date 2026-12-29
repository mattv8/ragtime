import os
import secrets
import tempfile
import unittest
from pathlib import Path

from ragtime.desktop_folder_store import FolderStore
from ragtime.desktop_storage import open_desktop_storage

MATCH = [1.0] + [0.0] * 383
OTHER = [0.0, 1.0] + [0.0] * 382


class FolderStoreInputTests(unittest.TestCase):
    def test_empty_search_needs_no_connection(self) -> None:
        store = FolderStore("invalid")
        self.assertEqual(store.search([], "model", "text", MATCH), [])
        self.assertEqual(store.search(["a"], "model", "  ", MATCH), [])
        self.assertEqual(store.search(["a"], "model", "text", MATCH, 0), [])

    def test_invalid_vectors_fail_before_connecting(self) -> None:
        store = FolderStore("invalid")
        malformed: list[list[float]] = [MATCH[:-1], MATCH + [0.0], [True] * 384, [float("inf")] * 384, [float("nan")] * 384]
        for vector in malformed:
            with self.assertRaises(ValueError):
                store.search(["a"], "model", "text", vector)
            with self.assertRaises(ValueError):
                store.replace("a", [("ok", 0, "model", "hash", "text", MATCH), ("bad", 0, "model", "hash", "text", vector)])


@unittest.skipUnless(os.environ.get("RAGTIME_DESKTOP_TEST_PAYLOAD"), "requires private desktop PostgreSQL payload")
class FolderStoreDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"])
        storage = open_desktop_storage(Path(directory.name), payload, secrets.token_urlsafe(32))
        self.store = FolderStore(await storage.__aenter__())
        self.addAsyncCleanup(storage.__aexit__, None, None, None)

    async def test_literal_name_then_content_then_similarity_and_one_chunk_per_file(self) -> None:
        self.store.replace(
            "a",
            [
                ("docs/name%_hit.md", 0, "m", "h1", "first", OTHER),
                ("notes.md", 0, "m", "h2", "unrelated", MATCH),
                ("notes.md", 1, "m", "h2", "contains %_Hit", OTHER),
                ("abcHit.md", 0, "m", "h3", "semantic", MATCH),
                ("a.md", 0, "m", "h4", "far", OTHER),
                ("wrong%_hit.md", 0, "old", "h5", "other model", MATCH),
            ],
        )
        self.store.replace("b", [("notes.md", 0, "m", "h6", "%_hit", MATCH)])
        results = self.store.search(["a"], "m", "%_HIT", MATCH)
        self.assertEqual([row["path"] for row in results], ["docs/name%_hit.md", "notes.md", "abcHit.md", "a.md"])
        self.assertEqual(results[1], {"grant_id": "a", "path": "notes.md", "ordinal": 1, "source_hash": "h2", "content": "contains %_Hit", "score": 0.0})
        self.assertEqual(results[2]["score"], 1.0)
        self.assertEqual(len(self.store.search(["a", "b"], "m", "%_hit", MATCH)), 5)

    async def test_duplicate_rolls_back_replacement_and_removal_is_scoped(self) -> None:
        from psycopg.errors import UniqueViolation

        old = ("old", 0, "m", "hash", "old", MATCH)
        new = ("new", 0, "m", "hash", "new", MATCH)
        self.store.replace("a", [old])
        self.store.replace("b", [old])
        with self.assertRaises(UniqueViolation):
            self.store.replace("a", [new, new])
        self.assertEqual([r["path"] for r in self.store.search(["a"], "m", "text", MATCH)], ["old"])
        self.store.replace("a", [new])
        self.assertEqual([r["path"] for r in self.store.search(["a"], "m", "text", MATCH)], ["new"])
        self.store.remove("a")
        self.assertEqual([r["grant_id"] for r in self.store.search(["a", "b"], "m", "text", MATCH)], ["b"])

    async def test_limit_applies_after_deterministic_ordering(self) -> None:
        self.store.replace("a", [(f"{i:03}.md", 0, "m", "hash", "same", MATCH) for i in reversed(range(101))])
        results = self.store.search(["a"], "m", "same", MATCH, 200)
        self.assertEqual([row["path"] for row in results], [f"{i:03}.md" for i in range(100)])
