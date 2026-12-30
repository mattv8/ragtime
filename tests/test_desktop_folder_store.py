import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragtime.desktop_folder_store import FolderDelta, FolderStore
from ragtime.desktop_storage import open_desktop_storage
from ragtime.search.contracts import SearchRecord

MATCH = [1.0] + [0.0] * 383
OTHER = [0.0, 1.0] + [0.0] * 382


def _delta(*rows: tuple[str, int, str, str, list[float]], removed: tuple[str, ...] = ()) -> FolderDelta:
    delta = FolderDelta("m", set(removed))
    for path, ordinal, digest, text, vector in rows:
        delta.changed.setdefault(path, []).append(SearchRecord(path, text, ordinal, metadata={"source_hash": digest}, embedding=vector))
    return delta


class FolderStoreInputTests(unittest.TestCase):
    def test_fusion_keeps_exact_priority_scope_citations_and_lexical_fallback(self) -> None:
        base = {
            "grant_id": "a",
            "path": "notes.md",
            "ordinal": 0,
            "content": "other",
            "source_hash": "a1",
            "start_line": 1,
            "end_line": 3,
            "name_hit": False,
            "content_hit": False,
            "structure_hit": False,
            "text_score": 0.0,
            "similarity": 1.0,
        }
        with patch("psycopg.connect") as connect:
            cursor = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
            cursor.fetchall.return_value = [
                base,
                dict(base, ordinal=1, content="Motor.start", content_hit=True, start_line=3, similarity=float("nan")),
                dict(base, grant_id="b", content="def start():", structure_hit=True, similarity=None),
                dict(base, path="Motor.start.md", name_hit=True, similarity=None),
            ]
            matches = FolderStore("unused").search(["a", "b"], "pack", "Motor.start", MATCH)
        self.assertEqual([(r["grant_id"], r["path"]) for r in matches], [("a", "Motor.start.md"), ("a", "notes.md"), ("b", "notes.md")])
        self.assertEqual(matches[1]["start_line"], 3)
        self.assertGreater(matches[1]["score"], 0)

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
                store.publish("a", _delta(("ok", 0, "hash", "text", MATCH), ("bad", 0, "hash", "text", vector)))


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
        self.store.publish(
            "a",
            _delta(
                ("docs/name%_hit.md", 0, "h1", "first", OTHER),
                ("notes.md", 0, "h2", "unrelated", MATCH),
                ("notes.md", 1, "h2", "contains %_Hit", OTHER),
                ("abcHit.md", 0, "h3", "semantic", MATCH),
                ("a.md", 0, "h4", "far", OTHER),
            ),
        )
        self.store.publish("b", _delta(("notes.md", 0, "h6", "%_hit", MATCH)))
        self.store.publish("other", FolderDelta("old", changed=_delta(("wrong.md", 0, "h5", "other model", MATCH)).changed))
        results = self.store.search(["a"], "m", "%_HIT", MATCH)
        self.assertEqual([row["path"] for row in results], ["docs/name%_hit.md", "notes.md", "abcHit.md", "a.md"])
        self.assertEqual(results[1], {"grant_id": "a", "path": "notes.md", "ordinal": 1, "source_hash": "h2", "content": "contains %_Hit", "score": 0.0})
        self.assertEqual(results[2]["score"], 1.0)
        self.assertEqual(len(self.store.search(["a", "b", "other"], "m", "%_hit", MATCH)), 5)
        self.assertEqual([r["path"] for r in self.store.search(["other"], "m", "other model", MATCH)], ["wrong.md"])
        self.assertEqual(self.store.search(["a"], "", "absent", None), [])

    async def test_duplicate_rolls_back_replacement_and_removal_is_scoped(self) -> None:
        from psycopg.errors import UniqueViolation

        old = ("old", 0, "hash", "old", MATCH)
        new = ("new", 0, "hash", "new", MATCH)
        self.store.publish("a", _delta(old))
        self.store.publish("b", _delta(old))
        with self.assertRaises(UniqueViolation):
            self.store.publish("a", _delta(new, new, removed=("old",)))
        self.assertEqual([r["path"] for r in self.store.search(["a"], "m", "text", MATCH)], ["old"])
        self.store.publish("a", _delta(new, removed=("old",)))
        self.assertEqual([r["path"] for r in self.store.search(["a"], "m", "text", MATCH)], ["new"])
        self.store.remove("a")
        self.assertEqual([r["grant_id"] for r in self.store.search(["a", "b"], "m", "text", MATCH)], ["b"])

    async def test_limit_applies_after_deterministic_ordering(self) -> None:
        self.store.publish("a", _delta(*[(f"{i:03}.md", 0, "hash", "same", MATCH) for i in reversed(range(101))]))
        results = self.store.search(["a"], "m", "same", MATCH, 200)
        self.assertEqual([row["path"] for row in results], [f"{i:03}.md" for i in range(100)])
