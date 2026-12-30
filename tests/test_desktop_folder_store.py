import os
import secrets
import tempfile
import unittest
from datetime import datetime, timezone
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
    def test_before_commit_exceptions_reach_connection_context(self) -> None:
        for method in ("publish", "touch_indexed"):
            with self.subTest(method=method), patch("psycopg.connect") as connect:
                connection = connect.return_value
                db = connection.__enter__.return_value
                error = RuntimeError("write failed")

                def before_commit() -> None:
                    connection.__exit__.assert_not_called()
                    if method == "publish":
                        db.cursor.return_value.__enter__.return_value.execute.assert_called()
                    else:
                        db.execute.assert_called()
                    raise error

                with self.assertRaisesRegex(RuntimeError, "write failed"):
                    store = FolderStore("unused")
                    if method == "publish":
                        store.publish("a", FolderDelta("pack"), before_commit=before_commit)
                    else:
                        store.touch_indexed("a", "pack", before_commit=before_commit)
                self.assertIs(connection.__exit__.call_args.args[1], error)

    def test_prune_prefix_rejects_invalid_prefix_without_connecting(self) -> None:
        with patch("psycopg.connect") as connect:
            for prefix in ("", "git:%", "git:_"):
                with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "Invalid prefix"):
                    FolderStore("unused").prune_prefix(prefix, [])
            connect.assert_not_called()

    def test_prune_prefix_deletes_both_tables_with_parameters(self) -> None:
        with patch("psycopg.connect") as connect:
            db = connect.return_value.__enter__.return_value
            FolderStore("unused").prune_prefix("git:", ("git:keep",))
        self.assertEqual(db.execute.call_count, 2)
        for call, table in zip(db.execute.call_args_list, ("desktop_folder_chunks", "desktop_folder_indexes"), strict=True):
            sql, params = call.args
            self.assertEqual(sql, f"DELETE FROM {table} WHERE starts_with(grant_id, %s) AND NOT (grant_id = ANY(%s))")
            self.assertEqual(params, ("git:", ["git:keep"]))

    def test_publish_refreshes_index_timestamp_unconditionally(self) -> None:
        with patch("psycopg.connect") as connect:
            cursor = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
            FolderStore("unused").publish("a", FolderDelta("pack"))
        sql, params = cursor.execute.call_args_list[0].args
        self.assertIn("now(), %s)", sql)
        self.assertIn("last_indexed_at = excluded.last_indexed_at", sql)
        self.assertNotIn("WHERE", sql.upper())
        self.assertEqual(params, ("a", "pack", None))

    def test_publish_records_source_revision_in_index_upsert(self) -> None:
        with patch("psycopg.connect") as connect:
            cursor = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
            FolderStore("unused").publish("git:a", FolderDelta("pack"), source_revision="rev1")
        sql, params = cursor.execute.call_args_list[0].args
        self.assertIn("source_revision", sql)
        self.assertEqual(params, ("git:a", "pack", "rev1"))

    def test_touch_indexed_upserts_timestamp(self) -> None:
        with patch("psycopg.connect") as connect:
            db = connect.return_value.__enter__.return_value
            FolderStore("unused").touch_indexed("a", "pack")
        sql, params = db.execute.call_args.args
        self.assertIn("ON CONFLICT", sql)
        self.assertIn("last_indexed_at = excluded.last_indexed_at", sql)
        self.assertEqual(params, ("a", "pack", None))

    def test_touch_indexed_records_source_revision(self) -> None:
        with patch("psycopg.connect") as connect:
            db = connect.return_value.__enter__.return_value
            FolderStore("unused").touch_indexed("git:a", "pack", source_revision="rev1")
        sql, params = db.execute.call_args.args
        self.assertIn("source_revision = COALESCE(excluded.source_revision", sql)
        self.assertEqual(params, ("git:a", "pack", "rev1"))

    def test_empty_source_revisions_needs_no_connection(self) -> None:
        with patch("psycopg.connect") as connect:
            self.assertEqual(FolderStore("unused").source_revisions([]), {})
            connect.assert_not_called()

    def test_source_revisions_maps_rows_by_grant(self) -> None:
        with patch("psycopg.connect") as connect:
            db = connect.return_value.__enter__.return_value
            db.execute.return_value.fetchall.return_value = [("git:a", "rev1"), ("git:b", None)]
            result = FolderStore("unused").source_revisions(["git:a", "git:b"])
        self.assertEqual(result, {"git:a": "rev1", "git:b": None})
        sql, params = db.execute.call_args.args
        self.assertIn("source_revision FROM desktop_folder_indexes WHERE grant_id = ANY(%s)", sql)
        self.assertEqual(params, (["git:a", "git:b"],))

    def test_empty_stats_needs_no_connection(self) -> None:
        with patch("psycopg.connect") as connect:
            self.assertEqual(FolderStore("unused").stats([]), {})
            connect.assert_not_called()

    def test_stats_returns_typed_values_and_omits_missing_grants(self) -> None:
        timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc)
        with patch("psycopg.connect") as connect:
            db = connect.return_value.__enter__.return_value
            db.execute.return_value = [
                ("a", 2, 3, 2000, timestamp, 2, "pack"),
                ("b", 1, 1, 42, None, 0, "legacy"),
                ("missing", 0, 0, 0, None, 0, ""),
            ]
            result = FolderStore("unused").stats(["a", "b", "missing"])
        self.assertEqual(
            result,
            {
                "a": {
                    "file_count": 2,
                    "chunk_count": 3,
                    "size_bytes": 2000,
                    "last_indexed_at": "2026-01-02T00:00:00+00:00",
                    "embedded_count": 2,
                    "fingerprint": "pack",
                },
                "b": {"file_count": 1, "chunk_count": 1, "size_bytes": 42, "last_indexed_at": None, "embedded_count": 0, "fingerprint": "legacy"},
            },
        )
        self.assertEqual(db.execute.call_count, 1)
        self.assertEqual(db.execute.call_args.args[1], (["a", "b", "missing"],))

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
