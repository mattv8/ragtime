import os
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

from prisma import Prisma
from psycopg import AsyncConnection, sql

from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.storage import SearchStore

TEXT = SearchPolicy("text", "", "", 0, "pgvector")
BUILTIN = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "fixture-fingerprint")
DATABASE = os.getenv("NATIVE_SEARCH_TEST_DATABASE_URL", "")


class SearchContractTests(unittest.TestCase):
    def test_rejects_partial_scope(self) -> None:
        for source, index_id in [(" ", "one"), ("git", "")]:
            with self.assertRaises(ValueError):
                SearchScope(source, index_id)

    def test_identity_is_source_qualified_and_channel_independent(self) -> None:
        scope = SearchScope("git", "one")
        record = SearchRecord("a.py", "test", 2)
        for channel in ("text", "exact"):
            self.assertEqual(SearchHit(scope, record, 1, channel).identity, (scope, "a.py", 2))


class SearchStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_pdm_document_type_requires_pdm_scope_and_binds_normalized_value(self) -> None:
        with self.assertRaises(ValueError):
            await SearchStore(None).candidates(SearchScope("git", "one"), "bearing", document_type="sldasm")
        db = AsyncMock()
        db.query_raw.return_value = []
        scope = SearchScope("pdm", "fixture")
        await SearchStore(db).candidates(scope, "bearing", document_type=" sLdAsm ")
        statement, *arguments = db.query_raw.await_args.args
        self.assertNotIn("SLDASM", statement)
        self.assertEqual(arguments[-1], "SLDASM")

    async def test_retry_only_accepts_bound_builtin_pgvector(self) -> None:
        store = SearchStore(None)
        for policy in (TEXT, replace(BUILTIN, backend="faiss"), replace(BUILTIN, config_hash="")):
            generation = SearchGeneration(SearchScope("userspace", "one"), "fixture", policy)
            with self.assertRaises(ValueError):
                await store.fill_embeddings(generation, [SearchRecord("one", "test", embedding=[1.0] * 384)])
            if policy.config_hash or policy.mode == "text":
                self.assertEqual(await store.missing_embeddings(generation), [])

    async def test_empty_lookup_does_not_query(self) -> None:
        generation = SearchGeneration(SearchScope("userspace", "one"), "fixture", TEXT)
        self.assertEqual(await SearchStore(None).lookup(generation, []), [])

    async def test_no_query_for_blank_input_or_nonpositive_limit(self) -> None:
        scope = SearchScope("git", "test")
        store = SearchStore(None)
        self.assertEqual(await store.candidates(scope, "  "), [])
        self.assertEqual(await store.candidates(scope, "test", limit=0), [])

    async def test_rejects_incompatible_vector_before_lookup(self) -> None:
        for embedding in ([1.0], [float("nan")] * 384, [0.0] * 384):
            with self.assertRaises(ValueError):
                await SearchStore(None).candidates(SearchScope("git", "one"), "test", embedding=embedding)

    async def test_malformed_policy_cannot_start_generation(self) -> None:
        for policy in (SearchPolicy("text", "builtin", "other", 384, "pgvector"), SearchPolicy("hybrid", "builtin", "fixture", 768, "pgvector")):
            with self.assertRaises(ValueError):
                await SearchStore(None).begin(SearchScope("git", "one"), policy)

    async def test_maps_bound_candidate_results(self) -> None:
        db = AsyncMock()
        scope = SearchScope("filesystem", "one")
        db.query_raw.return_value = [
            dict(
                path="a.py",
                content="line",
                ordinal=1,
                start_line=2,
                end_line=2,
                identifiers=["SomeID"],
                metadata={"structure": "Class"},
                score=1,
                channel="exact",
            )
        ]
        query = "ＳomeID'_%"
        hits = await SearchStore(db).candidates(scope, query)
        statement, source, index_id, *args = db.query_raw.await_args.args
        self.assertEqual((source, index_id), ("filesystem", "one"))
        self.assertIn("someid'_%", args)
        self.assertNotIn(query, statement)
        self.assertEqual(hits, [SearchHit(scope, SearchRecord("a.py", "line", 1, 2, 2, ("SomeID",), {"structure": "Class"}), 1, "exact")])


@unittest.skipUnless(DATABASE, "Requires NATIVE_SEARCH_TEST_DATABASE_URL pointing to a migrated disposable database")
class SearchMigrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_preserves_provider_identity_and_sets_only_new_defaults(self) -> None:
        migration = Path(__file__).resolve().parents[2] / "prisma/migrations/20261229120000_native_search/migration.sql"
        async with await AsyncConnection.connect(DATABASE) as db, db.transaction(force_rollback=True):
            schema = sql.Identifier("proof_" + uuid4().hex)
            await db.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
            await db.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(schema))
            await db.execute("CREATE TABLE app_settings (id text PRIMARY KEY, embedding_provider text, embedding_model text)")
            await db.execute("INSERT INTO app_settings VALUES ('old', 'ollama', 'external')")
            await db.execute(migration.read_bytes())
            await db.execute("INSERT INTO app_settings (id) VALUES ('new')")
            await db.execute(migration.read_bytes())
            result = await db.execute("SELECT id, search_mode, embedding_provider, embedding_model FROM app_settings ORDER BY id")
            self.assertEqual(await result.fetchall(), [("new", "hybrid", "builtin", "bge-small-en-v1.5"), ("old", "hybrid", "ollama", "external")])


@unittest.skipUnless(DATABASE, "Requires NATIVE_SEARCH_TEST_DATABASE_URL pointing to a migrated disposable database")
class SearchDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        db = Prisma(datasource={"url": DATABASE})
        await db.connect()
        self.addAsyncCleanup(db.disconnect)
        self.store = SearchStore(db)
        self.db = db
        self.scope = SearchScope("upload", uuid4().hex)
        self.addAsyncCleanup(self.store.delete, self.scope)

    async def test_pdm_document_type_precedes_every_channel_limit_with_cross_vault_distractors(self) -> None:
        scope = SearchScope("pdm", self.scope.index_id)
        other = SearchScope("pdm", uuid4().hex)
        self.addAsyncCleanup(self.store.delete, scope)
        self.addAsyncCleanup(self.store.delete, other)
        vector = [1.0] + [0.0] * 383

        def document(document_id: int, kind: str, vault: str = "fixture") -> SearchRecord:
            metadata = {"document_type": kind, "document_id": document_id, "filename": f"{document_id}.{kind}", "vault": vault, "structure": "bearing"}
            return SearchRecord(str(document_id), "bearing", identifiers=("bearing",), metadata=metadata, embedding=vector)

        assembly = replace(document(9999, "SLDASM"), embedding=[1.0, 0.1] + [0.0] * 382)
        current = await self.store.begin(scope, BUILTIN)
        await self.store.stage(current, [document(i, "SLDPRT") for i in range(1000, 1201)] + [assembly])
        await self.store.publish(current)
        foreign = await self.store.begin(other, BUILTIN)
        await self.store.stage(foreign, [document(1, "SLDASM", "foreign")])
        await self.store.publish(foreign)
        pending = await self.store.begin(scope, BUILTIN)
        await self.store.stage(pending, [document(2, "SLDASM", "pending")])
        unfiltered = await self.store.candidates(scope, "bearing", limit=200, embedding=vector)
        self.assertEqual(len(unfiltered), 800)
        self.assertEqual({hit.record.metadata["document_type"] for hit in unfiltered}, {"SLDPRT"})
        for query_vector in (None, vector):
            with self.subTest(semantic=query_vector is not None):
                hits = await self.store.candidates(scope, "bearing", limit=200, embedding=query_vector, document_type="sldasm")
                expected = ["exact", "structure", "text"] + (["semantic"] if query_vector is not None else [])
                self.assertCountEqual([hit.channel for hit in hits], expected)
                for hit in hits:
                    self.assertEqual((hit.scope, hit.record), (scope, replace(assembly, embedding=None)))
        self.assertEqual(await self.store.candidates(scope, "bearing", document_type="SLDDRW"), [])

    async def test_source_and_native_publication_commit_or_rollback_together(self) -> None:
        initial = await self.store.begin(self.scope, TEXT)
        await self.store.publish(initial)
        delta = await self.store.begin(self.scope, TEXT)
        await self.store.stage(delta, [SearchRecord("a", "pending")])
        with self.assertRaisesRegex(RuntimeError, "source rollback"):
            async with self.db.tx() as tx:
                await self.store.publish(delta, tx=tx)
                raise RuntimeError("source rollback")
        self.assertEqual(await self.store.active(self.scope), initial)

        async def fail_promotion(tx: Any) -> None:
            await tx.execute_raw("UPDATE native_search_scopes SET index_id = $1 WHERE source = $2 AND index_id = $3", "never", "upload", self.scope.index_id)
            raise RuntimeError("sidecar failed")

        with self.assertRaisesRegex(RuntimeError, "sidecar failed"):
            await self.store.publish(delta, before_publish=fail_promotion)
        self.assertEqual(await self.store.active(self.scope), initial)
        await self.store.publish(delta)
        self.assertEqual(await self.store.active(self.scope), delta)

    async def test_suppressed_promotion_rolls_back_to_previous_inventory(self) -> None:
        initial = await self.store.begin(self.scope, TEXT)
        await self.store.stage(initial, [SearchRecord("a", "prior")])
        await self.store.publish(initial)
        changed = await self.store.begin(self.scope, TEXT)
        await self.store.stage(changed, [SearchRecord("a", "next")])
        with self.assertRaises(RuntimeError):
            async with self.db.tx() as tx:
                await tx.execute_raw("CREATE FUNCTION pg_temp.suppress_promotion() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$")
                await tx.execute_raw(
                    "CREATE TRIGGER suppress_native_promotion BEFORE UPDATE ON native_search_files FOR EACH ROW EXECUTE FUNCTION pg_temp.suppress_promotion()"
                )
                await self.store.publish(changed, tx=tx)
                self.fail("A suppressed promotion left a staged replacement invisible")
        await self.store.abort(changed)
        self.assertEqual(await self.store.lookup(initial, [("a", 0)]), [SearchRecord("a", "prior")])

    async def test_delta_replaces_changed_paths_across_batches_only_on_publication(self) -> None:
        initial = await self.store.begin(self.scope, TEXT)
        await self.store.stage(initial, [SearchRecord(path, "original") for path in ("retain", "replace", "remove")])
        self.assertIsNone(await self.store.active(self.scope))
        await self.store.publish(initial)
        delta = await self.store.begin(self.scope, TEXT)
        for ordinal in range(2):
            await self.store.stage(delta, [SearchRecord("replace", "new", ordinal)])
        await self.store.remove(delta, ["remove"])
        self.assertEqual(await self.store.active(self.scope), initial)
        self.assertEqual(len(await self.store.candidates(self.scope, "original")), 3)
        await self.store.publish(delta)
        self.assertEqual(await self.store.active(self.scope), delta)
        self.assertEqual([h.record.path for h in await self.store.candidates(self.scope, "original")], ["retain"])
        self.assertEqual([h.record.ordinal for h in await self.store.candidates(self.scope, "new")], [0, 1])

    async def test_failed_or_stale_stage_cannot_replace_active(self) -> None:
        initial = await self.store.begin(self.scope, TEXT)
        await self.store.publish(initial)
        with self.assertRaises(ValueError):
            await self.store.begin(self.scope, BUILTIN)
        stale = await self.store.begin(self.scope, TEXT)
        current = await self.store.begin(self.scope, BUILTIN, rebuild=True)
        with self.assertRaises(RuntimeError):
            await self.store.publish(stale)
        await self.store.abort(stale)
        await self.store.stage(current, [SearchRecord("one", "test", embedding=[1.0] * 384)])
        with self.assertRaises(ValueError):
            await self.store.stage(current, [SearchRecord("two", "invalid vector", embedding=[1.0])])
        with self.assertRaises(RuntimeError):
            await self.store.publish(current)
        self.assertEqual(await self.store.active(self.scope), initial)

    async def test_pending_builtin_is_lexical_until_one_way_binding(self) -> None:
        pending = replace(BUILTIN, config_hash="")
        vector = [1.0] * 384
        record = SearchRecord("a", "first")
        initial = await self.store.begin(self.scope, pending)
        await self.store.stage(initial, [record])
        await self.store.publish(initial)
        self.assertEqual(await self.store.missing_embeddings(initial), [record])
        self.assertEqual(await self.store.lookup(initial, [("missing", 1), ("a", 0)]), [record])
        self.assertEqual([h.channel for h in await self.store.candidates(self.scope, "first", embedding=vector)], ["text"])
        invalid = await self.store.begin(self.scope, pending)
        with self.assertRaises(ValueError):
            await self.store.stage(invalid, [replace(record, embedding=vector)])
        bound = await self.store.begin(self.scope, BUILTIN)
        await self.store.stage(bound, [SearchRecord("b", "second", embedding=vector)])
        await self.store.publish(bound)
        self.assertFalse(await self.store.lookup(initial, [("a", 0)]))
        self.assertEqual(await self.store.lookup(bound, [("b", 0), ("a", 0)]), [SearchRecord("b", "second"), record])
        for policy in (pending, replace(BUILTIN, config_hash="changed")):
            with self.assertRaises(ValueError):
                await self.store.begin(self.scope, policy)

    async def test_retry_compares_generation_content_and_missing_status(self) -> None:
        generation = await self.store.begin(self.scope, BUILTIN)
        first = SearchRecord("a", "first")
        second = SearchRecord("b", "second")
        await self.store.stage(generation, [second, first])
        await self.store.publish(generation)
        self.assertEqual(await self.store.missing_embeddings(generation, limit=1), [first])
        self.assertEqual(await self.store.missing_embeddings(generation, after=("a", 0)), [second])
        vector = [1.0] * 384
        batch = [replace(first, embedding=vector), replace(second, content="wrong", embedding=vector)]
        self.assertEqual(await self.store.fill_embeddings(generation, batch), 1)
        self.assertEqual(await self.store.fill_embeddings(generation, batch), 0)
        self.assertEqual(await self.store.missing_embeddings(generation), [second])
        newer = await self.store.begin(self.scope, BUILTIN)
        await self.store.publish(newer)
        self.assertEqual(await self.store.missing_embeddings(generation), [])
        self.assertEqual(await self.store.fill_embeddings(generation, [replace(second, embedding=vector)]), 0)
        self.assertEqual(await self.store.missing_embeddings(newer), [second])

    async def test_channels_and_lifecycle_are_source_qualified(self) -> None:
        other = SearchScope("git", self.scope.index_id)
        renamed = SearchScope("upload", uuid4().hex)
        self.addAsyncCleanup(self.store.delete, renamed)
        self.addAsyncCleanup(self.store.delete, other)
        vector = [1.0] * 384
        for scope in (self.scope, other):
            generation = await self.store.begin(scope, BUILTIN)
            await self.store.stage(generation, [SearchRecord("Dir/A.py", scope.source, 0, 1, 1, ("ABC-123",), {"structure": "Thing"}, vector)])
            await self.store.publish(generation)
        await self.store.rename(self.scope, renamed)
        self.assertIsNone(await self.store.active(self.scope))
        for query, channel in [("dir/a.py", "exact"), ("abc-123", "exact"), ("Thing", "structure"), ("upload", "text"), ("unrelated", "semantic")]:
            hits = await self.store.candidates(renamed, query, embedding=vector)
            self.assertIn(channel, {h.channel for h in hits})
            self.assertEqual({h.record.content for h in hits}, {"upload"})
        await self.store.delete(renamed)
        self.assertFalse(await self.store.candidates(renamed, "upload"))
        self.assertTrue(await self.store.candidates(other, "git"))
