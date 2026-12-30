import asyncio
import json
import shutil
import sqlite3
import tempfile
import threading
import time
import unittest
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from ragtime.core.datetimes import utc_now
from ragtime.indexer import faiss_refresh, filesystem_service, vector_backends, vector_utils
from ragtime.indexer.faiss_artifacts import _build_faiss_generation
from ragtime.indexer.faiss_refresh import FolderIdentity, FolderSnapshot, embed_folder_query
from ragtime.indexer.filesystem_service import FilesystemIndexerService
from ragtime.indexer.models import (
    AppSettings,
    FilesystemConnectionConfig,
    FilesystemFileMetadata,
    FilesystemIndexJob,
    FilesystemIndexStatus,
    VectorStoreType,
)
from ragtime.indexer.resource_governor import IndexingResourceGovernor, MiB, _Metrics, resource_governor
from ragtime.indexer.vector_backends import PgVectorBackend
from ragtime.search import local
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import server
from ragtime.tools import filesystem_indexer


class FolderSnapshotAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.governor = IndexingResourceGovernor(sampler=lambda: _Metrics(time.monotonic(), 4096 * MiB, 3000 * MiB, cpu_capacity=1.0))
        self.enterContext(patch("ragtime.indexer.resource_governor.resource_governor", self.governor))
        self.enterContext(patch("ragtime.indexer.faiss_refresh.resource_governor", self.governor))
        self.enterContext(patch("ragtime.core.faiss_concurrency.get_app_settings", return_value={}))
        await self.governor.start()
        self.addAsyncCleanup(self.governor.stop)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("index.faiss", "index.pkl"):
            (self.folder / name).write_bytes(b"fixture")
        self.identity = FolderIdentity("tool", "pack")
        self.snapshot = FolderSnapshot(MagicMock(), {})
        self.read = self.enterContext(patch.object(FolderSnapshot, "_read", return_value=self.snapshot))

    async def load(self, lifetime: AsyncExitStack | None = None) -> FolderSnapshot:
        return await FolderSnapshot.load(self.folder, None, "manuals", self.identity, {}, 384, lifetime=lifetime)

    def available_threads(self) -> int:
        with self.governor.native_embedding(MiB) as (threads, _):
            return threads

    def assert_released(self) -> None:
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)
        self.assertEqual(self.available_threads(), 1)

    async def test_private_snapshot_releases_cpu_but_retains_memory_and_identity_until_spooled(self) -> None:
        async with AsyncExitStack() as lifetime:
            snapshot = await self.load(lifetime)
            self.assertEqual(FolderSnapshot.models[snapshot.store], self.identity.model)
            self.assertGreater(self.governor.snapshot()["committed_bytes"], 0)
            self.assertEqual(self.available_threads(), 1)
        self.assert_released()

    async def test_startup_snapshot_releases_entire_lease_on_return(self) -> None:
        await self.load()
        self.assert_released()

    async def test_failed_private_read_releases_resources_on_lifetime_exit(self) -> None:
        self.read.side_effect = OSError("unreadable generation")
        with self.assertRaises(OSError):
            async with AsyncExitStack() as lifetime:
                await self.load(lifetime)
        self.assert_released()

    async def test_cancelled_private_read_keeps_cpu_until_worker_finishes(self) -> None:
        started = asyncio.Event()
        finish = threading.Event()
        loop = asyncio.get_running_loop()

        def read(*args: object) -> FolderSnapshot:
            loop.call_soon_threadsafe(started.set)
            if not finish.wait(5):
                raise TimeoutError("snapshot reader blocked")
            return self.snapshot

        self.read.side_effect = read
        async with AsyncExitStack() as lifetime:
            task = asyncio.create_task(self.load(lifetime))
            try:
                await asyncio.wait_for(started.wait(), 3)
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
                self.assertEqual(self.available_threads(), 0)
                self.assertGreater(self.governor.snapshot()["committed_bytes"], 0)
            finally:
                finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assert_released()


class FolderPublicationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root))
        self.backend = vector_backends.FaissBackend()
        self.stage = self.backend.begin_folder_update("manuals")
        artifact = self.backend._artifact_root("manuals")
        self.previous = artifact / ".generations" / ("a" * 32)
        staged = root / ("b" * 32)
        for generation in (self.previous, staged):
            generation.mkdir(parents=True)
            for filename in ("index.faiss", "index.pkl"):
                (generation / filename).write_text(generation.name)
        self.backend._write_serving_generation(artifact, self.previous)
        self.backend._staged_indexes[self.stage] = staged
        self.old_store = MagicMock()
        self.new_store = MagicMock()
        self.backend._loaded_indexes["manuals"] = self.old_store
        db = MagicMock()
        self.unfenced_inventory = AsyncMock(return_value=[])
        db.filesystemfilemetadata.find_many = self.unfenced_inventory
        self.connection = sqlite3.connect(":memory:")
        self.addCleanup(self.connection.close)
        self.connection.execute("CREATE TABLE filesystem_file_metadata (index_name TEXT, generation TEXT)")
        self.connection.execute("INSERT INTO filesystem_file_metadata VALUES ('manuals', 'old'), (?, 'new')", (self.stage,))
        self.connection.commit()
        self.tx = MagicMock()
        self.tx.execute_raw = AsyncMock(side_effect=self.connection.execute)
        self.tx.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        db.tx = self.transaction
        self.enterContext(patch.object(vector_backends, "get_db", return_value=db))

    @asynccontextmanager
    async def transaction(self, **kwargs: int) -> AsyncIterator[MagicMock]:
        with self.connection:
            yield self.tx

    def serving_metadata(self) -> str:
        return self.connection.execute("SELECT generation FROM filesystem_file_metadata WHERE index_name = 'manuals'").fetchone()[0]

    async def test_owner_fence_runs_before_snapshot_and_promotion_in_commit_transaction(self) -> None:
        staged = self.backend._staged_indexes[self.stage]

        async def fence(tx: MagicMock) -> None:
            self.assertIs(tx, self.tx)
            tx.execute_raw.assert_not_awaited()
            tx.filesystemfilemetadata.find_many.assert_not_awaited()
            self.assertTrue(staged.is_dir())
            self.assertEqual(self.backend._serving_index_path("manuals"), self.previous)
            self.assertEqual(self.serving_metadata(), "old")

        async def publish(tx: MagicMock) -> None:
            self.assertIs(tx, self.tx)
            self.assertEqual(self.serving_metadata(), "new")
            self.assertEqual(self.backend._serving_index_path("manuals").name, staged.name)

        owner = AsyncMock(side_effect=fence)
        records = AsyncMock(side_effect=publish)
        await self.backend.publish_staged_index(self.stage, "manuals", replacement=self.new_store, files={}, before_promote=owner, before_commit=records)
        owner.assert_awaited_once_with(self.tx)
        records.assert_awaited_once_with(self.tx)
        self.unfenced_inventory.assert_not_awaited()
        self.assertIs(self.backend._loaded_indexes["manuals"], self.new_store)

    async def test_denied_owner_never_moves_staging_writes_pointer_or_mutates_rows(self) -> None:
        staged = self.backend._staged_indexes[self.stage]
        owner = AsyncMock(side_effect=PermissionError("owner changed"))
        records = AsyncMock()
        with (
            patch.object(self.backend, "_write_serving_generation") as publish,
            patch.object(self.backend, "_restore_serving_manifest") as restore,
            self.assertRaises(PermissionError),
        ):
            await self.backend.publish_staged_index(self.stage, "manuals", replacement=self.new_store, files={}, before_promote=owner, before_commit=records)
        owner.assert_awaited_once_with(self.tx)
        records.assert_not_awaited()
        publish.assert_not_called()
        restore.assert_not_called()
        self.unfenced_inventory.assert_not_awaited()
        self.tx.execute_raw.assert_not_awaited()
        self.assertEqual(self.serving_metadata(), "old")
        self.assertTrue(staged.is_dir())
        self.assertEqual(self.backend._serving_index_path("manuals"), self.previous)
        self.assertIs(self.backend._loaded_indexes["manuals"], self.old_store)

    async def test_publish_records_after_metadata_before_commit_and_hot_swap(self) -> None:
        async def publish(tx: MagicMock) -> None:
            self.assertIs(tx, self.tx)
            tx.filesystemfilemetadata.find_many.assert_awaited_once()
            self.assertTrue(self.connection.in_transaction)
            self.assertEqual(self.serving_metadata(), "new")
            self.assertIs(self.backend._loaded_indexes["manuals"], self.old_store)

        hook = AsyncMock(side_effect=publish)
        await self.backend.publish_staged_index(self.stage, "manuals", replacement=self.new_store, files={}, before_commit=hook)
        hook.assert_awaited_once_with(self.tx)
        self.assertFalse(self.connection.in_transaction)
        self.assertEqual(self.serving_metadata(), "new")
        self.assertEqual(self.backend._serving_index_path("manuals").name, "b" * 32)
        self.assertIs(self.backend._loaded_indexes["manuals"], self.new_store)

    async def test_record_failure_rolls_back_metadata_and_restores_prior_generation(self) -> None:
        await self.assert_rollback(ValueError("record publication failed"))

    async def test_record_cancellation_restores_prior_generation(self) -> None:
        await self.assert_rollback(asyncio.CancelledError())

    async def assert_rollback(self, failure: BaseException) -> None:
        hook = AsyncMock(side_effect=failure)
        with self.assertRaises(type(failure)):
            await self.backend.publish_staged_index(self.stage, "manuals", replacement=self.new_store, files={}, before_commit=hook)
        hook.assert_awaited_once_with(self.tx)
        self.assertFalse(self.connection.in_transaction)
        self.assertEqual(self.serving_metadata(), "old")
        self.assertEqual(self.backend._serving_index_path("manuals"), self.previous)
        self.assertIs(self.backend._loaded_indexes["manuals"], self.old_store)


class LegacyDimensionTests(unittest.IsolatedAsyncioTestCase):
    async def test_mismatch_never_changes_shared_vectors_or_index(self) -> None:
        db = AsyncMock()
        with patch.object(vector_utils, "get_db", return_value=db):
            for dimension in (1536, -1, None):
                with self.subTest(dimension=dimension):
                    db.query_raw.return_value = [{"typmod": dimension}]
                    with self.assertRaisesRegex(RuntimeError, "dimension"):
                        await vector_utils.ensure_embedding_column("filesystem_embeddings", "embedding_idx", 384)
                    db.execute_raw.assert_not_awaited()

    async def test_matching_staged_write_keeps_serving_rows(self) -> None:
        db = AsyncMock()
        db.query_raw.side_effect = [[{"typmod": 2}], [{"typmod": 2}], [{"exists": 1}]]
        with (
            patch.object(vector_utils, "get_db", return_value=db),
            patch("ragtime.indexer.vector_backends.get_db", return_value=db),
            patch("ragtime.indexer.vector_backends.ensure_pgvector_extension", return_value=True),
            patch("ragtime.indexer.vector_backends.get_app_settings", return_value={}),
        ):
            staging = vector_utils.FILESYSTEM_STAGING_PREFIX + "job"
            await PgVectorBackend().store_embeddings(staging, "doc.txt", ["one"], [[1.0, 2.0]], {})
        db.execute_raw.assert_awaited_once()
        sql = db.execute_raw.await_args.args[0]
        self.assertTrue(sql.lstrip().startswith("INSERT INTO filesystem_embeddings"))
        self.assertIn(staging, sql)


class ExternalDimensionTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_and_builtin_do_not_construct_models(self) -> None:
        with patch.object(vector_utils, "get_embeddings_model", side_effect=AssertionError):
            for settings in ({}, {"embedding_provider": "builtin", "embedding_dimensions": 768}, {"search_mode": "text", "embedding_provider": "openai"}):
                self.assertIsNone(await vector_utils.get_external_embedding_dimension(settings))
            self.assertIsNone(await vector_utils.get_external_embedding_dimension({"embedding_provider": "openai"}, search_mode="text"))

    async def test_explicit_dimension_precedes_tracking_and_matching_tracking_skips_probe(self) -> None:
        settings = SimpleNamespace(embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimension=1536)
        settings.embedding_config_hash = "openai:text-embedding-3-small:default"
        with patch.object(vector_utils, "get_embeddings_model", side_effect=AssertionError):
            self.assertEqual(await vector_utils.get_external_embedding_dimension(settings), 1536)
            settings.embedding_dimensions = 512
            self.assertEqual(await vector_utils.get_external_embedding_dimension(settings), 512)

    async def test_hybrid_override_probes_only_selected_model_once_for_stale_tracking(self) -> None:
        settings = {
            "search_mode": "text",
            "embedding_provider": "ollama",
            "embedding_model": "chosen",
            "embedding_dimension": 768,
            "embedding_config_hash": "ollama:old:default",
        }
        client = AsyncMock()
        client.aembed_query.return_value = [0.25, 0.5, 0.75]
        with patch("langchain_ollama.OllamaEmbeddings", return_value=client) as factory:
            self.assertEqual(await vector_utils.get_external_embedding_dimension(settings, search_mode="hybrid"), 3)
        self.assertEqual(factory.call_args.kwargs["model"], "chosen")
        client.aembed_query.assert_awaited_once_with("test")
        client.aembed_documents.assert_not_awaited()
        self.assertEqual(settings["search_mode"], "text")

    async def test_invalid_config_never_probes_a_default_model(self) -> None:
        settings = {"embedding_provider": "ollama", "embedding_model": "chosen"}
        with patch.object(vector_utils, "get_embeddings_model", side_effect=AssertionError):
            for invalid in ({"embedding_model": ""}, {"embedding_provider": "unknown"}, {"embedding_dimensions": 0}, {"search_mode": "other"}):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    await vector_utils.get_external_embedding_dimension({**settings, **invalid})

    async def test_provider_errors_and_invalid_vectors_do_not_guess_dimensions(self) -> None:
        settings = {"embedding_provider": "ollama", "embedding_model": "chosen", "embedding_dimension": 768}
        client = AsyncMock()
        client.aembed_query.side_effect = [[], [float("nan")], TimeoutError()]
        with patch("langchain_ollama.OllamaEmbeddings", return_value=client):
            for error in (ValueError, ValueError, vector_utils.EmbeddingOperationError):
                with self.subTest(error=error), self.assertRaises(error):
                    await vector_utils.get_external_embedding_dimension(settings)
        self.assertEqual(client.aembed_query.await_count, 3)


class BuiltinVectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.client = SimpleNamespace(
            provider="builtin",
            model="bge-small-en-v1.5",
            endpoint="builtin",
            dimension=384,
            fingerprint="pack-a",
            aembed_documents=AsyncMock(side_effect=lambda texts: [[1.0] * 384 for _ in texts]),
            aembed_query=AsyncMock(return_value=[2.0] * 384),
        )
        self.factory = self.enterContext(patch.object(local, "get_builtin_embeddings", return_value=self.client))
        self.fingerprint = self.enterContext(patch.object(local, "builtin_fingerprint", side_effect=lambda: self.client.fingerprint))
        self.settings = {"embedding_provider": "builtin"}

    async def test_text_mode_skips_all_provider_setup(self) -> None:
        for provider in ("builtin", "openai"):
            self.assertIsNone(await vector_utils.get_embeddings_model({"embedding_provider": provider, "search_mode": "text"}))
        self.factory.assert_not_called()
        self.fingerprint.assert_not_called()
        with self.assertRaises(ValueError):
            await embed_folder_query("question", {**self.settings, "search_mode": "text"}, self.client)
        self.client.aembed_query.assert_not_awaited()

    async def test_builtin_batches_use_only_local_scheduler(self) -> None:
        with (
            patch.object(vector_utils, "_get_embedding_timeout", side_effect=AssertionError),
            patch.object(resource_governor, "acquire", side_effect=AssertionError),
            patch.object(vector_utils, "resolve_provider_api_key", side_effect=AssertionError),
        ):
            model = await vector_utils.get_embeddings_model(self.settings)
            result = await vector_utils.embed_documents_subbatched(model, ["first", "second"], resource_job_id="job", sub_batch_size=1)
        self.assertEqual(result, [[1.0] * 384, [1.0] * 384])
        self.assertEqual(self.client.aembed_documents.await_count, 2)

    async def test_missing_pack_does_not_fall_back_to_external_provider(self) -> None:
        self.fingerprint.side_effect = FileNotFoundError()
        self.assertIsNone(await vector_utils.get_embeddings_model(self.settings, return_none_on_error=True))
        with self.assertRaises(vector_utils.EmbeddingOperationError):
            await vector_utils.get_embeddings_model(self.settings)

    async def test_unbound_pack_never_starts_inference(self) -> None:
        for config_hash in ("", "pack-b"):
            with self.subTest(config_hash=config_hash), self.assertRaises(ValueError):
                FolderIdentity.for_model("folder", config_hash, self.client)
        self.client.fingerprint = ""
        self.assertIsNone(await vector_utils.get_embeddings_model(self.settings, return_none_on_error=True))
        self.factory.assert_not_called()
        with self.assertRaises(ValueError):
            await embed_folder_query("question", self.settings, self.client)
        self.client.aembed_query.assert_not_awaited()

    async def test_faiss_identity_binds_actual_pack_not_only_settings(self) -> None:
        settings_hash = "builtin:bge-small-en-v1.5:384"
        model = await vector_utils.get_embeddings_model(self.settings)
        self.assertIsInstance(model, Embeddings)
        identity = FolderIdentity.for_model("folder", settings_hash, model)
        query, key = await embed_folder_query("question", self.settings, model)
        self.assertEqual(query, [2.0] * 384)
        self.assertEqual(identity.model, key)
        self.assertEqual(FolderIdentity.for_model("folder", "pack-a", model), identity)
        self.client.fingerprint = "pack-b"
        replacement = await vector_utils.get_embeddings_model(self.settings)
        self.assertNotEqual(identity, FolderIdentity.for_model("folder", settings_hash, replacement))

    async def test_native_query_resolves_pack_off_loop_independently_of_provider_default(self) -> None:
        loop_thread = threading.get_ident()

        class LocalClient:
            provider = "builtin"
            model = "bge-small-en-v1.5"
            endpoint = "builtin"
            dimension = 384
            aembed_query = AsyncMock(return_value=[2.0] * 384)

            @property
            def fingerprint(self) -> str:
                if threading.get_ident() == loop_thread:
                    raise AssertionError("fingerprint read on event loop")
                return "pack-a"

        identity = FolderIdentity.for_model("folder", "pack-a", self.client)
        _, key = await embed_folder_query("question", {"embedding_provider": "openai"}, LocalClient())
        self.assertEqual(key, identity.model)


class _OrthogonalBuiltinEmbeddings(Embeddings):
    provider = "builtin"
    model = "bge-small-en-v1.5"
    endpoint = "builtin"
    dimension = 384
    fingerprint = "pack-a"
    _AXES = {
        "unchanged manual": 0,
        "old changed text": 1,
        "deleted gone text": 2,
        "fresh updated text": 3,
    }

    def __init__(self) -> None:
        self.fail_documents = False

    def _vector(self, text: str) -> list[float]:
        axis = self._AXES.get(text)
        if axis is None:
            raise AssertionError(f"Unexpected embedding input: {text!r}")
        vector = [0.0] * self.dimension
        vector[axis] = 1.0
        return vector

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail_documents:
            raise RuntimeError("model stopped")
        return [self._vector(text) for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class _InMemorySearchStore:
    def __init__(self) -> None:
        self.active_generation: SearchGeneration | None = None
        self.committed: dict[tuple[str, int], SearchRecord] = {}
        self.pending_generation: SearchGeneration | None = None
        self.pending_records: dict[tuple[str, int], SearchRecord] = {}
        self.pending_removed: set[str] = set()
        self.pending_rebuild = False
        self._seq = 0

    async def active(self, scope: SearchScope) -> SearchGeneration | None:
        if self.active_generation and self.active_generation.scope == scope:
            return self.active_generation
        return None

    async def begin(self, scope: SearchScope, policy: SearchPolicy, *, rebuild: bool = False) -> SearchGeneration:
        self._seq += 1
        generation = SearchGeneration(scope, f"g{self._seq}", policy)
        self.pending_generation = generation
        self.pending_records = {}
        self.pending_removed = set()
        self.pending_rebuild = rebuild
        return generation

    async def stage(self, generation: SearchGeneration, records: list[SearchRecord]) -> None:
        if generation != self.pending_generation:
            raise RuntimeError("Generation not pending")
        for record in records:
            self.pending_records[(record.path, record.ordinal)] = record

    async def remove(self, generation: SearchGeneration, paths: list[str]) -> None:
        if generation != self.pending_generation:
            raise RuntimeError("Generation not pending")
        self.pending_removed.update(paths)

    async def publish(self, generation: SearchGeneration, *, tx: object = None, before_publish=None) -> None:
        if generation != self.pending_generation:
            raise RuntimeError("Generation not pending")
        if before_publish is not None:
            await before_publish(tx)
        touched = self.pending_removed | {path for path, _ in self.pending_records}
        if self.pending_rebuild:
            next_records = dict(self.pending_records)
        else:
            next_records = {key: record for key, record in self.committed.items() if key[0] not in touched}
            next_records.update(self.pending_records)
        self.committed = next_records
        self.active_generation = generation
        self.pending_generation = None
        self.pending_records = {}
        self.pending_removed = set()
        self.pending_rebuild = False

    async def abort(self, generation: SearchGeneration) -> None:
        if generation == self.pending_generation:
            self.pending_generation = None
            self.pending_records = {}
            self.pending_removed = set()
            self.pending_rebuild = False

    async def lookup(self, generation: SearchGeneration, keys: list[tuple[str, int]]) -> list[SearchRecord]:
        if generation != self.active_generation:
            return []
        return [self.committed[key] for key in keys if key in self.committed]

    async def candidates(
        self,
        scope: SearchScope,
        query: str,
        *,
        limit: int = 50,
        embedding: object = None,
        document_type: str | None = None,
        semantic_only: bool = False,
        record_type: str | None = None,
    ) -> list[SearchHit]:
        if semantic_only or not self.active_generation or self.active_generation.scope != scope:
            return []
        query_lower = query.casefold()
        hits = [SearchHit(scope, record, 1.0, "text") for record in self.committed.values() if query_lower in record.content.casefold()]
        return hits[:limit]


async def _build_local_faiss(_job: str, root: Path, spool: Path):
    return await asyncio.to_thread(_build_faiss_generation, root, spool, "l2", False)


class RestartFallbackRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "source"
        self.folder.mkdir()
        self.settings = {"embedding_provider": "builtin", "search_mode": "hybrid", "search_use_mmr": False}
        self.config = FilesystemConnectionConfig(
            base_path=str(self.folder),
            index_name="docs",
            vector_store_type=VectorStoreType.FAISS,
            search_mode="hybrid",
            chunk_size=200,
            chunk_overlap=0,
        )
        self.tool = SimpleNamespace(tool_type="filesystem_indexer", connection_config=self.config.model_dump(), enabled=True)
        self.model = _OrthogonalBuiltinEmbeddings()
        self.store = _InMemorySearchStore()
        self.rows: dict[str, dict[str, FilesystemFileMetadata]] = {}
        self.service = FilesystemIndexerService()

        self.governor = IndexingResourceGovernor(sampler=lambda: _Metrics(time.monotonic(), 4096 * MiB, 3000 * MiB, cpu_capacity=1.0))
        await self.governor.start()
        self.addAsyncCleanup(self.governor.stop)

        self.db = MagicMock()
        self.tx = self.db.tx.return_value.__aenter__.return_value
        self.tx.execute_raw = AsyncMock(return_value=0)
        self.tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
        self.tx.filesystemfilemetadata.find_many = AsyncMock(side_effect=self._read_rows)
        self.tx.filesystemfilemetadata.delete_many = AsyncMock()
        self.db.filesystemfilemetadata.find_many = AsyncMock(side_effect=self._read_rows)
        self.db.filesystemfilemetadata.delete_many = AsyncMock()
        self.db.query_raw = AsyncMock(side_effect=self._query_raw)
        self.tx.query_raw = AsyncMock(side_effect=self._query_raw)

        self.enterContext(patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", self.root / "indexes"))
        self.enterContext(patch.object(vector_backends, "prepare_faiss_artifact", _build_local_faiss))
        self.enterContext(patch.object(vector_backends, "_promote_staged_file_metadata", self._promote_rows))
        self.enterContext(patch.object(vector_backends, "get_db", AsyncMock(return_value=self.db)))
        self.enterContext(patch.object(vector_backends, "resource_governor", self.governor))
        self.enterContext(patch.object(faiss_refresh, "resource_governor", self.governor))
        self.enterContext(patch("ragtime.indexer.resource_governor.resource_governor", self.governor))
        self.enterContext(patch("ragtime.core.faiss_concurrency.get_app_settings", AsyncMock(return_value={})))
        self.enterContext(patch.object(filesystem_service, "get_db", AsyncMock(return_value=self.db)))
        self.enterContext(patch.object(filesystem_service, "lock_index_names", AsyncMock()))
        self.enterContext(patch.object(filesystem_service, "check_index_owner", AsyncMock()))
        self.enterContext(patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=self.tool)))
        self.enterContext(patch("ragtime.indexer.repository.IndexerRepository.get_settings", AsyncMock(return_value=AppSettings())))
        self.enterContext(patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value=self.settings)))
        self.enterContext(patch.object(self.service, "_get_embeddings", AsyncMock(return_value=self.model)))
        self.enterContext(patch.object(self.service, "_update_job", AsyncMock()))
        self.enterContext(patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()))
        self.enterContext(patch.object(self.service, "_upsert_file_metadata_batch", self._write_rows))
        self.enterContext(patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack-a"))
        self.enterContext(patch.object(local, "builtin_fingerprint", return_value="pack-a"))
        self.enterContext(patch.object(local, "get_builtin_embeddings", return_value=self.model))
        self.enterContext(patch.object(server, "SearchStore", return_value=self.store))
        self.enterContext(patch.object(server, "get_db", AsyncMock(return_value=self.db)))
        self.enterContext(patch.object(server, "get_app_settings", AsyncMock(return_value=self.settings)))
        self.enterContext(patch.object(server, "builtin_fingerprint", return_value="pack-a"))
        self.enterContext(patch.object(server, "get_embeddings_model", AsyncMock(return_value=self.model)))
        self.enterContext(patch.object(filesystem_indexer, "SearchStore", return_value=self.store))
        self.enterContext(patch.object(filesystem_indexer.database, "get_db", AsyncMock(return_value=self.db)))
        self.enterContext(patch.object(filesystem_indexer.repository, "get_tool_config", AsyncMock(return_value=self.tool)))
        self.enterContext(patch.object(filesystem_service, "SearchStore", return_value=self.store))

    def _read_rows(self, where: dict[str, str]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                id=row.id,
                filePath=row.file_path,
                fileHash=row.file_hash,
                fileSize=row.file_size,
                mimeType=row.mime_type,
                chunkCount=row.chunk_count,
                lastIndexed=row.last_indexed,
            )
            for row in self.rows.get(where["indexName"], {}).values()
        ]

    async def _write_rows(self, rows: list[FilesystemFileMetadata], tx: object = None) -> int:
        for row in rows:
            self.rows.setdefault(row.index_name, {})[row.file_path] = row
        return len(rows)

    async def _promote_rows(self, _tx: object, staging: str, name: str, _expected: object = None) -> None:
        self.rows[name] = {path: row.model_copy(update={"index_name": name}) for path, row in self.rows.pop(staging, {}).items()}

    async def _query_raw(self, sql: str, *_args: object) -> list[dict[str, object]]:
        if "native_search_records" in sql:
            return [{"path": record.path, "digest": record.metadata.get("source_hash")} for record in self.store.committed.values() if record.ordinal == 0]
        if "filesystem_index_jobs" in sql:
            return [{"id": "active"}]
        return []

    async def _refresh(self, job_id: str, *, full: bool) -> FilesystemIndexJob:
        job = FilesystemIndexJob(id=job_id, tool_config_id="tool", index_name="docs")
        await self.service._process_index(job, self.config, full_reindex=full)
        self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        return job

    async def test_restart_after_text_only_fallback_never_returns_stale_vectors(self) -> None:
        (self.folder / "keep.txt").write_text("unchanged manual", encoding="utf-8")
        (self.folder / "changed.txt").write_text("old changed text", encoding="utf-8")
        (self.folder / "removed.txt").write_text("deleted gone text", encoding="utf-8")
        backend = vector_backends.FaissBackend()
        backend.select_folder_model(self.settings, self.model)

        with patch.object(vector_backends, "_faiss_backend", backend):
            await self._refresh("seed", full=True)
            gen1_path = backend._serving_index_path("docs")
            self.assertTrue((gen1_path / "index.faiss").is_file())
            self.assertTrue((gen1_path / "index.pkl").is_file())
            self.assertTrue((gen1_path / "folder.json").is_file())
            self.assertEqual(set(self.rows["docs"]), {"keep.txt", "changed.txt", "removed.txt"})
            gen1 = self.store.active_generation
            assert gen1 is not None
            self.assertEqual({record.content for record in self.store.committed.values()}, {"unchanged manual", "old changed text", "deleted gone text"})

            (self.folder / "changed.txt").write_text("fresh updated text", encoding="utf-8")
            (self.folder / "removed.txt").unlink()
            self.model.fail_documents = True
            await self._refresh("degraded", full=False)
            self.assertFalse(backend.is_loaded("docs"))
            self.assertEqual(backend._serving_index_path("docs"), gen1_path)
            self.assertEqual(set(self.rows["docs"]), {"keep.txt", "changed.txt", "removed.txt"})
            gen2 = self.store.active_generation
            assert gen2 is not None
            self.assertNotEqual(gen2.generation, gen1.generation)
            self.assertEqual(
                {record.path: record.content for record in self.store.committed.values()},
                {"keep.txt": "unchanged manual", "changed.txt": "fresh updated text"},
            )

        restarted = vector_backends.FaissBackend()
        restarted.select_folder_model(self.settings, self.model)
        with patch.object(vector_backends, "_faiss_backend", restarted):
            self.assertTrue(await restarted.load_index("docs", self.model, app_settings=self.settings))
            self.assertTrue(restarted.is_loaded("docs"))
            # Confirm the reloaded artifact on disk still physically contains all three stale vectors.
            raw_vector, query_model = await embed_folder_query("old changed text", self.settings, self.model)
            raw_hits = await restarted.search(raw_vector, "docs", max_results=5, query_model=query_model)
            self.assertCountEqual([hit["content"] for hit in raw_hits], ["old changed text", "deleted gone text", "unchanged manual"])

            scope = SearchScope("filesystem", "tool")
            allow = AsyncMock(return_value=True)
            for query, limit in (("old changed text", 1), ("old changed text", 5)):
                res = await server.search_server(query, scopes=[scope], reauthorize=allow, index_names={scope: "docs"}, limit=limit, mode="semantic")
                self.assertTrue(all(hit.record.path != "changed.txt" for hit in res.hits))
                self.assertNotIn("old changed text", [hit.record.content for hit in res.hits])
                self.assertNotIn("fresh updated text", [hit.record.content for hit in res.hits])
                if limit == 5:
                    self.assertEqual([hit.record.content for hit in res.hits], ["unchanged manual"])

            for query, limit in (("deleted gone text", 1), ("deleted gone text", 5)):
                res = await server.search_server(query, scopes=[scope], reauthorize=allow, index_names={scope: "docs"}, limit=limit, mode="semantic")
                self.assertTrue(all(hit.record.path != "removed.txt" for hit in res.hits))
                self.assertNotIn("deleted gone text", [hit.record.content for hit in res.hits])
                if limit == 5:
                    self.assertEqual([hit.record.content for hit in res.hits], ["unchanged manual"])

            fresh_semantic = await server.search_server(
                "fresh updated text", scopes=[scope], reauthorize=allow, index_names={scope: "docs"}, limit=5, mode="semantic"
            )
            self.assertTrue(all(hit.record.path != "changed.txt" for hit in fresh_semantic.hits))

            unchanged_semantic = await server.search_server(
                "unchanged manual", scopes=[scope], reauthorize=allow, index_names={scope: "docs"}, limit=5, mode="semantic"
            )
            self.assertEqual(
                [(hit.record.path, hit.record.content, hit.channel) for hit in unchanged_semantic.hits], [("keep.txt", "unchanged manual", "semantic")]
            )

            hybrid_fresh = await filesystem_indexer.search_filesystem_index(
                "fresh updated text", "docs", tool_config_id="tool", reauthorize=allow, mode="hybrid"
            )
            self.assertIn("fresh updated text", hybrid_fresh)
            self.assertNotIn("old changed text", hybrid_fresh)

            for mode in ("hybrid", "semantic"):
                deleted_result = await filesystem_indexer.search_filesystem_index(
                    "deleted gone text", "docs", tool_config_id="tool", reauthorize=allow, mode=mode
                )
                self.assertNotIn("removed.txt", deleted_result)
                self.assertNotIn("deleted gone text", deleted_result)

            unchanged_result = await filesystem_indexer.search_filesystem_index(
                "unchanged manual", "docs", tool_config_id="tool", reauthorize=allow, mode="semantic"
            )
            self.assertIn("unchanged manual", unchanged_result)


class _TwoDimEmbeddings(Embeddings):
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FaissDeleteOrderingTests(unittest.IsolatedAsyncioTestCase):
    def _write_generation(self, artifact_root: Path, generation_id: str) -> Path:
        generation = artifact_root / ".generations" / generation_id
        generation.mkdir(parents=True)
        (generation / "index.faiss").write_text("faiss")
        (generation / "index.pkl").write_text("pkl")
        (artifact_root / "current.json").write_text(json.dumps({"generation": generation_id, "folder": False}))
        return generation

    async def test_delete_index_renames_aside_before_rmtree_and_hides_from_discovery(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        index_path = root / "manuals"
        index_path.mkdir()
        (index_path / "index.faiss").write_text("faiss")
        (index_path / "index.pkl").write_text("pkl")
        artifact_root = root / ".filesystem-artifacts" / "manuals"
        self._write_generation(artifact_root, "a" * 32)
        seen: list[Path] = []
        real_rmtree = shutil.rmtree

        def inspect_rmtree(target: str | Path, ignore_errors: bool = False) -> None:
            path = Path(target)
            seen.append(path)
            self.assertTrue(path.name.startswith(".deleted-"), path.name)
            self.assertFalse(index_path.exists())
            self.assertFalse(artifact_root.exists())
            self.assertEqual(vector_backends.FaissBackend.list_disk_indexes(), [])
            real_rmtree(path, ignore_errors=ignore_errors)

        with (
            patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root),
            patch.object(vector_backends.shutil, "rmtree", side_effect=inspect_rmtree),
        ):
            backend = vector_backends.FaissBackend()
            deleted = await backend.delete_index("manuals")

        self.assertGreaterEqual(deleted, 1)
        self.assertEqual(len(seen), 2)
        self.assertEqual({path.parent for path in seen}, {root, root / ".filesystem-artifacts"})
        self.assertTrue(all(not path.exists() for path in seen))

    async def test_delete_index_handles_oserror_on_artifact_root_and_index_path_and_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index_path = root / "manuals"
            index_path.mkdir()
            (index_path / "index.faiss").write_text("faiss")
            artifact_root = root / ".filesystem-artifacts" / "manuals"
            self._write_generation(artifact_root, "b" * 32)
            with (
                patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root),
                patch.object(vector_backends.shutil, "rmtree", side_effect=OSError("busy")),
            ):
                backend = vector_backends.FaissBackend()
                self.assertGreaterEqual(await backend.delete_index("manuals"), 1)
                self.assertFalse(index_path.exists())
                self.assertFalse(artifact_root.exists())
                self.assertEqual(vector_backends.FaissBackend.list_disk_indexes(), [])
                self.assertEqual(len(list(root.glob(".deleted-*"))), 1)
                self.assertEqual(len(list((root / ".filesystem-artifacts").glob(".deleted-*"))), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index_path = root / "manuals"
            index_path.mkdir()
            (index_path / "index.faiss").write_text("faiss")
            artifact_root = root / ".filesystem-artifacts" / "manuals"
            self._write_generation(artifact_root, "c" * 32)
            with (
                patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root),
                patch.object(Path, "rename", side_effect=OSError("exdev")),
                patch.object(vector_backends.shutil, "rmtree", side_effect=OSError("denied")),
            ):
                backend = vector_backends.FaissBackend()
                self.assertEqual(await backend.delete_index("manuals"), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside_index = root / "outside-index"
            outside_artifact = root / "outside-artifact"
            outside_index.mkdir()
            outside_artifact.mkdir()
            (outside_index / "keep.txt").write_text("keep")
            (outside_artifact / "keep.txt").write_text("keep")
            artifacts = root / ".filesystem-artifacts"
            artifacts.mkdir()
            (root / "manuals").symlink_to(outside_index)
            (artifacts / "manuals").symlink_to(outside_artifact)
            with patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root):
                backend = vector_backends.FaissBackend()
                self.assertEqual(await backend.delete_index("manuals"), 0)
            self.assertTrue((outside_index / "keep.txt").is_file())
            self.assertTrue((outside_artifact / "keep.txt").is_file())

    async def test_cleanup_reaps_deleted_directories_in_both_roots_and_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "indexes"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "sentinel.txt").write_text("keep")
            leftover = root / ".deleted-legacy"
            leftover.mkdir()
            (leftover / "index.faiss").write_text("stale")
            keep = root / "keep"
            keep.mkdir()
            (keep / "index.faiss").write_text("live")
            (root / ".deleted-link").symlink_to(outside)
            with patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root):
                self.assertEqual(vector_backends.FaissBackend.list_disk_indexes(), ["keep"])
                vector_backends.FaissBackend()
            self.assertFalse(leftover.exists())
            self.assertTrue((keep / "index.faiss").is_file())
            self.assertTrue((outside / "sentinel.txt").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "indexes"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "sentinel.txt").write_text("keep")
            artifacts = root / ".filesystem-artifacts"
            leftover_root = root / ".deleted-leftover1"
            leftover_root.mkdir()
            (leftover_root / "index.faiss").write_text("stale")
            leftover_artifact = artifacts / ".deleted-leftover2"
            self._write_generation(leftover_artifact, "d" * 32)
            keep = root / "keep"
            keep.mkdir()
            (keep / "index.faiss").write_text("live")
            (artifacts / ".deleted-link2").symlink_to(outside)
            with patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root):
                self.assertEqual(vector_backends.FaissBackend.list_disk_indexes(), ["keep"])
                vector_backends.FaissBackend()
            self.assertFalse(leftover_root.exists())
            self.assertFalse(leftover_artifact.exists())
            self.assertTrue((keep / "index.faiss").is_file())
            self.assertTrue((outside / "sentinel.txt").is_file())

    async def test_legacy_load_index_requires_matching_enabled_tool_and_committed_metadata(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = _TwoDimEmbeddings()
        FAISS.from_embeddings([("doc", [1.0, 0.0])], model, metadatas=[{"source": "a.txt"}]).save_local(str(root / "legacy"))
        governor = IndexingResourceGovernor(sampler=lambda: _Metrics(time.monotonic(), 4096 * MiB, 3000 * MiB, cpu_capacity=1.0))
        await governor.start()
        self.addAsyncCleanup(governor.stop)

        db = MagicMock()
        db.toolconfig.find_many = AsyncMock(return_value=[])
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        metadata_row = SimpleNamespace(
            id="m1",
            filePath="a.txt",
            fileHash="h1",
            fileSize=10,
            mimeType="text/plain",
            chunkCount=1,
            lastIndexed=utc_now(),
        )
        matching_tool = SimpleNamespace(toolType="filesystem_indexer", connectionConfig={"index_name": "legacy", "vector_store_type": "faiss"})
        wrong_name_tool = SimpleNamespace(toolType="filesystem_indexer", connectionConfig={"index_name": "other", "vector_store_type": "faiss"})
        pg_tool = SimpleNamespace(toolType="filesystem_indexer", connectionConfig={"index_name": "legacy", "vector_store_type": "pgvector"})

        with (
            patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root),
            patch.object(vector_backends, "resource_governor", governor),
            patch("ragtime.core.faiss_concurrency.get_app_settings", AsyncMock(return_value={})),
            patch.object(vector_backends, "get_db", AsyncMock(return_value=db)) as get_db_mock,
            patch.object(vector_backends, "safe_load_faiss", wraps=vector_backends.safe_load_faiss) as load_mock,
        ):
            backend = vector_backends.FaissBackend()
            for label, tools, rows in (
                ("no tool", [], [metadata_row]),
                ("wrong name", [wrong_name_tool], [metadata_row]),
                ("pgvector tool", [pg_tool], [metadata_row]),
                ("empty metadata", [matching_tool], []),
            ):
                with self.subTest(case=label):
                    db.toolconfig.find_many.return_value = tools
                    db.filesystemfilemetadata.find_many.return_value = rows
                    self.assertFalse(await backend.load_index("legacy", model, app_settings={}))
                    self.assertNotIn("legacy", backend._loaded_indexes)
            load_mock.assert_not_called()

            db.toolconfig.find_many.return_value = [matching_tool]
            db.filesystemfilemetadata.find_many.return_value = [metadata_row]
            self.assertTrue(await backend.load_index("legacy", model, app_settings={}))
            self.assertIn("legacy", backend._loaded_indexes)
            load_mock.assert_called_once()

            standalone = vector_backends.FaissBackend()
            get_db_mock.reset_mock()
            self.assertTrue(await standalone.load_index("legacy", model))
            self.assertIn("legacy", standalone._loaded_indexes)
            get_db_mock.assert_not_awaited()
