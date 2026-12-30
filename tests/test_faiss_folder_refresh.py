"""Exercise folder jobs against real, reloadable FAISS generations."""

import asyncio
import hashlib
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from ragtime.core.datetimes import utc_now
from ragtime.indexer import faiss_refresh, vector_backends
from ragtime.indexer.faiss_artifacts import _build_faiss_generation
from ragtime.indexer.filesystem_service import FilesystemIndexerService
from ragtime.indexer.models import FilesystemConnectionConfig, FilesystemFileMetadata, FilesystemIndexJob, FilesystemIndexStatus, VectorStoreType
from ragtime.indexer.resource_governor import IndexingResourceGovernor, MiB, _Metrics
from ragtime.indexer.vector_backends import FaissBackend
from ragtime.rag.components import RAGComponents
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import SearchResult, server
from ragtime.tools import filesystem_indexer, git_history


class CountingEmbeddings(Embeddings):
    endpoint: str | None = None

    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.dimensions = 8

    def embed_query(self, text: str) -> list[float]:
        return [float(value) for value in hashlib.sha256(text.encode()).digest()[: self.dimensions]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [self.embed_query(text) for text in texts]


async def build_locally(_job: str, root: Path, spool: Path):
    return await asyncio.to_thread(_build_faiss_generation, root, spool, "l2", False)


class FaissFolderRefreshTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = root / "source"
        self.folder.mkdir()
        self.enterContext(patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", root / "indexes"))
        self.backend = FaissBackend()
        self.service = FilesystemIndexerService()
        self.config = FilesystemConnectionConfig(
            base_path=str(self.folder), index_name="manuals", vector_store_type=VectorStoreType.FAISS, chunk_size=200, chunk_overlap=0
        )
        self.model = CountingEmbeddings()
        self.tool_id = "folder"
        self.settings = {"chunking_use_tokens": False, "embedding_provider": "ollama", "embedding_model": "local"}
        self.tracking = SimpleNamespace(
            embedding_dimension=8, embedding_config_hash="ollama:local:default", get_embedding_config_hash=lambda: "ollama:local:default"
        )
        self.rows: dict[str, dict[str, FilesystemFileMetadata]] = {}
        database = MagicMock()
        self.database = database
        tx = database.tx.return_value.__aenter__.return_value
        tx.execute_raw = AsyncMock(return_value=0)
        tx.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        database.filesystemfilemetadata.delete_many = AsyncMock()
        database.filesystemfilemetadata.find_many = AsyncMock(side_effect=self.read_rows)
        repo = SimpleNamespace(get_settings=AsyncMock(return_value=self.tracking), update_embedding_tracking=AsyncMock())
        self.enterContext(patch("ragtime.indexer.repository.IndexerRepository", return_value=repo))
        self.enterContext(patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value=self.settings)))
        self.enterContext(patch.object(vector_backends, "get_app_settings", AsyncMock(return_value=self.settings)))
        self.enterContext(patch("ragtime.core.embedding_models.get_embedding_model_context_limit", AsyncMock(return_value=8192)))
        self.enterContext(patch("ragtime.indexer.filesystem_service.repository.get_tool_config", AsyncMock(side_effect=self.get_tool)))
        self.enterContext(patch("ragtime.indexer.filesystem_service.get_db", AsyncMock(return_value=database)))
        self.enterContext(patch.object(vector_backends, "get_db", AsyncMock(return_value=database)))
        self.real_promote = vector_backends._promote_staged_file_metadata
        self.enterContext(patch.object(vector_backends, "_promote_staged_file_metadata", self.promote))
        self.enterContext(patch.object(vector_backends, "_faiss_backend", self.backend))
        self.enterContext(patch.object(vector_backends, "get_embeddings_model", AsyncMock(return_value=self.model)))
        self.enterContext(patch.object(vector_backends, "prepare_faiss_artifact", build_locally))
        self.enterContext(patch.object(self.service, "_get_embeddings", AsyncMock(return_value=self.model)))
        self.enterContext(patch.object(self.service, "_update_job", AsyncMock()))
        self.enterContext(patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()))
        self.enterContext(patch.object(self.service, "_upsert_file_metadata_batch", self.write_rows))

    async def asyncSetUp(self) -> None:
        metrics = _Metrics(sampled_monotonic=0, system_total_bytes=4096 * MiB, system_available_bytes=3072 * MiB)
        governor = IndexingResourceGovernor(sampler=lambda: metrics, clock=lambda: 0)
        self.governor = governor
        self.enterContext(patch.object(faiss_refresh, "resource_governor", governor))
        await governor.start()
        self.addAsyncCleanup(governor.stop)

    def get_tool(self, tool_id: str) -> SimpleNamespace | None:
        if tool_id != self.tool_id:
            return None
        return SimpleNamespace(tool_type="filesystem_indexer", connection_config=self.config.model_dump(), enabled=True)

    def folder_config(self, tool_id: str = "folder", name: str = "manuals") -> dict:
        return {
            "id": tool_id,
            "name": name,
            "tool_type": "filesystem_indexer",
            "enabled": True,
            "connection_config": {**self.config.model_dump(), "index_name": name},
        }

    def read_rows(self, where: dict[str, str]) -> list[SimpleNamespace]:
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

    async def write_rows(self, rows: list[FilesystemFileMetadata]) -> int:
        for row in rows:
            self.rows.setdefault(row.index_name, {})[row.file_path] = row
        return len(rows)

    async def promote(self, _tx, staging: str, name: str, _expected=None) -> None:
        self.rows[name] = {key: row.model_copy(update={"index_name": name}) for key, row in self.rows.pop(staging, {}).items()}

    async def refresh(self, *, full: bool = False) -> FilesystemIndexJob:
        self.model.inputs.clear()
        job = FilesystemIndexJob(id=uuid4().hex, tool_config_id=self.tool_id, index_name=self.config.index_name)
        await self.service._process_index(job, self.config, full_reindex=full)
        return job

    async def search(self, backend: FaissBackend, text: str, name: str | None = "manuals"):
        vector, key = await faiss_refresh.embed_folder_query(text, self.settings, self.model)
        return await backend.search(vector, name, max_results=500, query_model=key)

    async def results(self) -> dict[str, list[str]]:
        name = self.config.index_name
        reader = FaissBackend()
        self.assertTrue(await reader.load_index(name, self.model))
        hits = await self.search(reader, "manual", name)
        by_file: dict[str, list[str]] = {}
        for hit in hits:
            by_file.setdefault(hit["file_path"], []).append(hit["content"])
        return by_file

    async def test_edit_one_of_fourteen_then_refresh_again(self) -> None:
        for i in range(14):
            (self.folder / f"{i}.txt").write_text(f"original manual {i}")
        self.assertIs((await self.refresh(full=True)).status, FilesystemIndexStatus.COMPLETED)
        before = await self.results()
        self.assertEqual(len(before), 14)
        (self.folder / "7.txt").write_text("replacement manual")
        job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        self.assertEqual(job.skipped_files, 13)
        self.assertEqual(self.model.inputs, ["replacement manual"])
        after = await self.results()
        self.assertEqual(len(after), 14)
        self.assertEqual(after, {**before, "7.txt": ["replacement manual"]})
        generation = self.backend._serving_index_path("manuals")
        self.assertEqual((await self.refresh()).skipped_files, 14)
        self.assertEqual(self.model.inputs, [])
        self.assertEqual(self.backend._serving_index_path("manuals"), generation)
        self.assertEqual(await self.results(), after)

    async def test_multiple_chunks_add_delete_and_delete_only(self) -> None:
        (self.folder / "many.txt").write_text("Old paragraphs. " * 90)
        (self.folder / "keep.txt").write_text("Keep these paragraphs. " * 80)
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        original = await self.results()
        self.assertGreater(len(original["keep.txt"]), 1)
        (self.folder / "many.txt").write_text("New paragraphs. " * 30)
        os.utime(self.folder / "many.txt", (1, 1))
        (self.folder / "new.txt").write_text("new file")
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        changed = await self.results()
        self.assertCountEqual(changed["keep.txt"], original["keep.txt"])
        self.assertCountEqual(self.model.inputs, changed["many.txt"] + ["new file"])
        self.assertNotIn("Old", "".join(changed["many.txt"]))
        (self.folder / "many.txt").unlink()
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(self.model.inputs, [])
        self.assertEqual(await self.results(), {"keep.txt": changed["keep.txt"], "new.txt": ["new file"]})
        self.assertEqual(set(self.rows["manuals"]), {"keep.txt", "new.txt"})
        (self.folder / "keep.txt").unlink()
        (self.folder / "new.txt").unlink()
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(self.model.inputs, [])
        self.assertEqual(await self.results(), {})
        self.assertEqual(self.rows["manuals"], {})

    async def test_missing_rows_or_wrong_model_do_not_trigger_a_paid_rebuild(self) -> None:
        (self.folder / "a.txt").write_text("original")
        await self.refresh(full=True)
        self.tracking.get_embedding_config_hash = lambda: "other"
        mismatch = await self.refresh()
        self.assertIs(mismatch.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(self.model.inputs, [])
        self.tracking.get_embedding_config_hash = lambda: "ollama:local:default"
        self.rows["manuals"]["a.txt"].chunk_count += 1
        damaged = await self.refresh()
        self.assertIs(damaged.status, FilesystemIndexStatus.FAILED)
        self.assertIn("full re-index", str(damaged.error_message).lower())
        self.assertEqual(self.model.inputs, [])
        self.assertFalse(await FaissBackend().load_index("manuals", self.model))
        self.rows["manuals"]["a.txt"].chunk_count -= 1
        self.assertEqual(await self.results(), {"a.txt": ["original"]})

    async def test_failed_publication_rolls_back_file_tracking_and_disk(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("original")
        await self.refresh(full=True)
        original_rows = dict(self.rows["manuals"])
        path.write_text("replacement")
        with patch.object(vector_backends, "_promote_staged_file_metadata", AsyncMock(side_effect=RuntimeError("transaction failed"))):
            failed = await self.refresh()
        self.assertIs(failed.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(await self.results(), {"a.txt": ["original"]})
        self.assertEqual(self.rows["manuals"], original_rows)
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(await self.results(), {"a.txt": ["replacement"]})

    async def test_cannot_search_another_index_while_requested_index_is_unloaded(self) -> None:
        (self.folder / "a.txt").write_text("only in manuals")
        await self.refresh(full=True)
        self.assertEqual(await self.search(self.backend, "test", "other"), [])

    async def test_same_size_edit_with_preserved_mtime_is_not_skipped(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("first")
        await self.refresh()
        path.write_text("later")
        os.utime(path, (1, 1))
        await self.refresh()
        self.assertEqual(self.model.inputs, ["later"])
        self.assertEqual(await self.results(), {"a.txt": ["later"]})

    async def test_unreadable_source_during_scan_is_not_a_deletion(self) -> None:
        source = self.folder / "a.txt"
        source.write_text("still present")
        (self.folder / "b.txt").write_text("also present")
        await self.refresh(full=True)
        original = Path.open

        def fail_read(path: Path, *args, **kwargs):
            if path == source:
                raise PermissionError("unreadable")
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", fail_read):
            job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(self.model.inputs, [])
        self.assertEqual(len(await self.results()), 2)

    async def test_partial_batch_preserves_the_complete_serving_generation(self) -> None:
        path = self.folder / "old.txt"
        path.write_text("first")
        await self.refresh(full=True)
        path.write_text("second")
        (self.folder / "added.txt").write_text("new content")
        original = self.service._load_and_chunk_file

        async def fail_one(file_path: Path, *args, **kwargs):
            if file_path == path:
                raise OSError("lost connection")
            return await original(file_path, *args, **kwargs)

        with patch.object(self.service, "_load_and_chunk_file", fail_one):
            job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(await self.results(), {"old.txt": ["first"]})
        self.assertEqual(set(self.rows["manuals"]), {"old.txt"})

    async def test_cancel_during_finalization_does_not_publish_or_contaminate_retry(self) -> None:
        path = self.folder / "old.txt"
        path.write_text("first")
        await self.refresh()
        path.write_text("interrupted")
        original = self.backend.finalize_index

        cancelled = False

        async def cancel_after_save(name: str) -> None:
            nonlocal cancelled
            await original(name)
            cancelled = True

        with patch.object(self.backend, "finalize_index", cancel_after_save), patch.object(self.service, "_is_cancelled", side_effect=lambda _: cancelled):
            job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.CANCELLED)
        self.assertEqual(await self.results(), {"old.txt": ["first"]})
        path.write_text("retry")
        await self.refresh()
        self.assertEqual(await self.results(), {"old.txt": ["retry"]})

    async def test_legacy_folder_stays_searchable_but_another_folders_tracking_cannot_authorize_reuse(self) -> None:
        path = self.folder / "before.txt"
        path.write_text("stored")
        legacy = self.backend._get_index_path("manuals")
        metadata = {"file_path": path.name, "source": path.name, "index_name": "manuals", "page": 19}
        FAISS.from_texts(["stored"], self.model, metadatas=[metadata]).save_local(str(legacy))
        self.rows["manuals"] = {
            path.name: FilesystemFileMetadata(
                index_name="manuals", file_path=path.name, file_size=6, file_hash=hashlib.sha256(b"stored").hexdigest(), chunk_count=1
            )
        }
        old_index = (legacy / "index.faiss").read_bytes()
        self.assertEqual(await self.results(), {"before.txt": ["stored"]})
        self.settings["embedding_model"] = "other"
        self.tracking.embedding_config_hash = "ollama:other:default"
        self.tracking.get_embedding_config_hash = lambda: "ollama:other:default"
        (self.folder / "after.txt").write_text("added")
        job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertIn("full re-index", str(job.error_message).lower())
        self.assertEqual(self.model.inputs, [])
        self.assertEqual((legacy / "index.faiss").read_bytes(), old_index)
        self.assertEqual(await self.results(), {"before.txt": ["stored"]})

    async def test_corrupt_generation_or_missing_inventory_fails_before_embedding(self) -> None:
        (self.folder / "one.txt").write_text("old")
        await self.refresh()
        generation = self.backend._serving_index_path("manuals")
        (self.folder / "two.txt").write_text("new")
        rows = self.rows.pop("manuals")
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.FAILED)
        self.assertFalse(self.model.inputs)
        self.rows["manuals"] = rows
        (generation / "index.pkl").unlink()
        failed = await self.refresh()
        self.assertIs(failed.status, FilesystemIndexStatus.FAILED)
        self.assertIn("full re-index", str(failed.error_message).lower())
        self.assertFalse(self.model.inputs)

    async def test_config_change_with_same_dimension_is_detected_after_global_tracking_moves(self) -> None:
        (self.folder / "one.txt").write_text("old")
        await self.refresh()
        self.settings["embedding_model"] = "other"
        self.tracking.embedding_config_hash = "ollama:other:default"
        self.tracking.get_embedding_config_hash = lambda: "ollama:other:default"
        self.config.index_name = "second"
        self.tool_id = "second-folder"
        self.assertIs((await self.refresh(full=True)).status, FilesystemIndexStatus.COMPLETED)
        self.config.index_name = "manuals"
        self.tool_id = "folder"
        (self.folder / "two.txt").write_text("new")
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.FAILED)
        self.assertFalse(self.model.inputs)
        self.assertFalse(await FaissBackend().load_index("manuals", self.model))
        self.settings["embedding_model"] = "local"
        self.assertEqual(await self.results(), {"one.txt": ["old"]})

    async def test_wrong_new_dimension_leaves_the_old_index_and_hashes_intact(self) -> None:
        path = self.folder / "one.txt"
        path.write_text("old")
        await self.refresh()
        path.write_text("new")
        self.model.dimensions = 5
        failed = await self.refresh()
        self.assertIs(failed.status, FilesystemIndexStatus.FAILED)
        self.model.dimensions = 8
        self.assertEqual(await self.results(), {"one.txt": ["old"]})
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(self.model.inputs, ["new"])

    async def test_limit_does_not_turn_a_partial_scan_into_deletions(self) -> None:
        for i in range(2):
            (self.folder / f"{i}.txt").write_text(str(i))
        await self.refresh()
        self.config.max_total_files = 1
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.FAILED)
        self.assertEqual(len(await self.results()), 2)
        self.assertEqual(self.model.inputs, [])

    async def test_missing_previously_indexed_store_is_not_a_first_run(self) -> None:
        (self.folder / "one.txt").write_text("prior file")
        self.config.last_indexed_at = utc_now()
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.FAILED)
        self.assertFalse(self.model.inputs)

    async def test_interrupted_commit_with_equal_chunk_counts_cannot_pass_as_unchanged(self) -> None:
        (self.folder / "one.txt").write_text("a")
        await self.refresh()
        self.rows["manuals"]["one.txt"].file_hash = "bad"
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.FAILED)
        self.assertFalse(self.model.inputs)

    async def test_overlapping_refresh_cannot_overwrite_another_writer(self) -> None:
        (self.folder / "one.txt").write_text("one")
        active = self.backend.begin_folder_update("Manuals")
        try:
            self.assertIs((await self.refresh()).status, FilesystemIndexStatus.FAILED)
            self.assertEqual(self.model.inputs, [])
        finally:
            self.backend.end_folder_update(active)
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)

    async def test_cold_noop_restores_search_without_embedding(self) -> None:
        (self.folder / "a.txt").write_text("unchanged")
        await self.refresh()
        cold = FaissBackend()
        with patch.object(vector_backends, "_faiss_backend", cold):
            job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(self.model.inputs, [])
        hits = await self.search(cold, "unchanged")
        self.assertEqual([hit["content"] for hit in hits], ["unchanged"])

    async def test_failed_pointer_restoration_never_deletes_either_generation(self) -> None:
        source = self.folder / "a.txt"
        source.write_text("before")
        await self.refresh()
        old = self.backend._serving_index_path("manuals")
        source.write_text("after")
        with (
            patch.object(vector_backends, "_promote_staged_file_metadata", AsyncMock(side_effect=RuntimeError("transaction failed"))),
            patch.object(self.backend, "_restore_serving_manifest", side_effect=OSError("restore failed")),
        ):
            failed = await self.refresh()
        self.assertIs(failed.status, FilesystemIndexStatus.FAILED)
        current = self.backend._serving_index_path("manuals")
        self.assertNotEqual(current, old)
        for path in (old, current):
            self.assertTrue((path / "index.faiss").is_file() and (path / "index.pkl").is_file())
        self.assertIn("recover", str(failed.error_message).lower())

    async def test_restart_rejects_pointer_ahead_of_committed_file_hashes(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("before")
        await self.refresh()
        old = self.rows["manuals"]
        path.write_text("after")
        await self.refresh()
        self.rows["manuals"] = old
        cold = FaissBackend()
        rag = RAGComponents()
        rag._tool_configs = [self.folder_config()]
        rag._app_settings = self.settings
        rag._embedding_model = self.model
        with patch.object(vector_backends, "_faiss_backend", cold):
            await rag._load_filesystem_faiss_indexes()
        self.assertEqual(rag._index_details["manuals"]["status"], "error")
        self.assertFalse(cold.is_loaded("manuals"))

    async def test_slow_reload_cannot_displace_a_newer_publication(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("old")
        await self.refresh()
        read = faiss_refresh.FolderSnapshot.load
        ready, release = asyncio.Event(), asyncio.Event()

        async def wait_after_read(*args, **kwargs):
            result = await read(*args, **kwargs)
            ready.set()
            await release.wait()
            return result

        with patch.object(faiss_refresh.FolderSnapshot, "load", wait_after_read):
            reload_task = asyncio.create_task(self.backend.load_index("manuals", self.model))
            await asyncio.wait_for(ready.wait(), 5)
        try:
            path.write_text("new")
            self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        finally:
            release.set()
            await reload_task
        hits = await self.search(self.backend, "new")
        self.assertEqual([hit["content"] for hit in hits], ["new"])

    async def test_cancellation_is_declined_after_publication_starts(self) -> None:
        (self.folder / "a.txt").write_text("new")
        publish = self.backend.publish_staged_index
        decisions = []

        async def at_cutoff(*args, **kwargs):
            decisions.append(await self.service.cancel_job(job.id))
            return await publish(*args, **kwargs)

        job = FilesystemIndexJob(id=uuid4().hex, tool_config_id=self.tool_id, index_name="manuals")
        self.service._active_jobs[job.id] = job
        with patch.object(self.backend, "publish_staged_index", at_cutoff):
            await self.service._process_index(job, self.config, full_reindex=False)
        self.assertEqual(decisions, [False])
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED)
        self.assertFalse(job.cancel_requested)

    async def test_noop_repairs_an_obsolete_hot_snapshot(self) -> None:
        source = self.folder / "a.txt"
        source.write_text("old")
        await self.refresh()
        stale = self.backend._loaded_indexes["manuals"]
        source.write_text("new")
        await self.refresh()
        self.backend._loaded_indexes["manuals"] = stale
        await self.refresh()
        self.assertEqual(self.model.inputs, [])
        hits = await self.search(self.backend, "new")
        self.assertEqual([hit["content"] for hit in hits], ["new"])

    async def test_rename_then_incremental_reuses_original_vectors(self) -> None:
        (self.folder / "one.txt").write_text("keep")
        await self.refresh()
        await self.promote(None, "manuals", "renamed")
        self.assertTrue(await self.backend.rename_index("manuals", "renamed"))
        self.config.index_name = "renamed"
        (self.folder / "two.txt").write_text("add")
        job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        self.assertEqual(self.model.inputs, ["add"])
        self.assertEqual(await self.results(), {"one.txt": ["keep"], "two.txt": ["add"]})

    async def test_delete_cannot_race_a_refresh_and_resurrect_an_index(self) -> None:
        (self.folder / "one.txt").write_text("keep")
        await self.refresh()
        (self.folder / "two.txt").write_text("add")
        started, release = asyncio.Event(), asyncio.Event()
        load = self.service._load_and_chunk_file

        async def pause(*args, **kwargs):
            started.set()
            await release.wait()
            return await load(*args, **kwargs)

        with patch.object(self.service, "_load_and_chunk_file", pause):
            task = asyncio.create_task(self.refresh())
            try:
                await asyncio.wait_for(started.wait(), 5)
                with self.assertRaises(RuntimeError):
                    await self.backend.delete_index("manuals")
            finally:
                release.set()
                await task
        self.assertEqual(len(await self.results()), 2)

    async def test_an_ordinary_parser_failure_cannot_publish_a_partial_full_replacement(self) -> None:
        (self.folder / "first.txt").write_text("original")
        (self.folder / "other.txt").write_text("original other")
        await self.refresh(full=True)
        previous = self.backend._serving_index_path("manuals")
        (self.folder / "other.txt").write_text("replacement")
        load = self.service._load_and_chunk_file

        async def fail_first(path, *args, **kwargs):
            if path.name == "first.txt":
                raise ValueError("synthetic parser error")
            return await load(path, *args, **kwargs)

        with patch.object(self.service, "_load_and_chunk_file", fail_first):
            job = await self.refresh(full=True)
        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(previous, self.backend._serving_index_path("manuals"))
        self.assertEqual(await self.results(), {"first.txt": ["original"], "other.txt": ["original other"]})

    async def test_disappearing_staged_rows_roll_back_the_actual_promotion_helper(self) -> None:
        source = self.folder / "a.txt"
        source.write_text("before")
        await self.refresh()
        previous = self.backend._serving_index_path("manuals")
        source.write_text("after")
        with patch.object(vector_backends, "_promote_staged_file_metadata", self.real_promote):
            job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(previous, self.backend._serving_index_path("manuals"))
        self.assertEqual(await self.results(), {"a.txt": ["before"]})

    async def test_old_snapshot_remains_admitted_until_copy_but_not_finalization(self) -> None:
        (self.folder / "a.txt").write_text("keep")
        await self.refresh()
        (self.folder / "b.txt").write_text("add")
        copy = self.backend.stage_retained_files
        active = []

        async def copy_rows(*args, **kwargs):
            active.append(self.governor.snapshot()["committed_bytes"])
            await copy(*args, **kwargs)

        async def build(*args):
            active.append(self.governor.snapshot()["committed_bytes"])
            return await build_locally(*args)

        with patch.object(self.backend, "stage_retained_files", copy_rows), patch.object(vector_backends, "prepare_faiss_artifact", build):
            job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        self.assertGreater(active[0], 0)
        self.assertEqual(active[1], 0)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_shutdown_drains_pointer_and_transaction_after_cutoff(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("old")
        await self.refresh()
        path.write_text("changed")
        loop = asyncio.get_running_loop()
        started, release = asyncio.Event(), threading.Event()
        write = self.backend._write_serving_generation

        def slow_write(*args):
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=5)
            write(*args)

        with patch.object(self.backend, "_write_serving_generation", slow_write):
            task = asyncio.create_task(self.refresh())
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(await self.results(), {"a.txt": ["changed"]})

    async def test_warm_reload_rejects_wrong_model_and_inventory_without_leaving_stale_results(self) -> None:
        (self.folder / "one.txt").write_text("original")
        await self.refresh()
        rag = RAGComponents()
        rag._tool_configs = [self.folder_config()]
        rag._app_settings = self.settings
        rag._embedding_model = self.model
        self.settings["embedding_model"] = "other"
        await rag._load_filesystem_faiss_indexes()
        self.assertEqual(rag._index_details["manuals"]["status"], "error")
        self.assertEqual(await self.search(self.backend, "query"), [])
        self.settings["embedding_model"] = "local"
        await rag._load_filesystem_faiss_indexes()
        self.assertTrue(self.backend.is_loaded("manuals"))
        self.rows["manuals"]["one.txt"].file_hash = "changed"
        await rag._load_filesystem_faiss_indexes()
        self.assertFalse(self.backend.is_loaded("manuals"))

    async def test_writer_contention_does_not_evict_a_valid_warm_index(self) -> None:
        (self.folder / "one.txt").write_text("original")
        await self.refresh()
        with faiss_refresh.reserve_folder_names("manuals"):
            loaded = await asyncio.create_task(self.backend.load_index("manuals", self.model))
        self.assertFalse(loaded)
        self.assertTrue(self.backend.is_loaded("manuals"))

    async def test_switch_back_to_proven_folder_ignores_stale_global_model_and_dimension(self) -> None:
        (self.folder / "one.txt").write_text("keep")
        await self.refresh()
        self.settings["embedding_model"] = "other"
        self.tracking.get_embedding_config_hash = lambda: "ollama:other:default"
        self.tool_id, self.config.index_name = "other-folder", "other"
        self.model.dimensions = 5
        self.assertIs((await self.refresh(full=True)).status, FilesystemIndexStatus.COMPLETED)
        self.tracking.embedding_config_hash, self.tracking.embedding_dimension = "ollama:other:default", 5
        self.settings["embedding_model"] = "local"
        self.tracking.get_embedding_config_hash = lambda: "ollama:local:default"
        self.tool_id, self.config.index_name = "folder", "manuals"
        self.model.dimensions = 8
        job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        self.assertEqual(self.model.inputs, [])
        self.assertEqual(await self.results(), {"one.txt": ["keep"]})
        (self.folder / "two.txt").write_text("added")
        self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(self.model.inputs, ["added"])
        self.assertEqual(await self.results(), {"one.txt": ["keep"], "two.txt": ["added"]})

    async def test_external_cancel_during_commit_drains_before_return(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("before")
        await self.refresh()
        path.write_text("after")
        committing, ack = asyncio.Event(), asyncio.Event()

        async def wait_for_commit(*_args):
            committing.set()
            await ack.wait()

        self.database.tx.return_value.__aexit__.side_effect = wait_for_commit
        task = asyncio.create_task(self.refresh())
        try:
            await asyncio.wait_for(committing.wait(), 10)
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
        finally:
            ack.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(await self.results(), {"a.txt": ["after"]})
        hits = await self.search(self.backend, "after")
        self.assertEqual([hit["content"] for hit in hits], ["after"])

    async def test_lost_commit_ack_reconciles_new_inventory_instead_of_deleting_it(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("before")
        await self.refresh()
        path.write_text("after")
        self.database.tx.return_value.__aexit__.side_effect = [ConnectionError("ack lost"), False]
        self.database.tx.return_value.__aenter__.return_value.filesystemfilemetadata.find_many = AsyncMock(side_effect=self.read_rows)
        job = await self.refresh()
        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        self.assertEqual(await self.results(), {"a.txt": ["after"]})

    async def test_unknown_commit_keeps_both_generations_for_recovery(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("before")
        await self.refresh()
        old = self.backend._serving_index_path("manuals")
        path.write_text("after")
        self.database.tx.return_value.__aexit__.side_effect = ConnectionError("unavailable")
        failed = await self.refresh()
        self.assertIs(failed.status, FilesystemIndexStatus.FAILED)
        self.assertIn("recover", str(failed.error_message).lower())
        self.assertEqual(len(list(old.parent.glob("*/index.faiss"))), 2)

    async def test_lost_ack_with_durable_old_rows_restores_old_pointer(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("before")
        await self.refresh()
        old = self.backend._serving_index_path("manuals")
        old_rows = self.rows["manuals"]
        path.write_text("after")
        tx = self.database.tx.return_value
        tx.__aenter__.return_value.filesystemfilemetadata.find_many = AsyncMock(side_effect=self.read_rows)

        async def lost_reply(*_args):
            if self.rows["manuals"] is not old_rows:
                self.rows["manuals"] = old_rows
                raise ConnectionError("transaction aborted")
            return False

        tx.__aexit__.side_effect = lost_reply
        failed = await self.refresh()
        self.assertIs(failed.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(self.backend._serving_index_path("manuals"), old)
        self.assertEqual(await self.results(), {"a.txt": ["before"]})
        self.assertEqual(list(old.parent.glob("*/index.faiss")), [old / "index.faiss"])

    async def test_delayed_model_rejection_cannot_evict_newer_publication(self) -> None:
        path = self.folder / "a.txt"
        path.write_text("old")
        await self.refresh()
        ready, release = asyncio.Event(), asyncio.Event()
        load = faiss_refresh.FolderSnapshot.load

        async def delayed_mismatch(*args, **kwargs):
            try:
                return await load(*args, **kwargs)
            except faiss_refresh.FolderMismatch:
                ready.set()
                await release.wait()
                raise

        with patch.object(faiss_refresh.FolderSnapshot, "load", delayed_mismatch):
            stale = asyncio.create_task(self.backend.load_index("manuals", self.model, app_settings={**self.settings, "embedding_model": "other"}))
            await asyncio.wait_for(ready.wait(), 5)
        try:
            path.write_text("new")
            self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
        finally:
            release.set()
            await stale
        hits = await self.search(self.backend, "new")
        self.assertEqual([hit["content"] for hit in hits], ["new"])

    async def test_model_switch_hides_cached_and_late_writer_results_until_compatible(self) -> None:
        source = self.folder / "one.txt"
        source.write_text("initial")
        await self.refresh()
        rag = RAGComponents()
        rag._tool_configs = [self.folder_config()]
        rag._embedding_model = self.model

        async def switch(model: str) -> None:
            self.settings["embedding_model"] = model
            rag._app_settings = dict(self.settings)
            await rag._load_filesystem_faiss_indexes()

        async def hits(name: str | None = "manuals") -> list[str]:
            return [hit["content"] for hit in await self.search(self.backend, "query", name)]

        snapshot = self.backend.folder_snapshot
        for action in ("noop", "edit", "failed", "cancelled"):
            with self.subTest(action=action):
                if action != "noop":
                    source.write_text(action)
                entered, release = asyncio.Event(), asyncio.Event()

                async def pause(*args, **kwargs):
                    entered.set()
                    await release.wait()
                    if action == "failed":
                        raise RuntimeError("fixture read failure")
                    return await snapshot(*args, **kwargs)

                with patch.object(self.backend, "folder_snapshot", pause):
                    writer = asyncio.create_task(self.refresh())
                    try:
                        await asyncio.wait_for(entered.wait(), 10)
                        await switch("other")
                        during = await hits()
                        if action == "cancelled":
                            writer.cancel()
                    finally:
                        release.set()
                    if action == "cancelled":
                        with self.assertRaises(asyncio.CancelledError):
                            await writer
                    else:
                        job = await writer
                        expected = FilesystemIndexStatus.FAILED if action == "failed" else FilesystemIndexStatus.COMPLETED
                        self.assertIs(job.status, expected, job.error_message)
                after = await hits(None)
                await switch("local")
                self.assertEqual(await hits(), ["initial" if action == "noop" else "edit"])
                self.assertEqual((during, after), ([], []))

        await switch("other")
        self.tracking.get_embedding_config_hash = lambda: "ollama:other:default"
        source.write_text("new model")
        self.assertIs((await self.refresh(full=True)).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(await hits(), ["new model"])

    async def test_compatible_reload_during_pointer_sql_gap_keeps_previous_searchable(self) -> None:
        source = self.folder / "one.txt"
        source.write_text("old")
        await self.refresh()
        source.write_text("new")
        entered, release = asyncio.Event(), asyncio.Event()

        async def before_sql(*args):
            entered.set()
            await release.wait()
            await self.promote(*args)

        with patch.object(vector_backends, "_promote_staged_file_metadata", before_sql):
            writer = asyncio.create_task(self.refresh())
            try:
                await asyncio.wait_for(entered.wait(), 10)
                self.assertFalse(await self.backend.load_index("manuals", self.model, app_settings=self.settings))
                hits = await self.search(self.backend, "query")
                self.assertEqual([hit["content"] for hit in hits], ["old"])
            finally:
                release.set()
                await writer
        hits = await self.search(self.backend, "query")
        self.assertEqual([hit["content"] for hit in hits], ["new"])

    async def test_inflight_results_and_old_query_vectors_cannot_cross_a_model_change(self) -> None:
        (self.folder / "one.txt").write_text("old")
        await self.refresh()
        before = dict(self.settings)
        ready, release = asyncio.Event(), asyncio.Event()
        run = vector_backends.faiss_search_coordinator.run

        async def hold_results(*args, **kwargs):
            results = await run(*args, **kwargs)
            ready.set()
            await release.wait()
            return results

        query, original_key = await faiss_refresh.embed_folder_query("query", before, self.model)
        with patch.object(vector_backends.faiss_search_coordinator, "run", hold_results):
            pending = asyncio.create_task(self.backend.search(query, "manuals", query_model=original_key))
            try:
                await asyncio.wait_for(ready.wait(), 5)
                self.settings["embedding_model"] = "other"
                self.backend.select_folder_model(self.settings, self.model)
            finally:
                release.set()
            self.assertEqual(await pending, [])
        self.tracking.get_embedding_config_hash = lambda: "ollama:other:default"
        self.assertIs((await self.refresh(full=True)).status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(await self.backend.search(query, "manuals", query_model=original_key), [])
        self.assertEqual(await self.backend.search(query, "manuals"), [])
        self.assertEqual(len(await self.search(self.backend, "query")), 1)

    async def test_native_folder_aggregate_batches_only_live_scopes_and_rechecks_delivery(self) -> None:
        configs = [self.folder_config(), self.folder_config("second-tool", "second"), self.folder_config("disabled", "denied")]
        tools = {config["id"]: SimpleNamespace(**config) for config in configs}
        tools["disabled"].enabled = False
        first = SearchScope("filesystem", "folder")
        second = SearchScope("filesystem", "second-tool")
        policy = SearchPolicy("text", "", "", 0, "faiss")

        async def batch(query, *, scopes, index_names, reauthorize, **kwargs):
            self.assertEqual(list(scopes), [first, second])
            self.assertEqual(index_names, {first: "manuals", second: "second"})
            self.assertTrue(await reauthorize(first))
            tools["folder"].enabled = False
            self.assertFalse(await reauthorize(first))
            stale = SearchHit(first, SearchRecord("a.txt", "revoked"), 1, "text")
            valid = SearchHit(second, SearchRecord("b.txt", "permitted"), 1, "text")
            return SearchResult((stale, valid, valid), False, ())

        with (
            patch("ragtime.core.app_settings.get_enabled_tool_configs", AsyncMock(return_value=configs)),
            patch("ragtime.indexer.repository.repository.get_tool_config", AsyncMock(side_effect=tools.get)),
            patch("ragtime.core.database.get_db", AsyncMock(return_value=self.database)),
            patch("ragtime.search.storage.SearchStore.active", AsyncMock(side_effect=lambda scope: SearchGeneration(scope, "1", policy))),
            patch("ragtime.search.retrieval.server.search_server", AsyncMock(side_effect=batch)) as search,
            patch.object(filesystem_indexer, "_get_query_embedding", AsyncMock()) as embed,
        ):
            response = await filesystem_indexer.filesystem_indexer_tool.ainvoke({"query": "symbol"})
            self.assertEqual(response.count("permitted"), 1)
            self.assertNotIn("revoked", response)
            tools["second-tool"].enabled = False
            await filesystem_indexer.filesystem_indexer_tool.ainvoke({"query": "symbol"})
            search.assert_awaited_once()
            embed.assert_not_awaited()

    async def test_aggregate_delivery_rechecks_every_store_after_the_last_native_search(self) -> None:
        path = self.folder / "one.txt"
        path.write_text("closest")
        await self.refresh()
        self.tool_id, self.config.index_name = "second-tool", "second"
        path.write_text("second hit")
        await self.refresh(full=True)
        self.tool_id, self.config.index_name = "folder", "manuals"
        run = vector_backends.faiss_search_coordinator.run
        configs = [self.folder_config(), self.folder_config("second-tool", "second")]
        tools = {config["id"]: SimpleNamespace(**config) for config in configs}
        settings = {**self.settings, "embedding_config_hash": self.tracking.embedding_config_hash}

        for action in ("unchanged", "model-switch", "replace-first"):
            with self.subTest(action=action):
                self.backend.select_folder_model(self.settings, self.model)
                reached, release = asyncio.Event(), asyncio.Event()

                async def pause_second(name, *args, **kwargs):
                    result = await run(name, *args, **kwargs)
                    if name == "second":
                        reached.set()
                        await release.wait()
                    return result

                with (
                    patch.object(vector_backends.faiss_search_coordinator, "run", pause_second),
                    patch("ragtime.core.app_settings.get_enabled_tool_configs", AsyncMock(return_value=configs)),
                    patch("ragtime.indexer.repository.repository.get_tool_config", AsyncMock(side_effect=tools.get)),
                    patch("ragtime.core.database.get_db", AsyncMock(return_value=self.database)),
                    patch("ragtime.search.retrieval.server.get_db", AsyncMock(return_value=self.database)),
                    patch("ragtime.search.retrieval.server.get_app_settings", AsyncMock(return_value=settings)),
                    patch("ragtime.search.storage.SearchStore.active", AsyncMock(return_value=None)),
                    patch.object(filesystem_indexer, "get_app_settings", AsyncMock(return_value=settings)),
                    patch.object(filesystem_indexer, "get_embeddings_model", AsyncMock(return_value=self.model)) as factory,
                    patch.object(filesystem_indexer, "get_pgvector_backend") as pg,
                ):
                    pending = asyncio.create_task(
                        filesystem_indexer.filesystem_indexer_tool.ainvoke({"query": "closest", "max_results": 1 if action == "replace-first" else 2})
                    )
                    try:
                        await asyncio.wait_for(reached.wait(), 5)
                        if action == "model-switch":
                            self.backend.select_folder_model({**self.settings, "embedding_model": "other"}, self.model)
                        elif action == "replace-first":
                            path.write_text("newer")
                            self.assertIs((await self.refresh()).status, FilesystemIndexStatus.COMPLETED)
                    finally:
                        release.set()
                    response = await pending
                    pg.assert_not_called()
                    factory.assert_awaited_once()
                self.assertEqual("Index: manuals" in response, action == "unchanged")
                self.assertEqual("Index: second" in response, action != "model-switch")
                self.assertNotIn("Content:\nnewer", response)

    async def test_delayed_query_cannot_use_a_new_endpoint_with_the_same_name_and_width(self) -> None:
        self.model.endpoint = "https://a.invalid"
        other = CountingEmbeddings()
        other.endpoint = "https://b.invalid"
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(text):
            vector = self.model.embed_query(text)
            started.set()
            await release.wait()
            self.model.endpoint = other.endpoint
            return vector

        scope = SearchScope("filesystem", self.tool_id)
        settings = {**self.settings, "embedding_config_hash": self.tracking.embedding_config_hash}
        with (
            patch("ragtime.core.database.get_db", AsyncMock(return_value=self.database)),
            patch("ragtime.search.storage.SearchStore.active", AsyncMock(return_value=None)),
            patch("ragtime.search.retrieval.server.search_server", AsyncMock(return_value=SearchResult((), False, (scope,)))),
            patch.object(filesystem_indexer, "get_app_settings", AsyncMock(return_value=settings)),
            patch.object(filesystem_indexer, "get_embeddings_model", AsyncMock(return_value=self.model)) as factory,
            patch.object(filesystem_indexer, "get_pgvector_backend") as pg,
            patch.object(self.model, "aembed_query", AsyncMock(side_effect=delayed)) as embed,
        ):
            query = asyncio.create_task(filesystem_indexer.search_filesystem_index("query", "manuals", tool_config_id=self.tool_id))
            try:
                await asyncio.wait_for(started.wait(), 5)
                (self.folder / "one.txt").write_text("B only")
                with patch.object(self.service, "_get_embeddings", AsyncMock(return_value=other)):
                    self.assertIs((await self.refresh(full=True)).status, FilesystemIndexStatus.COMPLETED)
                self.backend.select_folder_model(self.settings, other)
            finally:
                release.set()
            result = await query
            factory.assert_awaited_once()
            embed.assert_awaited_once_with("query")
            pg.assert_not_called()
            self.assertNotIn("B only", result)
            self.assertNotIn(".invalid", result)
            factory.return_value = other
            self.assertIn("B only", await filesystem_indexer.search_filesystem_index("query", "manuals", tool_config_id=self.tool_id))

    async def test_git_history_reuses_the_original_provider_key_for_each_folder(self) -> None:
        self.model.endpoint = "https://a.invalid"
        original = faiss_refresh.embedding_model_key(faiss_refresh.embedding_config_hash(self.settings), self.model)

        async def delayed(text):
            self.model.endpoint = "https://b.invalid"
            return self.model.embed_query(text)

        scopes = (SearchScope("git", "first"), SearchScope("git", "second"))
        policy = SearchPolicy("hybrid", "ollama", "local", self.model.dimensions, "faiss", faiss_refresh.embedding_config_hash(self.settings))
        handles = {scope.index_id: MagicMock(index=SimpleNamespace(d=self.model.dimensions, ntotal=1)) for scope in scopes}
        records = {
            scope: SearchRecord("git:commit:12345678", f"commit in {scope.index_id}", metadata={"type": "git_commit", "commit_hash": "1234567890ab"})
            for scope in scopes
        }
        self.database.indexmetadata.find_unique = AsyncMock(
            side_effect=lambda where: SimpleNamespace(
                id=where["name"], name=where["name"], sourceType="git", vectorStoreType="faiss", enabled=True, configSnapshot={"search_mode": "hybrid"}
            )
        )

        async def retrieve(name, _fn, vector, **kwargs):
            self.assertEqual(vector, self.model.embed_query("history"))
            record = records[SearchScope("git", name)]
            return [SimpleNamespace(page_content=record.content, metadata={**record.metadata, "source": record.path, "chunk_index": 0})]

        with (
            patch.object(git_history, "_find_git_repos", AsyncMock(return_value=[("first", self.folder), ("second", self.folder)])),
            patch.object(server, "search_server", AsyncMock(wraps=server.search_server)) as adapter,
            patch.object(server, "get_db", AsyncMock(return_value=self.database)),
            patch.object(server, "get_app_settings", AsyncMock(return_value={**self.settings, "search_use_mmr": False})),
            patch("ragtime.core.database.get_db", AsyncMock(return_value=self.database)),
            patch("ragtime.search.storage.SearchStore.active", AsyncMock(side_effect=lambda scope: SearchGeneration(scope, "current", policy))),
            patch("ragtime.search.storage.SearchStore.lookup", AsyncMock(side_effect=lambda generation, keys: [records[generation.scope]])),
            patch.object(git_history, "_search_commits_fuzzy", AsyncMock(return_value=(None, []))),
            patch.object(server, "get_embeddings_model", AsyncMock(return_value=self.model)) as factory,
            patch("ragtime.rag.rag.faiss_dbs", handles),
            patch.object(self.model, "aembed_query", AsyncMock(side_effect=delayed)) as embed,
            patch.object(server.faiss_search_coordinator, "run", AsyncMock(side_effect=retrieve)) as search,
            patch.object(self.backend, "search", AsyncMock()) as folder_search,
        ):
            response = await git_history.search_git_history(
                action="search_commits",
                query="history",
                available_repos=["first", "second"],
                reauthorize=AsyncMock(side_effect=lambda scope: scope in scopes),
                mode="semantic",
            )
        factory.assert_awaited_once()
        embed.assert_awaited_once_with("history")
        self.assertEqual(list(adapter.call_args.kwargs["query_cache"]), [("history", original)])
        self.assertEqual([call.args[0] for call in search.await_args_list], ["first", "second"])
        self.assertIn("commit in first", response)
        self.assertIn("commit in second", response)
        folder_search.assert_not_awaited()
