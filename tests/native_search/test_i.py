"""Offline tests for native file source indexing."""

import asyncio
import hashlib
import json
import tempfile
import time
import unittest
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ragtime.core import embedding_models
from ragtime.core.datetimes import utc_now
from ragtime.indexer import faiss_refresh, filesystem_service, resource_governor, service, vector_backends
from ragtime.indexer.faiss_artifacts import _build_faiss_generation
from ragtime.indexer.file_utils import collect_files_recursive
from ragtime.indexer.filesystem_service import FilesystemIndexerService
from ragtime.indexer.models import (
    AppSettings,
    FilesystemAnalysisJob,
    FilesystemAnalysisStatus,
    FilesystemConnectionConfig,
    FilesystemIndexJob,
    FilesystemIndexStatus,
    IndexConfig,
    IndexJob,
    ToolType,
    VectorStoreType,
)
from ragtime.indexer.resource_governor import IndexingResourceGovernor, MiB, _Metrics
from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchScope
from ragtime.search.retrieval.legacy import LEGACY_RECOVERY, legacy_embedding_identity
from ragtime.search.scheduler import EmbeddingScheduler
from ragtime.search.storage import SearchStore
from tests.native_search.test_scheduler import RecordingInference
from tests.test_faiss_folder_refresh import build_locally


class _FolderInference(RecordingInference):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [row * 384 for row in super().embed_documents(texts)]


class FileSourceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.service = FilesystemIndexerService()
        self.config = FilesystemConnectionConfig(base_path=str(self.root), index_name="docs", search_mode="text")

    async def test_cold_estimates_are_local_even_with_stale_external_tracking(self) -> None:
        indexer = service.IndexerService(str(self.root / "indexes"))
        (self.root / "guide.txt").write_text("Guide", encoding="utf-8")
        tracked = AppSettings(embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimension=1024)
        tracked.embedding_config_hash = tracked.get_embedding_config_hash()
        for settings, expected in (
            (AppSettings(embedding_provider="builtin", embedding_model="old-model", embedding_dimension=3072), 384),
            (AppSettings(search_mode="text", embedding_provider="openai", embedding_model="text-embedding-3-large", embedding_dimension=3072), None),
            (AppSettings(embedding_provider="ollama", embedding_model="nomic-embed-text", embedding_dimension=3072, embedding_config_hash="other"), 768),
            (AppSettings(embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimensions=512), 512),
            (tracked, 1024),
        ):
            with (
                self.subTest(mode=settings.search_mode),
                patch.object(service.repository, "get_settings", AsyncMock(return_value=settings)),
                patch.object(service.repository, "list_index_metadata", AsyncMock(return_value=[])),
                patch.object(embedding_models, "_cache_loaded", False),
                patch.object(embedding_models, "_embedding_models_cache", {}),
                patch.object(embedding_models, "_fetch_models_dev_embedding_models", AsyncMock(side_effect=AssertionError("catalog fetch"))) as fetch,
                patch.object(service, "get_embeddings_model", AsyncMock(side_effect=AssertionError("model setup"))) as setup,
                patch("ragtime.indexer.llm_exclusions.get_app_settings", AsyncMock(side_effect=AssertionError("LLM setup"))) as llm,
                patch("socket.socket.connect", side_effect=AssertionError("network access")) as connect,
            ):
                result = await indexer._analyze_directory(self.root, ["*"], [], 1000, 100)
                fetch.assert_not_awaited()
                setup.assert_not_awaited()
                llm.assert_not_awaited()
                connect.assert_not_called()
                self.assertEqual(result.memory_estimate.embedding_dimension if result.memory_estimate else None, expected)
                self.assertFalse(any("3072" in warning for warning in result.warnings))

    async def test_explicit_text_estimate_ignores_external_default_and_forwards_mode(self) -> None:
        indexer = service.IndexerService(str(self.root / "indexes"))
        (self.root / "guide.txt").write_text("Guide", encoding="utf-8")
        settings = AppSettings(embedding_provider="openai", embedding_model="text-embedding-3-large", embedding_dimensions=3072)
        with (
            patch.object(service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch("ragtime.indexer.llm_exclusions.get_smart_exclusion_suggestions", AsyncMock(return_value=(["*.tmp"], False))) as suggest,
            patch("socket.socket.connect", side_effect=AssertionError("network access")) as connect,
        ):
            result = await indexer._analyze_directory(self.root, ["*"], [], 1000, 100, search_mode="text")
        self.assertIsNone(result.memory_estimate)
        self.assertEqual(result.suggested_exclusions, ["*.tmp"])
        self.assertEqual(suggest.await_args_list[0].kwargs["search_mode"], "text")
        connect.assert_not_called()

    async def test_folder_draft_does_not_authorize_external_analysis(self) -> None:
        (self.root / "guide.txt").write_text("Guide", encoding="utf-8")
        config = self.config.model_copy(update={"search_mode": "hybrid"})
        job = FilesystemAnalysisJob(id="draft", tool_config_id="folder")
        with (
            patch("ragtime.indexer.llm_exclusions.get_smart_exclusion_suggestions", AsyncMock(return_value=([], False))) as suggest,
            patch.object(self.service, "_append_embedding_dimension_warning", AsyncMock()),
        ):
            await self.service._run_analysis(job, config)
        self.assertEqual(job.status, FilesystemAnalysisStatus.COMPLETED, job.error_message)
        suggest.assert_awaited_once()
        self.assertNotIn("search_mode", suggest.await_args_list[0].kwargs)

    @contextmanager
    def _native_folder(self, governor: IndexingResourceGovernor) -> Iterator[SimpleNamespace]:
        folder = self.root / "folder"
        folder.mkdir()
        source = folder / "manual.txt"
        source.write_text("Serving manual", encoding="utf-8")
        config = FilesystemConnectionConfig(base_path=str(folder), index_name="docs", vector_store_type=VectorStoreType.FAISS, search_mode="hybrid")
        tool = SimpleNamespace(connection_config=config.model_dump(), enabled=True)
        self.enterContext(patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", self.root / "indexes"))
        backend = vector_backends.FaissBackend()
        db = MagicMock()
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        db.filesystemfilemetadata.delete_many = AsyncMock()
        db.query_raw = AsyncMock(return_value=[])
        tx = db.tx.return_value.__aenter__.return_value
        tx.filesystemfilemetadata.delete_many = AsyncMock()
        tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
        tx.query_raw = AsyncMock(return_value=[{"id": "active"}])
        model = MagicMock(spec=Embeddings, provider="builtin", model="bge-small-en-v1.5", dimension=384, endpoint="builtin", fingerprint="pack")
        model.aembed_documents = AsyncMock(side_effect=lambda texts: [[1.0] * 384 for _ in texts])
        active = None

        async def publish(generation, *, tx=None, before_publish=None):
            nonlocal active
            if before_publish:
                await before_publish(db.tx.return_value.__aenter__.return_value)
            active = generation

        async def refresh(identifier: str, *, adopt: bool = False, full: bool = True) -> None:
            job = FilesystemIndexJob(id=identifier, tool_config_id="tool", index_name="docs")
            await self.service._process_index(job, config, full_reindex=full, adopt_search_settings=adopt)
            self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)

        self.enterContext(patch.object(resource_governor, "resource_governor", governor))
        self.enterContext(patch.object(vector_backends, "resource_governor", governor))
        self.enterContext(patch.object(faiss_refresh, "resource_governor", governor))
        self.enterContext(patch.object(filesystem_service, "lock_index_names", AsyncMock()))
        self.enterContext(patch.object(filesystem_service, "check_index_owner", AsyncMock()))
        with (
            patch("socket.socket.connect", side_effect=AssertionError("network access")) as connect,
            patch.object(vector_backends, "_faiss_backend", backend),
            patch.object(vector_backends, "get_db", AsyncMock(return_value=db)),
            patch.object(vector_backends, "prepare_faiss_artifact", build_locally),
            patch.object(vector_backends, "_promote_staged_file_metadata", AsyncMock()) as promote,
            patch("ragtime.indexer.filesystem_service.get_db", AsyncMock(return_value=db)),
            patch("ragtime.indexer.filesystem_service.repository.get_tool_config", AsyncMock(return_value=tool)),
            patch("ragtime.indexer.repository.IndexerRepository.get_settings", AsyncMock(return_value=AppSettings())),
            patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"embedding_provider": "builtin"})),
            patch.object(self.service, "_get_embeddings", AsyncMock(return_value=model)) as factory,
            patch.object(self.service, "_update_job", AsyncMock()),
            patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
            patch.object(self.service, "_upsert_file_metadata_batch", AsyncMock()),
            patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack") as fingerprint,
            patch.object(SearchStore, "active", AsyncMock(side_effect=lambda scope: active)),
            patch.object(SearchStore, "begin", AsyncMock(side_effect=lambda scope, policy, **kw: SearchGeneration(scope, "g", policy))),
            patch.object(SearchStore, "stage", AsyncMock()) as stage,
            patch.object(SearchStore, "abort", AsyncMock()),
            patch.object(SearchStore, "publish", AsyncMock(side_effect=publish)) as published,
        ):
            yield SimpleNamespace(
                refresh=refresh,
                backend=backend,
                source=source,
                config=config,
                model=model,
                db=db,
                tx=tx,
                stage=stage,
                published=published,
                publish=publish,
                promote=promote,
                fingerprint=fingerprint,
                factory=factory,
            )
            connect.assert_not_called()

    async def test_native_folder_faiss_commits_with_inventory_and_retires_unavailable_sidecar(self) -> None:
        with self._native_folder(MagicMock()) as fixture:
            refresh, backend, source, config = fixture.refresh, fixture.backend, fixture.source, fixture.config
            promote, published, stage, tx = fixture.promote, fixture.published, fixture.stage, fixture.tx
            fingerprint, factory, publish = fixture.fingerprint, fixture.factory, fixture.publish
            await refresh("ready")
            self.assertTrue(backend.is_loaded("docs"))
            self.assertIs(promote.await_args_list[0].args[0], tx)
            self.assertIs(published.await_args_list[0].kwargs["tx"], tx)
            self.assertEqual(stage.await_args_list[0].args[1][0].content, "Serving manual")
            source.write_text("Updated manual", encoding="utf-8")
            original_path = backend._serving_index_path("docs")
            published.side_effect = RuntimeError("native publication failed")
            failed = FilesystemIndexJob(id="failed", tool_config_id="tool", index_name="docs")
            await self.service._process_index(failed, config, full_reindex=True)
            self.assertEqual(failed.status, FilesystemIndexStatus.FAILED)
            self.assertEqual(backend._serving_index_path("docs"), original_path)
            self.assertTrue(backend.is_loaded("docs"))
            published.side_effect = publish
            fingerprint.side_effect = OSError("offline")
            await refresh("missing")
            self.assertFalse(backend.is_loaded("docs"))
            self.assertEqual(stage.await_args_list[-1].args[1][0].content, "Updated manual")
            fingerprint.side_effect = None
            await refresh("repaired")
            self.assertTrue(backend.is_loaded("docs"))
            config.search_mode = "text"
            fingerprint.reset_mock()
            await refresh("text", adopt=True)
            self.assertFalse(backend.is_loaded("docs"))
            fingerprint.assert_not_called()
            self.assertEqual(factory.await_count, 3)

    @asynccontextmanager
    async def _single_slot_folder(self) -> AsyncIterator[tuple[SimpleNamespace, _FolderInference, EmbeddingScheduler]]:
        governor = IndexingResourceGovernor(sampler=lambda: _Metrics(time.monotonic(), 4096 * MiB, 3000 * MiB, cpu_capacity=1.0))
        await governor.start()
        self.addAsyncCleanup(governor.stop)
        inference = _FolderInference()
        worker = EmbeddingScheduler(inference.factory)
        self.addAsyncCleanup(worker.close)
        with self._native_folder(governor) as fixture:
            fixture.model.aembed_documents = worker.embed_documents
            fixture.model.aembed_query = worker.embed_query
            fixture.source.with_name("keep.txt").write_text("Retained", encoding="utf-8")
            await fixture.refresh("seed")
            # Serve the committed two-file inventory through the Prisma boundary on refresh.
            rows = fixture.promote.await_args_list[0].args[3]
            fixture.db.filesystemfilemetadata.find_many.return_value = [
                SimpleNamespace(
                    id=row.id,
                    filePath=path,
                    fileHash=row.file_hash,
                    fileSize=row.file_size,
                    mimeType=row.mime_type,
                    chunkCount=row.chunk_count,
                    lastIndexed=row.last_indexed,
                )
                for path, row in rows.items()
            ]
            fixture.db.query_raw.return_value = [{"path": path, "digest": row.file_hash} for path, row in rows.items()]
            fixture.source.write_text("New manual", encoding="utf-8")
            inference.calls.clear()
            baseline = asyncio.all_tasks()
            yield fixture, inference, worker
            self.assertEqual(governor.snapshot()["committed_bytes"], 0)
            self.assertEqual(worker.status()["queue_depth"], 0)
            self.assertFalse(governor._leases)
            self.assertFalse(governor._waiters)
            self.assertFalse(fixture.backend.active_folder_stages())
            self.assertFalse(asyncio.all_tasks() - baseline)

    async def test_one_cpu_slot_refresh_reuses_snapshot_while_serving_query(self) -> None:
        async with self._single_slot_folder() as (fixture, inference, worker):
            original = fixture.backend._serving_index_path("docs")
            submitting = asyncio.Event()

            async def changed_documents(texts: list[str]) -> list[list[float]]:
                submitting.set()
                return await worker.embed_documents(texts)

            fixture.model.aembed_documents = changed_documents
            refresh = asyncio.create_task(fixture.refresh("delta", full=False))
            try:
                await asyncio.wait_for(submitting.wait(), timeout=5)
                query = asyncio.create_task(faiss_refresh.embed_folder_query("Retained", {}, fixture.model))
                try:
                    _, pending = await asyncio.wait([refresh, query], timeout=3)
                    self.assertFalse(pending, f"One-slot refresh or query stalled, calls={inference.calls}")
                    await refresh
                    vector, key = await query
                finally:
                    query.cancel()
                    await asyncio.gather(query, return_exceptions=True)
            finally:
                refresh.cancel()
                await asyncio.gather(refresh, return_exceptions=True)
            self.assertNotEqual(original, fixture.backend._serving_index_path("docs"))
            self.assertEqual(fixture.published.await_count, 2)
            self.assertCountEqual(inference.calls, [["New manual"], ["Retained"]])
            hits = await fixture.backend.search(vector, "docs", max_results=2, query_model=key)
            self.assertEqual([hit["content"] for hit in hits], ["Retained", "New manual"])

    async def test_only_changed_file_survives_failed_builtin_inference_then_repairs(self) -> None:
        async with self._single_slot_folder() as (fixture, inference, worker):
            backend = fixture.backend
            original = backend._serving_index_path("docs")
            fixture.model.aembed_documents = AsyncMock(side_effect=RuntimeError("model stopped"))
            await fixture.refresh("degraded", full=False)
            fixture.model.aembed_documents.assert_awaited_once_with(["New manual"])
            self.assertEqual(fixture.published.await_count, 2)
            self.assertEqual(fixture.promote.await_count, 1)
            self.assertEqual(backend._serving_index_path("docs"), original)
            self.assertFalse(backend.is_loaded("docs"))
            changed = fixture.stage.await_args_list[-1].args[1][0]
            self.assertEqual((changed.path, changed.content), ("manual.txt", "New manual"))
            for row in fixture.db.query_raw.return_value:
                if row["path"] == changed.path:
                    row["digest"] = changed.metadata["source_hash"]
            fixture.model.aembed_documents = worker.embed_documents
            await fixture.refresh("repair", full=False)
            self.assertEqual(inference.calls, [["New manual"]])
            vector, key = await faiss_refresh.embed_folder_query("Retained", {}, fixture.model)
            hits = await backend.search(vector, "docs", max_results=2, query_model=key)
            self.assertCountEqual([hit["content"] for hit in hits], ["Retained", "New manual"])

    async def test_explicit_text_adoption_survives_ocr_resume_and_retry(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "fresh", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, job, source = self.document_fixture(generation)
        job.config.adopt_search_settings = True
        job.config.adoption_owner_id = "original"
        job.config.adoption_generation = "external"
        job.config = IndexConfig.model_validate(job.config.job_snapshot())
        self.active.return_value = SearchGeneration(generation.scope, "external", SearchPolicy("hybrid", "openai", "old", 1536, "faiss", "old"))
        (source / "manual.txt").write_text("Local only", encoding="utf-8")
        directory = service.UPLOAD_TMP_DIR / job.id
        directory.mkdir(parents=True)
        (directory / "manual.zip").touch()
        snapshot = SimpleNamespace(config_overrides={"ocr_mode": "disabled"}, target=None, pipeline_fingerprint="ocr")

        async def process(resumed, archive, temp):
            await indexer._create_faiss_index(resumed, source)

        with (
            patch.object(service, "load_ocr_job_snapshot", return_value=snapshot),
            patch.object(indexer, "_process_upload", side_effect=process),
            patch.object(service.repository, "get_settings", AsyncMock(return_value=AppSettings(embedding_provider="openai", embedding_model="old"))),
            patch("ragtime.indexer.vector_utils.get_external_embedding_dimension", AsyncMock(side_effect=AssertionError("external probe"))) as probe,
            patch("socket.socket.connect", side_effect=AssertionError("network access")) as connect,
        ):
            retry = await indexer.restore_retry_job_config(job)
            self.assertTrue(retry.adopt_search_settings)
            await indexer._resume_job(job)
            await indexer._processing_tasks[job.id]
        self.assertTrue(self.begin.await_args_list[0].kwargs["rebuild"])
        self.assertEqual(self.begin.await_args_list[0].args[1], generation.policy)
        self.assertNotIn("adopt_search_settings", self.save.await_args_list[0].kwargs["config_snapshot"])
        self.model.assert_not_awaited()
        probe.assert_not_awaited()
        connect.assert_not_called()

    async def test_one_cpu_slot_cancel_drains_current_batch_and_keeps_original_generation(self) -> None:
        async with self._single_slot_folder() as (fixture, inference, worker):
            original = fixture.backend._serving_index_path("docs")
            inference.entered.clear()
            inference.resume.clear()
            refresh = asyncio.create_task(fixture.refresh("cancel", full=False))
            try:
                self.assertTrue(await asyncio.to_thread(inference.entered.wait, 5))
                refresh.cancel()
                await asyncio.sleep(0)
                self.assertFalse(refresh.done(), "A running native batch must drain before its lease can be released")
            finally:
                inference.resume.set()
                refresh.cancel()
                await asyncio.wait_for(asyncio.gather(refresh, return_exceptions=True), timeout=3)
            self.assertTrue(refresh.cancelled())
            self.assertEqual(fixture.backend._serving_index_path("docs"), original)
            self.assertEqual(fixture.published.await_count, 1)
            vector, key = await asyncio.wait_for(faiss_refresh.embed_folder_query("Serving manual", {}, fixture.model), timeout=3)
            hits = await fixture.backend.search(vector, "docs", max_results=2, query_model=key)
            self.assertEqual([hit["content"] for hit in hits], ["Serving manual", "Retained"])
            self.assertEqual(worker.status()["threads"], 1)

    def test_secrets_excluded_before_loading_even_with_explicit_patterns(self) -> None:
        for name in ("keys.pem", ".env.production", "credentials.json", "manual.txt"):
            (self.root / name).write_text("fixture", encoding="utf-8")
        expected = [self.root / "manual.txt"]
        self.assertEqual([path for path, _ in collect_files_recursive(self.root, ["*"], [])], expected)
        self.assertEqual(self.service._collect_files(self.config), expected)

    async def test_text_admission_does_not_require_vector_extension(self) -> None:
        tool = SimpleNamespace(id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={})
        with (
            patch("ragtime.search.job_intent.get_db", AsyncMock(return_value=MagicMock())),
            patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)),
            patch.object(filesystem_service.repository, "get_settings", AsyncMock(return_value=AppSettings())),
            patch.object(SearchStore, "active", AsyncMock(return_value=None)),
            patch.object(self.service, "ensure_pgvector_extension", AsyncMock(return_value=False)) as check,
            patch.object(self.service, "_create_job", AsyncMock()),
            patch.object(self.service, "_process_index", AsyncMock()),
        ):
            for backend in VectorStoreType:
                config = self.config.model_copy(update={"vector_store_type": backend})
                tool.connection_config = config.model_dump(mode="json")
                job = await self.service.trigger_index("tool", config)
                await asyncio.wait_for(self.service._running_tasks[job.id], 1)
            check.assert_not_awaited()

    async def test_fresh_folder_retry_replays_original_text_conversion_without_embedding_setup(self) -> None:
        (self.root / "manual.txt").write_text("Recovered", encoding="utf-8")
        db = MagicMock()
        tx = db.tx.return_value.__aenter__.return_value
        tx.filesystemindexjob.create = AsyncMock()
        tx.filesystemfilemetadata.delete_many = AsyncMock()
        tx.execute_raw = AsyncMock()
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        self.config.search_mode = "hybrid"
        settings = AppSettings(embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimensions=1536)
        tool = SimpleNamespace(
            id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=self.config.model_dump(mode="json")
        )
        scope = SearchScope("filesystem", "tool")
        active = SearchGeneration(
            scope, "previous", SearchPolicy("hybrid", "openai", settings.embedding_model, 1536, "pgvector", settings.get_embedding_config_hash())
        )
        fresh = FilesystemIndexerService()
        self.enterContext(patch("ragtime.search.job_intent.get_db", AsyncMock(return_value=db)))
        self.enterContext(patch.object(filesystem_service, "get_db", AsyncMock(return_value=db)))
        self.enterContext(patch.object(filesystem_service, "_check_folder_owner", AsyncMock()))
        self.enterContext(patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)))
        self.enterContext(patch.object(filesystem_service.repository, "get_settings", AsyncMock(return_value=settings)))
        self.enterContext(patch.object(SearchStore, "active", AsyncMock(return_value=active)))
        self.enterContext(patch.object(self.service, "_process_index", AsyncMock()))
        self.enterContext(patch.object(fresh, "_update_job", AsyncMock()))
        self.enterContext(patch.object(fresh, "_update_tool_config_last_indexed", AsyncMock()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network access")))
        with (
            patch.object(fresh, "_get_embeddings", AsyncMock(side_effect=AssertionError("external provider"))) as setup,
            patch("ragtime.indexer.vector_utils.get_external_embedding_dimension", AsyncMock(side_effect=AssertionError("external probe"))) as probe,
            patch("ragtime.core.app_settings.get_app_settings", AsyncMock(side_effect=AssertionError("mutable settings reread"))),
            patch.object(SearchStore, "begin", AsyncMock(side_effect=lambda scope, policy, **kw: SearchGeneration(scope, "new", policy))) as begin,
            patch.object(SearchStore, "stage", AsyncMock()),
            patch.object(SearchStore, "publish", AsyncMock()) as publish,
            patch.object(SearchStore, "abort", AsyncMock()),
        ):
            initial = await self.service.trigger_index("tool", self.config, full_reindex=True, search_mode="text", adopt_search_settings=True)
            await self.service._running_tasks[initial.id]
            payload = tx.filesystemindexjob.create.await_args_list[0].kwargs["data"]
            self.assertIn("searchIntent", payload)
            stored = getattr(payload["searchIntent"], "data", payload["searchIntent"])
            self.assertNotIn(str(self.root), str(stored))
            row = SimpleNamespace(toolConfigId="tool", searchIntent=stored, status="failed")
            db.filesystemindexjob.find_unique = AsyncMock(return_value=row)
            retried = await fresh.retry_job(initial.id)
            assert retried is not None
            await fresh._running_tasks[retried.id]
            self.assertEqual(retried.status, FilesystemIndexStatus.COMPLETED, retried.error_message)
            self.assertEqual(tx.filesystemindexjob.create.await_args_list[1].kwargs["data"]["searchIntent"].data, stored)
            self.assertEqual(begin.await_args_list[0].args[1], SearchPolicy("text", "", "", 0, "pgvector"))
            self.assertTrue(begin.await_args_list[0].kwargs["rebuild"])
            publish.assert_awaited_once()
            setup.assert_not_awaited()
            probe.assert_not_awaited()
            tool.connection_config["file_patterns"] = ["*.py"]
            with self.assertRaises(ValueError):
                await fresh.retry_job(initial.id)
            tool.connection_config = self.config.model_dump(mode="json")
            row.searchIntent = None
            with self.assertRaises(ValueError):
                await fresh.retry_job(initial.id)
            self.assertEqual(tx.filesystemindexjob.create.await_count, 2)

    async def _run_folder_action(self, *, inventory: bool = False, **action: Any) -> SimpleNamespace:
        """Run a real admission and worker with global text, a saved hybrid tool and an external provider."""
        (self.root / "manual.txt").write_text("Local manual", encoding="utf-8")
        self.config.search_mode = "hybrid"
        tool = SimpleNamespace(
            id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=self.config.model_dump(mode="json")
        )
        settings = AppSettings(search_mode="text", embedding_provider="openai", embedding_model="text-embedding-3-small")
        rows = [SimpleNamespace(id="old", filePath="manual.txt", fileHash="old", fileSize=3, mimeType="text/plain", chunkCount=1, lastIndexed=utc_now())]
        db = MagicMock()
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=rows if inventory else [])
        tx = db.tx.return_value.__aenter__.return_value
        tx.filesystemindexjob.create = AsyncMock()
        tx.filesystemfilemetadata.delete_many = AsyncMock()
        tx.execute_raw = AsyncMock()
        with (
            patch.object(filesystem_service, "get_db", AsyncMock(return_value=db)),
            patch("ragtime.search.job_intent.get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "_check_folder_owner", AsyncMock()),
            patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)),
            patch.object(filesystem_service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(self.service, "_update_job", AsyncMock()),
            patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
            patch.object(self.service, "_get_embeddings", AsyncMock(side_effect=RuntimeError("provider setup"))) as setup,
            patch("ragtime.indexer.vector_utils.get_external_embedding_dimension", AsyncMock(return_value=1536)) as probe,
            patch("ragtime.core.embedding_models.get_embedding_model_context_limit", AsyncMock(return_value=8192)),
            patch("socket.socket.connect", side_effect=AssertionError("network access")),
            patch.object(SearchStore, "active", AsyncMock(return_value=None)),
            patch.object(SearchStore, "begin", AsyncMock(side_effect=lambda scope, policy, **kw: SearchGeneration(scope, "new", policy))) as begin,
            patch.object(SearchStore, "stage", AsyncMock()),
            patch.object(SearchStore, "abort", AsyncMock()),
            patch.object(SearchStore, "publish", AsyncMock()) as publish,
        ):
            job = await self.service.trigger_index("tool", self.config, **action)
            await self.service._running_tasks[job.id]
        return SimpleNamespace(job=job, setup=setup, probe=probe, begin=begin, publish=publish, tx=tx)

    async def test_global_text_overrides_saved_hybrid_for_a_new_folder(self) -> None:
        run = await self._run_folder_action()
        run.probe.assert_not_awaited()
        run.setup.assert_not_awaited()
        self.assertEqual(run.job.status, FilesystemIndexStatus.COMPLETED, run.job.error_message)
        self.assertEqual(run.begin.await_args_list[0].args[1], SearchPolicy("text", "", "", 0, "pgvector"))
        run.publish.assert_awaited_once()

    async def test_global_text_leaves_a_legacy_folder_untouched(self) -> None:
        run = await self._run_folder_action(inventory=True)
        run.probe.assert_not_awaited()
        run.setup.assert_not_awaited()
        self.assertEqual(run.job.status, FilesystemIndexStatus.FAILED)
        self.assertIn("explicitly rebuild", str(run.job.error_message))
        run.begin.assert_not_awaited()
        run.publish.assert_not_awaited()
        run.tx.filesystemfilemetadata.delete_many.assert_not_awaited()
        run.tx.execute_raw.assert_not_awaited()

    async def test_explicit_hybrid_conversion_still_reaches_the_provider_under_global_text(self) -> None:
        run = await self._run_folder_action(full_reindex=True, search_mode="hybrid", adopt_search_settings=True)
        run.probe.assert_awaited_once()
        run.setup.assert_awaited_once()
        self.assertEqual(run.begin.await_args_list[0].args[1].mode, "hybrid")

    async def test_cancelled_incremental_retry_rejects_worker_source_change_before_setup(self) -> None:
        db = MagicMock()
        insert = AsyncMock()
        db.tx.return_value.__aenter__.return_value.filesystemindexjob.create = insert
        tool = SimpleNamespace(
            id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=self.config.model_dump(mode="json")
        )
        settings = AppSettings(embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dimensions=1536)
        fresh = FilesystemIndexerService()
        with (
            patch.object(filesystem_service, "get_db", AsyncMock(return_value=db)),
            patch("ragtime.search.job_intent.get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "_check_folder_owner", AsyncMock()),
            patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)),
            patch.object(filesystem_service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(SearchStore, "active", AsyncMock(return_value=None)),
            patch.object(self.service, "_process_index", AsyncMock()),
            patch.object(fresh, "_update_job", AsyncMock()),
            patch.object(fresh, "_get_embeddings", AsyncMock(side_effect=AssertionError("stale worker initialized provider"))) as setup,
            patch.object(fresh, "_mount_filesystem", side_effect=AssertionError("stale worker mounted source")) as mount,
            patch.object(fresh, "_process_index", wraps=fresh._process_index) as run,
        ):
            initial = await self.service.trigger_index("tool", self.config)
            await self.service._running_tasks[initial.id]
            stored = insert.await_args_list[0].kwargs["data"]["searchIntent"].data
            db.filesystemindexjob.find_unique = AsyncMock(return_value=SimpleNamespace(toolConfigId="tool", searchIntent=stored, status="cancelled"))
            retried = await fresh.retry_job(initial.id)
            assert retried is not None
            tool.connection_config["base_path"] = str(self.root / "different")
            await fresh._running_tasks[retried.id]
            self.assertFalse(run.await_args_list[0].args[2])
            self.assertFalse(run.await_args_list[0].kwargs["intent"].adopt_search_settings)
            self.assertEqual(retried.status, FilesystemIndexStatus.FAILED)
            mount.assert_not_called()
            setup.assert_not_awaited()

    async def test_delta_replaces_changed_and_removes_absent_without_provider(self) -> None:
        (self.root / "same.txt").write_text("same", encoding="utf-8")
        (self.root / "changed.txt").write_text("new text", encoding="utf-8")
        db = MagicMock()
        rows = [
            SimpleNamespace(
                id=name,
                filePath=name,
                fileHash=hashlib.sha256(text.encode()).hexdigest(),
                fileSize=len(text),
                mimeType="text/plain",
                chunkCount=1,
                lastIndexed=utc_now(),
            )
            for name, text in (("same.txt", "same"), ("changed.txt", "old text"), ("gone.txt", "gone"))
        ]
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=rows)
        tx = db.tx.return_value.__aenter__.return_value
        tx.filesystemfilemetadata.delete_many = AsyncMock()
        tx.execute_raw = AsyncMock()
        tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
        tx.query_raw = AsyncMock(return_value=[{"id": "run"}])
        job = FilesystemIndexJob(id="run", tool_config_id="tool", index_name="docs")
        scope = SearchScope("filesystem", "tool")
        policy = SearchPolicy("text", "", "", 0, "pgvector")
        with (
            patch("ragtime.indexer.filesystem_service.get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "lock_index_names", AsyncMock()),
            patch.object(filesystem_service, "check_index_owner", AsyncMock()),
            patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"search_mode": "hybrid", "chunking_use_tokens": False})),
            patch("ragtime.indexer.repository.IndexerRepository.get_settings", AsyncMock(return_value=AppSettings())),
            patch.object(self.service, "_get_embeddings", AsyncMock(side_effect=AssertionError("provider called"))),
            patch.object(self.service, "_update_job", AsyncMock()),
            patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
            patch.object(SearchStore, "active", AsyncMock(return_value=SearchGeneration(scope, "old", policy))),
            patch.object(SearchStore, "begin", AsyncMock(return_value=SearchGeneration(scope, "new", policy))) as begin,
            patch.object(SearchStore, "stage", AsyncMock()) as stage,
            patch.object(SearchStore, "remove", AsyncMock()) as remove,
            patch.object(SearchStore, "abort", AsyncMock()),
            patch.object(SearchStore, "publish", AsyncMock()) as publish,
        ):
            await self.service._process_index(job, self.config, full_reindex=False)
        self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        assert begin.await_args and stage.await_args and remove.await_args
        self.assertEqual(begin.await_args.args[:2], (scope, policy))
        self.assertEqual(job.skipped_files, 1)
        self.assertEqual([(r.path, r.content, r.embedding) for r in stage.await_args.args[1]], [("changed.txt", "new text", None)])
        self.assertEqual(list(remove.await_args.args[1]), ["gone.txt"])
        publish.assert_awaited_once()

    def document_fixture(self, generation: SearchGeneration) -> tuple[service.IndexerService, IndexJob, Path]:
        source = self.root / "source"
        source.mkdir()
        indexer = service.IndexerService(str(self.root / "indexes"))
        policy = generation.policy
        config = IndexConfig(
            name="docs", search_mode=cast(Literal["text", "hybrid"], policy.mode), vector_store_type=VectorStoreType(policy.backend), description="Manual"
        )
        job = IndexJob(id="job", name="docs", source_type=generation.scope.source, config=config)
        governor = MagicMock()
        governor.batch_document_limit.return_value = 8
        self.db = MagicMock()
        self.tx = self.db.tx.return_value.__aenter__.return_value
        self.tx.query_raw = AsyncMock(return_value=[{"id": "job"}])
        self.tx.indexmetadata.find_unique = AsyncMock(return_value=SimpleNamespace(id="original", sourceType=job.source_type))
        self.lock_names = self.enterContext(patch.object(service, "lock_index_names", AsyncMock()))
        self.check_owner = self.enterContext(patch.object(service, "check_index_owner", AsyncMock()))
        self.enterContext(patch.object(service, "UPLOAD_TMP_DIR", self.root / "scratch"))
        self.enterContext(patch.object(service, "resource_governor", governor))
        self.enterContext(patch.object(service, "get_db", AsyncMock(return_value=self.db)))
        self.enterContext(patch.object(service.repository, "get_settings", AsyncMock(return_value=AppSettings(chunking_use_tokens=False))))
        metadata = SimpleNamespace(
            id="original",
            sourceType=job.source_type,
            documentCount=0,
            chunkCount=0,
            displayName="Docs alias",
            configSnapshot={},
            path=str(indexer.index_base_path / "docs"),
        )
        self.metadata = self.enterContext(patch.object(service.repository, "get_index_metadata", AsyncMock(return_value=metadata)))
        self.enterContext(patch.object(service.repository, "update_job", AsyncMock()))
        self.save = self.enterContext(patch.object(service.repository, "upsert_index_metadata", AsyncMock()))
        self.model = self.enterContext(patch.object(indexer, "_get_embeddings", AsyncMock(side_effect=AssertionError("provider called"))))
        self.artifact = self.enterContext(patch.object(service, "prepare_faiss_artifact", AsyncMock(side_effect=AssertionError("artifact requested"))))
        self.active = self.enterContext(patch.object(SearchStore, "active", AsyncMock(return_value=None)))
        self.begin = self.enterContext(patch.object(SearchStore, "begin", AsyncMock(return_value=generation)))
        self.stage = self.enterContext(patch.object(SearchStore, "stage", AsyncMock()))
        self.remove = self.enterContext(patch.object(SearchStore, "remove", AsyncMock()))
        self.abort = self.enterContext(patch.object(SearchStore, "abort", AsyncMock()))
        self.publish = self.enterContext(patch.object(SearchStore, "publish", AsyncMock()))
        return indexer, job, source

    async def test_upload_text_publishes_records_not_faiss_artifacts(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "fresh", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, job, source = self.document_fixture(generation)
        (source / "manual.txt").write_text("New product guide", encoding="utf-8")
        (source / "config.txt").write_text("api_key=fixture", encoding="utf-8")
        await indexer._create_faiss_index(job, source)
        assert self.stage.await_args and self.save.await_args
        self.assertEqual([(r.path, r.content) for r in self.stage.await_args.args[1]], [("manual.txt", "New product guide")])
        self.assertEqual(self.save.await_args.kwargs["chunk_count"], 1)
        self.assertEqual(self.save.await_args.kwargs["config_snapshot"]["search_mode"], "text")
        self.assertNotIn("adopt_search_settings", self.save.await_args.kwargs["config_snapshot"])
        self.publish.assert_awaited_once()

    async def test_foreign_folder_blocks_document_before_writer_or_external_probe(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "new", SearchPolicy("hybrid", "openai", "external", 1536, "pgvector"))
        indexer, job, source = self.document_fixture(generation)
        (source / "manual.txt").write_text("Denied", encoding="utf-8")
        settings = AppSettings(embedding_provider="openai", embedding_model="external")
        with (
            patch.object(service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(service, "check_index_owner", AsyncMock(side_effect=ValueError("foreign folder")), create=True),
            patch("ragtime.indexer.vector_utils.get_external_embedding_dimension", AsyncMock(return_value=1536)) as probe,
            patch.object(service, "get_embedding_model_context_limit", AsyncMock(return_value=512)),
            self.assertRaisesRegex(ValueError, "foreign folder"),
        ):
            await indexer._create_faiss_index(job, source)
        probe.assert_not_awaited()
        self.begin.assert_not_awaited()
        self.save.assert_not_awaited()

    async def test_folder_job_and_delete_reject_same_name_document_before_mutation(self) -> None:
        db = MagicMock()
        tx = db.tx.return_value.__aenter__.return_value
        tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Folder alias"))
        tx.execute_raw = AsyncMock()
        tx.query_raw = AsyncMock(
            return_value=[
                {"kind": "owner", "name": "docs", "source": "filesystem", "owner_id": "tool"},
                {"kind": "owner", "name": "docs", "source": "upload", "owner_id": "document"},
            ]
        )
        job = FilesystemIndexJob(id="job", index_name="docs", tool_config_id="tool")
        with patch.object(filesystem_service, "get_db", AsyncMock(return_value=db)):
            with self.assertRaises(ValueError):
                await self.service._create_job(job)
            with self.assertRaises(ValueError):
                await self.service.delete_index("docs", VectorStoreType.PGVECTOR, tool_config_id="tool", tx=tx)
        tx.filesystemindexjob.create.assert_not_called()
        tx.filesystemembedding.delete_many.assert_not_called()
        tx.filesystemfilemetadata.delete_many.assert_not_called()
        self.assertTrue(all("pg_advisory_xact_lock" in call.args[0] for call in tx.execute_raw.await_args_list))

    async def test_publication_rechecks_original_identity_and_live_job_before_metadata(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "new", SearchPolicy("text", "", "", 0, "pgvector"))
        indexer, job, source = self.document_fixture(generation)
        (source / "manual.txt").write_text("Do not publish", encoding="utf-8")
        self.tx.query_raw.side_effect = [[{"id": job.id}], []]
        with self.assertRaisesRegex(ValueError, "no longer active"):
            await indexer._create_faiss_index(job, source)
        self.lock_names.assert_awaited_with(self.tx, "docs", "Docs alias")
        self.check_owner.assert_awaited_with(self.tx, "docs", "upload", owner_id="original", job_id=job.id, require_idle=True)
        self.assertEqual(self.check_owner.await_count, 2)
        self.save.assert_not_awaited()
        self.publish.assert_not_awaited()
        self.abort.assert_awaited_once()

    async def test_delete_refuses_busy_owner_before_file_or_vector_cleanup(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "new", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, _, _ = self.document_fixture(generation)
        directory = indexer.index_base_path / "docs"
        directory.mkdir(parents=True)
        self.check_owner.side_effect = ValueError("busy")
        with self.assertRaisesRegex(ValueError, "busy"):
            await indexer.delete_index("docs")
        self.assertTrue(directory.is_dir())
        self.tx.filesystemembedding.delete_many.assert_not_called()
        self.tx.execute_raw.assert_not_called()

    async def test_retry_cannot_replace_newer_generation(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "new", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, job, _ = self.document_fixture(generation)
        self.active.return_value = generation
        job.config.adopt_search_settings = True
        job.config.adoption_owner_id = "original"
        job.config.adoption_generation = "retired"
        with self.assertRaisesRegex(ValueError, "superseded"):
            await indexer._resume_job(job)
        self.begin.assert_not_awaited()
        self.save.assert_not_awaited()

    async def test_legacy_publication_uses_actual_artifact_binding_not_job_default(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "unused", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, job, source = self.document_fixture(generation)
        job.config.search_mode = None
        (source / "manual.txt").write_text("Updated", encoding="utf-8")
        settings = AppSettings(embedding_provider="ollama", embedding_model="verified", embedding_dimension=8)
        settings.embedding_config_hash = settings.get_embedding_config_hash()
        self.model.side_effect = None
        self.model.return_value = MagicMock(spec=Embeddings, provider="ollama", model="verified", endpoint="fixture")
        binding = legacy_embedding_identity(settings, self.model.return_value, 8)
        self.assertIsNotNone(binding)
        self.metadata.return_value = SimpleNamespace(
            id="original",
            chunkCount=1,
            embeddingDimension=8,
            configSnapshot={"embedding_config_hash": settings.get_embedding_config_hash(), "embedding_model": "text-embedding-3-small"},
        )
        self.artifact.side_effect = build_locally

        async def local_worker(request, operation, args):
            return operation(*args)

        with (
            patch.object(service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(service, "legacy_embedding_identity", wraps=legacy_embedding_identity) as identity,
            patch("ragtime.indexer.chunking.run_resource_task", local_worker),
            patch.object(service, "get_embedding_model_context_limit", AsyncMock(return_value=1024)),
            patch("ragtime.indexer.indexing_pipeline.embed_documents_subbatched", AsyncMock(side_effect=lambda _, texts, **kwargs: [[1.0] * 8 for _ in texts])),
        ):
            await indexer._create_faiss_index(job, source)
        snapshot = self.save.await_args_list[0].kwargs["config_snapshot"]
        self.assertEqual(snapshot.get("embedding_identity"), binding)
        self.assertEqual(snapshot["embedding_model"], "verified")
        identity.assert_called_with(settings, self.model.return_value, 8)
        self.begin.assert_not_awaited()

    async def test_legacy_global_tracking_is_not_evidence_for_an_unbound_document(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "unused", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, job, source = self.document_fixture(generation)
        job.config.search_mode = None
        settings = AppSettings(embedding_provider="ollama", embedding_model="verified", embedding_dimension=8)
        settings.embedding_config_hash = settings.get_embedding_config_hash()
        self.metadata.return_value = SimpleNamespace(id="original", chunkCount=1, embeddingDimension=8, configSnapshot={"embedding_model": "placeholder"})
        (source / "manual.txt").write_text("Denied", encoding="utf-8")
        with (
            patch.object(service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(service, "get_embedding_model_context_limit", AsyncMock(return_value=1024)) as discover,
            patch("ragtime.indexer.chunking.run_resource_task", AsyncMock(side_effect=AssertionError("unbound source reached chunking"))),
            self.assertRaises(ValueError) as error,
        ):
            await indexer._create_faiss_index(job, source)
        self.assertEqual(str(error.exception), LEGACY_RECOVERY)
        discover.assert_not_awaited()
        self.model.assert_not_awaited()
        self.begin.assert_not_awaited()

    async def test_verified_legacy_identity_rejects_different_endpoint_before_inference(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "unused", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, job, source = self.document_fixture(generation)
        job.config.search_mode = None
        settings = AppSettings(embedding_provider="ollama", embedding_model="verified")
        original = SimpleNamespace(provider="ollama", model="verified", endpoint="original")
        binding = legacy_embedding_identity(settings, original, 8)
        self.metadata.return_value = SimpleNamespace(id="original", chunkCount=1, embeddingDimension=8, configSnapshot={"embedding_identity": binding})
        self.model.side_effect = None
        self.model.return_value = MagicMock(spec=Embeddings, provider="ollama", model="verified", endpoint="changed")
        (source / "manual.txt").write_text("Denied", encoding="utf-8")

        async def local_worker(request, operation, args):
            return operation(*args)

        with (
            patch.object(service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch("ragtime.indexer.chunking.run_resource_task", local_worker),
            patch.object(service, "get_embedding_model_context_limit", AsyncMock(return_value=1024)) as discover,
            self.assertRaises(ValueError) as error,
        ):
            await indexer._create_faiss_index(job, source)
        self.assertEqual(str(error.exception), LEGACY_RECOVERY)
        self.model.assert_awaited_once()
        self.model.return_value.aembed_documents.assert_not_called()
        discover.assert_not_awaited()
        self.save.assert_not_awaited()

    async def test_git_delta_keeps_unchanged_source_and_indexes_new_commit(self) -> None:
        generation = SearchGeneration(SearchScope("git", "docs"), "fresh", SearchPolicy("text", "", "", 0, "pgvector"))
        indexer, job, source = self.document_fixture(generation)
        job.config.git_history_depth = 5
        (source / "feature.py").write_text("def promoted_item():\n    return 7\n", encoding="utf-8")
        commit = Document(page_content="Changed promotion logic", metadata={"source": "git:commit:abc12345", "type": "git_commit"})
        with (
            patch.object(service.subprocess, "check_output", return_value="HEAD"),
            patch.object(indexer, "_index_git_history", AsyncMock(return_value=[commit])),
        ):
            await indexer._create_faiss_index(job, source)
            assert self.stage.await_args
            first = self.stage.await_args.args[1][0]
            self.assertIn("promoted_item", first.identifiers)
            self.assertEqual(first.start_line, 1)
            self.active.return_value = generation
            self.db.query_raw = AsyncMock(
                return_value=[{"path": first.path, "digest": first.metadata["source_hash"], "chunks": 1}, {"path": "gone", "digest": "x", "chunks": 1}]
            )
            job.id = "second"
            self.stage.reset_mock()
            await indexer._create_faiss_index(job, source)
        assert self.begin.await_args and self.stage.await_args and self.remove.await_args
        self.assertEqual(self.begin.await_args.args[0], SearchScope("git", "docs"))
        self.assertEqual([r.path for r in self.stage.await_args.args[1]], ["git:commit:abc12345"])
        self.assertEqual(list(self.remove.await_args.args[1]), ["gone"])

    async def test_failed_metadata_publication_replays_spool_without_losing_active_records(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "fresh", SearchPolicy("text", "", "", 0, "pgvector"))
        indexer, job, source = self.document_fixture(generation)
        (source / "manual.txt").write_text("Guide", encoding="utf-8")
        self.save.side_effect = RuntimeError("commit failed")
        with self.assertRaisesRegex(RuntimeError, "commit failed"):
            await indexer._create_faiss_index(job, source)
        self.publish.assert_not_awaited()
        self.abort.assert_awaited_once_with(generation)
        self.save.side_effect = None
        with patch.object(service.TextLoader, "load", side_effect=AssertionError("reloaded")):
            await indexer._create_faiss_index(job, source)
        self.publish.assert_awaited_once()

    async def test_unavailable_builtin_pack_still_publishes_text_without_fake_vectors(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "fresh", SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss"))
        indexer, job, source = self.document_fixture(generation)
        (source / "guide.md").write_text("# Shipping\n\nPart 123", encoding="utf-8")
        with patch("ragtime.search.indexing.builtin_fingerprint", side_effect=OSError("pack missing")):
            await indexer._create_faiss_index(job, source)
        assert self.stage.await_args and self.save.await_args
        self.assertIsNone(self.stage.await_args.args[1][0].embedding)
        self.assertFalse(self.save.await_args.kwargs["config_snapshot"]["semantic_available"])
        self.model.assert_not_awaited()
        self.artifact.assert_not_awaited()
        self.publish.assert_awaited_once()

    async def test_active_external_index_rejects_changed_builtin_default_before_discovery(self) -> None:
        policy = SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "faiss", "openai:text-embedding-3-small:default")
        generation = SearchGeneration(SearchScope("upload", "docs"), "existing", policy)
        indexer, job, source = self.document_fixture(generation)
        self.active.return_value = generation
        with (
            patch("ragtime.indexer.vector_utils.get_external_embedding_dimension", AsyncMock(side_effect=AssertionError("probe"))) as probe,
            patch.object(service, "get_embedding_model_context_limit", AsyncMock(side_effect=AssertionError("discovery"))) as discovery,
            patch("ragtime.search.indexing.builtin_fingerprint", side_effect=AssertionError("pack setup")) as fingerprint,
            self.assertRaisesRegex(ValueError, "indexed embedding configuration"),
        ):
            await indexer._create_faiss_index(job, source)
        probe.assert_not_awaited()
        discovery.assert_not_awaited()
        fingerprint.assert_not_called()
        self.model.assert_not_awaited()
        self.begin.assert_not_awaited()

    async def test_builtin_pgvector_uses_writer_and_publishes_aligned_structure(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
        indexer, job, source = self.document_fixture(SearchGeneration(SearchScope("upload", "docs"), "new", policy))
        (source / "guide.md").write_text("# Shipping\n\nPart 123", encoding="utf-8")
        client = SimpleNamespace(aembed_documents=AsyncMock(side_effect=lambda texts: [[1.0] * 384 for _ in texts]))
        with (
            patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack"),
            patch("ragtime.search.indexing.get_builtin_embeddings", return_value=client),
            patch.object(SearchStore, "missing_embeddings", AsyncMock(return_value=[])),
        ):
            await indexer._create_faiss_index(job, source)
        assert self.begin.await_args and self.stage.await_args
        self.assertEqual(self.begin.await_args.args[1], policy)
        record = self.stage.await_args.args[1][0]
        self.assertEqual(record.metadata["structure"]["heading"], "Shipping")
        self.assertEqual((record.start_line, record.end_line), (1, 3))
        self.assertEqual(len(record.embedding), 384)
        self.model.assert_not_awaited()
        self.artifact.assert_not_awaited()

    async def test_faiss_delta_copies_unchanged_vectors_without_reembedding(self) -> None:
        policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss", "pack")
        generation = SearchGeneration(SearchScope("upload", "docs"), "new", policy)
        indexer, job, source = self.document_fixture(generation)
        (source / "keep.txt").write_text("Keep", encoding="utf-8")
        (source / "edit.txt").write_text("Before", encoding="utf-8")
        self.model.side_effect = None
        self.model.return_value = MagicMock()
        self.artifact.side_effect = lambda job_id, root, spool: _build_faiss_generation(root, spool, "l2", False)
        embed = AsyncMock(side_effect=lambda _, texts, **kwargs: [[1.0] * 384 for _ in texts])
        with (
            patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack"),
            patch("ragtime.indexer.indexing_pipeline.embed_documents_subbatched", embed),
        ):
            await indexer._create_faiss_index(job, source)
            assert self.stage.await_args and self.save.await_args
            self.active.return_value = generation
            self.metadata.return_value = SimpleNamespace(id="original", path=self.save.await_args.kwargs["path"], chunkCount=2, configSnapshot={})
            self.db.query_raw = AsyncMock(
                return_value=[{"path": r.path, "digest": r.metadata["source_hash"], "chunks": 1} for r in self.stage.await_args.args[1]]
            )
            job.id = "second"
            (source / "edit.txt").write_text("After", encoding="utf-8")
            embed.reset_mock()
            await indexer._create_faiss_index(job, source)
        self.assertEqual([call.args[1] for call in embed.await_args_list], [["After"]])
        self.assertEqual(self.save.await_args.kwargs["chunk_count"], 2)
        self.assertEqual([r.path for r in self.stage.await_args.args[1]], ["edit.txt"])

    async def test_document_delete_keeps_files_on_commit_failure_and_cleans_deleted_dirs(self) -> None:
        generation = SearchGeneration(SearchScope("upload", "docs"), "new", SearchPolicy("text", "", "", 0, "faiss"))
        indexer, _, _ = self.document_fixture(generation)
        directory = indexer.index_base_path / "docs"
        directory.mkdir(parents=True)
        (directory / "index.faiss").write_bytes(b"faiss")
        (directory / "index.pkl").write_bytes(b"pkl")
        self.db.tx.return_value.__aexit__ = AsyncMock(side_effect=RuntimeError("commit failed"))
        with patch.object(service.repository, "delete_index_metadata", AsyncMock(return_value=True)):
            with self.assertRaisesRegex(RuntimeError, "commit failed"):
                await indexer.delete_index("docs")
            self.assertTrue(directory.is_dir())
            self.assertTrue((directory / "index.faiss").is_file())
            self.db.tx.return_value.__aexit__ = AsyncMock(return_value=False)
            self.assertTrue(await indexer.delete_index("docs"))
        self.assertFalse(directory.exists())
        leftover = indexer.index_base_path / ".deleted-leftover"
        leftover.mkdir(parents=True)
        (leftover / "index.faiss").write_bytes(b"stale")
        (leftover / "index.pkl").write_bytes(b"stale")
        with (
            patch.object(service.repository, "list_index_metadata", AsyncMock(return_value=[])),
            patch.object(service.repository, "list_tool_configs", AsyncMock(return_value=[])),
            patch.object(service.repository, "list_jobs", AsyncMock(return_value=[])),
        ):
            self.assertEqual(await indexer.discover_orphan_indexes(), 0)
            await indexer.recover_interrupted_jobs()
        self.assertFalse(leftover.exists())

    async def test_folder_delete_waits_for_commit_before_removing_faiss_files(self) -> None:
        db = MagicMock()
        tx = db.tx.return_value.__aenter__.return_value
        tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
        tx.query_raw = AsyncMock(return_value=[])
        tx.execute_raw = AsyncMock()
        tx.filesystemembedding.delete_many = AsyncMock(return_value=0)
        tx.filesystemfilemetadata.delete_many = AsyncMock(return_value=0)
        events: list[str] = []

        async def aexit(*args: object) -> bool:
            events.append("commit")
            if commit_fails:
                raise RuntimeError("commit failed")
            return False

        db.tx.return_value.__aexit__ = AsyncMock(side_effect=aexit)
        backend = MagicMock()

        async def remove_files(name: str) -> int:
            events.append("files")
            return 1

        backend.delete_index = AsyncMock(side_effect=remove_files)
        with (
            patch.object(filesystem_service, "get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "lock_index_names", AsyncMock()),
            patch.object(filesystem_service, "check_index_owner", AsyncMock()),
            patch.object(filesystem_service, "get_faiss_backend", return_value=backend),
            patch.object(SearchStore, "delete", AsyncMock()),
        ):
            commit_fails = True
            with self.assertRaisesRegex(RuntimeError, "commit failed"):
                await self.service.delete_index("docs", VectorStoreType.FAISS, tool_config_id="tool")
            backend.delete_index.assert_not_awaited()
            events.clear()
            commit_fails = False
            self.assertEqual(await self.service.delete_index("docs", VectorStoreType.FAISS, tool_config_id="tool"), 1)
            self.assertEqual(events, ["commit", "files"])
            backend.delete_index.reset_mock()
            await self.service.delete_index("docs", VectorStoreType.FAISS, tool_config_id="tool", tx=tx, delete_files=False)
            backend.delete_index.assert_not_awaited()
            self.assertEqual(await self.service.delete_index_files("docs", VectorStoreType.FAISS), 1)
            backend.delete_index.assert_awaited_once_with("docs")

    async def test_folder_repoint_inside_publish_tx_blocks_publication(self) -> None:
        (self.root / "manual.txt").write_text("Original", encoding="utf-8")
        self.config.search_mode = "text"
        tool = SimpleNamespace(
            id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=self.config.model_dump(mode="json")
        )
        settings = AppSettings(search_mode="text")
        db = MagicMock()
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        tx = db.tx.return_value.__aenter__.return_value
        tx.filesystemindexjob.create = AsyncMock()
        tx.filesystemfilemetadata.delete_many = AsyncMock()
        tx.execute_raw = AsyncMock()
        tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
        tx.query_raw = AsyncMock(return_value=[{"id": "job"}])
        owner_calls = 0

        async def check_owner(transaction: Any, *args: object, **kwargs: object) -> None:
            nonlocal owner_calls
            owner_calls += 1
            if owner_calls == 3:
                tool.connection_config["base_path"] = str(self.root / "repointed")

        async def get_tool(tool_id: str, *, tx: Any = None) -> Any:
            return tool

        with (
            patch("ragtime.search.job_intent.get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "_check_folder_owner", AsyncMock(side_effect=check_owner)),
            patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(side_effect=get_tool)) as repo_tool,
            patch.object(filesystem_service.repository, "get_settings", AsyncMock(return_value=settings)),
            patch.object(self.service, "_update_job", AsyncMock()),
            patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
            patch.object(self.service, "_upsert_file_metadata_batch", AsyncMock()) as upsert,
            patch.object(SearchStore, "active", AsyncMock(return_value=None)),
            patch.object(SearchStore, "begin", AsyncMock(side_effect=lambda scope, policy, **kw: SearchGeneration(scope, "new", policy))),
            patch.object(SearchStore, "stage", AsyncMock()),
            patch.object(SearchStore, "abort", AsyncMock()) as abort,
            patch.object(SearchStore, "publish", AsyncMock()) as publish,
        ):
            job = await self.service.trigger_index("tool", self.config)
            await self.service._running_tasks[job.id]
        self.assertEqual(job.status, FilesystemIndexStatus.FAILED)
        self.assertIn("could not be verified", str(job.error_message))
        self.assertTrue(any(call.kwargs.get("tx") is tx for call in repo_tool.await_args_list))
        publish.assert_not_awaited()
        upsert.assert_not_awaited()
        tx.execute_raw.assert_not_awaited()
        abort.assert_awaited_once()

    async def test_folder_plain_full_reindex_under_global_text_preserves_unchanged_vectors(self) -> None:
        (self.root / "same.txt").write_text("same", encoding="utf-8")
        (self.root / "changed.txt").write_text("new text", encoding="utf-8")
        rows = [
            SimpleNamespace(
                id=name,
                filePath=name,
                fileHash=hashlib.sha256(text.encode()).hexdigest(),
                fileSize=len(text),
                mimeType="text/plain",
                chunkCount=1,
                lastIndexed=utc_now(),
            )
            for name, text in (("same.txt", "same"), ("changed.txt", "old text"), ("gone.txt", "gone"))
        ]
        scope = SearchScope("filesystem", "tool")
        cases = (
            ("builtin-pgvector", VectorStoreType.PGVECTOR, SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")),
            ("external-pgvector", VectorStoreType.PGVECTOR, SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "pgvector", "cfg")),
            ("external-faiss", VectorStoreType.FAISS, SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "faiss", "cfg")),
        )
        for label, store_type, policy in cases:
            with self.subTest(case=label):
                config = self.config.model_copy(update={"vector_store_type": store_type, "search_mode": "hybrid"})
                tool = SimpleNamespace(
                    id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=config.model_dump(mode="json")
                )
                db = MagicMock()
                db.filesystemfilemetadata.find_many = AsyncMock(return_value=rows)
                db.query_raw = AsyncMock(return_value=[{"path": row.filePath, "digest": row.fileHash} for row in rows])
                tx = db.tx.return_value.__aenter__.return_value
                tx.filesystemfilemetadata.delete_many = AsyncMock()
                tx.execute_raw = AsyncMock()
                tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
                tx.query_raw = AsyncMock(return_value=[{"id": label}])
                backend = MagicMock()
                backend._loaded_indexes = {"docs": object()}
                backend.delete_index = AsyncMock(return_value=1)
                active = SearchGeneration(scope, "old", policy)
                with (
                    patch("ragtime.indexer.filesystem_service.get_db", AsyncMock(return_value=db)),
                    patch.object(filesystem_service, "lock_index_names", AsyncMock()),
                    patch.object(filesystem_service, "check_index_owner", AsyncMock()),
                    patch.object(filesystem_service, "get_faiss_backend", return_value=backend),
                    patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)),
                    patch("ragtime.indexer.repository.IndexerRepository.get_settings", AsyncMock(return_value=AppSettings(search_mode="text"))),
                    patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"search_mode": "text", "chunking_use_tokens": False})),
                    patch.object(self.service, "_get_embeddings", AsyncMock(side_effect=AssertionError("provider called"))),
                    patch.object(self.service, "_update_job", AsyncMock()),
                    patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
                    patch.object(self.service, "_upsert_file_metadata_batch", AsyncMock()) as upsert,
                    patch.object(SearchStore, "active", AsyncMock(return_value=active)),
                    patch.object(SearchStore, "begin", AsyncMock(return_value=SearchGeneration(scope, "new", policy))) as begin,
                    patch.object(SearchStore, "stage", AsyncMock()) as stage,
                    patch.object(SearchStore, "remove", AsyncMock()) as remove,
                    patch.object(SearchStore, "abort", AsyncMock()),
                    patch.object(SearchStore, "publish", AsyncMock()) as publish,
                ):
                    job = FilesystemIndexJob(id=label, tool_config_id="tool", index_name="docs")
                    await self.service._process_index(job, config, full_reindex=True)
                self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
                assert begin.await_args is not None and stage.await_args is not None and remove.await_args is not None
                self.assertEqual(begin.await_args.args[:2], (scope, policy))
                self.assertFalse(begin.await_args.kwargs["rebuild"])
                self.assertEqual(job.skipped_files, 1)
                self.assertEqual([(r.path, r.content, r.embedding) for r in stage.await_args.args[1]], [("changed.txt", "new text", None)])
                self.assertEqual(list(remove.await_args.args[1]), ["gone.txt"])
                publish.assert_awaited_once()
                if label == "builtin-pgvector":
                    tx.filesystemfilemetadata.delete_many.assert_awaited_once_with(where={"indexName": "docs", "filePath": {"in": ["gone.txt"]}})
                    assert upsert.await_args is not None
                    self.assertEqual([row.file_path for row in upsert.await_args.args[0]], ["changed.txt"])
                elif label == "external-pgvector":
                    deletes = [call.args for call in tx.execute_raw.await_args_list if "DELETE FROM filesystem_embeddings" in call.args[0]]
                    self.assertEqual(len(deletes), 1)
                    self.assertEqual(deletes[0][1], "docs")
                    self.assertEqual(json.loads(deletes[0][2]), ["changed.txt", "gone.txt"])
                    tx.filesystemfilemetadata.delete_many.assert_awaited_once_with(where={"indexName": "docs", "filePath": {"in": ["changed.txt", "gone.txt"]}})
                else:
                    tx.filesystemfilemetadata.delete_many.assert_not_awaited()
                    backend.delete_index.assert_not_awaited()
                    self.assertNotIn("docs", backend._loaded_indexes)

    async def test_folder_explicit_text_adoption_drops_all_external_vectors_and_faiss_files(self) -> None:
        (self.root / "manual.txt").write_text("Text only", encoding="utf-8")
        scope = SearchScope("filesystem", "tool")
        for store_type in (VectorStoreType.PGVECTOR, VectorStoreType.FAISS):
            with self.subTest(store=store_type.value):
                config = self.config.model_copy(update={"vector_store_type": store_type, "search_mode": "text"})
                tool = SimpleNamespace(
                    id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=config.model_dump(mode="json")
                )
                policy = SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, store_type.value, "cfg")
                text_policy = SearchPolicy("text", "", "", 0, store_type.value)
                db = MagicMock()
                db.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
                tx = db.tx.return_value.__aenter__.return_value
                tx.filesystemfilemetadata.delete_many = AsyncMock()
                tx.execute_raw = AsyncMock()
                tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
                tx.query_raw = AsyncMock(return_value=[{"id": "adopt"}])
                backend = MagicMock()
                backend._loaded_indexes = {"docs": object()}
                backend.delete_index = AsyncMock(return_value=1)
                with (
                    patch("ragtime.indexer.filesystem_service.get_db", AsyncMock(return_value=db)),
                    patch.object(filesystem_service, "lock_index_names", AsyncMock()),
                    patch.object(filesystem_service, "check_index_owner", AsyncMock()),
                    patch.object(filesystem_service, "get_faiss_backend", return_value=backend),
                    patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)),
                    patch("ragtime.indexer.repository.IndexerRepository.get_settings", AsyncMock(return_value=AppSettings(search_mode="text"))),
                    patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"search_mode": "text", "chunking_use_tokens": False})),
                    patch.object(self.service, "_get_embeddings", AsyncMock(side_effect=AssertionError("provider called"))),
                    patch.object(self.service, "_update_job", AsyncMock()),
                    patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
                    patch.object(self.service, "_upsert_file_metadata_batch", AsyncMock()),
                    patch.object(SearchStore, "active", AsyncMock(return_value=SearchGeneration(scope, "old", policy))),
                    patch.object(SearchStore, "begin", AsyncMock(return_value=SearchGeneration(scope, "new", text_policy))) as begin,
                    patch.object(SearchStore, "stage", AsyncMock()),
                    patch.object(SearchStore, "abort", AsyncMock()),
                    patch.object(SearchStore, "publish", AsyncMock()),
                ):
                    job = FilesystemIndexJob(id="adopt", tool_config_id="tool", index_name="docs")
                    await self.service._process_index(job, config, full_reindex=True, adopt_search_settings=True)
                self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
                assert begin.await_args is not None
                self.assertTrue(begin.await_args.kwargs["rebuild"])
                self.assertEqual(begin.await_args.args[1], text_policy)
                if store_type == VectorStoreType.PGVECTOR:
                    self.assertIn(("DELETE FROM filesystem_embeddings WHERE index_name = $1", "docs"), [call.args for call in tx.execute_raw.await_args_list])
                    backend.delete_index.assert_not_awaited()
                else:
                    backend.delete_index.assert_awaited_once_with("docs")

    async def test_discover_orphan_indexes_skips_dot_unknown_and_conflicting_dirs(self) -> None:
        indexer = service.IndexerService(str(self.root / "indexes"))

        def make_dir(name: str, meta: dict[str, Any] | None) -> None:
            path = indexer.index_base_path / name
            path.mkdir(parents=True)
            (path / "index.faiss").write_bytes(b"faiss")
            (path / "index.pkl").write_bytes(b"pkl")
            if meta is not None:
                (path / ".metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        make_dir(".deleted-leftover", {"source_type": "upload"})
        make_dir("no_meta", None)
        make_dir("bad_type", {"source_type": "unknown"})
        make_dir("conflict_upload", {"source_type": "upload"})
        make_dir("valid_git", {"source_type": "git", "source": "https://example.invalid/repo.git"})

        from ragtime.search.ownership import IndexOwnershipError

        calls: list[dict[str, Any]] = []

        async def upsert(**kwargs: Any) -> None:
            calls.append(kwargs)
            if kwargs["name"] == "conflict_upload":
                raise IndexOwnershipError("conflict")

        with (
            patch.object(service.repository, "list_index_metadata", AsyncMock(return_value=[])),
            patch.object(service.repository, "list_tool_configs", AsyncMock(return_value=[])),
            patch.object(service.repository, "upsert_index_metadata", AsyncMock(side_effect=upsert)),
            patch.object(service, "count_faiss_metadata", return_value=(1, 2)),
            patch.object(service, "get_directory_size_bytes", return_value=128),
        ):
            discovered = await indexer.discover_orphan_indexes()

        self.assertEqual(discovered, 1)
        self.assertEqual({call["name"] for call in calls}, {"conflict_upload", "valid_git"})
        self.assertTrue(all(call["source_type"] in ("upload", "git") for call in calls))

    async def test_delete_unknown_index_authorizes_cleans_and_rejects_conflicts(self) -> None:
        from ragtime.search.ownership import IndexOwnershipError

        indexer = service.IndexerService(str(self.root / "indexes"))
        directory = indexer.index_base_path / "legacy"
        directory.mkdir(parents=True)
        (directory / "index.faiss").write_bytes(b"faiss")
        db = MagicMock()
        tx = db.tx.return_value.__aenter__.return_value
        tx.execute_raw = AsyncMock(return_value=0)
        tx.indexmetadata.delete = AsyncMock(return_value=SimpleNamespace(id="unk-1"))
        meta = SimpleNamespace(id="unk-1", sourceType="unknown", displayName="Old Alias")

        with (
            patch.object(service, "get_db", AsyncMock(return_value=db)),
            patch.object(service.repository, "get_index_metadata", AsyncMock(return_value=meta)),
            patch.object(service.repository, "delete_index_metadata", AsyncMock()) as repo_delete,
            patch.object(service, "lock_index_names", AsyncMock()) as lock_names,
            patch.object(service, "check_unknown_document_delete", AsyncMock()) as check_unknown,
            patch.object(service, "retire_index_grants", AsyncMock()) as retire_grants,
            patch.object(SearchStore, "delete", AsyncMock()) as delete_scope,
        ):
            db.tx.return_value.__aexit__ = AsyncMock(side_effect=RuntimeError("commit failed"))
            with self.assertRaisesRegex(RuntimeError, "commit failed"):
                await indexer.delete_index("legacy")
            self.assertTrue(directory.is_dir())

            db.tx.return_value.__aexit__ = AsyncMock(return_value=False)
            tx.execute_raw.reset_mock()
            tx.indexmetadata.delete.reset_mock()
            retire_grants.reset_mock()
            delete_scope.reset_mock()
            self.assertTrue(await indexer.delete_index("legacy"))
            self.assertFalse(directory.exists())
            lock_names.assert_awaited_with(tx, "legacy", "Old Alias")
            check_unknown.assert_awaited_with(tx, "legacy", owner_id="unk-1")
            retire_grants.assert_awaited_once_with(tx, "Old Alias", "legacy")
            tx.execute_raw.assert_awaited_once_with("DELETE FROM filesystem_embeddings WHERE index_name = $1", "legacy")
            delete_scope.assert_awaited_once_with(SearchScope("unknown", "legacy"))
            tx.indexmetadata.delete.assert_awaited_once_with(where={"name": "legacy"})
            repo_delete.assert_not_awaited()

            directory.mkdir(parents=True)
            tx.execute_raw.reset_mock()
            tx.indexmetadata.delete.reset_mock()
            retire_grants.reset_mock()
            delete_scope.reset_mock()
            check_unknown.side_effect = IndexOwnershipError("conflict")
            with self.assertRaisesRegex(IndexOwnershipError, "conflict"):
                await indexer.delete_index("legacy")
            self.assertTrue(directory.is_dir())
            tx.execute_raw.assert_not_awaited()
            tx.indexmetadata.delete.assert_not_awaited()
            retire_grants.assert_not_awaited()
            delete_scope.assert_not_awaited()

    async def test_document_adoption_to_text_or_builtin_clears_external_pgvector_rows(self) -> None:
        base_root = self.root
        cases = (
            ("text", SearchPolicy("text", "", "", 0, "pgvector")),
            ("builtin", SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")),
        )
        for label, policy in cases:
            with self.subTest(target=label):
                self.root = base_root / f"adopt-{label}"
                self.root.mkdir()
                generation = SearchGeneration(SearchScope("upload", "docs"), f"new-{label}", policy)
                indexer, job, source = self.document_fixture(generation)
                job.config.adopt_search_settings = True
                job.config.adoption_owner_id = "original"
                job.config.adoption_generation = "external"
                (source / "manual.txt").write_text("Adopted content", encoding="utf-8")
                self.active.return_value = SearchGeneration(
                    generation.scope, "external", SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "pgvector", "cfg")
                )
                self.tx.execute_raw = AsyncMock()
                client = SimpleNamespace(aembed_documents=AsyncMock(side_effect=lambda texts: [[1.0] * 384 for _ in texts]))
                with (
                    patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack"),
                    patch("ragtime.search.indexing.get_builtin_embeddings", return_value=client),
                    patch.object(SearchStore, "missing_embeddings", AsyncMock(return_value=[])),
                ):
                    await indexer._create_faiss_index(job, source)
                self.assertIn(
                    ("DELETE FROM filesystem_embeddings WHERE index_name = $1", "docs"),
                    [call.args for call in self.tx.execute_raw.await_args_list],
                )
        self.root = base_root

    async def test_folder_adoption_external_pgvector_to_builtin_clears_external_rows(self) -> None:
        (self.root / "manual.txt").write_text("Builtin only", encoding="utf-8")
        scope = SearchScope("filesystem", "tool")
        config = self.config.model_copy(update={"vector_store_type": VectorStoreType.PGVECTOR, "search_mode": "hybrid"})
        tool = SimpleNamespace(id="tool", name="Docs", enabled=True, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=config.model_dump(mode="json"))
        old_policy = SearchPolicy("hybrid", "openai", "text-embedding-3-small", 1536, "pgvector", "cfg")
        builtin_policy = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack")
        db = MagicMock()
        db.filesystemfilemetadata.find_many = AsyncMock(return_value=[])
        tx = db.tx.return_value.__aenter__.return_value
        tx.filesystemfilemetadata.delete_many = AsyncMock()
        tx.execute_raw = AsyncMock()
        tx.toolconfig.find_unique = AsyncMock(return_value=SimpleNamespace(name="Docs"))
        tx.query_raw = AsyncMock(return_value=[{"id": "adopt-builtin"}])
        client = SimpleNamespace(aembed_documents=AsyncMock(side_effect=lambda texts: [[1.0] * 384 for _ in texts]))
        with (
            patch("ragtime.indexer.filesystem_service.get_db", AsyncMock(return_value=db)),
            patch.object(filesystem_service, "lock_index_names", AsyncMock()),
            patch.object(filesystem_service, "check_index_owner", AsyncMock()),
            patch.object(filesystem_service.repository, "get_tool_config", AsyncMock(return_value=tool)),
            patch("ragtime.indexer.repository.IndexerRepository.get_settings", AsyncMock(return_value=AppSettings())),
            patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"embedding_provider": "builtin", "chunking_use_tokens": False})),
            patch("ragtime.search.indexing.builtin_fingerprint", return_value="pack"),
            patch("ragtime.search.indexing.get_builtin_embeddings", return_value=client),
            patch.object(self.service, "_get_embeddings", AsyncMock(side_effect=AssertionError("external provider called"))),
            patch.object(self.service, "_update_job", AsyncMock()),
            patch.object(self.service, "_update_tool_config_last_indexed", AsyncMock()),
            patch.object(self.service, "_upsert_file_metadata_batch", AsyncMock()),
            patch.object(SearchStore, "active", AsyncMock(return_value=SearchGeneration(scope, "old", old_policy))),
            patch.object(SearchStore, "begin", AsyncMock(return_value=SearchGeneration(scope, "new", builtin_policy))) as begin,
            patch.object(SearchStore, "stage", AsyncMock()),
            patch.object(SearchStore, "abort", AsyncMock()),
            patch.object(SearchStore, "publish", AsyncMock()),
        ):
            job = FilesystemIndexJob(id="adopt-builtin", tool_config_id="tool", index_name="docs")
            await self.service._process_index(job, config, full_reindex=True, adopt_search_settings=True)
        self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        assert begin.await_args is not None
        self.assertTrue(begin.await_args.kwargs["rebuild"])
        self.assertEqual(begin.await_args.args[1], builtin_policy)
        self.assertIn(("DELETE FROM filesystem_embeddings WHERE index_name = $1", "docs"), [call.args for call in tx.execute_raw.await_args_list])

    async def test_cleanup_orphaned_git_repos_keeps_live_git_indexes_and_cleans_aborted_clones(self) -> None:
        indexer = service.IndexerService(str(self.root / "indexes"))
        for name in ("text_git", "pgvector_git", "degraded_faiss_git", "active_clone", ".deleted-old", "aborted_clone"):
            repo = indexer.index_base_path / name / ".git_repo"
            repo.mkdir(parents=True)
            (repo / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        metadata_rows = [
            SimpleNamespace(name="text_git", sourceType="git", chunkCount=5, documentCount=1),
            SimpleNamespace(name="pgvector_git", sourceType="git", chunkCount=0, documentCount=2),
            SimpleNamespace(name="degraded_faiss_git", sourceType="git", chunkCount=0, documentCount=0),
            SimpleNamespace(name="aborted_clone", sourceType="git", chunkCount=0, documentCount=0),
        ]
        active_job = SimpleNamespace(name="active_clone", status=service.IndexStatus.PROCESSING)
        db = MagicMock()
        db.query_raw = AsyncMock(return_value=[{"index_id": "degraded_faiss_git"}])
        with (
            patch.object(service.repository, "list_jobs", AsyncMock(return_value=[active_job])),
            patch.object(service.repository, "list_index_metadata", AsyncMock(return_value=metadata_rows)),
            patch.object(service, "get_db", AsyncMock(return_value=db)),
        ):
            await indexer._cleanup_orphaned_git_repos()
        for kept in ("text_git", "pgvector_git", "degraded_faiss_git", "active_clone", ".deleted-old"):
            self.assertTrue((indexer.index_base_path / kept / ".git_repo").is_dir(), kept)
        self.assertFalse((indexer.index_base_path / "aborted_clone").exists())

    async def test_delete_unknown_index_skips_punctuation_and_reserved_display_names(self) -> None:
        indexer = service.IndexerService(str(self.root / "indexes"))
        for display_name in ("---", "workspace_code"):
            with self.subTest(display_name=display_name):
                directory = indexer.index_base_path / "legacy"
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "index.faiss").write_bytes(b"faiss")
                db = MagicMock()
                tx = db.tx.return_value.__aenter__.return_value
                tx.execute_raw = AsyncMock(return_value=0)
                tx.indexmetadata.delete = AsyncMock(return_value=SimpleNamespace(id="unk-1"))
                meta = SimpleNamespace(id="unk-1", sourceType="unknown", displayName=display_name)
                with (
                    patch.object(service, "get_db", AsyncMock(return_value=db)),
                    patch.object(service.repository, "get_index_metadata", AsyncMock(return_value=meta)),
                    patch.object(service, "check_unknown_document_delete", AsyncMock()),
                    patch.object(SearchStore, "delete", AsyncMock()),
                ):
                    self.assertTrue(await indexer.delete_index("legacy"))
                self.assertFalse(directory.exists())
                calls = [call.args for call in tx.execute_raw.await_args_list]
                self.assertEqual(
                    {args[1] for args in calls if "pg_advisory_xact_lock" in args[0]},
                    {"ragtime:index-name:legacy"},
                )
                self.assertEqual(
                    [args[1] for args in calls if "DELETE FROM workspace_index_grants" in args[0]],
                    ["legacy"],
                )
                self.assertIn(("DELETE FROM filesystem_embeddings WHERE index_name = $1", "legacy"), calls)
