"""Ownership, grant and restart boundaries for native indexes."""

import asyncio
import unittest
from collections.abc import Awaitable, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException, UploadFile

from ragtime.indexer import routes
from ragtime.indexer.models import AppSettings, IndexConfig, IndexJob, ToolConfig, ToolType
from ragtime.indexer.repository import repository
from ragtime.indexer.vector_backends import get_faiss_backend
from ragtime.search import ownership
from ragtime.search.retrieval.legacy import legacy_embedding_identity, legacy_identity
from ragtime.search.storage import SearchStore
from tests.test_faiss_import import _build_faiss_zip, _make_upload
from tests.test_index_job_config_persistence import persisted_job


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tx = mock.AsyncMock()
        self.tx.query_raw.return_value = []
        self.db = mock.Mock(tx=mock.Mock(side_effect=lambda **kwargs: nullcontext(self.tx)))
        self.db.indexjob = self.tx.indexjob
        self.tx.indexmetadata.find_unique.return_value = SimpleNamespace(
            id="owner", name="engineering-docs", displayName=None, sourceType="git", vectorStoreType="pgvector"
        )
        self.db.indexmetadata = self.tx.indexmetadata
        self.tx.filesystemembedding.find_first.return_value = None
        self.check_owner = self.enterContext(mock.patch("ragtime.search.ownership.check_index_owner"))
        self.enterContext(mock.patch.object(routes, "get_db", return_value=self.db))
        self.active = self.enterContext(mock.patch.object(SearchStore, "active", return_value=None))
        self.enterContext(mock.patch.object(repository, "_get_db", return_value=self.db))

    async def test_job_only_adoption_survives_restart_and_progress_updates(self) -> None:
        config = IndexConfig(name="engineering-docs", search_mode="text", adopt_search_settings=True)
        job = IndexJob(id="job-1", name=config.name, source_type="git", config=config)
        await repository.create_job(job)
        await repository.update_job(job)
        stored = self.tx.indexjob.create.await_args.kwargs["data"]["config"]["create"]["configSnapshot"].data
        restored = repository._prisma_job_to_model(persisted_job(SimpleNamespace(configSnapshot=stored)))
        self.assertTrue(restored.config.adopt_search_settings)
        self.assertEqual(restored.config.search_mode, "text")
        self.assertNotIn("adopt_search_settings", restored.config.model_dump(mode="json"))
        self.assertEqual(IndexConfig.model_validate(restored.config.job_snapshot()), config)

    async def test_delete_refuses_a_queued_document_before_the_first_writer(self) -> None:
        with (
            mock.patch.object(repository, "get_active_job_for_index", return_value=mock.sentinel.job),
            mock.patch.object(routes.indexer, "delete_index", return_value=False) as delete,
        ):
            with self.assertRaises(HTTPException) as error:
                await routes.delete_index("docs", mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 409)
        delete.assert_not_called()

    async def test_superseded_generation_cannot_be_converted_by_a_retry(self) -> None:
        config = IndexConfig(name="engineering-docs", search_mode="text", adopt_search_settings=True)
        job = IndexJob(id="job", name=config.name, source_type="git", config=config)
        self.active.return_value = SimpleNamespace(generation="original")
        await repository.create_job(job)
        self.assertEqual(job.config.adoption_owner_id, "owner")
        self.assertEqual(job.config.adoption_generation, "original")
        self.active.return_value = SimpleNamespace(generation="replaced")
        with self.assertRaises(ValueError):
            await repository.check_job_adoption(self.tx, job)

    async def test_legacy_import_cannot_overwrite_native_generation(self) -> None:
        upload = _make_upload("docs.zip", _build_faiss_zip("engineering-docs", description="replacement", chunks=1))
        self.active.return_value = SimpleNamespace(generation="native")
        root = Path(self.enterContext(TemporaryDirectory()))
        target = root / "engineering_docs"
        target.mkdir()
        (target / "index.faiss").write_bytes(b"original")
        self.tx.indexmetadata.find_unique.return_value = SimpleNamespace(id="doc", name=target.name, sourceType="upload", vectorStoreType="faiss")
        with (
            mock.patch.object(routes.indexer, "index_base_path", root),
            mock.patch.object(routes.rag, "unload_index") as unload,
            mock.patch.object(routes.rag, "load_faiss_index_from_metadata", return_value=False),
            mock.patch.object(repository, "upsert_index_metadata") as upsert,
            self.assertRaises(HTTPException) as error,
        ):
            await routes.import_faiss_index(upload, None, None, True, mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual((target / "index.faiss").read_bytes(), b"original")
        unload.assert_not_called()
        upsert.assert_not_called()

    async def test_legacy_import_restores_previous_files_if_metadata_commit_fails(self) -> None:
        upload = _make_upload("docs.zip", _build_faiss_zip("docs", description="replacement", chunks=1))
        root = Path(self.enterContext(TemporaryDirectory()))
        target = root / "docs"
        target.mkdir()
        (target / "index.faiss").write_bytes(b"original")
        self.tx.indexmetadata.find_unique.return_value = SimpleNamespace(id="doc", name="docs", sourceType="upload", vectorStoreType="faiss")
        with (
            mock.patch.object(routes.indexer, "index_base_path", root),
            mock.patch.object(routes.rag, "unload_index"),
            mock.patch.object(repository, "upsert_index_metadata", side_effect=RuntimeError("rollback")),
            self.assertRaisesRegex(RuntimeError, "rollback"),
        ):
            await routes.import_faiss_index(upload, None, None, True, mock.sentinel.admin)
        self.assertEqual((target / "index.faiss").read_bytes(), b"original")

    async def test_owned_external_vectors_follow_document_rename(self) -> None:
        metadata = SimpleNamespace(id="owner", name="old", displayName="Old", sourceType="git", vectorStoreType="pgvector", path="")
        self.tx.indexmetadata.find_unique.side_effect = lambda *, where: metadata if where["name"] == "old" else None
        self.active.return_value = SimpleNamespace(policy=SimpleNamespace(backend="pgvector", provider="openai"))
        with mock.patch.object(SearchStore, "rename") as rename:
            self.assertTrue(await repository.rename_index("old", "new"))
        self.assertTrue(any("UPDATE filesystem_embeddings" in call.args[0] for call in self.tx.execute_raw.await_args_list))
        rename.assert_awaited_once()

    async def test_job_admission_prelocks_display_and_physical_names(self) -> None:
        self.tx.indexmetadata.find_unique.return_value.displayName = "Another alias"
        job = IndexJob(id="job", name="docs", source_type="git", config=IndexConfig(name="docs"))
        with mock.patch.object(ownership, "lock_index_names") as lock:
            await repository.create_job(job)
        self.assertIn("Another alias", lock.await_args_list[0].args)
        self.assertIn("docs", lock.await_args_list[0].args)

    async def test_progress_cannot_reopen_a_terminal_job(self) -> None:
        job = IndexJob(id="job", name="docs", source_type="git", config=IndexConfig(name="docs"))
        await repository.update_job(job)
        self.tx.indexjob.update.assert_not_called()
        where = self.tx.indexjob.update_many.await_args.kwargs["where"]
        self.assertEqual(set(where["status"]["in"]), {"pending", "processing"})

    async def test_new_metadata_reserves_distinct_display_alias_before_mutation(self) -> None:
        self.tx.indexmetadata.find_unique.return_value = None
        with mock.patch.object(ownership, "reserve_index_name", side_effect=ownership.IndexOwnershipError("occupied")) as reserve:
            with self.assertRaises(ownership.IndexOwnershipError):
                await repository.upsert_index_metadata("docs", "", 1, 1, 0, "git", None, {}, display_name="Other Index")
        self.assertEqual(reserve.await_args_list[0].args[1], "other_index")
        self.tx.indexmetadata.upsert.assert_not_called()

    async def test_grants_retire_inside_metadata_delete_transaction(self) -> None:
        with mock.patch.object(ownership, "retire_index_grants") as retire:
            await repository.delete_index_metadata("engineering-docs", tx=self.tx)
        self.assertIs(retire.await_args_list[0].args[0], self.tx)
        self.assertIn("engineering-docs", retire.await_args_list[0].args)
        self.db.tx.assert_not_called()

    async def test_folder_create_rejects_an_occupied_alias_without_store_mutation(self) -> None:
        folder = ToolConfig(name="Display Name", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={"index_name": "physical"})
        self.db.toolconfig = self.tx.toolconfig
        with (
            mock.patch.object(ownership, "reserve_index_name", side_effect=ownership.IndexOwnershipError("occupied")),
            mock.patch.object(repository, "_prisma_tool_config_to_model", return_value=folder),
            self.assertRaises(ownership.IndexOwnershipError),
        ):
            await repository.create_tool_config(folder)
        self.tx.toolconfig.create.assert_not_called()

    async def test_folder_delete_stops_before_cleanup_when_owner_changed(self) -> None:
        folder = ToolConfig(id="folder", name="Display", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={"index_name": "physical"})
        self.check_owner.side_effect = ownership.IndexOwnershipError("owner changed")
        with (
            mock.patch.object(repository, "get_tool_config", return_value=folder),
            mock.patch.object(repository, "delete_tool_config", return_value=True) as delete,
            mock.patch.object(routes.filesystem_indexer, "delete_index") as cleanup,
            mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes.rag, "initialize"),
            self.assertRaises(HTTPException) as error,
        ):
            await routes.delete_tool_config("folder", mock.sentinel.request, None, None, mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 409)
        delete.assert_not_called()
        cleanup.assert_not_called()

    async def test_folder_delete_defers_file_removal_and_skips_it_on_tx_failure(self) -> None:
        folder = ToolConfig(
            id="folder",
            name="Display",
            tool_type=ToolType.FILESYSTEM_INDEXER,
            connection_config={"index_name": "physical", "vector_store_type": "faiss"},
        )

        @asynccontextmanager
        async def normal_write(_tool: ToolConfig):
            yield self.tx

        @asynccontextmanager
        async def failing_commit(_tool: ToolConfig):
            yield self.tx
            raise RuntimeError("commit failed")

        with self.subTest(case="tx_409_drift"):
            with (
                mock.patch.object(repository, "get_tool_config", return_value=folder),
                mock.patch.object(repository, "filesystem_write", side_effect=normal_write),
                mock.patch.object(repository, "delete_tool_config", return_value=False),
                mock.patch.object(routes.filesystem_indexer, "delete_index", new=mock.AsyncMock(return_value=1)) as delete_index,
                mock.patch.object(routes.filesystem_indexer, "delete_index_files", new=mock.AsyncMock(return_value=1)) as delete_files,
                mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
                mock.patch.object(routes, "invalidate_settings_cache"),
                mock.patch.object(routes, "notify_tools_changed"),
                mock.patch.object(routes.rag, "initialize"),
                self.assertRaises(HTTPException) as error,
            ):
                await routes.delete_tool_config("folder", mock.sentinel.request, None, None, mock.sentinel.admin)
            self.assertEqual(error.exception.status_code, 409)
            delete_index.assert_awaited_once_with(
                "physical",
                vector_store_type=routes.VectorStoreType.FAISS,
                tool_config_id="folder",
                tx=self.tx,
                delete_files=False,
            )
            delete_files.assert_not_awaited()

        with self.subTest(case="tx_commit_error"):
            with (
                mock.patch.object(repository, "get_tool_config", return_value=folder),
                mock.patch.object(repository, "filesystem_write", side_effect=failing_commit),
                mock.patch.object(repository, "delete_tool_config", return_value=True),
                mock.patch.object(routes.filesystem_indexer, "delete_index", new=mock.AsyncMock(return_value=1)) as delete_index,
                mock.patch.object(routes.filesystem_indexer, "delete_index_files", new=mock.AsyncMock(return_value=1)) as delete_files,
                mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
                mock.patch.object(routes, "invalidate_settings_cache"),
                mock.patch.object(routes, "notify_tools_changed"),
                mock.patch.object(routes.rag, "initialize"),
                self.assertRaisesRegex(RuntimeError, "commit failed"),
            ):
                await routes.delete_tool_config("folder", mock.sentinel.request, None, None, mock.sentinel.admin)
            delete_index.assert_awaited_once_with(
                "physical",
                vector_store_type=routes.VectorStoreType.FAISS,
                tool_config_id="folder",
                tx=self.tx,
                delete_files=False,
            )
            delete_files.assert_not_awaited()

    async def test_folder_delete_removes_files_post_commit_inside_reservation_and_tolerates_oserror(self) -> None:
        folder = ToolConfig(
            id="folder",
            name="Display",
            tool_type=ToolType.FILESYSTEM_INDEXER,
            connection_config={"index_name": "physical", "vector_store_type": "faiss"},
        )
        events: list[str] = []
        real_reserve = routes._reserve_faiss_folders

        @contextmanager
        def track_reserve(*names: str | None):
            events.append("reserve_enter")
            with real_reserve(*names):
                yield
            events.append("reserve_exit")

        @asynccontextmanager
        async def track_write(_tool: ToolConfig):
            events.append("tx_enter")
            yield self.tx
            events.append("tx_commit")

        async def record_delete_index(*_args: object, **_kwargs: object) -> int:
            events.append("delete_index")
            return 1

        async def record_delete_tool(*_args: object, **_kwargs: object) -> bool:
            events.append("delete_tool")
            return True

        async def record_delete_files(*_args: object, **_kwargs: object) -> int:
            events.append("delete_index_files")
            return 1

        with (
            mock.patch.object(routes, "_reserve_faiss_folders", side_effect=track_reserve),
            mock.patch.object(repository, "get_tool_config", return_value=folder),
            mock.patch.object(repository, "filesystem_write", side_effect=track_write),
            mock.patch.object(repository, "delete_tool_config", side_effect=record_delete_tool),
            mock.patch.object(routes.filesystem_indexer, "delete_index", side_effect=record_delete_index) as delete_index,
            mock.patch.object(routes.filesystem_indexer, "delete_index_files", side_effect=record_delete_files) as delete_files,
            mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes.rag, "initialize"),
        ):
            response = await routes.delete_tool_config("folder", mock.sentinel.request, None, None, mock.sentinel.admin)

        self.assertEqual(response, {"message": "Tool configuration deleted"})
        self.assertEqual(
            events,
            ["reserve_enter", "tx_enter", "delete_index", "delete_tool", "tx_commit", "delete_index_files", "reserve_exit"],
        )
        delete_index.assert_awaited_once_with(
            "physical",
            vector_store_type=routes.VectorStoreType.FAISS,
            tool_config_id="folder",
            tx=self.tx,
            delete_files=False,
        )
        delete_files.assert_awaited_once_with("physical", vector_store_type=routes.VectorStoreType.FAISS)

        with (
            mock.patch.object(repository, "get_tool_config", return_value=folder),
            mock.patch.object(repository, "filesystem_write", side_effect=track_write),
            mock.patch.object(repository, "delete_tool_config", return_value=True),
            mock.patch.object(routes.filesystem_indexer, "delete_index", new=mock.AsyncMock(return_value=1)),
            mock.patch.object(routes.filesystem_indexer, "delete_index_files", new=mock.AsyncMock(side_effect=OSError("disk busy"))),
            mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes.rag, "initialize"),
            mock.patch.object(routes.logger, "warning") as warn,
        ):
            response_after_oserror = await routes.delete_tool_config("folder", mock.sentinel.request, None, None, mock.sentinel.admin)

        self.assertEqual(response_after_oserror, {"message": "Tool configuration deleted"})
        warn.assert_called_once()

    async def test_folder_rename_rejects_occupied_physical_destination_before_updates(self) -> None:
        folder = ToolConfig(id="folder", name="Old", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={"index_name": "old"})
        self.tx.toolconfig.find_unique.return_value = SimpleNamespace(name="Old", connectionConfig=folder.connection_config)
        request = routes.UpdateToolConfigRequest(name="New Name", connection_config={"index_name": "New Name"})
        with (
            mock.patch.object(repository, "get_tool_config", return_value=folder),
            mock.patch.object(ownership, "reserve_index_name", side_effect=ownership.IndexOwnershipError("occupied")),
            mock.patch.object(repository, "rename_tool_config", return_value=(folder, {})) as rename,
            mock.patch.object(repository, "update_tool_config", return_value=folder) as update,
            mock.patch.object(routes.rag, "initialize"),
            mock.patch.object(routes, "notify_tools_changed"),
            self.assertRaises(HTTPException) as error,
        ):
            await routes.update_tool_config("folder", request, mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 409)
        rename.assert_not_called()
        update.assert_not_called()

    async def test_cancelled_folder_rename_moves_its_files_back(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(mock.patch("ragtime.indexer.vector_backends.FAISS_INDEX_BASE_PATH", root))
        (root / "old").mkdir()
        (root / "old" / "index.faiss").write_bytes(b"original")
        folder = ToolConfig(id="folder", name="Old", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={"index_name": "old"})
        self.tx.toolconfig.find_unique.return_value = SimpleNamespace(name="Old", connectionConfig=folder.connection_config)
        backend = get_faiss_backend()
        move = backend.rename_index

        async def cancelled_after_move(old_name: str, new_name: str) -> bool:
            await move(old_name, new_name)
            if new_name == "new":
                raise asyncio.CancelledError
            return True

        with (
            mock.patch.object(repository, "update_tool_config", return_value=folder),
            mock.patch.object(backend, "rename_index", side_effect=cancelled_after_move),
            self.assertRaises(asyncio.CancelledError),
        ):
            await repository.save_filesystem_tool(folder, {"name": "New"})
        self.assertEqual((root / "old" / "index.faiss").read_bytes(), b"original")
        self.assertFalse((root / "new").exists())

    async def test_retry_routes_map_intent_errors_to_conflict_and_keep_status_gates(self) -> None:
        tool = ToolConfig(id="source", name="Source", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={"index_name": "source", "base_path": "/"})
        for route, service, lookup in (
            (routes.retry_filesystem_index_job, routes.filesystem_indexer, "get_job"),
            (routes.retry_schema_index_job, routes.schema_indexer, "get_job_status"),
            (routes.retry_pdm_index_job, routes.pdm_indexer, "get_job_status"),
        ):
            for outcome, status in ((routes.JobIntentError(), 409), ([None], 400)):
                with (
                    self.subTest(route=route.__name__, status=status),
                    mock.patch.object(repository, "get_tool_config", return_value=tool),
                    mock.patch.object(repository, "get_settings", return_value=routes.AppSettings()),
                    mock.patch.object(service, lookup, return_value=SimpleNamespace(tool_config_id="source", status="failed")),
                    mock.patch.object(service, "retry_job", side_effect=outcome),
                    self.assertRaises(HTTPException) as error,
                ):
                    await route("source", "job", mock.sentinel.admin)
                self.assertEqual(error.exception.status_code, status)

    async def test_filesystem_retry_refuses_a_different_tools_job_before_settings(self) -> None:
        tool = ToolConfig(id="source", name="Source", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config={"index_name": "source", "base_path": "/"})
        with (
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(repository, "get_settings", return_value=routes.AppSettings()) as settings,
            mock.patch.object(routes.filesystem_indexer, "get_job", return_value=SimpleNamespace(tool_config_id="different")),
            mock.patch.object(routes.filesystem_indexer, "retry_job", return_value=None) as retry,
            self.assertRaises(HTTPException) as error,
        ):
            await routes.retry_filesystem_index_job("source", "job", mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 404)
        settings.assert_not_called()
        retry.assert_not_called()

    async def test_git_config_edit_preserves_legacy_identity_semantic_availability_and_ocr_provenance(self) -> None:
        settings = AppSettings(
            search_mode="hybrid",
            embedding_provider="openai",
            embedding_model="text-embedding-3-small",
            embedding_dimensions=1536,
        )
        embeddings = SimpleNamespace(
            provider="openai",
            model="text-embedding-3-small",
            endpoint="https://api.openai.com/v1",
        )
        binding = legacy_embedding_identity(settings, embeddings, 1536)
        self.assertIsNotNone(binding)
        snapshot = {
            "file_patterns": ["**/*"],
            "chunk_size": 1000,
            "vector_store_type": "faiss",
            "embedding_model": "text-embedding-3-small",
            "embedding_identity": binding,
            "semantic_available": False,
            "ocr_target": {"provider": "openai", "model": "gpt-4o"},
            "ocr_ingestion_version": 1,
            "ocr_pipeline_fingerprint": "fp-1",
        }
        self.tx.indexmetadata.find_unique.return_value = SimpleNamespace(
            id="owner",
            name="engineering-docs",
            displayName="Engineering Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot=snapshot,
            documentCount=5,
            chunkCount=20,
            webhookId=None,
            webhookSecret=None,
        )
        private_keys = (
            "embedding_identity",
            "embedding_model",
            "embedding_config_hash",
            "embedding_provider",
            "semantic_available",
            "ocr_target",
            "ocr_ingestion_version",
            "ocr_pipeline_fingerprint",
        )
        with mock.patch.object(ownership, "lock_index_names", wraps=ownership.lock_index_names) as lock:
            response = await routes.update_index_config(
                "engineering-docs",
                routes.UpdateIndexConfigRequest(file_patterns=["**/*.py"]),
                mock.sentinel.admin,
            )
        lock.assert_awaited_once()
        assert lock.await_args is not None
        self.assertIn("engineering-docs", lock.await_args.args)
        self.assertIn("Engineering Docs", lock.await_args.args)
        saved = self.tx.indexmetadata.update.await_args.kwargs["data"]["configSnapshot"].data
        self.assertEqual(saved["file_patterns"], ["**/*.py"])
        self.assertEqual(saved["chunk_size"], 1000)
        self.assertEqual(saved["vector_store_type"], "faiss")
        self.assertEqual(saved["embedding_identity"], binding)
        self.assertEqual(saved["embedding_model"], "text-embedding-3-small")
        self.assertIs(saved["semantic_available"], False)
        self.assertEqual(saved["ocr_target"], snapshot["ocr_target"])
        self.assertEqual(saved["ocr_ingestion_version"], 1)
        self.assertEqual(saved["ocr_pipeline_fingerprint"], "fp-1")
        expected_identity = legacy_identity(settings, snapshot=snapshot, dimension=1536)
        self.assertIsNotNone(expected_identity)
        self.assertEqual(legacy_identity(settings, snapshot=saved, dimension=1536), expected_identity)
        self.assertEqual(response["config_snapshot"]["file_patterns"], ["**/*.py"])
        self.assertEqual(response["config_snapshot"]["chunk_size"], 1000)
        self.assertEqual(response["config_snapshot"]["vector_store_type"], "faiss")
        for key in private_keys:
            self.assertNotIn(key, response["config_snapshot"])

        hash_snapshot = {
            "file_patterns": ["**/*"],
            "vector_store_type": "faiss",
            "embedding_provider": "openai",
            "embedding_config_hash": settings.get_embedding_config_hash(),
            "embedding_model": "text-embedding-3-small",
        }
        self.tx.indexmetadata.find_unique.return_value = SimpleNamespace(
            id="owner",
            name="engineering-docs",
            displayName="Engineering Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot=hash_snapshot,
            documentCount=5,
            chunkCount=20,
            webhookId=None,
            webhookSecret=None,
        )
        hash_response = await routes.update_index_config(
            "engineering-docs",
            routes.UpdateIndexConfigRequest(file_patterns=["**/*.md"]),
            mock.sentinel.admin,
        )
        saved_hash = self.tx.indexmetadata.update.await_args.kwargs["data"]["configSnapshot"].data
        self.assertEqual(saved_hash["file_patterns"], ["**/*.md"])
        self.assertEqual(saved_hash["embedding_provider"], "openai")
        self.assertEqual(saved_hash["embedding_config_hash"], settings.get_embedding_config_hash())
        self.assertEqual(saved_hash["embedding_model"], "text-embedding-3-small")
        self.assertIsNotNone(legacy_identity(settings, snapshot=saved_hash, dimension=1536))
        self.assertNotIn("embedding_config_hash", hash_response["config_snapshot"])
        self.assertNotIn("embedding_provider", hash_response["config_snapshot"])

    async def test_git_config_edit_never_accepts_client_supplied_identity_or_provenance(self) -> None:
        self.tx.indexmetadata.find_unique.return_value = SimpleNamespace(
            id="owner",
            name="engineering-docs",
            displayName="Engineering Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot={"file_patterns": ["**/*"], "semantic_available": False},
            documentCount=5,
            chunkCount=20,
            webhookId=None,
            webhookSecret=None,
        )
        spoofed_keys = (
            "embedding_identity",
            "embedding_model",
            "embedding_config_hash",
            "embedding_provider",
            "search_mode",
            "vector_store_type",
            "ocr_target",
            "ocr_ingestion_version",
            "ocr_pipeline_fingerprint",
        )
        request = routes.UpdateIndexConfigRequest.model_validate(
            {
                "file_patterns": ["**/*.md"],
                "embedding_identity": {"provider": "evil"},
                "embedding_model": "evil-model",
                "embedding_config_hash": "evil:hash",
                "embedding_provider": "openai",
                "semantic_available": True,
                "search_mode": "hybrid",
                "vector_store_type": "pgvector",
                "ocr_target": {"provider": "evil"},
                "ocr_ingestion_version": 99,
                "ocr_pipeline_fingerprint": "evil-fp",
            }
        )
        await routes.update_index_config("engineering-docs", request, mock.sentinel.admin)
        saved = self.tx.indexmetadata.update.await_args.kwargs["data"]["configSnapshot"].data
        self.assertEqual(saved["file_patterns"], ["**/*.md"])
        self.assertIs(saved["semantic_available"], False)
        for key in spoofed_keys:
            self.assertNotIn(key, saved)

        await repository.update_index_config(
            "engineering-docs",
            config_snapshot={
                "file_patterns": ["**/*.rs"],
                "embedding_identity": {"provider": "evil"},
                "semantic_available": True,
                "search_mode": "hybrid",
                "ocr_pipeline_fingerprint": "evil-fp",
            },
        )
        saved_direct = self.tx.indexmetadata.update.await_args.kwargs["data"]["configSnapshot"].data
        self.assertEqual(saved_direct["file_patterns"], ["**/*.rs"])
        self.assertIs(saved_direct["semantic_available"], False)
        for key in ("embedding_identity", "search_mode", "ocr_pipeline_fingerprint"):
            self.assertNotIn(key, saved_direct)

    async def test_git_config_edit_preserves_concurrently_published_identity_under_name_lock(self) -> None:
        stale_meta = SimpleNamespace(
            id="owner",
            name="engineering-docs",
            displayName="Engineering Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot={
                "file_patterns": ["**/*"],
                "embedding_identity": {"model_key": "old"},
                "semantic_available": False,
                "ocr_pipeline_fingerprint": "old-fp",
            },
            documentCount=5,
            chunkCount=20,
            webhookId=None,
            webhookSecret=None,
        )
        published_meta = SimpleNamespace(
            id="owner",
            name="engineering-docs",
            displayName="Engineering Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot={
                "file_patterns": ["**/*"],
                "search_mode": "hybrid",
                "vector_store_type": "pgvector",
                "embedding_identity": {"model_key": "new"},
                "semantic_available": True,
                "ocr_target": {"provider": "openai"},
                "ocr_ingestion_version": 2,
                "ocr_pipeline_fingerprint": "new-fp",
            },
            documentCount=5,
            chunkCount=20,
            webhookId=None,
            webhookSecret=None,
        )
        self.tx.indexmetadata.find_unique.side_effect = [stale_meta, stale_meta, published_meta]
        await routes.update_index_config(
            "engineering-docs",
            routes.UpdateIndexConfigRequest(file_patterns=["**/*.py"]),
            mock.sentinel.admin,
        )
        saved = self.tx.indexmetadata.update.await_args.kwargs["data"]["configSnapshot"].data
        self.assertEqual(saved["file_patterns"], ["**/*.py"])
        self.assertEqual(saved["search_mode"], "hybrid")
        self.assertEqual(saved["vector_store_type"], "pgvector")
        self.assertEqual(saved["embedding_identity"], {"model_key": "new"})
        self.assertIs(saved["semantic_available"], True)
        self.assertEqual(saved["ocr_target"], {"provider": "openai"})
        self.assertEqual(saved["ocr_ingestion_version"], 2)
        self.assertEqual(saved["ocr_pipeline_fingerprint"], "new-fp")

    async def test_git_config_edit_returns_409_when_document_changes_before_lock(self) -> None:
        before = SimpleNamespace(
            id="owner-1",
            name="engineering-docs",
            displayName="Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot={"file_patterns": ["**/*"]},
            documentCount=1,
            chunkCount=1,
            webhookId=None,
            webhookSecret=None,
        )
        after = SimpleNamespace(
            id="owner-2",
            name="engineering-docs",
            displayName="Docs",
            sourceType="git",
            source="https://example.invalid/repo.git",
            gitBranch="main",
            configSnapshot={"file_patterns": ["**/*"]},
            documentCount=1,
            chunkCount=1,
            webhookId=None,
            webhookSecret=None,
        )
        self.tx.indexmetadata.find_unique.side_effect = [before, before, after]
        with self.assertRaises(HTTPException) as error:
            await routes.update_index_config(
                "engineering-docs",
                routes.UpdateIndexConfigRequest(file_patterns=["**/*.py"]),
                mock.sentinel.admin,
            )
        self.assertEqual(error.exception.status_code, 409)
        self.tx.indexmetadata.update.assert_not_called()


class FolderToolConflictTests(unittest.IsolatedAsyncioTestCase):
    """Drive the real ownership checks: only the claim rows are synthetic."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.document: SimpleNamespace | None = None
        self.tx = mock.AsyncMock()
        self.tx.query_raw.side_effect = self.claims
        self.tx.indexmetadata.find_unique.side_effect = lambda *, where: self.document if self.document and where["name"] == self.document.name else None
        self.tx.indexjob.find_first.return_value = None
        self.tx.filesystemembedding.find_first.return_value = None
        self.tx.tx = mock.Mock(side_effect=lambda **kwargs: nullcontext(self.tx))
        self.enterContext(mock.patch.object(repository, "_get_db", return_value=self.tx))
        self.enterContext(mock.patch.object(routes, "get_db", return_value=self.tx))
        self.enterContext(mock.patch.object(routes.indexer, "index_base_path", self.root))

    def claims(self, _sql: str, key: str, *_args: object) -> list[dict[str, str | None]]:
        if key == "folder":
            return [{"kind": "owner", "source": "filesystem", "owner_id": "tool", "name": "folder", "job_id": None}]
        if self.document and key == self.document.name:
            return [{"kind": "owner", "source": "git", "owner_id": self.document.id, "name": key, "job_id": None}]
        return []

    async def assert_conflict(self, call: Awaitable[object]) -> None:
        with self.assertRaises(HTTPException) as error:
            await call
        self.assertEqual(error.exception.status_code, 409)
        self.tx.indexjob.create.assert_not_called()
        for write in ("upsert", "update", "delete"):
            getattr(self.tx.indexmetadata, write).assert_not_called()
        self.tx.filesystemembedding.delete_many.assert_not_called()
        self.assertFalse((self.root / "folder").exists())

    async def test_upload(self) -> None:
        await self.assert_conflict(
            routes.upload_and_index(
                file=UploadFile(BytesIO(b"fixture"), filename="folder.zip"),
                name="folder",
                description="",
                file_patterns="",
                exclude_patterns="",
                chunk_size=1000,
                chunk_overlap=200,
                ocr_mode="disabled",
                ocr_provider=None,
                ocr_vision_model=None,
                vector_store_type="faiss",
                _user=mock.sentinel.admin,
                _=None,
            )
        )

    async def test_git(self) -> None:
        request = routes.CreateIndexRequest(name="folder", git_url="https://example.invalid/repo")
        await self.assert_conflict(routes.index_from_git(request, mock.sentinel.admin, None))

    async def test_rename(self) -> None:
        self.document = SimpleNamespace(id="doc", name="docs", displayName="Docs", sourceType="git", path="")
        (self.root / "docs").mkdir()
        await self.assert_conflict(routes.rename_index("docs", routes.RenameIndexRequest(new_name="Folder"), mock.sentinel.admin))
        self.assertTrue((self.root / "docs").is_dir())

    async def test_import(self) -> None:
        upload = _make_upload("folder.zip", _build_faiss_zip("folder", description="", chunks=1))
        for overwrite in (False, True):
            with self.subTest(overwrite=overwrite):
                upload.file.seek(0)
                await self.assert_conflict(routes.import_faiss_index(upload, None, None, overwrite, mock.sentinel.admin))

    async def test_delete(self) -> None:
        await self.assert_conflict(routes.delete_index("folder", mock.sentinel.admin))


class Ns06OwnershipLifecycleTests(unittest.IsolatedAsyncioTestCase):
    """Drive real ownership checks for unknown deletes and Schema/PDM tool lifecycles."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tx = mock.AsyncMock()
        self.tx.query_raw.return_value = []
        self.tx.execute_raw.return_value = 1
        self.db = mock.Mock(tx=mock.Mock(side_effect=lambda **kwargs: nullcontext(self.tx)))
        self.db.query_raw = self.tx.query_raw
        for attr in ("indexmetadata", "indexjob", "toolconfig", "schemaindexjob", "pdmindexjob", "filesystemembedding"):
            setattr(self.db, attr, getattr(self.tx, attr))
        self.enterContext(mock.patch.object(repository, "_get_db", return_value=self.db))
        self.enterContext(mock.patch.object(routes, "get_db", return_value=self.db))
        self.enterContext(mock.patch("ragtime.indexer.service.get_db", new=mock.AsyncMock(return_value=self.db)))
        self.enterContext(mock.patch.object(routes.indexer, "index_base_path", self.root))

    async def test_unknown_document_delete_succeeds_retires_grants_clears_vectors_and_removes_dir(self) -> None:
        meta = SimpleNamespace(id="legacy-1", name="legacy_orphan", displayName="Legacy Orphan", sourceType="unknown")
        index_dir = self.root / "legacy_orphan"
        index_dir.mkdir()
        (index_dir / "index.faiss").write_bytes(b"old")
        self.tx.indexmetadata.find_unique.return_value = meta
        self.tx.query_raw.return_value = [
            {"kind": "owner", "source": "unknown", "owner_id": "legacy-1", "name": "legacy_orphan", "job_id": None},
            {"kind": "vector", "source": "filesystem", "owner_id": None, "name": "legacy_orphan", "job_id": None},
        ]
        with (
            mock.patch.object(routes.repository, "get_active_job_for_index", return_value=None),
            mock.patch.object(routes.rag, "unload_index"),
            mock.patch.object(routes.rag, "rebuild_agent", new=mock.AsyncMock()),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch("ragtime.indexer.service.lock_index_names", wraps=ownership.lock_index_names) as lock,
        ):
            response = await routes.delete_index("legacy_orphan", mock.sentinel.admin)

        self.assertEqual(response, {"message": "Index 'legacy_orphan' deleted successfully"})
        first_lock_args = lock.await_args_list[0].args
        self.assertIn("legacy_orphan", first_lock_args)
        self.assertIn("Legacy Orphan", first_lock_args)
        executed = [(call.args[0], call.args[1:]) for call in self.tx.execute_raw.await_args_list]
        self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", ("legacy_orphan",)), executed)
        self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", ("Legacy Orphan",)), executed)
        self.assertIn(("DELETE FROM filesystem_embeddings WHERE index_name = $1", ("legacy_orphan",)), executed)
        self.tx.indexmetadata.delete.assert_awaited_once_with(where={"name": "legacy_orphan"})
        self.assertFalse(index_dir.exists())

    async def test_unknown_document_delete_returns_409_on_conflict_and_404_when_absent(self) -> None:
        meta = SimpleNamespace(id="legacy-1", name="legacy_orphan", displayName="Legacy Orphan", sourceType="unknown")
        index_dir = self.root / "legacy_orphan"
        index_dir.mkdir()
        owner_row = {"kind": "owner", "source": "unknown", "owner_id": "legacy-1", "name": "legacy_orphan", "job_id": None}
        for label, extra_row in (
            ("conflict_inventory", {"kind": "inventory", "source": "filesystem", "owner_id": None, "name": "legacy_orphan", "job_id": None}),
            ("conflict_active_job", {"kind": "job", "source": "git", "owner_id": None, "name": "legacy_orphan", "job_id": "job-1"}),
        ):
            with self.subTest(case=label):
                self.tx.indexmetadata.delete.reset_mock()
                self.tx.indexmetadata.find_unique.return_value = meta
                self.tx.query_raw.return_value = [owner_row, extra_row]
                with (
                    mock.patch.object(routes.repository, "get_active_job_for_index", return_value=None),
                    mock.patch.object(routes.rag, "unload_index"),
                    mock.patch.object(routes.rag, "rebuild_agent", new=mock.AsyncMock()),
                    mock.patch.object(routes, "invalidate_settings_cache"),
                    mock.patch.object(routes, "notify_tools_changed"),
                    self.assertRaises(HTTPException) as error,
                ):
                    await routes.delete_index("legacy_orphan", mock.sentinel.admin)
                self.assertEqual(error.exception.status_code, 409)
                self.tx.indexmetadata.delete.assert_not_called()
                self.assertTrue(index_dir.is_dir())

        with self.subTest(case="absent"):
            self.tx.indexmetadata.find_unique.return_value = None
            self.tx.query_raw.return_value = []
            with (
                mock.patch.object(routes.repository, "get_active_job_for_index", return_value=None),
                self.assertRaises(HTTPException) as error,
            ):
                await routes.delete_index("missing", mock.sentinel.admin)
            self.assertEqual(error.exception.status_code, 404)

    async def test_repository_delete_index_metadata_handles_unknown_source_type_and_rejects_conflicts(self) -> None:
        meta = SimpleNamespace(id="legacy-1", name="legacy_orphan", displayName="Legacy Orphan", sourceType="unknown")
        owner_row = {"kind": "owner", "source": "unknown", "owner_id": "legacy-1", "name": "legacy_orphan", "job_id": None}

        with self.subTest(case="unknown_ok"):
            self.tx.execute_raw.reset_mock()
            self.tx.indexmetadata.delete.reset_mock()
            self.tx.indexmetadata.find_unique.return_value = meta
            self.tx.query_raw.return_value = [
                owner_row,
                {"kind": "vector", "source": "filesystem", "owner_id": None, "name": "legacy_orphan", "job_id": None},
            ]
            with mock.patch.object(ownership, "lock_index_names", wraps=ownership.lock_index_names) as lock:
                self.assertTrue(await repository.delete_index_metadata("legacy_orphan"))
            first_lock_args = lock.await_args_list[0].args
            self.assertIn("legacy_orphan", first_lock_args)
            self.assertIn("Legacy Orphan", first_lock_args)
            executed = [(str(call.args[0]), call.args[1:]) for call in self.tx.execute_raw.await_args_list]
            self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", ("legacy_orphan",)), executed)
            self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", ("Legacy Orphan",)), executed)
            self.assertIn(("DELETE FROM filesystem_embeddings WHERE index_name = $1", ("legacy_orphan",)), executed)
            self.tx.indexmetadata.delete.assert_awaited_once_with(where={"name": "legacy_orphan"})

        for label, extra_row in (
            ("conflict_inventory", {"kind": "inventory", "source": "filesystem", "owner_id": None, "name": "legacy_orphan", "job_id": None}),
            ("conflict_active_job", {"kind": "job", "source": "git", "owner_id": None, "name": "legacy_orphan", "job_id": "job-1"}),
        ):
            with self.subTest(case=label):
                self.tx.indexmetadata.delete.reset_mock()
                self.tx.indexmetadata.find_unique.return_value = meta
                self.tx.query_raw.return_value = [owner_row, extra_row]
                with self.assertRaises(ownership.IndexOwnershipError):
                    await repository.delete_index_metadata("legacy_orphan")
                self.tx.indexmetadata.delete.assert_not_called()

    async def test_schema_and_pdm_create_reserves_derived_name_retires_stale_grants_and_maps_conflict_to_409(self) -> None:
        cases = (
            (ToolType.POSTGRES, "Sales DB", "schema_sales_db", "schema"),
            (ToolType.SOLIDWORKS_PDM, "Main Vault", "pdm_main_vault", "pdm"),
        )
        for tool_type, name, derived_name, source in cases:
            with self.subTest(case=f"{source}_create_ok"):
                self.db.tx.reset_mock()
                self.tx.execute_raw.reset_mock()
                self.tx.toolconfig.create.reset_mock()
                self.tx.query_raw.return_value = []
                tool = ToolConfig(name=name, tool_type=tool_type, connection_config={})
                with mock.patch.object(repository, "_prisma_tool_config_to_model", return_value=tool.model_copy(update={"id": "new-id"})):
                    await repository.create_tool_config(tool)
                self.db.tx.assert_called()
                executed = [(call.args[0], call.args[1:]) for call in self.tx.execute_raw.await_args_list]
                self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", (derived_name,)), executed)
                self.tx.toolconfig.create.assert_awaited_once()

            with self.subTest(case=f"{source}_create_conflict"):
                self.tx.toolconfig.create.reset_mock()
                self.tx.query_raw.return_value = [{"kind": "owner", "source": source, "owner_id": "existing-tool", "name": derived_name, "job_id": None}]
                request = routes.CreateToolConfigRequest(name=name, tool_type=tool_type, connection_config={})
                with (
                    mock.patch.object(routes, "ensure_tool_access_policy", new=mock.AsyncMock()),
                    mock.patch.object(routes, "invalidate_settings_cache"),
                    mock.patch.object(routes, "notify_tools_changed"),
                    mock.patch.object(routes.rag, "initialize", new=mock.AsyncMock()),
                    self.assertRaises(HTTPException) as error,
                ):
                    await routes.create_tool_config(request, mock.sentinel.admin)
                self.assertEqual(error.exception.status_code, 409)
                self.tx.toolconfig.create.assert_not_called()

    async def test_schema_and_pdm_rename_moves_grants_parameterizes_sql_and_rejects_conflicts_with_409(self) -> None:
        cases = (
            (
                ToolType.POSTGRES,
                "schema",
                "tool-1",
                "Sales DB",
                "Billing DB",
                "schema_sales_db",
                "schema_billing_db",
                "schema_tool-1",
                {"schema_embeddings", "schema_index_jobs"},
            ),
            (
                ToolType.SOLIDWORKS_PDM,
                "pdm",
                "tool-2",
                "Vault A",
                "Vault B",
                "pdm_vault_a",
                "pdm_vault_b",
                "pdm_tool-2",
                {"pdm_embeddings", "pdm_document_metadata", "pdm_document_state", "pdm_index_jobs"},
            ),
        )
        for tool_type, source, tool_id, old_name, new_name, old_index, new_index, id_index, expected_tables in cases:
            original = ToolConfig(id=tool_id, name=old_name, tool_type=tool_type, connection_config={})
            renamed = original.model_copy(update={"name": new_name})

            def _make_claims(extra_old: Sequence[Mapping[str, str | None]] | None = None, new_rows: Sequence[Mapping[str, str | None]] | None = None):
                def _claims(_sql: str, key: str, *_args: object) -> list[Mapping[str, str | None]]:
                    if key == old_index:
                        rows: list[Mapping[str, str | None]] = [{"kind": "owner", "source": source, "owner_id": tool_id, "name": old_index, "job_id": None}]
                        if extra_old:
                            rows.extend(extra_old)
                        return rows
                    if key == new_index:
                        return list(new_rows or [])
                    return []

                return _claims

            with self.subTest(case=f"{source}_rename_ok"):
                self.tx.execute_raw.reset_mock()
                self.tx.toolconfig.update.reset_mock()
                self.tx.query_raw.side_effect = _make_claims()
                self.tx.toolconfig.find_unique.return_value = SimpleNamespace(id=tool_id, name=old_name, toolType=tool_type.value, connectionConfig={})
                self.tx.toolconfig.update.return_value = SimpleNamespace(id=tool_id, name=new_name, toolType=tool_type.value, connectionConfig={})
                with (
                    mock.patch.object(repository, "get_tool_config", return_value=original),
                    mock.patch.object(repository, "_prisma_tool_config_to_model", return_value=renamed),
                    mock.patch.object(routes.rag, "initialize", new=mock.AsyncMock()),
                    mock.patch.object(routes, "invalidate_settings_cache"),
                    mock.patch.object(routes, "notify_tools_changed"),
                    mock.patch.object(ownership, "lock_index_names", wraps=ownership.lock_index_names) as lock,
                ):
                    result = await routes.update_tool_config(tool_id, routes.UpdateToolConfigRequest(name=new_name), mock.sentinel.admin)

                self.assertEqual(result.name, new_name)
                first_lock_args = lock.await_args_list[0].args
                for expected_lock in (old_index, new_index, id_index):
                    self.assertIn(expected_lock, first_lock_args)
                updates = [call for call in self.tx.execute_raw.await_args_list if str(call.args[0]).lstrip().startswith("UPDATE ")]
                update_sqls = [str(call.args[0]) for call in updates]
                for sql in update_sqls:
                    self.assertIn("$1", sql)
                    self.assertIn("$2", sql)
                    self.assertNotIn(old_index, sql)
                    self.assertNotIn(new_index, sql)
                    self.assertNotIn(tool_id, sql)
                for table in expected_tables:
                    self.assertTrue(any(table in sql for sql in update_sqls), f"Missing parameterized UPDATE for {table}")
                self.assertIn(
                    ("UPDATE workspace_index_grants SET index_name = $2 WHERE index_name = $1", (old_index, new_index)),
                    [(str(call.args[0]), call.args[1:]) for call in updates],
                )
                self.tx.toolconfig.update.assert_awaited_once_with(
                    where={"id": tool_id},
                    data={"name": new_name},
                    include={"group": True},
                )

            for conflict_label, extra_old, new_rows in (
                ("active_job", [{"kind": "job", "source": source, "owner_id": tool_id, "name": old_index, "job_id": "job-1"}], []),
                ("target_occupied", [], [{"kind": "owner", "source": source, "owner_id": "rival", "name": new_index, "job_id": None}]),
            ):
                with self.subTest(case=f"{source}_rename_{conflict_label}"):
                    self.tx.execute_raw.reset_mock()
                    self.tx.toolconfig.update.reset_mock()
                    self.tx.query_raw.side_effect = _make_claims(extra_old=extra_old, new_rows=new_rows)
                    self.tx.toolconfig.find_unique.return_value = SimpleNamespace(id=tool_id, name=old_name, toolType=tool_type.value, connectionConfig={})
                    with (
                        mock.patch.object(repository, "get_tool_config", return_value=original),
                        mock.patch.object(routes.rag, "initialize", new=mock.AsyncMock()),
                        mock.patch.object(routes, "invalidate_settings_cache"),
                        mock.patch.object(routes, "notify_tools_changed"),
                        self.assertRaises(HTTPException) as error,
                    ):
                        await routes.update_tool_config(tool_id, routes.UpdateToolConfigRequest(name=new_name), mock.sentinel.admin)
                    self.assertEqual(error.exception.status_code, 409)
                    self.assertFalse(any(str(call.args[0]).lstrip().startswith("UPDATE ") for call in self.tx.execute_raw.await_args_list))
                    self.tx.toolconfig.update.assert_not_called()

    async def test_schema_and_pdm_delete_retires_grants_and_rows_atomically_and_blocks_active_jobs_with_409(self) -> None:
        cases = (
            (ToolType.POSTGRES, "schema", "tool-1", "Sales DB", "schema_sales_db", "schema_tool-1"),
            (ToolType.SOLIDWORKS_PDM, "pdm", "tool-2", "Vault A", "pdm_vault_a", "pdm_tool-2"),
        )
        for tool_type, source, tool_id, name, slug_name, id_name in cases:
            tool = ToolConfig(id=tool_id, name=name, tool_type=tool_type, connection_config={})
            with self.subTest(case=f"{source}_delete_ok"):
                self.tx.execute_raw.reset_mock()
                self.tx.schemaindexjob.delete_many.reset_mock()
                self.tx.pdmindexjob.delete_many.reset_mock()
                self.tx.toolconfig.find_unique.return_value = SimpleNamespace(id=tool_id, name=name)
                self.tx.query_raw.side_effect = None
                self.tx.query_raw.return_value = [{"kind": "owner", "source": source, "owner_id": tool_id, "name": slug_name, "job_id": None}]
                with (
                    mock.patch.object(repository, "get_tool_config", return_value=tool),
                    mock.patch.object(repository, "delete_tool_config", new=mock.AsyncMock(return_value=True)) as delete_tool,
                    mock.patch.object(routes.rag, "initialize", new=mock.AsyncMock()),
                    mock.patch.object(routes, "invalidate_settings_cache"),
                    mock.patch.object(routes, "notify_tools_changed"),
                ):
                    response = await routes.delete_tool_config(tool_id, mock.sentinel.request, None, None, mock.sentinel.admin)

                self.assertEqual(response, {"message": "Tool configuration deleted"})
                executed = [(str(call.args[0]), call.args[1:]) for call in self.tx.execute_raw.await_args_list]
                self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", (slug_name,)), executed)
                self.assertIn(("DELETE FROM workspace_index_grants WHERE index_name = $1", (id_name,)), executed)
                self.assertIn(("DELETE FROM native_search_scopes WHERE source = $1 AND index_id = $2", (source, tool_id)), executed)
                if source == "schema":
                    self.assertIn(("DELETE FROM schema_embeddings WHERE index_name = $1", (slug_name,)), executed)
                    self.assertIn(("DELETE FROM schema_embeddings WHERE index_name = $1", (id_name,)), executed)
                    self.tx.schemaindexjob.delete_many.assert_awaited_once_with(where={"toolConfigId": tool_id})
                else:
                    for table in ("pdm_embeddings", "pdm_document_metadata", "pdm_document_state"):
                        self.assertIn((f"DELETE FROM {table} WHERE index_name = $1", (slug_name,)), executed)
                        self.assertIn((f"DELETE FROM {table} WHERE index_name = $1", (id_name,)), executed)
                    self.tx.pdmindexjob.delete_many.assert_awaited_once_with(where={"toolConfigId": tool_id})
                delete_tool.assert_awaited_once_with(tool_id, tx=self.tx)

            for conflict_label, current_name, claims in (
                (
                    "active_job",
                    name,
                    [
                        {"kind": "owner", "source": source, "owner_id": tool_id, "name": slug_name, "job_id": None},
                        {"kind": "job", "source": source, "owner_id": tool_id, "name": slug_name, "job_id": "job-1"},
                    ],
                ),
                (
                    "name_drift",
                    "Renamed Elsewhere",
                    [{"kind": "owner", "source": source, "owner_id": tool_id, "name": slug_name, "job_id": None}],
                ),
            ):
                with self.subTest(case=f"{source}_delete_{conflict_label}"):
                    self.tx.execute_raw.reset_mock()
                    self.tx.schemaindexjob.delete_many.reset_mock()
                    self.tx.pdmindexjob.delete_many.reset_mock()
                    self.tx.toolconfig.find_unique.return_value = SimpleNamespace(id=tool_id, name=current_name)
                    self.tx.query_raw.side_effect = None
                    self.tx.query_raw.return_value = claims
                    with (
                        mock.patch.object(repository, "get_tool_config", return_value=tool),
                        mock.patch.object(repository, "delete_tool_config", new=mock.AsyncMock(return_value=True)) as delete_tool,
                        mock.patch.object(routes.rag, "initialize", new=mock.AsyncMock()),
                        mock.patch.object(routes, "invalidate_settings_cache"),
                        mock.patch.object(routes, "notify_tools_changed"),
                        self.assertRaises(HTTPException) as error,
                    ):
                        await routes.delete_tool_config(tool_id, mock.sentinel.request, None, None, mock.sentinel.admin)
                    self.assertEqual(error.exception.status_code, 409)
                    self.assertFalse(any(str(call.args[0]).lstrip().startswith("DELETE ") for call in self.tx.execute_raw.await_args_list))
                    self.tx.schemaindexjob.delete_many.assert_not_awaited()
                    self.tx.pdmindexjob.delete_many.assert_not_awaited()
                    delete_tool.assert_not_awaited()
