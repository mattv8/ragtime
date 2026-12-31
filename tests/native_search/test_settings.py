import sqlite3
import tempfile
import unittest
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException, Request, UploadFile
from pydantic import ValidationError

from ragtime.core.app_settings import SettingsCache
from ragtime.indexer import routes
from ragtime.indexer.models import (
    AppSettings,
    CreateIndexRequest,
    IndexConfig,
    IndexInfo,
    IndexJob,
    ToolConfig,
    ToolType,
    TriggerFilesystemIndexRequest,
    TriggerPdmIndexRequest,
    TriggerSchemaIndexRequest,
    UpdateSettingsRequest,
)
from ragtime.indexer.repository import repository
from ragtime.search import local
from ragtime.search.contracts import SearchScope
from ragtime.search.storage import SearchStore
from tests.test_db_fixtures import FakeDb, make_settings_row


class SearchSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_git_and_upload_analysis_forward_only_the_requested_mode(self) -> None:
        for mode in (None, "text", "hybrid"):
            with (
                mock.patch.object(routes.indexer, "analyze_git_repository") as git,
                mock.patch.object(routes.indexer, "analyze_upload") as upload,
            ):
                request = routes.AnalyzeIndexRequest.model_validate({"git_url": "https://example.invalid/repo", "search_mode": mode})
                await routes.analyze_repository(request, mock.sentinel.admin)
                self.assertEqual(git.await_args_list[0].args[0].search_mode, mode)
                file = UploadFile(BytesIO(b"fixture"), filename="fixture.zip")
                await routes.analyze_upload(file=file, file_patterns="", exclude_patterns="", search_mode=mode, _user=mock.sentinel.admin)
                self.assertEqual(upload.await_args_list[0].kwargs["search_mode"], mode)

    async def test_cache_fallback_does_not_select_an_external_provider(self) -> None:
        with mock.patch("ragtime.core.app_settings.get_db", side_effect=RuntimeError("offline")):
            settings = await SettingsCache().get_settings()
        self.assertEqual(settings["search_mode"], "hybrid")
        self.assertEqual(settings["embedding_provider"], "builtin")
        self.assertEqual(settings["embedding_model"], "bge-small-en-v1.5")
        self.assertIsNone(settings["embedding_dimensions"])
        self.assertIsNone(settings["embedding_dimension"])
        self.assertIsNone(settings["embedding_config_hash"])

    async def test_existing_external_settings_survive_reads_and_cache_invalidation(self) -> None:
        row = make_settings_row(
            searchMode="text",
            embeddingProvider="openai",
            embeddingModel="old",
            embeddingDimensions=1024,
            embeddingDimension=1536,
            embeddingConfigHash="openai:original:default",
        )
        db = FakeDb(row)
        cache = SettingsCache()
        with mock.patch("ragtime.core.app_settings.get_db", return_value=db), mock.patch.object(repository, "_get_db", return_value=db):
            saved = await repository.get_settings()
            cached = await cache.get_settings()
            self.assertEqual((saved.search_mode, saved.embedding_provider, saved.embedding_dimensions), ("text", "openai", 1024))
            self.assertEqual((cached["search_mode"], cached["embedding_provider"], cached["embedding_dimensions"]), ("text", "openai", 1024))
            self.assertEqual((cached["embedding_dimension"], cached["embedding_config_hash"]), (1536, "openai:original:default"))
            row.searchMode = "hybrid"
            row.embeddingProvider = "builtin"
            cache.invalidate()
            refreshed = await cache.get_settings()
        self.assertEqual((refreshed["search_mode"], refreshed["embedding_provider"]), ("hybrid", "builtin"))

    def test_defaults_and_invalid_modes(self) -> None:
        settings = AppSettings()
        self.assertEqual((settings.search_mode, settings.embedding_provider), ("hybrid", "builtin"))
        with self.assertRaises(ValidationError):
            UpdateSettingsRequest.model_validate({"search_mode": "vector"})

    def test_builtin_identity_ignores_external_model_and_dimensions(self) -> None:
        settings = AppSettings(embedding_provider="builtin", embedding_model="old", embedding_dimensions=1024)
        self.assertEqual(settings.get_embedding_config_hash(), "builtin:bge-small-en-v1.5:384")
        settings.embedding_provider = "openai"
        self.assertEqual(settings.get_embedding_config_hash(), "openai:old:1024")

    async def test_mode_update_writes_only_default(self) -> None:
        stored = AppSettings(embedding_provider="openai", embedding_model="old", embedding_dimension=1536)
        db = mock.AsyncMock()
        with mock.patch.object(repository, "_get_db", return_value=db), mock.patch.object(repository, "get_settings", return_value=stored):
            await repository.update_settings(UpdateSettingsRequest(search_mode="text").model_dump(exclude_unset=True))
        db.appsettings.update.assert_awaited_once_with(where={"id": "default"}, data={"searchMode": "text"})

    async def test_tracking_changes_invalidate_legacy_compatibility_data(self) -> None:
        db = FakeDb(make_settings_row())
        cache = SettingsCache()
        with (
            mock.patch.object(SettingsCache, "get_instance", return_value=cache),
            mock.patch("ragtime.core.app_settings.get_db", return_value=db),
            mock.patch.object(repository, "_get_db", return_value=db),
        ):
            await cache.get_settings()
            await repository.update_embedding_tracking(1536, "openai:old:default")
            self.assertEqual((await cache.get_settings())["embedding_config_hash"], "openai:old:default")
            await repository.clear_embedding_tracking()
            self.assertIsNone((await cache.get_settings())["embedding_dimension"])

    async def test_both_filesystem_delete_paths_pass_the_durable_tool_id(self) -> None:
        config = {"base_path": "/synthetic", "index_name": "folder", "vector_store_type": "pgvector"}
        tool = ToolConfig(id="source", name="source", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=config)
        request = Request({"type": "http", "method": "DELETE", "path": "/tools/source"})
        tx = mock.AsyncMock()
        with (
            mock.patch.object(repository, "filesystem_write", return_value=nullcontext(tx)),
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(repository, "delete_tool_config", return_value=True),
            mock.patch.object(routes.filesystem_indexer, "delete_index", return_value=1) as delete,
            mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes.rag, "initialize"),
        ):
            await routes.delete_filesystem_index("source", mock.sentinel.admin)
            await routes.delete_tool_config("source", request, None, None, mock.sentinel.admin)
        self.assertEqual(
            delete.await_args_list,
            [
                mock.call("folder", vector_store_type="pgvector", tool_config_id="source"),
                mock.call("folder", vector_store_type="pgvector", tool_config_id="source", tx=tx, delete_files=False),
            ],
        )

    async def test_schema_delete_includes_the_legacy_name(self) -> None:
        tool = ToolConfig(id="source", name="Sales DB", tool_type=ToolType.POSTGRES, connection_config={})
        with (
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(routes.schema_indexer, "delete_index", return_value=(True, "deleted")) as delete,
        ):
            await routes.delete_schema_index("source", mock.sentinel.admin)
        delete.assert_awaited_once_with("source", "sales_db")

    async def test_gc_keeps_pending_and_indexing_stages_but_removes_abandoned_stages(self) -> None:
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        tables = {
            "schema_embeddings": "schema-stage:",
            "pdm_embeddings": "pdm:staging:",
            "pdm_document_metadata": "pdm:staging:",
            "pdm_document_state": "pdm:staging:",
        }
        for jobs in ("schema_index_jobs", "pdm_index_jobs"):
            db.execute(f"CREATE TABLE {jobs} (id TEXT, status TEXT)")
            db.execute(f"INSERT INTO {jobs} VALUES ('new', 'pending'), ('live', 'indexing'), ('old', 'failed')")
        for table, prefix in tables.items():
            db.execute(f"CREATE TABLE {table} (index_name TEXT)")
            db.executemany(f"INSERT INTO {table} VALUES (?)", [(prefix + key,) for key in ("new", "live", "old", "missing")])

        async def execute_raw(sql: str) -> int:
            return 0 if "filesystem_" in sql else db.execute(sql).rowcount

        with (
            mock.patch.object(repository, "_get_db", return_value=SimpleNamespace(execute_raw=execute_raw)),
            mock.patch.object(repository, "list_tool_configs", return_value=[]),
        ):
            deleted = await repository.cleanup_orphaned_embeddings()
        for table, prefix in tables.items():
            self.assertEqual(deleted[table], 2)
            self.assertCountEqual(db.execute(f"SELECT index_name FROM {table}"), [(prefix + "new",), (prefix + "live",)])

    async def test_manual_gc_protects_upload_git_and_filesystem_stages_until_idle_startup(self) -> None:
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE index_metadata (name TEXT, vector_store_type TEXT, source_type TEXT)")
        db.execute("INSERT INTO index_metadata VALUES ('docs', 'pgvector', 'git'), ('archive', 'pgvector', 'upload')")
        db.execute("CREATE TABLE index_jobs (status TEXT)")
        db.execute("CREATE TABLE filesystem_index_jobs (status TEXT)")
        db.execute("CREATE TABLE workspace_code_index_jobs (status TEXT)")
        tables = ("filesystem_embeddings", "filesystem_file_metadata")
        for table in tables:
            db.execute(f"CREATE TABLE {table} (index_name TEXT)")
            db.execute(f"INSERT INTO {table} VALUES ('docs'), ('archive'), ('__filesystem_staging__id'), ('userspace_workspace_test'), ('orphan')")

        async def execute_raw(sql: str) -> int:
            return db.execute(sql).rowcount if sql.startswith("DELETE FROM filesystem_") else 0

        with (
            mock.patch.object(repository, "_get_db", return_value=SimpleNamespace(execute_raw=execute_raw)),
            mock.patch.object(repository, "list_tool_configs", return_value=[]),
        ):
            await routes.run_garbage_collection(mock.sentinel.admin)
            for table in tables:
                self.assertCountEqual(
                    db.execute(f"SELECT index_name FROM {table}"), [("docs",), ("archive",), ("userspace_workspace_test",), ("__filesystem_staging__id",)]
                )
            db.execute("INSERT INTO index_jobs VALUES ('processing')")
            self.assertEqual((await repository.cleanup_orphaned_embeddings())["filesystem_embeddings"], 0)
            db.execute("UPDATE index_jobs SET status = 'completed'")
            db.execute("INSERT INTO workspace_code_index_jobs VALUES ('pending')")
            self.assertEqual((await repository.cleanup_orphaned_embeddings())["filesystem_embeddings"], 0)
            db.execute("UPDATE workspace_code_index_jobs SET status = 'indexing'")
            self.assertEqual((await repository.cleanup_orphaned_embeddings())["filesystem_file_metadata"], 0)
            db.execute("UPDATE workspace_code_index_jobs SET status = 'completed'")
            self.assertEqual((await repository.cleanup_orphaned_embeddings())["filesystem_embeddings"], 1)

    async def test_default_change_does_not_reload_indexes(self) -> None:
        current = AppSettings(embedding_provider="openai", embedding_model="old", embedding_config_hash="openai:old:default")
        updated = current.model_copy(update={"search_mode": "text"})
        with (
            mock.patch.object(repository, "get_settings", return_value=current),
            mock.patch.object(repository, "update_settings", return_value=updated),
            mock.patch.object(routes, "invalidate_settings_cache") as invalidate,
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes, "_apply_runtime_setting_hooks"),
            mock.patch.object(routes.rag, "initialize") as initialize,
            mock.patch.object(routes.rag, "refresh_tools"),
        ):
            request = UpdateSettingsRequest(search_mode="text", default_ocr_mode=current.default_ocr_mode, ocr_concurrency_limit=1)
            result = await routes.update_settings(request, mock.sentinel.admin)
        invalidate.assert_called_once()
        initialize.assert_not_called()
        self.assertIsNone(result.embedding_warning)

    async def test_git_creation_passes_mode_to_indexer(self) -> None:
        request = CreateIndexRequest(name="sample", git_url="https://example.invalid/repo", search_mode="text")
        job = IndexJob(id="job", name=request.name, config=IndexConfig(name=request.name), source_type="git")
        with mock.patch.object(routes.indexer, "create_index_from_git", return_value=job) as create:
            await routes.index_from_git(request, mock.sentinel.admin)
        self.assertEqual(create.await_args_list[0].kwargs["config"].search_mode, "text")

    async def test_git_refresh_preserves_mode_and_backend(self) -> None:
        metadata = SimpleNamespace(
            sourceType="git", source="https://example.invalid/repo", description="", configSnapshot={"search_mode": "text"}, vectorStoreType="pgvector"
        )
        job = IndexJob(id="job", name="sample", config=IndexConfig(name="sample"), source_type="git")
        with (
            mock.patch.object(repository, "get_index_metadata", return_value=metadata),
            mock.patch.object(routes.indexer, "create_index_from_git", return_value=job) as create,
        ):
            await routes.reindex_from_git("sample", routes.ReindexGitRequest(), mock.sentinel.admin)
        config = create.await_args_list[0].kwargs["config"]
        self.assertEqual((config.search_mode, config.vector_store_type), ("text", "pgvector"))

    async def test_text_and_external_status_do_not_probe(self) -> None:
        for settings in (AppSettings(search_mode="text"), AppSettings(embedding_provider="openai")):
            with (
                mock.patch.object(repository, "get_settings", return_value=settings),
                mock.patch.object(local, "builtin_embedding_status") as read,
                mock.patch.object(local, "retry_builtin_embeddings") as retry,
            ):
                self.assertEqual((await routes.get_embedding_status(mock.sentinel.admin)).state, "disabled")
                self.assertEqual((await routes.retry_embedding_status(mock.sentinel.admin)).state, "disabled")
            read.assert_not_called()
            retry.assert_not_called()

    async def test_local_status_is_read_only_and_retry_sanitizes_failures(self) -> None:
        settings = AppSettings(embedding_model="old", embedding_dimension=1024, embedding_config_hash="openai:old:default")
        with (
            mock.patch.object(repository, "get_settings", return_value=settings),
            mock.patch.object(local, "builtin_embedding_status", return_value={"state": "ready", "device": "cpu"}),
            mock.patch.object(local, "retry_builtin_embeddings", side_effect=RuntimeError("private path")) as retry,
        ):
            status = await routes.get_embedding_status(mock.sentinel.admin)
            retry.assert_not_called()
            self.assertEqual((status.state, status.device), ("ready", "cpu"))
            self.assertEqual(status.current_model, "bge-small-en-v1.5")
            self.assertEqual(status.stored_dimension, 1024)
            failure = await routes.retry_embedding_status(mock.sentinel.admin)
        retry.assert_awaited_once_with()
        self.assertEqual(failure.state, "unavailable")
        self.assertNotIn("private path", failure.model_dump_json())

    async def test_index_metadata_uses_active_generation_and_leaves_legacy_unset(self) -> None:
        indexes = [IndexInfo(name=name, source_type="git", document_count=1, size_mb=0, path="") for name in ("native", "legacy")]
        active = SimpleNamespace(policy=SimpleNamespace(mode="text"))
        with (
            mock.patch.object(routes.indexer, "list_indexes", return_value=indexes),
            mock.patch.object(routes, "get_db", return_value=mock.sentinel.db),
            mock.patch.object(SearchStore, "active", side_effect=[active, None]) as read,
        ):
            result = await routes.list_indexes(mock.sentinel.admin)
        self.assertEqual([index.search_mode for index in result], ["text", None])
        self.assertEqual(read.await_args_list[0], mock.call(SearchScope("git", "native")))

    async def test_tool_edit_cannot_change_search_mode_or_persist_adoption(self) -> None:
        tool = ToolConfig(id="source", name="vault", tool_type=ToolType.POSTGRES, connection_config={"search_mode": "text"})
        request = routes.UpdateToolConfigRequest(connection_config={"search_mode": "hybrid", "adopt_search_settings": True})
        with (
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(repository, "update_tool_config", return_value=tool) as update,
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes.rag, "initialize"),
        ):
            await routes.update_tool_config("source", request, mock.sentinel.admin)
        config = update.await_args_list[0].args[1]["connection_config"]
        self.assertEqual(config["search_mode"], "text")
        self.assertNotIn("adopt_search_settings", config)

    async def test_tool_read_reports_published_mode_after_adoption(self) -> None:
        tool = ToolConfig(id="source", name="vault", tool_type=ToolType.POSTGRES, connection_config={"search_mode": "hybrid"})
        active = SimpleNamespace(policy=SimpleNamespace(mode="text"))
        with (
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(routes, "get_db", return_value=mock.sentinel.db),
            mock.patch.object(SearchStore, "active", return_value=active) as read,
        ):
            result = await routes.get_tool_config("source", mock.sentinel.admin)
        self.assertEqual(result.connection_config["search_mode"], "text")
        self.assertEqual(tool.connection_config["search_mode"], "hybrid")
        read.assert_awaited_once_with(SearchScope("schema", "source"))

    async def test_first_schema_enable_uses_explicit_text_mode(self) -> None:
        tool = ToolConfig(id="source", name="vault", tool_type=ToolType.POSTGRES, connection_config={"schema_index_enabled": False})
        request = routes.UpdateToolConfigRequest(connection_config={"schema_index_enabled": True, "search_mode": "text"})
        with (
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(repository, "update_tool_config", return_value=tool) as update,
            mock.patch.object(routes, "get_db", return_value=mock.sentinel.db),
            mock.patch.object(SearchStore, "active", return_value=None),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
            mock.patch.object(routes.rag, "initialize"),
        ):
            await routes.update_tool_config("source", request, mock.sentinel.admin)
        self.assertEqual(update.await_args_list[0].args[1]["connection_config"]["search_mode"], "text")

    async def test_only_a_never_indexed_filesystem_draft_accepts_mode_on_activation(self) -> None:
        for enabled, last_indexed, inventory, active, expected in (
            (False, None, None, None, "text"),
            (True, None, None, None, "hybrid"),
            (False, "2026-11-01", None, None, "hybrid"),
            (False, None, "file", None, "hybrid"),
            (False, None, None, SimpleNamespace(policy=SimpleNamespace(mode="hybrid")), "hybrid"),
        ):
            saved = {"index_name": "draft", "last_indexed_at": last_indexed, "search_mode": "hybrid"}
            tool = ToolConfig(id="source", name="draft", enabled=enabled, tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=saved)
            request = routes.UpdateToolConfigRequest(enabled=True, connection_config={"index_name": "draft", "search_mode": "text"})
            db = mock.AsyncMock()
            db.filesystemfilemetadata.find_first.return_value = inventory
            with (
                self.subTest(enabled=enabled, last_indexed=last_indexed, inventory=inventory, active=active),
                mock.patch.object(repository, "filesystem_write", return_value=nullcontext(db)),
                mock.patch.object(repository, "get_tool_config", return_value=tool),
                mock.patch.object(repository, "update_tool_config", return_value=tool) as update,
                mock.patch.object(routes, "get_db", return_value=db),
                mock.patch.object(SearchStore, "active", return_value=active),
                mock.patch.object(routes, "invalidate_settings_cache"),
                mock.patch.object(routes, "notify_tools_changed"),
                mock.patch.object(routes.rag, "initialize"),
            ):
                await routes.update_tool_config("source", request, mock.sentinel.admin)
                self.assertEqual(update.await_args_list[0].args[1]["connection_config"]["search_mode"], expected)

    async def test_rename_preserves_backend_and_moves_native_scope_in_same_transaction(self) -> None:
        metadata = SimpleNamespace(
            id="doc",
            displayName="Old",
            path="/indexes/old/.generations/abc",
            description="",
            documentCount=1,
            chunkCount=1,
            sizeBytes=1,
            enabled=True,
            sourceType="git",
            source="fixture",
            vectorStoreType="pgvector",
            createdAt=None,
            lastModified=None,
            configSnapshot={"search_mode": "text"},
        )
        tx = mock.AsyncMock()
        tx.query_raw.return_value = []
        tx.indexmetadata.find_unique.return_value = metadata
        tx.filesystemembedding.find_first.return_value = None
        db = mock.Mock(tx=mock.Mock(return_value=nullcontext(tx)))
        db.indexmetadata.find_unique = mock.AsyncMock(return_value=metadata)
        with (
            mock.patch.object(repository, "_get_db", return_value=db),
            mock.patch("ragtime.search.ownership.check_index_owner"),
            mock.patch.object(SearchStore, "active", return_value=None),
        ):
            self.assertTrue(await repository.rename_index("old", "new"))
        tx.indexmetadata.update.assert_awaited_once_with(
            where={"name": "old"}, data={"name": "new", "displayName": "new", "path": "/indexes/new/.generations/abc"}
        )
        tx.indexmetadata.delete.assert_not_called()
        self.assertEqual(tx.query_raw.await_args.args[1:], ("git", "old", "new"))

    def test_adoption_requires_explicit_mode_and_full_rebuild(self) -> None:
        for trigger in (TriggerFilesystemIndexRequest, TriggerPdmIndexRequest, TriggerSchemaIndexRequest):
            for extra in ({"search_mode": "text"}, {"full_reindex": True}):
                with self.assertRaises(ValidationError):
                    trigger.model_validate({"adopt_search_settings": True, **extra})
            self.assertFalse(trigger(full_reindex=True).adopt_search_settings)

    async def test_schema_text_conversion_skips_vector_preflight(self) -> None:
        tool = SimpleNamespace(tool_type=ToolType.POSTGRES, name="source", connection_config={"schema_index_enabled": True})
        request = TriggerSchemaIndexRequest(full_reindex=True, search_mode="text", adopt_search_settings=True)
        with (
            mock.patch.object(repository, "get_tool_config", return_value=tool),
            mock.patch.object(routes, "ensure_pgvector_extension", mock.AsyncMock(return_value=False), create=True) as check,
            mock.patch.object(routes.schema_indexer, "trigger_index") as trigger,
            mock.patch.object(routes.schema_indexer, "job_to_response"),
        ):
            await routes.trigger_schema_index("id", request, mock.sentinel.admin)
        check.assert_not_called()
        self.assertEqual(trigger.await_args_list[0].kwargs["search_mode"], "text")
        self.assertTrue(trigger.await_args_list[0].kwargs["adopt_search_settings"])

    async def test_git_conversion_is_explicit(self) -> None:
        metadata = SimpleNamespace(sourceType="git", source="https://example.invalid/repo", description="", configSnapshot={"search_mode": "hybrid"})
        job = IndexJob(id="job", name="sample", config=IndexConfig(name="sample"), source_type="git")
        request = routes.ReindexGitRequest(search_mode="text", adopt_search_settings=True)
        with (
            mock.patch.object(repository, "get_index_metadata", return_value=metadata),
            mock.patch.object(routes.indexer, "create_index_from_git", return_value=job) as create,
        ):
            await routes.reindex_from_git("sample", request, mock.sentinel.admin)
        config = create.await_args_list[0].kwargs["config"]
        self.assertEqual(config.search_mode, "text")
        self.assertTrue(config.adopt_search_settings)

    async def test_metadata_can_be_written_inside_publication_transaction(self) -> None:
        tx = mock.AsyncMock()
        tx.query_raw.return_value = []
        tx.indexmetadata.find_unique.return_value = None
        await repository.upsert_index_metadata("sample", "", 1, 1, 0, "git", None, {"search_mode": "text"}, tx=tx)
        data = tx.indexmetadata.upsert.await_args.kwargs["data"]
        self.assertEqual(data["create"]["path"], "")
        self.assertEqual(data["update"]["configSnapshot"].data["search_mode"], "text")


class FilesystemDraftTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch("ragtime.indexer.vector_backends.FAISS_INDEX_BASE_PATH", self.root))
        self.db = mock.AsyncMock()
        self.db.filesystemembedding.find_first.return_value = None
        self.db.filesystemfilemetadata.find_first.return_value = None
        self.enterContext(mock.patch.object(repository, "filesystem_write", return_value=nullcontext(self.db)))
        self.enterContext(mock.patch.object(routes, "get_db", return_value=self.db))
        self.enterContext(mock.patch.object(SearchStore, "active", return_value=None))
        self.db.query_raw.return_value = []
        self.metadata = self.enterContext(mock.patch.object(repository, "get_index_metadata", return_value=None))
        self.enterContext(mock.patch.object(repository, "get_active_job_for_index", return_value=None))
        self.create = self.enterContext(mock.patch.object(repository, "create_tool_config", side_effect=lambda tool: tool.model_copy(update={"id": "draft"})))
        self.update = self.enterContext(mock.patch.object(repository, "update_tool_config"))
        self.rename = self.enterContext(mock.patch.object(repository, "rename_tool_config", return_value=(None, {})))
        self.policy = self.enterContext(mock.patch.object(routes, "ensure_tool_access_policy"))
        self.enterContext(mock.patch.object(routes, "invalidate_settings_cache"))
        self.initialize = self.enterContext(mock.patch.object(routes.rag, "initialize"))
        self.enterContext(mock.patch.object(routes.rag, "refresh_tools"))
        self.notify = self.enterContext(mock.patch.object(routes, "notify_tools_changed"))
        self.trigger = self.enterContext(mock.patch.object(routes.filesystem_indexer, "trigger_index"))
        self.request = routes.CreateToolConfigRequest(
            name="New Folder",
            tool_type=ToolType.FILESYSTEM_INDEXER,
            enabled=False,
            skip_indexing=True,
            connection_config={"base_path": "/synthetic", "index_name": "New Folder", "vector_store_type": "pgvector"},
        )

    async def create_draft(self) -> ToolConfig:
        draft = await routes.create_tool_config(self.request, mock.sentinel.admin)
        self.enterContext(mock.patch.object(repository, "get_tool_config", return_value=draft))
        self.update.return_value = draft
        return draft

    async def test_analyze_creates_disabled_tool_without_starting_providers(self) -> None:
        draft = await self.create_draft()
        self.assertFalse(draft.enabled)
        self.assertEqual(draft.connection_config["index_name"], "new_folder")
        self.policy.assert_awaited_once_with("draft")
        self.initialize.assert_not_called()
        self.notify.assert_not_called()
        self.trigger.assert_not_called()

    async def test_reanalysis_preserves_the_latest_mode_without_waking_providers(self) -> None:
        await self.create_draft()
        await routes.update_tool_config("draft", routes.UpdateToolConfigRequest(connection_config={"search_mode": "text"}), mock.sentinel.admin)
        self.assertEqual(self.update.await_args_list[0].args[1]["connection_config"]["search_mode"], "text")
        self.initialize.assert_not_called()
        self.notify.assert_not_called()
        self.trigger.assert_not_called()

    async def test_faiss_listing_keeps_native_immutable_and_activating_tools(self) -> None:
        self.db.toolconfig.find_many.return_value = [mock.sentinel.row]
        self.db.filesystemindexjob.find_first.return_value = None
        config = {"index_name": "folder", "base_path": "/synthetic", "vector_store_type": "faiss"}
        tool = ToolConfig(id="folder", name="Folder", tool_type=ToolType.FILESYSTEM_INDEXER, connection_config=config)
        with (
            mock.patch.object(repository, "_get_db", return_value=self.db),
            mock.patch.object(repository, "_prisma_tool_config_to_model", return_value=tool),
            mock.patch.object(SearchStore, "active", return_value=SimpleNamespace(policy=SimpleNamespace(mode="text"))) as active,
        ):
            self.assertEqual(await repository.list_tool_configs(enabled_only=True), [tool])
            active.return_value = None
            draft = await self.create_draft()
            await routes.update_tool_config("draft", routes.UpdateToolConfigRequest(enabled=True, connection_config=config), mock.sentinel.admin)
            activated = draft.model_copy(update={"enabled": True, "connection_config": self.update.await_args_list[0].args[1]["connection_config"]})
            with mock.patch.object(repository, "_prisma_tool_config_to_model", return_value=activated):
                self.assertEqual(await repository.list_tool_configs(enabled_only=True), [activated])
            root = self.root / ".filesystem-artifacts" / "folder"
            generation = root / ".generations" / ("a" * 32)
            generation.mkdir(parents=True)
            (generation / "index.faiss").touch()
            (generation / "index.pkl").touch()
            (root / "current.json").write_text('{"generation":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}')
            self.assertEqual(await repository.list_tool_configs(enabled_only=True), [tool])
            self.db.toolconfig.update.assert_not_called()
            (root / "current.json").unlink()
            self.assertEqual(await repository.list_tool_configs(enabled_only=True), [])
            self.db.toolconfig.update.assert_awaited_once_with(where={"id": "folder"}, data={"enabled": False})

    async def test_create_rejects_existing_indexes_even_across_backends(self) -> None:
        for collision in ("document", "pgvector", "inventory", "faiss", "generation", "tool"):
            with self.subTest(collision=collision):
                self.metadata.return_value = object() if collision == "document" else None
                self.db.filesystemembedding.find_first.return_value = object() if collision == "pgvector" else None
                self.db.filesystemfilemetadata.find_first.return_value = object() if collision == "inventory" else None
                self.db.query_raw.return_value = [{"id": "other", "name": "Other", "index_name": "New-Folder"}] if collision == "tool" else []
                path = self.root / (".filesystem-artifacts" if collision == "generation" else "") / "new_folder"
                if collision in ("faiss", "generation"):
                    path.mkdir(parents=True)
                with self.assertRaises(HTTPException) as error:
                    await routes.create_tool_config(self.request, mock.sentinel.admin)
                self.assertEqual(error.exception.status_code, 409)
                if path.exists():
                    path.rmdir()
        self.create.assert_not_called()

    async def test_activation_rechecks_changed_index_name_before_mutation(self) -> None:
        await self.create_draft()
        self.metadata.side_effect = lambda name: object() if name == "taken_name" else None
        request = routes.UpdateToolConfigRequest(name="Renamed", enabled=True, connection_config={"index_name": "Taken.Name"})
        with self.assertRaises(HTTPException) as error:
            await routes.update_tool_config("draft", request, mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 409)
        self.rename.assert_not_called()
        self.update.assert_not_called()

    async def test_draft_activation_rechecks_unchanged_name_and_rejects_toggle_bypass(self) -> None:
        await self.create_draft()
        self.db.filesystemembedding.find_first.return_value = object()
        with self.assertRaises(HTTPException):
            await routes.update_tool_config("draft", routes.UpdateToolConfigRequest(enabled=True), mock.sentinel.admin)
        with self.assertRaises(HTTPException):
            await routes.toggle_tool_config("draft", True, mock.sentinel.admin)
        self.update.assert_not_called()

    async def test_draft_flag_is_server_owned_on_create_edits_and_admin_reopen(self) -> None:
        self.request.connection_config["_filesystem_analysis_draft"] = False
        await self.create_draft()
        saved = await routes.get_tool_config("draft", mock.sentinel.admin)
        self.assertTrue(saved.connection_config["_filesystem_analysis_draft"])
        await routes.update_tool_config("draft", routes.UpdateToolConfigRequest(connection_config={"_filesystem_analysis_draft": False}), mock.sentinel.admin)
        self.assertTrue(self.update.await_args_list[0].args[1]["connection_config"]["_filesystem_analysis_draft"])

        self.request.enabled = True
        self.request.connection_config["_filesystem_analysis_draft"] = True
        ordinary = await routes.create_tool_config(self.request, mock.sentinel.admin)
        self.assertNotIn("_filesystem_analysis_draft", ordinary.connection_config)
        with mock.patch.object(repository, "get_tool_config", return_value=ordinary):
            await routes.update_tool_config(
                "draft", routes.UpdateToolConfigRequest(connection_config={"_filesystem_analysis_draft": True}), mock.sentinel.admin
            )
        self.assertNotIn("_filesystem_analysis_draft", self.update.await_args_list[-1].args[1]["connection_config"])

    async def test_repeating_activation_after_lost_response_keeps_sanitized_name(self) -> None:
        draft = await self.create_draft()
        request = routes.UpdateToolConfigRequest(
            name="Saved Folder",
            enabled=True,
            connection_config={"index_name": "Saved Folder", "search_mode": "text", "_filesystem_analysis_draft": True},
        )
        await routes.update_tool_config("draft", request, mock.sentinel.admin)
        stored = self.update.await_args_list[0].args[1]
        activated = draft.model_copy(update={**stored, "connection_config": {**draft.connection_config, **stored["connection_config"]}})
        self.assertFalse(activated.connection_config["_filesystem_analysis_draft"])
        self.update.return_value = activated
        with mock.patch.object(repository, "get_tool_config", return_value=activated):
            await routes.update_tool_config("draft", request, mock.sentinel.admin)
            changed = routes.UpdateToolConfigRequest(enabled=True, connection_config={"index_name": "Unrelated"})
            with self.assertRaises(HTTPException) as error:
                await routes.update_tool_config("draft", changed, mock.sentinel.admin)
            self.assertEqual(error.exception.status_code, 409)
        self.update.assert_awaited_once()
        self.assertEqual(self.update.await_args_list[-1].args[1]["connection_config"]["index_name"], "saved_folder")
        self.trigger.assert_not_called()
        self.rename.assert_not_called()
        self.initialize.assert_not_called()

    async def test_draft_moving_off_a_reused_alias_keeps_explicit_text_on_save(self) -> None:
        await self.create_draft()
        self.db.filesystemfilemetadata.find_first.side_effect = lambda *, where: object() if where["indexName"] == "new_folder" else None
        request = routes.UpdateToolConfigRequest(name="Other", enabled=True, connection_config={"index_name": "Other", "search_mode": "text"})
        await routes.update_tool_config("draft", request, mock.sentinel.admin)
        self.assertEqual(self.update.await_args_list[0].args[1]["connection_config"]["search_mode"], "text")
        self.rename.assert_not_called()

    async def test_manual_indexing_cannot_start_an_unsaved_draft(self) -> None:
        await self.create_draft()
        with mock.patch.object(repository, "get_settings", return_value=AppSettings()), self.assertRaises(HTTPException) as error:
            await routes.trigger_filesystem_index("draft", TriggerFilesystemIndexRequest(), mock.sentinel.admin)
        self.assertEqual(error.exception.status_code, 409)
        self.trigger.assert_not_called()

    async def test_draft_rename_and_activation_never_move_or_start_indexes(self) -> None:
        draft = await self.create_draft()
        self.db.query_raw.return_value = [{"id": draft.id, "name": draft.name, "index_name": "new_folder"}]
        for enabled in (False, True):
            request = routes.UpdateToolConfigRequest(name="Final Name", enabled=enabled, connection_config={"index_name": "Final Name", "search_mode": "text"})
            await routes.update_tool_config("draft", request, mock.sentinel.admin)
        self.rename.assert_not_called()
        self.trigger.assert_not_called()
        self.assertEqual(self.update.await_args_list[-1].args[1]["connection_config"]["index_name"], "final_name")
        self.assertEqual(self.update.await_args_list[-1].args[1]["connection_config"]["search_mode"], "text")

    async def test_draft_cannot_delete_a_later_index_with_the_same_name(self) -> None:
        await self.create_draft()
        with (
            mock.patch.object(routes.filesystem_indexer, "delete_index") as delete,
            mock.patch.object(routes.filesystem_indexer, "unmount_tool"),
            mock.patch.object(repository, "delete_tool_config", return_value=True),
        ):
            with self.assertRaises(HTTPException):
                await routes.delete_filesystem_index("draft", mock.sentinel.admin)
            await routes.delete_tool_config("draft", Request({"type": "http", "method": "DELETE", "path": "/tools/draft"}), None, None, mock.sentinel.admin)
        delete.assert_not_called()
