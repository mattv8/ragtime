"""Publication and lifecycle checks against the real metadata, inventory and vector tables."""

from __future__ import annotations

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from langchain_core.embeddings import Embeddings
from prisma import Json
from prisma.enums import ToolType
from prisma.enums import VectorStoreType as PrismaVectorStoreType

from ragtime.indexer.models import CreateIndexRequest, FilesystemConnectionConfig, FilesystemIndexJob, FilesystemIndexStatus, IndexStatus, VectorStoreType
from ragtime.search import local
from ragtime.search.contracts import SearchScope
from ragtime.search.retrieval import server
from ragtime.search.retrieval.legacy import legacy_embedding_identity
from tests.native_search.integration.database import PACK, DatabaseCase
from tests.native_search.integration.documents import DocumentJobs, archive


class OfflineExternalModel(Embeddings):
    """External-model shape without a provider client; fixed to the migrated legacy column width."""

    provider = "openai"
    model = "text-embedding-3-small"
    endpoint = "fixture.invalid"
    dimension = 1536

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0 if "north" in text.lower() else -1.0] + [0.0] * (self.dimension - 1)


class DocumentLifecycleTests(DatabaseCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from ragtime.indexer import routes, vector_backends  # inline-import: keep; opt-in server only

        self.routes = routes
        self.jobs = DocumentJobs(self)
        self.indexer = self.jobs.indexer
        self.repository = self.jobs.service.repository
        self.enterContext(patch.object(routes, "indexer", self.indexer))
        self.enterContext(patch.object(routes, "UPLOAD_TMP_DIR", self.jobs.spool))
        self.enterContext(patch.object(routes.rag, "rebuild_agent"))
        self.enterContext(patch.object(routes.rag, "load_faiss_index_from_metadata", return_value=True))
        self.enterContext(patch.object(routes, "notify_tools_changed"))
        self.pgvector = vector_backends.PgVectorBackend()
        self.enterContext(patch.object(vector_backends, "_pgvector_backend", self.pgvector))
        self.model = OfflineExternalModel()
        self.settings.search_mode = "hybrid"
        self.settings.embedding_provider = self.model.provider
        self.settings.embedding_model = self.model.model
        self.settings.embedding_dimensions = self.model.dimension
        self.enterContext(patch.object(self.jobs.service, "get_embedding_model_context_limit", return_value=8192))
        self.enterContext(patch("ragtime.core.embedding_models.get_embedding_model_context_limit", return_value=8192))
        self.enterContext(patch.object(self.indexer, "_get_embeddings", return_value=self.model))
        self.enterContext(patch.object(server, "get_embeddings_model", return_value=self.model))

    async def vectors(self, name: str) -> list[dict]:
        return await self.db.query_raw(
            """SELECT id, file_path, chunk_index, content, embedding::text AS vector, metadata
               FROM filesystem_embeddings WHERE index_name=$1 ORDER BY file_path, chunk_index""",
            name,
        )

    async def semantic(self, scope: SearchScope) -> list[str]:
        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        names = {scope: self.name} if scope.source == "filesystem" else {}
        result = await server.search_server("north", scopes=[scope], reauthorize=allowed, mode="semantic", index_names=names)
        self.assertTrue(result.semantic_available)
        return [hit.record.content.strip() for hit in result.hits]

    async def import_over(self, name: str) -> None:
        from tests.test_faiss_import import _build_faiss_zip, _make_upload  # inline-import: keep; real FAISS archive fixture

        bundle = _build_faiss_zip(name, description="Replacement archive", chunks=2)
        with self.assertRaises(HTTPException) as denied:
            await self.routes.import_faiss_index(file=_make_upload("input.zip", bundle), name=name, description=None, overwrite=True)
        self.assertEqual(denied.exception.status_code, 409)

    async def test_filesystem_owner_survives_upload_git_rename_import_and_delete(self) -> None:
        from ragtime.indexer.filesystem_service import FilesystemIndexerService  # inline-import: keep
        from tests.test_faiss_import import _make_upload  # inline-import: keep

        folder = self.root / "folder"
        folder.mkdir()
        (folder / "north.txt").write_text("Northern station", encoding="utf-8")
        (folder / "south.txt").write_text("Southern station", encoding="utf-8")
        config = FilesystemConnectionConfig(base_path=str(folder), index_name=self.name, vector_store_type=VectorStoreType.PGVECTOR, search_mode="hybrid")
        tool = await self.db.toolconfig.create(
            data={"name": self.name, "toolType": ToolType.filesystem_indexer, "connectionConfig": Json(config.model_dump(mode="json"))}
        )
        self.addAsyncCleanup(self.db.toolconfig.delete, where={"id": tool.id})
        self.addAsyncCleanup(self.db.filesystemfilemetadata.delete_many, where={"indexName": self.name})
        self.jobs.track(self.name)
        scope = self.scope("filesystem", tool.id)
        indexer = FilesystemIndexerService()
        job = FilesystemIndexJob(id=uuid4().hex, tool_config_id=tool.id, index_name=self.name)
        await indexer._create_job(job)
        with patch.object(indexer, "_get_embeddings", return_value=self.model), patch.object(indexer, "_update_tool_config_last_indexed"):
            await indexer._process_index(job, config, False)
        self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
        generation = await self.active(scope)
        original = await self.vectors(self.name)
        self.assertEqual(len(original), 2)

        async def inventory() -> list[dict]:
            return await self.db.query_raw("SELECT * FROM filesystem_file_metadata WHERE index_name=$1 ORDER BY file_path", self.name)

        files = await inventory()
        self.assertEqual(len(files), 2)
        self.assertEqual((await self.semantic(scope))[0], "Northern station")
        other = self.scope("upload", f"{self.name}_other")
        await self.jobs.publish(other, "Unrelated document")
        unrelated = await self.active(other)
        request = CreateIndexRequest(name=self.name, git_url="https://fixture.invalid/catalog.git", config=self.jobs.config(self.name))
        with patch.object(self.indexer, "_process_upload"), patch.object(self.indexer, "_process_git"):
            conflicts = await asyncio.gather(
                self.routes.upload_and_index(
                    file=_make_upload("manual.zip", archive("Not a folder").getvalue()),
                    name=self.name,
                    description="Upload",
                    file_patterns="",
                    exclude_patterns="",
                    chunk_size=1000,
                    chunk_overlap=200,
                    ocr_mode="disabled",
                    ocr_provider=None,
                    ocr_vision_model=None,
                    vector_store_type="pgvector",
                    search_mode="hybrid",
                ),
                self.routes.index_from_git(request),
                self.routes.rename_index(other.index_id, self.routes.RenameIndexRequest(new_name=self.name)),
                return_exceptions=True,
            )
        for conflict in conflicts:
            self.assertIsInstance(conflict, HTTPException, str(conflict))
            self.assertEqual(getattr(conflict, "status_code", None), 409)
        await self.import_over(self.name)
        with self.assertRaises(HTTPException) as denied:
            await self.routes.delete_index(self.name)
        self.assertIn(denied.exception.status_code, (404, 409))
        self.assertIsNone(await self.repository.get_index_metadata(self.name))
        self.assertIsNone(await self.repository.get_active_job_for_index(self.name))
        self.assertEqual(await self.active(scope), generation)
        self.assertEqual(await self.active(other), unrelated)
        self.assertEqual(await inventory(), files)
        self.assertEqual(await self.vectors(self.name), original)
        self.assertEqual((await self.semantic(scope))[0], "Northern station")

    async def test_rename_unchanged_refresh_and_collection_preserve_owned_vectors(self) -> None:
        source = self.scope("upload")
        target = self.scope("upload", self.name + "_moved")
        text = "Northern service station"
        await self.jobs.publish(source, text)
        original = await self.vectors(self.name)
        self.assertEqual(len(original), 1)
        self.assertEqual(await self.semantic(source), [text])
        self.jobs.track(target.index_id)
        await self.routes.rename_index(self.name, self.routes.RenameIndexRequest(new_name=target.index_id))
        self.assertFalse(await self.vectors(self.name))
        self.assertIsNone(await self.store.active(source))
        self.assertEqual(await self.vectors(target.index_id), original)
        with patch.object(self.model, "aembed_documents", side_effect=AssertionError("Unchanged input was re-embedded")) as embed:
            await self.jobs.publish(target, text)
            embed.assert_not_called()
        self.assertEqual(await self.vectors(target.index_id), original)
        # GC runs globally. Require this case to have exclusive ownership of all six disposable tables.
        for table in (
            "filesystem_embeddings",
            "filesystem_file_metadata",
            "schema_embeddings",
            "pdm_embeddings",
            "pdm_document_metadata",
            "pdm_document_state",
        ):
            self.assertFalse(await self.db.query_raw(f"SELECT 1 FROM {table} WHERE index_name <> $1 LIMIT 1", target.index_id), table)
        orphan = self.name + "_orphan"
        self.jobs.track(orphan)
        await self.db.execute_raw(
            "INSERT INTO filesystem_embeddings (id,index_name,file_path,chunk_index,content) VALUES ($1,$1,'orphan.txt',0,'unowned')", orphan
        )
        deleted = await self.repository.cleanup_orphaned_embeddings()
        self.assertEqual(deleted["filesystem_embeddings"], 1)
        self.assertFalse(await self.vectors(orphan))
        self.assertEqual(await self.vectors(target.index_id), original)
        self.assertEqual(await self.semantic(target), [text])

    async def test_interrupted_text_adoption_retries_without_discovering_the_original_provider(self) -> None:
        scope = self.scope("upload")
        await self.jobs.publish(scope, "Northern original")
        serving = await self.active(scope)
        self.assertEqual(serving.policy.provider, self.model.provider)
        metadata = await self.db.indexmetadata.find_unique_or_raise(where={"name": self.name})
        config = self.jobs.config(self.name)
        config.search_mode = "text"
        config.adopt_search_settings = True
        with patch.object(self.indexer, "_create_faiss_index", side_effect=RuntimeError("Fixture interruption before publication")):
            failed = await self.indexer.create_index_from_upload(archive("Updated itinerary"), "manual.zip", config)
            await self.indexer._processing_tasks[failed.id]
        self.assertEqual(failed.status, IndexStatus.FAILED)
        self.assertEqual(await self.active(scope), serving)
        loaded = await self.repository.get_job(failed.id)
        if loaded is None:
            self.fail("Interrupted job was not restored")
        self.assertTrue(loaded.config.adopt_search_settings)
        self.assertEqual((loaded.config.adoption_owner_id, loaded.config.adoption_generation), (metadata.id, serving.generation))

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        with (
            patch.object(self.indexer, "_get_embeddings", side_effect=AssertionError("Tried to embed during text adoption")) as factory,
            patch.object(self.jobs.service, "get_embedding_model_context_limit", side_effect=AssertionError("Model discovery")) as discovery,
            patch.object(server, "get_embeddings_model", side_effect=AssertionError("Query requested a provider")) as query_model,
        ):
            retry = await self.indexer.retry_upload_job(loaded)
            await self.jobs.finish(retry)
            self.assertEqual((await self.active(scope)).policy.mode, "text")
            hits = await server.search_server("itinerary", scopes=[scope], reauthorize=allowed)
            self.assertEqual([hit.record.content.strip() for hit in hits.hits], ["Updated itinerary"])
            factory.assert_not_called()
            discovery.assert_not_called()
            query_model.assert_not_called()
        updated = await self.db.indexmetadata.find_unique_or_raise(where={"name": self.name})
        self.assertEqual(updated.id, metadata.id)
        self.assertFalse({"adopt_search_settings", "adoption_owner_id", "adoption_generation"}.intersection(updated.configSnapshot or {}))

    async def test_native_overwrite_rejects_valid_faiss_archive_without_retiring_serving_hits(self) -> None:
        from ragtime.indexer.faiss_serialization import safe_load_faiss  # inline-import: keep; native artifact
        from tests.test_faiss_folder_refresh import build_locally  # inline-import: keep

        scope = self.scope("upload")
        self.jobs.track(self.name)
        config = self.jobs.config(self.name)
        config.vector_store_type = VectorStoreType.FAISS
        with patch.object(self.jobs.service, "prepare_faiss_artifact", build_locally):
            job = await self.indexer.create_index_from_upload(archive("Northern original"), "manual.zip", config)
            await self.jobs.finish(job)
        before = await self.active(scope)
        self.assertEqual(before.policy.backend, "faiss")
        row = await self.db.indexmetadata.find_unique_or_raise(where={"name": self.name})
        path = Path(row.path)
        files = {name: (path / name).read_bytes() for name in ("index.faiss", "index.pkl")}

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        async def read() -> list[str]:
            handle = await asyncio.to_thread(safe_load_faiss, path, embeddings=self.model)
            hits, errors = await server.search_documents(
                "Northern",
                metadata=[{"id": row.id, "name": self.name, "source_type": "upload", "enabled": True}],
                dbs={self.name: handle},
                reauthorize=allowed,
                mode="semantic",
                limit=5,
                max_chars_per_result=300,
            )
            self.assertFalse(errors)
            return [hit["content"].strip() for hit in hits]

        self.assertEqual(await read(), ["Northern original"])
        await self.import_over(self.name)
        self.assertEqual(await self.active(scope), before)
        self.assertEqual(await self.db.indexmetadata.find_unique(where={"name": self.name}), row)
        self.assertEqual({name: (path / name).read_bytes() for name in files}, files)
        self.assertEqual(await read(), ["Northern original"])

    async def test_editing_git_file_patterns_preserves_legacy_embedding_identity_and_semantic_availability(self) -> None:
        scope = self.scope("git")
        self.jobs.track(self.name)
        identity = legacy_embedding_identity(self.settings, self.model, self.model.dimension)
        if identity is None:
            self.fail("Failed to compute legacy embedding identity")
        initial_snapshot = {
            "file_patterns": ["**/*.md"],
            "exclude_patterns": [],
            "vector_store_type": VectorStoreType.PGVECTOR.value,
            "embedding_model": self.model.model,
            "embedding_identity": identity,
            "semantic_available": True,
            "ocr_mode": "disabled",
        }
        row = await self.db.indexmetadata.create(
            data={
                "name": self.name,
                "sourceType": "git",
                "source": "https://fixture.invalid/legacy.git",
                "gitBranch": "main",
                "vectorStoreType": PrismaVectorStoreType.pgvector,
                "embeddingDimension": self.model.dimension,
                "documentCount": 1,
                "chunkCount": 1,
                "path": str(self.root / "indexes" / self.name),
                "configSnapshot": Json(initial_snapshot),
            }
        )
        text = "Northern legacy manual"
        await self.pgvector.store_embeddings(self.name, "docs/north.txt", [text], [self.model.embed_query(text)], {"source": "docs/north.txt"})

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        async def query_legacy() -> list[str]:
            hits, errors = await server.search_documents(
                "north",
                metadata=[{"id": row.id, "name": self.name, "source_type": "git", "enabled": True, "vector_store_type": "pgvector"}],
                dbs={},
                reauthorize=allowed,
                limit=5,
                max_chars_per_result=300,
            )
            self.assertEqual(errors, [])
            return [hit["content"].strip() for hit in hits]

        self.assertEqual(await query_legacy(), [text])
        updated_patterns = ["docs/**/*.txt"]
        response = await self.routes.update_index_config(self.name, self.routes.UpdateIndexConfigRequest(file_patterns=updated_patterns))
        updated = await self.db.indexmetadata.find_unique_or_raise(where={"name": self.name})
        if not isinstance(updated.configSnapshot, dict):
            self.fail("Updated configSnapshot is not a dict")
        public_snapshot = response["config_snapshot"]
        self.assertEqual(public_snapshot.get("file_patterns"), updated_patterns)
        self.assertNotIn("embedding_identity", public_snapshot)
        self.assertNotIn("semantic_available", public_snapshot)
        self.assertNotIn("search_mode", public_snapshot)
        self.assertEqual(updated.configSnapshot.get("file_patterns"), updated_patterns)
        self.assertEqual(updated.configSnapshot.get("embedding_identity"), identity)
        self.assertIs(updated.configSnapshot.get("semantic_available"), True)
        self.assertNotIn("search_mode", updated.configSnapshot)
        self.assertIsNone(await self.store.active(scope))
        self.assertEqual(await query_legacy(), [text])

    async def test_external_pgvector_adoption_to_text_clears_vectors_and_allows_rename(self) -> None:
        source = self.scope("upload", f"{self.name}_ext_text")
        target = self.scope("upload", f"{source.index_id}_moved")
        await self.jobs.publish(source, "Northern external document")
        self.assertEqual((await self.active(source)).policy.provider, self.model.provider)
        self.assertEqual(len(await self.vectors(source.index_id)), 1)

        config = self.jobs.config(source.index_id)
        config.search_mode = "text"
        config.adopt_search_settings = True
        job = await self.indexer.create_index_from_upload(archive("Adopted text document"), "manual.zip", config)
        await self.jobs.finish(job)

        adopted = await self.active(source)
        self.assertEqual((adopted.policy.mode, adopted.policy.provider), ("text", ""))
        self.assertEqual(await self.vectors(source.index_id), [])

        self.jobs.track(target.index_id)
        self.assertTrue(await self.repository.rename_index(source.index_id, target.index_id))
        self.assertIsNone(await self.store.active(source))
        self.assertEqual((await self.active(target)).policy.mode, "text")
        self.assertIsNotNone(await self.db.indexmetadata.find_unique(where={"name": target.index_id}))
        self.assertEqual(await self.vectors(target.index_id), [])

    @unittest.skipUnless(os.getenv(PACK), "Requires the pinned offline embedding pack")
    async def test_external_pgvector_adoption_to_builtin_clears_vectors_and_allows_rename(self) -> None:
        source = self.scope("upload", f"{self.name}_ext_builtin")
        target = self.scope("upload", f"{source.index_id}_moved")
        await self.jobs.publish(source, "Northern external document")
        self.assertEqual((await self.active(source)).policy.provider, self.model.provider)
        self.assertEqual(len(await self.vectors(source.index_id)), 1)

        self.enterContext(patch.object(local, "_SERVER_ASSETS", Path(os.environ[PACK])))
        self.addAsyncCleanup(local.close_builtin_embeddings)
        self.settings.embedding_provider = "builtin"
        self.settings.embedding_model = "bge-small-en-v1.5"
        self.settings.embedding_dimensions = 384
        config = self.jobs.config(source.index_id)
        config.search_mode = "hybrid"
        config.adopt_search_settings = True
        config.vector_store_type = VectorStoreType.PGVECTOR
        with patch.object(self.indexer, "_get_embeddings", side_effect=AssertionError("External provider called during builtin adoption")) as external:
            job = await self.indexer.create_index_from_upload(archive("Adopted builtin document"), "manual.zip", config)
            await self.jobs.finish(job)
            external.assert_not_called()

        adopted = await self.active(source)
        self.assertEqual((adopted.policy.mode, adopted.policy.provider), ("hybrid", "builtin"))
        self.assertEqual(await self.vectors(source.index_id), [])

        self.jobs.track(target.index_id)
        self.assertTrue(await self.repository.rename_index(source.index_id, target.index_id))
        self.assertIsNone(await self.store.active(source))
        moved = await self.active(target)
        self.assertEqual(moved.policy.provider, "builtin")
        self.assertEqual(await self.store.embedding_coverage(moved), "complete")
        self.assertEqual(await self.store.missing_embeddings(moved), [])
        self.assertEqual(await self.vectors(target.index_id), [])
