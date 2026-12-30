"""Adapter behavior that requires real storage, not just an isolated writer or ranking function."""

from __future__ import annotations

import os
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from prisma import Json
from prisma.enums import ToolType

from ragtime.indexer.models import FilesystemConnectionConfig, FilesystemIndexJob, FilesystemIndexStatus, PdmIndexJob, PdmIndexStatus, VectorStoreType
from ragtime.search import local
from ragtime.search.contracts import SearchRecord, SearchScope
from ragtime.search.indexing import begin_index
from ragtime.search.retrieval.server import search_server
from tests.native_search.integration.database import PACK, DatabaseCase
from tests.native_search.integration.documents import DocumentJobs


class AdapterRecoveryTests(DatabaseCase):
    async def test_git_history_filters_before_candidate_limits(self) -> None:
        from ragtime.tools import git_history  # inline-import: keep; only for server integration

        scope = self.scope("git")
        jobs = DocumentJobs(self)
        await jobs.publish(scope, "Checkout inventory")
        original = await self.active(scope)
        records = [SearchRecord(f"docs/{n:03}.txt", "Seagrass ordinary file", identifiers=("seagrass",)) for n in range(221)]
        records.append(
            SearchRecord(
                "git:commit:deadbeef",
                "Seagrass release approved",
                identifiers=("seagrass",),
                metadata={"type": "git_commit", "commit_hash": "deadbeef" * 5},
            )
        )
        async with await begin_index(self.store, scope, original.policy) as writer:
            await writer.stage(records)
            await writer.publish()

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        with (
            patch.object(git_history, "_find_git_repos", return_value=[(self.name, jobs.checkout)]),
            patch.object(git_history, "_run_git_command", side_effect=AssertionError("Unexpected fallback to Git")) as git,
        ):
            answer = await git_history.search_git_history(
                "search_commits", query="seagrass", index_name=self.name, k=5, available_repos=[self.name], reauthorize=allowed, mode="text"
            )
        git.assert_not_called()
        self.assertIn("Seagrass release approved", answer)
        self.assertIn("deadbeef", answer)
        self.assertNotIn("ordinary file", answer)

    @unittest.skipUnless(os.getenv(PACK), "Requires the pinned offline embedding pack")
    async def test_first_batch_failure_publishes_changed_text_and_unchanged_retry_repairs_real_faiss(self) -> None:
        from ragtime.indexer import vector_backends  # inline-import: keep; optional FAISS and server dependencies
        from ragtime.indexer.filesystem_service import FilesystemIndexerService  # inline-import: keep
        from tests.test_faiss_folder_refresh import build_locally  # inline-import: keep

        self.settings.search_mode = "hybrid"
        self.enterContext(patch.object(local, "_SERVER_ASSETS", Path(os.environ[PACK])))
        self.addAsyncCleanup(local.close_builtin_embeddings)
        self.enterContext(patch.object(vector_backends, "FAISS_INDEX_BASE_PATH", self.root / "indexes"))
        backend = vector_backends.FaissBackend()
        self.enterContext(patch.object(vector_backends, "_faiss_backend", backend))
        self.enterContext(patch.object(vector_backends, "prepare_faiss_artifact", build_locally))
        folder = self.root / "folder"
        folder.mkdir()
        file = folder / "manual.txt"
        file.write_text("Copperhill original", encoding="utf-8")
        config = FilesystemConnectionConfig(base_path=str(folder), index_name=self.name, search_mode="hybrid", vector_store_type=VectorStoreType.FAISS)
        tool = await self.db.toolconfig.create(
            data={"name": self.name, "toolType": ToolType.filesystem_indexer, "connectionConfig": Json(config.model_dump(mode="json"))}
        )
        self.addAsyncCleanup(self.db.toolconfig.delete, where={"id": tool.id})
        self.addAsyncCleanup(self.db.filesystemfilemetadata.delete_many, where={"indexName": self.name})
        scope = self.scope("filesystem", tool.id)
        indexer = FilesystemIndexerService()
        self.enterContext(patch.object(indexer, "_update_tool_config_last_indexed"))

        async def refresh() -> None:
            job = FilesystemIndexJob(id=uuid4().hex, tool_config_id=tool.id, index_name=self.name)
            await indexer._create_job(job)
            await indexer._process_index(job, config, False)
            self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        async def find(query: str, mode: str) -> list[str]:
            result = await search_server(query, scopes=[scope], index_names={scope: self.name}, reauthorize=allowed, mode=mode)
            return [hit.record.content.strip() for hit in result.hits]

        await refresh()
        self.assertTrue((backend._serving_index_path(self.name) / "index.faiss").is_file())
        self.assertEqual(await find("Copperhill", "semantic"), ["Copperhill original"])
        file.write_text("Silverdale replacement", encoding="utf-8")
        with patch.object(local.BuiltinEmbeddings, "aembed_documents", side_effect=RuntimeError("Fixture inference failed")) as failed:
            await refresh()
            failed.assert_awaited()
        self.assertFalse(await find("Copperhill", "text"))
        self.assertEqual(await find("Silverdale", "text"), ["Silverdale replacement"])
        self.assertFalse(await find("Copperhill", "semantic"))
        await refresh()
        self.assertTrue((backend._serving_index_path(self.name) / "index.faiss").is_file())
        self.assertEqual(await find("Silverdale", "semantic"), ["Silverdale replacement"])

    async def test_pdm_retains_deleted_incrementally_and_only_retires_on_successful_manual_full(self) -> None:
        from ragtime.indexer import pdm_service as pdm  # inline-import: keep; opt-in server job
        from ragtime.indexer.pdm_source import PdmDocumentRecord  # inline-import: keep

        scope = self.scope("pdm")
        name = f"pdm_{self.name}"
        config = {"host": "fixture.invalid", "user": "fixture", "password": "fixture", "database": self.name, "file_extensions": ["SLDASM"]}
        tool = await self.db.toolconfig.create(
            data={"id": scope.index_id, "name": self.name, "toolType": ToolType.solidworks_pdm, "connectionConfig": Json({"database": self.name})}
        )
        self.addAsyncCleanup(self.db.toolconfig.delete, where={"id": tool.id})
        self.addAsyncCleanup(self.db.pdmindexjob.delete_many, where={"toolConfigId": tool.id})
        self.addAsyncCleanup(pdm._delete_snapshot, self.db, name)
        indexer = pdm.PdmIndexerService()
        deleted = False
        record = PdmDocumentRecord(73, "Retainer.SLDASM", 4, ["\\Parts"], [], {}, [], False, True)

        def visible(settings: Any) -> list[PdmDocumentRecord]:
            return [record] if "SLDASM" in settings.file_extensions and not (deleted and settings.exclude_deleted) else []

        async def batches(*, config: Any, max_documents: int | None, **kwargs: Any) -> AsyncIterator[list[PdmDocumentRecord]]:
            if rows := visible(config)[:max_documents]:
                yield rows

        async def run(*, full: bool, expected: PdmIndexStatus = PdmIndexStatus.COMPLETED) -> None:
            job = PdmIndexJob(id=str(uuid4()), tool_config_id=tool.id, index_name=name)
            with patch.object(indexer, "_update_job"):
                await indexer._process_index(job, config, full_reindex=full)
            self.assertEqual(job.status, expected, job.error_message)

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        async def snapshot() -> tuple:
            page = await pdm.lookup_pdm_document_page(name, document_id=73, tool_config_id=tool.id, reauthorize=allowed)
            active = await self.active(scope)
            return active, page.items, await self.store.lookup(active, [("73", 0)])

        self.enterContext(patch.object(indexer, "_count_documents", side_effect=lambda settings: len(visible(settings))))
        self.enterContext(patch.object(indexer, "_get_variable_map", return_value={}))
        self.enterContext(patch.object(indexer, "extract_documents_batched", batches))
        await run(full=False)
        original = await snapshot()
        self.assertEqual(len(original[1]), 1)
        self.assertEqual(len(original[2]), 1)
        deleted = True
        await run(full=False)
        self.assertEqual(await snapshot(), original)
        promote = pdm._promote_snapshot

        async def interrupt(*args: Any, **kwargs: Any) -> None:
            await promote(*args, **kwargs)
            raise RuntimeError("Fixture interruption after PDM promotion")

        with patch.object(pdm, "_promote_snapshot", interrupt):
            await run(full=True, expected=PdmIndexStatus.FAILED)
        self.assertEqual(await snapshot(), original)
        await run(full=True)
        active, page, records = await snapshot()
        self.assertNotEqual(active, original[0])
        self.assertEqual((page, records), ([], []))
        for table in ("pdm_document_metadata", "pdm_document_state", "pdm_embeddings"):
            self.assertFalse(await self.db.query_raw(f"SELECT 1 FROM {table} WHERE index_name=$1 LIMIT 1", name))
