"""Local document inputs with durable job creation, publication and retry."""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

from ragtime.indexer.models import IndexConfig, IndexJob, IndexStatus, VectorStoreType
from ragtime.search.contracts import SearchScope
from tests.native_search.integration.database import DatabaseCase


def archive(text: str) -> io.BytesIO:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        bundle.writestr("manual.txt", text)
        bundle.writestr(".env.local", "Hightower excluded fixture")
    data.seek(0)
    return data


class DocumentJobs:
    def __init__(self, case: DatabaseCase) -> None:
        from ragtime.indexer import service  # inline-import: keep; creates a server-side data root

        self.case = case
        self.service = service
        self.spool = case.root / "spool"
        case.enterContext(patch.object(service, "UPLOAD_TMP_DIR", self.spool))
        case.enterContext(patch.object(service, "subprocess", SimpleNamespace(check_output=lambda *args, **kwargs: "ab12cd34\n")))
        self.indexer = service.IndexerService(str(case.root / "indexes"))
        case.enterContext(patch.object(self.indexer, "_maybe_reinitialize_rag"))
        case.enterContext(patch.object(self.indexer, "_process_git", self._index_checkout))
        self.checkout = case.root / "checkout"
        self.checkout.mkdir()

    def track(self, name: str) -> None:
        case = self.case
        case.addAsyncCleanup(case.db.indexconfig.delete_many, where={"name": name})
        case.addAsyncCleanup(case.db.indexmetadata.delete_many, where={"name": name})
        case.addAsyncCleanup(case.db.execute_raw, "DELETE FROM filesystem_embeddings WHERE index_name=$1", name)

    def config(self, name: str) -> IndexConfig:
        return IndexConfig(
            name=name,
            description="Offline manual",
            search_mode=self.case.settings.search_mode,
            vector_store_type=VectorStoreType.PGVECTOR,
            git_history_depth=1,
        )

    async def _index_checkout(self, job: IndexJob) -> None:
        # Supply an already checked-out tree in place of cloning or fetching Git history.
        await self.indexer._create_faiss_index(job, self.checkout)
        job.status = IndexStatus.COMPLETED
        await self.service.repository.update_job(job)

    async def finish(self, job: IndexJob) -> None:
        task = self.indexer._processing_tasks[job.id]
        await task
        self.indexer._processing_tasks.pop(job.id, None)
        self.indexer._active_jobs.pop(job.id, None)
        self.case.assertEqual(job.status, IndexStatus.COMPLETED, job.error_message)

    async def publish(self, scope: SearchScope, text: str) -> IndexJob:
        self.track(scope.index_id)
        config = self.config(scope.index_id)
        if scope.source == "upload":
            job = await self.indexer.create_index_from_upload(archive(text), "manual.zip", config)
        else:
            self.case.assertEqual(scope.source, "git")
            (self.checkout / "manual.txt").write_text(text, encoding="utf-8")
            (self.checkout / ".env.local").write_text("Hightower excluded fixture", encoding="utf-8")
            job = await self.indexer.create_index_from_git("https://fixture.invalid/manual.git", "main", config)
        await self.finish(job)
        return job
