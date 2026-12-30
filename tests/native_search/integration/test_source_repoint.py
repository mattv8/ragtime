"""A tool repointed after extraction must not publish the previous source under its new identity."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import patch

from prisma import Json
from prisma.enums import ToolType

from ragtime.indexer.models import FilesystemConnectionConfig, OcrMode, TableSchemaInfo, VectorStoreType
from ragtime.search.contracts import SearchScope
from ragtime.search.storage import SearchStore
from tests.native_search.integration.database import DatabaseCase

_JOB_TABLES = {"filesystem": "filesystem_index_jobs", "schema": "schema_index_jobs", "pdm": "pdm_index_jobs"}
_CONNECTION = {"host": "fixture.invalid", "user": "fixture", "password": "fixture", "database": "original"}


class SourceRepointTests(DatabaseCase):
    async def create_tool(self, source: str, tool_type: ToolType, config: dict) -> SearchScope:
        await self.db.toolconfig.create(data={"id": self.name, "name": self.name, "toolType": tool_type, "connectionConfig": Json(config)})
        self.addAsyncCleanup(self.db.toolconfig.delete, where={"id": self.name})
        self.addAsyncCleanup(self.db.execute_raw, f"DELETE FROM {_JOB_TABLES[source]} WHERE tool_config_id=$1", self.name)
        return self.scope(source)

    def repoint(self, field: str, value: str) -> None:
        """Commit on a separate connection. Fail instead of waiting if publication already holds the tool."""
        import psycopg  # inline-import: keep; opt-in database tests only

        with psycopg.connect(self.url, options="-c lock_timeout=5s") as db:
            changed = db.execute(
                "UPDATE tool_configs SET connection_config = jsonb_set(connection_config, ARRAY[%s], to_jsonb(%s::text)) WHERE id = %s",
                (field, value, self.name),
            )
            self.assertEqual(changed.rowcount, 1)

    async def stored(self, scope: SearchScope) -> list[dict]:
        return await self.db.query_raw(
            """SELECT s.generation, s.pending_generation, f.path, f.staged, to_jsonb(r) AS record
               FROM native_search_scopes s JOIN native_search_files f ON f.scope_id = s.id LEFT JOIN native_search_records r ON r.file_id = f.id
               WHERE s.source = $1 AND s.index_id = $2 ORDER BY f.staged, f.path, r.ordinal""",
            scope.source,
            scope.index_id,
        )

    async def run_job(self, service: Any, trigger: Callable[[], Awaitable[Any]]) -> Any:
        job = await trigger()
        tasks = getattr(service, "_running_tasks", None) or getattr(service, "_active_tasks", {})
        self.assertIn(job.id, tasks)
        await tasks[job.id]
        return job

    async def check_refused(self, scope: SearchScope, service: Any, trigger: Callable[[], Awaitable[Any]], before: list[dict]) -> None:
        from ragtime.search.job_intent import JobIntentError  # inline-import: keep; server-only contract

        job = await self.run_job(service, trigger)
        self.assertEqual((job.status.value, job.error_message), ("failed", str(JobIntentError())))
        self.assertEqual(await self.stored(scope), before)
        rows = await self.db.query_raw(
            f"SELECT id::text AS id, status::text AS status, error_message FROM {_JOB_TABLES[scope.source]} WHERE tool_config_id=$1", self.name
        )
        by_id = {row["id"]: (row["status"], row["error_message"]) for row in rows}
        self.assertEqual(len(by_id), 2)
        self.assertEqual(by_id[job.id], ("failed", str(JobIntentError())))
        other_statuses = [status for row_id, (status, _) in by_id.items() if row_id != job.id]
        self.assertEqual(other_statuses, ["completed"])

    def repoint_at_store_publish(self, repointed: list[str]) -> Any:
        publish = SearchStore.publish

        async def repoint_first(store: SearchStore, *args: Any, **kwargs: Any) -> None:
            self.repoint("database", "replacement")
            repointed.append("replacement")
            await publish(store, *args, **kwargs)

        return patch.object(SearchStore, "publish", repoint_first)

    async def test_folder_repointed_before_publication_keeps_the_serving_index(self) -> None:
        from ragtime.indexer.filesystem_service import FilesystemIndexerService  # inline-import: keep

        folder, other = self.root / "folder", self.root / "other"
        folder.mkdir()
        other.mkdir()
        (folder / "manual.txt").write_text("Ridgecrest original", encoding="utf-8")
        config = FilesystemConnectionConfig(base_path=str(folder), index_name=self.name, vector_store_type=VectorStoreType.PGVECTOR, ocr_mode=OcrMode.DISABLED)
        scope = await self.create_tool("filesystem", ToolType.filesystem_indexer, config.model_dump(mode="json"))
        self.addAsyncCleanup(self.db.filesystemfilemetadata.delete_many, where={"indexName": self.name})
        service = FilesystemIndexerService()

        async def trigger() -> Any:
            return await service.trigger_index(self.name, config)

        async def inventory() -> list[dict]:
            return await self.db.query_raw("SELECT * FROM filesystem_file_metadata WHERE index_name=$1 ORDER BY file_path", self.name)

        first = await self.run_job(service, trigger)
        self.assertEqual(first.status.value, "completed", first.error_message)
        before, files = await self.stored(scope), await inventory()
        self.assertEqual([row["path"] for row in before], ["manual.txt"])
        (folder / "manual.txt").write_text("Woodland replacement", encoding="utf-8")
        case, repointed = self, []

        class RepointOnEntry(set):
            # The folder job marks itself as publishing just before it opens the transaction.
            def add(self, job_id: str) -> None:
                case.repoint("base_path", str(other))
                repointed.append(job_id)
                super().add(job_id)

        with patch.object(service, "_publishing", RepointOnEntry()):
            await self.check_refused(scope, service, trigger, before)
        self.assertEqual(len(repointed), 1)
        self.assertEqual(await inventory(), files)

    async def test_schema_repointed_before_publication_keeps_the_serving_index(self) -> None:
        from ragtime.indexer.schema_service import SchemaIndexerService  # inline-import: keep

        scope = await self.create_tool("schema", ToolType.postgres, _CONNECTION)
        service = SchemaIndexerService()
        self.enterContext(patch.object(service, "test_connection", return_value=(True, None)))
        assets, orders = (
            TableSchemaInfo(table_schema="fleet", table_name=name, full_name=f"fleet.{name}", columns=[{"name": "id", "type": "int"}])
            for name in ("assets", "orders")
        )

        async def trigger() -> Any:
            return await service.trigger_index(self.name, "postgres", _CONNECTION)

        with patch.object(service, "introspect_schema", return_value=[assets]):
            first = await self.run_job(service, trigger)
        self.assertEqual(first.status.value, "completed", first.error_message)
        before = await self.stored(scope)
        self.assertEqual(len(before), 1)
        repointed: list[str] = []
        with patch.object(service, "introspect_schema", return_value=[assets, orders]), self.repoint_at_store_publish(repointed):
            await self.check_refused(scope, service, trigger, before)
        self.assertEqual(len(repointed), 1)

    async def test_pdm_repointed_before_publication_keeps_the_serving_snapshot(self) -> None:
        from ragtime.indexer import pdm_service as pdm  # inline-import: keep
        from ragtime.indexer.pdm_source import PdmDocumentRecord  # inline-import: keep

        scope = await self.create_tool("pdm", ToolType.solidworks_pdm, _CONNECTION)
        name = f"pdm_{self.name}"
        self.addAsyncCleanup(pdm._delete_snapshot, self.db, name)
        service = pdm.PdmIndexerService()
        revision = 1

        async def batches(**_: Any) -> AsyncIterator[list[PdmDocumentRecord]]:
            yield [PdmDocumentRecord(73, "Clutch.SLDASM", revision, ["\\Gears"], [], {}, [], False, True)]

        self.enterContext(patch.object(service, "_count_documents", return_value=1))
        self.enterContext(patch.object(service, "_get_variable_map", return_value={}))
        self.enterContext(patch.object(service, "extract_documents_batched", batches))

        async def trigger() -> Any:
            return await service.trigger_index(self.name, _CONNECTION)

        async def snapshot() -> list[list[dict]]:
            tables = ("pdm_document_metadata", "pdm_document_state")
            return [await self.db.query_raw(f"SELECT to_jsonb(t) AS row FROM {table} t WHERE index_name=$1 ORDER BY t.document_id", name) for table in tables]

        first = await self.run_job(service, trigger)
        self.assertEqual(first.status.value, "completed", first.error_message)
        before, documents = await self.stored(scope), await snapshot()
        self.assertEqual(len(before), 1)
        self.assertEqual([len(rows) for rows in documents], [1, 1])
        revision = 2
        repointed: list[str] = []
        with self.repoint_at_store_publish(repointed):
            await self.check_refused(scope, service, trigger, before)
        self.assertEqual(len(repointed), 1)
        self.assertEqual(await snapshot(), documents)
