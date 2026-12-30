"""Real workspace owner grants must not follow a recycled public index name."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from prisma.enums import PdmIndexStatus as PrismaPdmIndexStatus
from prisma.enums import SchemaIndexStatus as PrismaSchemaIndexStatus
from prisma.enums import ToolAccessLevel as PrismaToolAccessLevel

from ragtime.indexer.models import ToolConfig
from ragtime.indexer.models import ToolType as ModelToolType
from ragtime.search.contracts import SearchPolicy, SearchRecord
from ragtime.search.ownership import IndexOwnershipError
from tests.native_search.integration.database import AdapterCase
from tests.native_search.integration.documents import DocumentJobs


class GrantIdentityTests(AdapterCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from ragtime.userspace import development_service as development  # inline-import: keep; opt-in workspace services
        from ragtime.userspace.development_access import DevelopmentPrincipal  # inline-import: keep

        owner = await self.db.user.create(data={"username": self.name})
        self.addAsyncCleanup(self.db.user.delete, where={"id": owner.id})
        self.workspace = str(uuid4())
        await self.db.workspace.create(data={"id": self.workspace, "ownerUserId": owner.id, "name": self.name})
        self.addAsyncCleanup(self.db.workspace.delete, where={"id": self.workspace})
        self.principal = DevelopmentPrincipal(user_id=owner.id, is_admin=False, auth_source="user")
        self.development = development
        self.reader = development.DevelopmentService()
        self.enterContext(patch.object(development.userspace_service, "_sync_runtime_bootstrap_config"))
        self.enterContext(patch.object(self.reader, "_audit_operation"))
        self.jobs = DocumentJobs(self)
        self.source = self.scope("upload")
        await self.jobs.publish(self.source, "Lakeside original")
        self.original_grant = await self.issue()
        self.assertIn("Lakeside original", await self.search(self.name))

    async def issue(self) -> str:
        await self.reader._execute_unprotected(self.principal, self.workspace, "index_grant_create", {"index_name": self.name})
        row = await self.db.workspaceindexgrant.find_unique_or_raise(where={"workspaceId_indexName": {"workspaceId": self.workspace, "indexName": self.name}})
        return row.id

    async def search(self, name: str) -> str:
        response = await self.reader._execute_unprotected(self.principal, self.workspace, "index_search", {"index_name": name, "query": "Lakeside"})
        return response["result"]

    async def check_regrant_required(self) -> None:
        self.assertIsNone(
            await self.db.workspaceindexgrant.find_unique(where={"workspaceId_indexName": {"workspaceId": self.workspace, "indexName": self.name}})
        )
        current = self.development.DevelopmentService()
        resources = await current._resources(self.principal, self.workspace)
        self.assertNotIn(self.name, {item["name"] for item in resources["indexes"]})
        for reader in (self.reader, current):
            with self.assertRaises(HTTPException) as denied:
                await reader._execute_unprotected(self.principal, self.workspace, "index_search", {"index_name": self.name, "query": "Lakeside"})
            self.assertEqual(denied.exception.status_code, 403)
        self.assertNotEqual(await self.issue(), self.original_grant)
        result = await self.search(self.name)
        self.assertIn("Lakeside replacement", result)
        self.assertNotIn("Lakeside original", result)

    async def test_rename_moves_the_grant_without_granting_a_git_replacement(self) -> None:
        moved = self.scope("upload", self.name + "_renamed")
        self.jobs.track(moved.index_id)
        self.assertTrue(await self.jobs.service.repository.rename_index(self.name, moved.index_id))
        self.assertIn("Lakeside original", await self.search(moved.index_id))
        await self.jobs.publish(self.scope("git"), "Lakeside replacement")
        await self.check_regrant_required()
        self.assertIn("Lakeside original", await self.search(moved.index_id))

    async def test_replacement_before_delivery_revokes_the_read_even_for_the_same_source_type(self) -> None:
        original_search = self.development.search_documents
        original = await self.db.indexmetadata.find_unique_or_raise(where={"name": self.name})

        async def replace_after_read(*args: Any, **kwargs: Any) -> Any:
            rows, issues = await original_search(*args, **kwargs)
            self.assertIn("Lakeside original", rows[0]["content"])
            self.assertTrue(await self.jobs.indexer.delete_index(self.name))
            await self.jobs.publish(self.source, "Lakeside replacement")
            return rows, issues

        with patch.object(self.development, "search_documents", replace_after_read), self.assertRaises(HTTPException) as denied:
            await self.search(self.name)
        self.assertEqual(denied.exception.status_code, 403)
        replacement = await self.db.indexmetadata.find_unique_or_raise(where={"name": self.name})
        self.assertNotEqual(original.id, replacement.id)
        await self.check_regrant_required()

    async def test_replacement_between_grant_selection_and_commit_requires_a_fresh_request(self) -> None:
        await self.reader._execute_unprotected(self.principal, self.workspace, "index_grant_delete", {"index_name": self.name})
        resolve = self.reader._bound_index
        replaced = False

        async def replace_after_selection(db: Any, name: str) -> Any:
            nonlocal replaced
            original = await resolve(db, name)
            if not replaced:
                replaced = True
                self.assertTrue(await self.jobs.indexer.delete_index(self.name))
                await self.jobs.publish(self.source, "Lakeside replacement")
            return original

        with patch.object(self.reader, "_bound_index", replace_after_selection), self.assertRaises(HTTPException) as conflict:
            await self.issue()
        self.assertEqual(conflict.exception.status_code, 409)
        self.assertTrue(replaced)
        await self.check_regrant_required()

    async def test_schema_and_pdm_tool_grant_rename_delete_and_active_job_guards(self) -> None:
        from ragtime.indexer import routes  # inline-import: keep; opt-in server only

        repository = self.jobs.service.repository
        cases = (
            (ModelToolType.POSTGRES, "schema", "schema", {"host": "fixture.invalid", "database": "sales", "schema_index_enabled": True}),
            (ModelToolType.SOLIDWORKS_PDM, "pdm", "pdm", {"host": "fixture.invalid", "database": "vault"}),
        )
        for tool_type, source, prefix, connection_config in cases:
            with self.subTest(source=source):
                initial_name = f"{self.name}_{prefix}1"
                renamed_name = f"{self.name}_{prefix}2"
                old_index = f"{prefix}_{initial_name}"
                new_index = f"{prefix}_{renamed_name}"

                def register_tool_cleanups(tool_source: str, tool_id: str, index_names: tuple[str, ...]) -> None:
                    self.addAsyncCleanup(self.db.toolconfig.delete_many, where={"id": tool_id})
                    if tool_source == "schema":
                        self.addAsyncCleanup(self.db.schemaindexjob.delete_many, where={"toolConfigId": tool_id})
                        for idx_name in index_names:
                            self.addAsyncCleanup(self.db.execute_raw, "DELETE FROM schema_embeddings WHERE index_name = $1", idx_name)
                    else:
                        self.addAsyncCleanup(self.db.pdmindexjob.delete_many, where={"toolConfigId": tool_id})
                        for table in ("pdm_embeddings", "pdm_document_metadata", "pdm_document_state"):
                            for idx_name in index_names:
                                self.addAsyncCleanup(self.db.execute_raw, f"DELETE FROM {table} WHERE index_name = $1", idx_name)

                async def create_job(tool_source: str, tool_id: str, index_name: str, *, active: bool) -> str:
                    job_id = str(uuid4())
                    if tool_source == "schema":
                        status = PrismaSchemaIndexStatus.indexing if active else PrismaSchemaIndexStatus.completed
                        await self.db.schemaindexjob.create(data={"id": job_id, "toolConfigId": tool_id, "indexName": index_name, "status": status})
                    else:
                        status_pdm = PrismaPdmIndexStatus.indexing if active else PrismaPdmIndexStatus.completed
                        await self.db.pdmindexjob.create(data={"id": job_id, "toolConfigId": tool_id, "indexName": index_name, "status": status_pdm})
                    return job_id

                async def count_rows(table: str, index_name: str) -> int:
                    rows = await self.db.query_raw(f"SELECT count(*)::int AS total FROM {table} WHERE index_name = $1", index_name)
                    return int(rows[0]["total"])

                async def grant_row(index_name: str) -> Any:
                    return await self.db.workspaceindexgrant.find_unique(
                        where={"workspaceId_indexName": {"workspaceId": self.workspace, "indexName": index_name}}
                    )

                tool = await repository.create_tool_config(ToolConfig(name=initial_name, tool_type=tool_type, connection_config=connection_config))
                if tool.id is None:
                    self.fail("Created tool has no id")
                tool_id = tool.id
                register_tool_cleanups(source, tool_id, (old_index, new_index, f"{prefix}_{tool_id}"))
                await self.db.toolaccesspolicy.create(
                    data={"toolConfigId": tool_id, "defaultWorkspaceAccess": PrismaToolAccessLevel.read},
                )
                scope = self.scope(source, tool_id)
                generation = await self.store.begin(scope, SearchPolicy("text", "", "", 0, "pgvector"))
                await self.store.stage(generation, [SearchRecord("entry", f"Lakeside {source} record")])
                await self.store.publish(generation)
                await create_job(source, tool_id, old_index, active=False)

                artifact_tables: tuple[str, ...]
                if source == "schema":
                    await self.db.execute_raw(
                        "INSERT INTO schema_embeddings (index_name, table_name, table_schema, content) VALUES ($1, 'public.items', 'public', 'items')",
                        old_index,
                    )
                    artifact_tables = ("schema_embeddings",)
                    job_table = "schema_index_jobs"
                else:
                    await self.db.execute_raw(
                        "INSERT INTO pdm_embeddings (index_name, document_id, document_type, content, filename) "
                        "VALUES ($1, 73, 'SLDASM', 'Clutch', 'Clutch.SLDASM')",
                        old_index,
                    )
                    await self.db.execute_raw(
                        "INSERT INTO pdm_document_metadata (index_name, document_id, filename, revision_no, metadata_hash) "
                        "VALUES ($1, 73, 'Clutch.SLDASM', 1, 'hash1')",
                        old_index,
                    )
                    await self.db.execute_raw(
                        "INSERT INTO pdm_document_state (index_name, document_id, filename, target_revision, metadata_hash) "
                        "VALUES ($1, 73, 'Clutch.SLDASM', 1, 'hash1')",
                        old_index,
                    )
                    artifact_tables = ("pdm_embeddings", "pdm_document_metadata", "pdm_document_state")
                    job_table = "pdm_index_jobs"

                await self.reader._execute_unprotected(self.principal, self.workspace, "index_grant_create", {"index_name": old_index})
                original_grant = await grant_row(old_index)
                if original_grant is None:
                    self.fail("Expected grant row after index_grant_create")

                # Active-job guards block both rename and delete without altering state.
                active_job_id = await create_job(source, tool_id, old_index, active=True)
                with self.assertRaises(IndexOwnershipError):
                    await repository.rename_tool_config(tool_id, renamed_name)
                with (
                    patch.object(routes.rag, "initialize"),
                    patch.object(routes, "invalidate_settings_cache"),
                    patch.object(routes, "notify_tools_changed"),
                    self.assertRaises(HTTPException) as denied,
                ):
                    await routes.delete_tool_config(tool_id, cast(Any, object()), None, None)
                self.assertEqual(denied.exception.status_code, 409)
                self.assertIsInstance(denied.exception.__cause__, IndexOwnershipError)
                still_there = await self.db.toolconfig.find_unique_or_raise(where={"id": tool_id})
                self.assertEqual(still_there.name, initial_name)
                self.assertIsNotNone(await grant_row(old_index))
                self.assertIsNotNone(await self.store.active(scope))
                for table in (*artifact_tables, job_table):
                    self.assertGreaterEqual(await count_rows(table, old_index), 1, table)

                if source == "schema":
                    await self.db.schemaindexjob.delete(where={"id": active_job_id})
                else:
                    await self.db.pdmindexjob.delete(where={"id": active_job_id})

                # Idle rename moves grants, artifacts, and jobs atomically.
                renamed, counts = await repository.rename_tool_config(tool_id, renamed_name)
                if renamed is None:
                    self.fail("Expected renamed tool config")
                self.assertEqual(renamed.name, renamed_name)
                for table in artifact_tables:
                    self.assertEqual(counts[table], 1, table)
                    self.assertEqual(await count_rows(table, old_index), 0, table)
                    self.assertEqual(await count_rows(table, new_index), 1, table)
                self.assertGreaterEqual(counts[job_table], 1)
                self.assertEqual(await count_rows(job_table, old_index), 0)
                self.assertGreaterEqual(await count_rows(job_table, new_index), 1)
                self.assertIsNone(await grant_row(old_index))
                moved_grant = await grant_row(new_index)
                if moved_grant is None:
                    self.fail("Expected grant to move to renamed index")
                self.assertEqual(moved_grant.id, original_grant.id)
                renamed_resources = await self.development.DevelopmentService()._resources(self.principal, self.workspace)
                self.assertIn(new_index, {item["name"] for item in renamed_resources["indexes"]})
                await self.db.workspaceindexgrant.create(
                    data={"workspaceId": self.workspace, "indexName": f"{prefix}_{tool_id}", "createdById": self.principal.user_id},
                )

                # Idle delete retires grants and removes scopes, artifacts, jobs, and tool row.
                with (
                    patch.object(routes.rag, "initialize"),
                    patch.object(routes, "invalidate_settings_cache"),
                    patch.object(routes, "notify_tools_changed"),
                ):
                    response = await routes.delete_tool_config(tool_id, cast(Any, object()), None, None)
                self.assertEqual(response, {"message": "Tool configuration deleted"})
                self.assertIsNone(await self.db.toolconfig.find_unique(where={"id": tool_id}))
                self.assertIsNone(await grant_row(new_index))
                self.assertIsNone(await grant_row(f"{prefix}_{tool_id}"))
                self.assertIsNone(await self.store.active(scope))
                for table in (*artifact_tables, job_table):
                    self.assertEqual(await count_rows(table, new_index), 0, table)

                # Recreating a new tool with the same name must not inherit the old grant.
                recreated = await repository.create_tool_config(ToolConfig(name=renamed_name, tool_type=tool_type, connection_config=connection_config))
                if recreated.id is None:
                    self.fail("Recreated tool has no id")
                self.assertNotEqual(recreated.id, tool_id)
                register_tool_cleanups(source, recreated.id, (new_index, f"{prefix}_{recreated.id}"))
                await self.db.toolaccesspolicy.create(
                    data={"toolConfigId": recreated.id, "defaultWorkspaceAccess": PrismaToolAccessLevel.read},
                )
                await create_job(source, recreated.id, new_index, active=False)
                self.assertIsNone(await grant_row(new_index))
                fresh_reader = self.development.DevelopmentService()
                resources = await fresh_reader._resources(self.principal, self.workspace)
                self.assertNotIn(new_index, {item["name"] for item in resources["indexes"]})
                with self.assertRaises(HTTPException) as forbidden:
                    await fresh_reader._execute_unprotected(self.principal, self.workspace, "index_search", {"index_name": new_index, "query": "Lakeside"})
                self.assertEqual(forbidden.exception.status_code, 403)
