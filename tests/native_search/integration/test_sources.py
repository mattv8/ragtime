"""Use real ingestion jobs and query surfaces; substitute only external inputs and job notifications."""

from __future__ import annotations

import json
import os
import unittest
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from prisma import Json
from prisma.enums import ToolType

from ragtime.indexer.models import (
    FilesystemConnectionConfig,
    FilesystemIndexJob,
    FilesystemIndexStatus,
    OcrMode,
    PdmIndexJob,
    PdmIndexStatus,
    SchemaIndexJob,
    SchemaIndexStatus,
    TableSchemaInfo,
    VectorStoreType,
)
from ragtime.search.contracts import SearchScope
from ragtime.search.retrieval.server import search_documents, search_server
from tests.native_search.integration.database import PACK, AdapterCase
from tests.native_search.integration.documents import DocumentJobs


class TextSourceTests(AdapterCase):
    async def bind_tool(self, tool_type: ToolType, config: dict) -> None:
        await self.db.toolconfig.create(data={"id": self.name, "name": self.name, "toolType": tool_type, "connectionConfig": Json(config)})
        self.addAsyncCleanup(self.db.toolconfig.delete, where={"id": self.name})

    async def check_published(self, scope: SearchScope) -> None:
        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        active = await self.active(scope)
        self.assertEqual(active.policy.mode, self.mode)
        names = {scope: self.name} if scope.source == "filesystem" else {}
        result = await search_server("technical reference", mode="semantic", scopes=[scope], reauthorize=allowed, index_names=names)
        if self.mode == "hybrid":
            self.assertTrue(result.semantic_available)
            self.assertTrue(result.hits)
            self.assertEqual({(hit.scope, hit.channel) for hit in result.hits}, {(scope, "semantic")})
            self.assertFalse(await self.store.missing_embeddings(active))
        else:
            self.assertFalse(result.semantic_available)
            self.assertFalse(result.hits)

    async def test_upload_and_git_share_a_path_but_recheck_durable_access_at_delivery(self) -> None:
        from ragtime.mcp import tools  # inline-import: keep
        from ragtime.rag.components import RAGComponents  # inline-import: keep

        jobs = DocumentJobs(self)
        rag = RAGComponents()
        rag.is_ready = True
        rag._app_settings = self.settings.model_dump()
        metadata: list[dict] = []
        for source in ("upload", "git"):
            scope = self.scope(source, f"{self.name}_{source}")
            await jobs.publish(scope, f"Hightower {source} procedure")
            await self.check_published(scope)
            row = await self.db.indexmetadata.find_unique_or_raise(where={"name": scope.index_id})
            metadata.append(
                {
                    "id": row.id,
                    "name": row.name,
                    "source_type": row.sourceType,
                    "enabled": row.enabled,
                    "vector_store_type": row.vectorStoreType,
                    "search_mode": self.mode,
                    "semantic_available": self.mode == "hybrid",
                }
            )

        rag._index_metadata = metadata
        chat = rag._create_knowledge_search_tool()
        self.enterContext(patch.object(tools, "rag", rag))
        upload, git = metadata
        route = tools.McpRouteFilter([], selected_document_indexes=[upload["name"]], include_git_history=False)
        mcp = await tools.MCPToolAdapter()._create_knowledge_search_tool(route_filter=route)
        if mcp is None:
            self.fail("MCP did not advertise a published document index")

        async def query() -> list[dict]:
            payload = json.loads(await chat.ainvoke({"query": "Hightower", "mode": self.mode}))
            self.assertTrue(payload["ok"], payload["errors"])
            return payload["results"]

        hits = await query()
        self.assertCountEqual([hit["content"].strip() for hit in hits], ["Hightower git procedure", "Hightower upload procedure"])
        for hit in hits:
            self.assertIn("manual.txt", hit["source"])
            self.assertNotIn(str(self.root), hit["source"])
        selected = json.loads(await mcp.execute_fn(query="Hightower", mode=self.mode))
        self.assertEqual([hit["index_name"] for hit in selected["results"]], [upload["name"]])

        # Revoke the first scope while the second is being authorized. The caller's snapshot still permits both.
        async def revoke_upload(candidate: SearchScope) -> bool:
            if candidate.index_id == git["name"]:
                await self.db.indexmetadata.update(where={"id": upload["id"]}, data={"enabled": False})
            return candidate.index_id in (upload["name"], git["name"])

        live, errors = await search_documents("Hightower", metadata=metadata, dbs={}, reauthorize=revoke_upload, limit=5, max_chars_per_result=300)
        self.assertFalse(errors)
        self.assertEqual([hit["index_name"] for hit in live], [git["name"]])
        self.assertEqual([hit["index_name"] for hit in await query()], [git["name"]])
        self.assertFalse(json.loads(await mcp.execute_fn(query="Hightower", mode=self.mode))["results"])

    async def test_folder_delta_changes_only_edited_paths_and_removes_deleted_hits(self) -> None:
        from ragtime.indexer.filesystem_service import FilesystemIndexerService  # inline-import: keep; opt-in job
        from ragtime.tools.filesystem_indexer import search_filesystem_index  # inline-import: keep

        scope = self.scope("filesystem")
        await self.bind_tool(ToolType.filesystem_indexer, {"index_name": self.name})
        indexer = FilesystemIndexerService()
        self.enterContext(patch.object(indexer, "_update_tool_config_last_indexed"))
        self.addAsyncCleanup(self.db.filesystemfilemetadata.delete_many, where={"indexName": self.name})
        config = FilesystemConnectionConfig(
            base_path=str(self.root), index_name=self.name, search_mode=self.mode, vector_store_type=VectorStoreType.PGVECTOR, ocr_mode=OcrMode.DISABLED
        )

        async def run() -> FilesystemIndexJob:
            job = FilesystemIndexJob(id=uuid4().hex, tool_config_id=scope.index_id, index_name=config.index_name)
            await indexer._create_job(job)
            await indexer._process_index(job, config, full_reindex=False)
            self.assertEqual(job.status, FilesystemIndexStatus.COMPLETED, job.error_message)
            return job

        async def allowed(candidate: SearchScope) -> bool:
            return candidate == scope

        for name in ("same", "edit", "gone"):
            (self.root / f"{name}.txt").write_text(f"Ridgecrest {name}", encoding="utf-8")
        await run()
        original = await search_server("Ridgecrest", scopes=[scope], reauthorize=allowed, index_names={scope: config.index_name})
        self.assertEqual(len(original.hits), 3)
        (self.root / "edit.txt").write_text("Woodland replacement", encoding="utf-8")
        (self.root / "gone.txt").unlink()
        self.assertEqual((await run()).skipped_files, 1)
        await self.check_published(scope)

        async def query(term: str) -> str:
            return await search_filesystem_index(term, config.index_name, tool_config_id=scope.index_id, reauthorize=allowed, mode="text")

        retained = await query("Ridgecrest")
        self.assertIn("same.txt", retained)
        self.assertNotIn("edit.txt", retained)
        self.assertNotIn("gone.txt", retained)
        self.assertIn("edit.txt", await query("Woodland"))
        await self.db.toolconfig.update(where={"id": scope.index_id}, data={"enabled": False})
        self.assertNotIn("edit.txt", await query("Woodland"))

    async def test_schema_foreign_key_and_dropped_table_flow_through_search(self) -> None:
        from ragtime.indexer import schema_service as schema  # inline-import: keep; optional introspection backends

        scope = self.scope("schema")
        indexer = schema.SchemaIndexerService()
        self.enterContext(patch.object(indexer, "test_connection", return_value=(True, None)))
        self.enterContext(patch.object(indexer, "_update_job"))
        self.enterContext(patch.object(indexer, "_update_schema_hash"))
        job = SchemaIndexJob(id=uuid4().hex, tool_config_id=scope.index_id, index_name=f"schema_{self.name}")
        assets = TableSchemaInfo(table_schema="fleet", table_name="assets", full_name="fleet.assets", columns=[{"name": "id", "type": "int"}])
        orders = TableSchemaInfo(
            table_schema="fleet",
            table_name="maintenance",
            full_name="fleet.maintenance",
            columns=[{"name": "airframe_id", "type": "int"}],
            foreign_keys=[{"name": "airframe_link", "columns": ["airframe_id"], "references_table": "fleet.assets", "references_columns": ["id"]}],
        )

        async def authorized(candidate: SearchScope) -> bool:
            return candidate == scope

        for snapshot in ([assets, orders], [assets]):
            with patch.object(indexer, "introspect_schema", return_value=snapshot):
                await indexer._process_index(job, "postgres", {}, False)
            self.assertEqual(job.status, SchemaIndexStatus.COMPLETED, job.error_message)
            await self.check_published(scope)
            result = await schema.search_schema_index("airframe_id", job.index_name, tool_config_id=scope.index_id, reauthorize=authorized, mode="text")
            self.assertEqual("fleet.maintenance" in result, orders in snapshot)
            self.assertEqual("fleet.assets(id)" in result, orders in snapshot)

    async def test_pdm_snapshot_search_binds_configuration_and_revision_to_the_serving_vault(self) -> None:
        from ragtime.indexer import pdm_service as pdm  # inline-import: keep; external source adapter
        from ragtime.indexer.pdm_source import PdmConfigurationRef, PdmDocumentRecord  # inline-import: keep

        scope = self.scope("pdm")
        indexer = pdm.PdmIndexerService()
        job = PdmIndexJob(id=uuid4().hex, tool_config_id=scope.index_id, index_name=f"pdm_{self.name}")
        snapshot = PdmDocumentRecord(73, "Clutch.SLDASM", 9, ["\\Gears"], [PdmConfigurationRef(1, "Tungsten")], {}, [], False, True)
        config = {"host": "fixture.invalid", "user": "fixture", "password": "fixture", "database": self.name}
        await self.bind_tool(ToolType.solidworks_pdm, {"database": self.name})

        async def batches(**kwargs: Any) -> AsyncIterator[list[PdmDocumentRecord]]:
            yield [snapshot]

        async def authorized(candidate: SearchScope) -> bool:
            return candidate == scope

        self.addAsyncCleanup(pdm._delete_snapshot, self.db, job.index_name)
        with (
            patch.object(indexer, "_update_job"),
            patch.object(indexer, "_count_documents", return_value=1),
            patch.object(indexer, "_get_variable_map", return_value={}),
            patch.object(indexer, "extract_documents_batched", batches),
        ):
            await indexer._process_index(job, config, False)
        self.assertEqual(job.status, PdmIndexStatus.COMPLETED, job.error_message)
        await self.check_published(scope)
        result = await pdm.search_pdm_documents("Tungsten", job.index_name, tool_config_id=scope.index_id, reauthorize=authorized)
        self.assertEqual([(item["document_id"], item["revision"]) for item in result.items], [(73, 9)])
        await self.db.toolconfig.update(where={"id": scope.index_id}, data={"connectionConfig": Json({"database": "another_vault"})})
        denied = await pdm.search_pdm_index("Tungsten", job.index_name, tool_config_id=scope.index_id, reauthorize=authorized)
        self.assertNotIn("Clutch.SLDASM", denied)

    async def test_workspace_viewer_isolates_identical_paths_and_rechecks_mounts_and_membership(self) -> None:
        from ragtime.userspace.workspace_code_index_service import WorkspaceCodeIndexService  # inline-import: keep; opt-in job

        mounts: list[str] = []

        async def list_mounts(_: str) -> list[str]:
            return mounts

        provider = SimpleNamespace(_workspace_files_dir=lambda key: self.root / key, _list_workspace_mount_target_repo_paths=list_mounts)
        indexer = WorkspaceCodeIndexService(userspace_service=provider)
        owner = await self.db.user.create(data={"username": self.name})
        self.addAsyncCleanup(self.db.user.delete, where={"id": owner.id})
        first, second = self.name + "_a", self.name + "_b"
        for key, marker in ((first, "azurite"), (second, "hematite")):
            await self.db.workspace.create(data={"id": key, "ownerUserId": owner.id, "name": key})
            scope = self.scope("userspace", key)
            self.addAsyncCleanup(self.db.filesystemfilemetadata.delete_many, where={"indexName": indexer.index_name_for_workspace(key)})
            folder = self.root / key / "src"
            folder.mkdir(parents=True)
            (folder / "report.py").write_text(f"def check_ore():\n    return '{marker}'\n", encoding="utf-8")
            await indexer.reindex_workspace(key, search_mode=self.mode)
            await self.check_published(scope)

        allowed = {first}

        async def authorize(scope: SearchScope) -> bool:
            return scope.source == "userspace" and scope.index_id in allowed

        async def view(key: str) -> list[dict]:
            result = await indexer.search_workspace_code_read_only(workspace_id=key, query="check_ore", mode="text", reauthorize=authorize)
            return result["results"]

        self.assertFalse(await view(second))
        allowed.add(second)
        for key, marker in ((first, "azurite"), (second, "hematite")):
            (hit,) = await view(key)
            self.assertEqual(hit["path"], "src/report.py")
            self.assertIn(marker, hit["snippet"])
        allowed.remove(second)
        self.assertFalse(await view(second))
        mounts.append("src")
        self.assertFalse(await view(first))


@unittest.skipUnless(os.getenv(PACK), "Requires the pinned offline embedding pack")
class HybridSourceTests(TextSourceTests):
    mode = "hybrid"
