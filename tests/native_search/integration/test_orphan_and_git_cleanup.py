"""Real-PostgreSQL checks for orphan discovery, unknown-source deletion and Git repo cleanup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from prisma import Json
from prisma.enums import IndexStatus as PrismaIndexStatus
from prisma.enums import ToolType as PrismaToolType
from prisma.enums import VectorStoreType as PrismaVectorStoreType

from ragtime.search.contracts import SearchPolicy
from ragtime.search.ownership import IndexOwnershipError
from tests.native_search.integration.database import DatabaseCase
from tests.native_search.integration.documents import DocumentJobs


class OrphanAndGitCleanupTests(DatabaseCase):
    def _make_faiss_dir(self, base: Path, name: str, metadata: dict[str, Any] | None) -> Path:
        target = base / name
        target.mkdir(parents=True)
        (target / "index.faiss").write_bytes(b"faiss")
        (target / "index.pkl").write_bytes(b"pkl")
        if metadata is not None:
            (target / ".metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return target

    def _make_git_dir(self, base: Path, name: str) -> Path:
        repo = base / name / ".git_repo"
        repo.mkdir(parents=True)
        (repo / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        return repo

    async def _seed_active_job(self, name: str, source_type: str) -> None:
        config = await self.db.indexconfig.create(data={"name": name})
        self.addAsyncCleanup(self.db.indexconfig.delete_many, where={"id": config.id})
        await self.db.indexjob.create(
            data={
                "id": uuid4().hex,
                "name": name,
                "status": PrismaIndexStatus.processing,
                "sourceType": source_type,
                "configId": config.id,
            }
        )

    async def test_discover_orphan_indexes_skips_dot_unknown_and_conflicting_dirs(self) -> None:
        jobs = DocumentJobs(self)
        indexer = jobs.indexer
        base = indexer.index_base_path
        no_meta = f"{self.name}_no_meta"
        unknown_name = f"{self.name}_unknown"
        conflict_name = f"{self.name}_conflict"
        valid_name = f"{self.name}_valid"

        self._make_faiss_dir(base, ".deleted-leftover", {"source_type": "upload"})
        self._make_faiss_dir(base, no_meta, None)
        self._make_faiss_dir(base, unknown_name, {"source_type": "unknown"})
        self._make_faiss_dir(base, conflict_name, {"source_type": "upload"})
        self._make_faiss_dir(base, valid_name, {"source_type": "git", "source": "https://fixture.invalid/orphan.git", "description": "Recovered git"})

        await self.db.toolconfig.create(
            data={
                "id": conflict_name,
                "name": conflict_name,
                "toolType": PrismaToolType.filesystem_indexer,
                "connectionConfig": Json({"index_name": conflict_name, "vector_store_type": "pgvector"}),
            }
        )
        self.addAsyncCleanup(self.db.toolconfig.delete_many, where={"id": conflict_name})
        jobs.track(valid_name)

        discovered = await indexer.discover_orphan_indexes()
        self.assertEqual(discovered, 1)

        registered = await self.db.indexmetadata.find_unique_or_raise(where={"name": valid_name})
        self.assertEqual(registered.sourceType, "git")
        for skipped in (".deleted-leftover", no_meta, unknown_name, conflict_name):
            self.assertIsNone(await self.db.indexmetadata.find_unique(where={"name": skipped}), skipped)

    async def test_unknown_document_delete_cleans_idle_rows_and_rejects_conflicts(self) -> None:
        jobs = DocumentJobs(self)
        indexer = jobs.indexer
        repository = jobs.service.repository

        owner = await self.db.user.create(data={"username": self.name})
        self.addAsyncCleanup(self.db.user.delete_many, where={"id": owner.id})
        workspace_id = str(uuid4())
        await self.db.workspace.create(data={"id": workspace_id, "ownerUserId": owner.id, "name": self.name})
        self.addAsyncCleanup(self.db.workspace.delete_many, where={"id": workspace_id})

        async def seed_unknown(name: str, alias: str) -> Path:
            jobs.track(name)
            directory = indexer.index_base_path / name
            directory.mkdir(parents=True)
            (directory / "index.faiss").write_bytes(b"faiss")
            await self.db.indexmetadata.create(
                data={
                    "name": name,
                    "displayName": alias,
                    "sourceType": "unknown",
                    "path": str(directory),
                    "vectorStoreType": PrismaVectorStoreType.pgvector,
                }
            )
            for grant_name in (name, alias):
                await self.db.workspaceindexgrant.create(
                    data={"workspaceId": workspace_id, "indexName": grant_name, "createdById": owner.id},
                )
            await self.db.execute_raw(
                "INSERT INTO filesystem_embeddings (id, index_name, file_path, chunk_index, content) VALUES ($1, $2, 'legacy.txt', 0, 'legacy chunk')",
                uuid4().hex,
                name,
            )
            return directory

        async def grants_for(name: str, alias: str) -> list[dict[str, Any]]:
            return await self.db.query_raw(
                "SELECT index_name FROM workspace_index_grants WHERE workspace_id = $1 AND index_name IN ($2, $3)",
                workspace_id,
                name,
                alias,
            )

        async def vectors_for(name: str) -> list[dict[str, Any]]:
            return await self.db.query_raw("SELECT id FROM filesystem_embeddings WHERE index_name = $1", name)

        # Idle delete via IndexerService.delete_index removes rows, grants, vectors, and directory.
        service_name, service_alias = f"{self.name}_svc", f"{self.name}_svc_alias"
        service_dir = await seed_unknown(service_name, service_alias)
        self.assertTrue(await indexer.delete_index(service_name))
        self.assertIsNone(await self.db.indexmetadata.find_unique(where={"name": service_name}))
        self.assertEqual(await grants_for(service_name, service_alias), [])
        self.assertEqual(await vectors_for(service_name), [])
        self.assertFalse(service_dir.exists())
        self.assertEqual(list(indexer.index_base_path.glob(".deleted-*")), [])

        # Idle delete via repository.delete_index_metadata retires grants and deletes metadata and vectors.
        repo_name, repo_alias = f"{self.name}_repo", f"{self.name}_repo_alias"
        await seed_unknown(repo_name, repo_alias)
        self.assertTrue(await repository.delete_index_metadata(repo_name))
        self.assertIsNone(await self.db.indexmetadata.find_unique(where={"name": repo_name}))
        self.assertEqual(await grants_for(repo_name, repo_alias), [])
        self.assertEqual(await vectors_for(repo_name), [])

        # Conflicts (rival owner, active job, folder inventory) refuse both entry points cleanly.
        for kind in ("rival_owner", "active_job", "folder_inventory"):
            with self.subTest(conflict=kind):
                name, alias = f"{self.name}_{kind}", f"{self.name}_{kind}_alias"
                directory = await seed_unknown(name, alias)
                if kind == "rival_owner":
                    tool_id = f"{name}_tool"
                    await self.db.toolconfig.create(
                        data={
                            "id": tool_id,
                            "name": tool_id,
                            "toolType": PrismaToolType.filesystem_indexer,
                            "connectionConfig": Json({"index_name": name}),
                        }
                    )
                    self.addAsyncCleanup(self.db.toolconfig.delete_many, where={"id": tool_id})
                elif kind == "active_job":
                    await self._seed_active_job(name, "upload")
                else:
                    await self.db.filesystemfilemetadata.create(
                        data={"indexName": name, "filePath": "notes.txt", "fileHash": "abc123", "fileSize": 12},
                    )
                    self.addAsyncCleanup(self.db.filesystemfilemetadata.delete_many, where={"indexName": name})

                with self.assertRaises(IndexOwnershipError):
                    await indexer.delete_index(name)
                with self.assertRaises(IndexOwnershipError):
                    await repository.delete_index_metadata(name)

                self.assertIsNotNone(await self.db.indexmetadata.find_unique(where={"name": name}))
                self.assertEqual(len(await grants_for(name, alias)), 2)
                self.assertEqual(len(await vectors_for(name)), 1)
                self.assertTrue(directory.is_dir())

    async def test_cleanup_orphaned_git_repos_preserves_live_git_indexes_and_cleans_aborted_clones(self) -> None:
        jobs = DocumentJobs(self)
        indexer = jobs.indexer
        base = indexer.index_base_path

        text_git = f"{self.name}_text"
        builtin_pgvector_git = f"{self.name}_builtin_pg"
        external_pgvector_git = f"{self.name}_external_pg"
        degraded_faiss_git = f"{self.name}_degraded_faiss"
        active_job_git = f"{self.name}_active"
        deleted_dir = ".deleted-leftover"
        aborted_empty_meta = f"{self.name}_aborted_empty"
        aborted_no_meta = f"{self.name}_aborted_none"

        for name in (
            text_git,
            builtin_pgvector_git,
            external_pgvector_git,
            degraded_faiss_git,
            active_job_git,
            deleted_dir,
            aborted_empty_meta,
            aborted_no_meta,
        ):
            self._make_git_dir(base, name)

        async def seed_git_metadata(
            name: str,
            *,
            backend: PrismaVectorStoreType,
            docs: int,
            chunks: int,
            snapshot: dict[str, Any],
            policy: SearchPolicy | None,
        ) -> None:
            jobs.track(name)
            await self.db.indexmetadata.create(
                data={
                    "name": name,
                    "sourceType": "git",
                    "source": "https://fixture.invalid/repo.git",
                    "gitBranch": "main",
                    "path": str(base / name),
                    "vectorStoreType": backend,
                    "documentCount": docs,
                    "chunkCount": chunks,
                    "configSnapshot": Json(snapshot),
                }
            )
            if policy is not None:
                scope = self.scope("git", name)
                generation = await self.store.begin(scope, policy)
                await self.store.publish(generation)

        await seed_git_metadata(
            text_git,
            backend=PrismaVectorStoreType.pgvector,
            docs=1,
            chunks=2,
            snapshot={"search_mode": "text"},
            policy=SearchPolicy("text", "", "", 0, "pgvector"),
        )
        await seed_git_metadata(
            builtin_pgvector_git,
            backend=PrismaVectorStoreType.pgvector,
            docs=1,
            chunks=3,
            snapshot={"search_mode": "hybrid"},
            policy=SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "pack"),
        )
        await seed_git_metadata(
            external_pgvector_git,
            backend=PrismaVectorStoreType.pgvector,
            docs=2,
            chunks=4,
            snapshot={"search_mode": "hybrid"},
            policy=None,
        )
        await seed_git_metadata(
            degraded_faiss_git,
            backend=PrismaVectorStoreType.faiss,
            docs=0,
            chunks=0,
            snapshot={"search_mode": "hybrid", "semantic_available": False},
            policy=SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss", "pack"),
        )
        await seed_git_metadata(
            aborted_empty_meta,
            backend=PrismaVectorStoreType.faiss,
            docs=0,
            chunks=0,
            snapshot={"search_mode": "text"},
            policy=None,
        )
        await self._seed_active_job(active_job_git, "git")

        await indexer._cleanup_orphaned_git_repos()

        for preserved in (text_git, builtin_pgvector_git, external_pgvector_git, degraded_faiss_git, active_job_git, deleted_dir):
            self.assertTrue((base / preserved / ".git_repo").is_dir(), preserved)
        for removed in (aborted_empty_meta, aborted_no_meta):
            self.assertFalse((base / removed).exists(), removed)
