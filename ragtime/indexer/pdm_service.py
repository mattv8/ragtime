"""
SolidWorks PDM Indexer Service - Creates and manages pgvector-based PDM indexes.

This service handles:
- Connecting to PDM SQL Server database
- Extracting document metadata and variables
- Building structured text for each document
- Storing embeddings in PostgreSQL using pgvector
- Progress tracking and job management
- Incremental indexing (skip unchanged documents based on metadata hash)

PDM Database Structure:
- Documents: Main document table (DocumentID, Filename, etc.)
- DocumentsInProjects: Junction table linking documents to folders (ProjectID, DocumentID)
- VariableValue: Variable values per document/configuration
- Variable: Variable name definitions (ID -> Name mapping)
- Projects: Folder/project information (ProjectID, Name, Path, etc.)
- BomSheets: BOM relationships
"""

import asyncio
import json
import re
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, cast

from ragtime.core.app_setting_defaults import DEFAULT_IVFFLAT_LISTS
from ragtime.core.database import get_db
from ragtime.core.logging import get_logger
from ragtime.core.sql import sql_quote_literal
from ragtime.desktop_db_types import Json
from ragtime.indexer.embedding_errors import EmbeddingOperationError, build_embedding_configuration_error
from ragtime.indexer.models import (
    PdmBomComponentModel,
    PdmConfigurationStateModel,
    PdmDocumentStateModel,
    PdmIndexJob,
    PdmIndexJobResponse,
    PdmIndexStatus,
    PdmPropertyValueModel,
    SolidworksPdmConnectionConfig,
)
from ragtime.indexer.pdm_source import (
    PdmDocumentRecord,
    PdmSqlSource,
    PdmVariableDef,
)
from ragtime.indexer.pdm_source import (
    build_pdm_extension_filter as _build_pdm_extension_filter,
)
from ragtime.indexer.repository import repository
from ragtime.indexer.utils import safe_tool_name
from ragtime.indexer.vector_utils import (
    EMBEDDING_SUB_BATCH_SIZE,
    PDM_COLUMNS,
    embed_documents_subbatched,
    ensure_embedding_column,
    ensure_pgvector_extension,
    get_embeddings_model,
    get_external_embedding_dimension,
    search_pgvector_embeddings,
)
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchRecord, SearchScope
from ragtime.search.indexing import IndexWriter, begin_index
from ragtime.search.job_intent import JobIntent, JobIntentError, check_source, load_retry_intent, prepare_job, verify_job
from ragtime.search.policy import compatible, policy_from_settings, resolve_policy
from ragtime.search.retrieval.server import search_server
from ragtime.search.storage import SearchStore

# pylint: disable=not-callable

logger = get_logger(__name__)


_ALLOWED_PDM_DOCUMENT_TYPES = frozenset({"SLDPRT", "SLDASM", "SLDDRW"})
_PDM_ROLE_DEFAULT_NAMES = {"part_number": "Part Number", "description": "Description"}
_SNAPSHOT_TABLES = ("pdm_embeddings", "pdm_document_state", "pdm_document_metadata")
_Reauthorize = Callable[[SearchScope], Awaitable[bool]]


async def _legacy_index_name(db: Any, name: str, fallback: str) -> str | None:
    rows = await db.query_raw(
        """
        SELECT index_name FROM (
            SELECT index_name FROM pdm_document_metadata WHERE index_name IN ($1, $2)
            UNION ALL SELECT index_name FROM pdm_document_state WHERE index_name IN ($1, $2)
            UNION ALL SELECT index_name FROM pdm_embeddings WHERE index_name IN ($1, $2)
        ) inventory ORDER BY index_name = $1 DESC LIMIT 1
        """,
        name,
        fallback,
    )
    return rows[0]["index_name"] if rows else None


async def _check_snapshot_vault(db: Any, name: str, vault: str) -> None:
    rows = await db.query_raw("SELECT state_json->>'_vault' AS vault FROM pdm_document_state WHERE index_name = $1 LIMIT 1", name)
    if rows and str(rows[0].get("vault") or "").casefold() != vault.casefold():
        raise ValueError("The PDM vault changed. Run a full re-index before using this snapshot.")


async def _snapshot_vault_matches(db: Any, name: str, vault: str) -> bool:
    rows = await db.query_raw("SELECT state_json->>'_vault' AS vault FROM pdm_document_state WHERE index_name = $1 LIMIT 1", name)
    if not rows or not rows[0].get("vault"):
        return True
    return str(rows[0]["vault"]).casefold() == vault.casefold()


async def _delete_snapshot(db: Any, name: str) -> None:
    for table in _SNAPSHOT_TABLES:
        await db.execute_raw(f"DELETE FROM {table} WHERE index_name = $1", name)


async def _promote_snapshot(tx: Any, staging: str, name: str, rebuild: bool, expected: int, *, removed_ids: Sequence[int] = ()) -> None:
    # A delta replaces only touched IDs, even when the new document has no vector.
    for table in _SNAPSHOT_TABLES:
        if rebuild:
            await tx.execute_raw(f"DELETE FROM {table} WHERE index_name = $1", name)
        else:
            if expected:
                await tx.execute_raw(
                    f"DELETE FROM {table} WHERE index_name = $1 AND document_id IN (SELECT document_id FROM pdm_document_metadata WHERE index_name = $2)",
                    name,
                    staging,
                )
            if removed_ids:
                await tx.execute_raw(
                    f"DELETE FROM {table} WHERE index_name = $1 AND document_id IN (SELECT (jsonb_array_elements_text($2::jsonb))::int)",
                    name,
                    json.dumps(list(removed_ids)),
                )
        moved = await tx.execute_raw(f"UPDATE {table} SET index_name = $1 WHERE index_name = $2", name, staging) if expected else 0
        if table != "pdm_embeddings" and moved != expected:
            raise RuntimeError("Incomplete staged PDM snapshot")


def _pdm_record(state: PdmDocumentStateModel, text: str, vault: str | None) -> SearchRecord:
    identifiers = [str(state.document_id), state.filename, state.filename.rsplit(".", 1)[0], state.document_type]
    if state.part_number:
        identifiers.append(state.part_number)
    identifiers.extend(config.name for config in state.configurations)
    identifiers.extend(child.filename for child in state.bom_components)
    return SearchRecord(
        path=str(state.document_id),
        content=text,
        identifiers=tuple(dict.fromkeys(identifiers)),
        metadata={"vault": vault, **_search_item({"document_id": state.document_id}, state, "text")},
    )


class PdmIndexerService:
    """Service for creating and managing SolidWorks PDM indexes with pgvector."""

    def __init__(self) -> None:
        self._active_jobs: Dict[str, PdmIndexJob] = {}
        self._cancellation_flags: Dict[str, bool] = {}  # job_id -> should_cancel
        self._running_tasks: Dict[str, asyncio.Task] = {}  # job_id -> task
        self._shutdown = False
        self._variable_defs: list[PdmVariableDef] = []

    # =========================================================================
    # Public API
    # =========================================================================

    async def trigger_index(
        self,
        tool_config_id: str,
        connection_config: dict,
        full_reindex: bool = False,
        tool_name: str | None = None,
        admission_hook: Callable[[Any, PdmIndexJob], Awaitable[bool]] | None = None,
        *,
        search_mode: str | None = None,
        adopt_search_settings: bool = False,
        retry_intent: JobIntent | None = None,
    ) -> PdmIndexJob:
        """
        Trigger PDM metadata indexing for a tool config.

        Args:
            tool_config_id: The tool configuration ID
            connection_config: Caller snapshot; admission refreshes the stored configuration.
            full_reindex: If True, re-index all documents regardless of hash
            tool_name: Caller display name; admission uses the current stored name.

        Returns:
            The created PdmIndexJob
        """
        context = await prepare_job(
            SearchScope("pdm", tool_config_id),
            full_reindex=full_reindex,
            search_mode=search_mode,
            adopt_search_settings=adopt_search_settings,
            retry_intent=retry_intent,
        )
        # The transaction-scoped advisory lock covers lookup and insert for every
        # manual/retry/automatic caller.  This is deliberately per tool rather
        # than an in-process lock; deployments still run one dispatcher.
        db = await get_db()
        async with db.tx() as tx:
            await tx.execute_raw(f"SELECT pg_advisory_xact_lock(hashtext({sql_quote_literal('pdm-index:' + tool_config_id)}))")
            active_rows = await tx.query_raw(
                f"SELECT * FROM pdm_index_jobs WHERE tool_config_id={sql_quote_literal(tool_config_id)} AND status IN ('pending','indexing') ORDER BY created_at DESC LIMIT 1"
            )
            if active_rows:
                if retry_intent is not None:
                    raise JobIntentError()
                if admission_hook is not None:
                    return None  # type: ignore[return-value]
                row = active_rows[0]
                return PdmIndexJob(
                    id=str(row["id"]),
                    tool_config_id=tool_config_id,
                    status=PdmIndexStatus(str(row["status"])),
                    index_name=str(row["index_name"]),
                    created_at=row.get("created_at") or datetime.now(timezone.utc),
                    started_at=row.get("started_at"),
                    completed_at=row.get("completed_at"),
                )
            job_id = str(uuid.uuid4())
            safe_name = safe_tool_name(context.tool_name) or tool_config_id
            job = PdmIndexJob(
                id=job_id, tool_config_id=tool_config_id, status=PdmIndexStatus.PENDING, index_name=f"pdm_{safe_name}", created_at=datetime.now(timezone.utc)
            )
            if admission_hook is not None and not await admission_hook(tx, job):
                return None  # type: ignore[return-value]
            await tx.pdmindexjob.create(
                data={
                    "id": job.id,
                    "toolConfigId": job.tool_config_id,
                    "searchIntent": Json(context.intent.model_dump(mode="json")),
                    "status": cast(Any, job.status.value),
                    "indexName": job.index_name,
                    "totalDocuments": 0,
                    "processedDocuments": 0,
                    "skippedDocuments": 0,
                    "totalChunks": 0,
                    "processedChunks": 0,
                    "createdAt": job.created_at,
                }
            )
        self._active_jobs[job_id] = job
        self._cancellation_flags[job_id] = False

        # Start background processing
        task = asyncio.create_task(self._process_index(job, context.connection_config, context.intent.full_reindex, intent=context.intent))
        self._running_tasks[job_id] = task

        logger.info(f"Started PDM indexing job {job_id} for tool {tool_config_id}")
        return job

    async def get_job_status(self, job_id: str) -> Optional[PdmIndexJobResponse]:
        """Get the current status of a PDM indexing job."""
        # Check in-memory first
        if job_id in self._active_jobs:
            job = self._active_jobs[job_id]
            return PdmIndexJobResponse(
                id=job.id,
                tool_config_id=job.tool_config_id,
                status=job.status,
                index_name=job.index_name,
                current_step=job.current_step,
                progress_percent=job.progress_percent,
                total_documents=job.total_documents,
                processed_documents=job.processed_documents,
                skipped_documents=job.skipped_documents,
                extracted_documents=job.extracted_documents,
                total_chunks=job.total_chunks,
                processed_chunks=job.processed_chunks,
                error_message=job.error_message,
                cancel_requested=job.cancel_requested,
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
            )

        # Fall back to database
        return await self._get_job_from_db(job_id)

    async def get_active_job(self, tool_config_id: str) -> Optional[PdmIndexJob]:
        """Get any active job for a tool config."""
        # Check in-memory first
        for job in self._active_jobs.values():
            if job.tool_config_id == tool_config_id:
                return job

        # Check database for pending/indexing jobs
        try:
            db: Any = await get_db()
            prisma_job = await db.pdmindexjob.find_first(
                where={
                    "toolConfigId": tool_config_id,
                    "status": {"in": ["pending", "indexing"]},
                },
                order={"createdAt": "desc"},
            )
            if prisma_job:
                return self._prisma_job_to_model(prisma_job)
        except Exception as e:
            logger.warning(f"Error checking for active PDM job: {e}")

        return None

    async def get_latest_job(self, tool_config_id: str) -> Optional[PdmIndexJobResponse]:
        """Get the most recent job for a tool config."""
        try:
            db: Any = await get_db()
            prisma_job = await db.pdmindexjob.find_first(
                where={"toolConfigId": tool_config_id},
                order={"createdAt": "desc"},
            )
            if prisma_job:
                job = self._prisma_job_to_model(prisma_job)
                return PdmIndexJobResponse(
                    id=job.id,
                    tool_config_id=job.tool_config_id,
                    status=job.status,
                    index_name=job.index_name,
                    current_step=job.current_step,
                    progress_percent=job.progress_percent,
                    total_documents=job.total_documents,
                    processed_documents=job.processed_documents,
                    skipped_documents=job.skipped_documents,
                    extracted_documents=job.extracted_documents,
                    total_chunks=job.total_chunks,
                    processed_chunks=job.processed_chunks,
                    error_message=job.error_message,
                    cancel_requested=False,  # Not tracked in DB
                    created_at=job.created_at,
                    started_at=job.started_at,
                    completed_at=job.completed_at,
                )
        except Exception as e:
            logger.warning(f"Error getting latest PDM job: {e}")

        return None

    async def get_last_completed_at(self, tool_config_id: str) -> Optional[datetime]:
        """Completion time of the most recent successful job, even when a later job failed or is running."""
        try:
            db: Any = await get_db()
            prisma_job = await db.pdmindexjob.find_first(
                where={"toolConfigId": tool_config_id, "status": "completed", "completedAt": {"not": None}},
                order={"completedAt": "desc"},
            )
            return prisma_job.completedAt if prisma_job else None
        except Exception as e:
            logger.warning(f"Error getting last completed PDM job: {e}")
            return None

    async def cancel_job(self, job_id: str) -> bool:
        """Request cancellation of an active job."""
        # Check if job is active in memory
        if job_id in self._cancellation_flags:
            self._cancellation_flags[job_id] = True
            if job_id in self._active_jobs:
                self._active_jobs[job_id].cancel_requested = True
            logger.info(f"Cancellation requested for PDM job {job_id}")
            return True

        # Check database for orphaned jobs (running in DB but not in memory)
        db: Any = await get_db()
        prisma_job = await db.pdmindexjob.find_unique(where={"id": job_id})
        if not prisma_job:
            return False

        # Can only cancel pending/indexing jobs
        if prisma_job.status in ("pending", "indexing"):
            # Job is not running in memory but stuck in DB - directly mark as cancelled
            logger.info(f"Directly cancelling orphaned PDM job {job_id} (not in active jobs)")
            await db.pdmindexjob.update(
                where={"id": job_id},
                data={
                    "status": "cancelled",
                    "currentStep": "Cancelled (orphaned)",
                    "errorMessage": "Job cancelled (was orphaned after restart)",
                    "completedAt": datetime.now(timezone.utc),
                },
            )
            return True

        return False

    async def _cleanup_stale_jobs(self) -> int:
        """
        Clean up any jobs left in pending/indexing state from a previous run.

        This handles cases where the server was restarted while indexing was
        in progress. Those jobs will never complete, so mark them as failed.

        Returns the number of orphaned jobs cleaned up.
        """
        try:
            db: Any = await get_db()

            # Find all jobs stuck in pending or indexing state
            # Note: Column names use snake_case as defined in Prisma @map() directives
            result = await db.execute_raw(
                """
                UPDATE pdm_index_jobs
                SET status = 'failed',
                    current_step = 'Failed (server restart)',
                    error_message = 'Job interrupted by server restart',
                    completed_at = NOW()
                WHERE status IN ('pending', 'indexing')
                RETURNING id
                """
            )

            # result is the count of updated rows
            count = result if isinstance(result, int) else 0
            if count > 0:
                logger.info(f"Cleaned up {count} orphaned PDM indexing job(s)")
            return count

        except Exception as e:
            logger.warning(f"Failed to clean up orphaned PDM jobs: {e}")
            return 0

    async def shutdown(self) -> None:
        """Shutdown the service and cancel all running tasks."""
        logger.info("PDM indexer service shutting down")
        self._shutdown = True

        # Cancel all running tasks
        for job_id, task in list(self._running_tasks.items()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                logger.info(f"Cancelled PDM indexing task {job_id}")

        self._running_tasks.clear()
        self._active_jobs.clear()
        self._cancellation_flags.clear()

    async def list_all_jobs(self, limit: int = 50) -> List[PdmIndexJobResponse]:
        """
        List all PDM indexing jobs across all tools.

        Args:
            limit: Maximum number of jobs to return

        Returns:
            List of PDM job responses, sorted by created_at desc
        """
        jobs: List[PdmIndexJobResponse] = []

        try:
            db: Any = await get_db()

            # Get jobs from database
            db_jobs = await db.pdmindexjob.find_many(
                take=limit,
                order={"createdAt": "desc"},
            )

            for db_job in db_jobs:
                # Check if this job is still active in memory (fresher data)
                if db_job.id in self._active_jobs:
                    job = self._active_jobs[db_job.id]
                    jobs.append(
                        PdmIndexJobResponse(
                            id=job.id,
                            tool_config_id=job.tool_config_id,
                            status=job.status,
                            index_name=job.index_name,
                            current_step=job.current_step,
                            progress_percent=job.progress_percent,
                            total_documents=job.total_documents,
                            processed_documents=job.processed_documents,
                            skipped_documents=job.skipped_documents,
                            extracted_documents=job.extracted_documents,
                            total_chunks=job.total_chunks,
                            processed_chunks=job.processed_chunks,
                            error_message=job.error_message,
                            cancel_requested=job.cancel_requested,
                            created_at=job.created_at,
                            started_at=job.started_at,
                            completed_at=job.completed_at,
                        )
                    )
                else:
                    # Use database data
                    job = self._prisma_job_to_model(db_job)
                    jobs.append(
                        PdmIndexJobResponse(
                            id=job.id,
                            tool_config_id=job.tool_config_id,
                            status=job.status,
                            index_name=job.index_name,
                            current_step=job.current_step,
                            progress_percent=job.progress_percent,
                            total_documents=job.total_documents,
                            processed_documents=job.processed_documents,
                            skipped_documents=job.skipped_documents,
                            extracted_documents=job.extracted_documents,
                            total_chunks=job.total_chunks,
                            processed_chunks=job.processed_chunks,
                            error_message=job.error_message,
                            cancel_requested=False,
                            created_at=job.created_at,
                            started_at=job.started_at,
                            completed_at=job.completed_at,
                        )
                    )

        except Exception as e:
            logger.warning(f"Error listing PDM jobs: {e}")

        return jobs

    async def retry_job(self, job_id: str) -> Optional[PdmIndexJob]:
        """Retry a failed or cancelled PDM indexing job."""
        try:
            db = await get_db()

            # Get the original job
            db_job = await db.pdmindexjob.find_unique(where={"id": job_id})
            if not db_job:
                logger.warning(f"Cannot retry: job {job_id} not found")
                return None

            job_status = str(db_job.status)

            # Only allow retry for failed or cancelled jobs
            if job_status not in ("failed", "cancelled"):
                logger.warning(f"Cannot retry: job {job_id} has status {job_status}")
                return None

            tool_id = getattr(db_job, "toolConfigId", None)
            if not isinstance(tool_id, str) or not tool_id.strip():
                raise JobIntentError()
            intent = load_retry_intent(db_job, SearchScope("pdm", tool_id))
            context = await verify_job(intent)
            return await self.trigger_index(
                tool_config_id=tool_id,
                connection_config=context.connection_config,
                tool_name=safe_tool_name(context.tool_name),
                full_reindex=intent.full_reindex,
                search_mode=intent.search_mode,
                adopt_search_settings=intent.adopt_search_settings,
                retry_intent=intent,
            )

        except JobIntentError:
            raise
        except Exception as e:
            logger.error(f"Error retrying PDM job {job_id}: {e}")
            return None

    async def delete_index(self, tool_config_id: str) -> Tuple[bool, str]:
        """Delete all PDM embeddings for a tool config."""
        try:
            db: Any = await get_db()

            # Find index name (try both conventions)
            # First try tool name pattern
            tool_config = await repository.get_tool_config(tool_config_id)
            index_names = [f"pdm_{tool_config_id}"]
            if tool_config:
                index_names.insert(0, f"pdm_{safe_tool_name(tool_config.name)}")

            await SearchStore(db).delete(SearchScope("pdm", tool_config_id))

            deleted_embeddings = 0
            deleted_metadata = 0
            deleted_state = 0

            for index_name in index_names:
                # Delete embeddings
                result = await db.execute_raw(
                    "DELETE FROM pdm_embeddings WHERE index_name = $1",
                    index_name,
                )
                if isinstance(result, int):
                    deleted_embeddings += result

                # Delete document metadata
                result = await db.execute_raw(
                    "DELETE FROM pdm_document_metadata WHERE index_name = $1",
                    index_name,
                )
                if isinstance(result, int):
                    deleted_metadata += result

                result = await db.execute_raw(
                    "DELETE FROM pdm_document_state WHERE index_name = $1",
                    index_name,
                )
                if isinstance(result, int):
                    deleted_state += result

            # Reset automation queue/history references but intentionally keep
            # webhook credentials and schedule configuration on the tool.
            from ragtime.pdm_automation.repository import pdm_automation_repository

            try:
                await pdm_automation_repository.reset_index_state(tool_config_id)
            except Exception as automation_error:
                # Embedding cleanup must retain its existing best-effort API
                # behavior; an unavailable automation row is reconciled later.
                logger.warning("Unable to reset PDM automation state for %s: %s", tool_config_id, type(automation_error).__name__)
            # Delete jobs
            await db.pdmindexjob.delete_many(where={"toolConfigId": tool_config_id})

            logger.info(
                f"Deleted PDM index for tool {tool_config_id}: {deleted_embeddings} embeddings, {deleted_metadata} metadata records, {deleted_state} state records"
            )
            return True, f"Deleted {deleted_embeddings} PDM embeddings"

        except Exception as e:
            logger.error(f"Error deleting PDM index: {e}")
            return False, str(e)

    async def get_embedding_count(self, tool_config_id: str, tool_name: str | None = None) -> int:
        """Get the number of PDM embeddings for a tool."""
        names_to_check = []
        if tool_name:
            names_to_check.append(f"pdm_{tool_name}")
        names_to_check.append(f"pdm_{tool_config_id}")

        try:
            db: Any = await get_db()
            active = await SearchStore(db).active(SearchScope("pdm", tool_config_id))
            if active:
                if active.policy.mode == "text":
                    return 0
                if active.policy.provider == "builtin":
                    rows = await db.query_raw(
                        """
                        SELECT COUNT(*) AS count FROM native_search_scopes s
                        JOIN native_search_files f ON f.scope_id = s.id AND NOT f.staged
                        JOIN native_search_records r ON r.file_id = f.id
                        WHERE s.source = 'pdm' AND s.index_id = $1 AND s.generation = $2 AND r.embedding IS NOT NULL
                        """,
                        tool_config_id,
                        active.generation,
                    )
                    return int(rows[0]["count"])
                names_to_check = [f"pdm_{tool_config_id}"]
            for index_name in names_to_check:
                result = await db.query_raw(
                    "SELECT COUNT(*) as count FROM pdm_embeddings WHERE index_name = $1",
                    index_name,
                )
                if result and int(result[0].get("count", 0)) > 0:
                    return int(result[0].get("count", 0))
        except Exception as e:
            logger.warning(f"Error getting PDM embedding count: {e}")
        return 0

    async def get_document_count(self, tool_config_id: str, tool_name: str | None = None) -> int:
        """Get the number of indexed PDM documents for a tool."""
        names_to_check = []
        if tool_name:
            names_to_check.append(f"pdm_{tool_name}")
        names_to_check.append(f"pdm_{tool_config_id}")

        try:
            db: Any = await get_db()
            if await SearchStore(db).active(SearchScope("pdm", tool_config_id)):
                names_to_check = [f"pdm_{tool_config_id}"]
            for index_name in names_to_check:
                result = await db.query_raw(
                    "SELECT COUNT(*) as count FROM pdm_document_metadata WHERE index_name = $1",
                    index_name,
                )
                if result and int(result[0].get("count", 0)) > 0:
                    return int(result[0].get("count", 0))
        except Exception as e:
            logger.warning(f"Error getting PDM document count: {e}")
        return 0

    # =========================================================================
    # PDM Data Extraction
    # =========================================================================

    async def extract_documents_batched(
        self,
        config: SolidworksPdmConnectionConfig,
        variable_map: Dict[int, str],
        max_documents: int | None = None,
        batch_size: int = 1000,
        on_batch_extracted: Callable[[int, int], None] | None = None,
    ) -> AsyncIterator[List[PdmDocumentRecord]]:
        """Delegate batched checked-in extraction to the PDM SQL source adapter."""
        async for batch in PdmSqlSource(config).extract_documents_batched(
            variable_map,
            max_documents,
            batch_size,
            on_batch_extracted,
        ):
            yield batch

    async def extract_documents(
        self,
        config: SolidworksPdmConnectionConfig,
        max_documents: int | None = None,
    ) -> AsyncIterator[PdmDocumentRecord]:
        """Extract documents with metadata from PDM database.

        This is a compatibility wrapper around extract_documents_batched
        that yields individual documents instead of batches.
        """
        variable_map = await self._get_variable_map(config)

        async for batch in self.extract_documents_batched(
            config=config,
            variable_map=variable_map,
            max_documents=max_documents,
            batch_size=500,
        ):
            for doc in batch:
                yield doc

    async def _get_variable_map(self, config: SolidworksPdmConnectionConfig) -> Dict[int, str]:
        """Discover configured and role-default variables through the adapter."""
        variable_defs = await PdmSqlSource(config).discover_variables()
        self._variable_defs = variable_defs
        names = {str(name).casefold() for name in (config.variable_names or [])}
        names.update({default_name.casefold() for default_name in _PDM_ROLE_DEFAULT_NAMES.values()})
        return {definition.variable_id: definition.name for definition in variable_defs if definition.name.casefold() in names}

    @staticmethod
    def _resolve_role_variables(
        variable_defs: list[PdmVariableDef],
        config: SolidworksPdmConnectionConfig,
    ) -> dict[str, Optional[int]]:
        """Resolve role IDs by configured/default names, never vault-specific IDs.

        Priority for each role:
        1. Explicit override in config (part_number_variable/description_variable)
        2. Default name match ("Part Number"/"Description", case-insensitive)
        3. None if no match found

        Variable_defs are sorted by ID for deterministic resolution.
        """
        resolved: dict[str, Optional[int]] = {}
        # Sort defs by variable_id for determinism when multiple defs have the same name
        sorted_defs = sorted(variable_defs, key=lambda d: d.variable_id)

        for role, default_name in _PDM_ROLE_DEFAULT_NAMES.items():
            # Check for explicit override attribute (e.g., part_number_variable)
            override_attr = f"{role}_variable"
            override_value = getattr(config, override_attr, None)

            if override_value:
                # Explicit override: find matching def
                match = next(
                    (d for d in sorted_defs if d.name.casefold() == override_value.casefold()),
                    None,
                )
                resolved[role] = match.variable_id if match else None
            else:
                # Default match: find def with default name
                match = next(
                    (d for d in sorted_defs if d.name.casefold() == default_name.casefold()),
                    None,
                )
                resolved[role] = match.variable_id if match else None

        return resolved

    @staticmethod
    def _state_from_record(
        record: PdmDocumentRecord,
        role_map: dict[str, Optional[int]],
        variable_map: Dict[int, str],
    ) -> PdmDocumentStateModel:
        """Convert a resolved adapter record to its persisted checked-in state."""
        configurations_by_id = {item.configuration_id: item for item in record.configurations}
        document_values: dict[str, PdmPropertyValueModel] = {}
        configuration_values: dict[int, dict[str, PdmPropertyValueModel]] = {}
        for (configuration_id, variable_id), raw in record.resolved_values.items():
            value = PdmPropertyValueModel(
                variable_id=variable_id,
                variable_name=variable_map.get(variable_id, raw.variable_name),
                value_text=raw.value_text,
                is_blank=raw.value_text == "",
                origin_revision=raw.revision_no,
                project_scope_id=raw.project_id,
                value_int=raw.value_int,
                value_float=raw.value_float,
                value_date=raw.value_date,
            )
            ref = configurations_by_id.get(configuration_id)
            if ref and ref.name == "@":
                document_values[value.variable_name] = value
            elif ref:
                configuration_values.setdefault(configuration_id, {})[value.variable_name] = value
            else:
                # Configuration ID has no membership reference (dropped value)
                logger.debug(
                    f"Dropped value for document {record.document_id}: configuration_id={configuration_id}, variable={value.variable_name} ({variable_id})"
                )

        configurations = [
            PdmConfigurationStateModel(
                configuration_id=ref.configuration_id,
                name=ref.name,
                values=configuration_values.get(ref.configuration_id, {}),
            )
            for ref in sorted(record.configurations, key=lambda item: item.configuration_id)
            if ref.name != "@"
        ]

        def role_value(role: str) -> Optional[str]:
            variable_id = role_map.get(role)
            role_name = "part number" if role == "part_number" else "description"
            document_value = next(
                (
                    value
                    for value in document_values.values()
                    if value.variable_id == variable_id or (variable_id is None and value.variable_name.casefold() == role_name)
                ),
                None,
            )
            if document_value and not document_value.is_blank:
                return document_value.value_text
            for configuration in configurations:
                value = next(
                    (
                        item
                        for item in configuration.values.values()
                        if item.variable_id == variable_id or (variable_id is None and item.variable_name.casefold() == role_name)
                    ),
                    None,
                )
                if value and not value.is_blank:
                    return value.value_text
            return None

        warnings: list[str] = []
        if record.membership_fallback:
            warnings.append("Configuration membership was derived from eligible property values.")
        if record.has_beyond_latest_values:
            warnings.append("Values beyond the checked-in target revision were excluded.")
        document_type = record.filename.rsplit(".", 1)[-1].upper() if "." in record.filename else "UNKNOWN"
        return PdmDocumentStateModel(
            document_id=record.document_id,
            filename=record.filename,
            document_type=document_type,
            target_revision=record.latest_revision,
            folder_paths=record.folder_paths,
            part_number=role_value("part_number"),
            description=role_value("description"),
            document_values=document_values,
            configurations=configurations,
            bom_components=[
                PdmBomComponentModel(
                    document_id=item.document_id,
                    filename=item.filename,
                    configuration=item.configuration,
                    quantity=None,
                )
                for item in record.bom_children
            ],
            membership_fallback=record.membership_fallback,
            has_beyond_latest_values=record.has_beyond_latest_values,
            warnings=warnings,
        )

    # =========================================================================
    # Background Processing
    # =========================================================================

    async def _process_index(
        self,
        job: PdmIndexJob,
        connection_config: dict,
        full_reindex: bool,
        search_mode: str | None = None,
        adopt_search_settings: bool = False,
        *,
        intent: JobIntent | None = None,
    ):
        """Main processing loop for PDM indexing with step-by-step progress tracking."""
        resources = AsyncExitStack()
        try:
            context = None
            if intent is not None:
                if intent.source != "pdm" or intent.tool_config_id != job.tool_config_id:
                    raise JobIntentError()
                context = await verify_job(intent)
                connection_config = context.connection_config
                full_reindex = intent.full_reindex
                search_mode = intent.search_mode
                adopt_search_settings = intent.adopt_search_settings

            # Update job status
            job.status = PdmIndexStatus.INDEXING
            job.started_at = datetime.now(timezone.utc)
            job.current_step = "Initializing"
            await self._update_job(job)

            config = SolidworksPdmConnectionConfig(**connection_config)

            # Count documents first
            job.current_step = "Counting documents in PDM"
            await self._update_job(job)

            doc_count = await self._count_documents(config)
            job.total_documents = doc_count
            await self._update_job(job)

            logger.info(f"PDM indexing: Found {doc_count} documents to process")

            # Check for cancellation
            if self._cancellation_flags.get(job.id, False):
                job.status = PdmIndexStatus.CANCELLED
                job.completed_at = datetime.now(timezone.utc)
                job.current_step = "Cancelled"
                await self._update_job(job)
                return

            # Get variable mapping
            job.current_step = "Loading PDM variable mappings"
            await self._update_job(job)
            variable_map = await self._get_variable_map(config) if doc_count else {}
            role_map = self._resolve_role_variables(self._variable_defs, config)
            logger.info(f"PDM indexing: Loaded {len(variable_map)} variable mappings")

            db: Any = await get_db()
            store = SearchStore(db)
            scope = SearchScope("pdm", job.tool_config_id)
            if intent is not None:
                context = await verify_job(intent)
            active = context.active if context else await store.active(scope)
            durable_name = f"pdm_{job.tool_config_id}"
            legacy_name = None if active else await _legacy_index_name(db, job.index_name, durable_name)
            settings = context.settings if context else await repository.get_settings()
            runtime_mode = settings.search_mode
            saved_mode = intent.effective_mode if intent else connection_config.get("search_mode")
            selected_mode = search_mode or (None if adopt_search_settings or active or legacy_name else saved_mode)
            effective_mode = active.policy.mode if active and not adopt_search_settings else selected_mode or runtime_mode
            dimension = None
            if runtime_mode != "text" and effective_mode != "text" and settings.embedding_provider != "builtin":
                if active and not adopt_search_settings:
                    dimension = active.policy.dimension
                elif legacy_name and not adopt_search_settings:
                    if settings.embedding_config_hash == settings.get_embedding_config_hash():
                        dimension = settings.embedding_dimension
                else:
                    dimension = await get_external_embedding_dimension(settings, search_mode=selected_mode)
            policy = resolve_policy(
                settings,
                active=active,
                existing=legacy_name is not None,
                rebuild=adopt_search_settings and full_reindex,
                search_mode=selected_mode,
                dimension=dimension,
            )
            index_name = durable_name if policy else legacy_name or job.index_name
            if active and not full_reindex:
                await _check_snapshot_vault(db, index_name, config.database)
            preserve_vectors = False
            if (
                full_reindex
                and not adopt_search_settings
                and runtime_mode == "text"
                and ((active and active.policy.mode == "hybrid") or (active is None and legacy_name is not None))
            ):
                preserve_vectors = await _snapshot_vault_matches(db, index_name, config.database)
            replace_all = full_reindex and not preserve_vectors
            prior_hashes: dict[int, str] = await self._get_all_stored_hashes(index_name) if preserve_vectors else {}
            seen_ids: set[int] = set()
            writer: Any = None
            embeddings: Any = None
            external = policy is None or (policy.mode == "hybrid" and policy.provider != "builtin")
            staging = f"pdm:staging:{job.id}"

            async def prepare() -> None:
                nonlocal writer
                if intent is not None:
                    await verify_job(intent)
                if policy and writer is None:
                    writer = await resources.enter_async_context(await begin_index(store, scope, policy, rebuild=replace_all, search_mode=runtime_mode))

            async def process(batch: list[Any]) -> None:
                nonlocal embeddings
                if not processed:
                    await prepare()
                    if external and runtime_mode != "text":
                        if not dimension or (policy and not compatible(policy, settings, dimension=dimension)):
                            raise RuntimeError("PDM embedding settings are incompatible. Restore the indexed settings or explicitly rebuild the index.")
                        embeddings = await self._external_embeddings(dimension, settings.model_dump())
                    resources.push_async_callback(self._clear_embeddings, staging)
                job.current_step = f"Indexing documents ({processed}/{doc_count - skipped})"
                await self._update_job(job)
                await self._process_batch(job, batch, embeddings, writer=writer, staging=staging, vault=config.database)

            # Process documents in batches using optimized extraction
            extraction_batch_size = 1000  # Documents per SQL batch
            processed = 0
            skipped = 0
            extracted = 0
            embedding_batch: List[Any] = []

            job.current_step = f"Extracting documents from PDM (0/{doc_count})"
            await self._update_job(job)

            async for doc_batch in self.extract_documents_batched(
                config=config,
                variable_map=variable_map,
                max_documents=config.max_documents,
                batch_size=extraction_batch_size,
            ):
                # Check for cancellation at batch boundaries
                if self._cancellation_flags.get(job.id, False):
                    job.status = PdmIndexStatus.CANCELLED
                    job.completed_at = datetime.now(timezone.utc)
                    job.current_step = "Cancelled"
                    await self._update_job(job)
                    logger.info(f"PDM indexing cancelled for job {job.id}")
                    return

                extracted += len(doc_batch)
                job.extracted_documents = extracted
                job.current_step = f"Extracting documents from PDM ({extracted}/{doc_count})"
                await self._update_job(job)

                stored_hashes: dict[int, str] = {}
                if not full_reindex:
                    stored_hashes = await self._get_stored_hashes(
                        index_name,
                        [doc.document_id for doc in doc_batch],
                        require_embedding=external and runtime_mode != "text" and dimension is not None,
                    )

                # Process each document in the extraction batch
                for doc in doc_batch:
                    if preserve_vectors:
                        seen_ids.add(doc.document_id)
                    # Check if document has changed (skip if unchanged and preserving vectors or incremental)
                    state = self._state_from_record(doc, role_map, variable_map) if isinstance(doc, PdmDocumentRecord) else doc
                    if preserve_vectors:
                        if prior_hashes.get(doc.document_id) == state.compute_metadata_hash():
                            skipped += 1
                            job.skipped_documents = skipped
                            continue
                    elif not full_reindex and stored_hashes.get(doc.document_id) == state.compute_metadata_hash():
                        skipped += 1
                        job.skipped_documents = skipped
                        continue

                    embedding_batch.append(state)

                    # Process embedding batch when full
                    if len(embedding_batch) >= EMBEDDING_SUB_BATCH_SIZE:
                        await process(embedding_batch)
                        processed += len(embedding_batch)
                        job.processed_documents = processed
                        await self._update_job(job)
                        embedding_batch = []

            # Process remaining embedding batch
            if embedding_batch:
                await process(embedding_batch)
                processed += len(embedding_batch)
                job.processed_documents = processed

            if self._cancellation_flags.get(job.id):
                job.status = PdmIndexStatus.CANCELLED
                job.completed_at = datetime.now(timezone.utc)
                job.current_step = "Cancelled"
                await self._update_job(job)
                return

            removed_ids = sorted(set(prior_hashes) - seen_ids) if preserve_vectors else []

            async def promote(tx: Any) -> None:
                if intent is not None:
                    await check_source(tx, intent)
                if policy and legacy_name and legacy_name != index_name:
                    await _delete_snapshot(tx, legacy_name)
                await _promote_snapshot(tx, staging, index_name, replace_all, processed, removed_ids=removed_ids)

            async def verify_tx(tx: Any) -> None:
                assert intent is not None
                await check_source(tx, intent)

            if policy and removed_ids:
                await prepare()
                await writer.remove([str(doc_id) for doc_id in removed_ids])
            if not processed and policy and (replace_all or not active):
                await prepare()
            if intent is not None:
                await verify_job(intent)
            if writer:
                await writer.publish(before_publish=promote)
            elif processed or removed_ids or replace_all:
                async with db.tx(timeout=timedelta(seconds=60)) as tx:
                    await promote(tx)
            elif active and runtime_mode != "text" and active.policy.provider == "builtin" and await store.missing_embeddings(active, limit=1):
                await prepare()
                if intent is not None:
                    await writer.publish(before_publish=verify_tx)
                else:
                    await writer.publish()

            if not doc_count:
                job.error_message = "No documents found matching criteria"
            job.status = PdmIndexStatus.COMPLETED
            job.completed_at = datetime.now(timezone.utc)
            job.current_step = "Completed"
            await self._update_job(job)

            logger.info(f"PDM indexing completed for job {job.id}: {processed} processed, {skipped} skipped")

        except asyncio.CancelledError:
            # Task was cancelled during shutdown - don't try to update DB
            logger.info(f"PDM indexing task {job.id} cancelled")
            raise
        except Exception as e:
            logger.error("PDM indexing job %s failed: %s", job.id, type(e).__name__)
            job.status = PdmIndexStatus.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.current_step = "Failed"
            job.error_message = str(e).replace(f"pdm:staging:{job.id}", "PDM snapshot")

            # Only try to update DB if not shutting down
            if not self._shutdown:
                try:
                    await self._update_job(job)
                except RuntimeError as db_error:
                    if "Database is not connected" in str(db_error):
                        logger.warning(f"Cannot update job {job.id} - DB disconnected during shutdown")
                    else:
                        raise

        finally:
            self._active_jobs.pop(job.id, None)
            self._cancellation_flags.pop(job.id, None)
            self._running_tasks.pop(job.id, None)
            await resources.aclose()

    async def _external_embeddings(self, dimension: int, app_settings: dict) -> Any:
        if not await self._ensure_pgvector():
            raise RuntimeError("pgvector extension not available")
        await self._ensure_embedding_column(dimension, app_settings.get("ivfflat_lists", DEFAULT_IVFFLAT_LISTS))
        embeddings = await self._get_embeddings(app_settings)
        if embeddings is None:
            raise RuntimeError("No embedding provider configured. Configure an embedding provider in Settings.")
        return embeddings

    async def _process_batch(
        self,
        job: PdmIndexJob,
        documents: List[Any],
        embeddings,
        role_map: Optional[Dict[str, Optional[int]]] = None,
        variable_map: Optional[Dict[int, str]] = None,
        *,
        writer: IndexWriter | None = None,
        staging: str | None = None,
        vault: str | None = None,
    ):
        """Process a batch of documents - generate embeddings and store."""
        if not documents:
            return

        db: Any = await get_db()
        role_map = role_map or {}
        variable_map = variable_map or {}

        index_name = staging or job.index_name
        documents = [self._state_from_record(doc, role_map, variable_map) if isinstance(doc, PdmDocumentRecord) else doc for doc in documents]
        states = [doc if isinstance(doc, PdmDocumentStateModel) else None for doc in documents]
        texts = [state.to_embedding_text() if state is not None else doc.to_embedding_text() for doc, state in zip(documents, states)]
        if writer:
            records = [_pdm_record(state, text, vault) for state, text in zip(states, texts) if state is not None]
            if len(records) != len(documents):
                raise ValueError("PDM search requires checked-in document states")
            await writer.stage(records)
        doc_embeddings = await embed_documents_subbatched(embeddings, texts, logger_override=logger) if embeddings is not None else []
        if embeddings is not None and len(doc_embeddings) != len(documents):
            raise ValueError("Incomplete PDM embedding batch")

        for doc, state, text, embedding in zip(documents, states, texts, doc_embeddings):
            document_type = state.document_type if state is not None else doc.document_type
            part_number = state.part_number if state is not None else (doc.part_number or "")
            filename = state.filename if state is not None else doc.filename
            folder_path = (state.folder_paths[0] if state and state.folder_paths else "") if state is not None else (doc.folder_path or "")
            variables = {name: value.value_text for name, value in state.document_values.items()} if state is not None else doc.variables

            # Upsert embedding - use parameters for all user-provided values
            embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
            await db.execute_raw(
                """
                INSERT INTO pdm_embeddings
                    (id, index_name, document_id, document_type, content, part_number,
                     filename, folder_path, metadata, embedding, created_at)
                VALUES
                    (gen_random_uuid(), $1, $2,
                     $3, $4, $5, $6,
                     $7, $8::jsonb, $9::vector, NOW())
                ON CONFLICT (index_name, document_id)
                DO UPDATE SET
                    content = EXCLUDED.content,
                    part_number = EXCLUDED.part_number,
                    folder_path = EXCLUDED.folder_path,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding,
                    created_at = NOW()
            """,
                index_name,
                doc.document_id,
                document_type,
                text,
                part_number or "",
                filename,
                folder_path,
                json.dumps(variables),
                embedding_str,
            )

        for doc, state in zip(documents, states):
            metadata_hash = state.compute_metadata_hash() if state is not None else doc.compute_metadata_hash()
            filename = state.filename if state is not None else doc.filename
            revision = state.target_revision if state is not None else doc.revision_no
            part_number = state.part_number if state is not None else doc.part_number
            await db.execute_raw(
                """
                INSERT INTO pdm_document_metadata
                    (id, index_name, document_id, filename, revision_no, metadata_hash, last_indexed)
                VALUES
                    (gen_random_uuid(), $1, $2,
                     $3, $4, $5, NOW())
                ON CONFLICT (index_name, document_id)
                DO UPDATE SET
                    filename = EXCLUDED.filename,
                    revision_no = EXCLUDED.revision_no,
                    metadata_hash = EXCLUDED.metadata_hash,
                    last_indexed = NOW()
            """,
                index_name,
                doc.document_id,
                filename,
                revision,
                metadata_hash,
            )

            if state:
                snapshot = state.model_dump(mode="json")
                if writer:
                    snapshot["_vault"] = vault
            else:
                snapshot = {
                    "document_id": doc.document_id,
                    "filename": filename,
                    "document_type": doc.document_type,
                    "target_revision": revision,
                    "part_number": part_number or None,
                    "document_values": doc.variables,
                }
            await db.execute_raw(
                """
                INSERT INTO pdm_document_state
                    (id, index_name, document_id, filename, part_number, target_revision, state_json, metadata_hash, extracted_at)
                VALUES (gen_random_uuid(), $1, $2, $3, $4, $5, $6::jsonb, $7, NOW())
                ON CONFLICT (index_name, document_id) DO UPDATE SET
                    filename = EXCLUDED.filename, part_number = EXCLUDED.part_number,
                    target_revision = EXCLUDED.target_revision, state_json = EXCLUDED.state_json,
                    metadata_hash = EXCLUDED.metadata_hash, extracted_at = NOW()
                """,
                index_name,
                doc.document_id,
                filename,
                part_number or "",
                revision,
                json.dumps(snapshot),
                metadata_hash,
            )

        job.total_chunks += len(documents)
        job.processed_chunks += len(documents)

    async def _count_documents(self, config: SolidworksPdmConnectionConfig) -> int:
        """Count matching documents through the adapter."""
        return await PdmSqlSource(config).count_documents()

    async def _get_stored_hash(self, index_name: str, document_id: int) -> Optional[str]:
        """Get the stored metadata hash for a document."""
        try:
            db: Any = await get_db()
            result = await db.query_raw(
                "SELECT metadata_hash FROM pdm_document_metadata WHERE index_name = $1 AND document_id = $2",
                index_name,
                document_id,
            )
            if result and result[0].get("metadata_hash"):
                return result[0]["metadata_hash"]
        except Exception:
            pass
        return None

    async def _get_stored_hashes(self, index_name: str, document_ids: list[int], *, require_embedding: bool = False) -> dict[int, str]:
        """Get stored metadata hashes for a batch of documents."""
        if not document_ids:
            return {}

        db: Any = await get_db()
        placeholders = ", ".join(f"${position}" for position in range(2, len(document_ids) + 2))
        query = f"SELECT document_id, metadata_hash FROM pdm_document_metadata WHERE index_name = $1 AND document_id IN ({placeholders})"
        if require_embedding:
            # A text-only refresh may have replaced a document without an external vector.
            query += " AND EXISTS (SELECT 1 FROM pdm_embeddings e WHERE e.index_name = $1 AND e.document_id = pdm_document_metadata.document_id)"
        result = await db.query_raw(query, index_name, *document_ids)
        return {int(row["document_id"]): row["metadata_hash"] for row in (result or []) if row.get("document_id") is not None and row.get("metadata_hash")}

    async def _get_all_stored_hashes(self, index_name: str) -> dict[int, str]:
        """Get stored metadata hashes for every document in an index snapshot."""
        db: Any = await get_db()
        result = await db.query_raw("SELECT document_id, metadata_hash FROM pdm_document_metadata WHERE index_name = $1", index_name)
        return {int(row["document_id"]): row["metadata_hash"] for row in (result or []) if row.get("document_id") is not None and row.get("metadata_hash")}

    async def _clear_embeddings(self, index_name: str):
        """Clear all embeddings for an index."""
        db: Any = await get_db()
        await _delete_snapshot(db, index_name)

    # =========================================================================
    # Database Helpers
    # =========================================================================

    async def _ensure_pgvector(self) -> bool:
        return await ensure_pgvector_extension(logger_override=logger)

    async def _ensure_embedding_column(self, dimension: int, index_lists: int = 100) -> bool:
        """
        Ensure the embedding column exists with the correct dimension.

        Create a missing column, but never change a shared vector dimension.

        Args:
            dimension: Dimension of embedding vectors
            index_lists: IVFFlat lists parameter (higher = slower build, faster query)
        """
        return await ensure_embedding_column(
            table_name="pdm_embeddings",
            index_name="pdm_embeddings_embedding_idx",
            embedding_dim=dimension,
            index_lists=index_lists,
            logger_override=logger,
        )

    async def _get_embeddings(self, app_settings: dict):
        """Get the configured embedding model based on app settings."""
        return await get_embeddings_model(app_settings, logger_override=logger)

    async def _create_job(self, job: PdmIndexJob):
        """Create a new job in the database."""
        db: Any = await get_db()
        await db.pdmindexjob.create(
            data={
                "id": job.id,
                "toolConfigId": job.tool_config_id,
                "status": job.status.value,
                "indexName": job.index_name,
                "totalDocuments": job.total_documents,
                "processedDocuments": job.processed_documents,
                "skippedDocuments": job.skipped_documents,
                "totalChunks": job.total_chunks,
                "processedChunks": job.processed_chunks,
                "errorMessage": job.error_message,
                "createdAt": job.created_at,
                "startedAt": job.started_at,
                "completedAt": job.completed_at,
            }
        )

    async def _update_job(self, job: PdmIndexJob):
        """Update job status in database."""
        db: Any = await get_db()
        try:
            await db.pdmindexjob.update(
                where={"id": job.id},
                data={
                    "status": job.status.value,
                    "currentStep": job.current_step,
                    "totalDocuments": job.total_documents,
                    "processedDocuments": job.processed_documents,
                    "skippedDocuments": job.skipped_documents,
                    "extractedDocuments": job.extracted_documents,
                    "totalChunks": job.total_chunks,
                    "processedChunks": job.processed_chunks,
                    "errorMessage": job.error_message,
                    "startedAt": job.started_at,
                    "completedAt": job.completed_at,
                },
            )
        except Exception as e:
            logger.warning(f"Failed to update PDM job: {e}")

    async def _get_job_from_db(self, job_id: str) -> Optional[PdmIndexJobResponse]:
        """Get a job from the database."""
        try:
            db: Any = await get_db()
            prisma_job = await db.pdmindexjob.find_unique(where={"id": job_id})
            if prisma_job:
                job = self._prisma_job_to_model(prisma_job)
                return PdmIndexJobResponse(
                    id=job.id,
                    tool_config_id=job.tool_config_id,
                    status=job.status,
                    index_name=job.index_name,
                    current_step=job.current_step,
                    progress_percent=job.progress_percent,
                    total_documents=job.total_documents,
                    processed_documents=job.processed_documents,
                    skipped_documents=job.skipped_documents,
                    extracted_documents=job.extracted_documents,
                    total_chunks=job.total_chunks,
                    processed_chunks=job.processed_chunks,
                    error_message=job.error_message,
                    cancel_requested=False,
                    created_at=job.created_at,
                    started_at=job.started_at,
                    completed_at=job.completed_at,
                )
        except Exception as e:
            logger.warning(f"Error getting PDM job from DB: {e}")
        return None

    def _prisma_job_to_model(self, prisma_job) -> PdmIndexJob:
        """Convert Prisma job to PdmIndexJob model."""
        return PdmIndexJob(
            id=prisma_job.id,
            tool_config_id=prisma_job.toolConfigId,
            status=PdmIndexStatus(str(prisma_job.status)),
            index_name=prisma_job.indexName,
            current_step=getattr(prisma_job, "currentStep", None),
            total_documents=prisma_job.totalDocuments or 0,
            processed_documents=prisma_job.processedDocuments or 0,
            skipped_documents=prisma_job.skippedDocuments or 0,
            extracted_documents=getattr(prisma_job, "extractedDocuments", 0) or 0,
            total_chunks=prisma_job.totalChunks or 0,
            processed_chunks=prisma_job.processedChunks or 0,
            error_message=prisma_job.errorMessage,
            created_at=prisma_job.createdAt,
            started_at=prisma_job.startedAt,
            completed_at=prisma_job.completedAt,
        )


# Singleton instance
pdm_indexer = PdmIndexerService()


# =============================================================================
# Search Functions
# =============================================================================


_CAD_EXTENSIONS = (".sldasm", ".sldprt", ".slddrw")
IDENTIFIER_HIT_LIMIT = 5
SUMMARY_CONFIGURATION_LIMIT = 50


class _PdmFilterError(ValueError):
    pass


class _PdmConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class _PdmAccess:
    scope: SearchScope
    name: str
    vault: str
    generation: SearchGeneration | None
    reauthorize: _Reauthorize | None

    async def allowed(self, scope: SearchScope) -> bool:
        if self.scope != scope or (self.reauthorize and not await self.reauthorize(scope)):
            return False
        tool = await repository.get_tool_config(scope.index_id)
        if not tool or not tool.enabled or tool.tool_type != "solidworks_pdm":
            return False
        if str((tool.connection_config or {}).get("database") or "").casefold() != self.vault.casefold():
            return False
        if self.name not in (f"pdm_{scope.index_id}", f"pdm_{safe_tool_name(tool.name)}"):
            return False
        return await SearchStore(await get_db()).active(scope) == self.generation


async def _access(tool_config_id: str, reauthorize: _Reauthorize | None) -> _PdmAccess:
    scope = SearchScope("pdm", tool_config_id)
    if reauthorize and not await reauthorize(scope):
        raise PermissionError("PDM index not available")
    tool = await repository.get_tool_config(tool_config_id)
    if not tool or not tool.enabled or tool.tool_type != "solidworks_pdm":
        raise PermissionError("PDM index not available")
    vault = (tool.connection_config or {}).get("database")
    if not isinstance(vault, str) or not vault.strip():
        raise PermissionError("PDM index not available")
    db = await get_db()
    generation = await SearchStore(db).active(scope)
    durable_name = f"pdm_{tool_config_id}"
    if generation:
        name = durable_name
        await _check_snapshot_vault(db, name, vault)
    else:
        name = await _legacy_index_name(db, f"pdm_{safe_tool_name(tool.name)}", durable_name) or durable_name
    return _PdmAccess(scope, name, vault, generation, reauthorize)


def _document_filter(document_type: str | None) -> str | None:
    if not document_type:
        return None
    normalized = document_type.strip().upper()
    if normalized not in _ALLOWED_PDM_DOCUMENT_TYPES:
        allowed = ", ".join(sorted(_ALLOWED_PDM_DOCUMENT_TYPES))
        raise _PdmFilterError(f"Invalid document_type filter. Allowed values: {allowed}")
    return f"document_type = '{normalized}'"


PARTIAL_SEMANTIC_NOTE = "Semantic search coverage is partial. Some documents are searchable only by text."


class SearchResult(NamedTuple):
    items: list[dict]
    semantic_unavailable: bool
    semantic_partial: bool = False


async def _native_rows(access: _PdmAccess, query: str, document_type: str | None, limit: int) -> SearchResult:
    extra_where = _document_filter(document_type)
    normalized_type = document_type.strip().upper() if document_type else None

    async def semantic(generation: SearchGeneration, embedding: Sequence[float], depth: int) -> list[SearchHit]:
        if generation != access.generation or not await access.allowed(generation.scope):
            return []
        rows = await search_pgvector_embeddings(
            table_name="pdm_embeddings",
            query_embedding=list(embedding),
            index_name=access.name,
            max_results=depth,
            columns=PDM_COLUMNS,
            extra_where=extra_where,
            logger_override=logger,
        )
        scores = {(str(row["document_id"]), 0): float(row["similarity"]) for row in rows}
        records = await SearchStore(await get_db()).lookup(generation, list(scores))
        return [SearchHit(access.scope, record, scores[record.path, record.ordinal], "semantic") for record in records]

    mode = "text" if access.generation and access.generation.policy.mode == "text" else "hybrid"
    result = await search_server(
        query, scopes=[access.scope], reauthorize=access.allowed, limit=limit, mode=mode, semantic=semantic, document_type=normalized_type
    )
    rows = []
    for hit in result.hits:
        metadata = hit.record.metadata
        if hit.scope != access.scope or str(metadata.get("vault") or "").casefold() != access.vault.casefold():
            continue
        if normalized_type and metadata.get("document_type") != normalized_type:
            continue
        rows.append({**metadata, "content": hit.record.content, "match": hit.channel, "similarity": hit.score})
    partial = mode == "hybrid" and result.coverage.get(access.scope) == "partial"
    return SearchResult(rows[:limit], semantic_unavailable=mode == "hybrid" and not result.semantic_available and not partial, semantic_partial=partial)


async def _search_pdm_rows(
    query: str,
    index_name: str,
    document_type: str | None = None,
    max_results: int = 10,
) -> list[dict]:
    from ragtime.core.app_settings import get_app_settings  # inline-import: keep

    extra_where = _document_filter(document_type)
    app_settings = await get_app_settings()
    use_text = app_settings.get("search_mode") == "text" or app_settings.get("embedding_provider") == "builtin"
    if not use_text and "embedding_config_hash" in app_settings:
        try:
            identity = policy_from_settings(app_settings, dimension=app_settings.get("embedding_dimension"))
            use_text = identity.config_hash != app_settings["embedding_config_hash"]
        except ValueError:
            use_text = True
    if use_text:
        rows = await _lookup_pdm_rows(index_name, part_number=query, max_results=max_results, document_type=document_type)
        matches = []
        for row in rows:
            try:
                state = _pdm_state(row)
            except ValueError:
                continue
            matches.append({**_search_item(row, state, "text"), "content": state.to_embedding_text()})
        return matches
    embeddings = await get_embeddings_model(
        app_settings,
        return_none_on_error=True,
        logger_override=logger,
    )
    if embeddings is None:
        raise _PdmConfigurationError(build_embedding_configuration_error(app_settings, operation="query"))
    embedding = await embeddings.aembed_query(query)
    return await search_pgvector_embeddings(
        table_name="pdm_embeddings",
        query_embedding=embedding,
        index_name=index_name,
        max_results=max_results,
        columns=PDM_COLUMNS,
        extra_where=extra_where,
        logger_override=logger,
    )


async def search_pdm_index(
    query: str,
    index_name: str,
    document_type: str | None = None,
    max_results: int = 10,
    *,
    tool_config_id: str | None = None,
    reauthorize: _Reauthorize | None = None,
) -> str:
    """
    Search PDM embeddings for relevant document information.

    Args:
        query: Natural language query about PDM documents (parts, assemblies, etc.)
        index_name: The PDM index name (usually 'pdm_{tool_name}')
        document_type: Optional filter: SLDPRT, SLDASM, SLDDRW, or None for all
        max_results: Maximum number of results to return

    Returns:
        Formatted string with matching PDM documents
    """
    try:
        access = await _access(tool_config_id, reauthorize) if tool_config_id else None
        notice = ""
        if access and access.generation:
            native = await _native_rows(access, query, document_type, max_results)
            results = native.items
            if native.semantic_partial:
                notice = f"Warning: {PARTIAL_SEMANTIC_NOTE}\n\n"
        else:
            results = await _search_pdm_rows(query, access.name if access else index_name, document_type, max_results)
        if access and not await access.allowed(access.scope):
            return "Error: PDM index not available"

        if not results:
            return notice + "No matching documents found in PDM index."

        output_parts = []
        for result in results:
            similarity = result.get("similarity", 0)
            content = result.get("content", "")
            filename = result.get("filename", "")
            doc_type = result.get("document_type", "")
            part_number = result.get("part_number", "")

            header = f"[{filename}]"
            if part_number:
                header += f" (PN: {part_number})"
            header += f" [{doc_type}]"
            if result.get("match"):
                header += f" (document_id: {result['document_id']}, {result['match']}, checked-in snapshot)"
            else:
                header += f" (similarity: {similarity:.3f})"

            output_parts.append(f"{header}\n{content}")

        return notice + "\n\n---\n\n".join(output_parts)

    except (EmbeddingOperationError, _PdmFilterError, _PdmConfigurationError) as e:
        logger.error(f"Error searching PDM index: {e}")
        return f"Error: {str(e)}"
    except Exception as e:
        if tool_config_id:
            logger.warning("PDM search unavailable: %s", type(e).__name__)
            return "Error: PDM index not available"
        logger.error(f"Error searching PDM index: {e}")
        return f"Error searching PDM: {str(e)}"


def _escape_like(value: str) -> str:
    """Escape a user string for a PostgreSQL LIKE pattern."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


async def _lookup_pdm_rows(
    index_name: str,
    document_id: int | None = None,
    filename: str | None = None,
    part_number: str | None = None,
    max_results: int = 10,
    *,
    offset: int = 0,
    document_type: str | None = None,
) -> list[dict]:
    limit = max(1, min(50, int(max_results)))
    filters = ["index_name = $1"]
    params: list[Any] = [index_name]
    if document_id is not None:
        params.append(int(document_id))
        filters.append(f"document_id = ${len(params)}")
    if filename:
        params.append(f"%{_escape_like(filename)}%")
        filters.append(f"filename ILIKE ${len(params)} ESCAPE '\\'")
    if part_number:
        params.append(f"%{_escape_like(part_number)}%")
        filters.append(f"(part_number ILIKE ${len(params)} ESCAPE '\\' OR state_json::text ILIKE ${len(params)} ESCAPE '\\')")
    if document_type:
        params.append(f"%.{document_type.casefold()}")
        filters.append(f"lower(filename) LIKE ${len(params)}")
    order_by = _lookup_order_by(filename, params)
    page = f"LIMIT {limit} OFFSET {max(0, int(offset))}"
    query = (
        "SELECT document_id, filename, part_number, target_revision, state_json, extracted_at "
        "FROM pdm_document_state WHERE " + " AND ".join(filters) + f" {order_by} {page}"
    )
    db: Any = await get_db()
    return await db.query_raw(query, *params)


def pdm_ordinal_key(value: str) -> str:
    """Conservatively approximate .NET's ordinal ignore-case comparison."""
    return "".join(upper if len(upper := char.upper()) == 1 else char for char in value)


def valid_pdm_sample_path(path: str) -> bool:
    """Match the agent's vault-relative path validation."""
    try:
        if not path or len(path.encode("utf-16-le")) // 2 > 260:
            return False
    except UnicodeEncodeError:
        return False
    path = path.replace("/", "\\")
    if not path.startswith("\\") or path.startswith("\\\\") or any(ord(c) < 32 or ord(c) == 127 or c in ':*?"<>|' for c in path):
        return False
    if path == "\\":
        return True
    if path.endswith("\\"):
        path = path[:-1]
    return all(segment and segment not in (".", "..") and not segment.startswith(" ") and not segment.endswith((" ", ".")) for segment in path[1:].split("\\"))


async def sample_pdm_paths_by_top_folder(index_name: str) -> dict[str, list[str]]:
    """Sample indexed vault paths without loading the entire index."""
    db: Any = await get_db()
    rows = await db.query_raw(
        "SELECT filename, state_json->'folder_paths' AS folder_paths FROM pdm_document_state WHERE index_name = $1 "
        "ORDER BY CASE WHEN lower(filename) ~ '\\.(sldprt|sldasm|slddrw)$' THEN 0 ELSE 1 END, "
        "extracted_at DESC NULLS LAST LIMIT 10000",
        index_name,
    )
    folders: dict[tuple[str, str], tuple[str, list[str]]] = {}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        filename, folder_paths = row.get("filename"), row.get("folder_paths")
        if isinstance(folder_paths, str):
            try:
                folder_paths = json.loads(folder_paths)
            except ValueError:
                continue
        if not isinstance(filename, str) or not isinstance(folder_paths, list):
            continue
        for folder_path in folder_paths:
            if not isinstance(folder_path, str):
                continue
            base = folder_path.replace("/", "\\")
            if base and not base.startswith("\\"):
                base = "\\" + base
            path = (base + ("" if base.endswith("\\") else "\\") + filename.replace("/", "\\")) if base else "\\" + filename.replace("/", "\\")
            if not valid_pdm_sample_path(path):
                continue
            parts = path.strip("\\").split("\\")
            folder = "\\" + parts[0] if len(parts) > 1 else "\\"
            key = (pdm_ordinal_key(folder), folder.casefold())
            if key not in folders and len(folders) >= 40:
                continue
            items = folders.setdefault(key, (folder, []))[1]
            path_key = (pdm_ordinal_key(path), path.casefold())
            if path_key not in seen and len(items) < 2:
                items.append(path)
                seen.add(path_key)
    return {folder: items for folder, items in folders.values()}


def _lookup_order_by(filename: str | None, params: list[Any]) -> str:
    """Rank exact filename (with or without extension), then prefix, then CAD files, then the rest.

    CAD files come first within a tier; ties are ordered by filename.
    """
    whens: list[str] = []
    if filename:
        term = filename.casefold()
        pattern = _escape_like(term)
        params.extend([term, f"{pattern}.%", f"{pattern}%"])
        exact, dotted, prefix = f"${len(params) - 2}", f"${len(params) - 1}", f"${len(params)}"
        whens.append(f"WHEN lower(filename) = {exact} OR lower(filename) LIKE {dotted} ESCAPE '\\' THEN 0")
        whens.append(f"WHEN lower(filename) LIKE {prefix} ESCAPE '\\' THEN 1")
    cad = " OR ".join(f"lower(filename) LIKE '%{extension}'" for extension in _CAD_EXTENSIONS)
    whens.append(f"WHEN {cad} THEN 2")
    return f"ORDER BY CASE {' '.join(whens)} ELSE 3 END, CASE WHEN {cad} THEN 0 ELSE 1 END, filename, document_id"


async def lookup_pdm_documents(
    index_name: str,
    document_id: int | None = None,
    filename: str | None = None,
    part_number: str | None = None,
    configuration: str | None = None,
    max_results: int = 10,
    *,
    tool_config_id: str | None = None,
    reauthorize: _Reauthorize | None = None,
) -> str:
    """Look up deterministic checked-in PDM document snapshots without embeddings."""
    if document_id is None and not filename and not part_number:
        return "Error: Provide document_id, filename, or part_number."
    try:
        access = await _access(tool_config_id, reauthorize) if tool_config_id else None
        rows = await _lookup_pdm_rows(access.name if access else index_name, document_id, filename, part_number, max_results)
        if access and not await access.allowed(access.scope):
            return "Error: PDM index not available"
    except Exception as exc:
        if tool_config_id:
            logger.warning("PDM lookup unavailable: %s", type(exc).__name__)
            return "Error: PDM index not available"
        logger.error(f"Error looking up PDM documents: {exc}")
        return f"Error looking up PDM documents: {exc}"

    output: list[str] = []
    for row in rows or []:
        try:
            raw_state = row.get("state_json", {})
            if isinstance(raw_state, str):
                raw_state = json.loads(raw_state)
            state = PdmDocumentStateModel.model_validate(raw_state)
        except Exception as exc:
            logger.warning(f"Skipping invalid PDM document state: {exc}")
            continue
        header = f"[{state.filename}]"
        if state.part_number:
            header += f" (PN: {state.part_number})"
        lines = [
            f"{header} [{state.document_type}] target revision {state.target_revision}",
            "Source: indexed snapshot (checked-in view)",
            f"Extracted at: {row.get('extracted_at', '')}",
        ]
        if state.folder_paths:
            lines.append("Folders: " + ", ".join(sorted(state.folder_paths)))
        if state.warnings:
            lines.append("Warnings: " + "; ".join(state.warnings))
        flags = []
        if state.membership_fallback:
            flags.append("membership fallback")
        if state.has_beyond_latest_values:
            flags.append("values beyond latest excluded")
        if flags:
            lines.append("Flags: " + ", ".join(flags))
        if state.document_values:
            lines.append("@ document values:")
            for value in sorted(state.document_values.values(), key=lambda item: (item.variable_id, item.variable_name)):
                if value.is_blank:
                    lines.append(f"- {value.variable_name}: (empty, cleared at v{value.origin_revision})")
                else:
                    lines.append(f"- {value.variable_name}: {value.value_text} (v{value.origin_revision})")
        configurations = state.configurations
        if configuration is not None:
            is_document_scope = configuration.casefold() == "@"
            configurations = [] if is_document_scope else [item for item in configurations if item.name.casefold() == configuration.casefold()]
            if not configurations and not is_document_scope:
                available = ", ".join(item.name for item in state.configurations) or "none"
                lines.append(f"No configuration named {configuration}; available: {available}")
        for item in sorted(configurations, key=lambda entry: entry.configuration_id):
            lines.append(f"Configuration: {item.name} (ID: {item.configuration_id})")
            for value in sorted(item.values.values(), key=lambda entry: (entry.variable_id, entry.variable_name)):
                if value.is_blank:
                    lines.append(f"- {value.variable_name}: (empty, cleared at v{value.origin_revision})")
                else:
                    lines.append(f"- {value.variable_name}: {value.value_text} (v{value.origin_revision})")
        output.append("\n".join(lines))
    return "\n\n---\n\n".join(output) if output else "No matching documents found in PDM index."


def _pdm_state(row: dict) -> PdmDocumentStateModel:
    raw = row.get("state_json", {})
    return PdmDocumentStateModel.model_validate(json.loads(raw) if isinstance(raw, str) else raw)


def _pdm_vault_paths(folders: list[str], filename: str) -> list[str]:
    paths: dict[str, str] = {}
    for folder in folders:
        segments = [segment for segment in (folder.replace("/", "\\") + "\\" + filename.replace("/", "\\")).split("\\") if segment]
        path = "\\" + "\\".join(segments)
        paths.setdefault(path.casefold(), path)
    return sorted(paths.values(), key=lambda path: (path.casefold(), path))


def _pdm_values(values: dict) -> dict:
    return {value.variable_name: "" if value.is_blank else value.value_text for value in values.values()}


def _iso_timestamp(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _pdm_lookup_item(state: PdmDocumentStateModel, extracted_at: Any) -> dict:
    return {
        "document_id": state.document_id,
        "filename": state.filename,
        "document_type": state.document_type,
        "part_number": state.part_number,
        "description": state.description,
        "revision": state.target_revision,
        "vault_paths": _pdm_vault_paths(state.folder_paths, state.filename),
        "extracted_at": _iso_timestamp(extracted_at),
        "document_values": _pdm_values(state.document_values),
        "configurations": [{"name": item.name, "values": _pdm_values(item.values)} for item in state.configurations],
        "bom": [item.model_dump() for item in state.bom_components],
        "warnings": state.warnings,
    }


class LookupPage(NamedTuple):
    """One lookup page. `positions` are the 1-based source row numbers of `items`; `examined` counts rows read."""

    items: list[dict]
    positions: list[int]
    has_more: bool
    examined: int


def _pdm_summary_item(state: PdmDocumentStateModel, extracted_at: Any, configuration: str | None) -> dict:
    names = [item.name for item in _narrowed_configurations(state, configuration)]
    return {
        "document_id": state.document_id,
        "filename": state.filename,
        "document_type": state.document_type,
        "part_number": state.part_number,
        "description": state.description,
        "revision": state.target_revision,
        "vault_paths": _pdm_vault_paths(state.folder_paths, state.filename),
        "extracted_at": _iso_timestamp(extracted_at),
        "configuration_names": names[:SUMMARY_CONFIGURATION_LIMIT],
        "configuration_count": len(state.configurations),
        "bom_count": len(state.bom_components),
    }


def _narrowed_configurations(state: PdmDocumentStateModel, configuration: str | None) -> list:
    if configuration is None:
        return list(state.configurations)
    name = configuration.casefold()
    return [] if name == "@" else [item for item in state.configurations if item.name.casefold() == name]


def _narrow_configurations(state: PdmDocumentStateModel, configuration: str | None) -> PdmDocumentStateModel:
    if configuration is None:
        return state
    return state.model_copy(update={"configurations": _narrowed_configurations(state, configuration)})


def _matched_on(state: PdmDocumentStateModel, filename: str | None, part_number: str | None) -> str:
    if filename and filename.casefold() in state.filename.casefold():
        return "filename"
    if part_number and part_number.casefold() in (state.part_number or "").casefold():
        return "part_number"
    if filename or part_number:
        return "properties"
    return "document_id"


async def lookup_pdm_document_page(
    index_name: str,
    document_id: int | None = None,
    filename: str | None = None,
    part_number: str | None = None,
    *,
    limit: int = 10,
    offset: int = 0,
    document_type: str | None = None,
    configuration: str | None = None,
    detail: str = "summary",
    tool_config_id: str | None = None,
    reauthorize: _Reauthorize | None = None,
) -> LookupPage:
    """Return one page of checked-in PDM document snapshots, with the source row position of each item."""
    if document_id is None and not filename and not part_number:
        raise ValueError("Provide document_id, filename, or part_number.")
    access = await _access(tool_config_id, reauthorize) if tool_config_id else None
    rows = (
        await _lookup_pdm_rows(access.name if access else index_name, document_id, filename, part_number, limit + 1, offset=offset, document_type=document_type)
        or []
    )
    if access and not await access.allowed(access.scope):
        raise PermissionError("PDM index not available")
    examined = rows[:limit]
    items: list[dict] = []
    positions: list[int] = []
    for position, row in enumerate(examined, start=1):
        try:
            state = _pdm_state(row)
        except Exception as exc:
            logger.warning(f"Skipping invalid PDM document state: {exc}")
            continue
        if detail == "full":
            item = _pdm_lookup_item(_narrow_configurations(state, configuration), row.get("extracted_at"))
        else:
            item = _pdm_summary_item(state, row.get("extracted_at"), configuration)
        items.append({**item, "matched_on": _matched_on(state, filename, part_number)})
        positions.append(position)
    return LookupPage(items, positions, len(rows) > limit, len(examined))


def _is_identifier_query(query: str) -> bool:
    return re.fullmatch(r"\S+", query) is not None and any(char.isdigit() for char in query)


def _is_filename_prefix(filename: str, query: str) -> bool:
    return filename.casefold().startswith(query.casefold())


def _search_item(row: dict, state: PdmDocumentStateModel | None, match: str) -> dict:
    filename = state.filename if state else row.get("filename", "")
    return {
        "document_id": row.get("document_id"),
        "filename": filename,
        "document_type": state.document_type if state else row.get("document_type"),
        "part_number": state.part_number if state else row.get("part_number"),
        "description": state.description if state else None,
        "revision": state.target_revision if state else None,
        "vault_paths": _pdm_vault_paths(state.folder_paths if state else [row.get("folder_path") or ""], filename),
        "similarity": row.get("similarity", 0),
        "configurations": [item.name for item in state.configurations] if state else [],
        "bom_count": len(state.bom_components) if state else 0,
        "match": match,
    }


async def _identifier_hits(query: str, index_name: str, document_type: str | None) -> list[dict]:
    """Filename-prefix matches for a one-token query that contains a digit, such as a part number."""
    if not _is_identifier_query(query):
        return []
    rows = await _lookup_pdm_rows(index_name, filename=query, max_results=IDENTIFIER_HIT_LIMIT, document_type=document_type) or []
    hits = []
    for row in rows:
        try:
            state = _pdm_state(row)
        except Exception as exc:
            logger.warning(f"Skipping invalid PDM document state: {exc}")
            continue
        if _is_filename_prefix(state.filename, query):
            hits.append(_search_item(row, state, "filename"))
    return hits


async def _semantic_items(rows: list[dict], index_name: str) -> list[dict]:
    if not rows:
        return []
    db: Any = await get_db()
    ids = list({row["document_id"] for row in rows if row.get("document_id") is not None})
    placeholders = ", ".join(f"${position}" for position in range(2, len(ids) + 2))
    states = (
        await db.query_raw(
            f"SELECT document_id, state_json FROM pdm_document_state WHERE index_name = $1 AND document_id IN ({placeholders})",
            index_name,
            *ids,
        )
        if ids
        else []
    )
    by_id = {}
    for row in states or []:
        try:
            by_id[row["document_id"]] = _pdm_state(row)
        except Exception as exc:
            logger.warning(f"Skipping invalid PDM document state: {exc}")
    return [_search_item(row, by_id.get(row.get("document_id")), row.get("match", "semantic")) for row in rows]


async def search_pdm_documents(
    query: str,
    index_name: str,
    document_type: str | None = None,
    max_results: int = 10,
    *,
    tool_config_id: str | None = None,
    reauthorize: _Reauthorize | None = None,
) -> SearchResult:
    access = await _access(tool_config_id, reauthorize) if tool_config_id else None
    if access:
        index_name = access.name
    try:
        hits = await _identifier_hits(query, index_name, document_type)
    except Exception as exc:
        raise RuntimeError(f"Error searching PDM: {exc}") from exc
    hit_ids = {hit["document_id"] for hit in hits}
    if access and access.generation:
        native = await _native_rows(access, query, document_type, max_results)
        if not await access.allowed(access.scope):
            raise PermissionError("PDM index not available")
        for row in native.items:
            if row["document_id"] not in hit_ids:
                hits.append({key: value for key, value in row.items() if key not in ("content", "vault")})
        return native._replace(items=hits[:max_results])
    try:
        rows = await _search_pdm_rows(query, index_name, document_type, max_results)
    except (EmbeddingOperationError, _PdmConfigurationError) as exc:
        if not hits or (access and not await access.allowed(access.scope)):
            raise
        logger.warning(f"Semantic PDM search unavailable; returning filename matches: {exc}")
        return SearchResult(hits[:max_results], semantic_unavailable=True)
    except _PdmFilterError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Error searching PDM: {exc}") from exc
    semantic = await _semantic_items([row for row in rows if row.get("document_id") not in hit_ids], index_name)
    if access and not await access.allowed(access.scope):
        raise PermissionError("PDM index not available")
    return SearchResult((hits + semantic)[:max_results], semantic_unavailable=False)


async def get_pdm_index_summary(index_name: str) -> dict:
    db: Any = await get_db()
    rows = await db.query_raw(
        "SELECT COUNT(*) AS count, MAX(extracted_at) AS newest FROM pdm_document_state WHERE index_name = $1",
        index_name,
    )
    metadata = await db.query_raw(
        "SELECT COUNT(*) AS count, MAX(last_indexed) AS newest FROM pdm_document_metadata WHERE index_name = $1",
        index_name,
    )
    state = rows[0] if rows else {}
    fallback = metadata[0] if metadata else {}
    timestamps = [value for value in (state.get("newest"), fallback.get("newest")) if value is not None]
    newest = max(timestamps) if timestamps else None
    last_indexed_at = None
    if newest is not None:
        last_indexed_at = newest.isoformat() if hasattr(newest, "isoformat") else newest
    return {
        "last_indexed_at": last_indexed_at,
        "document_count": int(state.get("count") or fallback.get("count") or 0),
    }
