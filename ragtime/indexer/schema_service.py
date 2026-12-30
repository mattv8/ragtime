"""
Schema Indexer Service - Creates and manages text and hybrid schema indexes for SQL databases.

This service handles:
- Introspecting database schemas from PostgreSQL, MSSQL, and MySQL/MariaDB
- Converting schema definitions to embeddable text chunks
- Storing embeddings in PostgreSQL using pgvector
- Progress tracking and job management
- Incremental indexing based on schema hash

Each table becomes one embedding chunk containing:
- Table name and type (TABLE/VIEW)
- All column definitions with types and constraints
- Primary key information
- Foreign key relationships
- Index definitions
"""

import asyncio
import hashlib
import json
import subprocess
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, cast

from ragtime.core.database import get_db
from ragtime.core.docker_ssh import docker_ssh_config_from_dict, execute_docker_command_on_remote_host
from ragtime.core.logging import get_logger
from ragtime.core.ssh import (
    SSHConfig,
    SSHTunnel,
    build_ssh_tunnel_config,
    ssh_tunnel_config_from_dict,
)
from ragtime.desktop_db_types import Json
from ragtime.indexer.embedding_errors import EmbeddingOperationError, build_embedding_configuration_error
from ragtime.indexer.models import (
    AppSettings,
    SchemaIndexConfig,
    SchemaIndexJob,
    SchemaIndexJobResponse,
    SchemaIndexStatus,
    TableSchemaInfo,
)
from ragtime.indexer.repository import repository
from ragtime.indexer.utils import safe_tool_name
from ragtime.indexer.vector_utils import (
    SCHEMA_COLUMNS,
    ensure_embedding_column,
    ensure_pgvector_extension,
    get_embeddings_model,
    get_external_embedding_dimension,
    search_pgvector_embeddings,
)
from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.indexing import begin_index
from ragtime.search.job_intent import JobContext, JobIntent, JobIntentError, check_source, load_retry_intent, prepare_job, verify_job
from ragtime.search.policy import compatible, resolve_policy
from ragtime.search.retrieval import format_hit
from ragtime.search.retrieval.server import search_server
from ragtime.search.storage import SearchStore

logger = get_logger(__name__)


# =============================================================================
# Database Type Constants
# =============================================================================

DB_TYPE_POSTGRES = "postgres"
DB_TYPE_MSSQL = "mssql"
DB_TYPE_MYSQL = "mysql"

# Tool types that support schema indexing
SCHEMA_INDEXER_CAPABLE_TYPES = frozenset({DB_TYPE_POSTGRES, DB_TYPE_MSSQL, DB_TYPE_MYSQL})


def _table_hash(table: TableSchemaInfo) -> str:
    definition = table.model_dump(mode="json", exclude={"row_count_estimate"})
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def _schema_record(table: TableSchemaInfo, schema_hash: str) -> SearchRecord:
    identifiers = [table.table_schema, table.table_name, table.full_name, *table.primary_key]
    for column in table.columns:
        name = column["name"]
        identifiers.extend((name, f"{table.table_name}.{name}", f"{table.full_name}.{name}"))
    for item in (*table.indexes, *table.check_constraints, *table.foreign_keys):
        identifiers.extend((item.get("name", ""), item.get("references_table", ""), *item.get("references_columns", [])))
    metadata = table.model_dump(mode="json", exclude={"row_count_estimate"})
    metadata.update(
        schema_hash=schema_hash,
        column_count=len(table.columns),
        has_pk=bool(table.primary_key),
        fk_count=len(table.foreign_keys),
        index_count=len(table.indexes),
        row_estimate=table.row_count_estimate,
    )
    return SearchRecord(table.full_name, table.to_embedding_text(), identifiers=tuple(dict.fromkeys(filter(None, identifiers))), metadata=metadata)


def _vector_name(scope: SearchScope) -> str:
    return f"schema_{scope.index_id}"


async def _schema_semantic(generation: SearchGeneration, vector: Sequence[float], limit: int) -> list[SearchHit]:
    scope = generation.scope
    if scope.source != "schema" or generation.policy.dimension != len(vector):
        return []
    rows = await search_pgvector_embeddings(
        table_name="schema_embeddings",
        query_embedding=list(vector),
        index_name=_vector_name(scope),
        max_results=limit,
        columns=SCHEMA_COLUMNS,
        logger_override=logger,
    )
    matches = {(row["table_name"], 0): row for row in rows if row["index_name"] == _vector_name(scope)}
    records = await SearchStore(await get_db()).lookup(generation, list(matches))
    hits = []
    for record in records:
        row = matches.get((record.path, record.ordinal))
        if row and row["content"] == record.content and row["metadata"].get("config_hash") == generation.policy.config_hash:
            hits.append(SearchHit(scope, record, row["similarity"], "semantic"))
    return hits


class SchemaIndexerService:
    """Service for creating and managing SQL database schema indexes with pgvector."""

    def __init__(self) -> None:
        self._active_jobs: Dict[str, SchemaIndexJob] = {}
        self._active_tasks: Dict[str, asyncio.Task] = {}  # prevent GC of fire-and-forget tasks
        self._cancellation_flags: Dict[str, bool] = {}  # job_id -> should_cancel

    # =========================================================================
    # Public API
    # =========================================================================

    async def trigger_index(
        self,
        tool_config_id: str,
        tool_type: str,
        connection_config: dict,
        full_reindex: bool = False,
        tool_name: str | None = None,
        *,
        search_mode: str | None = None,
        adopt_search_settings: bool = False,
        retry_intent: JobIntent | None = None,
    ) -> SchemaIndexJob:
        """
        Trigger schema indexing for a SQL database tool.

        Args:
            tool_config_id: The tool configuration ID
            tool_type: Caller hint; the live tool determines the engine and connection
            connection_config: Caller configuration, superseded by the verified tool
            full_reindex: If True, re-index all tables regardless of hash
            tool_name: Caller display hint, superseded by the verified tool name

        Returns:
            The created SchemaIndexJob
        """
        if not isinstance(tool_config_id, str) or not tool_config_id.strip():
            raise JobIntentError()
        context = await prepare_job(
            SearchScope("schema", tool_config_id),
            full_reindex=full_reindex,
            search_mode=search_mode,
            adopt_search_settings=adopt_search_settings,
            retry_intent=retry_intent,
        )
        existing_job = await self.get_active_job(tool_config_id)
        if existing_job and existing_job.status in (
            SchemaIndexStatus.PENDING,
            SchemaIndexStatus.INDEXING,
        ):
            if retry_intent is not None:
                raise JobIntentError()
            logger.info(f"Schema index job already running for tool {tool_config_id}")
            return existing_job

        # Create job - use tool_name for display, but still key by tool_config_id
        job_id = str(uuid.uuid4())
        safe_name = safe_tool_name(context.tool_name) or tool_config_id
        index_name = f"schema_{safe_name}"

        job = SchemaIndexJob(
            id=job_id,
            tool_config_id=tool_config_id,
            status=SchemaIndexStatus.PENDING,
            index_name=index_name,
            created_at=datetime.now(timezone.utc),
        )

        # Store job in database
        await self._create_job(job, context.intent)
        self._active_jobs[job_id] = job
        self._cancellation_flags[job_id] = False

        # Start background processing — hold a strong reference so the task
        # is not garbage-collected before completion (asyncio keeps only weak refs).
        task = asyncio.create_task(self._process_index(job, context.tool_type, context.connection_config, context.intent.full_reindex, intent=context.intent))
        self._active_tasks[job_id] = task

        logger.info(f"Started schema indexing job {job_id} for tool {tool_config_id}")
        return job

    async def get_job_status(self, job_id: str) -> Optional[SchemaIndexJobResponse]:
        """Get the current status of a schema indexing job."""
        # Check in-memory first
        if job_id in self._active_jobs:
            return self.job_to_response(self._active_jobs[job_id])

        # Fall back to database
        return await self._get_job_from_db(job_id)

    async def get_active_job(self, tool_config_id: str) -> Optional[SchemaIndexJob]:
        """Get any active job for a tool config."""
        # Check in-memory first
        for job in self._active_jobs.values():
            if job.tool_config_id == tool_config_id:
                return job

        # Check database for pending/indexing jobs
        try:
            db = await get_db()
            prisma_job = await db.schemaindexjob.find_first(
                where=cast(
                    Any,
                    {
                        "toolConfigId": tool_config_id,
                        "status": {"in": ["pending", "indexing"]},
                    },
                ),
                order={"createdAt": "desc"},
            )
            if prisma_job:
                return self._prisma_job_to_model(prisma_job)
        except Exception as e:
            logger.warning(f"Error checking for active schema job: {e}")

        return None

    async def get_latest_job(self, tool_config_id: str) -> Optional[SchemaIndexJobResponse]:
        """Get the most recent job for a tool config."""
        try:
            db = await get_db()
            prisma_job = await db.schemaindexjob.find_first(
                where={"toolConfigId": tool_config_id},
                order={"createdAt": "desc"},
            )
            if prisma_job:
                job = self._prisma_job_to_model(prisma_job)
                return self.job_to_response(job)
        except Exception as e:
            logger.warning(f"Error getting latest schema job: {e}")

        return None

    async def cancel_job(self, job_id: str) -> bool:
        """Request cancellation of an active job."""
        # Check if job is active in memory
        if job_id in self._cancellation_flags:
            self._cancellation_flags[job_id] = True
            if job_id in self._active_jobs:
                self._active_jobs[job_id].cancel_requested = True
            logger.info(f"Cancellation requested for schema job {job_id}")
            return True

        # Check database for orphaned jobs (running in DB but not in memory)
        db: Any = await get_db()
        prisma_job = await db.schemaindexjob.find_unique(where={"id": job_id})
        if not prisma_job:
            return False

        # Can only cancel pending/indexing jobs
        if prisma_job.status in ("pending", "indexing"):
            # Job is not running in memory but stuck in DB - directly mark as cancelled
            logger.info(f"Directly cancelling orphaned schema job {job_id} (not in active jobs)")
            await db.schemaindexjob.update(
                where={"id": job_id},
                data={
                    "status": "cancelled",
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
                UPDATE schema_index_jobs
                SET status = 'failed',
                    error_message = 'Job interrupted by server restart',
                    completed_at = NOW()
                WHERE status IN ('pending', 'indexing')
                RETURNING id
                """
            )

            # result is the count of updated rows
            count = result if isinstance(result, int) else 0
            if count > 0:
                logger.info(f"Cleaned up {count} orphaned schema indexing job(s)")
            return count

        except Exception as e:
            logger.warning(f"Failed to clean up orphaned schema jobs: {e}")
            return 0

    async def shutdown(self) -> None:
        """Shutdown the service and clear active job tracking."""
        logger.info("Schema indexer service shutting down")
        for job_id, task in list(self._active_tasks.items()):
            if task.done():
                continue
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            logger.info(f"Cancelled schema indexing task {job_id}")

        self._active_tasks.clear()
        self._active_jobs.clear()
        self._cancellation_flags.clear()

    async def list_all_jobs(self, limit: int = 50) -> List[SchemaIndexJobResponse]:
        """
        List all schema indexing jobs across all tools.

        Args:
            limit: Maximum number of jobs to return

        Returns:
            List of schema job responses, sorted by created_at desc
        """
        jobs: List[SchemaIndexJobResponse] = []

        try:
            db = await get_db()

            # Get jobs from database
            db_jobs = await db.schemaindexjob.find_many(
                take=limit,
                order={"createdAt": "desc"},
            )

            for db_job in db_jobs:
                # Check if this job is still active in memory (fresher data)
                if db_job.id in self._active_jobs:
                    jobs.append(self.job_to_response(self._active_jobs[db_job.id]))
                else:
                    # Use database data - convert to model first
                    job = self._prisma_job_to_model(db_job)
                    jobs.append(self.job_to_response(job, cancel_requested_override=False))

        except Exception as e:
            logger.warning(f"Error listing schema jobs: {e}")

        return jobs

    async def retry_job(self, job_id: str) -> Optional[SchemaIndexJob]:
        """
        Retry a failed or cancelled schema indexing job.

        Args:
            job_id: The job ID to retry

        Returns:
            New job if successful, None if original job not found or not retryable
        """
        db = await get_db()
        db_job = await db.schemaindexjob.find_unique(where={"id": job_id})
        if not db_job or str(db_job.status) not in ("failed", "cancelled"):
            return None
        tool_id = getattr(db_job, "toolConfigId", None)
        if not isinstance(tool_id, str) or not tool_id.strip():
            raise JobIntentError()
        intent = load_retry_intent(db_job, SearchScope("schema", tool_id))
        context = await verify_job(intent)
        return await self.trigger_index(
            tool_config_id=tool_id,
            tool_type=context.tool_type,
            connection_config=context.connection_config,
            full_reindex=intent.full_reindex,
            tool_name=safe_tool_name(context.tool_name) or None,
            search_mode=intent.search_mode,
            adopt_search_settings=intent.adopt_search_settings,
            retry_intent=intent,
        )

    async def delete_index(self, tool_config_id: str, tool_name: str | None = None) -> Tuple[bool, str]:
        """
        Delete all schema embeddings for a tool config.

        Args:
            tool_config_id: The tool configuration ID
            tool_name: Safe tool name used in index_name (preferred)

        Returns:
            Tuple of (success, message)
        """
        # Try tool_name first (new convention), then tool_config_id (legacy)
        names_to_delete = []
        if tool_name:
            names_to_delete.append(f"schema_{tool_name}")
        scope = SearchScope("schema", tool_config_id)
        names_to_delete.append(_vector_name(scope))

        try:
            db = await get_db()

            total_deleted = 0
            for index_name in names_to_delete:
                # Delete embeddings
                result = await db.execute_raw("DELETE FROM schema_embeddings WHERE index_name = $1", index_name)
                deleted_count = result if isinstance(result, int) else 0
                total_deleted += deleted_count

            await SearchStore(db).delete(scope)
            # Delete jobs
            await db.schemaindexjob.delete_many(where={"toolConfigId": tool_config_id})

            logger.info(f"Deleted schema index for tool {tool_config_id}: {total_deleted} embeddings removed")
            return True, f"Deleted {total_deleted} schema embeddings"

        except Exception as e:
            logger.error(f"Error deleting schema index: {e}")
            return False, str(e)

    async def get_embedding_count(self, tool_config_id: str, tool_name: str | None = None) -> int:
        """Get the number of schema embeddings for a tool.

        Args:
            tool_config_id: The tool configuration ID (for backwards compatibility)
            tool_name: Safe tool name used in index_name (preferred)

        Returns:
            Number of embeddings, checking both naming conventions
        """
        # Try tool_name first (new convention), then tool_config_id (legacy)
        names_to_check = []
        if tool_name:
            names_to_check.append(f"schema_{tool_name}")
        names_to_check.append(f"schema_{tool_config_id}")

        try:
            db = await get_db()
            scope = SearchScope("schema", tool_config_id)
            if await SearchStore(db).active(scope):
                rows = await db.query_raw(
                    """SELECT count(*) AS count FROM native_search_files f
                       JOIN native_search_scopes s ON s.id = f.scope_id
                       WHERE s.source = $1 AND s.index_id = $2 AND NOT f.staged""",
                    scope.source,
                    scope.index_id,
                )
                return int(rows[0]["count"])
            for index_name in names_to_check:
                result = await db.query_raw("SELECT COUNT(*) AS count FROM schema_embeddings WHERE index_name = $1", index_name)
                if result and int(result[0].get("count", 0)) > 0:
                    return int(result[0].get("count", 0))
        except Exception as e:
            logger.warning(f"Error getting embedding count: {e}")
        return 0

    # =========================================================================
    # Schema Introspection
    # =========================================================================

    async def test_connection(self, tool_type: str, connection_config: dict) -> tuple[bool, str | None]:
        """
        Test database connectivity before starting indexing.

        Returns:
            Tuple of (success, error_message)
        """
        try:
            if tool_type == DB_TYPE_POSTGRES:
                host = connection_config.get("host", "")
                port = connection_config.get("port", 5432)
                user = connection_config.get("user", "")
                password = connection_config.get("password", "")
                database = connection_config.get("database", "")
                container = connection_config.get("container", "")

                # Set up SSH tunnel if configured
                tunnel: SSHTunnel | None = None
                if container:
                    host = ""
                tunnel_cfg_dict = build_ssh_tunnel_config(connection_config, host, port)
                if tunnel_cfg_dict and host:
                    tunnel_cfg = ssh_tunnel_config_from_dict(tunnel_cfg_dict, default_remote_port=5432)
                    if tunnel_cfg:
                        tunnel = SSHTunnel(tunnel_cfg)
                        local_port = tunnel.start()
                        host = "127.0.0.1"
                        port = local_port

                try:
                    docker_ssh_config = docker_ssh_config_from_dict(connection_config, timeout=60) if container else None
                    # Simple SELECT 1 to verify connection
                    result = await self._execute_postgres_query(
                        "SELECT 1 AS ok",
                        host,
                        port,
                        user,
                        password,
                        database,
                        container,
                        docker_ssh_config,
                    )
                    if not result:
                        return False, "Connection test returned no results"
                    return True, None
                finally:
                    if tunnel:
                        tunnel.stop()
            elif tool_type == DB_TYPE_MSSQL:
                # For MSSQL, we'll test during introspection
                # as it uses pymssql which handles connection testing
                return True, None
            elif tool_type == DB_TYPE_MYSQL:
                # For MySQL, we'll test during introspection
                # as it uses pymysql which handles connection testing
                return True, None
            else:
                return False, f"Unsupported database type: {tool_type}"
        except Exception as e:
            error_msg = str(e)
            # Extract meaningful error from full traceback
            if "password authentication failed" in error_msg.lower():
                return (
                    False,
                    "Password authentication failed. Check username and password.",
                )
            if "could not connect" in error_msg.lower() or "connection refused" in error_msg.lower():
                return False, "Could not connect to database. Check host and port."
            if "does not exist" in error_msg.lower():
                return False, "Database does not exist. Check database name."
            return False, f"Connection test failed: {error_msg}"

    async def _tool_has_undecryptable_credentials(self, tool_config_id: str) -> bool:
        try:
            tool_config = await repository.get_tool_config(tool_config_id)
        except Exception as exc:
            logger.warning("Could not check tool credential health for schema index job %s: %s", tool_config_id, exc)
            return False
        return bool(getattr(tool_config, "undecryptable_fields", None))

    # Type for optional progress callback: (total_discovered, introspected_count, current_table_name) -> Awaitable
    IntrospectionCallback = Callable[[int, int, str], Awaitable[None]]

    @staticmethod
    def _is_permission_error(exc: Exception | str) -> bool:
        """Best-effort check for permission-related database errors."""
        msg = str(exc).lower()
        return (
            "permission denied" in msg
            or "access denied" in msg
            or "not authorized" in msg
            or "insufficient privilege" in msg
            or "the select permission was denied" in msg
        )

    async def introspect_schema(
        self,
        tool_type: str,
        connection_config: dict,
        on_progress: "IntrospectionCallback | None" = None,
    ) -> List[TableSchemaInfo]:
        """
        Introspect database schema and return structured table information.

        Args:
            tool_type: Database type (postgres, mssql, mysql)
            connection_config: Database connection configuration
            on_progress: Optional async callback(total, introspected, table_name)
                         called after each table is introspected

        Returns:
            List of TableSchemaInfo objects for each table/view
        """
        if tool_type == DB_TYPE_POSTGRES:
            return await self._introspect_postgres(connection_config, on_progress)
        elif tool_type == DB_TYPE_MSSQL:
            return await self._introspect_mssql(connection_config, on_progress)
        elif tool_type == DB_TYPE_MYSQL:
            return await self._introspect_mysql(connection_config, on_progress)
        else:
            raise ValueError(f"Unsupported database type: {tool_type}")

    async def _introspect_postgres(
        self,
        connection_config: dict,
        on_progress: "IntrospectionCallback | None" = None,
    ) -> List[TableSchemaInfo]:
        """Introspect PostgreSQL database schema."""
        host = connection_config.get("host", "")
        port = connection_config.get("port", 5432)
        user = connection_config.get("user", "")
        password = connection_config.get("password", "")
        database = connection_config.get("database", "")
        container = connection_config.get("container", "")
        docker_ssh_config = docker_ssh_config_from_dict(connection_config, timeout=60) if container else None

        # Set up SSH tunnel if configured
        tunnel: SSHTunnel | None = None
        if container:
            host = ""
        tunnel_cfg_dict = build_ssh_tunnel_config(connection_config, host, port)
        if tunnel_cfg_dict and host:
            tunnel_cfg = ssh_tunnel_config_from_dict(tunnel_cfg_dict, default_remote_port=5432)
            if tunnel_cfg:
                tunnel = SSHTunnel(tunnel_cfg)
                local_port = tunnel.start()
                logger.debug(f"SSH tunnel established: localhost:{local_port} -> {tunnel_cfg.remote_host}:{tunnel_cfg.remote_port}")
                host = "127.0.0.1"
                port = local_port

        try:
            return await self._introspect_postgres_impl(host, port, user, password, database, container, on_progress, docker_ssh_config)
        finally:
            if tunnel:
                tunnel.stop()

    async def _introspect_postgres_impl(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        container: str,
        on_progress: "IntrospectionCallback | None" = None,
        docker_ssh_config: SSHConfig | None = None,
    ) -> List[TableSchemaInfo]:
        """Internal PostgreSQL introspection (after tunnel setup).

        Discovers tables, regular views, and materialized views, then
        introspects columns, constraints, and indexes for each one.
        """

        # Query tables and regular views from information_schema
        # Use catalog joins (no ::regclass casts) to avoid schema permission
        # errors for inaccessible schemas aborting the entire query.
        tables_query = """
        SELECT
            t.table_schema,
            t.table_name,
            t.table_type,
            pg_catalog.obj_description(c.oid, 'pg_class') as table_comment,
            c.reltuples::bigint as row_estimate
        FROM information_schema.tables t
        LEFT JOIN pg_catalog.pg_namespace n
            ON n.nspname = t.table_schema
        LEFT JOIN pg_catalog.pg_class c
            ON c.relnamespace = n.oid
            AND c.relname = t.table_name
            AND c.relkind IN ('r', 'p', 'v', 'f')
        WHERE t.table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY t.table_schema, t.table_name
        """

        tables_query_fallback = """
        SELECT
            t.table_schema,
            t.table_name,
            t.table_type,
            NULL as table_comment,
            NULL as row_estimate
        FROM information_schema.tables t
        WHERE t.table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY t.table_schema, t.table_name
        """

        # Materialized views are NOT in information_schema.tables;
        # they live in pg_class with relkind = 'm'.
        matview_query = """
        SELECT
            n.nspname AS table_schema,
            c.relname AS table_name,
            'MATERIALIZED VIEW' AS table_type,
            pg_catalog.obj_description(c.oid, 'pg_class') AS table_comment,
            c.reltuples::bigint AS row_estimate
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind = 'm'
          AND n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY n.nspname, c.relname
        """

        tables: List[TableSchemaInfo] = []

        try:
            # Discover all tables, views, and materialized views
            try:
                table_rows = await self._execute_postgres_query(tables_query, host, port, user, password, database, container, docker_ssh_config)
            except Exception as e:
                if self._is_permission_error(e):
                    logger.warning(
                        "PostgreSQL table discovery hit permission restrictions; retrying with reduced metadata query: %s",
                        e,
                    )
                    table_rows = await self._execute_postgres_query(
                        tables_query_fallback,
                        host,
                        port,
                        user,
                        password,
                        database,
                        container,
                        docker_ssh_config,
                    )
                else:
                    raise

            try:
                matview_rows = await self._execute_postgres_query(matview_query, host, port, user, password, database, container, docker_ssh_config)
            except Exception as e:
                if self._is_permission_error(e):
                    logger.warning(
                        "Skipping PostgreSQL materialized view discovery due to permission restrictions: %s",
                        e,
                    )
                    matview_rows = []
                else:
                    raise

            # Combine and deduplicate (matviews won't overlap with info_schema)
            all_rows = table_rows + matview_rows
            total_discovered = len(all_rows)

            logger.info(f"Discovered {total_discovered} objects ({len(table_rows)} tables/views, {len(matview_rows)} materialized views)")

            # Report initial discovery count
            if on_progress and total_discovered > 0:
                await on_progress(total_discovered, 0, "")

            skipped_objects: List[str] = []
            metadata = await self._get_postgres_metadata_batch(
                all_rows,
                host,
                port,
                user,
                password,
                database,
                container,
                docker_ssh_config,
            )
            columns_map = metadata["columns"]
            pk_map = metadata["primary_keys"]
            fk_map = metadata["foreign_keys"]
            index_map = metadata["indexes"]
            check_constraint_map = metadata["check_constraints"]

            for idx, row in enumerate(all_rows):
                schema = row.get("table_schema", "public")
                table_name = row.get("table_name", "")
                table_type_raw = row.get("table_type", "BASE TABLE")
                row_estimate = row.get("row_estimate")
                table_comment = row.get("table_comment")

                full_name = f"{schema}.{table_name}"
                object_key = (schema, table_name)

                # Normalize table type for display
                if "MATERIALIZED" in table_type_raw.upper():
                    table_type = "MATERIALIZED VIEW"
                elif "VIEW" in table_type_raw.upper():
                    table_type = "VIEW"
                else:
                    table_type = "TABLE"

                try:
                    columns = columns_map.get(object_key, [])
                    if not columns:
                        raise RuntimeError("No column metadata returned for object")

                    pk = pk_map.get(object_key, [])
                    fks = fk_map.get(object_key, [])
                    indexes = index_map.get(object_key, [])
                    check_constraints = check_constraint_map.get(object_key, [])

                    tables.append(
                        TableSchemaInfo(
                            table_schema=schema,
                            table_name=table_name,
                            full_name=full_name,
                            table_type=table_type,
                            table_comment=table_comment or None,
                            columns=columns,
                            primary_key=pk,
                            foreign_keys=fks,
                            indexes=indexes,
                            check_constraints=check_constraints,
                            row_count_estimate=(int(row_estimate) if row_estimate else None),
                        )
                    )
                except Exception as e:
                    skipped_objects.append(full_name)
                    logger.warning(
                        "Skipping PostgreSQL object %s during schema introspection: %s",
                        full_name,
                        e,
                    )

                # Report progress after each table
                if on_progress and (idx == 0 or idx + 1 == total_discovered or (idx + 1) % 25 == 0):
                    await on_progress(total_discovered, idx + 1, full_name)

            if skipped_objects:
                logger.warning(
                    "PostgreSQL schema introspection skipped %d/%d objects due to per-object errors",
                    len(skipped_objects),
                    total_discovered,
                )

            logger.info(f"Introspected {len(tables)} tables/views/materialized views from PostgreSQL")
            return tables

        except Exception as e:
            logger.error(f"Error introspecting PostgreSQL schema: {e}")
            raise

    def _build_postgres_target_values(self, all_rows: List[dict]) -> str:
        """Build a VALUES clause for the discovered PostgreSQL objects."""
        values: List[str] = []

        for row in all_rows:
            schema = str(row.get("table_schema", "public")).replace("'", "''")
            table_name = str(row.get("table_name", "")).replace("'", "''")
            if not table_name:
                continue
            values.append(f"('{schema}', '{table_name}')")

        return ",\n                ".join(values)

    async def _get_postgres_metadata_batch(
        self,
        all_rows: List[dict],
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        container: str,
        docker_ssh_config: SSHConfig | None = None,
    ) -> Dict[str, Dict[Tuple[str, str], list]]:
        """Fetch PostgreSQL schema metadata for all discovered objects in bulk."""
        empty_metadata: Dict[str, Dict[Tuple[str, str], list]] = {
            "columns": {},
            "primary_keys": {},
            "foreign_keys": {},
            "indexes": {},
            "check_constraints": {},
        }
        if not all_rows:
            return empty_metadata

        target_values = self._build_postgres_target_values(all_rows)
        if not target_values:
            return empty_metadata

        target_objects_cte = f"""
        WITH target_objects(table_schema, table_name) AS (
            VALUES
                {target_values}
        )
        """

        columns_query = f"""
        {target_objects_cte}
        SELECT
            n.nspname AS table_schema,
            c.relname AS table_name,
            a.attname AS name,
            pg_catalog.format_type(a.atttypid, a.atttypmod) AS type,
            CASE WHEN a.attnotnull THEN 'NO' ELSE 'YES' END AS nullable,
            pg_catalog.pg_get_expr(d.adbin, d.adrelid) AS default,
            pg_catalog.col_description(c.oid, a.attnum) AS comment
        FROM target_objects t
        JOIN pg_catalog.pg_namespace n ON n.nspname = t.table_schema
        JOIN pg_catalog.pg_class c
            ON c.relnamespace = n.oid
            AND c.relname = t.table_name
            AND c.relkind IN ('r', 'p', 'v', 'f', 'm')
        JOIN pg_catalog.pg_attribute a
            ON a.attrelid = c.oid
            AND a.attnum > 0
            AND NOT a.attisdropped
        LEFT JOIN pg_catalog.pg_attrdef d
            ON d.adrelid = c.oid
            AND d.adnum = a.attnum
        ORDER BY n.nspname, c.relname, a.attnum
        """

        primary_keys_query = f"""
        {target_objects_cte}
        SELECT
            n.nspname AS table_schema,
            c.relname AS table_name,
            a.attname AS column_name
        FROM target_objects t
        JOIN pg_catalog.pg_namespace n ON n.nspname = t.table_schema
        JOIN pg_catalog.pg_class c
            ON c.relnamespace = n.oid
            AND c.relname = t.table_name
            AND c.relkind IN ('r', 'p', 'v', 'f', 'm')
        JOIN pg_catalog.pg_constraint con
            ON con.conrelid = c.oid
            AND con.contype = 'p'
        JOIN unnest(con.conkey) WITH ORDINALITY AS cols(attnum, ordinality)
            ON TRUE
        JOIN pg_catalog.pg_attribute a
            ON a.attrelid = c.oid
            AND a.attnum = cols.attnum
        ORDER BY n.nspname, c.relname, cols.ordinality
        """

        foreign_keys_query = f"""
        {target_objects_cte}
        SELECT
            n.nspname AS table_schema,
            c.relname AS table_name,
            con.conname AS name,
            src.attname AS column_name,
            ref_ns.nspname || '.' || ref_cls.relname AS references_table,
            ref_att.attname AS references_column,
            fk.ordinality AS ordinality
        FROM target_objects t
        JOIN pg_catalog.pg_namespace n ON n.nspname = t.table_schema
        JOIN pg_catalog.pg_class c
            ON c.relnamespace = n.oid
            AND c.relname = t.table_name
            AND c.relkind IN ('r', 'p', 'v', 'f', 'm')
        JOIN pg_catalog.pg_constraint con
            ON con.conrelid = c.oid
            AND con.contype = 'f'
        JOIN unnest(con.conkey, con.confkey) WITH ORDINALITY AS fk(src_attnum, ref_attnum, ordinality)
            ON TRUE
        JOIN pg_catalog.pg_attribute src
            ON src.attrelid = c.oid
            AND src.attnum = fk.src_attnum
        JOIN pg_catalog.pg_class ref_cls ON ref_cls.oid = con.confrelid
        JOIN pg_catalog.pg_namespace ref_ns ON ref_ns.oid = ref_cls.relnamespace
        JOIN pg_catalog.pg_attribute ref_att
            ON ref_att.attrelid = ref_cls.oid
            AND ref_att.attnum = fk.ref_attnum
        ORDER BY n.nspname, c.relname, con.conname, fk.ordinality
        """

        indexes_query = f"""
        {target_objects_cte}
        SELECT
            n.nspname AS table_schema,
            c.relname AS table_name,
            i.relname AS name,
            ix.indisunique AS is_unique,
            COALESCE(
                json_agg(a.attname ORDER BY indkey_ords.ordinality)
                    FILTER (WHERE a.attname IS NOT NULL),
                '[]'::json
            ) AS columns
        FROM target_objects t
        JOIN pg_catalog.pg_namespace n ON n.nspname = t.table_schema
        JOIN pg_catalog.pg_class c
            ON c.relnamespace = n.oid
            AND c.relname = t.table_name
            AND c.relkind IN ('r', 'p', 'v', 'f', 'm')
        JOIN pg_catalog.pg_index ix ON ix.indrelid = c.oid
        JOIN pg_catalog.pg_class i ON i.oid = ix.indexrelid
        JOIN LATERAL unnest(string_to_array(ix.indkey::text, ' ')::smallint[])
            WITH ORDINALITY AS indkey_ords(attnum, ordinality)
            ON indkey_ords.attnum > 0
        LEFT JOIN pg_catalog.pg_attribute a
            ON a.attrelid = c.oid
            AND a.attnum = indkey_ords.attnum
        WHERE NOT ix.indisprimary
        GROUP BY n.nspname, c.relname, i.relname, ix.indisunique
        ORDER BY n.nspname, c.relname, i.relname
        """

        check_constraints_query = f"""
        {target_objects_cte}
        SELECT
            n.nspname AS table_schema,
            c.relname AS table_name,
            con.conname AS name,
            pg_catalog.pg_get_constraintdef(con.oid) AS definition
        FROM target_objects t
        JOIN pg_catalog.pg_namespace n ON n.nspname = t.table_schema
        JOIN pg_catalog.pg_class c
            ON c.relnamespace = n.oid
            AND c.relname = t.table_name
            AND c.relkind IN ('r', 'p', 'v', 'f', 'm')
        JOIN pg_catalog.pg_constraint con
            ON con.conrelid = c.oid
            AND con.contype = 'c'
        WHERE pg_catalog.pg_get_constraintdef(con.oid) NOT LIKE '%IS NOT NULL%'
        ORDER BY n.nspname, c.relname, con.conname
        """

        # Run all five metadata queries concurrently – they are independent
        # and each spawns a separate psql subprocess.
        (
            column_rows,
            primary_key_rows,
            foreign_key_rows,
            index_rows,
            check_constraint_rows,
        ) = await asyncio.gather(
            self._execute_postgres_json_query(columns_query, host, port, user, password, database, container, docker_ssh_config),
            self._execute_postgres_json_query(primary_keys_query, host, port, user, password, database, container, docker_ssh_config),
            self._execute_postgres_json_query(foreign_keys_query, host, port, user, password, database, container, docker_ssh_config),
            self._execute_postgres_json_query(indexes_query, host, port, user, password, database, container, docker_ssh_config),
            self._execute_postgres_json_query(
                check_constraints_query,
                host,
                port,
                user,
                password,
                database,
                container,
                docker_ssh_config,
            ),
        )

        metadata: Dict[str, Dict[Tuple[str, str], list]] = {
            "columns": {},
            "primary_keys": {},
            "foreign_keys": {},
            "indexes": {},
            "check_constraints": {},
        }

        for row in column_rows:
            key = (row["table_schema"], row["table_name"])
            metadata["columns"].setdefault(key, []).append(
                {
                    "name": row["name"],
                    "type": row["type"],
                    "nullable": row["nullable"],
                    "default": row.get("default"),
                    "comment": row.get("comment") or None,
                }
            )

        for row in primary_key_rows:
            key = (row["table_schema"], row["table_name"])
            metadata["primary_keys"].setdefault(key, []).append(row["column_name"])

        for row in foreign_key_rows:
            key = (row["table_schema"], row["table_name"])
            foreign_keys = metadata["foreign_keys"].setdefault(key, [])
            if not foreign_keys or foreign_keys[-1]["name"] != row["name"]:
                foreign_keys.append(
                    {
                        "name": row["name"],
                        "columns": [],
                        "references_table": row["references_table"],
                        "references_columns": [],
                    }
                )
            foreign_keys[-1]["columns"].append(row["column_name"])
            foreign_keys[-1]["references_columns"].append(row["references_column"])

        for row in index_rows:
            key = (row["table_schema"], row["table_name"])
            metadata["indexes"].setdefault(key, []).append(
                {
                    "name": row["name"],
                    "unique": row["is_unique"],
                    "columns": row.get("columns") or [],
                }
            )

        for row in check_constraint_rows:
            key = (row["table_schema"], row["table_name"])
            metadata["check_constraints"].setdefault(key, []).append({"name": row["name"], "definition": row["definition"]})

        return metadata

    async def _run_postgres_command(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: int = 60,
        docker_ssh_config: SSHConfig | None = None,
    ) -> tuple[int, str, str]:
        if docker_ssh_config:
            result = await asyncio.to_thread(execute_docker_command_on_remote_host, docker_ssh_config, cmd)
            return result.exit_code, result.stdout, result.stderr

        process_result = await asyncio.to_thread(
            subprocess.run,
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
        )
        return process_result.returncode, process_result.stdout, process_result.stderr

    async def _execute_postgres_json_query(
        self,
        query: str,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        container: str,
        docker_ssh_config: SSHConfig | None = None,
    ) -> List[dict]:
        """Execute a PostgreSQL query and parse the JSON row payload."""
        wrapped_query = f"SELECT COALESCE(json_agg(row_to_json(query_rows)), '[]'::json)::text FROM ({query}) query_rows"
        escaped_query = wrapped_query.replace("'", "'\\''")

        if host:
            cmd = [
                "psql",
                "-h",
                host,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                database,
                "-t",
                "-A",
                "-c",
                wrapped_query,
            ]
            env = {"PGPASSWORD": password}
            returncode, stdout, stderr = await self._run_postgres_command(
                cmd,
                env=env,
                timeout=60,
            )
        elif container:
            inner_cmd = f'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -t -A -c \'{escaped_query}\''
            cmd = ["docker", "exec", "-i", container, "bash", "-c", inner_cmd]
            returncode, stdout, stderr = await self._run_postgres_command(cmd, timeout=60, docker_ssh_config=docker_ssh_config)
        else:
            raise ValueError("No PostgreSQL connection configured (host or container)")

        if returncode != 0:
            raise RuntimeError(f"PostgreSQL query failed: {stderr}")

        payload = stdout.strip()
        if not payload:
            return []

        rows = json.loads(payload)
        return rows if isinstance(rows, list) else []

    async def _execute_postgres_query(
        self,
        query: str,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        container: str,
        docker_ssh_config: SSHConfig | None = None,
    ) -> List[dict]:
        """Execute a PostgreSQL query and return results as list of dicts."""
        # Escape the query for shell
        escaped_query = query.replace("'", "'\\''")

        if host:
            # Direct connection
            cmd = [
                "psql",
                "-h",
                host,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                database,
                "-t",  # Tuples only (no headers/footers)
                "-A",  # Unaligned output
                "-F",
                "\t",  # Tab-separated
                "-c",
                query,
            ]
            env = {"PGPASSWORD": password}
            returncode, stdout, stderr = await self._run_postgres_command(cmd, env=env, timeout=60)
        elif container:
            # Docker container
            inner_cmd = f'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -t -A -F "\t" -c \'{escaped_query}\''
            cmd = ["docker", "exec", "-i", container, "bash", "-c", inner_cmd]
            returncode, stdout, stderr = await self._run_postgres_command(cmd, timeout=60, docker_ssh_config=docker_ssh_config)
        else:
            raise ValueError("No PostgreSQL connection configured (host or container)")

        if returncode != 0:
            raise RuntimeError(f"PostgreSQL query failed: {stderr}")

        # Parse tab-separated output
        rows: List[Dict[str, Any]] = []
        output = stdout.strip()
        if not output:
            return rows

        # For simple queries, parse assuming column order matches
        # This is a simplified parser - we'll use JSON output for complex queries
        for line in output.split("\n"):
            if line.strip():
                parts = line.split("\t")
                # Map to dict based on expected columns
                if len(parts) >= 5:  # tables_query
                    rows.append(
                        {
                            "table_schema": parts[0],
                            "table_name": parts[1],
                            "table_type": parts[2],
                            "table_comment": parts[3] if parts[3] != "\\N" else None,
                            "row_estimate": parts[4] if parts[4] != "\\N" else None,
                        }
                    )
                elif len(parts) == 1:
                    # Generic single-column result (e.g. connection check)
                    rows.append({"result": parts[0]})

        return rows

    async def _introspect_mssql(
        self,
        connection_config: dict,
        on_progress: "IntrospectionCallback | None" = None,
    ) -> List[TableSchemaInfo]:
        """Introspect MSSQL/SQL Server database schema."""
        try:
            import pymssql
        except ImportError:
            raise RuntimeError("pymssql not installed for MSSQL schema introspection")

        host = connection_config.get("host", "")
        port = connection_config.get("port", 1433)
        user = connection_config.get("user", "")
        password = connection_config.get("password", "")
        database = connection_config.get("database", "")

        # Build SSH tunnel config dict from top-level ssh_tunnel_* fields
        tunnel_cfg_dict = build_ssh_tunnel_config(connection_config, host, port)

        tables = []

        def run_introspection() -> List[TableSchemaInfo]:
            tunnel: SSHTunnel | None = None
            actual_host = host
            actual_port = port

            try:
                # Set up SSH tunnel if configured
                if tunnel_cfg_dict:
                    tunnel_cfg = ssh_tunnel_config_from_dict(tunnel_cfg_dict, default_remote_port=1433)
                    if tunnel_cfg:
                        tunnel = SSHTunnel(tunnel_cfg)
                        local_port = tunnel.start()
                        actual_host = "127.0.0.1"
                        actual_port = local_port
                        logger.debug(f"SSH tunnel established: localhost:{local_port} -> {tunnel_cfg.remote_host}:{tunnel_cfg.remote_port}")

                conn = pymssql.connect(
                    server=actual_host,
                    port=str(actual_port),
                    user=user,
                    password=password,
                    database=database,
                    login_timeout=30,
                    timeout=60,
                )
                cursor = conn.cursor(as_dict=True)

                # Get all tables and views
                cursor.execute(
                    """
                    SELECT
                        s.name AS table_schema,
                        t.name AS table_name,
                        CASE WHEN t.type = 'V' THEN 'VIEW' ELSE 'TABLE' END AS table_type,
                        p.rows AS row_estimate,
                        ep.value AS table_comment
                    FROM sys.tables t
                    INNER JOIN sys.schemas s ON t.schema_id = s.schema_id
                    LEFT JOIN sys.partitions p ON t.object_id = p.object_id AND p.index_id IN (0, 1)
                    LEFT JOIN sys.extended_properties ep
                        ON ep.major_id = t.object_id
                        AND ep.minor_id = 0
                        AND ep.name = 'MS_Description'
                    UNION ALL
                    SELECT
                        s.name AS table_schema,
                        v.name AS table_name,
                        'VIEW' AS table_type,
                        NULL AS row_estimate,
                        ep.value AS table_comment
                    FROM sys.views v
                    INNER JOIN sys.schemas s ON v.schema_id = s.schema_id
                    LEFT JOIN sys.extended_properties ep
                        ON ep.major_id = v.object_id
                        AND ep.minor_id = 0
                        AND ep.name = 'MS_Description'
                    ORDER BY table_schema, table_name
                """
                )

                table_rows = cursor.fetchall()
                result_tables = []

                skipped_objects: List[str] = []

                for row in table_rows:
                    schema = str(row["table_schema"])
                    table_name = str(row["table_name"])
                    table_type = str(row["table_type"])
                    row_estimate = row.get("row_estimate")
                    table_comment = row.get("table_comment")
                    # Cast extended property value if returned as bytes
                    if isinstance(table_comment, bytes):
                        table_comment = table_comment.decode("utf-8", errors="replace")
                    full_name = f"{schema}.{table_name}"

                    try:
                        # Get columns with descriptions
                        cursor.execute(
                            f"""
                            SELECT
                                c.name AS column_name,
                                t.name + CASE
                                    WHEN t.name IN ('varchar', 'nvarchar', 'char', 'nchar')
                                        THEN '(' + CASE WHEN c.max_length = -1 THEN 'MAX' ELSE CAST(c.max_length AS VARCHAR) END + ')'
                                    WHEN t.name IN ('decimal', 'numeric')
                                        THEN '(' + CAST(c.precision AS VARCHAR) + ',' + CAST(c.scale AS VARCHAR) + ')'
                                    ELSE ''
                                END AS data_type,
                                c.is_nullable,
                                OBJECT_DEFINITION(c.default_object_id) AS column_default,
                                ep.value AS column_description
                            FROM sys.columns c
                            INNER JOIN sys.types t ON c.user_type_id = t.user_type_id
                            LEFT JOIN sys.extended_properties ep
                                ON ep.major_id = c.object_id
                                AND ep.minor_id = c.column_id
                                AND ep.name = 'MS_Description'
                            WHERE c.object_id = OBJECT_ID('{schema}.{table_name}')
                            ORDER BY c.column_id
                        """
                        )
                        columns = []
                        for c in cursor.fetchall():
                            col_desc = c.get("column_description")
                            if isinstance(col_desc, bytes):
                                col_desc = col_desc.decode("utf-8", errors="replace")
                            columns.append(
                                {
                                    "name": str(c["column_name"]),
                                    "type": str(c["data_type"]),
                                    "nullable": bool(c["is_nullable"]),
                                    "default": c["column_default"],
                                    "description": col_desc or None,
                                }
                            )

                        # Get primary key
                        cursor.execute(
                            f"""
                            SELECT col.name AS column_name
                            FROM sys.indexes idx
                            INNER JOIN sys.index_columns ic ON idx.object_id = ic.object_id AND idx.index_id = ic.index_id
                            INNER JOIN sys.columns col ON ic.object_id = col.object_id AND ic.column_id = col.column_id
                            WHERE idx.object_id = OBJECT_ID('{schema}.{table_name}')
                                AND idx.is_primary_key = 1
                            ORDER BY ic.key_ordinal
                        """
                        )
                        pk = [str(r["column_name"]) for r in cursor.fetchall()]

                        # Get foreign keys
                        cursor.execute(
                            f"""
                            SELECT
                                fk.name AS constraint_name,
                                COL_NAME(fkc.parent_object_id, fkc.parent_column_id) AS column_name,
                                OBJECT_SCHEMA_NAME(fkc.referenced_object_id) + '.' + OBJECT_NAME(fkc.referenced_object_id) AS references_table,
                                COL_NAME(fkc.referenced_object_id, fkc.referenced_column_id) AS references_column
                            FROM sys.foreign_keys fk
                            INNER JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id
                            WHERE fk.parent_object_id = OBJECT_ID('{schema}.{table_name}')
                        """
                        )

                        fk_map: Dict[str, dict] = {}
                        for r in cursor.fetchall():
                            name = str(r["constraint_name"])
                            if name not in fk_map:
                                fk_map[name] = {
                                    "name": name,
                                    "columns": [],
                                    "references_table": str(r["references_table"]),
                                    "references_columns": [],
                                }
                            fk_map[name]["columns"].append(str(r["column_name"]))
                            fk_map[name]["references_columns"].append(str(r["references_column"]))
                        fks = list(fk_map.values())

                        # Get indexes (non-primary key)
                        cursor.execute(
                            f"""
                            SELECT
                                idx.name AS index_name,
                                idx.is_unique,
                                STRING_AGG(col.name, ',') WITHIN GROUP (ORDER BY ic.key_ordinal) AS columns
                            FROM sys.indexes idx
                            INNER JOIN sys.index_columns ic ON idx.object_id = ic.object_id AND idx.index_id = ic.index_id
                            INNER JOIN sys.columns col ON ic.object_id = col.object_id AND ic.column_id = col.column_id
                            WHERE idx.object_id = OBJECT_ID('{schema}.{table_name}')
                                AND idx.is_primary_key = 0
                                AND idx.name IS NOT NULL
                            GROUP BY idx.name, idx.is_unique
                        """
                        )
                        indexes = [
                            {
                                "name": str(r["index_name"]),
                                "unique": bool(r["is_unique"]),
                                "columns": (str(r["columns"]).split(",") if r["columns"] else []),
                            }
                            for r in cursor.fetchall()
                        ]

                        # Get check constraints
                        cursor.execute(
                            f"""
                            SELECT
                                cc.name AS constraint_name,
                                cc.definition AS constraint_definition
                            FROM sys.check_constraints cc
                            WHERE cc.parent_object_id = OBJECT_ID('{schema}.{table_name}')
                              AND cc.is_disabled = 0
                        """
                        )
                        check_constraints = [
                            {
                                "name": str(r["constraint_name"]),
                                "definition": str(r["constraint_definition"]),
                            }
                            for r in cursor.fetchall()
                        ]

                        result_tables.append(
                            TableSchemaInfo(
                                table_schema=schema,
                                table_name=table_name,
                                full_name=full_name,
                                table_type=table_type,
                                table_comment=(str(table_comment) if table_comment else None),
                                columns=columns,
                                primary_key=pk,
                                foreign_keys=fks,
                                indexes=indexes,
                                check_constraints=check_constraints,
                                row_count_estimate=(int(str(row_estimate)) if row_estimate else None),
                            )
                        )
                    except Exception as e:
                        skipped_objects.append(full_name)
                        logger.warning(
                            "Skipping MSSQL object %s during schema introspection: %s",
                            full_name,
                            e,
                        )

                if skipped_objects:
                    logger.warning(
                        "MSSQL schema introspection skipped %d/%d objects due to per-object errors",
                        len(skipped_objects),
                        len(table_rows),
                    )

                conn.close()
                return result_tables
            finally:
                if tunnel:
                    tunnel.stop()

        tables = await asyncio.to_thread(run_introspection)
        logger.info(f"Introspected {len(tables)} tables/views from MSSQL")

        # Report final progress (MSSQL introspection runs synchronously in one batch)
        if on_progress and tables:
            await on_progress(len(tables), len(tables), tables[-1].full_name)

        return tables

    async def _introspect_mysql(
        self,
        connection_config: dict,
        on_progress: "IntrospectionCallback | None" = None,
    ) -> List[TableSchemaInfo]:
        """Introspect MySQL/MariaDB database schema."""
        try:
            import pymysql
            import pymysql.cursors
        except ImportError:
            raise RuntimeError("pymysql not installed for MySQL schema introspection")

        host = connection_config.get("host", "")
        port = connection_config.get("port", 3306)
        user = connection_config.get("user", "")
        password = connection_config.get("password", "")
        database = connection_config.get("database", "")

        # Build SSH tunnel config dict from top-level ssh_tunnel_* fields
        tunnel_cfg_dict = build_ssh_tunnel_config(connection_config, host, port)

        tables: List[TableSchemaInfo] = []

        def run_introspection() -> List[TableSchemaInfo]:
            tunnel: SSHTunnel | None = None
            actual_host = host
            actual_port = port

            try:
                # Set up SSH tunnel if configured
                if tunnel_cfg_dict:
                    tunnel_cfg = ssh_tunnel_config_from_dict(tunnel_cfg_dict, default_remote_port=3306)
                    if tunnel_cfg:
                        tunnel = SSHTunnel(tunnel_cfg)
                        local_port = tunnel.start()
                        actual_host = "127.0.0.1"
                        actual_port = local_port
                        logger.debug(f"SSH tunnel established: localhost:{local_port} -> {tunnel_cfg.remote_host}:{tunnel_cfg.remote_port}")

                conn = pymysql.connect(
                    host=actual_host,
                    port=actual_port,
                    user=user,
                    password=password,
                    database=database,
                    cursorclass=pymysql.cursors.DictCursor,
                    connect_timeout=30,
                    read_timeout=60,
                    charset="utf8mb4",
                )
                cursor = conn.cursor()

                # Get all tables and views
                cursor.execute(
                    """
                    SELECT
                        TABLE_SCHEMA AS table_schema,
                        TABLE_NAME AS table_name,
                        TABLE_TYPE AS table_type,
                        TABLE_ROWS AS row_estimate,
                        TABLE_COMMENT AS table_comment
                    FROM information_schema.TABLES
                    WHERE TABLE_SCHEMA = %s
                    ORDER BY TABLE_SCHEMA, TABLE_NAME
                    """,
                    (database,),
                )

                table_rows = cursor.fetchall()
                result_tables: List[TableSchemaInfo] = []

                skipped_objects: List[str] = []

                for row in table_rows:
                    schema = row["table_schema"]
                    table_name = row["table_name"]
                    table_type_raw = row["table_type"]
                    row_estimate = row.get("row_estimate")
                    table_comment = row.get("table_comment") or None
                    # MySQL returns empty string for no comment
                    if table_comment and not table_comment.strip():
                        table_comment = None
                    full_name = f"{schema}.{table_name}"

                    # Normalize table type
                    table_type = "VIEW" if "VIEW" in table_type_raw.upper() else "TABLE"

                    try:
                        # Get columns
                        cursor.execute(
                            """
                            SELECT
                                COLUMN_NAME AS column_name,
                                COLUMN_TYPE AS data_type,
                                IS_NULLABLE AS is_nullable,
                                COLUMN_DEFAULT AS column_default,
                                COLUMN_KEY AS column_key,
                                EXTRA AS extra,
                                COLUMN_COMMENT AS column_comment
                            FROM information_schema.COLUMNS
                            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                            ORDER BY ORDINAL_POSITION
                            """,
                            (schema, table_name),
                        )
                        columns = [
                            {
                                "name": c["column_name"],
                                "type": c["data_type"],
                                "nullable": c["is_nullable"] == "YES",
                                "default": c["column_default"],
                                "comment": c.get("column_comment") or None,
                            }
                            for c in cursor.fetchall()
                        ]

                        # Get primary key columns
                        cursor.execute(
                            """
                            SELECT COLUMN_NAME
                            FROM information_schema.KEY_COLUMN_USAGE
                            WHERE TABLE_SCHEMA = %s
                              AND TABLE_NAME = %s
                              AND CONSTRAINT_NAME = 'PRIMARY'
                            ORDER BY ORDINAL_POSITION
                            """,
                            (schema, table_name),
                        )
                        pk = [r["COLUMN_NAME"] for r in cursor.fetchall()]

                        # Get foreign keys
                        cursor.execute(
                            """
                            SELECT
                                kcu.CONSTRAINT_NAME AS constraint_name,
                                kcu.COLUMN_NAME AS column_name,
                                kcu.REFERENCED_TABLE_SCHEMA AS ref_schema,
                                kcu.REFERENCED_TABLE_NAME AS ref_table,
                                kcu.REFERENCED_COLUMN_NAME AS ref_column
                            FROM information_schema.KEY_COLUMN_USAGE kcu
                            WHERE kcu.TABLE_SCHEMA = %s
                              AND kcu.TABLE_NAME = %s
                              AND kcu.REFERENCED_TABLE_NAME IS NOT NULL
                            ORDER BY kcu.CONSTRAINT_NAME, kcu.ORDINAL_POSITION
                            """,
                            (schema, table_name),
                        )

                        fk_map: Dict[str, dict] = {}
                        for r in cursor.fetchall():
                            name = r["constraint_name"]
                            ref_table = f"{r['ref_schema']}.{r['ref_table']}"
                            if name not in fk_map:
                                fk_map[name] = {
                                    "name": name,
                                    "columns": [],
                                    "references_table": ref_table,
                                    "references_columns": [],
                                }
                            fk_map[name]["columns"].append(r["column_name"])
                            fk_map[name]["references_columns"].append(r["ref_column"])
                        fks = list(fk_map.values())

                        # Get indexes (non-primary key)
                        cursor.execute(
                            """
                            SELECT
                                INDEX_NAME AS index_name,
                                NON_UNIQUE AS non_unique,
                                GROUP_CONCAT(COLUMN_NAME ORDER BY SEQ_IN_INDEX) AS columns
                            FROM information_schema.STATISTICS
                            WHERE TABLE_SCHEMA = %s
                              AND TABLE_NAME = %s
                              AND INDEX_NAME != 'PRIMARY'
                            GROUP BY INDEX_NAME, NON_UNIQUE
                            """,
                            (schema, table_name),
                        )
                        indexes = [
                            {
                                "name": r["index_name"],
                                "unique": r["non_unique"] == 0,
                                "columns": (r["columns"].split(",") if r["columns"] else []),
                            }
                            for r in cursor.fetchall()
                        ]

                        # Get check constraints (MySQL 8.0+)
                        check_constraints: list[dict] = []
                        try:
                            cursor.execute(
                                """
                                SELECT
                                    tc.CONSTRAINT_NAME AS constraint_name,
                                    cc.CHECK_CLAUSE AS constraint_definition
                                FROM information_schema.TABLE_CONSTRAINTS tc
                                JOIN information_schema.CHECK_CONSTRAINTS cc
                                    ON tc.CONSTRAINT_SCHEMA = cc.CONSTRAINT_SCHEMA
                                    AND tc.CONSTRAINT_NAME = cc.CONSTRAINT_NAME
                                WHERE tc.TABLE_SCHEMA = %s
                                  AND tc.TABLE_NAME = %s
                                  AND tc.CONSTRAINT_TYPE = 'CHECK'
                                """,
                                (schema, table_name),
                            )
                            check_constraints = [
                                {
                                    "name": r["constraint_name"],
                                    "definition": r["constraint_definition"],
                                }
                                for r in cursor.fetchall()
                            ]
                        except Exception:
                            # CHECK_CONSTRAINTS not available on MySQL < 8.0.16
                            pass

                        result_tables.append(
                            TableSchemaInfo(
                                table_schema=schema,
                                table_name=table_name,
                                full_name=full_name,
                                table_type=table_type,
                                table_comment=table_comment,
                                columns=columns,
                                primary_key=pk,
                                foreign_keys=fks,
                                indexes=indexes,
                                check_constraints=check_constraints,
                                row_count_estimate=(int(row_estimate) if row_estimate else None),
                            )
                        )
                    except Exception as e:
                        skipped_objects.append(full_name)
                        logger.warning(
                            "Skipping MySQL/MariaDB object %s during schema introspection: %s",
                            full_name,
                            e,
                        )

                if skipped_objects:
                    logger.warning(
                        "MySQL/MariaDB schema introspection skipped %d/%d objects due to per-object errors",
                        len(skipped_objects),
                        len(table_rows),
                    )

                conn.close()
                return result_tables

            finally:
                if tunnel:
                    try:
                        tunnel.stop()
                    except Exception:
                        pass

        tables = await asyncio.to_thread(run_introspection)
        logger.info(f"Introspected {len(tables)} tables/views from MySQL/MariaDB")

        # Report final progress (MySQL introspection runs synchronously in one batch)
        if on_progress and tables:
            await on_progress(len(tables), len(tables), tables[-1].full_name)

        return tables

    # =========================================================================
    # Embedding Generation and Storage
    # =========================================================================

    async def _process_index(
        self,
        job: SchemaIndexJob,
        tool_type: str,
        connection_config: dict,
        full_reindex: bool,
        search_mode: str | None = None,
        adopt_search_settings: bool = False,
        *,
        intent: JobIntent | None = None,
    ):
        """Main processing loop for schema indexing."""
        try:
            context: JobContext | None = None
            if intent is not None:
                if intent.source != "schema" or intent.tool_config_id != job.tool_config_id:
                    raise JobIntentError()
                context = await verify_job(intent)
                tool_type = context.tool_type
                connection_config = context.connection_config
                full_reindex = intent.full_reindex
                search_mode = intent.effective_mode
                adopt_search_settings = intent.adopt_search_settings

            # Update job status
            job.status = SchemaIndexStatus.INDEXING
            job.started_at = datetime.now(timezone.utc)
            await self._update_job(job)

            # Early connection test - fail fast if credentials are wrong
            logger.info(f"Testing {tool_type} connection...")
            success, error_msg = await self.test_connection(tool_type, connection_config)
            if not success:
                from ragtime.core.encryption import (
                    encryption_key_mismatch_detected,
                    encryption_recovery_hint,
                )

                if encryption_key_mismatch_detected() and await self._tool_has_undecryptable_credentials(job.tool_config_id):
                    raise RuntimeError(
                        "Database connection failed because the stored credentials could not be "
                        "decrypted (encryption key mismatch). " + encryption_recovery_hint() + f" Original error: {error_msg}"
                    )
                raise RuntimeError(f"Database connection failed: {error_msg}")

            # Introspect database schema with progress reporting
            logger.info(f"Introspecting {tool_type} schema...")
            job.status_detail = "Discovering tables..."

            async def on_introspection_progress(total: int, introspected: int, table_name: str):
                job.total_tables = total
                job.introspected_tables = introspected
                if introspected == 0:
                    job.status_detail = f"Discovered {total} tables, introspecting..."
                elif introspected < total:
                    job.status_detail = f"Introspecting {introspected}/{total}: {table_name}"
                else:
                    job.status_detail = f"Introspected {total} tables"
                await self._update_job(job)

            tables = await self.introspect_schema(tool_type, connection_config, on_progress=on_introspection_progress)

            job.total_tables = len(tables)
            job.total_chunks = len(tables)
            job.introspected_tables = len(tables)
            job.status_detail = None  # Clear detail for embedding phase
            await self._update_job(job)

            # Check for cancellation
            if self._cancellation_flags.get(job.id, False):
                job.status = SchemaIndexStatus.CANCELLED
                job.completed_at = datetime.now(timezone.utc)
                await self._update_job(job)
                return

            full_reindex = full_reindex or adopt_search_settings
            schema_hash = self._compute_schema_hash(tables)
            scope = SearchScope("schema", job.tool_config_id)
            db = await get_db()
            store = SearchStore(db)
            context = await verify_job(intent) if intent is not None else None
            active = context.active if context else await store.active(scope)
            legacy = None
            if active is None:
                legacy = await db.query_raw(
                    "SELECT index_name FROM schema_embeddings WHERE index_name IN ($1, $2) LIMIT 1",
                    job.index_name,
                    f"schema_{job.tool_config_id}",
                )
            if not tables:
                job.error_message = "No tables found in database"
            if legacy and not full_reindex and connection_config.get("schema_hash") == schema_hash:
                job.processed_tables = len(tables)
            elif tables or active:
                settings = context.settings if context else await repository.get_settings()
                mode = search_mode or (None if adopt_search_settings or active or legacy else connection_config.get("search_mode"))
                runtime_text = settings.search_mode == "text" or mode == "text"
                dimension = None
                new_identity = adopt_search_settings or (active is None and not legacy)
                if new_identity and not runtime_text and settings.embedding_provider != "builtin":
                    dimension = await get_external_embedding_dimension(settings, search_mode=mode)
                policy = resolve_policy(
                    settings,
                    active=active,
                    existing=bool(legacy),
                    rebuild=adopt_search_settings,
                    search_mode=mode,
                    dimension=dimension,
                )
                if policy is None:
                    if runtime_text or settings.embedding_provider == "builtin" or settings.embedding_config_hash != settings.get_embedding_config_hash():
                        raise ValueError("Legacy schema requires its original embedding settings or explicit conversion.")
                    dimension = settings.embedding_dimension or settings.embedding_dimensions
                    if not dimension:
                        raise ValueError("Legacy schema requires its original embedding dimension.")
                    await self._refresh_legacy(job, tables, settings, dimension, intent=intent)
                else:
                    await self._refresh_native(
                        job,
                        tables,
                        store,
                        active,
                        policy,
                        settings,
                        rebuild=full_reindex,
                        runtime_text=runtime_text,
                        converting_legacy=bool(legacy),
                        adopt_search_settings=adopt_search_settings,
                        intent=intent,
                    )

            if job.status == SchemaIndexStatus.CANCELLED:
                job.completed_at = datetime.now(timezone.utc)
                await self._update_job(job)
                return
            if tables or active:
                await self._update_schema_hash(job.tool_config_id, schema_hash)

            # Mark complete
            job.status = SchemaIndexStatus.COMPLETED
            job.completed_at = datetime.now(timezone.utc)
            await self._update_job(job)

            logger.info(f"Schema indexing completed: {job.processed_tables} tables indexed")

        except Exception as e:
            logger.error(f"Schema indexing failed: {e}", exc_info=True)
            job.status = SchemaIndexStatus.FAILED
            job.error_message = str(e).replace(f"schema-stage:{job.id}", "schema index")
            job.completed_at = datetime.now(timezone.utc)
            try:
                await self._update_job(job)
            except Exception as db_err:
                logger.warning(f"Job {job.id}: Could not update job status (database may be disconnected): {db_err}")

        finally:
            # Clean up in-memory tracking
            self._active_jobs.pop(job.id, None)
            self._active_tasks.pop(job.id, None)
            self._cancellation_flags.pop(job.id, None)

    async def _refresh_native(
        self,
        job: SchemaIndexJob,
        tables: list[TableSchemaInfo],
        store: SearchStore,
        active: SearchGeneration | None,
        policy: SearchPolicy,
        settings: AppSettings,
        *,
        rebuild: bool,
        runtime_text: bool,
        converting_legacy: bool,
        adopt_search_settings: bool = False,
        intent: JobIntent | None = None,
    ) -> None:
        scope = SearchScope("schema", job.tool_config_id)
        db = await get_db()
        preserve_vectors = bool(active and runtime_text and not adopt_search_settings and active.policy.mode == "hybrid")
        replace_all = rebuild and not preserve_vectors
        previous: dict[str, dict[str, Any]] = {}
        if active and not replace_all:
            rows = await db.query_raw(
                """SELECT f.path, r.metadata->>'schema_hash' AS schema_hash, e.id AS vector_id
                   FROM native_search_scopes s JOIN native_search_files f ON f.scope_id = s.id
                   JOIN native_search_records r ON r.file_id = f.id
                   LEFT JOIN schema_embeddings e ON e.index_name = $4 AND e.table_name = f.path
                   WHERE s.source = $1 AND s.index_id = $2 AND s.generation = $3 AND NOT f.staged""",
                scope.source,
                scope.index_id,
                active.generation,
                _vector_name(scope),
            )
            previous = {row["path"]: row for row in rows}
        external = policy.mode == "hybrid" and policy.provider != "builtin"
        enrich = external and not runtime_text and compatible(policy, settings, dimension=policy.dimension)
        changed = []
        for table in tables:
            schema_hash = _table_hash(table)
            prior = previous.pop(table.full_name, {})
            if prior.get("schema_hash") != schema_hash or (enrich and not prior.get("vector_id")):
                changed.append(_schema_record(table, schema_hash))
        job.processed_tables = len(tables) - len(changed)
        job.processed_chunks = job.processed_tables
        if not changed and not previous and active and not replace_all:
            if runtime_text or policy.provider != "builtin" or not await store.missing_embeddings(active, limit=1):
                return

        writer = await begin_index(store, scope, policy, rebuild=replace_all, search_mode="text" if runtime_text else None)
        async with writer:
            if previous:
                await writer.remove(list(previous))
            staged = f"schema-stage:{job.id}"
            try:
                embeddings = await self._external_embeddings(settings, policy.dimension) if changed and enrich else None
                for record in changed:
                    if self._cancellation_flags.get(job.id):
                        job.status = SchemaIndexStatus.CANCELLED
                        return
                    if embeddings is not None:
                        await self._insert_embedding(staged, record, embeddings, policy.dimension, policy.config_hash)
                    await writer.stage([record])
                    job.processed_tables += 1
                    job.processed_chunks += 1
                    await self._update_job(job)
                if self._cancellation_flags.get(job.id):
                    job.status = SchemaIndexStatus.CANCELLED
                    return

                needs_vector_promote = bool(external or (active and active.policy.provider not in ("", "builtin")) or converting_legacy)

                async def promote(tx: Any) -> None:
                    if intent is not None:
                        await check_source(tx, intent)
                    if needs_vector_promote:
                        removed = [*previous, *(record.path for record in changed)]
                        await self._promote_vectors(tx, staged, _vector_name(scope), None if replace_all else removed, len(changed) if enrich else 0)
                        if converting_legacy and job.index_name != _vector_name(scope):
                            await tx.execute_raw("DELETE FROM schema_embeddings WHERE index_name = $1", job.index_name)

                if intent is not None:
                    await verify_job(intent)
                if needs_vector_promote or intent is not None:
                    await writer.publish(before_publish=promote)
                else:
                    await writer.publish()
            finally:
                if changed and enrich:
                    await self._clear_embeddings(staged)

    async def _refresh_legacy(
        self, job: SchemaIndexJob, tables: list[TableSchemaInfo], settings: AppSettings, dimension: int, *, intent: JobIntent | None = None
    ) -> None:
        embeddings = await self._external_embeddings(settings, dimension)
        staged = f"schema-stage:{job.id}"
        db = await get_db()
        try:
            for table in tables:
                if self._cancellation_flags.get(job.id):
                    job.status = SchemaIndexStatus.CANCELLED
                    return
                record = _schema_record(table, _table_hash(table))
                await self._insert_embedding(staged, record, embeddings, dimension, settings.get_embedding_config_hash())
                job.processed_tables += 1
                job.processed_chunks += 1
                await self._update_job(job)
            if self._cancellation_flags.get(job.id):
                job.status = SchemaIndexStatus.CANCELLED
                return
            if intent is not None:
                await verify_job(intent)
            async with db.tx() as tx:
                if intent is not None:
                    await check_source(tx, intent)
                await self._promote_vectors(tx, staged, job.index_name, None, len(tables))
        finally:
            await self._clear_embeddings(staged)

    @staticmethod
    async def _promote_vectors(tx: Any, staged: str, target: str, removed: list[str] | None, expected: int) -> None:
        if removed is None:
            await tx.execute_raw("DELETE FROM schema_embeddings WHERE index_name = $1", target)
        elif removed:
            await tx.execute_raw(
                "DELETE FROM schema_embeddings WHERE index_name = $1 AND table_name IN (SELECT jsonb_array_elements_text($2::jsonb))",
                target,
                json.dumps(removed),
            )
        promoted = await tx.execute_raw("UPDATE schema_embeddings SET index_name = $1 WHERE index_name = $2", target, staged)
        if promoted != expected:
            raise RuntimeError("Incomplete staged schema embeddings.")

    async def _external_embeddings(self, settings: AppSettings, dimension: int) -> Any:
        if not await self._ensure_pgvector():
            raise RuntimeError("pgvector extension not available")
        await self._ensure_embedding_column(dimension, settings.ivfflat_lists or 100)
        embeddings = await self._get_embeddings(settings)
        if embeddings is None:
            raise RuntimeError("No embedding provider configured.")
        return embeddings

    async def _get_embeddings(self, settings):
        return await get_embeddings_model(
            settings,
            allow_missing_api_key=True,
            return_none_on_error=True,
            logger_override=logger,
        )

    async def _ensure_pgvector(self) -> bool:
        return await ensure_pgvector_extension(logger_override=logger)

    async def _ensure_embedding_column(self, embedding_dim: int = 1536, index_lists: int = 100) -> bool:
        """Ensure the embedding column exists with the correct dimension.

        Args:
            embedding_dim: Dimension of embedding vectors
            index_lists: IVFFlat lists parameter (higher = slower build, faster query)
        """
        return await ensure_embedding_column(
            table_name="schema_embeddings",
            index_name="schema_embeddings_embedding_idx",
            embedding_dim=embedding_dim,
            index_lists=index_lists,
            logger_override=logger,
        )

    async def _clear_embeddings(self, index_name: str):
        """Clear all embeddings for an index."""
        try:
            db = await get_db()
            await db.execute_raw("DELETE FROM schema_embeddings WHERE index_name = $1", index_name)
        except Exception as e:
            logger.warning(f"Error clearing embeddings: {e}")

    async def _insert_embedding(self, index_name: str, record: SearchRecord, embeddings: Any, dimension: int, config_hash: str) -> None:
        (vector,) = await asyncio.wait_for(embeddings.aembed_documents([record.content]), timeout=120)
        if len(vector) != dimension or not any(vector):
            raise ValueError("Schema embedding does not match the selected model.")
        db = await get_db()
        await db.execute_raw(
            """INSERT INTO schema_embeddings (id, index_name, table_name, table_schema, content, metadata, embedding, created_at)
               VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::text::vector, NOW())""",
            str(uuid.uuid4()),
            index_name,
            record.path,
            record.metadata["table_schema"],
            record.content,
            json.dumps({**record.metadata, "config_hash": config_hash}),
            json.dumps(vector, allow_nan=False),
        )

    def _compute_schema_hash(self, tables: List[TableSchemaInfo]) -> str:
        """Compute a hash of the schema for change detection."""
        schema_data = []
        for table in sorted(tables, key=lambda t: t.full_name):
            schema_data.append(
                {
                    "name": table.full_name,
                    "type": table.table_type,
                    "columns": table.columns,
                    "pk": table.primary_key,
                    "fks": table.foreign_keys,
                    "comment": table.table_comment,
                    "indexes": table.indexes,
                    "checks": table.check_constraints,
                }
            )
        schema_json = json.dumps(schema_data, sort_keys=True)
        return hashlib.sha256(schema_json.encode()).hexdigest()[:16]

    async def _update_schema_hash(self, tool_config_id: str, schema_hash: str):
        """Update the schema hash and timestamp in the tool config."""
        try:
            # Use repository to get decrypted config and properly re-encrypt on update
            tool_config = await repository.get_tool_config(tool_config_id)
            if tool_config and tool_config.connection_config:
                connection_config = dict(tool_config.connection_config)
                connection_config["schema_hash"] = schema_hash
                connection_config["last_schema_indexed_at"] = datetime.now(timezone.utc).isoformat()
                await repository.update_tool_config(tool_config_id, {"connection_config": connection_config})
        except Exception as e:
            logger.warning(f"Error updating schema hash: {e}")

    # =========================================================================
    # Job Persistence
    # =========================================================================

    async def _create_job(self, job: SchemaIndexJob, intent: JobIntent) -> None:
        """Create a job record in the database."""
        db = await get_db()
        await db.schemaindexjob.create(
            data={
                "id": job.id,
                "toolConfigId": job.tool_config_id,
                "searchIntent": Json(intent.model_dump(mode="json")),
                "indexName": job.index_name,
                "totalTables": job.total_tables,
                "processedTables": job.processed_tables,
                "totalChunks": job.total_chunks,
                "processedChunks": job.processed_chunks,
                "createdAt": job.created_at,
            }
        )

    async def _update_job(self, job: SchemaIndexJob):
        """Update a job record in the database."""
        try:
            db = await get_db()
            await db.schemaindexjob.update(
                where={"id": job.id},
                data=cast(
                    Any,
                    {
                        "status": job.status.value,
                        "totalTables": job.total_tables,
                        "processedTables": job.processed_tables,
                        "totalChunks": job.total_chunks,
                        "processedChunks": job.processed_chunks,
                        "errorMessage": job.error_message,
                        "startedAt": job.started_at,
                        "completedAt": job.completed_at,
                    },
                ),
            )
        except Exception as e:
            logger.warning(f"Error updating schema job: {e}")

    async def _get_job_from_db(self, job_id: str) -> Optional[SchemaIndexJobResponse]:
        """Get a job from the database."""
        try:
            db = await get_db()
            prisma_job = await db.schemaindexjob.find_unique(where={"id": job_id})
            if prisma_job:
                job = self._prisma_job_to_model(prisma_job)
                return self.job_to_response(job)
        except Exception as e:
            logger.warning(f"Error getting job from db: {e}")
        return None

    def _prisma_job_to_model(self, prisma_job) -> SchemaIndexJob:
        """Convert Prisma job to model."""
        return SchemaIndexJob(
            id=prisma_job.id,
            tool_config_id=prisma_job.toolConfigId,
            status=SchemaIndexStatus(prisma_job.status),
            index_name=prisma_job.indexName,
            total_tables=prisma_job.totalTables,
            processed_tables=prisma_job.processedTables,
            total_chunks=prisma_job.totalChunks,
            processed_chunks=prisma_job.processedChunks,
            error_message=prisma_job.errorMessage,
            created_at=prisma_job.createdAt,
            started_at=prisma_job.startedAt,
            completed_at=prisma_job.completedAt,
        )

    @staticmethod
    def job_to_response(job: SchemaIndexJob, cancel_requested_override: bool | None = None) -> SchemaIndexJobResponse:
        """Convert a SchemaIndexJob to a SchemaIndexJobResponse."""
        return SchemaIndexJobResponse(
            id=job.id,
            tool_config_id=job.tool_config_id,
            status=job.status,
            index_name=job.index_name,
            progress_percent=job.progress_percent,
            total_tables=job.total_tables,
            processed_tables=job.processed_tables,
            introspected_tables=job.introspected_tables,
            total_chunks=job.total_chunks,
            processed_chunks=job.processed_chunks,
            error_message=job.error_message,
            cancel_requested=(cancel_requested_override if cancel_requested_override is not None else job.cancel_requested),
            status_detail=job.status_detail,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )


# Global singleton
schema_indexer = SchemaIndexerService()


# =============================================================================
# Search Functions
# =============================================================================


async def search_schema_index(
    query: str,
    index_name: str,
    max_results: int = 5,
    *,
    tool_config_id: str | None = None,
    reauthorize: Callable[[SearchScope], Awaitable[bool]] | None = None,
    mode: str = "hybrid",
) -> str:
    """
    Search schema embeddings for relevant table information.

    Args:
        query: Natural language query about database schema
        index_name: The schema index name (usually 'schema_{tool_config_id}')
        max_results: Maximum number of results to return

    Returns:
        Formatted string with matching table schemas
    """
    try:
        no_matches = "No matching tables found in schema index."
        scope = SearchScope("schema", tool_config_id) if tool_config_id else None
        if scope is not None:
            if reauthorize is None:
                return no_matches
            native = await search_server(
                query,
                scopes=[scope],
                reauthorize=reauthorize,
                limit=max_results,
                mode=mode,
                semantic=_schema_semantic,
            )
            if scope not in native.missing_scopes:
                output = "\n\n---\n\n".join(format_hit(hit) for hit in native.hits if hit.scope == scope) or no_matches
                if mode != "text" and native.coverage.get(scope) == "partial":
                    output += "\n\nWarning: Semantic coverage is partial. Some schema matches may be missing."
                return output
            if not await reauthorize(scope):
                return no_matches
        if not index_name.startswith("schema_") or mode == "text":
            return no_matches
        settings = await repository.get_settings()
        if settings is None:
            return "Error: Application settings not configured"
        if getattr(settings, "search_mode", None) == "text" or getattr(settings, "embedding_provider", None) == "builtin":
            return no_matches
        if isinstance(settings, AppSettings) and settings.has_embedding_config_changed():
            return no_matches

        embeddings = await get_embeddings_model(
            settings,
            return_none_on_error=True,
            logger_override=logger,
        )

        if embeddings is None:
            return f"Error: {build_embedding_configuration_error(settings, operation='query')}"

        # Generate query embedding
        embedding = await embeddings.aembed_query(query)
        if scope and reauthorize and not await reauthorize(scope):
            return no_matches

        # Search using centralized pgvector search
        results = await search_pgvector_embeddings(
            table_name="schema_embeddings",
            query_embedding=embedding,
            index_name=index_name,
            max_results=max_results,
            columns=SCHEMA_COLUMNS,
            logger_override=logger,
        )

        if not results or (scope and reauthorize and not await reauthorize(scope)):
            return no_matches

        output_parts = []
        for result in results:
            similarity = result.get("similarity") or 0.0
            content = result.get("content") or ""
            table_name = result.get("table_name") or "unknown"

            output_parts.append(f"[{table_name}] (similarity: {similarity:.3f})\n{content}")

        return "\n\n---\n\n".join(output_parts)

    except EmbeddingOperationError as e:
        logger.error(f"Error searching schema index: {e}")
        return f"Error: {str(e)}"
    except Exception as e:
        logger.error(f"Error searching schema index: {e}")
        return "Error searching schema."
