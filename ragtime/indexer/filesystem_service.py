"""
Filesystem Indexer Service - Creates and manages filesystem indexes.

This service handles:
- Indexing files from Docker volumes, SMB shares, NFS mounts, or local paths
- Incremental indexing (skip unchanged files based on SHA-256 hash)
- Storing embeddings in PostgreSQL (pgvector) or FAISS (in-memory)
- Progress tracking and job management
- Persistent mount management (SMB/NFS shares mounted once, reused across jobs)
"""

import asyncio
import hashlib
import json
import mimetypes
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncContextManager, AsyncIterator, Callable, Dict, List, Literal, Optional, Sequence, cast

from langchain_core.documents import Document

from ragtime.core.app_settings import get_app_settings
from ragtime.core.claude_code import claude_code_config_dir, claude_code_credentials_dir
from ragtime.core.database import get_db
from ragtime.core.datetimes import utc_now
from ragtime.core.file_constants import (
    OCR_EXTENSIONS,
    PARSEABLE_DOCUMENT_EXTENSIONS,
    get_embedding_safety_margin,
)
from ragtime.core.logging import get_logger
from ragtime.core.ocr_contract import OCR_PIPELINE_VERSION, ocr_pipeline_fingerprint
from ragtime.core.ocr_target import OcrTarget, OcrTargetError, resolve_ocr_target
from ragtime.desktop_db_types import FilesystemIndexStatus as PrismaFilesystemIndexStatus
from ragtime.desktop_db_types import Json, TableNotFoundError
from ragtime.indexer.chunking import (
    _chunk_document_batch_sync,
    chunk_semantic_segments,
    is_context_length_error,
    rechunk_documents_batch,
)
from ragtime.indexer.document_parser import (
    VisionOcrError,
    VisionOcrPageError,
    extract_image_structured_async,
    extract_text_from_file_async,
    is_unrecognized_binary,
)
from ragtime.indexer.faiss_refresh import FolderIdentity, embedding_config_hash, folder_inventory, reserve_folder_names
from ragtime.indexer.file_utils import (
    compute_file_hash,
    estimated_file_dimension,
    file_search_policy,
    get_matching_file_pattern,
    is_excluded_by_patterns,
    is_excluded_directory,
    matches_pattern,
    needs_vector_backend,
    pending_file_embeddings,
    promote_file_vectors,
    should_index_file_type,
)
from ragtime.indexer.job_warnings import IndexingWarning, warning_source, warnings_from_persisted
from ragtime.indexer.models import (
    FilesystemAnalysisJob,
    FilesystemAnalysisResult,
    FilesystemAnalysisStatus,
    FilesystemConnectionConfig,
    FilesystemFileMetadata,
    FilesystemIndexJob,
    FilesystemIndexStatus,
    FileTypeStats,
    OcrMode,
    OcrProvider,
    SearchMode,
    VectorStoreType,
)
from ragtime.indexer.repository import repository
from ragtime.indexer.vector_backends import (
    FILESYSTEM_STAGING_PREFIX,
    FaissBackend,
    VectorStoreBackend,
    get_backend,
    get_faiss_backend,
    get_pgvector_backend,
)
from ragtime.indexer.vector_utils import (
    embed_documents_subbatched,
    ensure_pgvector_extension,
    get_embeddings_model,
)
from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchScope
from ragtime.search.extraction import extract_chunks, is_excluded_content, is_excluded_path
from ragtime.search.indexing import begin_index, records_for_chunks
from ragtime.search.job_intent import JobContext, JobIntent, JobIntentError, check_source, load_retry_intent, prepare_job, verify_job
from ragtime.search.ownership import IndexOwnershipError, check_index_owner, lock_index_names
from ragtime.search.storage import SearchStore

if TYPE_CHECKING:
    from prisma.types import FilesystemIndexJobCreateInput

logger = get_logger(__name__)

_ANALYSIS_RETENTION_SECONDS = 1800
_ANALYSIS_MAX_RECORDS = 200


def _policy_mode(policy: SearchPolicy) -> SearchMode:
    if policy.mode == "hybrid":
        return "hybrid"
    if policy.mode == "text":
        return "text"
    raise ValueError("Unknown folder search mode")


async def _native_source_hashes(db: Any, active: SearchGeneration) -> dict[str, str]:
    """Native hashes also identify text published while its vector sidecar was unavailable."""
    rows = await db.query_raw(
        """
        SELECT f.path, r.metadata->>'source_hash' AS digest
        FROM native_search_scopes s JOIN native_search_files f ON f.scope_id = s.id AND NOT f.staged
        JOIN native_search_records r ON r.file_id = f.id AND r.ordinal = 0
        WHERE s.source = $1 AND s.index_id = $2 AND s.generation = $3
        """,
        active.scope.source,
        active.scope.index_id,
        active.generation,
    )
    return {row["path"]: row["digest"] for row in rows}


async def _verified_folder_job(job: FilesystemIndexJob, intent: JobIntent) -> tuple[JobContext, FilesystemConnectionConfig]:
    if intent.source != "filesystem" or intent.tool_config_id != job.tool_config_id:
        raise JobIntentError()
    context = await verify_job(intent)
    config = _folder_config(context.connection_config, intent)
    if config.index_name != job.index_name:
        raise JobIntentError()
    return context, config


async def _require_faiss_tool(tool_id: str, index_name: str) -> None:
    tool = await repository.get_tool_config(tool_id)
    if not tool or tool.connection_config.get("index_name") != index_name or tool.connection_config.get("vector_store_type") != VectorStoreType.FAISS:
        raise RuntimeError("Folder tool was removed or renamed before refresh")


def _folder_config(connection: dict[str, Any], intent: JobIntent) -> FilesystemConnectionConfig:
    if intent.search_mode is not None:
        connection = connection | {"search_mode": intent.search_mode}
    elif intent.base_generation is None and intent.effective_mode == "text" and connection.get("search_mode") == "hybrid":
        # A saved mode is not consent for external work while the server is set to text.
        connection = connection | {"search_mode": "text"}
    return FilesystemConnectionConfig.model_validate(connection)


async def _promote_legacy_pgvector(tx: Any, index_name: str, staging_index_name: str) -> None:
    staged_rows = await tx.query_raw(
        "SELECT EXISTS(SELECT 1 FROM filesystem_embeddings WHERE index_name = $1) AS has_rows",
        staging_index_name,
    )
    if isinstance(staged_rows, list) and (not staged_rows or not staged_rows[0].get("has_rows")):
        raise RuntimeError("Filesystem replacement contains no valid embeddings; the existing index was preserved")
    await promote_file_vectors(tx, index_name, staging_index_name, set(), rebuild=True)
    await tx.execute_raw("DELETE FROM filesystem_file_metadata WHERE index_name = $1", index_name)
    await tx.execute_raw(
        "UPDATE filesystem_file_metadata SET index_name = $1 WHERE index_name = $2",
        index_name,
        staging_index_name,
    )


async def _drop_stale_pgvector_paths(tx: Any, index_name: str, stale: list[str]) -> None:
    if not stale:
        return
    await tx.execute_raw(
        "DELETE FROM filesystem_embeddings WHERE index_name = $1 AND file_path IN (SELECT jsonb_array_elements_text($2::jsonb))",
        index_name,
        json.dumps(stale),
    )
    await tx.filesystemfilemetadata.delete_many(where={"indexName": index_name, "filePath": {"in": stale}})


async def _check_folder_owner(tx: Any, name: str, tool_id: str, job_id: str | None = None) -> None:
    tool = await tx.toolconfig.find_unique(where={"id": tool_id})
    if not tool:
        raise IndexOwnershipError("Folder tool no longer exists")
    await lock_index_names(tx, name, tool.name)
    await check_index_owner(tx, name, "filesystem", owner_id=tool_id, job_id=job_id, require_idle=True)
    if job_id:
        running = await tx.query_raw(
            """
            SELECT id FROM filesystem_index_jobs WHERE id = $1 AND index_name = $2 AND tool_config_id = $3
              AND status IN ('pending', 'indexing') FOR UPDATE
            """,
            job_id,
            name,
            tool_id,
        )
        if not running:
            raise IndexOwnershipError("Folder indexing job is no longer active")


def _claude_code_scan_exclusions(base_path: Path) -> set[Path] | None:
    base = base_path.resolve()
    login_dirs = (claude_code_config_dir().resolve(), claude_code_credentials_dir().resolve())
    if any(base.is_relative_to(directory) for directory in login_dirs):
        return None
    return {directory.relative_to(base) for directory in login_dirs if directory.is_relative_to(base)}


@dataclass
class MountInfo:
    """Tracks state of a mounted filesystem."""

    tool_config_id: str
    mount_point: str
    mount_type: str  # "smb" or "nfs"
    effective_path: str  # mount_point + base_path offset
    mounted_at: datetime = field(default_factory=utc_now)
    last_accessed: datetime = field(default_factory=utc_now)
    reference_count: int = 0  # Number of active jobs using this mount


class _FilesystemChunk(str):
    """Text payload retaining the source Document metadata until backend insertion."""

    metadata: dict[str, Any]

    def __new__(cls, text: str, metadata: dict[str, Any]):
        value = super().__new__(cls, text)
        value.metadata = metadata
        return value


class FilesystemIndexerService:
    """Service for creating and managing filesystem indexes with pgvector."""

    def __init__(self) -> None:
        self._active_jobs: Dict[str, FilesystemIndexJob] = {}
        self._cancellation_flags: Dict[str, bool] = {}  # job_id -> should_cancel
        self._publishing: set[str] = set()
        self._running_tasks: Dict[str, asyncio.Task] = {}  # job_id -> task
        self._shutdown = False
        # Analysis job tracking (in-memory since analysis is fast)
        self._analysis_jobs: Dict[str, FilesystemAnalysisJob] = {}
        self._analysis_results: Dict[str, FilesystemAnalysisResult] = {}
        # Persistent mount tracking: tool_config_id -> MountInfo
        self._mounts: Dict[str, MountInfo] = {}
        self._mount_lock = threading.Lock()  # Protect mount operations
        # Note: Ollama vision OCR uses centralized semaphore from ollama_concurrency

    def _prune_analysis_state(self) -> None:
        """Bound analysis in-memory state by age and max records."""
        now = utc_now().timestamp()
        expired_ids: list[str] = []
        for job_id, job in self._analysis_jobs.items():
            completed_at = getattr(job, "completed_at", None)
            if completed_at is None:
                continue
            age = now - completed_at.timestamp()
            if age > _ANALYSIS_RETENTION_SECONDS:
                expired_ids.append(job_id)

        for job_id in expired_ids:
            self._analysis_jobs.pop(job_id, None)
            self._analysis_results.pop(job_id, None)

        if len(self._analysis_jobs) <= _ANALYSIS_MAX_RECORDS:
            return

        sortable_ids = sorted(
            self._analysis_jobs.keys(),
            key=lambda job_id: (
                getattr(self._analysis_jobs[job_id], "completed_at", None)
                or getattr(self._analysis_jobs[job_id], "created_at", None)
                or datetime.min.replace(tzinfo=timezone.utc)
            ).timestamp(),
        )
        overflow_count = len(self._analysis_jobs) - _ANALYSIS_MAX_RECORDS
        for job_id in sortable_ids[:overflow_count]:
            self._analysis_jobs.pop(job_id, None)
            self._analysis_results.pop(job_id, None)

    async def _append_embedding_dimension_warning(self, warnings: List[str]) -> None:
        """Warn when embedding dimensions exceed pgvector's 2000-dim index limit."""
        try:
            settings = await repository.get_settings()
        except Exception as e:
            logger.debug(f"Could not load settings for embedding warning: {e}")
            return

        model = settings.embedding_model
        dimension = estimated_file_dimension(settings)

        limit = 2000
        if dimension is not None and dimension > limit:
            model_info = f" ({model})" if model else ""
            warnings.insert(
                0,
                (
                    f"Embedding dimension {dimension}{model_info} exceeds pgvector's {limit}-dim index limit. "
                    "Search will fall back to exact (non-indexed). Use a model with <=2000 dimensions, "
                    "or configure lower dimensions in Embedding Configuration."
                ),
            )

    def _get_mount_key(self, config: FilesystemConnectionConfig) -> str:
        """Generate a unique key for a mount based on its configuration."""
        if config.mount_type == "smb":
            return f"smb://{config.smb_host}/{config.smb_share}"
        elif config.mount_type == "nfs":
            return f"nfs://{config.nfs_host}:{config.nfs_export}"
        else:
            return f"local:{config.base_path}"

    async def _check_mount_health(self, mount_info: MountInfo) -> bool:
        """Check if a mount point is still accessible."""
        try:
            mount_path = Path(mount_info.mount_point)
            # Quick check: can we list the directory?
            await asyncio.to_thread(lambda: list(mount_path.iterdir())[:1])
            return True
        except Exception as e:
            logger.warning(f"Mount health check failed for {mount_info.mount_point}: {e}")
            return False

    async def _do_mount_smb(self, config: FilesystemConnectionConfig, mount_point: str) -> None:
        """Execute SMB mount command."""
        smb_path = f"//{config.smb_host}/{config.smb_share}"
        mount_opts = []
        if config.smb_user:
            mount_opts.append(f"user={config.smb_user}")
        if config.smb_password:
            mount_opts.append(f"password={config.smb_password}")
        if config.smb_domain:
            mount_opts.append(f"domain={config.smb_domain}")
        mount_opts.extend(["vers=3.0", "sec=ntlmssp"])

        cmd = [
            "mount",
            "-t",
            "cifs",
            smb_path,
            mount_point,
            "-o",
            ",".join(mount_opts),
        ]

        logger.info(f"Mounting SMB share {smb_path} to {mount_point}")
        result = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=30)

        if result.returncode != 0:
            error_msg = result.stderr.strip() or "Unknown mount error"
            raise RuntimeError(f"Failed to mount SMB share: {error_msg}")

    async def _do_mount_nfs(self, config: FilesystemConnectionConfig, mount_point: str) -> None:
        """Execute NFS mount command."""
        nfs_path = f"{config.nfs_host}:{config.nfs_export}"
        mount_opts = config.nfs_options or "ro,soft,timeo=30"

        cmd = ["mount", "-t", "nfs", nfs_path, mount_point, "-o", mount_opts]

        logger.info(f"Mounting NFS export {nfs_path} to {mount_point}")
        result = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=30)

        if result.returncode != 0:
            error_msg = result.stderr.strip() or "Unknown mount error"
            raise RuntimeError(f"Failed to mount NFS export: {error_msg}")

    async def _do_unmount(self, mount_point: str) -> None:
        """Unmount a filesystem and cleanup mount point."""
        logger.info(f"Unmounting {mount_point}")
        try:
            await asyncio.to_thread(
                subprocess.run,
                ["umount", mount_point],
                capture_output=True,
                timeout=30,
            )
        except Exception as e:
            logger.warning(f"Error unmounting {mount_point}: {e}")
        try:
            await asyncio.to_thread(shutil.rmtree, mount_point, True)
        except Exception as e:
            logger.warning(f"Error cleaning up mount point {mount_point}: {e}")

    @asynccontextmanager
    async def _mount_filesystem(self, config: FilesystemConnectionConfig, tool_config_id: str | None = None) -> AsyncIterator[Path]:
        """
        Context manager for filesystem access with persistent mount reuse.

        For docker_volume/local mounts, yields base_path directly.
        For smb/nfs mounts:
          - Reuses existing mount if available and healthy
          - Creates new mount if needed
          - Tracks reference count for cleanup safety
          - Does NOT unmount on exit (mounts persist until tool deletion)

        Args:
            config: Filesystem connection configuration
            tool_config_id: Tool config ID for mount tracking (optional for backward compat)
        """
        mount_type = config.mount_type

        # Docker volume / local - no mounting needed
        if mount_type in ("docker_volume", "local"):
            yield Path(config.base_path)
            return

        mount_key = self._get_mount_key(config)

        # Check for existing mount
        with self._mount_lock:
            existing_mount = self._mounts.get(mount_key)

        if existing_mount:
            # Verify mount is still healthy
            if await self._check_mount_health(existing_mount):
                logger.info(f"Reusing existing mount for {mount_key}")
                with self._mount_lock:
                    existing_mount.reference_count += 1
                    existing_mount.last_accessed = utc_now()
                try:
                    yield Path(existing_mount.effective_path)
                finally:
                    with self._mount_lock:
                        existing_mount.reference_count -= 1
                return
            else:
                # Mount is stale, remove it and remount
                logger.warning(f"Existing mount {mount_key} is stale, remounting")
                await self._do_unmount(existing_mount.mount_point)
                with self._mount_lock:
                    del self._mounts[mount_key]

        # Create new mount
        prefix = "ragtime_smb_" if mount_type == "smb" else "ragtime_nfs_"
        mount_point = tempfile.mkdtemp(prefix=prefix)

        try:
            if mount_type == "smb":
                await self._do_mount_smb(config, mount_point)
            elif mount_type == "nfs":
                await self._do_mount_nfs(config, mount_point)
            else:
                await asyncio.to_thread(shutil.rmtree, mount_point, True)
                raise ValueError(f"Unknown mount type: {mount_type}")

            # Calculate effective path
            rel_path = config.base_path.lstrip("/")
            effective_path = Path(mount_point) / rel_path if rel_path else Path(mount_point)

            logger.info(f"Mount successful, effective path: {effective_path}")

            # Register the persistent mount
            mount_info = MountInfo(
                tool_config_id=tool_config_id or mount_key,
                mount_point=mount_point,
                mount_type=mount_type,
                effective_path=str(effective_path),
                reference_count=1,
            )
            with self._mount_lock:
                self._mounts[mount_key] = mount_info

            try:
                yield effective_path
            finally:
                # Decrement reference count but DON'T unmount
                with self._mount_lock:
                    if mount_key in self._mounts:
                        self._mounts[mount_key].reference_count -= 1

        except Exception:
            # Only cleanup on mount failure, not on job completion
            await asyncio.to_thread(shutil.rmtree, mount_point, True)
            raise

    def filesystem_access(self, config: FilesystemConnectionConfig, tool_config_id: str | None = None) -> AsyncContextManager[Path]:
        return self._mount_filesystem(config, tool_config_id)

    async def unmount_tool(self, tool_config_id: str) -> bool:
        """
        Unmount filesystem for a tool config (called on tool deletion).

        Args:
            tool_config_id: The tool config ID to unmount

        Returns:
            True if unmounted, False if not found or still in use
        """
        mount_key_to_remove = None

        with self._mount_lock:
            for mount_key, mount_info in self._mounts.items():
                if mount_info.tool_config_id == tool_config_id:
                    if mount_info.reference_count > 0:
                        logger.warning(f"Cannot unmount {mount_key}: {mount_info.reference_count} active jobs")
                        return False
                    mount_key_to_remove = mount_key
                    break

        if mount_key_to_remove:
            mount_info = self._mounts[mount_key_to_remove]
            await self._do_unmount(mount_info.mount_point)
            with self._mount_lock:
                del self._mounts[mount_key_to_remove]
            logger.info(f"Unmounted filesystem for tool {tool_config_id}")
            return True

        return False

    async def cleanup_all_mounts(self) -> int:
        """
        Unmount all filesystems (called on service shutdown).

        Returns:
            Number of mounts cleaned up
        """
        cleaned = 0
        with self._mount_lock:
            mount_keys = list(self._mounts.keys())

        for mount_key in mount_keys:
            mount_info = self._mounts.get(mount_key)
            if mount_info:
                await self._do_unmount(mount_info.mount_point)
                with self._mount_lock:
                    del self._mounts[mount_key]
                cleaned += 1

        logger.info(f"Cleaned up {cleaned} mounts on shutdown")
        return cleaned

    def get_active_mounts(self) -> List[Dict[str, Any]]:
        """Get information about all active mounts for debugging."""
        with self._mount_lock:
            return [
                {
                    "mount_key": key,
                    "tool_config_id": info.tool_config_id,
                    "mount_point": info.mount_point,
                    "mount_type": info.mount_type,
                    "effective_path": info.effective_path,
                    "mounted_at": info.mounted_at.isoformat(),
                    "last_accessed": info.last_accessed.isoformat(),
                    "reference_count": info.reference_count,
                }
                for key, info in self._mounts.items()
            ]

    async def _cleanup_stale_jobs(self) -> int:
        """
        Clean up any jobs left in pending/indexing state from a previous run.

        This handles cases where the server was restarted while indexing was
        in progress. Those jobs will never complete, so mark them as failed.

        Returns the number of orphaned jobs cleaned up.
        """
        try:
            db = await get_db()

            # Find all jobs stuck in pending or indexing state
            result = await db.execute_raw("""
                UPDATE filesystem_index_jobs
                SET status = 'failed',
                    error_message = 'Job interrupted by server restart',
                    completed_at = NOW()
                WHERE status IN ('pending', 'indexing')
                RETURNING id
                """)

            # result is the count of updated rows
            count = result if isinstance(result, int) else 0
            if count > 0:
                logger.info(f"Cleaned up {count} orphaned filesystem indexing job(s)")
            return count

        except Exception as e:
            logger.warning(f"Failed to clean up orphaned jobs: {e}")
            return 0

    async def ensure_pgvector_extension(self) -> bool:
        """
        Ensure pgvector extension is installed in the database.

        Returns True if pgvector is available, False otherwise.
        """
        return await ensure_pgvector_extension(logger_override=logger)

    async def validate_path_access(self, config: FilesystemConnectionConfig) -> Dict[str, Any]:
        """
        Validate that the configured path is accessible.

        Returns a dict with:
        - success: bool
        - message: str
        - file_count: int (if success)
        - sample_files: list[str] (if success)
        """
        try:
            base_path = Path(config.base_path)

            if not base_path.exists():
                return {
                    "success": False,
                    "message": f"Path does not exist: {config.base_path}",
                }

            if not base_path.is_dir():
                return {
                    "success": False,
                    "message": f"Path is not a directory: {config.base_path}",
                }

            # Check read access
            if not os.access(base_path, os.R_OK):
                return {
                    "success": False,
                    "message": f"No read access to path: {config.base_path}",
                }

            # Count files matching patterns
            matching_files = self._collect_files(config, limit=100)
            sample_files = [str(f.relative_to(base_path)) for f in matching_files[:10]]

            return {
                "success": True,
                "message": f"Path accessible, found {len(matching_files)}+ matching files",
                "file_count": len(matching_files),
                "sample_files": sample_files,
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"Error accessing path: {str(e)}",
            }

    def _collect_files(
        self,
        config: FilesystemConnectionConfig,
        limit: Optional[int] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> List[Path]:
        """
        Collect files matching the configuration patterns.

        Respects exclude patterns and size limits. Include patterns are treated as
        explicit matches, but non-binary files are also included so text-like files
        without common extensions (for example .plist or extensionless scripts)
        are indexed.
        Also intelligently skips cloud placeholder files (OneDrive/iCloud):
        - Symlinks (not followed)
        - Zero-byte files (cloud-only placeholders)

        Args:
            config: Filesystem configuration
            limit: Maximum number of files to collect
            progress_callback: Optional callback(files_found, current_dir) for progress updates
        """
        base_path = Path(config.base_path)
        matching_files: List[Path] = []
        strict_scan = (config.vector_store_type == VectorStoreType.FAISS or config.search_mode is not None) and limit is None
        login_paths = _claude_code_scan_exclusions(base_path)
        if login_paths is None:
            if strict_scan:
                raise RuntimeError("Cannot refresh a FAISS index from an excluded directory")
            return matching_files
        max_size_bytes = config.max_file_size_mb * 1024 * 1024
        dirs_scanned = 0

        # Build exclude patterns for matching - uses shared matches_pattern from file_utils
        exclude_patterns = config.exclude_patterns

        # Use os.walk for better control and progress tracking
        def scan_error(error: OSError) -> None:
            if strict_scan:
                raise error

        walker = os.walk(base_path, onerror=scan_error, followlinks=False) if config.recursive else [(str(base_path), [], os.listdir(base_path))]

        for dirpath, dirnames, filenames in walker:
            dirs_scanned += 1
            current_dir = Path(dirpath)
            relative_dir = current_dir.relative_to(base_path)
            dirnames[:] = [name for name in dirnames if relative_dir / name not in login_paths and not is_excluded_path((relative_dir / name).as_posix())]

            # Check for cancellation between directories
            if cancel_check and cancel_check():
                return matching_files

            # Update progress every 10 directories or on first directory
            if progress_callback and (dirs_scanned == 1 or dirs_scanned % 10 == 0):
                rel_dir = str(current_dir.relative_to(base_path)) if current_dir != base_path else "/"
                progress_callback(len(matching_files), rel_dir)

            # Check if we've hit the limit
            if limit and len(matching_files) >= limit:
                return matching_files

            for filename in filenames:
                if cancel_check and cancel_check():
                    return matching_files
                file_path = current_dir / filename
                if is_excluded_path((relative_dir / filename).as_posix()):
                    continue

                try:
                    # Skip symlinks - use lstat to avoid following
                    # Wrap in try/except as SMB can fail even on lstat
                    try:
                        stat_info = file_path.lstat()
                        # Check if it's a symlink using the mode
                        if stat.S_ISLNK(stat_info.st_mode):
                            continue
                    except OSError:
                        if strict_scan:
                            raise
                        # Can't even lstat - skip this file (broken symlink, cloud placeholder, etc.)
                        continue

                    if not stat.S_ISREG(stat_info.st_mode):
                        continue

                    # Check file size and skip zero-byte files
                    # Re-use stat_info from lstat if available
                    file_size = stat_info.st_size
                    if file_size == 0:
                        continue
                    if file_size > max_size_bytes:
                        continue

                    # Check exclude patterns (use shared matches_pattern)
                    rel_path = str(file_path.relative_to(base_path))
                    if matches_pattern(rel_path, exclude_patterns):
                        continue

                    matches_include = matches_pattern(filename, config.file_patterns) or matches_pattern(rel_path, config.file_patterns)
                    if not should_index_file_type(
                        file_path,
                        matches_include_pattern=matches_include,
                        ocr_enabled=config.ocr_mode != OcrMode.DISABLED,
                        raise_on_error=strict_scan,
                    ):
                        continue

                    if strict_scan and len(matching_files) >= config.max_total_files:
                        raise RuntimeError("FAISS folder scan exceeds max_total_files; refusing to publish a partial index")
                    matching_files.append(file_path)

                    # Stop at max_total_files
                    if not strict_scan and len(matching_files) >= config.max_total_files:
                        logger.warning(f"Reached max_total_files limit ({config.max_total_files})")
                        return matching_files

                    if limit and len(matching_files) >= limit:
                        return matching_files

                except OSError as e:
                    if strict_scan:
                        raise
                    # Skip any file that causes I/O errors (network issues, permissions, etc.)
                    logger.debug(f"Skipping inaccessible file {file_path}: {e}")
                    continue

        # Final progress update
        if progress_callback:
            progress_callback(len(matching_files), "Complete")

        return matching_files

    async def trigger_index(
        self,
        tool_config_id: str,
        config: FilesystemConnectionConfig,
        full_reindex: bool = False,
        *,
        search_mode: str | None = None,
        adopt_search_settings: bool = False,
        retry_intent: JobIntent | None = None,
    ) -> FilesystemIndexJob:
        """
        Trigger filesystem indexing for a tool configuration.

        Args:
            tool_config_id: ID of the tool config
            config: Filesystem connection configuration
            full_reindex: If True, re-index all files regardless of hash
        """
        if adopt_search_settings and not full_reindex:
            raise ValueError("Changing search settings requires a full re-index")
        context = await prepare_job(
            SearchScope("filesystem", tool_config_id),
            full_reindex=full_reindex,
            search_mode=search_mode,
            adopt_search_settings=adopt_search_settings,
            retry_intent=retry_intent,
        )
        config = _folder_config(context.connection_config, context.intent)

        job = FilesystemIndexJob(
            id=str(uuid.uuid4()),
            tool_config_id=tool_config_id,
            index_name=config.index_name,
            status=FilesystemIndexStatus.PENDING,
        )

        # Create job in database
        await self._create_job(job, intent=context.intent)
        self._active_jobs[job.id] = job

        # Start processing in background
        task = asyncio.create_task(
            self._process_index(job, config, context.intent.full_reindex, adopt_search_settings=context.intent.adopt_search_settings, intent=context.intent)
        )
        self._running_tasks[job.id] = task

        return job

    async def _create_job(self, job: FilesystemIndexJob, *, intent: JobIntent | None = None) -> None:
        """Create a filesystem index job in the database."""
        db = await get_db()
        async with db.tx() as tx:
            await _check_folder_owner(tx, job.index_name, job.tool_config_id)
            data: "FilesystemIndexJobCreateInput" = {
                "id": job.id,
                "toolConfigId": job.tool_config_id,
                "status": PrismaFilesystemIndexStatus(job.status.value),
                "indexName": job.index_name,
                "totalFiles": job.total_files,
                "processedFiles": job.processed_files,
                "skippedFiles": job.skipped_files,
                "totalChunks": job.total_chunks,
                "processedChunks": job.processed_chunks,
                "errorMessage": job.error_message,
                "warnings": Json(job.warnings.model_dump(mode="json")),
                "createdAt": job.created_at,
            }
            if intent:
                data["searchIntent"] = Json(intent.model_dump(mode="json"))
            await tx.filesystemindexjob.create(data=data)

    async def _update_job(self, job: FilesystemIndexJob) -> None:
        """Update a filesystem index job in the database."""
        db = await get_db()
        updated = await db.filesystemindexjob.update_many(
            where=cast(Any, {"id": job.id, "status": {"in": [PrismaFilesystemIndexStatus.pending, PrismaFilesystemIndexStatus.indexing]}}),
            data={
                "status": PrismaFilesystemIndexStatus(job.status.value),
                "totalFiles": job.total_files,
                "processedFiles": job.processed_files,
                "skippedFiles": job.skipped_files,
                "totalChunks": job.total_chunks,
                "processedChunks": job.processed_chunks,
                "errorMessage": job.error_message,
                "warnings": Json(job.warnings.model_dump(mode="json")),
                "startedAt": job.started_at,
                "completedAt": job.completed_at,
            },
        )
        if not updated and job.status in (FilesystemIndexStatus.PENDING, FilesystemIndexStatus.INDEXING):
            raise IndexOwnershipError("Folder indexing job is no longer active")

    async def get_job(self, job_id: str) -> Optional[FilesystemIndexJob]:
        """Get a filesystem index job by ID."""
        if job_id in self._active_jobs:
            return self._active_jobs[job_id]

        db = await get_db()
        prisma_job = await db.filesystemindexjob.find_unique(where={"id": job_id})

        if not prisma_job:
            return None

        return FilesystemIndexJob(
            id=prisma_job.id,
            tool_config_id=prisma_job.toolConfigId,
            status=FilesystemIndexStatus(prisma_job.status),
            index_name=prisma_job.indexName,
            total_files=prisma_job.totalFiles,
            processed_files=prisma_job.processedFiles,
            skipped_files=prisma_job.skippedFiles,
            total_chunks=prisma_job.totalChunks,
            processed_chunks=prisma_job.processedChunks,
            error_message=prisma_job.errorMessage,
            warnings=warnings_from_persisted(getattr(prisma_job, "warnings", None)),
            created_at=prisma_job.createdAt,
            started_at=prisma_job.startedAt,
            completed_at=prisma_job.completedAt,
        )

    async def list_jobs(self, tool_config_id: Optional[str] = None) -> List[FilesystemIndexJob]:
        """List filesystem index jobs, optionally filtered by tool config."""
        db = await get_db()
        if tool_config_id:
            prisma_jobs = await db.filesystemindexjob.find_many(
                where={"toolConfigId": tool_config_id},
                order={"createdAt": "desc"},
                take=50,
            )
        else:
            prisma_jobs = await db.filesystemindexjob.find_many(
                order={"createdAt": "desc"},
                take=50,
            )

        jobs = []
        for j in prisma_jobs:
            # Check if this job is active in memory (has live progress data)
            if j.id in self._active_jobs:
                # Use in-memory job which has real-time progress data
                jobs.append(self._active_jobs[j.id])
            else:
                # Use DB data for completed/historical jobs
                jobs.append(
                    FilesystemIndexJob(
                        id=j.id,
                        tool_config_id=j.toolConfigId,
                        status=FilesystemIndexStatus(j.status),
                        index_name=j.indexName,
                        total_files=j.totalFiles,
                        processed_files=j.processedFiles,
                        skipped_files=j.skippedFiles,
                        total_chunks=j.totalChunks,
                        processed_chunks=j.processedChunks,
                        error_message=j.errorMessage,
                        warnings=warnings_from_persisted(getattr(j, "warnings", None)),
                        created_at=j.createdAt,
                        started_at=j.startedAt,
                        completed_at=j.completedAt,
                        cancel_requested=False,
                    )
                )

        return jobs

    async def cancel_job(self, job_id: str) -> bool:
        """
        Request cancellation of an active indexing job.

        Returns True if cancellation was requested, False if job not found or already complete.
        """
        if job_id in self._publishing:
            return False
        # Check if job is active in memory
        if job_id in self._active_jobs:
            job = self._active_jobs[job_id]
            if job.status in (
                FilesystemIndexStatus.PENDING,
                FilesystemIndexStatus.INDEXING,
            ):
                logger.info(f"Requesting cancellation for active job {job_id}")
                self._cancellation_flags[job_id] = True
                # Surface cancellation to clients immediately
                job.error_message = "Cancellation requested"
                job.cancel_requested = True
                await self._update_job(job)
                return True
            return False

        # Check database for the job
        db = await get_db()
        prisma_job = await db.filesystemindexjob.find_unique(where={"id": job_id})
        if not prisma_job:
            return False

        # Can only cancel pending/indexing jobs
        if prisma_job.status in (PrismaFilesystemIndexStatus.pending, PrismaFilesystemIndexStatus.indexing):
            # Job is not running in memory but stuck in DB - directly mark as cancelled
            logger.info(f"Directly cancelling orphaned job {job_id} (not in active jobs)")
            await db.filesystemindexjob.update(
                where={"id": job_id},
                data={
                    "status": PrismaFilesystemIndexStatus.cancelled,
                    "errorMessage": "Job cancelled (was orphaned)",
                    "completedAt": utc_now(),
                },
            )
            return True

        return False

    async def shutdown(self) -> None:
        """Shutdown the service and cancel all running tasks."""
        logger.info("Filesystem indexer service shutting down")
        self._shutdown = True

        # A published generation cannot be cancelled safely while PostgreSQL
        # is acknowledging COMMIT. Let those jobs finish recording their result.
        for job_id, task in list(self._running_tasks.items()):
            if not task.done():
                if job_id not in self._publishing:
                    task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                logger.info(f"Stopped filesystem indexing task {job_id}")

        self._running_tasks.clear()
        self._active_jobs.clear()
        self._cancellation_flags.clear()
        self._analysis_jobs.clear()
        self._analysis_results.clear()
        await self.cleanup_all_mounts()

    async def retry_job(self, job_id: str) -> Optional[FilesystemIndexJob]:
        """
        Retry a failed or cancelled filesystem indexing job.

        Creates a new job using the same tool configuration.

        Args:
            job_id: The ID of the failed/cancelled job to retry

        Returns:
            The new job if successful, None if the original job wasn't found
            or wasn't in a retryable state.
        """
        db = await get_db()
        failed_job = await db.filesystemindexjob.find_unique(where={"id": job_id})
        if not failed_job:
            return None

        # Can only retry failed or cancelled jobs
        if failed_job.status not in (
            FilesystemIndexStatus.FAILED,
            FilesystemIndexStatus.CANCELLED,
        ):
            logger.warning(f"Cannot retry job {job_id} with status {failed_job.status}")
            return None

        tool_id = getattr(failed_job, "toolConfigId", None)
        if not isinstance(tool_id, str) or not tool_id.strip():
            raise JobIntentError()
        intent = load_retry_intent(failed_job, SearchScope("filesystem", tool_id))
        context = await verify_job(intent)
        return await self.trigger_index(
            tool_config_id=tool_id,
            config=_folder_config(context.connection_config, intent),
            full_reindex=intent.full_reindex,
            search_mode=intent.search_mode,
            adopt_search_settings=intent.adopt_search_settings,
            retry_intent=intent,
        )

    def _is_cancelled(self, job_id: str) -> bool:
        """Check if a job has been marked for cancellation."""
        return self._cancellation_flags.get(job_id, False)

    async def _get_file_metadata(
        self,
        index_name: str,
        file_path: str,
    ) -> Optional[FilesystemFileMetadata]:
        """Get file metadata for incremental indexing."""
        db = await get_db()
        result = await db.filesystemfilemetadata.find_first(where={"indexName": index_name, "filePath": file_path})
        if not result:
            return None

        return FilesystemFileMetadata(
            id=result.id,
            index_name=result.indexName,
            file_path=result.filePath,
            file_hash=result.fileHash,
            file_size=int(result.fileSize),
            mime_type=result.mimeType,
            chunk_count=result.chunkCount,
            last_indexed=result.lastIndexed,
        )

    async def _get_file_metadata_batch(
        self,
        index_name: str,
        file_paths: List[str],
    ) -> Dict[str, FilesystemFileMetadata]:
        """Get file metadata for incremental indexing in batches."""
        if not file_paths:
            return {}

        db = await get_db()
        metadata_by_path: Dict[str, FilesystemFileMetadata] = {}
        batch_size = 500

        for batch_start in range(0, len(file_paths), batch_size):
            batch_paths = file_paths[batch_start : batch_start + batch_size]
            results = await db.filesystemfilemetadata.find_many(
                where={
                    "indexName": index_name,
                    "filePath": {"in": batch_paths},
                }
            )

            for result in results:
                metadata_by_path[result.filePath] = FilesystemFileMetadata(
                    id=result.id,
                    index_name=result.indexName,
                    file_path=result.filePath,
                    file_hash=result.fileHash,
                    file_size=int(result.fileSize),
                    mime_type=result.mimeType,
                    chunk_count=result.chunkCount,
                    last_indexed=result.lastIndexed,
                )

        return metadata_by_path

    async def _invalidate_ocr_source_metadata(self, index_name: str, sources: List[str]) -> None:
        """Retry omitted pages next run, even after a partial full replacement."""
        if not sources:
            return
        db = await get_db()
        await db.filesystemfilemetadata.delete_many(where={"indexName": index_name, "filePath": {"in": sources}})

    async def _upsert_file_metadata(self, metadata: FilesystemFileMetadata) -> None:
        """Upsert file metadata for tracking."""
        db = await get_db()
        await db.filesystemfilemetadata.upsert(
            where={
                "indexName_filePath": {
                    "indexName": metadata.index_name,
                    "filePath": metadata.file_path,
                }
            },
            data={
                "create": {
                    "id": metadata.id or str(uuid.uuid4()),
                    "indexName": metadata.index_name,
                    "filePath": metadata.file_path,
                    "fileHash": metadata.file_hash,
                    "fileSize": metadata.file_size,
                    "mimeType": metadata.mime_type,
                    "chunkCount": metadata.chunk_count,
                    "lastIndexed": metadata.last_indexed,
                },
                "update": {
                    "fileHash": metadata.file_hash,
                    "fileSize": metadata.file_size,
                    "mimeType": metadata.mime_type,
                    "chunkCount": metadata.chunk_count,
                    "lastIndexed": metadata.last_indexed,
                },
            },
        )

    async def _upsert_file_metadata_batch(self, metadata_list: List[FilesystemFileMetadata], *, tx: Any = None) -> int:
        """Batch upsert file metadata for tracking.

        Uses raw SQL with ON CONFLICT for efficient batch upserts.
        Returns the number of records upserted.
        """
        if not metadata_list:
            return 0

        db = tx if tx is not None else await get_db()
        batch_size = 100
        total_upserted = 0

        for batch_start in range(0, len(metadata_list), batch_size):
            batch = metadata_list[batch_start : batch_start + batch_size]
            values_list = []

            for meta in batch:
                meta_id = meta.id or str(uuid.uuid4())
                escaped_index = meta.index_name.replace("'", "''")
                escaped_path = meta.file_path.replace("'", "''")
                escaped_hash = meta.file_hash.replace("'", "''")
                mime_type = f"'{meta.mime_type.replace(chr(39), chr(39) + chr(39))}'" if meta.mime_type else "NULL"
                indexed_at = meta.last_indexed.strftime("%Y-%m-%d %H:%M:%S")

                values_list.append(
                    f"('{meta_id}', '{escaped_index}', '{escaped_path}', '{escaped_hash}', {meta.file_size}, {mime_type}, {meta.chunk_count}, '{indexed_at}')"
                )

            if values_list:
                values_sql = ",\n".join(values_list)
                await db.execute_raw(f"""
                    INSERT INTO filesystem_file_metadata
                    (id, index_name, file_path, file_hash, file_size, mime_type, chunk_count, last_indexed)
                    VALUES {values_sql}
                    ON CONFLICT (index_name, file_path) DO UPDATE SET
                        file_hash = EXCLUDED.file_hash,
                        file_size = EXCLUDED.file_size,
                        mime_type = EXCLUDED.mime_type,
                        chunk_count = EXCLUDED.chunk_count,
                        last_indexed = EXCLUDED.last_indexed
                    """)
                total_upserted += len(batch)

        return total_upserted

    @staticmethod
    def _refuse_lossy_embedding_fallback(
        config: FilesystemConnectionConfig,
        full_reindex: bool,
        documents: Sequence[Document],
    ) -> None:
        """Raise instead of running the truncating per-chunk fallback when fidelity matters.

        Full replacements, vision OCR output, and semantic table rows must not be
        stored truncated or as placeholder vectors. Non-vision incremental content
        without tables keeps the legacy fallback for compatibility.
        """
        if full_reindex:
            reason = "this is a full replacement index"
            at_risk = list(documents)
        elif config.ocr_mode == OcrMode.VISION:
            reason = "vision OCR output must not be truncated"
            at_risk = list(documents)
        else:
            at_risk = [document for document in documents if document.metadata.get("segment_type") == "table"]
            if not at_risk:
                return
            reason = "semantic table rows must not be truncated"

        sources = sorted({str(document.metadata.get("source", "unknown")) for document in at_risk})
        shown = ", ".join(sources[:5])
        if len(sources) > 5:
            shown += f" (+{len(sources) - 5} more)"
        raise RuntimeError(
            "Embedding context limit could not be met after re-chunking, and the lossy per-chunk "
            f"truncation fallback was refused because {reason}. Affected source(s): {shown}. "
            "The existing index was preserved. Reduce chunk_size, use an embedding model with a "
            "larger context window, then re-run the index."
        )

    async def _embed_chunks_with_fallback(
        self,
        embeddings,
        chunks: list[str],
    ) -> list[list[float]]:
        """
        Embed chunks using micro-batches, falling back to individual chunks.

        Called when progressive re-chunking retries are exhausted. Processes
        chunks in small sub-batches to isolate problematic chunks, then embeds
        those individually. As a last resort, truncates content.

        Args:
            embeddings: Embedding model instance
            chunks: List of text chunks to embed

        Returns:
            List of embedding vectors (one per chunk). Skipped chunks get
            a placeholder embedding from ".".
        """
        all_embeddings: list[list[float]] = []
        skipped = 0
        sub_batch_size = 10

        for j in range(0, len(chunks), sub_batch_size):
            sub = chunks[j : j + sub_batch_size]
            try:
                embs = await embeddings.aembed_documents(sub)
                all_embeddings.extend(embs)
                continue
            except Exception as e:
                if not is_context_length_error(e):
                    raise

            # Sub-batch failed - process chunks individually
            for chunk in sub:
                try:
                    emb = await embeddings.aembed_documents([chunk])
                    all_embeddings.extend(emb)
                except Exception as single_e:
                    if not is_context_length_error(single_e):
                        raise

                    from ragtime.core.tokenization import count_tokens

                    tokens = count_tokens(chunk)
                    logger.warning(f"Chunk exceeds embedding context limit at {tokens} tiktoken tokens, {len(chunk)} chars - truncating")

                    # Progressive character truncation
                    embedded = False
                    for pct in (0.75, 0.50, 0.25):
                        try:
                            emb = await embeddings.aembed_documents([chunk[: int(len(chunk) * pct)]])
                            all_embeddings.extend(emb)
                            embedded = True
                            break
                        except Exception as truncated_e:
                            if not is_context_length_error(truncated_e):
                                raise

                    if not embedded:
                        # Embed placeholder to maintain alignment
                        try:
                            emb = await embeddings.aembed_documents(["."])
                            all_embeddings.extend(emb)
                        except Exception:
                            dim = len(all_embeddings[0]) if all_embeddings else 768
                            all_embeddings.append([0.0] * dim)
                        skipped += 1

        if skipped > 0:
            logger.warning(f"Skipped {skipped} chunks that couldn't be embedded")

        return all_embeddings

    async def _collect_files_with_progress(
        self,
        job: FilesystemIndexJob,
        working_config: FilesystemConnectionConfig,
        effective_path: Path,
    ) -> list[Path]:
        logger.info(f"Collecting files from {effective_path}...")
        collection_progress: dict[str, Any] = {"files_found": 0, "current_dir": "Starting..."}

        def update_collection_progress(files_found: int, current_dir: str) -> None:
            collection_progress["files_found"] = files_found
            collection_progress["current_dir"] = current_dir

        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(
                self._collect_files,
                working_config,
                None,
                update_collection_progress,
                lambda: self._is_cancelled(job.id),
            )

            while not future.done():
                await asyncio.sleep(1)
                if self._is_cancelled(job.id):
                    job.cancel_requested = True
                    job.error_message = "Cancellation requested"
                    await self._update_job(job)
                job.files_scanned = collection_progress["files_found"]
                job.current_directory = (
                    collection_progress["current_dir"][:50] + "..." if len(collection_progress["current_dir"]) > 50 else collection_progress["current_dir"]
                )
                await self._update_job(job)

            return future.result()

    async def _embed_batch_with_retries(
        self,
        config: FilesystemConnectionConfig,
        embeddings: Any,
        all_documents: list[Document],
        safe_token_limit: int,
        *,
        builtin_faiss: bool,
        staging_active: bool,
    ) -> tuple[list[Document], list[list[float]] | None, bool, bool]:
        all_chunks = [document.page_content for document in all_documents]
        context_retry_factors = [0.70, 0.50, 0.35]
        context_retries = 0
        all_embeddings: list[list[float]] | None = None
        embedding_failed = False
        builtin_fallback = False

        while True:
            try:
                all_embeddings = await embed_documents_subbatched(
                    embeddings,
                    all_chunks,
                    logger_override=logger,
                )
                break
            except Exception as e:
                if builtin_faiss:
                    logger.warning("Built-in semantic indexing unavailable; publishing searchable text")
                    builtin_fallback = True
                    break
                if not is_context_length_error(e):
                    logger.error(f"Batch embedding failed: {e}")
                    embedding_failed = True
                    break

                from ragtime.core.tokenization import count_tokens

                modified = False
                while context_retries < len(context_retry_factors):
                    factor = context_retry_factors[context_retries]
                    context_retries += 1
                    aggressive_limit = int(safe_token_limit * factor)

                    rechunked = 0
                    new_documents: list[Document] = []
                    for document in all_documents:
                        tokens = count_tokens(document.page_content)
                        if tokens > aggressive_limit:
                            sub_documents, _ = rechunk_documents_batch(
                                [document],
                                aggressive_limit,
                                config.chunk_overlap,
                            )
                            new_documents.extend(sub_documents)
                            rechunked += 1
                        else:
                            new_documents.append(document)

                    if rechunked > 0:
                        logger.warning(
                            f"Context length error: re-chunked "
                            f"{rechunked} chunks at limit "
                            f"{aggressive_limit} tokens, retry "
                            f"{context_retries}/{len(context_retry_factors)}"
                        )
                        all_documents = new_documents
                        all_chunks = [document.page_content for document in all_documents]
                        modified = True
                        break

                if modified:
                    continue

                self._refuse_lossy_embedding_fallback(config, staging_active, all_documents)
                logger.warning("Context length retries exhausted, falling back to per-chunk embedding")
                all_embeddings = await self._embed_chunks_with_fallback(embeddings, all_chunks)
                break

        return all_documents, all_embeddings, embedding_failed, builtin_fallback

    async def _upsert_legacy_file_metadata(
        self,
        metadata_to_upsert: list[FilesystemFileMetadata],
        *,
        full_reindex: bool,
    ) -> None:
        try:
            await self._upsert_file_metadata_batch(metadata_to_upsert)
        except Exception as e:
            logger.warning(f"Batch metadata upsert failed: {e}")
            if full_reindex:
                raise
            for meta in metadata_to_upsert:
                try:
                    await self._upsert_file_metadata(meta)
                except Exception as inner_e:
                    logger.warning(f"Individual metadata upsert failed for {meta.file_path}: {inner_e}")
                    if full_reindex:
                        raise

    async def _stage_text_batch(
        self,
        job: FilesystemIndexJob,
        writer: Any,
        files_to_embed: list[tuple[str, list[str], str, Path]],
        *,
        index_name: str,
        use_vectors: bool,
        removed: set[str],
        staged_files: dict[str, FilesystemFileMetadata],
    ) -> None:
        for rel_path, chunks, current_hash, file_path in files_to_embed:
            records = await asyncio.to_thread(
                records_for_chunks,
                rel_path,
                chunks,
                metadata={"source_hash": current_hash},
                chunk_metadata=[dict(getattr(chunk, "metadata", {})) for chunk in chunks],
            )
            if records:
                await writer.stage(records)
                if use_vectors:
                    continue
                staged_files[rel_path] = FilesystemFileMetadata(
                    index_name=index_name,
                    file_path=rel_path,
                    file_hash=current_hash,
                    file_size=file_path.stat().st_size,
                    mime_type=mimetypes.guess_type(str(file_path))[0],
                    chunk_count=len(records),
                    last_indexed=utc_now(),
                )
            else:
                removed.add(rel_path)
            job.processed_files += 1
            job.processed_chunks += len(records)
            job.total_chunks += len(records)

    async def _publish_faiss_folder(
        self,
        job: FilesystemIndexJob,
        config: FilesystemConnectionConfig,
        backend: FaissBackend,
        *,
        faiss_stage: str,
        snapshot: Any,
        snapshot_lifetime: AsyncExitStack,
        embeddings: Any,
        identity: Any,
        folder_dimension: int | None,
        settings: Any,
        writer: Any,
        files: list[Path],
        base_path: Path,
        existing_metadata_by_path: dict[str, FilesystemFileMetadata],
        staged_files: dict[str, FilesystemFileMetadata],
        retained: set[str],
        removed: set[str],
        omitted_ocr: int,
        full_reindex: bool,
        db: Any = None,
        check_running: Callable[[Any], Any],
    ) -> tuple[bool, Any]:
        excluded_count = len(removed.intersection(path.relative_to(base_path).as_posix() for path in files))
        if len(staged_files) + len(retained) + omitted_ocr + excluded_count != job.total_files:
            raise RuntimeError("Some files could not be indexed. The existing FAISS folder index was preserved; retry the refresh.")
        unchanged = not full_reindex and not staged_files and retained == set(existing_metadata_by_path)
        replacement = None
        if not unchanged:
            if snapshot is not None:
                await backend.stage_retained_files(faiss_stage, snapshot, retained, empty=not staged_files and not retained)
                snapshot = None
                await snapshot_lifetime.aclose()
            for source in retained:
                staged_files[source] = existing_metadata_by_path[source].model_copy(update={"index_name": faiss_stage})
            if staged_files:
                for row in staged_files.values():
                    row.id = str(uuid.uuid4())
                await self._upsert_file_metadata_batch(list(staged_files.values()))
                await backend.finalize_index(faiss_stage)
            replacement = await backend.validate_folder_update(faiss_stage, embeddings, identity, staged_files, folder_dimension)
        if self._is_cancelled(job.id):
            job.status = FilesystemIndexStatus.CANCELLED
            job.error_message = "Cancelled by user"
            job.completed_at = utc_now()
            job.cancel_requested = True
            await self._update_job(job)
            return True, snapshot
        self._publishing.add(job.id)
        if not unchanged:
            if writer:

                async def publish_records(tx: Any) -> None:
                    await writer.publish(tx=tx)

                await backend.publish_staged_index(
                    faiss_stage,
                    config.index_name,
                    replacement=replacement,
                    files=staged_files,
                    before_promote=check_running,
                    before_commit=publish_records,
                )
            elif hasattr(settings, "search_mode"):
                await backend.publish_staged_index(faiss_stage, config.index_name, replacement=replacement, files=staged_files, before_promote=check_running)
            else:
                await backend.publish_staged_index(faiss_stage, config.index_name, replacement=replacement, files=staged_files)
        else:
            if writer and removed:
                tx_db = db if db is not None else await get_db()
                async with tx_db.tx() as tx:
                    await check_running(tx)
                    await writer.publish(tx=tx)
            if snapshot is not None:
                backend.activate_snapshot(config.index_name, snapshot)
        return False, snapshot

    async def _publish_native_folder(
        self,
        job: FilesystemIndexJob,
        config: FilesystemConnectionConfig,
        *,
        store: Any,
        active: Any,
        writer: Any,
        policy: Any,
        sidecar: bool,
        use_vectors: bool,
        adopt_search_settings: bool,
        replace_all: bool,
        staging_index_name: str | None,
        vector_store_type: VectorStoreType,
        removed: set[str],
        staged_files: dict[str, FilesystemFileMetadata],
        db: Any,
        check_running: Callable[[Any], Any],
    ) -> bool:
        if self._is_cancelled(job.id):
            job.status = FilesystemIndexStatus.CANCELLED
            job.completed_at = utc_now()
            await self._update_job(job)
            return True
        self._publishing.add(job.id)

        async def publish_inventory(tx: Any) -> None:
            if sidecar and not use_vectors:
                # Keep the prior FAISS generation and its proof together.
                # For external pgvector, drop only changed/removed vectors so unchanged rows survive.
                if vector_store_type == VectorStoreType.PGVECTOR:
                    await _drop_stale_pgvector_paths(tx, config.index_name, sorted(removed | set(staged_files)))
                return
            if staging_index_name:
                await promote_file_vectors(tx, config.index_name, staging_index_name, removed, rebuild=replace_all)
            elif adopt_search_settings and policy and not sidecar and vector_store_type == VectorStoreType.PGVECTOR:
                await tx.execute_raw("DELETE FROM filesystem_embeddings WHERE index_name = $1", config.index_name)
            if replace_all:
                await tx.filesystemfilemetadata.delete_many(where={"indexName": config.index_name})
            elif removed:
                await tx.filesystemfilemetadata.delete_many(where={"indexName": config.index_name, "filePath": {"in": sorted(removed)}})
            for row in staged_files.values():
                row.index_name = config.index_name
            await self._upsert_file_metadata_batch(list(staged_files.values()), tx=tx)

        if replace_all or job.processed_chunks or removed or not active or await pending_file_embeddings(store, active, writer.semantic_available):
            tx_db = db if db is not None else await get_db()
            async with tx_db.tx(timeout=timedelta(seconds=60)) as tx:
                await check_running(tx)
                await publish_inventory(tx)
                await writer.publish(tx=tx)
        if vector_store_type == VectorStoreType.FAISS and not use_vectors:
            if adopt_search_settings and policy and policy.mode == "text":
                await self.delete_index_files(config.index_name, vector_store_type=VectorStoreType.FAISS)
            else:
                # Under the folder reservation, retire only this hot sidecar.
                # Its immutable generation remains available for verified repair.
                get_faiss_backend()._loaded_indexes.pop(config.index_name, None)
        return False

    async def _process_index(
        self,
        job: FilesystemIndexJob,
        config: FilesystemConnectionConfig,
        full_reindex: bool,
        *,
        adopt_search_settings: bool = False,
        intent: JobIntent | None = None,
    ) -> None:
        """Process filesystem indexing job."""
        backend: VectorStoreBackend | None = None
        staging_index_name: str | None = None
        faiss_stage: str | None = None
        reservations = ExitStack()
        snapshot_lifetime = AsyncExitStack()
        publication = AsyncExitStack()
        db: Any = None
        store: SearchStore | None = None
        active: SearchGeneration | None = None
        identity: FolderIdentity | None = None
        writer = None
        policy = None
        source_mode: Literal["hybrid", "text"] | None = None
        removed: set[str] = set()
        inventory: dict[str, FilesystemFileMetadata] = {}
        native_hashes: dict[str, str] = {}
        sidecar = False
        preserve_vectors = False
        replace_all = full_reindex
        omitted_ocr = 0
        snapshot = None
        retained: set[str] = set()
        staged_files: dict[str, FilesystemFileMetadata] = {}
        target: OcrTarget | None = None
        tracking_dimension: int | None = None
        folder_dimension: int | None = None

        async def check_running(tx: Any) -> None:
            await _check_folder_owner(tx, config.index_name, job.tool_config_id, job.id)
            if intent is not None:
                await check_source(tx, intent)
            if self._is_cancelled(job.id):
                raise asyncio.CancelledError()

        try:
            context = None
            if intent is not None:
                context, config = await _verified_folder_job(job, intent)
                full_reindex = intent.full_reindex
                adopt_search_settings = intent.adopt_search_settings
            if config.vector_store_type == VectorStoreType.FAISS:
                reservations.enter_context(reserve_folder_names(config.index_name))
                if not context:
                    await _require_faiss_tool(job.tool_config_id, config.index_name)
            job.status = FilesystemIndexStatus.INDEXING
            job.started_at = utc_now()
            await self._update_job(job)

            # Get app settings for embeddings
            from ragtime.core.app_settings import get_app_settings

            app_settings = context.settings.model_dump() if context else await get_app_settings()

            from ragtime.indexer.repository import IndexerRepository

            repo = IndexerRepository()
            settings = context.settings if context else await repo.get_settings()

            vector_store_type = config.vector_store_type
            if hasattr(settings, "search_mode"):
                db = await get_db()
                async with db.tx() as tx:
                    await check_running(tx)
                store = SearchStore(db)
                scope = SearchScope("filesystem", job.tool_config_id)
                active = context.active if context else await store.active(scope)
                inventory = await folder_inventory(db, config.index_name)
                policy = await file_search_policy(settings, config, active, existing=bool(inventory or config.last_indexed_at), adopt=adopt_search_settings)
                if policy:
                    source_mode = _policy_mode(policy)
                    mode = policy.mode if adopt_search_settings or not active else settings.search_mode
                    preserve_vectors = bool(full_reindex and not adopt_search_settings and active and policy.mode == "hybrid" and mode == "text")
                    replace_all = full_reindex and not preserve_vectors
                    app_settings = app_settings | {"search_mode": mode}
                    writer = await publication.enter_async_context(await begin_index(store, scope, policy, rebuild=replace_all, search_mode=mode))
                    policy = writer.generation.policy
                    sidecar = needs_vector_backend(policy, True)
                    if active and sidecar and not replace_all:
                        native_hashes = await _native_source_hashes(db, active)
                    if policy.provider == "builtin":
                        app_settings = app_settings | {"embedding_provider": policy.provider, "embedding_model": policy.model}

            use_vectors = writer is None or needs_vector_backend(writer.generation.policy, writer.semantic_available)
            tracking_needs_update = False
            embeddings = None
            current_config_hash = ""
            if use_vectors:
                current_config_hash = embedding_config_hash(app_settings)
                if not policy or policy.provider != "builtin":
                    if (
                        hasattr(settings, "search_mode") or vector_store_type == VectorStoreType.FAISS
                    ) and settings.get_embedding_config_hash() != current_config_hash:
                        raise RuntimeError("Embedding settings changed while starting the folder job. Retry the refresh.")
                tracking_needs_update = not policy and (settings.embedding_dimension is None or settings.embedding_config_hash is None or full_reindex)
                try:
                    embeddings = await self._get_embeddings(app_settings)
                except Exception:
                    if not policy or policy.provider != "builtin":
                        raise
                    use_vectors = False
                    logger.warning("Built-in semantic indexing unavailable; publishing searchable text")
                if use_vectors:
                    backend = get_backend(vector_store_type)
            chunking_use_tokens = bool(app_settings.get("chunking_use_tokens", True))

            # Get embedding model context limit for chunk validation
            # (same as document indexer to ensure oversized chunks are truncated)
            from ragtime.core.embedding_models import get_embedding_model_context_limit
            from ragtime.core.tokenization import count_tokens

            embedding_context_limit = 512
            if use_vectors and app_settings.get("embedding_provider") != "builtin":
                embedding_context_limit = await get_embedding_model_context_limit(
                    model_name=app_settings.get("embedding_model", "nomic-embed-text"),
                    provider=app_settings.get("embedding_provider", "ollama"),
                    ollama_base_url=app_settings.get("ollama_base_url", "http://localhost:11434"),
                    llama_cpp_base_url=app_settings.get("llama_cpp_base_url", "http://host.docker.internal:8081"),
                    lmstudio_base_url=app_settings.get("lmstudio_base_url", "http://host.docker.internal:1234"),
                )
            logger.debug(f"Embedding model context limit: {embedding_context_limit} tokens")

            if isinstance(backend, FaissBackend):
                identity = FolderIdentity.for_model(job.tool_config_id, current_config_hash, embeddings)
                faiss_stage = backend.begin_folder_update(config.index_name)
                staging_index_name = faiss_stage
            elif backend and (full_reindex or writer):
                staging_index_name = f"{FILESYSTEM_STAGING_PREFIX}{job.id}"

            # Mount filesystem if needed (SMB/NFS) and process files
            async with self._mount_filesystem(config, job.tool_config_id) as effective_path:
                # Freeze the non-secret target once for the whole job. Request-time
                # credential lookup remains in the OCR transport.
                if config.ocr_mode == OcrMode.VISION:
                    target = resolve_ocr_target(app_settings, config)
                    if target is None:
                        raise VisionOcrError("Vision OCR target is not configured")
                resolved_ocr_provider = target.provider if target else None
                resolved_ocr_vision_model = target.model if target else None

                # Log OCR mode being used
                if config.ocr_mode == OcrMode.VISION and resolved_ocr_vision_model:
                    logger.info(f"Using Vision OCR with {resolved_ocr_provider}/{resolved_ocr_vision_model}")
                elif config.ocr_mode == OcrMode.TESSERACT:
                    logger.info("Using Tesseract OCR")
                else:
                    logger.debug(f"OCR mode: {config.ocr_mode}")

                # Create a working config with the effective path for local access
                working_config = FilesystemConnectionConfig(
                    search_mode=source_mode,
                    mount_type=config.mount_type,
                    base_path=str(effective_path),  # Use mounted path
                    index_name=config.index_name,
                    file_patterns=config.file_patterns,
                    exclude_patterns=config.exclude_patterns,
                    recursive=config.recursive,
                    chunk_size=config.chunk_size,
                    chunk_overlap=config.chunk_overlap,
                    max_file_size_mb=config.max_file_size_mb,
                    max_total_files=config.max_total_files,
                    vector_store_type=config.vector_store_type,
                    ocr_mode=config.ocr_mode,
                    ocr_provider=OcrProvider(resolved_ocr_provider) if resolved_ocr_provider else None,
                    ocr_vision_model=resolved_ocr_vision_model,
                )
                target_fingerprint = ""
                if target:
                    target_fingerprint = json.dumps(
                        {"target": target.to_snapshot(), "pipeline": ocr_pipeline_fingerprint()},
                        sort_keys=True,
                    )

                files = await self._collect_files_with_progress(job, working_config, effective_path)

                # Stop if cancellation was requested during collection
                if self._is_cancelled(job.id):
                    logger.info(f"Job {job.id} cancelled during collection")
                    job.status = FilesystemIndexStatus.CANCELLED
                    job.error_message = "Cancelled by user"
                    job.completed_at = utc_now()
                    job.cancel_requested = True
                    await self._update_job(job)
                    return

                job.total_files = len(files)
                await self._update_job(job)

                # Yield after file collection with real delay for HTTP handling
                await asyncio.sleep(0.05)

                if not files and (full_reindex or (not faiss_stage and not inventory and not native_hashes)):
                    if full_reindex:
                        raise RuntimeError("Replacement index has no matching files; existing index was preserved")
                    job.status = FilesystemIndexStatus.COMPLETED
                    job.completed_at = utc_now()
                    job.error_message = "No files matched the configured patterns"
                    await self._update_job(job)
                    return

                logger.info(f"Found {len(files)} files to process")

                base_path = effective_path
                existing_metadata_by_path: Dict[str, FilesystemFileMetadata] = {}
                if not replace_all:
                    if writer:
                        existing_metadata_by_path = inventory
                        removed = set(inventory).union(native_hashes).difference(path.relative_to(base_path).as_posix() for path in files)
                    if isinstance(backend, FaissBackend):
                        if not writer:
                            existing_metadata_by_path = await folder_inventory(await get_db(), config.index_name)
                        assert identity is not None
                        snapshot = await backend.folder_snapshot(config.index_name, embeddings, identity, existing_metadata_by_path, None, snapshot_lifetime)
                        if snapshot is not None:
                            folder_dimension = snapshot.store.index.d
                        if snapshot is None and config.last_indexed_at is not None and (not writer or inventory):
                            raise RuntimeError("Previous FAISS folder index is missing. Restore it and its metadata or run an explicit full re-index.")
                        if snapshot is None and not files and not removed:
                            job.status = FilesystemIndexStatus.COMPLETED
                            job.completed_at = utc_now()
                            job.error_message = "No files matched the configured patterns"
                            await self._update_job(job)
                            return
                    elif not writer:
                        existing_metadata_by_path = await self._get_file_metadata_batch(
                            config.index_name, [str(file_path.relative_to(base_path)) for file_path in files]
                        )

                if intent:
                    await _verified_folder_job(job, intent)

                # Process files in parallel batches (like document indexer)
                # Concurrency limit: scale with hardware but leave headroom for
                # the chunking process pool and embedding work
                cpu_count = os.cpu_count() or 8
                max_concurrent = min(cpu_count // 2 or 4, 16)
                file_semaphore = asyncio.Semaphore(max_concurrent)
                batch_size = max_concurrent * 2  # 2x concurrency for good pipeline

                logger.info(f"Processing {len(files)} files with {max_concurrent} concurrent workers")

                # Track OCR files for progress (OCR_EXTENSIONS imported at module level)
                ocr_file_count = 0
                ocr_files_processed = 0
                if config.ocr_mode != OcrMode.DISABLED:
                    ocr_file_count = sum(1 for f in files if f.suffix.lower() in OCR_EXTENSIONS)
                    if ocr_file_count > 0:
                        logger.info(f"Found {ocr_file_count} image files for OCR processing")

                # Track files loaded during parallel processing (for progress updates)
                files_loaded_in_batch = 0
                files_loaded_lock = asyncio.Lock()

                async def process_single_file(
                    file_path: Path,
                ) -> tuple[str, list[str], str | None, str | None]:
                    """Process a single file: hash, check, load, chunk.

                    Returns: (rel_path, chunks, current_hash, error)
                    """
                    nonlocal ocr_files_processed, files_loaded_in_batch
                    async with file_semaphore:
                        rel_path = str(file_path.relative_to(base_path))
                        try:
                            is_vision_image = bool(target and file_path.suffix.lower() in OCR_EXTENSIONS)
                            existing_meta = existing_metadata_by_path.get(rel_path)
                            if existing_meta and not full_reindex and not faiss_stage and not writer:
                                stat_result = await asyncio.to_thread(file_path.stat)
                                last_indexed = existing_meta.last_indexed
                                if last_indexed.tzinfo is None:
                                    last_indexed = last_indexed.replace(tzinfo=timezone.utc)
                                modified_at = datetime.fromtimestamp(
                                    stat_result.st_mtime,
                                    tz=timezone.utc,
                                )
                                if not is_vision_image and stat_result.st_size == existing_meta.file_size and modified_at <= last_indexed:
                                    return (
                                        rel_path,
                                        [],
                                        existing_meta.file_hash,
                                        "unchanged",
                                    )

                            # Check if file changed (incremental indexing)
                            current_hash = await asyncio.to_thread(compute_file_hash, file_path)
                            if is_vision_image:
                                current_hash = hashlib.sha256(f"{current_hash}:{target_fingerprint}".encode()).hexdigest()

                            unchanged = existing_meta and existing_meta.file_hash == current_hash
                            if sidecar:
                                unchanged = native_hashes.get(rel_path) == current_hash and (not use_vectors or bool(unchanged))
                            if not replace_all and unchanged:
                                # File unchanged, skip
                                return (rel_path, [], current_hash, "unchanged")

                            # Update progress for OCR files
                            suffix = file_path.suffix.lower()
                            is_ocr_file = suffix in OCR_EXTENSIONS and working_config.ocr_mode != OcrMode.DISABLED
                            if is_ocr_file and ocr_file_count > 0:
                                ocr_files_processed += 1
                                # Update job status to show OCR progress
                                job.current_directory = f"Vision OCR: {ocr_files_processed}/{ocr_file_count} images"
                                await self._update_job(job)

                            # Load and chunk the file
                            chunks = await self._load_and_chunk_file(
                                file_path,
                                working_config,
                                chunking_use_tokens,
                                source_path=rel_path,
                                ocr_target=target,
                            )
                            if faiss_stage and not writer and not chunks:
                                raise RuntimeError(f"No usable chunks for {rel_path}")

                            # Track progress - increment counter after loading each file
                            async with files_loaded_lock:
                                files_loaded_in_batch += 1
                                # Update job periodically (every 5 files)
                                if files_loaded_in_batch % 5 == 0:
                                    await self._update_job(job)

                            return (rel_path, chunks, current_hash, None)
                        except (OcrTargetError, VisionOcrError, OSError):
                            raise
                        except Exception as e:
                            return (rel_path, [], None, str(e) or type(e).__name__)

                # Process files in batches
                for batch_start in range(0, len(files), batch_size):
                    # Check for cancellation at batch boundaries
                    if self._is_cancelled(job.id):
                        logger.info(f"Job {job.id} cancelled by user")
                        job.status = FilesystemIndexStatus.CANCELLED
                        job.error_message = "Cancelled by user"
                        job.completed_at = utc_now()
                        job.cancel_requested = True
                        await self._update_job(job)
                        return

                    batch_end = min(batch_start + batch_size, len(files))
                    batch_files = files[batch_start:batch_end]

                    # Reset batch progress counter
                    files_loaded_in_batch = 0

                    # Initial progress update for this batch
                    job.current_directory = "Loading files"
                    await self._update_job(job)

                    # Process batch in parallel
                    tasks = [process_single_file(fp) for fp in batch_files]
                    results = await asyncio.gather(*tasks, return_exceptions=True)

                    if self._is_cancelled(job.id):
                        job.status = FilesystemIndexStatus.CANCELLED
                        job.error_message = "Cancelled by user"
                        job.completed_at = utc_now()
                        job.cancel_requested = True
                        await self._update_job(job)
                        return

                    # Update progress after file loading phase completes for this batch
                    job.current_directory = f"Indexing batch {batch_start // batch_size + 1}"
                    await self._update_job(job)

                    # Collect chunks for batch embedding
                    files_to_embed: list[tuple[str, list[str], str, Path]] = []
                    omitted_sources: list[str] = []

                    def record_failed_file(rel_path: str) -> None:
                        """Report a file that is retried next run; a normal run keeps its previous content."""
                        job.warnings.record(warning_source(rel_path), "processing_failed")
                        job.processed_files += 1

                    for i, result in enumerate(results):
                        file_path = batch_files[i]
                        if isinstance(result, BaseException):
                            if isinstance(result, asyncio.CancelledError):
                                raise result
                            if isinstance(result, VisionOcrPageError):
                                rel_path = file_path.relative_to(effective_path).as_posix()
                                warning = IndexingWarning.model_validate({"source": warning_source(rel_path), "category": result.category})
                                job.warnings.record(warning.source, warning.category)
                                omitted_sources.append(rel_path)
                                job.processed_files += 1
                                continue
                            if isinstance(result, (OcrTargetError, VisionOcrError)):
                                raise result
                            if faiss_stage:
                                raise RuntimeError("FAISS source read failed; the existing folder index was preserved.") from result
                            if full_reindex or writer:
                                raise RuntimeError(f"Failed to process {file_path}: {result}") from result
                            logger.warning(f"Error processing {file_path}: {result}")
                            record_failed_file(file_path.relative_to(effective_path).as_posix())
                            continue

                        rel_path, chunks, current_hash, error = result

                        if faiss_stage and (current_hash is None or (error != "unchanged" and (error is not None or (not chunks and not writer)))):
                            raise RuntimeError("FAISS file loading or chunking failed; the existing folder index was preserved.")

                        if error == "unchanged":
                            if faiss_stage:
                                retained.add(rel_path)
                            job.skipped_files += 1
                            continue

                        if error:
                            if writer:
                                raise RuntimeError(f"Could not process {rel_path}; existing index was preserved")
                            logger.warning(f"Error processing {rel_path}: {error}")
                            record_failed_file(rel_path)
                            continue

                        if not chunks or any(is_excluded_content(chunk) for chunk in chunks):
                            if writer:
                                removed.add(rel_path)
                            job.processed_files += 1
                            continue

                        # current_hash is guaranteed to be set when no error
                        assert current_hash is not None
                        files_to_embed.append((rel_path, chunks, current_hash, file_path))

                    if writer and not replace_all:
                        retained.update(path for path in omitted_sources if path in inventory)
                        omitted_ocr += sum(path not in inventory for path in omitted_sources)
                    elif not faiss_stage and not writer:
                        await self._invalidate_ocr_source_metadata(config.index_name, omitted_sources)
                    elif full_reindex:
                        omitted_ocr += len(omitted_sources)
                    elif omitted_sources:
                        raise RuntimeError("FAISS OCR processing failed; the existing folder index was preserved.")
                    # Update after categorizing results
                    await self._update_job(job)

                    # Batch embed all chunks from this batch
                    builtin_faiss = bool(policy and policy.provider == "builtin" and faiss_stage)
                    if writer and (not use_vectors or builtin_faiss):
                        await self._stage_text_batch(
                            job,
                            writer,
                            files_to_embed,
                            index_name=config.index_name,
                            use_vectors=use_vectors,
                            removed=removed,
                            staged_files=staged_files,
                        )
                    if use_vectors and files_to_embed:
                        assert backend is not None
                        # Get safety margin based on embedding provider
                        provider = app_settings.get("embedding_provider", "ollama")
                        safety_margin = get_embedding_safety_margin(provider)

                        # Calculate safe token limit (e.g., 2048 * 0.70 = 1433 for Ollama)
                        # Any chunk exceeding this TIKTOKEN count may exceed BERT limit
                        safe_token_limit = int(embedding_context_limit * safety_margin)

                        # Re-chunk Documents per file so each replacement chunk retains
                        # its source and OCR metadata. Flattening text here loses that
                        # association when one source expands to several chunks.
                        documents_to_embed = [
                            Document(
                                page_content=str(chunk),
                                metadata={**dict(getattr(chunk, "metadata", {})), "source": rel_path},
                            )
                            for rel_path, chunks, _, _ in files_to_embed
                            for chunk in chunks
                        ]
                        if builtin_faiss:
                            all_documents, rechunked_count = documents_to_embed, 0
                        else:
                            all_documents, rechunked_count = await asyncio.to_thread(
                                rechunk_documents_batch,
                                documents_to_embed,
                                safe_token_limit,
                                config.chunk_overlap,
                            )

                        if rechunked_count > 0:
                            logger.info(f"Re-chunked {rechunked_count} oversized chunks (safe_limit: {safe_token_limit}, safety_margin: {safety_margin:.0%})")

                        all_documents, all_embeddings, embedding_failed, builtin_fallback = await self._embed_batch_with_retries(
                            config,
                            embeddings,
                            all_documents,
                            safe_token_limit,
                            builtin_faiss=builtin_faiss,
                            staging_active=staging_index_name is not None,
                        )
                        if builtin_fallback:
                            use_vectors = False

                        if embedding_failed or all_embeddings is None:
                            if not use_vectors:
                                job.processed_files += len(files_to_embed)
                                job.processed_chunks += len(all_documents)
                                job.total_chunks += len(all_documents)
                                continue
                            if faiss_stage:
                                raise RuntimeError("FAISS embedding failed; the existing folder index was preserved.")
                            if full_reindex or writer:
                                raise RuntimeError("Embedding failed while preparing replacement index")
                            for rel_path, _, _, _ in files_to_embed:
                                record_failed_file(rel_path)
                            await self._update_job(job)
                            continue

                        # Validate embedding dimension (first in batch)
                        if all_embeddings and faiss_stage:
                            if folder_dimension is not None and len(all_embeddings[0]) != folder_dimension:
                                raise RuntimeError("FAISS embedding dimension changed. Run an explicit full re-index.")
                            folder_dimension = len(all_embeddings[0])
                        elif all_embeddings and tracking_needs_update:
                            current_dim = len(all_embeddings[0])
                            if settings.embedding_dimension is not None and settings.embedding_dimension != current_dim:
                                if not full_reindex:
                                    job.status = FilesystemIndexStatus.FAILED
                                    job.error_message = "Embedding dimension changed. A full re-index is required."
                                    job.completed_at = utc_now()
                                    await self._update_job(job)
                                    return
                                tracking_dimension = current_dim

                        # Collect metadata for batch upsert
                        metadata_to_upsert: List[FilesystemFileMetadata] = []

                        # Distribute embeddings using post-rechunk counts and metadata.
                        if len(all_embeddings) != len(all_documents):
                            raise RuntimeError("Embedding count does not match re-chunked documents")
                        if policy and any(len(vector) != policy.dimension for vector in all_embeddings):
                            raise RuntimeError("Embedding dimension does not match the index policy")
                        documents_by_source: dict[str, list[tuple[Document, list[float]]]] = defaultdict(list)
                        for document, embedding in zip(all_documents, all_embeddings, strict=True):
                            source = str(document.metadata.get("source", ""))
                            documents_by_source[source].append((document, embedding))
                        for rel_path, _chunks, current_hash, file_path in files_to_embed:
                            file_records = documents_by_source.pop(rel_path, [])
                            file_chunks = [_FilesystemChunk(document.page_content, dict(document.metadata)) for document, _embedding in file_records]
                            file_embeddings = [embedding for _document, embedding in file_records]
                            chunk_count = len(file_chunks)
                            if not chunk_count:
                                if full_reindex:
                                    raise RuntimeError(f"No chunks produced for {rel_path} while preparing replacement index")
                                record_failed_file(rel_path)
                                continue

                            try:
                                storage_index_name = staging_index_name or config.index_name
                                if writer and not builtin_faiss:
                                    records = await asyncio.to_thread(
                                        records_for_chunks,
                                        rel_path,
                                        file_chunks,
                                        metadata={"source_hash": current_hash},
                                        chunk_metadata=[dict(chunk.metadata) for chunk in file_chunks],
                                    )
                                    if len(records) != chunk_count:
                                        raise RuntimeError("Search records do not match the staged vectors")
                                    await writer.stage(records)
                                inserted = await backend.replace_file_embeddings(
                                    storage_index_name,
                                    rel_path,
                                    list(file_chunks),
                                    file_embeddings,
                                    {"source": rel_path},
                                    [dict(chunk.metadata) for chunk in file_chunks],
                                )
                                if writer and inserted != chunk_count:
                                    raise RuntimeError("Incomplete vector batch")

                                # Delay tracking updates until the replacement has been
                                # promoted, preserving previous tracking on failure.
                                if inserted > 0 and tracking_needs_update:
                                    tracking_dimension = len(file_embeddings[0])

                                # Collect file metadata for batch upsert
                                file_stat = file_path.stat()
                                metadata_to_upsert.append(
                                    FilesystemFileMetadata(
                                        index_name=storage_index_name,
                                        file_path=rel_path,
                                        file_hash=current_hash,
                                        file_size=file_stat.st_size,
                                        mime_type=mimetypes.guess_type(str(file_path))[0],
                                        chunk_count=chunk_count,
                                        last_indexed=utc_now(),
                                    )
                                )

                                job.processed_files += 1
                                job.processed_chunks += chunk_count
                                job.total_chunks += chunk_count

                            except Exception as e:
                                logger.warning(f"Error inserting embeddings for {rel_path}: {e}")
                                if full_reindex or writer:
                                    raise
                                record_failed_file(rel_path)

                        if documents_by_source:
                            unexpected_sources = ", ".join(sorted(documents_by_source))
                            raise RuntimeError(f"Re-chunked documents have unknown sources: {unexpected_sources}")

                        # FAISS publishes one complete inventory, including retained files.
                        if faiss_stage or writer:
                            if len(metadata_to_upsert) != len(files_to_embed):
                                raise RuntimeError("FAISS vector staging failed; the existing folder index was preserved.")
                            staged_files.update((meta.file_path, meta) for meta in metadata_to_upsert)
                        elif metadata_to_upsert:
                            await self._upsert_legacy_file_metadata(metadata_to_upsert, full_reindex=full_reindex)

                    # Update job progress after each batch
                    await self._update_job(job)

                    if job.processed_files > 0 and job.processed_files % 50 == 0:
                        logger.info(f"Processed {job.processed_files}/{job.total_files} files, skipped {job.skipped_files} unchanged")

            if intent:
                await _verified_folder_job(job, intent)
            # Finalize the vector store (FAISS saves to disk here, pgvector is no-op)
            storage_index_name = staging_index_name or config.index_name
            if job.warnings.count and job.total_chunks == 0 and job.skipped_files == 0:
                raise RuntimeError("No usable source records were produced; existing index was preserved")
            if full_reindex and job.total_chunks == 0 and not (preserve_vectors and job.skipped_files > 0):
                raise RuntimeError("Replacement index produced no records; existing index was preserved")
            if writer and removed:
                await writer.remove(sorted(removed))
            if use_vectors and faiss_stage and isinstance(backend, FaissBackend):
                cancelled, snapshot = await self._publish_faiss_folder(
                    job,
                    config,
                    backend,
                    faiss_stage=faiss_stage,
                    snapshot=snapshot,
                    snapshot_lifetime=snapshot_lifetime,
                    embeddings=embeddings,
                    identity=identity,
                    folder_dimension=folder_dimension,
                    settings=settings,
                    writer=writer,
                    files=files,
                    base_path=base_path,
                    existing_metadata_by_path=existing_metadata_by_path,
                    staged_files=staged_files,
                    retained=retained,
                    removed=removed,
                    omitted_ocr=omitted_ocr,
                    full_reindex=full_reindex,
                    db=db,
                    check_running=check_running,
                )
                if cancelled:
                    return
                staging_index_name = None
            elif writer:
                cancelled = await self._publish_native_folder(
                    job,
                    config,
                    store=store,
                    active=active,
                    writer=writer,
                    policy=policy,
                    sidecar=sidecar,
                    use_vectors=use_vectors,
                    adopt_search_settings=adopt_search_settings,
                    replace_all=replace_all,
                    staging_index_name=staging_index_name,
                    vector_store_type=vector_store_type,
                    removed=removed,
                    staged_files=staged_files,
                    db=db,
                    check_running=check_running,
                )
                if cancelled:
                    return
                if use_vectors:
                    staging_index_name = None
            elif backend:
                await backend.finalize_index(storage_index_name)
            if use_vectors and staging_index_name and backend:
                if intent is not None and not isinstance(backend, FaissBackend):
                    async with (await get_db()).tx(timeout=timedelta(seconds=60)) as tx:
                        await check_running(tx)
                        await _promote_legacy_pgvector(tx, config.index_name, staging_index_name)
                else:
                    await backend.publish_staged_index(staging_index_name, config.index_name)
                staging_index_name = None

            if tracking_needs_update and tracking_dimension is not None:
                await repo.update_embedding_tracking(
                    dimension=tracking_dimension,
                    config_hash=current_config_hash,
                )

            # Update tool config with last indexed timestamp (after the for loop, inside async with)
            if policy:
                await self._update_tool_config_last_indexed(job.tool_config_id, search_mode=policy.mode)
            else:
                await self._update_tool_config_last_indexed(job.tool_config_id)

            job.status = FilesystemIndexStatus.COMPLETED
            job.completed_at = utc_now()
            logger.info(
                f"Indexing completed: {job.processed_files} processed, "
                f"{job.skipped_files} skipped, {job.total_chunks} chunks "
                f"(backend: {vector_store_type.value})"
            )

        except asyncio.CancelledError:
            # Task was cancelled during shutdown - don't try to update DB
            logger.info(f"Filesystem indexing task {job.id} cancelled")
            raise
        except Exception as e:
            logger.exception(f"Filesystem indexing failed: {e}")
            job.status = FilesystemIndexStatus.FAILED
            job.error_message = str(e)
            job.completed_at = utc_now()

            # Only try to update DB if not shutting down
            if not self._shutdown:
                try:
                    await self._update_job(job)
                except RuntimeError as db_error:
                    if "Database is not connected" in str(db_error):
                        logger.warning(f"Cannot update job {job.id} - DB disconnected during shutdown")
                    else:
                        raise
        else:
            # User cancellation returns from the processing loop after writing
            # its terminal status; it must not run successful-completion work.
            if job.status != FilesystemIndexStatus.COMPLETED:
                return

            await self._update_job(job)

            # Post-completion actions for FAISS indexes
            if vector_store_type == VectorStoreType.FAISS:
                try:
                    # Publication already installed the validated store.
                    tool_config = await repository.get_tool_config(job.tool_config_id)
                    if tool_config and not tool_config.enabled:
                        logger.info(f"Re-enabling filesystem tool {job.tool_config_id} after successful indexing")
                        await repository.update_tool_config(job.tool_config_id, {"enabled": True})

                except Exception as e:
                    logger.error(f"Failed to post-process FAISS index after completion: {e}")

        finally:
            try:
                await publication.aclose()
                await snapshot_lifetime.aclose()
                if staging_index_name and backend:
                    await backend.discard_staged_index(staging_index_name)
            except Exception as cleanup_error:
                logger.warning("Failed to discard staged filesystem index: %s", cleanup_error)
            finally:
                if faiss_stage and isinstance(backend, FaissBackend):
                    backend.end_folder_update(faiss_stage)
                self._publishing.discard(job.id)
                reservations.close()
                self._active_jobs.pop(job.id, None)
                self._cancellation_flags.pop(job.id, None)
                self._running_tasks.pop(job.id, None)

    async def _update_tool_config_last_indexed(self, tool_config_id: str, *, search_mode: str | None = None) -> None:
        """Update the tool config with last indexed timestamp."""
        try:
            # Use repository to get decrypted config and properly re-encrypt on update
            tool_config = await repository.get_tool_config(tool_config_id)
            if tool_config and tool_config.connection_config:
                connection_config = dict(tool_config.connection_config)
                connection_config["last_indexed_at"] = utc_now().isoformat()
                if search_mode:
                    connection_config["search_mode"] = search_mode
                    connection_config.pop("adopt_search_settings", None)
                await repository.update_tool_config(tool_config_id, {"connection_config": connection_config})
        except VisionOcrError:
            raise
        except Exception as e:
            logger.warning(f"Failed to update last_indexed_at: {e}")

    async def _get_embeddings(self, app_settings: dict):
        """Get the configured embedding model based on app settings."""
        return await get_embeddings_model(
            app_settings,
            logger_override=logger,
        )

    async def _load_and_chunk_file(
        self,
        file_path: Path,
        config: FilesystemConnectionConfig,
        use_token_chunking: bool = True,
        source_path: str | None = None,
        ocr_target: OcrTarget | None = None,
    ) -> List[str]:
        """Load a file and split it into chunks.

        Images with vision OCR use semantic chunking, which keeps the
        classification with the description. Everything else uses the same
        chunking, including its plain-text fallback, as upload and Git indexes.
        Raises when the file cannot be processed; an empty list means it has no text.

        When use_token_chunking=True, chunk sizes are measured in tokens (tiktoken)
        rather than characters, ensuring chunks don't exceed embedding model limits.

        Text extraction (PDF, DOCX, images with OCR, etc.) is handled by
        document_parser via _read_file_content() before chunking.
        """
        metadata = {"source": source_path or str(file_path)}
        suffix = file_path.suffix.lower()

        # For images with vision OCR: use semantic chunking to keep
        # classification metadata together with description
        if suffix in OCR_EXTENSIONS and config.ocr_mode in {
            OcrMode.VISION,
        }:
            docs = await self._load_image_with_semantic_chunks(file_path, config, metadata, use_token_chunking, ocr_target)
            return [_FilesystemChunk(doc.page_content, dict(doc.metadata)) for doc in docs]

        # Read file content (handles PDF, DOCX, images with OCR, etc.)
        content = await self._read_file_content_async(
            file_path,
            ocr_mode=(
                config.ocr_mode.value
                if suffix in OCR_EXTENSIONS and hasattr(config.ocr_mode, "value")
                else str(config.ocr_mode)
                if suffix in OCR_EXTENSIONS
                else OcrMode.DISABLED.value
            ),
            ocr_provider=(config.ocr_provider.value if config.ocr_provider else None),
            ocr_vision_model=config.ocr_vision_model,
            ocr_target=ocr_target,
        )
        if not content:
            return []

        if config.search_mode and source_path:
            extracted = await asyncio.to_thread(extract_chunks, source_path, content, chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
            return [_FilesystemChunk(chunk.content, metadata | chunk.metadata) for chunk in extracted]

        chunks, _splitter_counts = await asyncio.to_thread(
            _chunk_document_batch_sync,
            [(content, metadata)],
            config.chunk_size,
            config.chunk_overlap,
            use_token_chunking,
        )
        return [_FilesystemChunk(text, dict(chunk_metadata)) for text, chunk_metadata in chunks]

    async def _load_image_with_semantic_chunks(
        self,
        file_path: Path,
        config: FilesystemConnectionConfig,
        metadata: dict,
        use_token_chunking: bool,
        ocr_target: OcrTarget | None = None,
    ) -> List:
        """
        Load an image and chunk using semantic boundaries from vision OCR.

        Uses structured OCR output to keep related content together:
        - OCR text stays together (or is chunked if very large)
        - Classification metadata (description + tags) always stays together

        Args:
            file_path: Path to image file
            config: Filesystem indexer config
            metadata: Base metadata for chunks

        Returns:
            List of Document objects, or empty list if extraction fails
        """
        target = ocr_target
        if target is None:
            app_settings = await get_app_settings()
            target = resolve_ocr_target(app_settings, config)
        if target is None:
            raise VisionOcrError(f"Vision OCR target is not configured for {file_path}")
        metadata = metadata | {
            "ocr_provider": target.provider,
            "ocr_model": target.model,
            "ocr_ingestion_version": OCR_PIPELINE_VERSION,
            "ocr_pipeline_fingerprint": ocr_pipeline_fingerprint(),
        }

        # Get structured OCR result (semaphore is applied at vision_models level)
        result = await extract_image_structured_async(
            file_path,
            ocr_provider=target.provider,
            ocr_vision_model=target.model,
            vision_base_url=target.base_url,
            vision_api_key=None,
        )

        if not result:
            raise VisionOcrError(f"Structured vision OCR failed for {file_path}")

        # Handle raw text fallback (when structured parsing failed)
        if result.raw_text and not result.extracted_text:
            from ragtime.indexer.chunking import _chunk_with_recursive

            docs = await asyncio.to_thread(
                _chunk_with_recursive,
                result.raw_text,
                config.chunk_size,
                config.chunk_overlap,
                metadata,
                use_token_chunking,
            )
            return docs

        # Get semantic segments and chunk them
        segments = result.get_semantic_segments()
        if not segments:
            logger.debug(f"No semantic segments extracted from {file_path}")
            return []

        docs = chunk_semantic_segments(
            segments,
            config.chunk_size,
            config.chunk_overlap,
            metadata,
            use_tokens=use_token_chunking,
        )

        logger.debug(f"Semantic chunking for {file_path.name}: {len(segments)} segments -> {len(docs)} chunks")
        return docs

    async def _read_file_content_async(
        self,
        file_path: Path,
        ocr_mode: str = "disabled",
        ocr_provider: Optional[str] = None,
        ocr_vision_model: Optional[str] = None,
        ocr_target: OcrTarget | None = None,
    ) -> str:
        """Read file content using the unified document parser (handles OCR, docs, text).

        Uses async extraction to support vision OCR providers.
        """
        vision_base_url = None
        vision_api_key = None
        effective_provider = ocr_provider
        if ocr_mode == "vision":
            target = ocr_target
            if target is None:
                app_settings = await get_app_settings()
                target_config = {
                    key: value
                    for key, value in {
                        "ocr_mode": ocr_mode,
                        "ocr_provider": effective_provider,
                        "ocr_vision_model": ocr_vision_model,
                    }.items()
                    if value is not None
                }
                target = resolve_ocr_target(app_settings, target_config)
            if target is None:
                raise VisionOcrError(f"Vision OCR target is not configured for {file_path}")
            effective_provider = target.provider
            ocr_vision_model = target.model
            vision_base_url = target.base_url

        # Read here because the parser turns a read error into empty text.
        content = await asyncio.to_thread(file_path.read_bytes)
        if is_unrecognized_binary(content, file_path.suffix.lower()):
            logger.debug(f"Skipping binary file {file_path.name} (looks like non-text content)")
            return ""

        # Semaphore is applied at vision_models level for Ollama requests
        text = await extract_text_from_file_async(
            file_path,
            content=content,
            ocr_mode=ocr_mode,  # type: ignore
            ocr_provider=effective_provider,
            ocr_vision_model=ocr_vision_model,
            vision_base_url=vision_base_url,
            vision_api_key=vision_api_key,
        )

        if text:
            return text

        logger.debug(f"No content extracted from {file_path}")
        return ""

    # =========================================================================
    # FILESYSTEM ANALYSIS
    # =========================================================================

    async def start_analysis(
        self,
        tool_config_id: str,
        config: FilesystemConnectionConfig,
    ) -> FilesystemAnalysisJob:
        """
        Start a filesystem analysis job.

        Runs in background and provides progress updates.
        """
        self._prune_analysis_state()

        job = FilesystemAnalysisJob(
            id=str(uuid.uuid4()),
            tool_config_id=tool_config_id,
            status=FilesystemAnalysisStatus.PENDING,
        )

        self._analysis_jobs[job.id] = job

        # Start analysis in background — hold strong reference to prevent GC
        self._running_tasks[job.id] = asyncio.create_task(self._run_analysis(job, config))

        return job

    async def get_analysis_job(self, job_id: str) -> Optional[tuple[FilesystemAnalysisJob, Optional[FilesystemAnalysisResult]]]:
        """Get an analysis job and its result if completed."""
        self._prune_analysis_state()
        job = self._analysis_jobs.get(job_id)
        if not job:
            return None
        result = self._analysis_results.get(job_id)
        return (job, result)

    async def _run_analysis(
        self,
        job: FilesystemAnalysisJob,
        config: FilesystemConnectionConfig,
    ) -> None:
        """Run filesystem analysis with progress tracking."""
        start_time = time.time()

        try:
            job.status = FilesystemAnalysisStatus.SCANNING

            # Mount filesystem if needed (SMB/NFS)
            async with self._mount_filesystem(config, job.tool_config_id) as effective_path:
                base_path = effective_path

                if not base_path.exists():
                    job.status = FilesystemAnalysisStatus.FAILED
                    job.error_message = f"Path does not exist: {effective_path}"
                    job.completed_at = utc_now()
                    return

                if not base_path.is_dir():
                    job.status = FilesystemAnalysisStatus.FAILED
                    job.error_message = f"Path is not a directory: {effective_path}"
                    job.completed_at = utc_now()
                    return

                job.total_dirs_to_scan = 1
                await asyncio.sleep(0)  # Yield

                # File extension stats
                ext_stats: Dict[str, Dict[str, Any]] = defaultdict(
                    lambda: {
                        "file_count": 0,
                        "total_size": 0,
                        "sample_files": [],
                    }
                )

                max_size_bytes = config.max_file_size_mb * 1024 * 1024
                exclude_patterns = config.exclude_patterns

                total_files = 0
                total_size = 0
                skipped_size = 0
                skipped_excluded = 0
                warnings: List[str] = []
                suggested_exclusions: List[str] = []
                large_files: List[tuple] = []
                dirs_processed = 0

                # Walk directory tree with progress updates
                def scan_directory() -> None:
                    nonlocal total_files, total_size, skipped_size
                    nonlocal skipped_excluded, dirs_processed

                    login_paths = _claude_code_scan_exclusions(base_path)
                    if login_paths is None:
                        return
                    walker = os.walk(base_path, followlinks=False) if config.recursive else [(str(base_path), [], os.listdir(base_path))]

                    for dirpath, dirnames, filenames in walker:
                        current_dir = Path(dirpath)
                        dirnames[:] = [dirname for dirname in dirnames if not (current_dir / dirname).is_symlink()]
                        relative_dir = current_dir.relative_to(base_path)
                        dirnames[:] = [dirname for dirname in dirnames if relative_dir / dirname not in login_paths]
                        dirnames[:] = [
                            dirname
                            for dirname in dirnames
                            if not is_excluded_directory(
                                current_dir / dirname,
                                base_path,
                                exclude_patterns,
                                include_hardcoded=False,
                            )
                        ]

                        dirs_processed += 1
                        job.total_dirs_to_scan = max(job.total_dirs_to_scan, dirs_processed + len(dirnames), 1)
                        job.dirs_scanned = dirs_processed
                        rel_dir = str(current_dir.relative_to(base_path)) if current_dir != base_path else "/"
                        job.current_directory = rel_dir[:50] + "..." if len(rel_dir) > 50 else rel_dir

                        for filename in filenames:
                            file_path = current_dir / filename

                            try:
                                stat_info = file_path.lstat()
                            except OSError:
                                continue

                            if stat.S_ISLNK(stat_info.st_mode):
                                continue
                            if not file_path.is_file():
                                continue

                            ext = file_path.suffix.lower() or "(no extension)"
                            rel_path = file_path.relative_to(base_path).as_posix()

                            if is_excluded_by_patterns(
                                file_path,
                                base_path,
                                exclude_patterns,
                                skip_minified=False,
                                include_hardcoded=False,
                            ):
                                skipped_excluded += 1
                                continue

                            matched_pattern = get_matching_file_pattern(
                                file_path,
                                base_path,
                                config.file_patterns,
                            )
                            if not should_index_file_type(
                                file_path,
                                matches_include_pattern=matched_pattern is not None,
                                ocr_enabled=config.ocr_mode != OcrMode.DISABLED,
                            ):
                                continue

                            # Get file size
                            file_size = stat_info.st_size
                            if file_size == 0:
                                continue  # Skip zero-byte files
                            if file_size > max_size_bytes:
                                skipped_size += 1
                                large_files.append((rel_path, file_size))
                                continue

                            # Track stats
                            job.files_scanned = total_files + 1
                            total_files += 1
                            total_size += file_size

                            stats = ext_stats[ext]
                            stats["file_count"] += 1
                            stats["total_size"] += file_size
                            if len(stats["sample_files"]) < 5:
                                stats["sample_files"].append(rel_path)

                            # Safety limit
                            if total_files >= config.max_total_files:
                                return

                # Run scan in thread
                await asyncio.to_thread(scan_directory)

                job.status = FilesystemAnalysisStatus.ANALYZING

                # Calculate estimated chunks per file type
                for ext, stats in ext_stats.items():
                    effective_chunk = config.chunk_size - config.chunk_overlap
                    if effective_chunk > 0:
                        # For images/OCR, the file size is NOT representative of text content.
                        # Apply a drastic reduction factor (1/100) to estimate actual text content.
                        if ext in OCR_EXTENSIONS:
                            density_factor = 0.01
                        # PDF/Office docs contain significant formatting overhead/binary data
                        # Apply reduction factor (1/10)
                        elif ext in PARSEABLE_DOCUMENT_EXTENSIONS:
                            density_factor = 0.1
                        else:
                            density_factor = 1.0

                        estimated_text_size = stats["total_size"] * density_factor

                        stats["estimated_chunks"] = max(1, int(estimated_text_size // effective_chunk))
                    else:
                        stats["estimated_chunks"] = stats["file_count"]

                from ragtime.indexer.llm_exclusions import get_smart_exclusion_suggestions

                suggestions, _used_llm = await get_smart_exclusion_suggestions(ext_stats=dict(ext_stats), repo_name=config.index_name or base_path.name)
                suggested_exclusions.extend(suggestions)

                # Generate warnings
                if skipped_size > 0:
                    warnings.append(f"Skipped {skipped_size} files exceeding the {config.max_file_size_mb}MB size limit.")

                if skipped_excluded > 0:
                    warnings.append(f"Skipped {skipped_excluded} files matching exclude patterns.")

                if total_files >= config.max_total_files:
                    warnings.append(f"Reached max_total_files limit ({config.max_total_files}). Consider adding more exclude patterns.")

                # Check for parseable documents that can be handled
                parseable_found = [ext for ext in ext_stats if ext in PARSEABLE_DOCUMENT_EXTENSIONS]
                if parseable_found:
                    doc_count = sum(ext_stats[ext]["file_count"] for ext in parseable_found)
                    warnings.append(f"Found {doc_count} document files ({', '.join(parseable_found)}) - these will be parsed using document extractors.")

                # Check for OCR-eligible images
                ocr_images_found = [ext for ext in ext_stats if ext in OCR_EXTENSIONS]
                if ocr_images_found:
                    img_count = sum(ext_stats[ext]["file_count"] for ext in ocr_images_found)
                    ocr_mode_str = config.ocr_mode.value if hasattr(config.ocr_mode, "value") else str(config.ocr_mode)
                    if ocr_mode_str != "disabled":
                        ocr_method = (
                            "Tesseract"
                            if ocr_mode_str == "tesseract"
                            else (f"Vision ({config.ocr_provider or 'default provider'}/{config.ocr_vision_model or 'not configured'})")
                        )
                        warnings.append(
                            f"Found {img_count} image files ({', '.join(ocr_images_found)}) - these will be processed with {ocr_method} OCR to extract text."
                        )
                    else:
                        warnings.append(
                            f"Found {img_count} image files ({', '.join(ocr_images_found)}) - these will be skipped. Enable OCR to extract text from images."
                        )

                # Calculate totals
                total_estimated_chunks = sum(stats["estimated_chunks"] for stats in ext_stats.values())

                # Estimate pgvector index size (embeddings + overhead)
                # Each embedding: 4 bytes per dimension + metadata
                # Assume 1536 dimensions (OpenAI default), ~6KB per embedding
                estimated_index_size_mb = (total_estimated_chunks * 6) / 1024

                # Build file type stats list
                file_type_list = [
                    FileTypeStats(
                        extension=ext,
                        file_count=stats["file_count"],
                        total_size_bytes=stats["total_size"],
                        estimated_chunks=stats["estimated_chunks"],
                        sample_files=stats["sample_files"],
                    )
                    for ext, stats in sorted(
                        ext_stats.items(),
                        key=lambda x: x[1]["estimated_chunks"],
                        reverse=True,
                    )
                ]

                # Size warning
                if estimated_index_size_mb > 500:
                    warnings.insert(
                        0,
                        f"Estimated index size is {estimated_index_size_mb:.0f}MB. Consider adding more exclusion patterns to reduce size.",
                    )

                # Warn if embedding dimension exceeds pgvector index limit
                if config.search_mode != "text":
                    await self._append_embedding_dimension_warning(warnings)

                elapsed = time.time() - start_time

                result = FilesystemAnalysisResult(
                    total_files=total_files,
                    total_size_bytes=total_size,
                    total_size_mb=round(total_size / (1024 * 1024), 2),
                    estimated_chunks=total_estimated_chunks,
                    estimated_index_size_mb=round(estimated_index_size_mb, 2),
                    file_type_stats=file_type_list,
                    suggested_exclusions=list(set(suggested_exclusions)),
                    warnings=warnings,
                    chunk_size=config.chunk_size,
                    chunk_overlap=config.chunk_overlap,
                    analysis_duration_seconds=round(elapsed, 2),
                    directories_scanned=job.dirs_scanned,
                )

                self._analysis_results[job.id] = result
                job.status = FilesystemAnalysisStatus.COMPLETED
                job.completed_at = utc_now()

                logger.info(f"Filesystem analysis completed: {total_files} files, {total_estimated_chunks} chunks, {elapsed:.1f}s")

        except Exception as e:
            logger.exception(f"Filesystem analysis failed: {e}")
            job.status = FilesystemAnalysisStatus.FAILED
            job.error_message = str(e)
            job.completed_at = utc_now()
        finally:
            self._running_tasks.pop(job.id, None)
            self._prune_analysis_state()

    async def delete_index(
        self,
        index_name: str,
        vector_store_type: Optional[VectorStoreType] = None,
        *,
        tool_config_id: str | None = None,
        tx: Any | None = None,
        delete_files: bool = True,
    ) -> int:
        """
        Delete all embeddings and metadata for an index.

        Args:
            index_name: Name of the index to delete
            vector_store_type: Vector store type (auto-detects if not specified)
            tool_config_id: Owning filesystem tool ID
            tx: Optional caller transaction; pass delete_files=False and call
                delete_index_files after commit so files survive rollback.
            delete_files: Remove FAISS artifacts after the database transaction exits

        Returns the number of embeddings deleted.
        """
        if not tool_config_id:
            raise IndexOwnershipError("Deleting a folder index requires its tool ID")
        with reserve_folder_names(index_name if vector_store_type in (None, VectorStoreType.FAISS) else None):
            async with (await get_db()).tx(timeout=timedelta(seconds=60)) if tx is None else nullcontext(tx) as transaction:
                await _check_folder_owner(transaction, index_name, tool_config_id)
                await SearchStore(transaction).delete(SearchScope("filesystem", tool_config_id))
                deleted_count = await self._delete_index_rows(transaction, index_name, vector_store_type)
            if delete_files:
                deleted_count += await self.delete_index_files(index_name, vector_store_type=vector_store_type)
            logger.info(f"Deleted index '{index_name}': {deleted_count} embeddings removed")
            return deleted_count

    async def delete_index_files(self, index_name: str, vector_store_type: Optional[VectorStoreType] = None) -> int:
        """Remove FAISS artifacts after the owning database delete has committed."""
        if vector_store_type not in (None, VectorStoreType.FAISS):
            return 0
        try:
            faiss_deleted = await get_faiss_backend().delete_index(index_name)
        except OSError as exc:
            logger.warning("Failed to delete FAISS files for '%s': %s", index_name, exc)
            return 0
        if faiss_deleted > 0:
            logger.info(f"Deleted FAISS index for '{index_name}'")
        return faiss_deleted

    async def _delete_index_rows(self, db: Any, index_name: str, vector_store_type: VectorStoreType | None) -> int:
        deleted_count = 0

        # Delete from pgvector (always try, for backward compatibility)
        if vector_store_type in (None, VectorStoreType.PGVECTOR):
            result = await db.filesystemembedding.delete_many(where={"indexName": index_name})
            deleted_count += result
            logger.info(f"Deleted {result} pgvector embeddings for '{index_name}'")

        # Delete file metadata (shared between both backends)
        await db.filesystemfilemetadata.delete_many(where={"indexName": index_name})

        return deleted_count

    async def get_index_stats(
        self,
        index_name: str,
        vector_store_type: Optional[VectorStoreType] = None,
    ) -> Dict[str, Any]:
        """Get statistics for a filesystem index.

        Args:
            index_name: Name of the index
            vector_store_type: Vector store type (auto-detects if not specified)
        """
        db = await get_db()
        app_settings = await get_app_settings()

        # Count embeddings from both backends
        # Tables may not exist if no indexing has been done yet
        pgvector_count = 0
        faiss_count = 0

        if vector_store_type in (None, VectorStoreType.PGVECTOR):
            try:
                pgvector_count = await db.filesystemembedding.count(where={"indexName": index_name})
            except TableNotFoundError:
                # Table doesn't exist yet - no embeddings
                pgvector_count = 0

        if vector_store_type in (None, VectorStoreType.FAISS):
            faiss_stats = await get_faiss_backend().get_index_stats(index_name)
            faiss_count = faiss_stats.get("embedding_count", 0)

        embedding_count = pgvector_count + faiss_count

        # Count unique files - table may not exist yet
        file_count = 0
        latest_file = None
        try:
            file_count = await db.filesystemfilemetadata.count(where={"indexName": index_name})

            # Get latest indexed timestamp
            latest_file = await db.filesystemfilemetadata.find_first(
                where={"indexName": index_name},
                order={"lastIndexed": "desc"},
            )
        except TableNotFoundError:
            # Table doesn't exist yet - no files indexed
            file_count = 0
            latest_file = None

        # Calculate memory - for FAISS use actual disk size, for pgvector estimate
        estimated_memory_mb = 0.0
        pgvector_size_mb: float | None = None

        if faiss_count > 0 and vector_store_type == VectorStoreType.FAISS:
            # For FAISS, use actual disk size from stats
            faiss_stats = await get_faiss_backend().get_index_stats(index_name)
            estimated_memory_mb = faiss_stats.get("size_mb") or 0.0
        elif pgvector_count > 0:
            # For pgvector, calculate actual storage size
            pgvector_size_bytes = await get_pgvector_backend().get_pgvector_table_size_bytes(index_name)
            pgvector_size_mb = round(pgvector_size_bytes / (1024 * 1024), 2)

            # Also calculate memory estimate from embedding dimensions (for compatibility)
            embedding_dimension = app_settings.get("embedding_dimension")
            if embedding_dimension and embedding_count > 0:
                # Memory formula: embeddings * dimensions * 4 bytes (float32) * overhead
                bytes_per_embedding = embedding_dimension * 4 * 1.15
                estimated_memory_mb = (embedding_count * bytes_per_embedding) / (1024 * 1024)

        return {
            "index_name": index_name,
            "embedding_count": embedding_count,
            "chunk_count": embedding_count,
            "file_count": file_count,
            "last_indexed": latest_file.lastIndexed if latest_file else None,
            "estimated_memory_mb": estimated_memory_mb,
            "pgvector_size_mb": pgvector_size_mb,
            "vector_store_type": (vector_store_type.value if vector_store_type else "auto"),
            "pgvector_count": pgvector_count,
            "faiss_count": faiss_count,
        }


# Global service instance
filesystem_indexer = FilesystemIndexerService()
