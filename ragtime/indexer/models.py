"""
Indexer data models and schemas.
"""

import hashlib
import json
import re
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import AfterValidator, BaseModel, Field, computed_field, field_serializer, field_validator, model_validator

from ragtime.core.app_setting_defaults import (
    DEFAULT_AGGREGATE_SEARCH,
    DEFAULT_AUTHENTICATED_WEBGL_BACKGROUND_ENABLED,
    DEFAULT_CHAT_ATTACHMENT_TOKEN_BUDGET,
    DEFAULT_CHAT_AUTO_COMPACTION_THRESHOLD_PERCENT,
    DEFAULT_CHAT_COMPACTION_THRESHOLD_PERCENT,
    DEFAULT_CHUNKING_MAX_BATCH_SIZE,
    DEFAULT_CHUNKING_MAX_WORKERS,
    DEFAULT_CHUNKING_USE_TOKENS,
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_EXPORT_PASSWORD_MIN_LENGTH,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_LOWERCASE,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_NUMBER,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_SPECIAL,
    DEFAULT_EXPORT_PASSWORD_REQUIRE_UPPERCASE,
    DEFAULT_GITHUB_COPILOT_BASE_URL,
    DEFAULT_HTTP_PROXY_SAFE_TIMEOUT_SECONDS,
    DEFAULT_IMAGE_PAYLOAD_MAX_BYTES,
    DEFAULT_IMAGE_PAYLOAD_MAX_HEIGHT,
    DEFAULT_IMAGE_PAYLOAD_MAX_PIXELS,
    DEFAULT_IMAGE_PAYLOAD_MAX_WIDTH,
    DEFAULT_INCLUDE_COPILOT_THIRD_PARTY_MODELS,
    DEFAULT_INDEXING_MEMORY_BUDGET_MB,
    DEFAULT_IVFFLAT_LISTS,
    DEFAULT_LEGACY_ODOO_CONTAINER,
    DEFAULT_LEGACY_POSTGRES_CONTAINER,
    DEFAULT_LEGACY_POSTGRES_PORT,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_QUERY_RESULTS,
    DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    DEFAULT_MCP_DEFAULT_ROUTE_AUTH,
    DEFAULT_MCP_DEFAULT_ROUTE_AUTH_METHOD,
    DEFAULT_MCP_ENABLED,
    DEFAULT_OCR_CONCURRENCY_LIMIT,
    DEFAULT_OCR_MODE,
    DEFAULT_OCR_PROVIDER,
    DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS,
    DEFAULT_OPENAPI_MODEL_PREFIX_ENABLED,
    DEFAULT_OPENAPI_SYNC_CHAT_MODELS,
    DEFAULT_QUERY_TIMEOUT_SECONDS,
    DEFAULT_SCRATCHPAD_WINDOW_SIZE,
    DEFAULT_SEARCH_MMR_LAMBDA,
    DEFAULT_SEARCH_MODE,
    DEFAULT_SEARCH_RESULTS_K,
    DEFAULT_SEARCH_USE_MMR,
    DEFAULT_SEQUENTIAL_INDEX_LOADING,
    DEFAULT_SERVER_NAME,
    DEFAULT_SHOW_TOOL_CARD_FOOTER_ACTIONS,
    DEFAULT_SNAPSHOT_RETENTION_DAYS,
    DEFAULT_SNAPSHOT_STALE_BRANCH_THRESHOLD,
    DEFAULT_TOOL_SKILLS_ENABLED,
    DEFAULT_USERSPACE_CODE_INDEX_DEBOUNCE_SECONDS,
    DEFAULT_USERSPACE_CODE_INDEX_ENABLED,
    DEFAULT_USERSPACE_CODE_INDEX_MAX_ATTEMPTS,
    DEFAULT_USERSPACE_CODE_INDEX_RECONCILE_INTERVAL_SECONDS,
    DEFAULT_USERSPACE_DUPLICATE_COPY_CHATS,
    DEFAULT_USERSPACE_DUPLICATE_COPY_FILES,
    DEFAULT_USERSPACE_DUPLICATE_COPY_METADATA,
    DEFAULT_USERSPACE_DUPLICATE_COPY_MOUNTS,
    DEFAULT_USERSPACE_MOUNT_SYNC_INTERVAL_SECONDS,
)
from ragtime.core.datetimes import utc_now
from ragtime.core.openai_compatible import CompatibleProviderError, ModelLimitOverride, normalize_base_url
from ragtime.core.userspace_limits import (
    ARCHIVE_MAX_FILE_COUNT_DEFAULT,
    ARCHIVE_MAX_FILE_COUNT_MAX,
    ARCHIVE_MAX_FILE_COUNT_MIN,
    ARCHIVE_MAX_TOTAL_SIZE_DEFAULT_BYTES,
    ARCHIVE_MAX_TOTAL_SIZE_MAX_BYTES,
    ARCHIVE_MAX_TOTAL_SIZE_MIN_BYTES,
    USERSPACE_EXEC_TIMEOUT_DEFAULT_SECONDS,
    USERSPACE_EXEC_TIMEOUT_HARD_CAP_SECONDS,
    USERSPACE_EXEC_TIMEOUT_MAX_FLOOR_SECONDS,
    USERSPACE_EXEC_TIMEOUT_MAX_SECONDS,
    USERSPACE_PRIMITIVE_ARCHIVE_DEFAULT_MAX_ENTRIES,
    USERSPACE_PRIMITIVE_ARCHIVE_MAX_ENTRIES,
    USERSPACE_PRIMITIVE_ARCHIVE_MIN_ENTRIES,
    USERSPACE_PRIMITIVE_UPLOAD_DEFAULT_MAX_BYTES,
    USERSPACE_PRIMITIVE_UPLOAD_MAX_BYTES,
    USERSPACE_PRIMITIVE_UPLOAD_MIN_BYTES,
    USERSPACE_SQLITE_IMPORT_DEFAULT_MAX_BYTES,
    USERSPACE_SQLITE_IMPORT_MAX_BYTES,
    USERSPACE_SQLITE_IMPORT_MIN_BYTES,
)
from ragtime.core.userspace_preview_sandbox import (
    USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS,
    USERSPACE_PREVIEW_SANDBOX_FLAG_OPTIONS,
    normalize_userspace_preview_sandbox_flags,
)
from ragtime.core.visualization_tools import VisualizationToolType
from ragtime.http_api.models import HTTP_API_SECRET_FIELDS, redact_http_api_connection_config, sanitize_persisted_http_api_connection_config
from ragtime.indexer.job_warnings import IndexingWarnings
from ragtime.search.local import BUILTIN_DIMENSION, BUILTIN_MODEL, BUILTIN_PROVIDER

DEFAULT_USERSPACE_CODE_INDEX_MAX_CONCURRENCY = 1
MIN_USERSPACE_CODE_INDEX_MAX_CONCURRENCY = 1
MAX_USERSPACE_CODE_INDEX_MAX_CONCURRENCY = 8


def validate_indexing_memory_budget_mb(value: int) -> int:
    """Validate the persisted Auto-or-MiB indexing memory budget contract."""
    if value == 0 or 256 <= value <= 1_048_576:
        return value
    raise ValueError("indexing_memory_budget_mb must be 0 or between 256 and 1048576 MiB")


IndexingMemoryBudgetMb = Annotated[int, AfterValidator(validate_indexing_memory_budget_mb)]


class IndexStatus(str, Enum):
    """Status of an indexing job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IndexJobPhase(str, Enum):
    """Persisted lifecycle phase of an indexing job."""

    PREPARING = "preparing"
    CLONING = "cloning"
    SCANNING = "scanning"
    LOADING = "loading"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ToolOutputMode(str, Enum):
    """Tool output mode for conversations."""

    DEFAULT = "default"  # Use global setting
    SHOW = "show"  # Always show tool output
    HIDE = "hide"  # Always hide tool output
    AUTO = "auto"  # Let AI decide based on relevance


class ConversationBranchKind(str, Enum):
    """Operation that created a conversation branch."""

    EDIT = "edit"
    DELETE = "delete"
    REPLAY = "replay"


COMPACT_CONVERSATION_DEFAULT_KEEP_RECENT_PAIRS = 4
COMPACT_CONVERSATION_MAX_KEEP_RECENT_PAIRS = 20


class OcrMode(str, Enum):
    """OCR mode for extracting text from images."""

    DISABLED = "disabled"  # No OCR - skip image files
    TESSERACT = "tesseract"  # Traditional OCR with Tesseract (fast, basic)
    VISION = "vision"  # Semantic OCR with a configured multimodal provider/model


class OcrProvider(str, Enum):
    """Provider used for semantic vision OCR."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    CLAUDE_CODE = "claude_code"
    OPENAI_CODEX = "openai_codex"
    OPENROUTER = "openrouter"
    OMLX = "omlx"
    LMSTUDIO = "lmstudio"
    LLAMA_CPP = "llama_cpp"


SearchMode = Literal["hybrid", "text"]
AccessSummaryMode = Literal["admins_only", "everyone", "custom"]


class VectorStoreType(str, Enum):
    """Vector store backend for indexes (both document and filesystem)."""

    PGVECTOR = "pgvector"  # PostgreSQL pgvector - persistent, scalable
    FAISS = "faiss"  # FAISS - in-memory, loaded at startup


class FaissSearchConcurrencyMode(str, Enum):
    """Admission mode for concurrent FAISS searches."""

    PER_INDEX = "per_index"
    GLOBAL = "global"


class IndexConfig(BaseModel):
    """Configuration for creating an index."""

    name: str = Field(description="Name for the index (used as directory name)")
    description: str = Field(
        default="",
        description="Description of what this index contains (shown to LLM for context)",
    )
    file_patterns: List[str] = Field(
        default=["**/*"],
        description="Glob patterns for files to include (default: **/* matches all files)",
    )
    exclude_patterns: List[str] = Field(
        default_factory=list,
        description="Glob patterns for files/dirs to exclude (e.g. **/node_modules/**, **/__pycache__/**)",
    )
    chunk_size: int = Field(default=1000, ge=100, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    max_file_size_kb: int = Field(
        default=500,
        ge=10,
        le=10000,
        description="Maximum file size in KB to include (files larger are skipped). Default 500KB.",
    )
    search_mode: SearchMode | None = None
    adopt_search_settings: bool = Field(default=False, exclude=True)
    adoption_owner_id: str | None = Field(default=None, exclude=True)
    adoption_generation: str | None = Field(default=None, exclude=True)
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL)
    vector_store_type: VectorStoreType = Field(
        default=VectorStoreType.FAISS,
        description="Vector store backend: 'faiss' (in-memory, default for document indexes) or 'pgvector' (PostgreSQL, persistent)",
    )
    ocr_mode: OcrMode = Field(
        default=OcrMode.DISABLED,
        description="OCR mode: 'disabled' (skip images), 'tesseract' (fast traditional OCR), or 'vision' (semantic OCR with multimodal model)",
    )
    ocr_provider: Optional[OcrProvider] = Field(
        default=None,
        description="Provider for semantic vision OCR. Defaults to global OCR provider when omitted.",
    )
    ocr_vision_model: Optional[str] = Field(
        default=None,
        description="Vision-capable model for OCR. Required when ocr_mode is 'vision'.",
    )
    git_clone_timeout_minutes: int = Field(
        default=5,
        ge=1,
        le=480,
        description="Maximum time in minutes to wait for git clone to complete. Default 5 minutes (shallow clone).",
    )
    git_history_depth: int = Field(
        default=1,
        ge=0,
        description="Git clone depth. 1=latest commit only (fastest), 0=full history (slowest). Values >1 specify number of commits.",
    )
    reindex_interval_hours: int = Field(
        default=0,
        ge=0,
        le=8760,  # Max 1 year
        description="Hours between automatic pull & re-index (0 = manual only). Only applies to git-based indexes.",
    )
    reindex_start_minute: Optional[int] = Field(
        default=None,
        ge=0,
        le=1439,
        description="Optional local minutes-after-midnight anchor for automatic pull & re-index.",
    )
    reindex_timezone: Optional[str] = Field(
        default=None,
        description="IANA timezone used with reindex_start_minute.",
    )

    def job_snapshot(self) -> dict[str, Any]:
        """Persist rebuild intent only with the job, never with published settings."""
        snapshot = self.model_dump(mode="json")
        if self.adopt_search_settings:
            snapshot.update(
                adopt_search_settings=True,
                adoption_owner_id=self.adoption_owner_id,
                adoption_generation=self.adoption_generation,
            )
        return snapshot


class IndexJob(BaseModel):
    """An indexing job."""

    id: str
    name: str
    status: IndexStatus = IndexStatus.PENDING
    config: IndexConfig
    source_type: str = Field(description="'upload' or 'git'")
    source_path: Optional[str] = None
    git_url: Optional[str] = None
    git_branch: str = "main"
    git_token: Optional[str] = Field(default=None, exclude=True)  # Never persisted/returned

    # Progress tracking
    total_files: int = 0
    processed_files: int = 0
    total_chunks: int = 0
    processed_chunks: int = 0
    phase: IndexJobPhase = IndexJobPhase.PREPARING
    error_message: Optional[str] = None
    warnings: IndexingWarnings = Field(default_factory=IndexingWarnings)
    # Live git clone progress (0.0-1.0) while the repo is being cloned.
    # In-memory only (served from the active job), not persisted.
    clone_progress: Optional[float] = Field(default=None, exclude=True)

    # Timestamps
    created_at: datetime = Field(default_factory=utc_now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def progress_percent(self) -> float:
        """Calculate overall progress from the persisted job phase."""
        if self.phase == IndexJobPhase.COMPLETED:
            return 100.0
        if self.phase == IndexJobPhase.FINALIZING:
            return 99.0
        if self.phase == IndexJobPhase.EMBEDDING:
            ratio = self.processed_chunks / self.total_chunks if self.total_chunks > 0 else 0.0
            return min(50.0 + ratio * 49.0, 99.0)
        if self.phase == IndexJobPhase.CHUNKING:
            ratio = self.processed_chunks / self.total_chunks if self.total_chunks > 0 else 0.0
            return min(30.0 + ratio * 20.0, 50.0)
        if self.phase == IndexJobPhase.LOADING:
            ratio = self.processed_files / self.total_files if self.total_files > 0 else 0.0
            return min(ratio * 30.0, 30.0)
        return 0.0


class IndexConfigSnapshot(BaseModel):
    """Snapshot of index configuration settings used during indexing."""

    search_mode: SearchMode | None = None
    file_patterns: List[str] = Field(default=["**/*"])
    exclude_patterns: List[str] = Field(default_factory=list)
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)
    max_file_size_kb: int = Field(default=500)
    ocr_mode: OcrMode = Field(default=OcrMode.DISABLED)
    ocr_provider: Optional[OcrProvider] = Field(default=None)
    ocr_vision_model: Optional[str] = Field(default=None)
    git_clone_timeout_minutes: int = Field(default=5)
    git_history_depth: int = Field(default=1)
    reindex_interval_hours: int = Field(default=0)
    reindex_start_minute: Optional[int] = Field(default=None, ge=0, le=1439)
    reindex_timezone: Optional[str] = Field(default=None)


class IndexInfo(BaseModel):
    """Information about an existing index."""

    search_mode: SearchMode | None = None
    access_summary: Optional[AccessSummaryMode] = Field(default=None, description="Summary of the index access policy")
    name: str  # Safe tool name (lowercase, alphanumeric with underscores)
    display_name: Optional[str] = None  # Human-readable name for UI display
    path: str
    size_mb: float
    document_count: int
    chunk_count: int = 0  # Number of chunks/vectors for memory calculation
    description: str = ""
    enabled: bool = True
    search_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Search weight for result prioritization. Higher values make this index more prominent in aggregated results. Default 1.0 = equal weighting.",
    )
    source_type: str = "upload"  # 'upload' or 'git'
    source: Optional[str] = None  # git URL or original filename
    git_branch: Optional[str] = None  # branch for git sources
    has_stored_token: bool = False  # True if a git token is stored for re-indexing
    config_snapshot: Optional[IndexConfigSnapshot] = None  # Configuration used for indexing
    created_at: Optional[datetime] = None
    last_modified: Optional[datetime] = None
    # Git history info (for git-sourced indexes)
    git_repo_size_mb: Optional[float] = None  # Size of .git_repo directory (disk)
    has_git_history: bool = False  # True if .git_repo exists with history
    # Vector store backend
    vector_store_type: VectorStoreType = VectorStoreType.FAISS


class CreateIndexRequest(BaseModel):
    """Request to create a new index."""

    search_mode: SearchMode | None = None
    name: str = Field(description="Name for the index")
    git_url: Optional[str] = Field(default=None, description="Git repository URL to clone")
    git_branch: str = Field(default="main", description="Git branch to use")
    git_token: Optional[str] = Field(
        default=None,
        description="GitHub Personal Access Token for private repos (stored encrypted for re-indexing)",
    )
    config: Optional[IndexConfig] = Field(default=None, description="Indexing configuration")


class FileTypeStats(BaseModel):
    """Statistics for a file extension."""

    extension: str = Field(description="File extension (e.g., '.py', '.js')")
    file_count: int = Field(description="Number of files with this extension")
    total_size_bytes: int = Field(description="Total size of files in bytes")
    estimated_chunks: int = Field(description="Estimated number of chunks after splitting")
    sample_files: List[str] = Field(default_factory=list, description="Sample file paths (up to 5)")


class CommitHistorySample(BaseModel):
    """A sample point from commit history for depth-to-date interpolation."""

    depth: int = Field(description="Commit depth (0 = most recent)")
    date: str = Field(description="ISO 8601 date of the commit")
    hash: str = Field(description="Short commit hash (7 chars)")


class CommitHistoryInfo(BaseModel):
    """Commit history metadata for estimating depth-to-date mapping."""

    total_commits: int = Field(description="Total number of commits in the repo")
    samples: List[CommitHistorySample] = Field(
        default_factory=list,
        description="Sample commits at various depths for interpolation",
    )
    oldest_date: Optional[str] = Field(default=None, description="Date of the oldest commit")
    newest_date: Optional[str] = Field(default=None, description="Date of the newest commit")


class MemoryEstimate(BaseModel):
    """Memory estimates for an index."""

    embedding_dimension: int = Field(description="Embedding vector dimension")
    steady_memory_mb: float = Field(description="Estimated RAM after loading (steady-state)")
    peak_memory_mb: float = Field(description="Estimated peak RAM during loading")
    # Per-index estimates for comparison table
    dimension_breakdown: Optional[List[dict]] = Field(
        default=None,
        description="Memory estimates at different embedding dimensions",
    )


class IndexAnalysisResult(BaseModel):
    """Results from pre-indexing analysis."""

    # Overall stats
    total_files: int = Field(description="Total number of files found")
    total_size_bytes: int = Field(description="Total size in bytes")
    total_size_mb: float = Field(description="Total size in megabytes")
    estimated_chunks: int = Field(description="Estimated total chunks (based on chunk_size)")
    estimated_index_size_mb: float = Field(description="Estimated FAISS index size in MB")

    # Memory estimates
    memory_estimate: Optional[MemoryEstimate] = Field(
        default=None,
        description="RAM requirements for this index",
    )
    total_memory_with_existing_mb: Optional[float] = Field(
        default=None,
        description="Total RAM needed including all existing indexes",
    )

    # Breakdown by file type
    file_type_stats: List[FileTypeStats] = Field(default_factory=list, description="Stats broken down by file extension")

    # Suggested exclusions (patterns that would significantly reduce size)
    suggested_exclusions: List[str] = Field(
        default_factory=list,
        description="Suggested glob patterns to exclude (e.g., minified files, binaries)",
    )

    # Currently matched files (using current patterns)
    matched_file_patterns: List[str] = Field(default_factory=list, description="File patterns that matched files")

    # Warnings/recommendations
    warnings: List[str] = Field(default_factory=list, description="Warnings about potential issues")

    # Config used for analysis
    chunk_size: int = Field(description="Chunk size used for estimation")
    chunk_overlap: int = Field(description="Chunk overlap used for estimation")

    # Git commit history info (for depth-to-date interpolation)
    commit_history: Optional[CommitHistoryInfo] = Field(
        default=None,
        description="Commit history samples for estimating date range at different depths",
    )


class AnalyzeIndexRequest(BaseModel):
    """Request to analyze a git repository before indexing."""

    search_mode: SearchMode | None = None
    index_name: Optional[str] = Field(default=None, description="Index name to use for optimistic metadata/token storage")
    git_url: str = Field(description="Git repository URL to analyze")
    git_branch: str = Field(default="main", description="Git branch to analyze")
    git_token: Optional[str] = Field(default=None, description="Token for private repos")
    file_patterns: List[str] = Field(
        default=["**/*"],
        description="Glob patterns for files to include (default: **/* matches all files)",
    )
    exclude_patterns: List[str] = Field(
        default_factory=list,
        description="Glob patterns for files/dirs to exclude (e.g. **/node_modules/**, **/__pycache__/**)",
    )
    chunk_size: int = Field(default=1000, ge=100, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    max_file_size_kb: int = Field(
        default=500,
        ge=10,
        le=10000,
        description="Maximum file size in KB to include",
    )
    ocr_mode: OcrMode = Field(
        default=OcrMode.DISABLED,
        description="OCR mode: 'disabled' (skip images), 'tesseract' (fast traditional OCR), or 'vision' (semantic OCR with multimodal model)",
    )
    ocr_provider: Optional[OcrProvider] = Field(
        default=None,
        description="Provider for semantic vision OCR. Defaults to global OCR provider when omitted.",
    )
    ocr_vision_model: Optional[str] = Field(
        default=None,
        description="Vision-capable model for OCR. Required when ocr_mode is 'vision'.",
    )


class IndexJobResponse(BaseModel):
    """Response for index job status."""

    id: str
    name: str
    status: IndexStatus
    phase: IndexJobPhase = Field(
        default=IndexJobPhase.PREPARING,
        description="Current phase of the indexing job: preparing|cloning|scanning|loading|chunking|embedding|finalizing|completed|failed|cancelled",
    )
    progress_percent: float
    clone_progress: Optional[float] = Field(
        default=None,
        description="Git clone progress (0.0-1.0) while cloning; null when not applicable.",
    )
    total_files: int
    processed_files: int
    total_chunks: int
    processed_chunks: int = 0
    error_message: Optional[str] = None
    warnings: IndexingWarnings = Field(default_factory=IndexingWarnings)
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    vector_store_type: VectorStoreType = VectorStoreType.FAISS


# -----------------------------------------------------------------------------
# Git Repository Models
# -----------------------------------------------------------------------------


class CheckRepoVisibilityRequest(BaseModel):
    """Request to check repository visibility."""

    git_url: str = Field(description="Git repository URL to check")
    index_name: Optional[str] = Field(
        default=None,
        description="Index name to check for stored token (if re-indexing)",
    )


class RepoVisibilityResponse(BaseModel):
    """Response for repository visibility check."""

    visibility: str = Field(description="'public', 'private', 'not_found', or 'error'")
    has_stored_token: bool = Field(default=False, description="Whether a valid token is stored for this repo")
    needs_token: bool = Field(
        default=False,
        description="Whether user needs to provide a token for access",
    )
    message: str = Field(default="", description="Human-readable status message")


class FetchBranchesRequest(BaseModel):
    """Request to fetch branches from a Git repository."""

    git_url: str = Field(description="Git repository URL")
    git_token: Optional[str] = Field(default=None, description="Token for private repos (optional)")
    index_name: Optional[str] = Field(
        default=None,
        description="Index name to use stored token from (optional)",
    )


class FetchBranchesResponse(BaseModel):
    """Response for branch listing."""

    branches: List[str] = Field(default_factory=list, description="List of branch names")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    needs_token: bool = Field(default=False, description="Whether authentication is required")


# -----------------------------------------------------------------------------
# Application Settings
# -----------------------------------------------------------------------------


class AppSettings(BaseModel):
    """Application settings stored in database."""

    id: str = "default"

    # Server branding
    server_name: str = Field(
        default=DEFAULT_SERVER_NAME,
        description="Server display name (shown in UI and API model name)",
    )
    default_theme_pack: str = Field(
        default="default",
        description="Instance-wide default app theme pack for users without a personal choice",
    )
    authenticated_webgl_background_enabled: bool = Field(
        default=DEFAULT_AUTHENTICATED_WEBGL_BACKGROUND_ENABLED,
        description="If True, show the animated WebGL gradient behind authenticated app pages.",
    )
    openapi_model_prefix_enabled: bool = Field(
        default=DEFAULT_OPENAPI_MODEL_PREFIX_ENABLED,
        description="If True, prefix OpenAI-compatible API model names with the server name.",
    )
    available_models_cache_enabled: bool = Field(
        default=True,
        description="Serve /chat/available-models from a short-lived cache; disable to force live provider discovery on every request.",
    )
    show_tool_card_footer_actions: bool = Field(
        default=DEFAULT_SHOW_TOOL_CARD_FOOTER_ACTIONS,
        description="If True, show action buttons on tool cards instead of only in the right-click menu.",
    )
    tool_skills_enabled: bool = Field(
        default=DEFAULT_TOOL_SKILLS_ENABLED,
        description="If True, allow conversations to persist requested on-demand tool skills.",
    )
    chat_enabled: bool = Field(
        default=True,
        description="Default Chat generation policy; explicit per-user overrides may enable or disable generation.",
    )
    userspace_generation_enabled: bool = Field(
        default=True,
        description="Default User Space generation policy; explicit per-user overrides may enable or disable generation.",
    )
    userspace_build_model: Optional[str] = Field(
        default=None,
        description="Provider-scoped model used for new User Space build tasks; null uses normal defaults.",
    )
    openrouter_credit_monitor_enabled: bool = Field(
        default=False,
        description="Enable OpenRouter credit monitoring without exposing balance data outside admin APIs.",
    )
    openrouter_low_credit_threshold_usd: float = Field(
        default=5.0,
        ge=0,
        description="OpenRouter remaining-credit warning threshold in USD.",
    )
    openrouter_management_api_key: Optional[str] = Field(
        default=None,
        description="Optional OpenRouter management API key accepted on update; never returned after persistence.",
    )
    has_openrouter_management_api_key: bool = Field(
        default=False,
        description="Indicates whether an OpenRouter management API key is configured.",
    )

    # Embedding Configuration (for FAISS indexing)
    search_mode: SearchMode = Field(default=DEFAULT_SEARCH_MODE, description="Default search mode for new indexes.")
    embedding_provider: str = Field(
        default=DEFAULT_EMBEDDING_PROVIDER,
        description="Built-in local embeddings or an explicitly configured external embedding provider.",
    )
    embedding_model: str = Field(
        default=DEFAULT_EMBEDDING_MODEL,
        description="Embedding model name (e.g., 'nomic-embed-text' for Ollama, 'text-embedding-3-small' for OpenAI)",
    )
    embedding_dimensions: Optional[int] = Field(
        default=None,
        ge=256,
        le=3072,
        description="Target embedding dimensions for OpenAI text-embedding-3-* models (256-3072). Leave empty for model default. Use <=2000 for pgvector indexed search.",
    )
    # Ollama connection settings (separate fields for UI)
    ollama_protocol: str = Field(default="http", description="Ollama server protocol: 'http' or 'https'")
    ollama_host: str = Field(default="localhost", description="Ollama server hostname or IP address")
    ollama_port: int = Field(default=11434, ge=1, le=65535, description="Ollama server port")
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL for embeddings (computed from protocol/host/port)",
    )
    llama_cpp_protocol: str = Field(
        default="http",
        description="llama.cpp embedding server protocol: 'http' or 'https'",
    )
    llama_cpp_host: str = Field(
        default="host.docker.internal",
        description="llama.cpp embedding server hostname or IP address",
    )
    llama_cpp_port: int = Field(default=8081, ge=1, le=65535, description="llama.cpp embedding server port")
    llama_cpp_base_url: str = Field(
        default="http://host.docker.internal:8081",
        description="llama.cpp embedding server URL (computed from protocol/host/port)",
    )
    lmstudio_protocol: str = Field(
        default="http",
        description="LM Studio embedding server protocol: 'http' or 'https'",
    )
    lmstudio_host: str = Field(
        default="host.docker.internal",
        description="LM Studio embedding server hostname or IP address",
    )
    lmstudio_port: int = Field(default=1234, ge=1, le=65535, description="LM Studio embedding server port")
    lmstudio_base_url: str = Field(
        default="http://host.docker.internal:1234",
        description="LM Studio embedding server URL (computed from protocol/host/port)",
    )
    lmstudio_api_key: str = Field(
        default="",
        description="LM Studio API key (optional; used for both LLM and embedding roles when set)",
    )
    omlx_protocol: str = Field(
        default="http",
        description="oMLX embedding server protocol: 'http' or 'https'",
    )
    omlx_host: str = Field(
        default="host.docker.internal",
        description="oMLX embedding server hostname or IP address",
    )
    omlx_port: int = Field(default=8000, ge=1, le=65535, description="oMLX embedding server port")
    omlx_base_url: str = Field(
        default="http://host.docker.internal:8000",
        description="oMLX embedding server URL (computed from protocol/host/port)",
    )
    omlx_api_key: str = Field(
        default="",
        description="oMLX API key (optional; used for both LLM and embedding roles when set)",
    )

    # LLM Configuration (for chat/RAG responses)
    llm_provider: str = Field(
        default=DEFAULT_LLM_PROVIDER,
        description="LLM provider identifier, including 'openai_compatible' for a configurable Chat Completions API.",
    )
    llm_model: str = Field(
        default=DEFAULT_LLM_MODEL,
        description="LLM model name (e.g., 'gpt-4-turbo' for OpenAI, 'claude-3-sonnet-20240229' for Anthropic, 'llama3' for Ollama)",
    )
    llm_max_tokens: int = Field(
        default=DEFAULT_LLM_MAX_TOKENS,
        ge=1,
        description="Maximum number of tokens to generate in LLM response",
    )
    image_payload_max_width: int = Field(
        default=DEFAULT_IMAGE_PAYLOAD_MAX_WIDTH,
        ge=320,
        le=4096,
        description="Maximum image width in pixels for multimodal attachments.",
    )
    image_payload_max_height: int = Field(
        default=DEFAULT_IMAGE_PAYLOAD_MAX_HEIGHT,
        ge=240,
        le=4096,
        description="Maximum image height in pixels for multimodal attachments.",
    )
    image_payload_max_pixels: int = Field(
        default=DEFAULT_IMAGE_PAYLOAD_MAX_PIXELS,
        ge=76_800,
        le=8_000_000,
        description="Maximum total pixels for multimodal image attachments.",
    )
    image_payload_max_bytes: int = Field(
        default=DEFAULT_IMAGE_PAYLOAD_MAX_BYTES,
        ge=50_000,
        le=5_000_000,
        description="Target max compressed bytes for multimodal image attachments.",
    )
    # LLM Ollama connection settings (separate from embedding Ollama)
    llm_ollama_protocol: str = Field(default="http", description="Ollama LLM server protocol: 'http' or 'https'")
    llm_ollama_host: str = Field(
        default="localhost",
        description="Ollama LLM server hostname or IP address",
    )
    llm_ollama_port: int = Field(default=11434, ge=1, le=65535, description="Ollama LLM server port")
    llm_ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama LLM server URL (computed from protocol/host/port)",
    )
    llm_llama_cpp_protocol: str = Field(default="http", description="llama.cpp LLM server protocol: 'http' or 'https'")
    llm_llama_cpp_host: str = Field(
        default="host.docker.internal",
        description="llama.cpp LLM server hostname or IP address",
    )
    llm_llama_cpp_port: int = Field(default=8080, ge=1, le=65535, description="llama.cpp LLM server port")
    llm_llama_cpp_base_url: str = Field(
        default="http://host.docker.internal:8080",
        description="llama.cpp LLM server URL (computed from protocol/host/port)",
    )
    llm_lmstudio_protocol: str = Field(default="http", description="LM Studio LLM server protocol: 'http' or 'https'")
    llm_lmstudio_host: str = Field(
        default="host.docker.internal",
        description="LM Studio LLM server hostname or IP address",
    )
    llm_lmstudio_port: int = Field(default=1234, ge=1, le=65535, description="LM Studio LLM server port")
    llm_lmstudio_base_url: str = Field(
        default="http://host.docker.internal:1234",
        description="LM Studio LLM server URL (computed from protocol/host/port)",
    )
    llm_omlx_protocol: str = Field(default="http", description="oMLX LLM server protocol: 'http' or 'https'")
    llm_omlx_host: str = Field(
        default="host.docker.internal",
        description="oMLX LLM server hostname or IP address",
    )
    llm_omlx_port: int = Field(default=8000, ge=1, le=65535, description="oMLX LLM server port")
    llm_omlx_base_url: str = Field(
        default="http://host.docker.internal:8000",
        description="oMLX LLM server URL (computed from protocol/host/port)",
    )
    openai_compatible_base_url: str = Field(default="", description="Full OpenAI-compatible Chat Completions API root URL")
    openai_compatible_api_key: str = Field(default="", description="OpenAI-compatible API key")
    openai_compatible_provider_name: str = Field(default="", max_length=80, description="Optional display name for the OpenAI-compatible provider")
    openai_compatible_catalog_provider: str = Field(default="", description="Optional exact models.dev catalog provider slug")
    openai_compatible_model_limits: Dict[str, ModelLimitOverride] = Field(default_factory=dict)

    @field_validator("openai_compatible_base_url")
    @classmethod
    def validate_openai_compatible_base_url(cls, value: str) -> str:
        if not value.strip():
            return ""
        try:
            return normalize_base_url(value)
        except CompatibleProviderError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("openai_compatible_provider_name", mode="before")
    @classmethod
    def normalize_openai_compatible_provider_name(cls, value: str | None) -> str:
        return str(value or "").strip()

    openai_api_key: str = Field(
        default="",
        description="OpenAI API key (used for LLM and optionally embeddings)",
    )
    openai_codex_access_token: str = Field(default="", description="OpenAI Codex OAuth access token.")
    openai_codex_refresh_token: str = Field(default="", description="OpenAI Codex OAuth refresh token.")
    openai_codex_token_expires_at: Optional[datetime] = Field(default=None, description="OpenAI Codex access token expiration timestamp.")
    openai_codex_account_id: str = Field(default="", description="OpenAI Codex ChatGPT account id.")
    openai_codex_base_url: str = Field(default="https://chatgpt.com/backend-api/codex", description="OpenAI Codex backend base URL.")
    has_openai_codex_auth: bool = Field(default=False, description="Indicates whether OpenAI Codex OAuth credentials are configured.")
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key (used when llm_provider is 'anthropic')",
    )
    has_claude_code_auth: bool = Field(
        default=False,
        description="Indicates whether CLAUDE_CODE_OAUTH_TOKEN is present for Claude Code CLI usage.",
    )
    openrouter_api_key: str = Field(
        default="",
        description="OpenRouter API key (used when llm_provider is 'openrouter')",
    )
    typesafe_api_key: str = Field(
        default="",
        description="TypeSafe API key used by the Jev content classifier.",
    )
    github_models_api_token: str = Field(
        default="",
        description="GitHub Models API token/PAT (used when llm_provider is 'github_models')",
    )
    github_copilot_access_token: str = Field(
        default="",
        description="GitHub Copilot OAuth access token (used when llm_provider is 'github_copilot')",
    )
    github_copilot_refresh_token: str = Field(
        default="",
        description="GitHub Copilot OAuth refresh token (if provided by OAuth flow)",
    )
    github_copilot_oauth_refresh_token: str = Field(
        default="",
        description="Long-lived OAuth refresh token (ghr_*) for renewing expired access tokens",
    )
    github_copilot_token_expires_at: Optional[datetime] = Field(
        default=None,
        description="GitHub Copilot token expiration timestamp (UTC). Null for non-expiring tokens.",
    )
    github_copilot_enterprise_url: Optional[str] = Field(
        default=None,
        description="GitHub Enterprise domain used for Copilot auth (if enterprise deployment is selected).",
    )
    github_copilot_base_url: str = Field(
        default=DEFAULT_GITHUB_COPILOT_BASE_URL,
        description="GitHub Copilot API base URL for chat/model requests.",
    )
    include_copilot_third_party_models: bool = Field(
        default=DEFAULT_INCLUDE_COPILOT_THIRD_PARTY_MODELS,
        description="When true, include 3rd-party families (Anthropic/Google) from models.dev in GitHub Copilot model discovery.",
    )
    has_github_copilot_auth: bool = Field(
        default=False,
        description="Indicates whether GitHub Copilot auth credentials are configured.",
    )
    allowed_chat_models: List[str] = Field(
        default=[],
        description="List of allowed model IDs for chat. Empty = all models allowed.",
    )
    default_chat_model: Optional[str] = Field(
        default=None,
        description="Optional manual override for the default chat model. Must be in filtered Chat Models to apply.",
    )

    # OpenAPI-compatible endpoint model configuration
    allowed_openapi_models: List[str] = Field(
        default=[],
        description="Models exposed via /v1/models. Empty = use chat models list.",
    )
    openapi_sync_chat_models: bool = Field(
        default=DEFAULT_OPENAPI_SYNC_CHAT_MODELS,
        description="When true, /v1/models mirrors the Chat Models list.",
    )

    # Agent behavior
    max_iterations: int = Field(
        default=DEFAULT_MAX_ITERATIONS,
        ge=1,
        le=100,
        description="Maximum agent iterations before stopping tool calls",
    )
    chat_compaction_threshold_percent: int = Field(
        default=DEFAULT_CHAT_COMPACTION_THRESHOLD_PERCENT,
        ge=1,
        le=100,
        description="Show the chat compact button once effective conversation context usage reaches this percentage.",
    )
    chat_auto_compaction_threshold_percent: int = Field(
        default=DEFAULT_CHAT_AUTO_COMPACTION_THRESHOLD_PERCENT,
        ge=1,
        le=100,
        description="Automatically compact the conversation once effective context usage reaches this percentage. Set to 100 to disable auto-compaction.",
    )

    # Token optimization settings
    max_tool_output_chars: int = Field(
        default=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
        ge=0,
        le=100000,
        description="Maximum characters per tool output before truncation. 0=unlimited. Reduces quadratic token growth in multi-tool loops.",
    )
    scratchpad_window_size: int = Field(
        default=DEFAULT_SCRATCHPAD_WINDOW_SIZE,
        ge=0,
        le=100,
        description="Keep last N tool calls in full detail; older steps are summarized. 0=keep all (no compression).",
    )

    # Search configuration
    search_results_k: int = Field(
        default=DEFAULT_SEARCH_RESULTS_K,
        ge=1,
        le=100,
        description="Number of results returned per vector search (k). Higher values provide more context but increase response time and token usage.",
    )
    aggregate_search: bool = Field(
        default=DEFAULT_AGGREGATE_SEARCH,
        description="If True, provide a single search_knowledge tool that searches all indexes. If False, create separate search_<index_name> tools for granular control.",
    )
    faiss_search_concurrency_mode: FaissSearchConcurrencyMode = Field(
        default=FaissSearchConcurrencyMode.PER_INDEX,
        description="FAISS search admission mode: 'per_index' serializes per stable index name, 'global' serializes all FAISS searches process-wide.",
    )
    search_use_mmr: bool = Field(
        default=DEFAULT_SEARCH_USE_MMR,
        description="Use Max Marginal Relevance for result diversification. Reduces near-duplicate results by balancing relevance with diversity.",
    )
    search_mmr_lambda: float = Field(
        default=DEFAULT_SEARCH_MMR_LAMBDA,
        ge=0.0,
        le=1.0,
        description="MMR diversity/relevance tradeoff. 0=maximum diversity (most varied results), 1=maximum relevance (closest matches). Recommended: 0.5-0.7.",
    )
    context_token_budget: int = Field(
        default=DEFAULT_CONTEXT_TOKEN_BUDGET,
        ge=0,
        le=32000,
        description="Maximum tokens for retrieved context sent to LLM. 0=unlimited. Prevents context overflow for models with smaller context windows.",
    )
    chat_attachment_token_budget: int = Field(
        default=DEFAULT_CHAT_ATTACHMENT_TOKEN_BUDGET,
        ge=0,
        description="Maximum combined extracted-text tokens from chat file attachments in one message. 0=unlimited; model context limits still apply.",
    )
    chunking_use_tokens: bool = Field(
        default=DEFAULT_CHUNKING_USE_TOKENS,
        description="Use token-based chunking instead of character-based. More accurate chunk sizes aligned with model tokenization.",
    )

    # pgvector configuration
    ivfflat_lists: int = Field(
        default=DEFAULT_IVFFLAT_LISTS,
        ge=10,
        le=1000,
        description="IVFFlat index lists parameter. Higher values: slower build but faster queries for large datasets. Scale with sqrt(num_embeddings).",
    )

    # Performance configuration
    sequential_index_loading: bool = Field(
        default=DEFAULT_SEQUENTIAL_INDEX_LOADING,
        description="If True, load FAISS indexes one at a time (smallest first) to reduce peak memory. If False (default), load all indexes in parallel for faster startup.",
    )
    chunking_max_workers: int = Field(
        default=DEFAULT_CHUNKING_MAX_WORKERS,
        ge=0,
        le=16,
        description="Aggregate chunking worker ceiling. 0 selects adaptive scheduling.",
    )
    chunking_max_batch_size: int = Field(
        default=DEFAULT_CHUNKING_MAX_BATCH_SIZE,
        ge=0,
        le=500,
        description="Chunking batch ceiling. 0 selects adaptive scheduling.",
    )
    indexing_memory_budget_mb: IndexingMemoryBudgetMb = Field(
        default=DEFAULT_INDEXING_MEMORY_BUDGET_MB,
        description="Indexing memory scheduling budget in MiB. 0 selects adaptive scheduling.",
    )

    # API Tool Output Configuration
    tool_output_mode: ToolOutputMode = Field(
        default=ToolOutputMode.DEFAULT,
        description="Tool output visibility mode: 'default'/'show' (always show), 'hide' (suppress), 'auto' (AI decides). Does not affect MCP or internal chat UI.",
    )

    # MCP Configuration
    mcp_enabled: bool = Field(
        default=DEFAULT_MCP_ENABLED,
        description="If True, enable the MCP (Model Context Protocol) server endpoints.",
    )
    mcp_default_route_auth: bool = Field(
        default=DEFAULT_MCP_DEFAULT_ROUTE_AUTH,
        description="If True, require Bearer token authentication for the default /mcp route.",
    )
    mcp_default_route_auth_method: str = Field(
        default=DEFAULT_MCP_DEFAULT_ROUTE_AUTH_METHOD,
        description="Authentication method for default MCP route: 'oauth2' for local or LDAP OAuth2 sign-in with optional MCP-Password fallback, 'password' for Bearer token, or 'client_credentials' for the OAuth2 client_credentials grant.",
    )
    mcp_default_route_password: Optional[str] = Field(
        default=None,
        description="Password for the default /mcp route (decrypted for display). In 'oauth2' mode this is an optional MCP-Password fallback. In 'password' mode use it as the Bearer token for MCP clients. In 'client_credentials' mode this is the client_secret.",
    )
    mcp_default_route_client_id: Optional[str] = Field(
        default=None,
        description="OAuth2 client_id for the default /mcp route when using 'client_credentials' auth method.",
    )
    mcp_default_route_allowed_group: Optional[str] = Field(
        default=None,
        description="Optional LDAP group DN required for OAuth2 access. If empty, any authenticated local or LDAP user can sign in.",
    )
    has_mcp_default_password: bool = Field(
        default=False,
        description="Indicates if a password is set for the default MCP route (computed, never stored)",
    )

    # Legacy tool configuration (deprecated - use ToolConfig)
    enabled_tools: List[str] = Field(default=[], description="Legacy: List of enabled tool names (deprecated)")

    # Legacy Odoo tool settings
    odoo_container: str = Field(
        default=DEFAULT_LEGACY_ODOO_CONTAINER,
        description="Legacy: Docker container name for Odoo server",
    )

    # Legacy Postgres tool settings (target DB, not ragtime-db)
    postgres_container: str = Field(
        default=DEFAULT_LEGACY_POSTGRES_CONTAINER,
        description="Legacy: Docker container name for target PostgreSQL",
    )
    postgres_host: str = Field(default="localhost", description="Legacy: PostgreSQL host for tool queries")
    postgres_port: int = Field(
        default=DEFAULT_LEGACY_POSTGRES_PORT,
        description="Legacy: PostgreSQL port for tool queries",
    )
    postgres_user: str = Field(default="odoo", description="Legacy: PostgreSQL user for tool queries")
    postgres_password: str = Field(default="", description="Legacy: PostgreSQL password for tool queries")
    postgres_database: str = Field(default="odoo", description="Legacy: PostgreSQL database for tool queries")

    # Query limits
    max_query_results: int = Field(
        default=DEFAULT_MAX_QUERY_RESULTS,
        ge=1,
        le=1000,
        description="Maximum rows returned by queries",
    )
    query_timeout: int = Field(
        default=DEFAULT_QUERY_TIMEOUT_SECONDS,
        ge=1,
        le=300,
        description="Query timeout in seconds",
    )

    # HTTP request handling
    http_proxy_safe_timeout_seconds: int = Field(
        default=DEFAULT_HTTP_PROXY_SAFE_TIMEOUT_SECONDS,
        ge=1,
        le=3600,
        description="Maximum seconds for synchronous HTTP handlers before returning an in-app timeout response. Set below your upstream reverse-proxy timeout.",
    )

    # Security
    enable_write_ops: bool = Field(default=False, description="Allow write operations (INSERT/UPDATE/DELETE)")

    # Export password policy
    export_password_min_length: int = Field(
        default=DEFAULT_EXPORT_PASSWORD_MIN_LENGTH,
        ge=1,
        description="Minimum length for tool config export passwords.",
    )
    export_password_require_uppercase: bool = Field(
        default=DEFAULT_EXPORT_PASSWORD_REQUIRE_UPPERCASE,
        description="Require at least one uppercase letter in export passwords.",
    )
    export_password_require_lowercase: bool = Field(
        default=DEFAULT_EXPORT_PASSWORD_REQUIRE_LOWERCASE,
        description="Require at least one lowercase letter in export passwords.",
    )
    export_password_require_number: bool = Field(
        default=DEFAULT_EXPORT_PASSWORD_REQUIRE_NUMBER,
        description="Require at least one digit in export passwords.",
    )
    export_password_require_special: bool = Field(
        default=DEFAULT_EXPORT_PASSWORD_REQUIRE_SPECIAL,
        description="Require at least one special (non-alphanumeric) character in export passwords.",
    )

    # Embedding dimension tracking
    embedding_dimension: Optional[int] = Field(
        default=None,
        description="Dimension of embeddings in filesystem_embeddings table (set on first index)",
    )
    embedding_config_hash: Optional[str] = Field(
        default=None,
        description="Hash of embedding provider+model to detect configuration changes",
    )

    # OCR Configuration (global defaults for new indexes)
    default_ocr_mode: OcrMode = Field(
        default=OcrMode(DEFAULT_OCR_MODE),
        description="Default OCR mode for new indexes: 'disabled' (skip images), 'tesseract' (fast), 'vision' (semantic)",
    )
    default_ocr_provider: Optional[OcrProvider] = Field(
        default=OcrProvider(DEFAULT_OCR_PROVIDER),
        description="Default provider for semantic vision OCR.",
    )
    default_ocr_vision_model: Optional[str] = Field(
        default=None,
        description="Default vision-capable model for OCR. Required when default_ocr_mode is 'vision'.",
    )
    ocr_concurrency_limit: int = Field(
        default=DEFAULT_OCR_CONCURRENCY_LIMIT,
        ge=1,
        le=10,
        description="Max concurrent Ollama vision OCR requests. Higher values use more VRAM.",
    )

    # Embedding Timeout
    ollama_embedding_timeout_seconds: int = Field(
        default=DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS,
        ge=30,
        le=600,
        description="Per sub-batch timeout in seconds for embedding API calls across providers. Increase for slow hardware or large models.",
    )

    # User Space Snapshot Retention
    snapshot_retention_days: int = Field(
        default=DEFAULT_SNAPSHOT_RETENTION_DAYS,
        ge=0,
        description="Snapshot retention in days (0 = unlimited). Snapshots older than this are hidden and cannot be restored.",
    )
    snapshot_stale_branch_threshold: int = Field(
        default=DEFAULT_SNAPSHOT_STALE_BRANCH_THRESHOLD,
        ge=0,
        le=500,
        description="Hide branches whose head is this many or more commits behind the active branch head. 0 = show all.",
    )
    userspace_preview_sandbox_flags: List[str] = Field(
        default_factory=lambda: list(USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS),
        description=("Allowed iframe sandbox flags for User Space previews. Defaults to the current preview capability set."),
    )
    userspace_duplicate_copy_files_default: bool = Field(
        default=DEFAULT_USERSPACE_DUPLICATE_COPY_FILES,
        description="Default User Space duplication behavior for copying workspace files.",
    )
    userspace_duplicate_copy_metadata_default: bool = Field(
        default=DEFAULT_USERSPACE_DUPLICATE_COPY_METADATA,
        description=(
            "Default User Space duplication behavior for copying workspace "
            "description, SQLite mode, tool selections, and workspace "
            "environment variables when accessible."
        ),
    )
    userspace_duplicate_copy_chats_default: bool = Field(
        default=DEFAULT_USERSPACE_DUPLICATE_COPY_CHATS,
        description="Default User Space duplication behavior for copying chat history.",
    )
    userspace_duplicate_copy_mounts_default: bool = Field(
        default=DEFAULT_USERSPACE_DUPLICATE_COPY_MOUNTS,
        description="Default User Space duplication behavior for copying workspace mounts.",
    )
    userspace_mount_sync_interval_seconds: int = Field(
        default=DEFAULT_USERSPACE_MOUNT_SYNC_INTERVAL_SECONDS,
        ge=1,
        le=2592000,
        description="Global default auto-sync interval in seconds for SSH and cloud workspace mounts.",
    )
    userspace_mount_sync_start_minute: Optional[int] = Field(
        default=None,
        ge=0,
        le=1439,
        description="Optional local minutes-after-midnight anchor for workspace mount auto-sync.",
    )
    userspace_mount_sync_timezone: Optional[str] = Field(
        default=None,
        description="IANA timezone used with userspace_mount_sync_start_minute.",
    )
    userspace_sqlite_import_max_bytes: int = Field(
        default=USERSPACE_SQLITE_IMPORT_DEFAULT_MAX_BYTES,
        ge=USERSPACE_SQLITE_IMPORT_MIN_BYTES,
        le=USERSPACE_SQLITE_IMPORT_MAX_BYTES,
        description="Maximum SQL dump upload size for User Space SQLite imports.",
    )
    userspace_primitive_upload_max_bytes: int = Field(
        default=USERSPACE_PRIMITIVE_UPLOAD_DEFAULT_MAX_BYTES,
        ge=USERSPACE_PRIMITIVE_UPLOAD_MIN_BYTES,
        le=USERSPACE_PRIMITIVE_UPLOAD_MAX_BYTES,
        description="Maximum upload size accepted by User Space platform primitives.",
    )
    userspace_primitive_archive_max_entries: int = Field(
        default=USERSPACE_PRIMITIVE_ARCHIVE_DEFAULT_MAX_ENTRIES,
        ge=USERSPACE_PRIMITIVE_ARCHIVE_MIN_ENTRIES,
        le=USERSPACE_PRIMITIVE_ARCHIVE_MAX_ENTRIES,
        description="Maximum number of files extracted from one User Space archive primitive request.",
    )
    userspace_code_index_enabled: bool = Field(
        default=DEFAULT_USERSPACE_CODE_INDEX_ENABLED,
        description="Enable automatic indexing of User Space workspace code.",
    )
    userspace_code_index_debounce_seconds: int = Field(
        default=DEFAULT_USERSPACE_CODE_INDEX_DEBOUNCE_SECONDS,
        ge=0,
        le=3600,
        description="Seconds to debounce User Space code index dirty-path processing after the most recent change.",
    )
    userspace_code_index_reconcile_interval_seconds: int = Field(
        default=DEFAULT_USERSPACE_CODE_INDEX_RECONCILE_INTERVAL_SECONDS,
        ge=10,
        le=86400,
        description="Seconds between background reconciliations of persisted User Space code index dirty paths.",
    )
    userspace_code_index_max_attempts: int = Field(
        default=DEFAULT_USERSPACE_CODE_INDEX_MAX_ATTEMPTS,
        ge=1,
        le=20,
        description="Maximum retry attempts for a failed User Space code index dirty path before it is ignored.",
    )
    userspace_code_index_max_concurrency: int = Field(
        default=DEFAULT_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
        ge=MIN_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
        le=MAX_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
        description="Maximum number of User Space workspace code index jobs that may run concurrently.",
    )
    userspace_exec_timeout_default_seconds: int = Field(
        default=USERSPACE_EXEC_TIMEOUT_DEFAULT_SECONDS,
        ge=1,
        le=USERSPACE_EXEC_TIMEOUT_HARD_CAP_SECONDS,
        description="Default timeout in seconds for User Space terminal commands.",
    )
    userspace_exec_timeout_max_seconds: int = Field(
        default=USERSPACE_EXEC_TIMEOUT_MAX_SECONDS,
        ge=USERSPACE_EXEC_TIMEOUT_MAX_FLOOR_SECONDS,
        le=USERSPACE_EXEC_TIMEOUT_HARD_CAP_SECONDS,
        description="Maximum timeout in seconds for User Space terminal commands.",
    )

    # Index Archive Extraction Limits
    archive_max_total_size_bytes: int = Field(
        default=ARCHIVE_MAX_TOTAL_SIZE_DEFAULT_BYTES,
        ge=ARCHIVE_MAX_TOTAL_SIZE_MIN_BYTES,
        le=ARCHIVE_MAX_TOTAL_SIZE_MAX_BYTES,
        description="Maximum uncompressed size of an uploaded index archive in bytes.",
    )
    archive_max_file_count: int = Field(
        default=ARCHIVE_MAX_FILE_COUNT_DEFAULT,
        ge=ARCHIVE_MAX_FILE_COUNT_MIN,
        le=ARCHIVE_MAX_FILE_COUNT_MAX,
        description="Maximum number of files extracted from an uploaded index archive.",
    )

    updated_at: Optional[datetime] = None

    @field_validator("userspace_preview_sandbox_flags", mode="before")
    @classmethod
    def _normalize_userspace_preview_sandbox_flags(cls, value: list[str] | tuple[str, ...] | None) -> list[str]:
        return normalize_userspace_preview_sandbox_flags(value)

    @model_validator(mode="after")
    def _validate_userspace_exec_timeout_pair(self) -> "AppSettings":
        if self.userspace_exec_timeout_default_seconds > self.userspace_exec_timeout_max_seconds:
            raise ValueError("userspace_exec_timeout_default_seconds must not exceed userspace_exec_timeout_max_seconds")
        return self

    def get_embedding_config_hash(self) -> str:
        """Generate a hash for current embedding provider+model+dimensions configuration."""
        if self.embedding_provider == BUILTIN_PROVIDER:
            return f"{BUILTIN_PROVIDER}:{BUILTIN_MODEL}:{BUILTIN_DIMENSION}"
        dims = self.embedding_dimensions or "default"
        base = f"{self.embedding_provider}:{self.embedding_model}:{dims}"
        if self.embedding_provider == "openai_compatible":
            endpoint = normalize_base_url(self.openai_compatible_base_url) if self.openai_compatible_base_url else ""
            return f"{base}:{endpoint}"
        return base

    def has_embedding_config_changed(self) -> bool:
        """Check if the embedding configuration has changed from what was indexed."""
        if self.embedding_config_hash is None:
            return False  # No previous config, nothing has changed
        return self.get_embedding_config_hash() != self.embedding_config_hash

    async def get_configuration_warnings(self, chunk_count: int = 0) -> List["ConfigurationWarning"]:
        """
        Generate warnings about potentially suboptimal configuration.

        Uses LiteLLM model data for intelligent dimension/model detection.

        Args:
            chunk_count: Total number of chunks across all indexes (for ivfflat tuning)

        Returns:
            List of configuration warnings
        """
        warnings: List["ConfigurationWarning"] = []

        # Encryption key mismatch is the most severe, actionable condition: if the
        # key changed or its file was lost (e.g. .data/.encryption_key deleted),
        # every stored secret silently decrypts to "". Surface it first so admins
        # can recover instead of chasing downstream "invalid API key" failures.
        from ragtime.core.encryption import (
            encryption_key_mismatch_detected,
            encryption_recovery_hint,
        )

        if encryption_key_mismatch_detected():
            warnings.append(
                ConfigurationWarning(
                    level="error",
                    category="encryption",
                    message=(
                        "Encrypted secrets are unavailable because the encryption key changed or is missing; model calls and data-source connections may fail."
                    ),
                    recommendation=encryption_recovery_hint(),
                )
            )
        else:
            # Proactive reminder: the key is healthy now, but if it is ever lost or
            # the environment is reset, every stored secret becomes unrecoverable.
            # Nudge admins to back the key up before that happens. Dismissible.
            warnings.append(
                ConfigurationWarning(
                    level="warning",
                    category="encryption_backup",
                    message=(
                        "Back up your encryption key. API keys and passwords are encrypted with "
                        "the instance encryption key; if that key is lost, these secrets cannot "
                        "be recovered."
                    ),
                    recommendation=("Run 'backup --include-secret' and store the backup safely. Dismiss this once the key is safely backed up."),
                )
            )

        if self.search_mode == "text":
            return warnings

        # pgvector's IVFFlat maximum dimension limit
        PGVECTOR_IVFFLAT_MAX_DIM = 2000

        # Check actual embedding dimension vs pgvector index limit
        # This is the authoritative check - we know the actual dimension in use
        if self.embedding_provider != "builtin" and self.embedding_dimension and self.embedding_dimension > PGVECTOR_IVFFLAT_MAX_DIM:
            warnings.append(
                ConfigurationWarning(
                    level="warning",
                    category="embedding",
                    message=f"Embedding dimension ({self.embedding_dimension}) exceeds "
                    f"pgvector's IVFFlat index limit ({PGVECTOR_IVFFLAT_MAX_DIM}). Using exact search.",
                    recommendation="Consider an embedding model with <=2000 dimensions for faster "
                    "indexed queries, especially for large datasets (>10k chunks).",
                )
            )
        elif self.embedding_provider != "builtin" and not self.embedding_dimension:
            model_dims = self.embedding_dimensions
            if model_dims and model_dims > PGVECTOR_IVFFLAT_MAX_DIM:
                warnings.append(
                    ConfigurationWarning(
                        level="info",
                        category="embedding",
                        message=f"{self.embedding_model} uses {model_dims} dimensions.",
                        recommendation=f"This exceeds pgvector's {PGVECTOR_IVFFLAT_MAX_DIM}-dim IVFFlat limit. Consider a smaller model for large datasets.",
                    )
                )

        # Check ivfflat_lists vs chunk count
        if chunk_count > 0 and self.ivfflat_lists:
            import math

            optimal_lists = int(math.sqrt(chunk_count))
            if self.ivfflat_lists < optimal_lists * 0.5 and chunk_count > 1000:
                warnings.append(
                    ConfigurationWarning(
                        level="info",
                        category="performance",
                        message=f"ivfflat_lists ({self.ivfflat_lists}) may be suboptimal for {chunk_count} chunks.",
                        recommendation=f"Consider increasing to ~{optimal_lists} for faster queries on large datasets.",
                    )
                )
            elif self.ivfflat_lists > optimal_lists * 3 and chunk_count < 10000:
                warnings.append(
                    ConfigurationWarning(
                        level="info",
                        category="performance",
                        message=f"ivfflat_lists ({self.ivfflat_lists}) is high for {chunk_count} chunks.",
                        recommendation=f"Consider reducing to ~{optimal_lists} for faster index building.",
                    )
                )

        # Check if MMR is disabled
        if not self.search_use_mmr:
            warnings.append(
                ConfigurationWarning(
                    level="info",
                    category="retrieval",
                    message="MMR (Max Marginal Relevance) is disabled.",
                    recommendation="Enable MMR (search_use_mmr=true) for more diverse search results and better answer quality.",
                )
            )

        return warnings


SettingsResponse = AppSettings


class EmbeddingStatus(BaseModel):
    """Status of embedding configuration compatibility."""

    current_provider: str
    current_model: str
    current_config_hash: str
    stored_config_hash: Optional[str] = None
    stored_dimension: Optional[int] = None
    has_mismatch: bool = False
    requires_reindex: bool = False
    state: Literal["idle", "loading", "ready", "unavailable", "disabled"] = "disabled"
    device: str | None = None
    message: str | None = None


class ConfigurationWarning(BaseModel):
    """A warning about potentially suboptimal configuration."""

    level: Literal["info", "warning", "error"] = Field(description="Severity level of the warning")
    category: str = Field(description="Category: embedding, indexing, performance")
    message: str = Field(description="Human-readable warning message")
    recommendation: Optional[str] = Field(default=None, description="Suggested action to resolve")


class MountProblem(BaseModel):
    """A reported mount failure in the Ragtime or runtime container."""

    container: Literal["ragtime", "runtime"] = Field(description="Container where the mount problem was observed")
    mount_point: str = Field(description="Mount path in the reporting container")
    fstype: str = Field(description="Filesystem type")
    source: str = Field(description="Redacted mount source")
    state: Literal["failed", "unresponsive"] = Field(description="Current mount failure state")
    error: Optional[str] = Field(default=None, description="Failure detail when available")
    failing_since: Optional[datetime] = Field(default=None, description="When the current failure streak began")


class MountHealthStatus(BaseModel):
    """Cached mount health across the Ragtime and runtime containers."""

    status: Literal["ok", "degraded", "unknown"] = Field(description="Overall mount health state")
    checked_at: Optional[datetime] = Field(default=None, description="When mount health was last checked")
    runtime_checked: bool = Field(description="Whether runtime container health was available")
    problems: List[MountProblem] = Field(description="Reported mount problems")


class IndexResourceJobStatus(BaseModel):
    """One admitted or waiting document indexing job in the resource snapshot."""

    job_id: str
    stage: Literal["loading", "chunking", "embedding", "finalizing", "index_loading"]
    state: Literal["running", "waiting"]
    reason: Literal[
        "none",
        "memory_headroom",
        "memory_budget",
        "cpu_capacity",
        "provider_limit",
        "user_limit",
        "memory_pressure",
        "metrics_unavailable",
    ]
    committed_bytes: int


class IndexResourceStatus(BaseModel):
    """Cached indexing resource-governor snapshot exposed to administrators."""

    sampled_at: datetime
    stale: bool
    memory_source: Literal["cgroup_v2", "cgroup_v1", "system", "unavailable"]
    system_available_bytes: Optional[int]
    container_limit_bytes: Optional[int]
    container_usage_bytes: Optional[int]
    application_rss_bytes: Optional[int]
    effective_budget_bytes: int
    committed_bytes: int
    effective_cpu_capacity: float
    event_loop_lag_ms: Optional[float]
    worker_limit: int
    worker_target: int
    workers_active: int
    workers_live: int
    active_jobs: int
    waiting_jobs: int
    limiting_reason: Literal[
        "none",
        "memory_headroom",
        "memory_budget",
        "cpu_capacity",
        "provider_limit",
        "user_limit",
        "memory_pressure",
        "metrics_unavailable",
    ]
    jobs: List[IndexResourceJobStatus]


class UpdateSettingsRequest(BaseModel):
    """Request to update application settings."""

    # Server branding
    server_name: Optional[str] = None
    default_theme_pack: Optional[str] = None
    authenticated_webgl_background_enabled: Optional[bool] = None
    openapi_model_prefix_enabled: Optional[bool] = None
    available_models_cache_enabled: Optional[bool] = None
    show_tool_card_footer_actions: Optional[bool] = None
    tool_skills_enabled: Optional[bool] = None
    chat_enabled: Optional[bool] = Field(default=None, description="Default Chat generation policy; explicit per-user overrides take precedence.")
    userspace_generation_enabled: Optional[bool] = Field(
        default=None,
        description="Default User Space generation policy; explicit per-user overrides take precedence.",
    )
    userspace_build_model: Optional[str] = None
    openrouter_credit_monitor_enabled: Optional[bool] = None
    openrouter_low_credit_threshold_usd: Optional[float] = Field(default=None, ge=0)
    openrouter_management_api_key: Optional[str] = None
    # Embedding settings
    search_mode: SearchMode | None = None
    embedding_provider: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_dimensions: Optional[int] = Field(default=None, ge=256, le=3072)
    ollama_protocol: Optional[str] = None
    ollama_host: Optional[str] = None
    ollama_port: Optional[int] = Field(default=None, ge=1, le=65535)
    ollama_base_url: Optional[str] = None
    llama_cpp_protocol: Optional[str] = None
    llama_cpp_host: Optional[str] = None
    llama_cpp_port: Optional[int] = Field(default=None, ge=1, le=65535)
    llama_cpp_base_url: Optional[str] = None
    lmstudio_protocol: Optional[str] = None
    lmstudio_host: Optional[str] = None
    lmstudio_port: Optional[int] = Field(default=None, ge=1, le=65535)
    lmstudio_base_url: Optional[str] = None
    lmstudio_api_key: Optional[str] = None
    omlx_protocol: Optional[str] = None
    omlx_host: Optional[str] = None
    omlx_port: Optional[int] = Field(default=None, ge=1, le=65535)
    omlx_base_url: Optional[str] = None
    omlx_api_key: Optional[str] = None
    # LLM settings
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_max_tokens: Optional[int] = Field(default=None, ge=1)
    image_payload_max_width: Optional[int] = Field(
        default=None,
        ge=320,
        le=4096,
    )
    image_payload_max_height: Optional[int] = Field(
        default=None,
        ge=240,
        le=4096,
    )
    image_payload_max_pixels: Optional[int] = Field(
        default=None,
        ge=76_800,
        le=8_000_000,
    )
    image_payload_max_bytes: Optional[int] = Field(
        default=None,
        ge=50_000,
        le=5_000_000,
    )
    llm_ollama_protocol: Optional[str] = None
    llm_ollama_host: Optional[str] = None
    llm_ollama_port: Optional[int] = Field(default=None, ge=1, le=65535)
    llm_ollama_base_url: Optional[str] = None
    llm_llama_cpp_protocol: Optional[str] = None
    llm_llama_cpp_host: Optional[str] = None
    llm_llama_cpp_port: Optional[int] = Field(default=None, ge=1, le=65535)
    llm_llama_cpp_base_url: Optional[str] = None
    llm_lmstudio_protocol: Optional[str] = None
    llm_lmstudio_host: Optional[str] = None
    llm_lmstudio_port: Optional[int] = Field(default=None, ge=1, le=65535)
    llm_lmstudio_base_url: Optional[str] = None
    llm_omlx_protocol: Optional[str] = None
    llm_omlx_host: Optional[str] = None
    llm_omlx_port: Optional[int] = Field(default=None, ge=1, le=65535)
    llm_omlx_base_url: Optional[str] = None
    openai_compatible_base_url: Optional[str] = None
    openai_compatible_api_key: Optional[str] = None
    openai_compatible_provider_name: Optional[str] = Field(default=None, max_length=80)
    openai_compatible_catalog_provider: Optional[str] = None
    openai_compatible_model_limits: Optional[Dict[str, ModelLimitOverride]] = None
    openai_api_key: Optional[str] = None
    openai_codex_access_token: Optional[str] = None
    openai_codex_refresh_token: Optional[str] = None
    openai_codex_token_expires_at: Optional[datetime] = None
    openai_codex_account_id: Optional[str] = None
    openai_codex_base_url: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    typesafe_api_key: Optional[str] = None
    github_models_api_token: Optional[str] = None
    github_copilot_access_token: Optional[str] = None
    github_copilot_refresh_token: Optional[str] = None
    github_copilot_token_expires_at: Optional[datetime] = None
    github_copilot_enterprise_url: Optional[str] = None
    github_copilot_base_url: Optional[str] = None
    include_copilot_third_party_models: Optional[bool] = None
    allowed_chat_models: Optional[List[str]] = None
    default_chat_model: Optional[str] = None
    allowed_openapi_models: Optional[List[str]] = None
    openapi_sync_chat_models: Optional[bool] = None

    @field_validator("openai_compatible_base_url")
    @classmethod
    def normalize_openai_compatible_base_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not value.strip():
            return ""
        try:
            return normalize_base_url(value)
        except CompatibleProviderError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("openai_compatible_provider_name", mode="before")
    @classmethod
    def normalize_openai_compatible_provider_name(cls, value: Optional[str]) -> Optional[str]:
        return str(value or "").strip() if value is not None else None

    @field_validator("openai_compatible_model_limits")
    @classmethod
    def normalize_openai_compatible_model_limits(cls, value: Optional[Dict[str, ModelLimitOverride]]) -> Optional[Dict[str, ModelLimitOverride]]:
        if value is None:
            return None
        return {str(model_id): override for model_id, override in value.items() if str(model_id)}

    max_iterations: Optional[int] = Field(default=None, ge=1, le=100)
    chat_compaction_threshold_percent: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Show the chat compact button once effective conversation context usage reaches this percentage.",
    )
    chat_auto_compaction_threshold_percent: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Automatically compact the conversation once effective context usage reaches this percentage. Set to 100 to disable auto-compaction.",
    )
    # Token optimization settings
    max_tool_output_chars: Optional[int] = Field(default=None, ge=0, le=100000)
    scratchpad_window_size: Optional[int] = Field(default=None, ge=0, le=100)
    # Legacy tool settings (for backward compatibility)
    enabled_tools: Optional[List[str]] = None
    odoo_container: Optional[str] = None
    postgres_container: Optional[str] = None
    postgres_host: Optional[str] = None
    postgres_port: Optional[int] = None
    postgres_user: Optional[str] = None
    postgres_password: Optional[str] = None
    postgres_database: Optional[str] = None
    max_query_results: Optional[int] = Field(default=None, ge=1, le=1000)
    query_timeout: Optional[int] = Field(default=None, ge=1, le=300)
    http_proxy_safe_timeout_seconds: Optional[int] = Field(
        default=None,
        ge=1,
        le=3600,
        description="Maximum seconds for synchronous HTTP handlers before returning an in-app timeout response.",
    )
    enable_write_ops: Optional[bool] = None
    # Export password policy
    export_password_min_length: Optional[int] = Field(
        default=None,
        ge=1,
        description="Minimum length for tool config export passwords.",
    )
    export_password_require_uppercase: Optional[bool] = Field(
        default=None,
        description="Require at least one uppercase letter in export passwords.",
    )
    export_password_require_lowercase: Optional[bool] = Field(
        default=None,
        description="Require at least one lowercase letter in export passwords.",
    )
    export_password_require_number: Optional[bool] = Field(
        default=None,
        description="Require at least one digit in export passwords.",
    )
    export_password_require_special: Optional[bool] = Field(
        default=None,
        description="Require at least one special (non-alphanumeric) character in export passwords.",
    )
    # Search configuration
    search_results_k: Optional[int] = Field(default=None, ge=1, le=100)
    aggregate_search: Optional[bool] = None
    faiss_search_concurrency_mode: Optional[FaissSearchConcurrencyMode] = Field(
        default=None,
        description="FAISS search admission mode: 'per_index' or 'global'.",
    )
    # Retrieval optimization
    search_use_mmr: Optional[bool] = Field(
        default=None,
        description="Use MMR (Maximal Marginal Relevance) for result diversity.",
    )
    search_mmr_lambda: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="MMR diversity vs relevance tradeoff (0=max diversity, 1=max relevance).",
    )
    context_token_budget: Optional[int] = Field(
        default=None,
        ge=0,
        le=32000,
        description="Max tokens for retrieved context sent to LLM. 0=unlimited.",
    )
    chat_attachment_token_budget: Optional[int] = Field(
        default=None,
        ge=0,
        description="Max combined extracted-text tokens from chat file attachments in one message. 0=unlimited.",
    )
    chunking_use_tokens: Optional[bool] = Field(
        default=None,
        description="Use token-based chunking instead of character-based.",
    )
    ivfflat_lists: Optional[int] = Field(
        default=None,
        ge=1,
        le=10000,
        description="Number of IVFFlat index lists for pgvector (tune for dataset size).",
    )
    # Performance / Memory configuration
    sequential_index_loading: Optional[bool] = None
    chunking_max_workers: Optional[int] = Field(
        default=None,
        ge=0,
        le=16,
        description="Aggregate chunking worker ceiling (0 = adaptive).",
    )
    chunking_max_batch_size: Optional[int] = Field(
        default=None,
        ge=0,
        le=500,
        description="Chunking batch ceiling (0 = adaptive).",
    )
    indexing_memory_budget_mb: Optional[IndexingMemoryBudgetMb] = Field(
        default=None,
        description="Indexing memory scheduling budget in MiB (0 = adaptive). Null does not select Auto.",
    )
    # API Tool Output configuration
    tool_output_mode: Optional[str] = Field(
        default=None,
        description="Tool output mode: 'default', 'show', 'hide', or 'auto'.",
    )
    # MCP configuration
    mcp_enabled: Optional[bool] = None
    mcp_default_route_auth: Optional[bool] = None
    mcp_default_route_auth_method: Optional[str] = Field(
        default=None,
        description="Authentication method for default MCP route: 'password', 'oauth2', or 'client_credentials'.",
    )
    mcp_default_route_password: Optional[str] = Field(
        default=None,
        description="Password for the default /mcp route. Set to empty string to clear. For 'client_credentials' mode, this is the client_secret.",
    )
    mcp_default_route_client_id: Optional[str] = Field(
        default=None,
        description="OAuth2 client_id for the default /mcp route (client_credentials grant). Set to empty string to clear.",
    )
    mcp_default_route_allowed_group: Optional[str] = Field(
        default=None,
        description="LDAP group DN required for OAuth2 access. Set to empty string to clear.",
    )
    # OCR configuration
    default_ocr_mode: Optional[str] = Field(
        default=None,
        description="Default OCR mode: 'disabled', 'tesseract', or 'vision'.",
    )
    default_ocr_provider: Optional[str] = Field(
        default=None,
        description="Default provider for semantic vision OCR.",
    )
    default_ocr_vision_model: Optional[str] = Field(
        default=None,
        description="Default vision-capable model for OCR.",
    )
    ocr_concurrency_limit: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Max concurrent Ollama vision OCR requests.",
    )
    ollama_embedding_timeout_seconds: Optional[int] = Field(
        default=None,
        ge=30,
        le=600,
        description="Per sub-batch timeout in seconds for Ollama embedding API calls.",
    )
    # User Space
    snapshot_retention_days: Optional[int] = Field(
        default=None,
        ge=0,
        description="Snapshot retention in days (0 = unlimited).",
    )
    snapshot_stale_branch_threshold: Optional[int] = Field(
        default=None,
        ge=0,
        le=500,
        description="Hide branches whose head is N+ commits behind the active head. 0 = show all.",
    )
    userspace_preview_sandbox_flags: Optional[List[str]] = Field(
        default=None,
        description=("Allowed iframe sandbox flags for User Space previews. Omit to keep the current setting."),
    )
    userspace_sqlite_import_max_bytes: Optional[int] = Field(
        default=None,
        ge=USERSPACE_SQLITE_IMPORT_MIN_BYTES,
        le=USERSPACE_SQLITE_IMPORT_MAX_BYTES,
        description="Maximum SQL dump upload size for User Space SQLite imports.",
    )
    userspace_primitive_upload_max_bytes: Optional[int] = Field(
        default=None,
        ge=USERSPACE_PRIMITIVE_UPLOAD_MIN_BYTES,
        le=USERSPACE_PRIMITIVE_UPLOAD_MAX_BYTES,
        description="Maximum upload size accepted by User Space platform primitives.",
    )
    userspace_primitive_archive_max_entries: Optional[int] = Field(
        default=None,
        ge=USERSPACE_PRIMITIVE_ARCHIVE_MIN_ENTRIES,
        le=USERSPACE_PRIMITIVE_ARCHIVE_MAX_ENTRIES,
        description="Maximum number of files extracted from one User Space archive primitive request.",
    )
    userspace_exec_timeout_default_seconds: Optional[int] = Field(
        default=None,
        ge=1,
        le=USERSPACE_EXEC_TIMEOUT_HARD_CAP_SECONDS,
        strict=True,
        description="Default timeout in seconds for User Space terminal commands.",
    )
    userspace_exec_timeout_max_seconds: Optional[int] = Field(
        default=None,
        ge=USERSPACE_EXEC_TIMEOUT_MAX_FLOOR_SECONDS,
        le=USERSPACE_EXEC_TIMEOUT_HARD_CAP_SECONDS,
        strict=True,
        description="Maximum timeout in seconds for User Space terminal commands.",
    )
    # Index Archive Extraction Limits
    archive_max_total_size_bytes: Optional[int] = Field(
        default=None,
        ge=ARCHIVE_MAX_TOTAL_SIZE_MIN_BYTES,
        le=ARCHIVE_MAX_TOTAL_SIZE_MAX_BYTES,
        description="Maximum uncompressed size of an uploaded index archive in bytes.",
    )
    archive_max_file_count: Optional[int] = Field(
        default=None,
        ge=ARCHIVE_MAX_FILE_COUNT_MIN,
        le=ARCHIVE_MAX_FILE_COUNT_MAX,
        description="Maximum number of files extracted from an uploaded index archive.",
    )
    userspace_duplicate_copy_files_default: Optional[bool] = Field(
        default=None,
        description="Default User Space duplication behavior for copying workspace files.",
    )
    userspace_duplicate_copy_metadata_default: Optional[bool] = Field(
        default=None,
        description="Default User Space duplication behavior for copying workspace metadata.",
    )
    userspace_duplicate_copy_chats_default: Optional[bool] = Field(
        default=None,
        description="Default User Space duplication behavior for copying chat history.",
    )
    userspace_duplicate_copy_mounts_default: Optional[bool] = Field(
        default=None,
        description="Default User Space duplication behavior for copying workspace mounts.",
    )
    userspace_mount_sync_interval_seconds: Optional[int] = Field(
        default=None,
        ge=1,
        le=2592000,
        description="Global default auto-sync interval in seconds for SSH and cloud workspace mounts.",
    )
    userspace_mount_sync_start_minute: Optional[int] = Field(
        default=None,
        ge=0,
        le=1439,
        description="Optional local minutes-after-midnight anchor for workspace mount auto-sync.",
    )
    userspace_mount_sync_timezone: Optional[str] = Field(
        default=None,
        description="IANA timezone used with userspace_mount_sync_start_minute.",
    )
    userspace_code_index_enabled: Optional[bool] = Field(
        default=None,
        description="Enable hidden per-workspace User Space code indexes.",
    )
    userspace_code_index_debounce_seconds: Optional[int] = Field(
        default=None,
        ge=0,
        le=3600,
        description="Seconds to debounce User Space code index dirty-path processing after the most recent change.",
    )
    userspace_code_index_reconcile_interval_seconds: Optional[int] = Field(
        default=None,
        ge=10,
        le=86400,
        description="Seconds between background reconciliations of persisted User Space code index dirty paths.",
    )
    userspace_code_index_max_attempts: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Maximum retry attempts for a failed User Space code index dirty path before it is ignored.",
    )
    userspace_code_index_max_concurrency: Optional[int] = Field(
        default=None,
        ge=MIN_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
        le=MAX_USERSPACE_CODE_INDEX_MAX_CONCURRENCY,
        description="Maximum number of User Space workspace code index jobs that may run concurrently.",
    )

    @field_validator("userspace_preview_sandbox_flags", mode="before")
    @classmethod
    def _validate_userspace_preview_sandbox_flags(cls, value: list[str] | tuple[str, ...] | None) -> list[str] | None:
        if value is None:
            return None
        return normalize_userspace_preview_sandbox_flags(value)


class UserSpacePreviewSandboxFlagOptionResponse(BaseModel):
    """Serialized sandbox capability metadata for the frontend."""

    value: str
    label: str
    description: str


class UserSpacePreviewSettingsResponse(BaseModel):
    """Public preview sandbox configuration for User Space iframes."""

    userspace_preview_sandbox_flags: List[str] = Field(
        default_factory=lambda: list(USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS),
        description="Allowed iframe sandbox flags for User Space previews.",
    )
    userspace_preview_sandbox_default_flags: List[str] = Field(
        default_factory=lambda: list(USERSPACE_PREVIEW_SANDBOX_DEFAULT_FLAGS),
        description="Default iframe sandbox flags for User Space previews.",
    )
    userspace_preview_sandbox_flag_options: List[UserSpacePreviewSandboxFlagOptionResponse] = Field(
        default_factory=lambda: [UserSpacePreviewSandboxFlagOptionResponse(**option) for option in USERSPACE_PREVIEW_SANDBOX_FLAG_OPTIONS],
        description="Canonical UI metadata for supported iframe sandbox flags.",
    )
    userspace_sqlite_import_max_bytes: int = Field(
        default=USERSPACE_SQLITE_IMPORT_DEFAULT_MAX_BYTES,
        ge=USERSPACE_SQLITE_IMPORT_MIN_BYTES,
        le=USERSPACE_SQLITE_IMPORT_MAX_BYTES,
        description="Maximum SQL dump upload size for User Space SQLite imports.",
    )
    userspace_primitive_upload_max_bytes: int = Field(
        default=USERSPACE_PRIMITIVE_UPLOAD_DEFAULT_MAX_BYTES,
        ge=USERSPACE_PRIMITIVE_UPLOAD_MIN_BYTES,
        le=USERSPACE_PRIMITIVE_UPLOAD_MAX_BYTES,
        description="Maximum upload size accepted by User Space platform primitives.",
    )
    userspace_primitive_archive_max_entries: int = Field(
        default=USERSPACE_PRIMITIVE_ARCHIVE_DEFAULT_MAX_ENTRIES,
        ge=USERSPACE_PRIMITIVE_ARCHIVE_MIN_ENTRIES,
        le=USERSPACE_PRIMITIVE_ARCHIVE_MAX_ENTRIES,
        description="Maximum number of files extracted from one User Space archive primitive request.",
    )


# -----------------------------------------------------------------------------
# Tool Configuration Models
# -----------------------------------------------------------------------------


class ToolType(str, Enum):
    """Type of tool connection."""

    POSTGRES = "postgres"
    MSSQL = "mssql"
    MYSQL = "mysql"
    INFLUXDB = "influxdb"
    ODOO_SHELL = "odoo_shell"
    SSH_SHELL = "ssh_shell"
    WINDOWS_SHELL = "windows_shell"
    FILESYSTEM_INDEXER = "filesystem_indexer"
    SOLIDWORKS_PDM = "solidworks_pdm"
    HTTP_API = "http_api"
    SOLIDWORKS = "solidworks"


# Tool types that support schema indexing (use for ToolType enum comparisons)
SCHEMA_INDEXER_CAPABLE_TOOL_TYPES = frozenset({ToolType.POSTGRES, ToolType.MSSQL, ToolType.MYSQL})
SHELL_TOOL_TYPES = frozenset({ToolType.ODOO_SHELL, ToolType.SSH_SHELL, ToolType.WINDOWS_SHELL})


class FilesystemMountType(str, Enum):
    """Mount type for filesystem indexer."""

    DOCKER_VOLUME = "docker_volume"  # Preferred - fastest, requires container config
    SMB = "smb"  # SMB/CIFS network share
    NFS = "nfs"  # NFS network mount
    LOCAL = "local"  # Direct local path


class PostgresConnectionConfig(BaseModel):
    """Connection configuration for PostgreSQL tool."""

    search_mode: SearchMode | None = None
    host: str = Field(default="", description="PostgreSQL host (leave empty for Docker)")
    port: int = Field(default=5432, ge=1, le=65535, description="PostgreSQL port")
    user: str = Field(default="", description="PostgreSQL username")
    password: str = Field(default="", description="PostgreSQL password")
    database: str = Field(default="", description="Database name")
    container: str = Field(default="", description="Docker container name (alternative to host)")
    docker_network: str = Field(
        default="",
        description="Docker network to connect ragtime to the PostgreSQL container's network",
    )
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Use SSH tunnel for database connection")
    ssh_tunnel_host: str = Field(default="", description="SSH server hostname for tunnel")
    ssh_tunnel_port: int = Field(default=22, ge=1, le=65535, description="SSH server port")
    ssh_tunnel_user: str = Field(default="", description="SSH username")
    ssh_tunnel_password: str = Field(default="", description="SSH password (if not using key)")
    ssh_tunnel_key_path: str = Field(default="", description="Path to SSH private key")
    ssh_tunnel_key_content: str = Field(default="", description="SSH private key content (preferred over path)")
    ssh_tunnel_key_passphrase: str = Field(default="", description="Passphrase for encrypted SSH key")
    ssh_tunnel_public_key: str = Field(default="", description="SSH public key for generated keypairs")
    # Schema indexing options
    schema_index_enabled: bool = Field(default=False, description="Enable automatic schema indexing")
    schema_index_interval_hours: int = Field(default=24, ge=0, le=168, description="Re-index schema every N hours")
    schema_index_start_minute: Optional[int] = Field(
        default=None, ge=0, le=1439, description="Optional local minutes-after-midnight anchor for schema re-indexing"
    )
    schema_index_timezone: Optional[str] = Field(default=None, description="IANA timezone used with schema_index_start_minute")
    last_schema_indexed_at: Optional[str] = Field(default=None, description="Timestamp of last schema indexing")
    schema_hash: Optional[str] = Field(default=None, description="Hash of last indexed schema")


class MssqlConnectionConfig(BaseModel):
    """Connection configuration for MSSQL/SQL Server tool."""

    search_mode: SearchMode | None = None
    host: str = Field(description="MSSQL server hostname or IP address")
    port: int = Field(default=1433, ge=1, le=65535, description="MSSQL port")
    user: str = Field(description="MSSQL username (e.g., 'sa' or 'domain\\user')")
    password: str = Field(description="MSSQL password")
    database: str = Field(description="Database name to connect to")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Use SSH tunnel for database connection")
    ssh_tunnel_host: str = Field(default="", description="SSH server hostname for tunnel")
    ssh_tunnel_port: int = Field(default=22, ge=1, le=65535, description="SSH server port")
    ssh_tunnel_user: str = Field(default="", description="SSH username")
    ssh_tunnel_password: str = Field(default="", description="SSH password (if not using key)")
    ssh_tunnel_key_path: str = Field(default="", description="Path to SSH private key")
    ssh_tunnel_key_content: str = Field(default="", description="SSH private key content (preferred over path)")
    ssh_tunnel_key_passphrase: str = Field(default="", description="Passphrase for encrypted SSH key")
    ssh_tunnel_public_key: str = Field(default="", description="SSH public key for generated keypairs")
    # Schema indexing options
    schema_index_enabled: bool = Field(default=False, description="Enable automatic schema indexing")
    schema_index_interval_hours: int = Field(default=24, ge=0, le=168, description="Re-index schema every N hours")
    schema_index_start_minute: Optional[int] = Field(
        default=None, ge=0, le=1439, description="Optional local minutes-after-midnight anchor for schema re-indexing"
    )
    schema_index_timezone: Optional[str] = Field(default=None, description="IANA timezone used with schema_index_start_minute")
    last_schema_indexed_at: Optional[str] = Field(default=None, description="Timestamp of last schema indexing")
    schema_hash: Optional[str] = Field(default=None, description="Hash of last indexed schema")


class MysqlConnectionConfig(BaseModel):
    """Connection configuration for MySQL/MariaDB tool."""

    search_mode: SearchMode | None = None
    host: str = Field(default="", description="MySQL/MariaDB server hostname or IP address")
    port: int = Field(default=3306, ge=1, le=65535, description="MySQL port")
    user: str = Field(default="", description="MySQL username")
    password: str = Field(default="", description="MySQL password")
    database: str = Field(default="", description="Database name to connect to")
    # Docker container mode (alternative to direct connection)
    container: str = Field(default="", description="Docker container name (alternative to host)")
    docker_network: str = Field(
        default="",
        description="Docker network to connect ragtime to the MySQL container's network",
    )
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Use SSH tunnel for database connection")
    ssh_tunnel_host: str = Field(default="", description="SSH server hostname for tunnel")
    ssh_tunnel_port: int = Field(default=22, ge=1, le=65535, description="SSH server port")
    ssh_tunnel_user: str = Field(default="", description="SSH username")
    ssh_tunnel_password: str = Field(default="", description="SSH password (if not using key)")
    ssh_tunnel_key_path: str = Field(default="", description="Path to SSH private key")
    ssh_tunnel_key_content: str = Field(default="", description="SSH private key content (preferred over path)")
    ssh_tunnel_key_passphrase: str = Field(default="", description="Passphrase for encrypted SSH key")
    ssh_tunnel_public_key: str = Field(default="", description="SSH public key for generated keypairs")
    # Schema indexing options
    schema_index_enabled: bool = Field(default=False, description="Enable automatic schema indexing")
    schema_index_interval_hours: int = Field(default=24, ge=0, le=168, description="Re-index schema every N hours")
    schema_index_start_minute: Optional[int] = Field(
        default=None, ge=0, le=1439, description="Optional local minutes-after-midnight anchor for schema re-indexing"
    )
    schema_index_timezone: Optional[str] = Field(default=None, description="IANA timezone used with schema_index_start_minute")
    last_schema_indexed_at: Optional[str] = Field(default=None, description="Timestamp of last schema indexing")
    schema_hash: Optional[str] = Field(default=None, description="Hash of last indexed schema")


class InfluxdbConnectionConfig(BaseModel):
    """Connection configuration for InfluxDB 2.x (Flux) tool."""

    host: str = Field(default="", description="InfluxDB server hostname or IP")
    port: int = Field(default=8086, ge=1, le=65535, description="InfluxDB port")
    use_https: bool = Field(
        default=False,
        description="Use HTTPS instead of HTTP for InfluxDB API",
    )
    token: str = Field(default="", description="InfluxDB API token")
    org: str = Field(default="", description="InfluxDB organization name or ID")
    bucket: str = Field(default="", description="Default bucket name")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Use SSH tunnel for InfluxDB connection")
    ssh_tunnel_host: str = Field(default="", description="SSH server hostname for tunnel")
    ssh_tunnel_port: int = Field(default=22, ge=1, le=65535, description="SSH server port")
    ssh_tunnel_user: str = Field(default="", description="SSH username")
    ssh_tunnel_password: str = Field(default="", description="SSH password (if not using key)")
    ssh_tunnel_key_path: str = Field(default="", description="Path to SSH private key")
    ssh_tunnel_key_content: str = Field(default="", description="SSH private key content (preferred over path)")
    ssh_tunnel_key_passphrase: str = Field(default="", description="Passphrase for encrypted SSH key")
    ssh_tunnel_public_key: str = Field(default="", description="SSH public key for generated keypairs")


class OdooShellConnectionConfig(BaseModel):
    """Connection configuration for Odoo shell tool."""

    # Connection mode: 'docker' or 'ssh'
    mode: str = Field(
        default="docker",
        description="Connection mode: 'docker' for container or 'ssh' for remote server",
    )
    # Docker mode fields
    container: str = Field(default="", description="Docker container name running Odoo")
    docker_network: str = Field(
        default="",
        description="Docker network to connect ragtime to the Odoo container's network",
    )
    # SSH mode fields
    ssh_host: str = Field(default="", description="SSH host for remote Odoo server")
    ssh_port: int = Field(default=22, ge=1, le=65535, description="SSH port")
    ssh_user: str = Field(default="", description="SSH username")
    ssh_key_path: str = Field(default="", description="Path to SSH private key (legacy)")
    ssh_key_content: str = Field(default="", description="SSH private key content (preferred)")
    ssh_public_key: str = Field(default="", description="SSH public key (for reference/copying)")
    ssh_key_passphrase: str = Field(default="", description="Passphrase for encrypted SSH key")
    ssh_password: str = Field(default="", description="SSH password (if not using key)")
    # Odoo-specific fields (used in both modes)
    database: str = Field(default="odoo", description="Odoo database name")
    odoo_bin_path: str = Field(
        default="",
        description="Path to odoo-bin or odoo command (e.g., '/var/odoo/venv/bin/python3 /var/odoo/src/odoo-bin')",
    )
    config_path: str = Field(default="", description="Path to odoo.conf (leave empty for defaults)")
    working_directory: str = Field(default="", description="Working directory to cd into before running Odoo shell")
    run_as_user: str = Field(
        default="",
        description="User to run Odoo shell as (e.g., 'odoo' for sudo -u odoo)",
    )


class SSHShellConnectionConfig(BaseModel):
    """Connection configuration for SSH shell tool."""

    host: str = Field(description="SSH host")
    port: int = Field(default=22, ge=1, le=65535, description="SSH port")
    user: str = Field(description="SSH username")
    key_path: Optional[str] = Field(default=None, description="Path to SSH private key (legacy)")
    key_content: Optional[str] = Field(default=None, description="SSH private key content (preferred)")
    public_key: Optional[str] = Field(default=None, description="SSH public key (for reference/copying)")
    key_passphrase: Optional[str] = Field(default=None, description="Passphrase for encrypted SSH key")
    password: Optional[str] = Field(default=None, description="SSH password (if not using key)")
    command_prefix: str = Field(
        default="",
        description="Command prefix (e.g., 'cd /app && ' or 'source venv/bin/activate && ')",
    )


class SolidworksPdmLinkConfig(BaseModel):
    pdm_tool_id: str = Field(min_length=1, max_length=128)
    allow_write: bool = False
    approved_folders: list[str] = Field(default_factory=list)

    @field_validator("approved_folders")
    @classmethod
    def _validate_approved_folders(cls, values: list[str]) -> list[str]:
        from ragtime.solidworks.linking import validate_approved_folders

        return validate_approved_folders(values)


class SolidworksConnectionConfig(SSHShellConnectionConfig):
    """Connection configuration for a SolidWorks agent over SSH."""

    pairing_id: str | None = Field(default=None, description="Remote client pairing ID")
    transport: str | None = Field(default=None, description="Remote client transport")
    host_keys: list[str] | None = Field(default=None, description="Trusted SSH host keys")
    solidworks_version: int | None = Field(default=None, ge=2022, le=2035, description="SolidWorks release year, or newest installed")
    instance_mode: Literal["background", "attach"] = Field(default="background", description="SolidWorks instance mode")
    max_instances: int = Field(default=1, ge=1, le=4, description="Maximum background instances")
    idle_shutdown_seconds: int = Field(default=900, ge=60, le=86400, description="Background instance idle shutdown time in seconds")
    allow_scripts: bool = False
    pdm_links: list[SolidworksPdmLinkConfig] = Field(default_factory=list, max_length=10)
    auto_update_host: bool = Field(default=True, description="Update the SolidWorks agent automatically when it is idle")

    @model_validator(mode="before")
    @classmethod
    def _convert_legacy_pdm_link(cls, data):
        if not isinstance(data, dict):
            return data
        data = data.copy()
        if "pdm_links" not in data:
            tool_id = data.get("pdm_tool_id")
            if tool_id:
                data["pdm_links"] = [
                    {
                        "pdm_tool_id": tool_id,
                        "allow_write": bool(data.get("pdm_allow_write", False)),
                        "approved_folders": data.get("pdm_approved_folders") or [],
                    }
                ]
            elif data.get("pdm_approved_folders"):
                raise ValueError("Approved folders need a linked PDM tool.")
            else:
                data["pdm_links"] = []
        for key in ("pdm_tool_id", "pdm_approved_folders", "pdm_allow_write"):
            data.pop(key, None)
        return data

    @field_validator("pdm_links")
    @classmethod
    def _validate_pdm_links(cls, links: list[SolidworksPdmLinkConfig]) -> list[SolidworksPdmLinkConfig]:
        ids = [link.pdm_tool_id for link in links]
        if len(ids) != len(set(ids)):
            raise ValueError("Linked PDM tool IDs must be unique.")
        return links


class FilesystemConnectionConfig(BaseModel):
    """Connection configuration for filesystem indexer tool."""

    search_mode: SearchMode | None = None
    # Mount configuration
    mount_type: FilesystemMountType = Field(
        default=FilesystemMountType.DOCKER_VOLUME,
        description="How to access the filesystem (docker_volume recommended)",
    )
    base_path: str = Field(description="Base path to index (e.g., /mnt/data for docker volume, //server/share for SMB)")

    # Docker volume settings (when mount_type is docker_volume)
    volume_name: str = Field(
        default="",
        description="Docker volume name (for display purposes - actual mount handled in docker-compose)",
    )

    # SMB settings (when mount_type is smb)
    smb_host: str = Field(default="", description="SMB server hostname/IP")
    smb_share: str = Field(default="", description="SMB share name")
    smb_user: str = Field(default="", description="SMB username")
    smb_password: str = Field(default="", description="SMB password")
    smb_domain: str = Field(default="", description="SMB domain (optional)")

    # NFS settings (when mount_type is nfs)
    nfs_host: str = Field(default="", description="NFS server hostname/IP")
    nfs_export: str = Field(default="", description="NFS export path")
    nfs_options: str = Field(default="ro,noatime", description="NFS mount options")

    # Indexing configuration
    index_name: str = Field(description="Name for this index (used in embeddings table)")
    file_patterns: List[str] = Field(
        default=["**/*"],
        description="Glob patterns for files to include (default: **/* matches all files)",
    )
    exclude_patterns: List[str] = Field(
        default=[
            "**/node_modules/**",
            "**/__pycache__/**",
            "**/venv/**",
            "**/.git/**",
        ],
        description="Glob patterns for files/dirs to exclude",
    )
    recursive: bool = Field(default=True, description="Recursively index subdirectories")
    chunk_size: int = Field(default=1000, ge=100, le=4000, description="Chunk size for text splitting")
    chunk_overlap: int = Field(default=200, ge=0, le=1000, description="Overlap between chunks")

    # Vector store backend selection
    vector_store_type: VectorStoreType = Field(
        default=VectorStoreType.PGVECTOR,
        description="Vector store backend: 'pgvector' (PostgreSQL, persistent) or 'faiss' (in-memory, loaded at startup)",
    )

    # Safety limits
    max_file_size_mb: int = Field(default=10, ge=1, le=100, description="Maximum file size to index (MB)")
    max_total_files: int = Field(default=10000, ge=1, le=100000, description="Maximum total files to index")
    ocr_mode: OcrMode = Field(
        default=OcrMode.DISABLED,
        description="OCR mode: 'disabled' (skip images), 'tesseract' (fast traditional OCR), or 'vision' (semantic OCR with multimodal model)",
    )
    ocr_provider: Optional[OcrProvider] = Field(
        default=None,
        description="Provider for semantic vision OCR. Defaults to global OCR provider when omitted.",
    )
    ocr_vision_model: Optional[str] = Field(
        default=None,
        description="Vision-capable model for OCR. Required when ocr_mode is 'vision'.",
    )

    # Re-indexing schedule
    reindex_interval_hours: int = Field(
        default=24,
        ge=0,
        le=8760,  # Max 1 year
        description="Hours between automatic re-indexing (0 = manual only)",
    )
    reindex_start_minute: Optional[int] = Field(
        default=None,
        ge=0,
        le=1439,
        description="Optional local minutes-after-midnight anchor for automatic filesystem re-indexing.",
    )
    reindex_timezone: Optional[str] = Field(
        default=None,
        description="IANA timezone used with reindex_start_minute.",
    )
    last_indexed_at: Optional[datetime] = Field(default=None, description="Timestamp of last completed index")


class FilesystemIndexStatus(str, Enum):
    """Status of a filesystem indexing job."""

    PENDING = "pending"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FilesystemIndexJob(BaseModel):
    """A filesystem indexing job."""

    id: str
    tool_config_id: str
    status: FilesystemIndexStatus = FilesystemIndexStatus.PENDING
    index_name: str

    # Progress tracking
    total_files: int = 0
    processed_files: int = 0
    skipped_files: int = 0  # Unchanged files (incremental)
    total_chunks: int = 0
    processed_chunks: int = 0
    error_message: Optional[str] = None
    warnings: IndexingWarnings = Field(default_factory=IndexingWarnings)
    cancel_requested: bool = False

    # File collection progress (for slow network filesystems)
    files_scanned: int = 0  # Files found during collection phase
    dirs_scanned: int = 0  # Directories scanned during collection
    current_directory: Optional[str] = None  # Current directory being scanned

    # Timing
    created_at: datetime = Field(default_factory=utc_now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def progress_percent(self) -> float:
        if self.total_files == 0:
            return 0.0
        return ((self.processed_files + self.skipped_files) / self.total_files) * 100


class FilesystemFileMetadata(BaseModel):
    """Metadata for a file in the filesystem index."""

    id: Optional[str] = None
    index_name: str
    file_path: str  # Relative path within the mount
    file_hash: str  # SHA-256 for change detection
    file_size: int
    mime_type: Optional[str] = None
    chunk_count: int = 0
    last_indexed: datetime = Field(default_factory=utc_now)


class FilesystemIndexJobResponse(BaseModel):
    """Response for filesystem index job status."""

    id: str
    tool_config_id: str
    status: FilesystemIndexStatus
    index_name: str
    progress_percent: float
    total_files: int
    processed_files: int
    skipped_files: int
    total_chunks: int
    processed_chunks: int
    error_message: Optional[str] = None
    warnings: IndexingWarnings = Field(default_factory=IndexingWarnings)
    cancel_requested: bool = False
    # Collection phase progress (for slow network filesystems)
    files_scanned: int = 0
    dirs_scanned: int = 0
    current_directory: Optional[str] = None
    # Timing
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class SearchRebuildRequest(BaseModel):
    """Changing an existing search policy requires explicit full adoption."""

    search_mode: SearchMode | None = None
    adopt_search_settings: bool = False
    full_reindex: bool = False

    @model_validator(mode="after")
    def validate_adoption(self) -> "SearchRebuildRequest":
        if self.adopt_search_settings and (not self.full_reindex or not self.search_mode):
            raise ValueError("Adopting search settings requires full_reindex and search_mode")
        return self


class TriggerFilesystemIndexRequest(SearchRebuildRequest):
    """Request to trigger filesystem indexing for a tool config."""

    full_reindex: bool = Field(
        default=False,
        description="If true, re-index all files regardless of change detection",
    )


class FilesystemAnalysisStatus(str, Enum):
    """Status of a filesystem analysis job."""

    PENDING = "pending"
    SCANNING = "scanning"
    ANALYZING = "analyzing"
    COMPLETED = "completed"
    FAILED = "failed"


class FilesystemAnalysisJob(BaseModel):
    """A filesystem analysis job for progress tracking."""

    id: str
    tool_config_id: str
    status: FilesystemAnalysisStatus = FilesystemAnalysisStatus.PENDING

    # Progress tracking
    files_scanned: int = 0
    total_dirs_to_scan: int = 0
    dirs_scanned: int = 0
    current_directory: str = ""
    error_message: Optional[str] = None

    # Timing
    created_at: datetime = Field(default_factory=utc_now)
    completed_at: Optional[datetime] = None

    @property
    def progress_percent(self) -> float:
        if self.total_dirs_to_scan == 0:
            return 0.0
        return (self.dirs_scanned / self.total_dirs_to_scan) * 100


class FilesystemAnalysisResult(BaseModel):
    """Results from pre-indexing filesystem analysis."""

    # Overall stats
    total_files: int = Field(description="Total number of files found")
    total_size_bytes: int = Field(description="Total size in bytes")
    total_size_mb: float = Field(description="Total size in megabytes")
    estimated_chunks: int = Field(description="Estimated total chunks (based on chunk_size)")
    estimated_index_size_mb: float = Field(description="Estimated pgvector index size in MB")

    # Breakdown by file type
    file_type_stats: List[FileTypeStats] = Field(default_factory=list, description="Stats broken down by file extension")

    # Suggested exclusions
    suggested_exclusions: List[str] = Field(
        default_factory=list,
        description="Suggested glob patterns to add to exclude_patterns",
    )

    # Warnings/recommendations
    warnings: List[str] = Field(default_factory=list, description="Warnings about potential issues")

    # Config used for analysis
    chunk_size: int = Field(description="Chunk size used for estimation")
    chunk_overlap: int = Field(description="Chunk overlap used for estimation")

    # Analysis metadata
    analysis_duration_seconds: float = Field(default=0.0, description="Time taken to complete analysis")
    directories_scanned: int = Field(default=0, description="Number of directories scanned")


class FilesystemAnalysisJobResponse(BaseModel):
    """Response for filesystem analysis job status (polling)."""

    id: str
    tool_config_id: str
    status: FilesystemAnalysisStatus
    progress_percent: float
    files_scanned: int
    dirs_scanned: int
    total_dirs_to_scan: int
    current_directory: str = ""
    error_message: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    result: Optional[FilesystemAnalysisResult] = None


class WorkspaceCodeIndexJobStatus(str, Enum):
    """Status of a hidden User Space workspace code indexing job."""

    PENDING = "pending"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkspaceCodeIndexJobPhase(str, Enum):
    """Granular phase of a hidden User Space workspace code indexing job."""

    COLLECTING = "collecting"
    LOADING_FILES = "loading_files"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING_SYMBOLS = "indexing_symbols"
    FINALIZING = "finalizing"


class WorkspaceCodeIndexJobResponse(BaseModel):
    """Response for a hidden workspace code indexing job."""

    id: str
    workspace_id: str
    workspace_name: str
    index_name: str
    status: WorkspaceCodeIndexJobStatus
    phase: WorkspaceCodeIndexJobPhase = WorkspaceCodeIndexJobPhase.COLLECTING
    total_files: int = 0
    processed_files: int = 0
    total_chunks: int = 0
    processed_chunks: int = 0
    current_file: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    waiting_for_job_id: Optional[str] = None
    cancel_requested: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def progress_percent(self) -> float:
        """Phase-aware progress for User Space code indexing jobs."""
        if self.status == WorkspaceCodeIndexJobStatus.COMPLETED:
            return 100.0
        if self.status in (
            WorkspaceCodeIndexJobStatus.PENDING,
            WorkspaceCodeIndexJobStatus.FAILED,
            WorkspaceCodeIndexJobStatus.CANCELLED,
        ):
            return 0.0
        if self.phase == WorkspaceCodeIndexJobPhase.COLLECTING:
            return 0.0
        if self.phase == WorkspaceCodeIndexJobPhase.LOADING_FILES:
            if self.total_files > 0:
                return (self.processed_files / self.total_files) * 70.0
            return 0.0
        if self.phase == WorkspaceCodeIndexJobPhase.CHUNKING:
            return 75.0
        if self.phase == WorkspaceCodeIndexJobPhase.EMBEDDING:
            if self.total_chunks > 0:
                return min(99.0, 80.0 + (self.processed_chunks / self.total_chunks) * 19.0)
            return 80.0
        if self.phase == WorkspaceCodeIndexJobPhase.INDEXING_SYMBOLS:
            return 98.0
        if self.phase == WorkspaceCodeIndexJobPhase.FINALIZING:
            return 99.0
        return 0.0


class ToolGroup(BaseModel):
    """A named group (folder) of tool configs."""

    id: Optional[str] = None
    name: str = Field(description="Group display name")
    description: str = Field(default="", description="Optional description")
    sort_order: int = Field(default=0, description="Display ordering")
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ToolConfig(BaseModel):
    """Configuration for a tool instance."""

    id: Optional[str] = None
    access_summary: Optional[AccessSummaryMode] = Field(default=None, description="Summary of the tool access policy")
    name: str = Field(description="User-friendly name for this tool instance")
    tool_type: ToolType = Field(description="Type of tool")
    group_id: Optional[str] = Field(default=None, description="Tool group ID")
    group_name: Optional[str] = Field(default=None, description="Tool group name (read-only)")
    pdm_link: Optional[dict] = Field(default=None, description="Computed linked PDM tool metadata")
    pdm_links: Optional[list[dict]] = Field(default=None, description="Computed linked PDM tools metadata")
    solidworks_host_update: Optional[dict] = Field(default=None, description="Computed SolidWorks agent auto-update state")
    tunnel_client: Optional[dict] = Field(default=None, description="Computed tunnel client version state")
    enabled: bool = Field(default=True, description="Whether this tool is enabled")
    description: str = Field(
        default="",
        description="Description for RAG context - this is presented to the model to explain what this tool is for",
    )
    connection_config: dict = Field(description="Connection configuration (structure depends on tool_type)")
    max_results: int = Field(default=100, ge=1, le=1000, description="Maximum results per query")
    timeout_max_seconds: int = Field(
        default=300,
        ge=0,
        le=86400,
        description="Tool timeout limit in seconds (0 = unlimited)",
    )
    allow_write: bool = Field(default=False, description="Allow write operations")
    sort_order: int = Field(default=0, description="Display order within group or ungrouped list")

    disabled_reason: Optional[str] = Field(default=None, description="Reason why the tool is disabled (runtime check)")

    # Transient credential health metadata: names of connection_config fields that
    # are encrypted but could not be decrypted with the active server key. Values
    # are never exposed; only field names are returned so admins can clear and
    # re-enter those credentials.
    undecryptable_fields: List[str] = Field(default_factory=list, description="Names of encrypted credential fields that failed decryption")
    configured_secret_fields: List[str] = Field(
        default_factory=list,
        description="Names of configured HTTP API secret fields",
    )

    # Test results
    last_test_at: Optional[datetime] = None
    last_test_result: Optional[bool] = None
    last_test_error: Optional[str] = None

    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _normalize_http_api_connection_config(self) -> "ToolConfig":
        if self.tool_type == ToolType.HTTP_API:
            self.connection_config = sanitize_persisted_http_api_connection_config(self.connection_config)
        return self

    @field_serializer("connection_config", when_used="json")
    def _serialize_connection_config(self, value: dict) -> dict:
        if self.tool_type != ToolType.HTTP_API:
            return value
        secret_paths = set(self.configured_secret_fields) if self.configured_secret_fields else None
        return redact_http_api_connection_config(value, secret_paths=secret_paths)


class CreateToolConfigRequest(BaseModel):
    """Request to create a new tool configuration."""

    name: str = Field(description="User-friendly name for this tool instance")
    tool_type: ToolType = Field(description="Type of tool")
    enabled: bool = Field(default=True, description="Create the tool disabled when false (setup drafts)")
    description: str = Field(default="", description="Description for RAG context")
    connection_config: dict = Field(description="Connection configuration")
    max_results: int = Field(default=100, ge=1, le=1000)
    timeout_max_seconds: int = Field(default=300, ge=0, le=86400)
    allow_write: bool = Field(default=False)
    group_id: Optional[str] = Field(default=None, description="Tool group ID")
    skip_indexing: bool = Field(
        default=False,
        description="Skip auto-indexing for filesystem tools (e.g. mount-only use)",
    )


class UpdateToolConfigRequest(BaseModel):
    """Request to update an existing tool configuration."""

    name: Optional[str] = None
    enabled: Optional[bool] = None
    description: Optional[str] = None
    connection_config: Optional[dict] = None
    max_results: Optional[int] = Field(default=None, ge=1, le=1000)
    timeout_max_seconds: Optional[int] = Field(default=None, ge=0, le=86400)
    allow_write: Optional[bool] = None
    sort_order: Optional[int] = Field(default=None, description="Display order within group or ungrouped list")
    group_id: Optional[str] = Field(default=None, description="Tool group ID (use empty string to ungroup)")


ToolAccessLevel = Literal["deny", "read", "read_write"]
IndexAccessLevel = Literal["deny", "read"]


class ToolAccessEntryUpdate(BaseModel):
    """Request-direction tool access row for one principal."""

    principal_id: str = Field(description="User id or auth group id")
    chat_access: ToolAccessLevel | None = Field(default=None, description="Chat access level; null inherits the default policy")
    workspace_access: ToolAccessLevel | None = Field(default=None, description="Workspace access level; null inherits the default policy")
    mcp_access: ToolAccessLevel | None = Field(default=None, description="MCP access level; null inherits the default policy")


class ToolAccessEntry(ToolAccessEntryUpdate):
    """Response-direction tool access row with display metadata."""

    display_name: str | None = Field(default=None, description="Display label for the user or auth group")
    principal_detail: str | None = Field(default=None, description="Secondary principal detail such as username or provider")
    member_count: int | None = Field(default=None, description="Number of group members")
    orphaned: bool = Field(default=False, description="True when the principal is missing or has no active memberships")


class ToolAccessPolicyResponse(BaseModel):
    """Admin-facing tool ACL payload."""

    tool_id: str
    default_chat_access: ToolAccessLevel
    default_workspace_access: ToolAccessLevel
    default_mcp_access: ToolAccessLevel = "deny"
    users: list[ToolAccessEntry] = Field(default_factory=list)
    groups: list[ToolAccessEntry] = Field(default_factory=list)


class ToolAccessPolicyUpdateRequest(BaseModel):
    """Replace-all admin tool ACL update payload."""

    default_chat_access: ToolAccessLevel
    default_workspace_access: ToolAccessLevel
    default_mcp_access: ToolAccessLevel | None = None
    users: list[ToolAccessEntryUpdate] = Field(default_factory=list)
    groups: list[ToolAccessEntryUpdate] = Field(default_factory=list)


class IndexAccessEntryUpdate(BaseModel):
    """Request-direction document index access row."""

    principal_id: str = Field(description="User id or auth group id")
    chat_access: IndexAccessLevel | None = Field(default=None, description="Chat access level; null inherits the default policy")
    workspace_access: IndexAccessLevel | None = Field(default=None, description="Workspace access level; null inherits the default policy")
    mcp_access: IndexAccessLevel | None = Field(default=None, description="MCP access level; null inherits the default policy")


class IndexAccessEntry(IndexAccessEntryUpdate):
    """Response-direction index access row with display metadata."""

    display_name: str | None = Field(default=None, description="Display label for the user or auth group")
    principal_detail: str | None = Field(default=None, description="Secondary principal detail such as username or provider")
    member_count: int | None = Field(default=None, description="Number of group members")
    orphaned: bool = Field(default=False, description="True when the principal is missing or has no active memberships")


class IndexAccessPolicyResponse(BaseModel):
    """Admin-facing document index ACL."""

    index_id: str
    index_name: str
    default_chat_access: IndexAccessLevel
    default_workspace_access: IndexAccessLevel
    default_mcp_access: IndexAccessLevel = "deny"
    users: list[IndexAccessEntry] = Field(default_factory=list)
    groups: list[IndexAccessEntry] = Field(default_factory=list)


class IndexAccessPolicyUpdateRequest(BaseModel):
    """Replace-all document index ACL update."""

    default_chat_access: IndexAccessLevel
    default_workspace_access: IndexAccessLevel
    default_mcp_access: IndexAccessLevel = "deny"
    users: list[IndexAccessEntryUpdate] = Field(default_factory=list)
    groups: list[IndexAccessEntryUpdate] = Field(default_factory=list)


class AccessPolicyPreviewDraft(BaseModel):
    """Unsaved access policy to evaluate."""

    default_chat_access: ToolAccessLevel
    default_workspace_access: ToolAccessLevel
    default_mcp_access: ToolAccessLevel = "deny"
    users: list[ToolAccessEntryUpdate] = Field(default_factory=list)
    groups: list[ToolAccessEntryUpdate] = Field(default_factory=list)


class AccessPolicyPreviewRequest(BaseModel):
    """Subject and unsaved policy for access preview."""

    subject_kind: Literal["user", "shared_credential"] = "user"
    user_id: str | None = None
    policy: AccessPolicyPreviewDraft

    @model_validator(mode="after")
    def validate_subject(self) -> "AccessPolicyPreviewRequest":
        if self.subject_kind == "user" and not self.user_id:
            raise ValueError("user_id is required for a user subject")
        if self.subject_kind == "shared_credential" and self.user_id is not None:
            raise ValueError("user_id must be absent for a shared credential")
        return self


class AccessPolicyPreviewRuleMatch(BaseModel):
    """A principal rule involved in a preview result."""

    principal_kind: Literal["user", "group"]
    principal_id: str
    display_name: str
    provider: str | None = None
    level: ToolAccessLevel


class AccessPolicyPreviewSurfaceResult(BaseModel):
    """Effective access and provenance for one surface."""

    effective_level: Literal["deny", "read", "read_write", "not_applicable"]
    source: Literal["admin", "shared_credential_default", "not_applicable", "explicit_deny", "explicit_grant", "default"]
    default_level: ToolAccessLevel
    write_disabled_on_tool: bool = False
    winning_rules: list[AccessPolicyPreviewRuleMatch] = Field(default_factory=list)
    overridden_rules: list[AccessPolicyPreviewRuleMatch] = Field(default_factory=list)


class AccessPolicyPreviewResponse(BaseModel):
    """Preview results across all surfaces."""

    subject_kind: Literal["user", "shared_credential"]
    user_id: str | None = None
    is_admin: bool = False
    supports_write: bool = True
    chat: AccessPolicyPreviewSurfaceResult
    workspace: AccessPolicyPreviewSurfaceResult
    mcp: AccessPolicyPreviewSurfaceResult


class ReorderToolsRequest(BaseModel):
    """Request to bulk-reorder tool configs."""

    tool_ids: list[str] = Field(description="Tool IDs in the desired display order; sort_order is assigned as index * 100")


class ReorderToolGroupsRequest(BaseModel):
    """Request to bulk-reorder tool groups."""

    group_ids: list[str] = Field(description="Every tool group ID exactly once, in display order; sort_order = index * 100")


class CreateToolGroupRequest(BaseModel):
    """Request to create a tool group."""

    name: str = Field(min_length=1, max_length=120, description="Group display name")
    description: str = Field(default="", max_length=500)
    sort_order: int = Field(default=0)


class UpdateToolGroupRequest(BaseModel):
    """Request to update a tool group."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    sort_order: Optional[int] = None


class ToolTestRequest(BaseModel):
    """Request to test a tool connection."""

    tool_type: ToolType = Field(description="Type of tool to test")
    connection_config: dict = Field(description="Connection configuration to test")


class PostgresDiscoverRequest(BaseModel):
    """Request to discover databases on a PostgreSQL server."""

    host: str = Field(description="PostgreSQL server hostname or IP")
    port: int = Field(default=5432, description="PostgreSQL server port")
    user: str = Field(description="PostgreSQL username")
    password: str = Field(description="PostgreSQL password")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Whether to use SSH tunnel")
    ssh_tunnel_host: Optional[str] = Field(default=None, description="SSH server hostname")
    ssh_tunnel_port: int = Field(default=22, description="SSH server port")
    ssh_tunnel_user: Optional[str] = Field(default=None, description="SSH username")
    ssh_tunnel_password: Optional[str] = Field(default=None, description="SSH password")
    ssh_tunnel_key_path: Optional[str] = Field(default=None, description="Path to SSH private key")
    ssh_tunnel_key_content: Optional[str] = Field(default=None, description="SSH private key content")
    ssh_tunnel_key_passphrase: Optional[str] = Field(default=None, description="SSH key passphrase")


class DatabaseDiscoverOption(BaseModel):
    """Discovered database entry with access status."""

    name: str = Field(description="Database name")
    accessible: bool = Field(
        default=True,
        description=("Whether the provided credentials can open/query this database"),
    )
    access_error: Optional[str] = Field(
        default=None,
        description="Optional reason when the database is discovered but not accessible",
    )


class PostgresDiscoverResponse(BaseModel):
    """Response from PostgreSQL database discovery."""

    success: bool = Field(description="Whether discovery succeeded")
    databases: List[str] = Field(default_factory=list, description="List of discovered database names")
    database_options: List[DatabaseDiscoverOption] = Field(
        default_factory=list,
        description=("Discovered databases with per-database access metadata. `databases` remains the list of accessible names for backwards compatibility."),
    )
    error: Optional[str] = Field(default=None, description="Error message if discovery failed")


class MssqlDiscoverRequest(BaseModel):
    """Request to discover databases on an MSSQL server."""

    host: str = Field(description="SQL Server hostname or IP")
    port: int = Field(default=1433, description="SQL Server port")
    user: str = Field(description="SQL Server username")
    password: str = Field(description="SQL Server password")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Whether to use SSH tunnel")
    ssh_tunnel_host: Optional[str] = Field(default=None, description="SSH server hostname")
    ssh_tunnel_port: int = Field(default=22, description="SSH server port")
    ssh_tunnel_user: Optional[str] = Field(default=None, description="SSH username")
    ssh_tunnel_password: Optional[str] = Field(default=None, description="SSH password")
    ssh_tunnel_key_path: Optional[str] = Field(default=None, description="Path to SSH private key")
    ssh_tunnel_key_content: Optional[str] = Field(default=None, description="SSH private key content")
    ssh_tunnel_key_passphrase: Optional[str] = Field(default=None, description="SSH key passphrase")


class MssqlDiscoverResponse(BaseModel):
    """Response from MSSQL database discovery."""

    success: bool = Field(description="Whether discovery succeeded")
    databases: List[str] = Field(default_factory=list, description="List of discovered database names")
    database_options: List[DatabaseDiscoverOption] = Field(
        default_factory=list,
        description=("Discovered databases with per-database access metadata. `databases` remains the list of accessible names for backwards compatibility."),
    )
    error: Optional[str] = Field(default=None, description="Error message if discovery failed")


class MysqlDiscoverRequest(BaseModel):
    """Request to discover databases on a MySQL/MariaDB server."""

    host: Optional[str] = Field(default=None, description="MySQL/MariaDB hostname or IP (for direct mode)")
    port: int = Field(default=3306, description="MySQL/MariaDB port")
    user: Optional[str] = Field(default=None, description="MySQL username (for direct mode)")
    password: Optional[str] = Field(default=None, description="MySQL password (for direct mode)")
    database: Optional[str] = Field(default=None, description="Default database to check if discovery fails")
    container: Optional[str] = Field(default=None, description="Docker container name (for container mode)")
    docker_network: Optional[str] = Field(default=None, description="Docker network name (for container mode)")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Whether to use SSH tunnel")
    ssh_tunnel_host: Optional[str] = Field(default=None, description="SSH server hostname")
    ssh_tunnel_port: int = Field(default=22, description="SSH server port")
    ssh_tunnel_user: Optional[str] = Field(default=None, description="SSH username")
    ssh_tunnel_password: Optional[str] = Field(default=None, description="SSH password")
    ssh_tunnel_key_path: Optional[str] = Field(default=None, description="Path to SSH private key")
    ssh_tunnel_key_content: Optional[str] = Field(default=None, description="SSH private key content")
    ssh_tunnel_key_passphrase: Optional[str] = Field(default=None, description="SSH key passphrase")


class MysqlDiscoverResponse(BaseModel):
    """Response from MySQL database discovery."""

    success: bool = Field(description="Whether discovery succeeded")
    databases: List[str] = Field(default_factory=list, description="List of discovered database names")
    database_options: List[DatabaseDiscoverOption] = Field(
        default_factory=list,
        description=("Discovered databases with per-database access metadata. `databases` remains the list of accessible names for backwards compatibility."),
    )
    error: Optional[str] = Field(default=None, description="Error message if discovery failed")


class InfluxdbDiscoverRequest(BaseModel):
    """Request to discover buckets on an InfluxDB 2.x server."""

    host: str = Field(description="InfluxDB server hostname or IP")
    port: int = Field(default=8086, description="InfluxDB server port")
    use_https: bool = Field(default=False, description="Use HTTPS instead of HTTP for InfluxDB API")
    token: str = Field(description="InfluxDB API token")
    org: str = Field(description="InfluxDB organization name or ID")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Whether to use SSH tunnel")
    ssh_tunnel_host: Optional[str] = Field(default=None, description="SSH server hostname")
    ssh_tunnel_port: int = Field(default=22, description="SSH server port")
    ssh_tunnel_user: Optional[str] = Field(default=None, description="SSH username")
    ssh_tunnel_password: Optional[str] = Field(default=None, description="SSH password")
    ssh_tunnel_key_path: Optional[str] = Field(default=None, description="Path to SSH private key")
    ssh_tunnel_key_content: Optional[str] = Field(default=None, description="SSH private key content")
    ssh_tunnel_key_passphrase: Optional[str] = Field(default=None, description="SSH key passphrase")


class InfluxdbDiscoverResponse(BaseModel):
    """Response from InfluxDB bucket discovery."""

    success: bool = Field(description="Whether discovery succeeded")
    buckets: List[str] = Field(default_factory=list, description="List of discovered bucket names")
    database_options: List[DatabaseDiscoverOption] = Field(
        default_factory=list,
        description=("Discovered buckets with per-bucket access metadata. `buckets` remains the list of accessible names for backwards compatibility."),
    )
    error: Optional[str] = Field(default=None, description="Error message if discovery failed")


class PdmDiscoverRequest(BaseModel):
    """Request to discover PDM schema metadata."""

    host: str = Field(description="SQL Server hostname or IP")
    port: int = Field(default=1433, description="SQL Server port")
    user: str = Field(description="SQL Server username")
    password: str = Field(description="SQL Server password")
    database: str = Field(description="PDM database name")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Whether to use SSH tunnel")
    ssh_tunnel_host: Optional[str] = Field(default=None, description="SSH server hostname")
    ssh_tunnel_port: int = Field(default=22, description="SSH server port")
    ssh_tunnel_user: Optional[str] = Field(default=None, description="SSH username")
    ssh_tunnel_password: Optional[str] = Field(default=None, description="SSH password")
    ssh_tunnel_key_path: Optional[str] = Field(default=None, description="Path to SSH private key")
    ssh_tunnel_key_content: Optional[str] = Field(default=None, description="SSH private key content")
    ssh_tunnel_key_passphrase: Optional[str] = Field(default=None, description="SSH key passphrase")


class PdmDiscoverResponse(BaseModel):
    """Response from PDM schema discovery."""

    success: bool = Field(description="Whether discovery succeeded")
    file_extensions: List[str] = Field(
        default_factory=list,
        description="List of file extensions found in the Documents table",
    )
    variable_names: List[str] = Field(
        default_factory=list,
        description="List of variable names from the Variable table",
    )
    document_count: int = Field(default=0, description="Total number of documents in the vault")
    error: Optional[str] = Field(default=None, description="Error message if discovery failed")


# -----------------------------------------------------------------------------
# Chat Conversation Models
# -----------------------------------------------------------------------------


class ToolCallRecord(BaseModel):
    """Record of a tool call made during message generation."""

    tool: str = Field(description="Name of the tool called")
    input: Optional[dict] = Field(default=None, description="Tool input/query")
    output: Optional[str] = Field(default=None, description="Tool output/result")
    connection: Optional[dict] = Field(
        default=None,
        description="Optional tool connection reference metadata (tool_config_id/name/type)",
    )
    presentation: Optional[dict] = Field(
        default=None,
        description="Optional UI presentation metadata for deterministic rendering",
    )
    mcp: Optional[dict] = Field(
        default=None,
        description="Optional MCP request/response metadata for the tool call",
    )


class ContentEvent(BaseModel):
    """Content chunk in chronological message events."""

    type: str = Field(default="content", description="Event type")
    content: str = Field(description="Text content")


class ToolCallEvent(BaseModel):
    """Tool call in chronological message events."""

    type: str = Field(default="tool", description="Event type")
    tool: str = Field(description="Name of the tool called")
    input: Optional[dict] = Field(default=None, description="Tool input/query")
    output: Optional[str] = Field(default=None, description="Tool output/result")
    connection: Optional[dict] = Field(
        default=None,
        description="Optional tool connection reference metadata (tool_config_id/name/type)",
    )
    presentation: Optional[dict] = Field(
        default=None,
        description="Optional UI presentation metadata for deterministic rendering",
    )
    mcp: Optional[dict] = Field(
        default=None,
        description="Optional MCP request/response metadata for the tool call",
    )


class MessageSnapshotRestore(BaseModel):
    """Per-message snapshot link metadata for combined workspace + chat restore."""

    snapshot_id: str = Field(description="UserSpace snapshot anchored to this message")
    restore_message_count: int = Field(description="Conversation message count to keep when restoring (rewinds chat)")
    created_at: datetime = Field(description="When the link was created/last updated (latest-wins per message)")


class ChatMessage(BaseModel):
    """A single message in a conversation."""

    role: str = Field(description="Role: 'user', 'assistant', 'system', or 'compaction'")
    content: str = Field(description="Message content")
    timestamp: datetime = Field(default_factory=utc_now)
    message_id: Optional[str] = Field(
        default=None,
        description="Stable per-message identifier (UUID); present on post-upgrade messages only",
    )
    tool_calls: Optional[List[ToolCallRecord]] = Field(
        default=None,
        description="Compatibility mirror of tool-call events when available",
    )
    events: Optional[List[dict]] = Field(
        default=None,
        description="Chronological events (content and tool calls interleaved)",
    )
    snapshot_restore: Optional[MessageSnapshotRestore] = Field(
        default=None,
        description="Snapshot restore metadata when this message has an active snapshot link",
    )


class Conversation(BaseModel):
    """A chat conversation with the RAG assistant."""

    id: str
    title: str = Field(default="Untitled Chat")
    model: str = Field(default="gpt-4-turbo")
    user_id: Optional[str] = Field(default=None, description="ID of the conversation owner")
    workspace_id: Optional[str] = Field(default=None, description="Optional User Space workspace ID")
    username: Optional[str] = Field(default=None, description="Username of the conversation owner")
    display_name: Optional[str] = Field(default=None, description="Display name of the conversation owner")
    messages: List[ChatMessage] = Field(default_factory=list)
    total_tokens: int = Field(default=0)
    active_task_id: Optional[str] = Field(default=None, description="ID of currently running background task")
    disabled_builtin_tool_ids: List[str] = Field(default_factory=list)
    subagents_enabled: bool = Field(default=True, description="Whether this conversation may spawn User Space subagents")
    parent_conversation_id: Optional[str] = Field(default=None, description="Parent conversation ID when this is a subagent conversation")
    subagent_role: Optional[str] = Field(default=None, description="Display role for a subagent conversation")
    subagent_index: Optional[int] = Field(default=None, description="Stable display order among sibling subagents")
    subagent_conversation_ids: List[str] = Field(default_factory=list, description="Child subagent conversation IDs")
    tool_selection_mode: str = Field(default="custom")
    loaded_tool_skill_ids: List[str] = Field(
        default_factory=list,
        exclude=True,
        description="Requested on-demand tool skill IDs persisted for this conversation.",
    )
    tool_output_mode: ToolOutputMode = Field(
        default=ToolOutputMode.DEFAULT,
        description="Per-conversation tool output preference: default (use global), show (always), hide (always), auto (AI decides)",
    )
    active_branch_id: Optional[str] = Field(
        default=None,
        description="ID of the currently active chat branch (null = main/original)",
    )
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ConversationBranch(BaseModel):
    """A branch of a chat conversation created by an edit, delete, or replay."""

    id: str
    conversation_id: str
    parent_branch_id: Optional[str] = None
    branch_point_index: int = Field(description="0-based message index where the branch begins")
    branch_kind: Optional[ConversationBranchKind] = Field(
        default=None,
        description="Operation that created this branch",
    )
    preserved_messages: List[ChatMessage] = Field(
        default_factory=list,
        description="Original messages from branch_point_index onward that were replaced",
    )
    associated_snapshot_id: Optional[str] = Field(
        default=None,
        description="UserSpace snapshot taken before this branch was created",
    )
    created_by_user_id: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ConversationBranchSummary(BaseModel):
    """Lightweight branch summary for list responses."""

    id: str
    conversation_id: str
    parent_branch_id: Optional[str] = None
    branch_point_index: int
    branch_kind: Optional[ConversationBranchKind] = None
    message_count: int = Field(description="Number of preserved messages in this branch")
    associated_snapshot_id: Optional[str] = None
    created_by_user_id: Optional[str] = None
    created_by_username: Optional[str] = None
    created_at: datetime


class ConversationBranchPointInfo(BaseModel):
    """Info about branches available at a specific branch point index."""

    branch_point_index: int
    branches: List[ConversationBranchSummary]
    active_branch_id: Optional[str] = None


class CreateConversationBranchRequest(BaseModel):
    """Request to create a new branch from a message index."""

    from_message_index: int = Field(description="0-based index where the branch begins")
    branch_kind: Optional[ConversationBranchKind] = Field(
        default=None,
        description="Operation that created this branch",
    )
    auto_snapshot: bool = Field(
        default=True,
        description="Whether to auto-create a UserSpace snapshot before branching (workspace chats only)",
    )


class CompactConversationRequest(BaseModel):
    """Request to compact a conversation's provider context."""

    keep_recent_pairs: int = Field(
        default=COMPACT_CONVERSATION_DEFAULT_KEEP_RECENT_PAIRS,
        ge=1,
        le=COMPACT_CONVERSATION_MAX_KEEP_RECENT_PAIRS,
        description="Number of recent user turns to keep uncompressed after the compaction marker.",
    )
    replace_message_id: Optional[str] = Field(
        default=None,
        description="When retrying, replace this existing compaction marker instead of inserting a new marker.",
    )
    replace_message_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="0-based fallback index for retrying legacy compaction markers without a message ID.",
    )
    create_revision_branch: bool = Field(
        default=False,
        description="Whether to preserve the pre-retry marker state as a conversation branch.",
    )


class UpdateConversationCompactionRequest(BaseModel):
    """Request to update a persisted compaction marker summary."""

    message_id: Optional[str] = Field(
        default=None,
        description="Stable message ID of the compaction marker to update, when available.",
    )
    message_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="0-based fallback message index for legacy compaction markers without a message ID.",
    )
    summary: str = Field(description="Corrected continuity summary for the compaction marker.")
    create_revision_branch: bool = Field(
        default=False,
        description="Whether to preserve the pre-edit marker state as a conversation branch.",
    )


class SwitchConversationBranchRequest(BaseModel):
    """Request to switch to a different branch."""

    branch_id: str = Field(description="ID of the branch to switch to")


class ConversationResponse(BaseModel):
    """Response for conversation data."""

    id: str
    title: str
    model: str
    user_id: Optional[str] = None
    workspace_id: Optional[str] = None
    username: Optional[str] = None
    display_name: Optional[str] = None
    messages: List[ChatMessage]
    message_count: Optional[int] = None
    total_tokens: int
    active_task_id: Optional[str] = None
    active_branch_id: Optional[str] = None
    last_denial_message_id: Optional[str] = None
    disabled_builtin_tool_ids: List[str] = Field(default_factory=list)
    subagents_enabled: bool = True
    parent_conversation_id: Optional[str] = None
    subagent_role: Optional[str] = None
    subagent_index: Optional[int] = None
    subagent_conversation_ids: List[str] = Field(default_factory=list)
    is_subagent: bool = False
    read_only: bool = False
    tool_selection_mode: str = Field(default="custom")
    tool_output_mode: ToolOutputMode = Field(default=ToolOutputMode.DEFAULT)
    created_at: datetime
    updated_at: datetime


class ConversationWindowMetadata(BaseModel):
    """Conversation fields available before its full transcript is hydrated."""

    id: str
    title: str = "Untitled Chat"
    model: str = "gpt-4-turbo"
    user_id: Optional[str] = None
    workspace_id: Optional[str] = None
    username: Optional[str] = None
    display_name: Optional[str] = None
    total_tokens: int = 0
    active_task_id: Optional[str] = None
    last_denial_message_id: Optional[str] = None
    disabled_builtin_tool_ids: List[str] = Field(default_factory=list)
    subagents_enabled: bool = True
    parent_conversation_id: Optional[str] = None
    subagent_role: Optional[str] = None
    subagent_index: Optional[int] = None
    subagent_conversation_ids: List[str] = Field(default_factory=list)
    is_subagent: bool = False
    read_only: bool = False
    tool_selection_mode: str = "custom"
    tool_output_mode: ToolOutputMode = ToolOutputMode.DEFAULT
    active_branch_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationMessagePreview(BaseModel):
    """Bounded readable preview for a deferred transcript entry."""

    role: str
    content: str
    timestamp: datetime
    message_id: Optional[str] = None
    content_truncated: bool
    has_details: bool
    events: Optional[List[dict]] = None


class ConversationWindowEntry(BaseModel):
    """One absolute transcript position, either hydrated or explicitly deferred."""

    index: int = Field(ge=0)
    key: str
    state: Literal["ready", "deferred"]
    message: Optional[ChatMessage] = None
    preview: Optional[ConversationMessagePreview] = None

    @model_validator(mode="after")
    def _validate_state_payload(self) -> "ConversationWindowEntry":
        if self.state == "ready" and (self.message is None or self.preview is not None):
            raise ValueError("ready conversation window entries require only message")
        if self.state == "deferred" and (self.preview is None or self.message is not None):
            raise ValueError("deferred conversation window entries require only preview")
        return self


class ConversationMessageWindow(BaseModel):
    """A revision-bound, progressively hydrated conversation transcript window."""

    conversation: ConversationWindowMetadata
    revision: str
    total_message_count: int = Field(ge=0)
    entries: List[ConversationWindowEntry] = Field(default_factory=list)
    next_cursor: Optional[str] = None
    has_more: bool = False
    legacy_conversation: Optional[Conversation] = None


class ConversationSummaryResponse(BaseModel):
    """Lightweight conversation row for admin/user list views."""

    id: str
    title: str
    model: str
    user_id: Optional[str] = None
    workspace_id: Optional[str] = None
    username: Optional[str] = None
    display_name: Optional[str] = None
    message_count: int = 0
    total_tokens: int = 0
    active_task_id: Optional[str] = None
    active_branch_id: Optional[str] = None
    last_denial_message_id: Optional[str] = None
    subagents_enabled: bool = True
    parent_conversation_id: Optional[str] = None
    subagent_role: Optional[str] = None
    subagent_index: Optional[int] = None
    subagent_conversation_ids: List[str] = Field(default_factory=list)
    is_subagent: bool = False
    read_only: bool = False
    created_at: datetime
    updated_at: datetime


class ReceivedConversationShare(BaseModel):
    """Metadata for a selected-user conversation share addressed to the current user."""

    id: str
    conversation_id: str
    title: str
    owner_username: str
    owner_display_name: str | None = None
    share_token: str
    label: str | None = None
    granted_role: Literal["viewer", "editor"]
    scope_anchor_message_idx: int | None = None
    scope_direction: Literal["forward", "backward"] | None = None
    created_at: datetime


class ConversationCountResponse(BaseModel):
    """Lightweight count-only response for conversation list badges."""

    count: int = 0


ConversationShareRole = Literal["viewer", "editor"]
ConversationShareAccessMode = Literal[
    "token",
    "password",
    "authenticated_users",
    "selected_users",
    "ldap_groups",
]
ConversationShareLinkStyle = Literal["named", "anonymous", "subdomain"]


class ConversationShareLink(BaseModel):
    id: str
    conversation_id: str
    share_token: str
    owner_username: str
    share_slug: str
    share_url: str
    anonymous_share_url: str | None = None
    label: str | None = None
    scope_anchor_message_idx: int | None = None
    scope_direction: Literal["forward", "backward"] | None = None


class ConversationShareLinkStatus(BaseModel):
    id: str
    conversation_id: str
    has_share_link: bool
    owner_username: str
    label: str | None = None
    share_slug: str | None = None
    share_token: str | None = None
    share_url: str | None = None
    anonymous_share_url: str | None = None
    created_at: datetime | None = None
    share_access_mode: ConversationShareAccessMode = "token"
    selected_user_ids: list[str] = Field(default_factory=list)
    selected_ldap_groups: list[str] = Field(default_factory=list)
    has_password: bool = False
    granted_role: ConversationShareRole = "viewer"
    scope_anchor_message_idx: int | None = None
    scope_direction: Literal["forward", "backward"] | None = None
    active_share_style: ConversationShareLinkStyle = "anonymous"
    public_hit_count: int = 0
    last_public_hit_at: datetime | None = None


class ConversationShareLinkListResponse(BaseModel):
    conversation_id: str
    owner_username: str
    links: list[ConversationShareLinkStatus] = Field(default_factory=list)


class CreateConversationShareLinkRequest(BaseModel):
    label: str | None = Field(default=None, max_length=200)
    scope_anchor_message_idx: int | None = Field(default=None, ge=0)
    scope_direction: Literal["forward", "backward"] | None = None


class UpdateConversationShareAccessRequest(BaseModel):
    share_access_mode: ConversationShareAccessMode
    password: str | None = Field(default=None, max_length=512)
    selected_user_ids: list[str] = Field(default_factory=list)
    selected_ldap_groups: list[str] = Field(default_factory=list)
    granted_role: ConversationShareRole = "viewer"
    active_share_style: ConversationShareLinkStyle | None = None


class UpdateConversationShareLinkRequest(BaseModel):
    label: str | None = Field(default=None, max_length=200)
    scope_anchor_message_idx: int | None = Field(default=None, ge=0)
    scope_direction: Literal["forward", "backward"] | None = None


class ConversationShareSlugAvailabilityResponse(BaseModel):
    slug: str
    available: bool


class SharedConversationResponse(BaseModel):
    conversation: ConversationResponse
    active_task: Optional["ChatTaskResponse"] = None
    owner_username: str
    owner_display_name: str | None = None
    share_access_mode: ConversationShareAccessMode = "token"
    granted_role: ConversationShareRole = "viewer"
    can_edit: bool = False
    is_authenticated: bool = False
    current_user_member_role: Optional[Literal["owner", "editor", "viewer"]] = None
    context_limit: int | None = None
    scope_anchor_message_idx: int | None = None
    scope_direction: Literal["forward", "backward"] | None = None


class PublicShareTargetResponse(BaseModel):
    target_type: Literal["workspace", "conversation", "unknown"]


class MessageSnapshotRestoreResponse(BaseModel):
    """Response from combined message-anchored snapshot restore."""

    conversation: "ConversationResponse"
    restored_snapshot_id: str
    restored_message_count: int


class CreateConversationRequest(BaseModel):
    """Request to create a new conversation."""

    title: Optional[str] = Field(default=None, description="Optional title for the conversation")
    model: Optional[str] = Field(default=None, description="Optional model override")
    workspace_id: Optional[str] = Field(
        default=None,
        description="Optional User Space workspace ID for workspace-scoped conversations",
    )


class ModelPreferenceRequest(BaseModel):
    workspace_id: Optional[str] = Field(
        default=None,
        description="Optional User Space workspace ID for a personal workspace-scoped default",
    )
    default_chat_model: Optional[str] = Field(
        default=None,
        description="Optional provider-scoped chat model identifier; null resets the personal override",
    )


class ModelPreferenceResponse(BaseModel):
    user_default_chat_model: Optional[str] = Field(
        default=None,
        description="The user's general default chat model override, if set",
    )
    workspace_id: Optional[str] = Field(
        default=None,
        description="Workspace ID for the workspace-scoped preference lookup, if any",
    )
    workspace_default_chat_model: Optional[str] = Field(
        default=None,
        description="The user's workspace-scoped default chat model override, if set",
    )
    global_default_chat_model: str = Field(
        description="The instance-global default chat model after existing global fallback resolution",
    )
    effective_default_chat_model: str = Field(
        description="The effective new-chat default after workspace, user, and global precedence",
    )


class ClientClockContext(BaseModel):
    """Browser clock sample captured when the user submitted a turn."""

    epoch_ms: int = Field(ge=0, description="Browser Unix epoch timestamp in milliseconds")
    timezone: str | None = Field(default=None, description="IANA browser timezone when available")
    utc_offset_minutes: int = Field(
        ge=-840,
        le=840,
        description="Browser UTC offset in minutes east of UTC",
    )

    @field_validator("timezone")
    @classmethod
    def _normalize_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized or len(normalized) > 64:
            return None
        if not re.fullmatch(r"[A-Za-z0-9_+\-/]+", normalized):
            return None
        return normalized


class UiThemeContext(BaseModel):
    """Browser theme sample captured when the user submitted a turn.

    Lets the agent tailor inline HTML components to the active color mode and
    theme pack without being told the concrete token values (those are injected
    into the component at render time).
    """

    mode: Literal["light", "dark"] = Field(description="Effective color mode in the browser")
    pack: str = Field(default="default", max_length=32, description="Active theme pack id (default, modern, serif)")

    @field_validator("pack")
    @classmethod
    def normalize_pack(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        return normalized or "default"


class SendMessageRequest(BaseModel):
    """Request to send a message in a conversation."""

    message: str = Field(description="The message content to send")
    stream: bool = Field(default=False, description="Whether to stream the response")
    background: bool = Field(default=False, description="Whether to run in background mode")
    ui_theme: UiThemeContext | None = Field(
        default=None,
        description="Browser theme (color mode + pack) so inline HTML components can match the UI",
    )
    client_clock: ClientClockContext | None = Field(
        default=None,
        description="Optional browser clock sample for prompt-time awareness",
    )


_MAX_DISPLAY_SEGMENTS = 200
_MAX_DISPLAY_TEXT_CHARS = 100_000
_MAX_DISPLAY_REFERENCE_PATH_CHARS = 4096


def _display_segments_exceed_bounds(segments: list[Any]) -> bool:
    if len(segments) > _MAX_DISPLAY_SEGMENTS:
        return True
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        if segment.get("type") == "text" and isinstance(segment.get("text"), str):
            if len(segment["text"]) > _MAX_DISPLAY_TEXT_CHARS:
                return True
        reference = segment.get("reference")
        if segment.get("type") == "ref" and isinstance(reference, dict) and isinstance(reference.get("path"), str):
            if len(reference["path"]) > _MAX_DISPLAY_REFERENCE_PATH_CHARS:
                return True
    return False


def _validate_rich_segment_shapes(segments: list[Any]) -> list[Any]:
    for segment in segments:
        if not isinstance(segment, dict) or segment.get("type") not in {"text", "ref"}:
            raise ValueError("Segments must be text or reference segments")
        if segment["type"] == "text":
            if set(segment) != {"type", "text"} or not isinstance(segment.get("text"), str):
                raise ValueError("Text segments must contain bounded text")
            continue
        reference = segment.get("reference")
        if not isinstance(reference, dict) or not isinstance(reference.get("path"), str) or not reference["path"].strip():
            raise ValueError("Reference segments require a bounded reference path")
        if not isinstance(reference.get("id"), str) or not reference["id"].strip() or reference.get("source") not in {"selection", "file"}:
            raise ValueError("Reference segments require an id and source")
        for line in ("startLine", "endLine"):
            if line in reference and (not isinstance(reference[line], int) or reference[line] < 1):
                raise ValueError("Reference line numbers must be positive integers")
        if reference.get("startLine") and reference.get("endLine") and reference["endLine"] < reference["startLine"]:
            raise ValueError("Reference end line must not precede start line")
    return segments


class QueueMessageRequest(SendMessageRequest):
    """A queued message with optional composer display metadata."""

    segments: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("segments", mode="before")
    @classmethod
    def drop_oversized_display_segments(cls, value: Any) -> Any:
        """Drop all display segments when any bound is exceeded.

        Partial segments would silently truncate user text on Edit, so the
        canonical message is used instead. Malformed shapes are still rejected.
        """
        if not isinstance(value, list):
            return value
        if _display_segments_exceed_bounds(value):
            _validate_rich_segment_shapes(value)
            return []
        return value

    @field_validator("segments")
    @classmethod
    def validate_rich_segments(cls, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _validate_rich_segment_shapes(segments)


class ChatQueuedMessageResponse(BaseModel):
    id: str
    conversation_id: str
    message: str
    segments: list[dict[str, Any]] = Field(default_factory=list)
    request_context: dict[str, Any] = Field(default_factory=dict)
    seq: str
    dispatch_error: str | None = None
    created_at: datetime


class ChatQueueResponse(BaseModel):
    items: list[ChatQueuedMessageResponse] = Field(default_factory=list)
    active_task_id: str | None = None
    held: bool


class ChatAttachmentUploadResponse(BaseModel):
    """Descriptor returned after uploading a chat attachment."""

    attachment_id: str = Field(description="Opaque ID used to reference the stored attachment")
    attachment_source: str = Field(default="chat_upload", description="Attachment storage source")
    filename: str = Field(description="Original filename")
    mime_type: str = Field(description="Detected MIME type")
    size_bytes: int = Field(description="Uploaded file size in bytes")
    expires_at: datetime = Field(description="When the attachment becomes eligible for cleanup")


class RetryVisualizationRequest(BaseModel):
    """Request to retry a failed visualization tool call."""

    tool_type: Literal["datatable", "chart"] = Field(description="Type of visualization to create: 'datatable' or 'chart'")
    source_data: dict[str, Any] | None = Field(
        default=None,
        description="Optional structured source data. For datatable: {columns: [], rows: []}. For chart: raw data.",
    )
    title: str | None = Field(default=None, description="Optional title override for the visualization")
    allow_ai_repair: bool = Field(
        default=True,
        description="Whether to use the configured LLM to repair source data when deterministic retry fails.",
    )
    allow_source_rerun: bool = Field(
        default=True,
        description="Whether to rerun a captured read/query source tool when prior output is insufficient.",
    )
    failed_tool_input: dict[str, Any] | None = Field(
        default=None,
        description="Original failed visualization tool input, used as repair context.",
    )
    failed_tool_output: str | None = Field(
        default=None,
        description="Original failed visualization tool output, used as repair context.",
    )
    context_events: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Recent relevant tool events that may contain source data or rerunnable query context.",
    )
    message_id: str | None = Field(
        default=None,
        description="Stable identifier of the assistant message containing the failed visualization event. When provided alongside event_index, a successful repair is persisted back to the conversation.",
    )
    message_index: int | None = Field(
        default=None,
        description="Zero-based index of the assistant message in conversation.messages. Used as a fallback locator when message_id is missing (e.g. legacy messages persisted without a stable id).",
    )
    event_index: int | None = Field(
        default=None,
        description="Zero-based index of the failed visualization event within the assistant message's events. When provided alongside message_id, a successful repair is persisted back to the conversation.",
    )


class RetryVisualizationResponse(BaseModel):
    """Response from a retry visualization request."""

    success: bool = Field(description="Whether the retry was successful")
    output: str | None = Field(default=None, description="The visualization output JSON on success")
    error: str | None = Field(default=None, description="Error message on failure")
    repair_used: bool = Field(default=False, description="Whether AI repair was used to recover source data")
    repair_strategy: str | None = Field(default=None, description="Strategy that produced the retry payload")
    source_rerun_used: bool = Field(default=False, description="Whether a captured source query was rerun")


class VisualizationBranchSummary(BaseModel):
    """Version summary for a single chart/datatable event."""

    id: str
    conversation_id: str
    message_id: Optional[str] = None
    message_index: int
    event_index: int
    tool_name: str
    sequence: int
    active: bool = False
    created_by_user_id: Optional[str] = None
    created_by_username: Optional[str] = None
    created_at: datetime


class RefreshLiveVisualizationRequest(BaseModel):
    """Request to rerun a live component-backed chat visualization."""

    tool_type: VisualizationToolType = Field(
        description="Type of visualization to refresh: 'datatable', 'chart', or 'html_component'",
    )
    message_id: Optional[str] = Field(
        default=None,
        description="Stable identifier of the assistant message containing the visualization event.",
    )
    message_index: Optional[int] = Field(
        default=None,
        description="Zero-based assistant message index fallback for legacy messages.",
    )
    event_index: int = Field(
        ge=0,
        description="Zero-based index of the visualization tool event within the assistant message.",
    )


class UpdateHtmlComponentRequest(BaseModel):
    """Request to persist user-edited markup for an inline html component as a new version."""

    message_id: Optional[str] = Field(
        default=None,
        description="Stable identifier of the assistant message containing the html component event.",
    )
    message_index: Optional[int] = Field(
        default=None,
        description="Zero-based assistant message index fallback for legacy messages.",
    )
    event_index: int = Field(
        ge=0,
        description="Zero-based index of the html component tool event within the assistant message.",
    )
    html: str = Field(min_length=1, description="Edited component markup (fragment or full document).")


class ConversationExportTableData(BaseModel):
    """Tabular data used to create a downloadable conversation export."""

    columns: List[Any] = Field(default_factory=list, description="Column titles or column metadata objects")
    rows: List[Any] = Field(default_factory=list, description="Rows as arrays or objects")


class CreateConversationExportRequest(BaseModel):
    """Request to create a downloadable export link."""

    filename: str = Field(default="export", description="Desired filename. The server sanitizes the name and applies the requested extension.")
    format: str = Field(default="csv", description="Requested file extension/format, such as csv, xlsx, pdf, doc, docx, txt, html, json, or xml.")
    title: Optional[str] = Field(default=None, description="Optional display title used inside generated documents")
    source_kind: Literal["table", "chart", "datatable", "live_table", "content", "binary"] = Field(
        default="table",
        description="Kind of export source supplied in this request.",
    )
    table: Optional[ConversationExportTableData] = Field(default=None, description="Snapshot table data for table-like exports")
    visualization_payload: Optional[dict[str, Any]] = Field(default=None, description="Chart/datatable JSON payload to export")
    data_connection: Optional[dict[str, Any]] = Field(default=None, description="Live data connection metadata used for click-time re-query")
    text: Optional[str] = Field(default=None, description="Text content for document-like exports")
    content_base64: Optional[str] = Field(default=None, description="Optional raw binary content encoded as base64 for arbitrary file types")
    mime_type: Optional[str] = Field(default=None, description="Optional MIME type for binary or text content")
    expires_in_seconds: int = Field(default=3600, ge=60, le=86400, description="Deprecated and ignored. Export links do not expire.")


class CreateConversationExportResponse(BaseModel):
    """Response containing a downloadable conversation export link."""

    export_id: str = Field(description="Opaque export identifier")
    filename: str = Field(description="Sanitized filename including extension")
    format: str = Field(description="Resolved export format")
    download_url: str = Field(description="Relative authenticated download URL")
    markdown_link: str = Field(description="Markdown link using the filename as link text")
    expires_at: datetime = Field(description="Compatibility field. Export links do not expire.")
    source_kind: str = Field(description="Resolved export source kind")


class RefreshLiveVisualizationResponse(BaseModel):
    """Response from live data refresh for a chat visualization."""

    success: bool = Field(description="Whether live data refresh succeeded")
    output: Optional[str] = Field(default=None, description="The refreshed visualization output JSON on success")
    error: Optional[str] = Field(default=None, description="Error message on failure")
    conversation: Optional[ConversationResponse] = Field(default=None, description="Updated conversation after live-data refresh")
    branches: List[VisualizationBranchSummary] = Field(
        default_factory=list,
        description="Visualization-local versions available for this chart/table",
    )
    active_branch_id: Optional[str] = Field(default=None, description="Active visualization version ID after refresh")


class ListVisualizationBranchesResponse(BaseModel):
    """Response listing versions for a chart/datatable event."""

    branches: List[VisualizationBranchSummary] = Field(default_factory=list)
    active_branch_id: Optional[str] = None


class SwitchVisualizationBranchRequest(BaseModel):
    """Request to switch one chart/datatable event to a stored version."""

    branch_id: str = Field(description="Visualization branch/version ID to activate")


class SwitchVisualizationBranchResponse(BaseModel):
    """Response from activating a visualization-local version."""

    success: bool = Field(description="Whether the visualization branch switch succeeded")
    output: Optional[str] = Field(default=None, description="Activated visualization output JSON")
    error: Optional[str] = Field(default=None, description="Error message on failure")
    conversation: Optional[ConversationResponse] = Field(default=None, description="Updated conversation after visualization branch switch")
    branches: List[VisualizationBranchSummary] = Field(
        default_factory=list,
        description="Visualization-local versions available for this chart/table",
    )
    active_branch_id: Optional[str] = Field(default=None, description="Active visualization version ID after switch")


# =============================================================================
# Background Chat Task Models
# =============================================================================


class ChatTaskStatus(str, Enum):
    """Status of a background chat task."""

    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"
    interrupted = "interrupted"  # Task was running when server restarted


class ChatTaskStreamingState(BaseModel):
    """Streaming state for a background chat task."""

    content: str = Field(default="", description="Accumulated response content")
    events: List[dict] = Field(default_factory=list, description="Chronological events")
    tool_calls: List[dict] = Field(default_factory=list, description="Tool calls made")
    hit_max_iterations: bool = Field(default=False, description="Whether max iterations was reached")
    version: int = Field(default=0, description="Increments on each update for efficient polling")
    content_length: int = Field(default=0, description="Length of content for quick change detection")


class ChatTask(BaseModel):
    """A background chat task for async message processing."""

    id: str
    conversation_id: str
    status: ChatTaskStatus = Field(default=ChatTaskStatus.pending)
    user_message: str
    streaming_state: Optional[ChatTaskStreamingState] = None
    response_content: Optional[str] = None
    execution_policy: Optional[dict[str, Any]] = None
    termination_reason: Optional[str] = None
    outcome_summary: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    last_update_at: datetime = Field(default_factory=utc_now)


class ChatTaskResponse(BaseModel):
    """Response for a chat task."""

    id: str
    conversation_id: str
    status: ChatTaskStatus
    user_message: str
    streaming_state: Optional[ChatTaskStreamingState] = None
    response_content: Optional[str] = None
    execution_policy: Optional[dict[str, Any]] = None
    termination_reason: Optional[str] = None
    outcome_summary: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    last_update_at: datetime


class WorkspaceChatStateResponse(BaseModel):
    """Combined workspace chat state for a selected conversation."""

    conversations: List[ConversationResponse] = Field(
        default_factory=list,
        description="Conversation summaries for a workspace.",
    )
    interrupted_conversation_ids: List[str] = Field(
        default_factory=list,
        description="Conversation IDs that currently have interrupted tasks.",
    )
    selected_conversation_id: Optional[str] = Field(
        default=None,
        description="Conversation ID whose task state is included below.",
    )
    active_task: Optional[ChatTaskResponse] = Field(
        default=None,
        description="Current pending or running task for the selected conversation, if any.",
    )
    interrupted_task: Optional[ChatTaskResponse] = Field(
        default=None,
        description="Most recent interrupted task for the selected conversation when there is no active task.",
    )


SharedConversationResponse.model_rebuild()


class ProviderPromptDebugRecord(BaseModel):
    """DEBUG-mode provider request prompt capture for a single API call."""

    id: str
    conversation_id: str
    chat_task_id: Optional[str] = None
    user_id: Optional[str] = None
    provider: str
    model: str
    mode: str = Field(description="Prompt mode: chat or userspace")
    request_kind: str = Field(description="Provider request path: agent_executor or direct_llm")
    rendered_system_prompt: str
    rendered_user_input: str
    rendered_provider_messages: List[dict] = Field(default_factory=list)
    rendered_chat_history: List[dict] = Field(default_factory=list)
    tool_scope_prompt: str = ""
    prompt_additions: str = ""
    turn_reminders: str = ""
    debug_metadata: Optional[dict] = None
    prompt_token_count: Optional[int] = None
    message_index: Optional[int] = None
    created_at: datetime


class ProviderPromptDebugListResponse(BaseModel):
    """Conversation-scoped provider prompt debug records."""

    records: List[ProviderPromptDebugRecord] = Field(default_factory=list)


# =============================================================================
# Schema Indexer Models (for SQL database tools)
# =============================================================================


class SchemaIndexStatus(str, Enum):
    """Status of a schema indexing job."""

    PENDING = "pending"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SchemaIndexConfig(BaseModel):
    """Configuration for schema indexing on SQL database tools.

    This is stored as part of the connection_config JSON for postgres/mssql tools.
    """

    schema_index_enabled: bool = Field(
        default=False,
        description="Whether to index the database schema for AI-assisted querying",
    )
    schema_index_interval_hours: int = Field(
        default=24,
        ge=0,
        le=8760,  # Max 1 year
        description="Hours between automatic schema re-indexing (0 = manual only)",
    )
    schema_index_start_minute: Optional[int] = Field(
        default=None,
        ge=0,
        le=1439,
        description="Optional local minutes-after-midnight anchor for automatic schema re-indexing.",
    )
    schema_index_timezone: Optional[str] = Field(
        default=None,
        description="IANA timezone used with schema_index_start_minute.",
    )
    last_schema_indexed_at: Optional[datetime] = Field(default=None, description="Timestamp of last completed schema index")
    schema_hash: Optional[str] = Field(
        default=None,
        description="Hash of schema content for change detection",
    )


class SchemaIndexJob(BaseModel):
    """A schema indexing job for SQL database tools."""

    id: str
    tool_config_id: str
    status: SchemaIndexStatus = SchemaIndexStatus.PENDING
    index_name: str

    # Progress tracking
    total_tables: int = 0
    processed_tables: int = 0
    introspected_tables: int = 0
    total_chunks: int = 0
    processed_chunks: int = 0
    error_message: Optional[str] = None
    cancel_requested: bool = False
    status_detail: Optional[str] = None  # Runtime-only phase detail (not persisted)

    # Timing
    created_at: datetime = Field(default_factory=utc_now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def progress_percent(self) -> float:
        if self.total_tables == 0:
            return 0.0
        return (self.processed_tables / self.total_tables) * 100


class SchemaIndexJobResponse(BaseModel):
    """Response for schema index job status."""

    id: str
    tool_config_id: str
    status: SchemaIndexStatus
    index_name: str
    progress_percent: float
    total_tables: int
    processed_tables: int
    introspected_tables: int = 0
    total_chunks: int
    processed_chunks: int
    error_message: Optional[str] = None
    cancel_requested: bool = False
    status_detail: Optional[str] = None
    # Timing
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class TriggerSchemaIndexRequest(SearchRebuildRequest):
    """Request to trigger schema indexing for a tool config."""

    full_reindex: bool = Field(
        default=False,
        description="If true, re-index all tables regardless of change detection",
    )


class TableSchemaInfo(BaseModel):
    """Information about a single table's schema."""

    table_schema: str = Field(description="Database schema name (e.g., 'public', 'dbo')")
    table_name: str = Field(description="Table name")
    full_name: str = Field(description="Fully qualified name (schema.table)")
    table_type: str = Field(default="TABLE", description="TABLE or VIEW")
    table_comment: Optional[str] = Field(default=None, description="Table/view description or comment")
    columns: List[dict] = Field(
        default_factory=list,
        description="List of column definitions with name, type, nullable, default, comment",
    )
    primary_key: List[str] = Field(default_factory=list, description="List of primary key column names")
    foreign_keys: List[dict] = Field(
        default_factory=list,
        description="List of foreign key relationships",
    )
    indexes: List[dict] = Field(default_factory=list, description="List of index definitions")
    check_constraints: List[dict] = Field(
        default_factory=list,
        description="List of check constraints with name and definition",
    )
    row_count_estimate: Optional[int] = Field(default=None, description="Estimated row count (if available)")

    def to_embedding_text(self) -> str:
        """Convert table schema to text suitable for embedding.

        Format designed for semantic search - includes all relevant details
        in a structured but natural language format.
        """
        lines = []

        # Header with table type
        table_type = self.table_type.upper()
        lines.append(f"# {table_type}: {self.full_name}")
        if self.table_comment:
            lines.append(f"Description: {self.table_comment}")
        if self.row_count_estimate:
            lines.append(f"Estimated rows: ~{self.row_count_estimate:,}")

        # Columns section
        lines.append("\n## Columns:")
        for col in self.columns:
            col_name = col.get("name", "")
            col_type = col.get("type", "")
            # Normalize nullable: handles bool, "YES"/"NO", "t"/"f" from various DBs
            raw_nullable = col.get("nullable", True)
            if isinstance(raw_nullable, str):
                is_nullable = raw_nullable.lower() in ("yes", "true", "t", "1")
            else:
                is_nullable = bool(raw_nullable)
            nullable = "NULL" if is_nullable else "NOT NULL"
            default = col.get("default", "")

            col_line = f"  - {col_name}: {col_type} {nullable}"
            if default:
                col_line += f" DEFAULT {default}"
            if col_name in self.primary_key:
                col_line += " [PRIMARY KEY]"
            # Include column comment/description if present
            col_comment = col.get("comment") or col.get("description")
            if col_comment:
                col_line += f" -- {col_comment}"
            lines.append(col_line)

        # Primary key section
        if self.primary_key:
            lines.append(f"\n## Primary Key: ({', '.join(self.primary_key)})")

        # Foreign keys section
        if self.foreign_keys:
            lines.append("\n## Foreign Keys:")
            for fk in self.foreign_keys:
                fk_name = fk.get("name", "")
                fk_columns = fk.get("columns", [])
                ref_table = fk.get("references_table", "")
                ref_columns = fk.get("references_columns", [])
                lines.append(f"  - {fk_name}: ({', '.join(fk_columns)}) -> {ref_table}({', '.join(ref_columns)})")

        # Check constraints section
        if self.check_constraints:
            lines.append("\n## Check Constraints:")
            for cc in self.check_constraints:
                cc_name = cc.get("name", "")
                cc_def = cc.get("definition", "")
                lines.append(f"  - {cc_name}: {cc_def}")

        # Indexes section
        if self.indexes:
            lines.append("\n## Indexes:")
            for idx in self.indexes:
                idx_name = idx.get("name", "")
                idx_columns = idx.get("columns", [])
                is_unique = "UNIQUE " if idx.get("unique", False) else ""
                lines.append(f"  - {is_unique}{idx_name}: ({', '.join(idx_columns)})")

        return "\n".join(lines)


# -----------------------------------------------------------------------------
# SolidWorks PDM Indexer Models
# -----------------------------------------------------------------------------


class PdmIndexStatus(str, Enum):
    """Status of a PDM indexing job."""

    PENDING = "pending"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PdmIndexJob(BaseModel):
    """A PDM metadata indexing job for SolidWorks PDM tools."""

    id: str
    tool_config_id: str
    status: PdmIndexStatus = PdmIndexStatus.PENDING
    index_name: str
    current_step: Optional[str] = None  # Current processing step for UI display

    # Progress tracking
    total_documents: int = 0
    processed_documents: int = 0
    skipped_documents: int = 0  # Unchanged documents
    extracted_documents: int = 0  # Documents extracted from PDM
    total_chunks: int = 0
    processed_chunks: int = 0
    error_message: Optional[str] = None
    cancel_requested: bool = False

    # Timing
    created_at: datetime = Field(default_factory=utc_now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def progress_percent(self) -> float:
        if self.total_documents == 0:
            return 0.0
        return ((self.processed_documents + self.skipped_documents) / self.total_documents) * 100


class PdmIndexJobResponse(BaseModel):
    """Response for PDM index job status."""

    id: str
    tool_config_id: str
    status: PdmIndexStatus
    index_name: str
    current_step: Optional[str] = None
    progress_percent: float
    total_documents: int
    processed_documents: int
    skipped_documents: int
    extracted_documents: int = 0
    total_chunks: int
    processed_chunks: int
    error_message: Optional[str] = None
    cancel_requested: bool = False
    # Timing
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class TriggerPdmIndexRequest(SearchRebuildRequest):
    """Request to trigger PDM indexing for a tool config."""

    full_reindex: bool = Field(
        default=False,
        description="If true, re-index all documents regardless of change detection",
    )


class PdmDocumentInfo(BaseModel):
    """Information about a single PDM document."""

    document_id: int = Field(description="PDM DocumentID from SQL Server")
    filename: str = Field(description="Document filename (e.g., SW-24779.SLDPRT)")
    document_type: str = Field(description="File extension type (SLDPRT, SLDASM, SLDDRW)")
    folder_path: Optional[str] = Field(default=None, description="Folder path in PDM vault")
    revision_no: int = Field(default=1, description="Current revision number")

    # Variables from PDM
    part_number: Optional[str] = Field(default=None, description="Part number variable")
    description: Optional[str] = Field(default=None, description="Description variable")
    material: Optional[str] = Field(default=None, description="Material variable")
    author: Optional[str] = Field(default=None, description="Author/creator")
    stocked_status: Optional[str] = Field(default=None, description="Stocked status (STOCKED, BUILT, etc.)")

    # Additional variables as dict
    variables: dict = Field(default_factory=dict, description="All extracted PDM variables")

    # BOM data (for assemblies)
    bom_components: List[dict] = Field(default_factory=list, description="List of BOM child components")

    # Configurations
    configurations: List[dict] = Field(
        default_factory=list,
        description="List of configurations with their part numbers",
    )

    def to_embedding_text(self) -> str:
        """Convert PDM document to text suitable for embedding.

        Format designed for semantic search - includes all relevant details
        in a structured but natural language format.
        """
        lines = []

        # Header with document type
        doc_type_map = {
            "SLDPRT": "PART",
            "SLDASM": "ASSEMBLY",
            "SLDDRW": "DRAWING",
        }
        display_type = doc_type_map.get(self.document_type.upper(), self.document_type)
        lines.append(f"# {display_type}: {self.filename}")

        # Identification section
        lines.append("\n## Identification")
        if self.part_number:
            lines.append(f"- Part Number: {self.part_number}")
        lines.append(f"- Filename: {self.filename}")
        if self.folder_path:
            lines.append(f"- Folder: {self.folder_path}")
        lines.append(f"- Revision: {self.revision_no}")

        # Properties section
        if self.description or self.material or self.stocked_status or self.author:
            lines.append("\n## Properties")
            if self.description:
                lines.append(f"- Description: {self.description}")
            if self.material:
                lines.append(f"- Material: {self.material}")
            if self.stocked_status:
                lines.append(f"- Stocked Status: {self.stocked_status}")
            if self.author:
                lines.append(f"- Author: {self.author}")

        # Additional variables
        extra_vars = {
            k: v
            for k, v in self.variables.items()
            if k
            not in (
                "Part Number",
                "Description",
                "Material",
                "Stocked Status",
                "Author",
            )
            and v
        }
        if extra_vars:
            lines.append("\n## Additional Properties")
            for name, value in sorted(extra_vars.items()):
                lines.append(f"- {name}: {value}")

        # Configurations - only include if they have meaningful data
        # Skip configs that only have a name (like "@" or "Default") with no PartNumber/Description
        if self.configurations:
            config_lines = []
            for config in self.configurations:
                config_name = config.get("name", "Default")
                config_pn = config.get("part_number", "")
                config_desc = config.get("description", "")
                # Only include configurations with actual part number or description data
                if config_pn or config_desc:
                    config_line = f"- {config_name}"
                    if config_pn:
                        config_line += f": Part Number {config_pn}"
                    if config_desc:
                        config_line += f', Description "{config_desc}"'
                    config_lines.append(config_line)
            if config_lines:
                lines.append("\n## Configurations")
                lines.extend(config_lines)

        # BOM Components (for assemblies)
        if self.bom_components:
            lines.append("\n## BOM Components")
            for i, comp in enumerate(self.bom_components[:50], 1):  # Limit to 50
                comp_name = comp.get("filename", "")
                comp_pn = comp.get("part_number", "")
                comp_qty = comp.get("quantity", 1)
                comp_config = comp.get("configuration", "")
                comp_line = f"{i}. {comp_name}"
                if comp_config:
                    comp_line += f" (Config: {comp_config})"
                if comp_pn:
                    comp_line += f" - PN: {comp_pn}"
                comp_line += f" - Qty: {comp_qty}"
                lines.append(comp_line)
            if len(self.bom_components) > 50:
                lines.append(f"... and {len(self.bom_components) - 50} more components")

        return "\n".join(lines)

    def compute_metadata_hash(self) -> str:
        """Compute a hash of the document metadata for change detection."""
        data = {
            "filename": self.filename,
            "revision_no": self.revision_no,
            "variables": self.variables,
            "configurations": self.configurations,
            "bom_components": self.bom_components,
        }
        content = json.dumps(data, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:32]


class SolidworksPdmConnectionConfig(BaseModel):
    """Connection configuration for SolidWorks PDM indexer tool."""

    search_mode: SearchMode | None = None
    # MSSQL Connection (same as MssqlConnectionConfig)
    host: str = Field(description="PDM SQL Server hostname or IP")
    port: int = Field(default=1433, ge=1, le=65535, description="SQL Server port")
    user: str = Field(description="SQL Server username (readonly recommended)")
    password: str = Field(default="", description="SQL Server password")
    database: str = Field(description="PDM database name (e.g., 'HAM-PDM')")
    # SSH tunnel configuration
    ssh_tunnel_enabled: bool = Field(default=False, description="Use SSH tunnel for database connection")
    ssh_tunnel_host: str = Field(default="", description="SSH server hostname for tunnel")
    ssh_tunnel_port: int = Field(default=22, ge=1, le=65535, description="SSH server port")
    ssh_tunnel_user: str = Field(default="", description="SSH username")
    ssh_tunnel_password: str = Field(default="", description="SSH password (if not using key)")
    ssh_tunnel_key_path: str = Field(default="", description="Path to SSH private key")
    ssh_tunnel_key_content: str = Field(default="", description="SSH private key content (preferred over path)")
    ssh_tunnel_key_passphrase: str = Field(default="", description="Passphrase for encrypted SSH key")
    ssh_tunnel_public_key: str = Field(default="", description="SSH public key for generated keypairs")

    # Document filtering
    file_extensions: List[str] = Field(
        default=["SLDPRT", "SLDASM", "SLDDRW"],
        description="File extensions to index (without dot)",
    )
    exclude_deleted: bool = Field(default=True, description="Exclude deleted documents")

    # Metadata extraction
    variable_names: List[str] = Field(
        default=[
            "Part Number",
            "Description",
            "Material",
            "Author",
            "Stocked Status",
            "Finish",
            "Weight",
            "Cost",
        ],
        description="PDM variable names to extract and index",
    )
    include_bom: bool = Field(default=True, description="Include BOM relationships for assemblies")
    include_folder_path: bool = Field(default=True, description="Include folder path in indexed content")
    include_configurations: bool = Field(default=True, description="Include configuration data")

    # Indexing options
    max_documents: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum number of documents to index (for testing, None = all)",
    )
    # Automatic indexing is opt-in.  Legacy configs without these keys remain
    # manual-only.
    reindex_interval_hours: int = Field(default=0, ge=0, le=8760, description="Automatic incremental re-index interval; 0 disables scheduling")
    reindex_start_minute: Optional[int] = Field(default=None, ge=0, le=1439, description="Optional local minutes after midnight schedule anchor")
    reindex_timezone: Optional[str] = Field(default=None, description="IANA timezone for the optional schedule anchor")


class PdmPropertyValueModel(BaseModel):
    """A resolved PDM variable value at a checked-in revision."""

    variable_id: int = Field(description="Vault-local PDM variable identifier")
    variable_name: str = Field(description="PDM variable name")
    value_text: str = Field(default="", description="Raw PDM text value")
    is_blank: bool = Field(default=False, description="Whether this is an explicit blank value")
    origin_revision: int = Field(description="Revision from which the value was resolved")
    project_scope_id: Optional[int] = Field(default=None, description="PDM project scope identifier")
    value_int: Optional[int] = Field(default=None, description="Raw integer value")
    value_float: Optional[float] = Field(default=None, description="Raw floating-point value")
    value_date: Optional[str] = Field(default=None, description="Raw ISO 8601 date value")


class PdmConfigurationStateModel(BaseModel):
    """Resolved PDM values for one configuration."""

    configuration_id: int = Field(description="PDM configuration identifier")
    name: str = Field(description="PDM configuration name")
    values: Dict[str, PdmPropertyValueModel] = Field(
        default_factory=dict,
        description="Resolved values keyed by variable name",
    )


class PdmBomComponentModel(BaseModel):
    """A PDM BOM child with unknown quantities preserved as null."""

    document_id: int = Field(description="PDM child document identifier")
    filename: str = Field(default="", description="Child document filename")
    configuration: str = Field(default="", description="Child configuration name")
    quantity: Optional[int] = Field(default=None, description="BOM quantity when known")


class PdmDocumentStateModel(BaseModel):
    """Lossless-enough checked-in PDM document snapshot."""

    document_id: int = Field(description="PDM DocumentID from SQL Server")
    filename: str = Field(description="Document filename")
    document_type: str = Field(default="UNKNOWN", description="PDM file extension type")
    target_revision: int = Field(default=1, description="Checked-in target revision")
    folder_paths: List[str] = Field(default_factory=list, description="PDM folder memberships")
    part_number: Optional[str] = Field(default=None, description="Role-mapped part number")
    description: Optional[str] = Field(default=None, description="Role-mapped description")
    document_values: Dict[str, PdmPropertyValueModel] = Field(
        default_factory=dict,
        description="Resolved document-scope values keyed by variable name",
    )
    configurations: List[PdmConfigurationStateModel] = Field(
        default_factory=list,
        description="Resolved named configuration states",
    )
    bom_components: List[PdmBomComponentModel] = Field(
        default_factory=list,
        description="BOM child components",
    )
    membership_fallback: bool = Field(
        default=False,
        description="Whether configurations were derived from eligible values",
    )
    has_beyond_latest_values: bool = Field(
        default=False,
        description="Whether values beyond the checked-in revision were found",
    )
    warnings: List[str] = Field(default_factory=list, description="Extraction warnings")

    @staticmethod
    def _sorted_values(values: Dict[str, PdmPropertyValueModel]) -> List[PdmPropertyValueModel]:
        return sorted(values.values(), key=lambda value: (value.variable_id, value.variable_name))

    @classmethod
    def _normalized_values(cls, values: Dict[str, PdmPropertyValueModel]) -> Dict[str, Dict[str, Any]]:
        return {value.variable_name: value.model_dump() for value in cls._sorted_values(values)}

    def to_embedding_text(self) -> str:
        """Convert this checked-in PDM snapshot into deterministic embedding text."""
        doc_type_map = {
            "SLDPRT": "PART",
            "SLDASM": "ASSEMBLY",
            "SLDDRW": "DRAWING",
        }
        display_type = doc_type_map.get(self.document_type.upper(), self.document_type)
        lines = [f"# {display_type}: {self.filename}", "\n## Identification"]

        if self.part_number:
            lines.append(f"- Part Number: {self.part_number}")
        lines.append(f"- Filename: {self.filename}")
        for folder_path in sorted(self.folder_paths):
            lines.append(f"- Folder: {folder_path}")
        lines.append(f"- Revision: {self.target_revision}")

        document_values = [value for value in self._sorted_values(self.document_values) if not value.is_blank and value.value_text != ""]
        if document_values:
            lines.append("\n## Properties")
            for value in document_values:
                lines.append(f"- {value.variable_name}: {value.value_text}")

        configurations = sorted(self.configurations, key=lambda configuration: configuration.configuration_id)
        if configurations:
            lines.append("\n## Configurations")
            for configuration in configurations:
                lines.append(f"- {configuration.name}")
                for value in self._sorted_values(configuration.values):
                    if not value.is_blank and value.value_text != "":
                        lines.append(f"  - {value.variable_name}: {value.value_text}")

        bom_components = sorted(
            self.bom_components,
            key=lambda component: (component.document_id, component.configuration),
        )
        if bom_components:
            lines.append("\n## BOM Components")
            for index, component in enumerate(bom_components[:50], 1):
                line = f"{index}. {component.filename} (Config: {component.configuration})"
                if component.quantity is not None:
                    line += f" - Qty: {component.quantity}"
                lines.append(line)
            if len(bom_components) > 50:
                lines.append(f"... and {len(bom_components) - 50} more components")

        return "\n".join(lines)

    def compute_metadata_hash(self) -> str:
        """Compute a deterministic hash for checked-in PDM snapshot changes."""
        configurations = [
            {
                "configuration_id": configuration.configuration_id,
                "name": configuration.name,
                "values": self._normalized_values(configuration.values),
            }
            for configuration in sorted(
                self.configurations,
                key=lambda configuration: configuration.configuration_id,
            )
        ]
        bom_components = [
            component.model_dump()
            for component in sorted(
                self.bom_components,
                key=lambda component: (component.document_id, component.configuration),
            )
        ]
        data = {
            "document_id": self.document_id,
            "filename": self.filename,
            "target_revision": self.target_revision,
            "folder_paths": sorted(self.folder_paths),
            "document_values": self._normalized_values(self.document_values),
            "configurations": configurations,
            "bom_components": bom_components,
            "membership_fallback": self.membership_fallback,
            "has_beyond_latest_values": self.has_beyond_latest_values,
        }
        content = json.dumps(data, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:32]


class PdmIndexStatusResponse(BaseModel):
    """Response for PDM index status."""

    enabled: bool = Field(description="Whether PDM indexing is configured")
    last_indexed: Optional[str] = Field(default=None, description="Timestamp of last successful index")
    document_count: int = Field(default=0, description="Number of indexed documents")
    embedding_count: int = Field(default=0, description="Number of embeddings stored")
    current_job: Optional[PdmIndexJobResponse] = Field(default=None, description="Currently active indexing job")
