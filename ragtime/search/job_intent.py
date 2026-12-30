"""Private, durable replay contract for filesystem, database schema and PDM jobs."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragtime.core.database import get_db
from ragtime.core.model_providers import resolve_provider_base_url
from ragtime.indexer.models import SCHEMA_INDEXER_CAPABLE_TOOL_TYPES, AppSettings, SearchMode, ToolConfig, ToolType
from ragtime.indexer.repository import repository
from ragtime.search.contracts import SearchGeneration, SearchScope
from ragtime.search.storage import SearchStore

_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]+$", max_length=256)]
_TOOL_TYPES = {
    "filesystem": {ToolType.FILESYSTEM_INDEXER},
    "schema": SCHEMA_INDEXER_CAPABLE_TOOL_TYPES,
    "pdm": {ToolType.SOLIDWORKS_PDM},
}

# Only identity and selection fields participate. In particular, a password
# rotation or a schedule/timestamp update must not change the requested work.
_SOURCE_FIELDS = frozenset(
    """
    index_name vector_store_type mount_type base_path smb_host smb_share smb_user smb_domain
    nfs_host nfs_export nfs_options file_patterns exclude_patterns recursive chunk_size chunk_overlap
    max_file_size_mb max_total_files ocr_mode ocr_provider ocr_vision_model
    host port database user container docker_network docker_ssh_enabled docker_ssh_host
    docker_ssh_port docker_ssh_user ssh_tunnel_enabled ssh_tunnel_host ssh_tunnel_port ssh_tunnel_user
    file_extensions exclude_deleted variable_names include_bom include_folder_path include_configurations max_documents
    """.split()
)


class JobIntentError(ValueError):
    """Safe to return to an admin without including any connection details."""

    def __init__(self) -> None:
        super().__init__(
            "The original indexing choice could not be verified. Start a new incremental refresh or explicitly choose a full rebuild. "
            "A full PDM rebuild removes missing documents. External embedding providers may charge for indexing."
        )


class JobIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)

    version: Literal["v1"]
    source: Literal["filesystem", "schema", "pdm"]
    tool_config_id: _Identifier
    base_generation: _Identifier | None
    full_reindex: bool
    search_mode: SearchMode | None
    adopt_search_settings: bool
    effective_mode: SearchMode
    source_digest: _Digest
    provider_digest: _Digest | None

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if self.adopt_search_settings and (not self.full_reindex or self.search_mode != self.effective_mode):
            raise ValueError("Invalid adoption action")
        if (self.effective_mode == "hybrid") != (self.provider_digest is not None):
            raise ValueError("Invalid embedding selection")
        return self


@dataclass(frozen=True, repr=False)
class JobContext:
    """One verified snapshot for execution. Only intent belongs in the job row."""

    intent: JobIntent
    connection_config: dict[str, Any]
    tool_type: str
    tool_name: str
    settings: AppSettings
    active: SearchGeneration | None


def load_retry_intent(row: Any, scope: SearchScope) -> JobIntent:
    try:
        intent = JobIntent.model_validate(getattr(row, "searchIntent", None))
    except ValidationError:
        raise JobIntentError() from None
    if getattr(row, "toolConfigId", None) != scope.index_id or (intent.source, intent.tool_config_id) != (scope.source, scope.index_id):
        raise JobIntentError()
    return intent


def _require_tool(tool: ToolConfig | None, scope: SearchScope) -> ToolConfig:
    if not tool or tool.id != scope.index_id or not tool.enabled or tool.tool_type not in _TOOL_TYPES.get(scope.source, ()):
        raise JobIntentError()
    return tool


def _digest(*values: object) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _source_digest(tool: ToolConfig) -> str:
    fields = {key: value for key, value in tool.connection_config.items() if key in _SOURCE_FIELDS}
    return _digest(tool.id, tool.tool_type, tool.name, fields)


def _provider_digest(settings: AppSettings) -> str:
    provider = settings.embedding_provider
    if provider == "builtin":
        return _digest(provider)
    endpoint = resolve_provider_base_url(settings, provider, "embedding")
    return _digest(provider, settings.embedding_model, settings.embedding_dimensions, endpoint)


async def prepare_job(
    scope: SearchScope,
    *,
    full_reindex: bool,
    search_mode: str | None = None,
    adopt_search_settings: bool = False,
    retry_intent: JobIntent | None = None,
) -> JobContext:
    """Bind an admission to authoritative inputs, or compare them to a previous admission."""
    tool = _require_tool(await repository.get_tool_config(scope.index_id), scope)
    active = await SearchStore(await get_db()).active(scope)
    if active and active.scope != scope:
        raise JobIntentError()
    settings = await repository.get_settings()
    config = deepcopy(tool.connection_config)
    if active and not adopt_search_settings:
        if search_mode is not None and search_mode != active.policy.mode:
            raise JobIntentError()
        effective = "text" if settings.search_mode == "text" else active.policy.mode
    else:
        # A saved tool mode is not consent to embed while the server is set to text.
        effective = search_mode or ("text" if settings.search_mode == "text" else config.get("search_mode") or settings.search_mode)
    try:
        intent = JobIntent.model_validate(
            {
                "version": "v1",
                "source": scope.source,
                "tool_config_id": scope.index_id,
                "base_generation": active.generation if active else None,
                "full_reindex": full_reindex,
                "search_mode": search_mode,
                "adopt_search_settings": adopt_search_settings,
                "effective_mode": effective,
                "source_digest": _source_digest(tool),
                "provider_digest": _provider_digest(settings) if effective == "hybrid" else None,
            }
        )
    except (ValueError, TypeError):
        raise JobIntentError() from None
    if retry_intent is not None and intent != retry_intent:
        raise JobIntentError()
    snapshot = settings.model_copy(deep=True, update={"search_mode": intent.effective_mode})
    return JobContext(intent, config, tool.tool_type.value, tool.name, snapshot, active)


async def verify_job(intent: JobIntent) -> JobContext:
    """Recheck at retry and worker entry; mutable defaults never rewrite an admitted action."""
    return await prepare_job(
        SearchScope(intent.source, intent.tool_config_id),
        full_reindex=intent.full_reindex,
        search_mode=intent.search_mode,
        adopt_search_settings=intent.adopt_search_settings,
        retry_intent=intent,
    )


async def check_source(tx: Any, intent: JobIntent) -> None:
    """Call inside the publication transaction, after its ownership or scope lock. Reads only through tx."""
    tool = _require_tool(await repository.get_tool_config(intent.tool_config_id, tx=tx), SearchScope(intent.source, intent.tool_config_id))
    if _source_digest(tool) != intent.source_digest:
        raise JobIntentError()
