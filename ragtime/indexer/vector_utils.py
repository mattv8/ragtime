"""Shared helpers for pgvector and embedding model setup used by indexers.

This module centralizes:
- pgvector extension and column management
- Embedding model factory (get_embeddings_model)
- pgvector similarity search (search_pgvector_embeddings)
- Embedding dimension warnings
- FAISS docstore stats (count_faiss_docstore_stats)
"""

import asyncio
import math
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

import httpx
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from ragtime.core import openrouter
from ragtime.core.app_setting_defaults import DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS
from ragtime.core.app_settings import get_app_settings
from ragtime.core.database import get_db
from ragtime.core.logging import get_logger
from ragtime.core.model_providers import get_provider, resolve_provider_api_key
from ragtime.core.openai_codex_auth import ensure_openai_codex_token_fresh
from ragtime.core.openai_compatible import normalize_base_url
from ragtime.core.openai_compatible_client import compatible_embedding_options
from ragtime.indexer.embedding_errors import (
    EmbeddingFailureKind,
    EmbeddingOperationError,
    GuardedEmbeddings,
    build_embedding_configuration_error,
)
from ragtime.indexer.faiss_docstore_stats import (
    FAISS_SOURCE_METADATA_KEYS,
    count_faiss_docstore_stats,
)
from ragtime.search.policy import policy_from_settings

logger = get_logger(__name__)

PGVECTOR_MAX_INDEX_DIM = 2000
_PGVECTOR_VALIDATED = False
FILESYSTEM_STAGING_PREFIX = "__filesystem_staging__"


def public_index_name(name: str) -> bool:
    """Only published general indexes may be selected by their public name."""
    return bool(name and name.strip()) and not name.strip().lower().startswith((".", FILESYSTEM_STAGING_PREFIX, "userspace_")) and ".previous-" not in name


# Default column sets for common embedding tables
# Base columns shared across all embedding tables
BASE_EMBEDDING_COLUMNS = [
    "id",
    "index_name",
    "content",
    "metadata",
]

FILESYSTEM_COLUMNS = [
    "id",
    "index_name",
    "file_path",
    "chunk_index",
    "content",
    "metadata",
]

PDM_COLUMNS = [
    "id",
    "index_name",
    "document_id",
    "document_type",
    "content",
    "part_number",
    "filename",
    "folder_path",
    "metadata",
]

# Schema columns - same structure as filesystem but with table-specific fields
SCHEMA_COLUMNS = [
    "id",
    "index_name",
    "table_name",
    "table_schema",
    "content",
    "metadata",
]


def _get_setting(settings: Any, key: str, default: Any = None) -> Any:
    """Retrieve a setting whether provided as mapping or attribute container."""
    if isinstance(settings, Mapping):
        return settings.get(key, default)
    return getattr(settings, key, default)


async def ensure_pgvector_extension(logger_override=None) -> bool:
    """Ensure the pgvector extension exists (cached after first success)."""
    global _PGVECTOR_VALIDATED
    log = logger_override or logger

    if _PGVECTOR_VALIDATED:
        return True

    try:
        db = await get_db()
        result = await db.query_raw("SELECT 1 FROM pg_extension WHERE extname = 'vector'")

        if not result:
            log.info("pgvector extension not found, attempting to create...")
            await db.execute_raw("CREATE EXTENSION IF NOT EXISTS vector")

        _PGVECTOR_VALIDATED = True
        return True
    except Exception as exc:  # pragma: no cover - defensive logging
        log.error(
            "pgvector extension is unavailable. Ensure the database user can run CREATE EXTENSION vector: %s",
            exc,
        )
        return False


async def ensure_embedding_column(
    table_name: str,
    index_name: str,
    embedding_dim: int,
    *,
    logger_override=None,
    schema: str = "public",
    index_lists: int = 100,
    max_index_dim: int = PGVECTOR_MAX_INDEX_DIM,
) -> bool:
    """Ensure embedding column and index exist with the requested dimension."""
    log = logger_override or logger

    try:
        db = await get_db()
        result = await db.query_raw(f"""
            SELECT a.atttypmod AS typmod
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            JOIN pg_namespace n ON c.relnamespace = n.oid
            WHERE c.relname = '{table_name}'
              AND n.nspname = '{schema}'
              AND a.attname = 'embedding'
              AND a.attnum > 0
              AND NOT a.attisdropped
        """)

        if not result:
            log.info(f"Adding embedding column to {table_name} (vector({embedding_dim}))")
            await db.execute_raw(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS embedding vector({embedding_dim})")
        elif result[0].get("typmod") != embedding_dim:
            raise ValueError(
                f"Shared {table_name} embedding dimension {result[0].get('typmod')} is incompatible with {embedding_dim}; "
                "use the existing model or explicitly migrate storage."
            )

        if embedding_dim > max_index_dim:
            log.warning(
                f"Embedding dimension {embedding_dim} exceeds pgvector's {max_index_dim}-dim index limit. "
                "Using exact search; drop or reduce dimensions to enable IVFFlat indexing."
            )
            await db.execute_raw(f"DROP INDEX IF EXISTS {index_name}")
            return True

        index_info = await db.query_raw(f"""
            SELECT 1
            FROM pg_index i
            JOIN pg_class c ON i.indexrelid = c.oid
            WHERE c.relname = '{index_name}'
        """)

        if not index_info:
            await db.execute_raw(f"DROP INDEX IF EXISTS {index_name}")
            log.info(f"Creating IVFFlat index for {table_name} embeddings with dimension {embedding_dim}")
            await db.execute_raw(f"""
                CREATE INDEX {index_name}
                ON {table_name}
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = {index_lists})
            """)

        return True

    except Exception as exc:  # pragma: no cover - defensive logging
        error_msg = f"Error ensuring embedding column for {table_name}: {exc}"
        log.error(error_msg)
        raise RuntimeError(error_msg) from exc


# =============================================================================
# Sub-batched Embedding (Event Loop Friendly)
# =============================================================================

# Maximum chunks per embedding API call to avoid blocking too long
EMBEDDING_SUB_BATCH_SIZE = 50


async def _get_embedding_timeout() -> float:
    """Read the per sub-batch embedding timeout from app settings."""
    try:
        settings = await get_app_settings()
        timeout_seconds = _get_setting(
            settings,
            "ollama_embedding_timeout_seconds",
            DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS,
        )
        return max(1.0, float(timeout_seconds))
    except (TypeError, ValueError) as exc:
        logger.debug("Invalid embedding timeout setting: %s", exc)
    except Exception as exc:
        logger.debug("Could not read embedding timeout setting: %s", exc)
        return float(DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS)

    return float(DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS)


class EmbeddingBatchTimeoutError(RuntimeError):
    """Raised when one embedding sub-batch exceeds the configured timeout."""


async def embed_documents_subbatched(
    embeddings,
    texts: List[str],
    *,
    sub_batch_size: int = EMBEDDING_SUB_BATCH_SIZE,
    logger_override=None,
    resource_job_id: str | None = None,
) -> List[List[float]]:
    """Generate embeddings in sub-batches with event loop yields.

    This prevents long-running embedding calls from blocking the event loop,
    keeping the server responsive during large indexing jobs.

    Args:
        embeddings: The embedding model instance (OllamaEmbeddings, OpenAIEmbeddings, etc.)
        texts: List of text chunks to embed
        sub_batch_size: Number of chunks per API call (default 50)
        logger_override: Optional logger for sub-batch progress

    Returns:
        List of embedding vectors matching the input texts
    """
    log = logger_override or logger

    if not texts:
        return []

    all_embeddings: List[List[float]] = []
    total = len(texts)
    batch_start = 0
    current_sub_batch_size = max(1, sub_batch_size)
    builtin = getattr(embeddings, "provider", None) == "builtin"
    uses_ollama = _uses_ollama_embeddings(embeddings)
    embedding_timeout = None if builtin else await _get_embedding_timeout()

    while batch_start < total:
        batch_end = min(batch_start + current_sub_batch_size, total)
        batch_texts = texts[batch_start:batch_end]

        try:
            if builtin:
                # The local scheduler owns admission and cancellation for each batch.
                batch_embeddings = await embeddings.aembed_documents(batch_texts)
            elif resource_job_id:
                # Provider requests execute in the API process, so they acquire
                # their own lease rather than using the subprocess supervisor.
                from ragtime.indexer.resource_governor import resource_governor

                provider_key = f"{getattr(embeddings, 'provider', type(embeddings).__name__)}:{getattr(embeddings, 'model', '')}"
                request = resource_governor.estimate_request(
                    job_id=resource_job_id,
                    stage="embedding",
                    text_bytes=sum(len(text.encode("utf-8")) for text in batch_texts),
                    record_count=len(batch_texts),
                    cpu_slots=0,
                    provider_key=provider_key,
                )
                started = time.monotonic()
                try:
                    # The lease is deliberately scoped to one provider request.
                    # Retried sub-batches must re-enter admission rather than
                    # retaining a provider slot while backing off.
                    async with resource_governor.acquire(request):
                        batch_embeddings = await _embed_documents_guarded(embeddings, batch_texts, logger_override=log, timeout_seconds=embedding_timeout)
                except BaseException as exc:
                    resource_governor.record_outcome(
                        stage="embedding",
                        elapsed_seconds=time.monotonic() - started,
                        provider_key=provider_key,
                        throttled="rate" in str(exc).lower(),
                        failed=True,
                    )
                    raise
                else:
                    resource_governor.record_outcome(
                        stage="embedding",
                        elapsed_seconds=time.monotonic() - started,
                        provider_key=provider_key,
                    )
            else:
                batch_embeddings = await _embed_documents_guarded(embeddings, batch_texts, logger_override=log, timeout_seconds=embedding_timeout)
        except EmbeddingBatchTimeoutError as exc:
            if len(batch_texts) > 1 and current_sub_batch_size > 1:
                next_batch_size = max(1, current_sub_batch_size // 2)
                if next_batch_size != current_sub_batch_size:
                    log.warning(
                        "Embedding sub-batch timed out for %d chunks; retrying with batch size %d",
                        len(batch_texts),
                        next_batch_size,
                    )
                    current_sub_batch_size = next_batch_size
                    await asyncio.sleep(0.5)
                    continue
            raise exc

        all_embeddings.extend(batch_embeddings)
        batch_start = batch_end

        if uses_ollama and current_sub_batch_size < sub_batch_size:
            current_sub_batch_size = min(sub_batch_size, current_sub_batch_size * 2)

        # Yield to event loop after each sub-batch with a real time delay.
        # asyncio.sleep(0) only switches to ready coroutines; a small delay
        # ensures uvicorn can actually process pending HTTP requests.
        await asyncio.sleep(0.01)

        # Log progress for large batches
        if total > sub_batch_size * 2:
            log.debug(f"Embedded sub-batch {batch_start // sub_batch_size + 1}/{(total + sub_batch_size - 1) // sub_batch_size} ({batch_end}/{total} chunks)")

    return all_embeddings


def _uses_ollama_embeddings(embeddings: Any) -> bool:
    """Detect Ollama embedding clients so we can apply shared guardrails."""
    provider = getattr(embeddings, "provider", None)
    if isinstance(provider, str) and provider.lower() == "ollama":
        return True
    embedding_type = type(embeddings)
    module_name = getattr(embedding_type, "__module__", "").lower()
    class_name = getattr(embedding_type, "__name__", "").lower()
    return "ollama" in module_name or "ollama" in class_name


async def _embed_documents_guarded(
    embeddings,
    texts: List[str],
    *,
    logger_override=None,
    timeout_seconds: float | None = None,
) -> List[List[float]]:
    """Serialize Ollama embedding calls and bound their runtime."""
    log = logger_override or logger

    async def _run_embed() -> List[List[float]]:
        try:
            if hasattr(embeddings, "aembed_documents"):
                return await embeddings.aembed_documents(texts)
            embed_call = asyncio.to_thread(embeddings.embed_documents, texts)
            if timeout_seconds and timeout_seconds > 0:
                return await asyncio.wait_for(embed_call, timeout=timeout_seconds)
            return await embed_call
        except EmbeddingOperationError as exc:
            if exc.kind == EmbeddingFailureKind.TIMEOUT:
                effective_timeout = timeout_seconds or getattr(embeddings, "document_timeout_seconds", 0) or 0
                raise EmbeddingBatchTimeoutError(
                    f"Embedding provider timed out after {effective_timeout:.0f} seconds while processing {len(texts)} chunks"
                ) from exc
            raise
        except asyncio.TimeoutError as exc:
            effective_timeout = timeout_seconds or getattr(embeddings, "document_timeout_seconds", 0) or 0
            raise EmbeddingBatchTimeoutError(
                f"Embedding provider timed out after {effective_timeout:.0f} seconds while processing {len(texts)} chunks"
            ) from exc

    if _uses_ollama_embeddings(embeddings):
        from ragtime.core.ollama_concurrency import get_ollama_embedding_semaphore

        semaphore = await get_ollama_embedding_semaphore()
        async with semaphore:
            return await _run_embed()

    return await _run_embed()


class _BuiltinEmbeddings(Embeddings):
    """Bind the local scheduler to LangChain's FAISS interface and a fixed pack identity."""

    def __init__(self, client: Any, fingerprint: str) -> None:
        self._client = client
        self.provider = client.provider
        self.model = client.model
        self.endpoint = client.endpoint
        self.dimension = client.dimension
        self.fingerprint = fingerprint

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._client.aembed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await self._client.aembed_query(text)


async def get_external_embedding_dimension(settings: Any, *, search_mode: str | None = None) -> int | None:
    """Resolve a new external index's dimension, probing the selected model only as a last resort."""
    mode = _get_setting(settings, "search_mode", "hybrid") if search_mode is None else search_mode
    if mode == "text":
        return None
    if mode != "hybrid":
        raise ValueError("Index search mode must be hybrid or text")
    provider = _get_setting(settings, "embedding_provider", "builtin")
    if provider == "builtin":
        return None

    descriptor = get_provider(provider) if isinstance(provider, str) else None
    model = _get_setting(settings, "embedding_model")
    if not descriptor or not descriptor.supports_embeddings or descriptor.name != provider or not isinstance(model, str) or not model.strip():
        raise ValueError("An external index requires a supported provider and an explicit embedding model")

    if _get_setting(settings, "embedding_dimensions") is not None:
        return policy_from_settings(settings, search_mode=mode).dimension
    tracked = _get_setting(settings, "embedding_dimension")
    if isinstance(tracked, int) and not isinstance(tracked, bool) and tracked > 0:
        policy = policy_from_settings(settings, dimension=tracked, search_mode=mode)
        if policy.config_hash == _get_setting(settings, "embedding_config_hash"):
            return tracked

    embeddings = await get_embeddings_model(settings, search_mode=mode)
    if embeddings is None:
        raise build_embedding_configuration_error(settings, operation="configure")
    vector = await embeddings.aembed_query("test")
    if not vector or any(type(value) not in (float, int) or not math.isfinite(value) for value in vector):
        raise ValueError("Embedding provider returned an invalid probe vector")
    return len(vector)


async def get_embeddings_model(
    settings: Any,
    *,
    search_mode: str | None = None,
    allow_missing_api_key: bool = False,
    return_none_on_error: bool = False,
    logger_override=None,
) -> Embeddings | None:
    """Build an embeddings model from settings (dict or settings object)."""
    log = logger_override or logger

    mode = _get_setting(settings, "search_mode") if search_mode is None else search_mode
    if mode == "text":
        return None

    provider = str(_get_setting(settings, "embedding_provider", "ollama") or "").lower()
    if provider == "builtin":
        from ragtime.search.local import BUILTIN_MODEL, builtin_fingerprint, get_builtin_embeddings  # inline-import: keep; only for hybrid builtin requests.

        try:
            fingerprint = await asyncio.to_thread(builtin_fingerprint)
            if not fingerprint:
                raise ValueError("Unbound built-in embedding pack")
            return _BuiltinEmbeddings(get_builtin_embeddings(), fingerprint)
        except Exception as exc:
            if return_none_on_error or allow_missing_api_key:
                log.warning("Built-in embedding setup failed (%s)", type(exc).__name__)
                return None
            identity = {"embedding_provider": provider, "embedding_model": BUILTIN_MODEL}
            raise build_embedding_configuration_error(identity, operation="configure", cause=exc, endpoint=provider) from exc

    model = str(_get_setting(settings, "embedding_model", "") or "")
    dimensions = _get_setting(settings, "embedding_dimensions")
    configured_timeout = max(
        1.0,
        float(
            _get_setting(
                settings,
                "ollama_embedding_timeout_seconds",
                DEFAULT_OLLAMA_EMBEDDING_TIMEOUT_SECONDS,
            )
        ),
    )
    query_timeout = min(configured_timeout, 45.0)
    connect_timeout = min(query_timeout, 5.0)

    def _raise_configuration(message: str) -> None:
        if allow_missing_api_key or return_none_on_error:
            log.warning(message)
            raise StopAsyncIteration
        raise build_embedding_configuration_error(settings, operation="configure", cause=ValueError(message))

    def _build_guarded(
        *,
        factory,
        endpoint: str | None,
        common_kwargs: dict[str, Any],
        document_extra_kwargs: dict[str, Any] | None = None,
        query_extra_kwargs: dict[str, Any] | None = None,
    ) -> GuardedEmbeddings:
        document_kwargs = {**common_kwargs, **(document_extra_kwargs or {})}
        query_kwargs = {**common_kwargs, **(query_extra_kwargs or {})}
        return GuardedEmbeddings(
            provider=provider,
            model=model,
            endpoint=endpoint,
            document_embeddings=factory(**document_kwargs),
            query_embeddings=factory(**query_kwargs),
            document_timeout_seconds=configured_timeout,
            query_timeout_seconds=query_timeout,
        )

    if provider == "openai_compatible" and not model:
        try:
            _raise_configuration("OpenAI-compatible embeddings selected but no embedding model configured in Settings")
        except StopAsyncIteration:
            return None
    if not model:
        model = "nomic-embed-text"

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        from ragtime.core.ollama import KEEP_ALIVE, NUM_GPU

        base_url = _get_setting(settings, "ollama_base_url", "http://localhost:11434")
        return _build_guarded(
            factory=OllamaEmbeddings,
            endpoint=str(base_url),
            common_kwargs={"model": model, "base_url": base_url, "num_gpu": NUM_GPU, "keep_alive": KEEP_ALIVE},
            document_extra_kwargs={
                "sync_client_kwargs": {"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
                "async_client_kwargs": {"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            },
            query_extra_kwargs={
                "sync_client_kwargs": {"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
                "async_client_kwargs": {"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
            },
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        api_key = _get_setting(settings, "openai_api_key", "")
        if not api_key:
            message = "OpenAI embeddings selected but no API key configured in Settings"
            try:
                _raise_configuration(message)
            except StopAsyncIteration:
                return None

        kwargs: dict[str, Any] = {"model": model, "api_key": SecretStr(str(api_key))}
        if dimensions and str(model).startswith("text-embedding-3"):
            kwargs["dimensions"] = dimensions
            log.info(f"Using OpenAI embeddings with {dimensions} dimensions")
        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint="https://api.openai.com/v1",
            common_kwargs={**kwargs, "max_retries": 0},
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    if provider == "openai_codex":
        from langchain_openai import OpenAIEmbeddings

        settings_obj = SimpleNamespace(**settings) if isinstance(settings, dict) else settings
        try:
            token = await ensure_openai_codex_token_fresh(settings=settings_obj)
        except Exception as exc:
            if allow_missing_api_key or return_none_on_error:
                log.warning("OpenAI Codex token refresh failed (%s); reconnect OpenAI Codex in Settings.", type(exc).__name__)
                return None
            raise build_embedding_configuration_error(settings, operation="configure", cause=exc) from exc
        if not token:
            message = "OpenAI Codex embeddings selected but Codex is not authenticated"
            try:
                _raise_configuration(message)
            except StopAsyncIteration:
                return None

        kwargs = {
            "model": model,
            "api_key": SecretStr(token),
            "base_url": "https://api.openai.com/v1",
            "check_embedding_ctx_length": False,
            "max_retries": 0,
        }
        account_id = str(_get_setting(settings, "openai_codex_account_id", "") or "").strip()
        if account_id:
            kwargs["default_headers"] = {"ChatGPT-Account-Id": account_id}
        if dimensions and str(model).startswith("text-embedding-3"):
            kwargs["dimensions"] = dimensions
            log.info(f"Using OpenAI Codex embeddings with {dimensions} dimensions")
        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint="https://api.openai.com/v1",
            common_kwargs=kwargs,
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    if provider == "openrouter":
        from langchain_openai import OpenAIEmbeddings

        api_key = resolve_provider_api_key(settings, "openrouter", "embedding")
        if not api_key:
            message = "OpenRouter embeddings selected but no API key configured in Settings"
            try:
                _raise_configuration(message)
            except StopAsyncIteration:
                return None

        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint=openrouter.DEFAULT_BASE_URL,
            common_kwargs={
                "model": model,
                "api_key": SecretStr(str(api_key)),
                "base_url": openrouter.DEFAULT_BASE_URL,
                "check_embedding_ctx_length": False,
                "max_retries": 0,
            },
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    if provider == "openai_compatible":
        from langchain_openai import OpenAIEmbeddings

        base_url = str(_get_setting(settings, "openai_compatible_base_url", "") or "")
        if not base_url:
            message = "OpenAI-compatible embeddings selected but no API URL configured in Settings"
            try:
                _raise_configuration(message)
            except StopAsyncIteration:
                return None
        try:
            base_url = normalize_base_url(base_url)
        except Exception as exc:
            raise build_embedding_configuration_error(settings, operation="configure", cause=exc, endpoint=base_url) from exc
        api_key = str(_get_setting(settings, "openai_compatible_api_key", "") or "")
        client_options = compatible_embedding_options(api_key)
        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint=base_url,
            common_kwargs={
                "model": model,
                "base_url": base_url,
                "check_embedding_ctx_length": False,
                "max_retries": 0,
                "model_kwargs": {"encoding_format": "float"},
                **client_options,
            },
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    if provider == "llama_cpp":
        from langchain_openai import OpenAIEmbeddings

        base_url = str(_get_setting(settings, "llama_cpp_base_url", "http://host.docker.internal:8081") or "http://host.docker.internal:8081").rstrip("/")
        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint=f"{base_url}/v1",
            common_kwargs={
                "model": model,
                "api_key": SecretStr("llama-cpp-local"),
                "base_url": f"{base_url}/v1",
                "check_embedding_ctx_length": False,
                "max_retries": 0,
            },
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    if provider == "lmstudio":
        from langchain_openai import OpenAIEmbeddings

        base_url = str(_get_setting(settings, "lmstudio_base_url", "http://host.docker.internal:1234") or "http://host.docker.internal:1234").rstrip("/")
        api_key = str(_get_setting(settings, "lmstudio_api_key", "") or "lmstudio-local")
        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint=f"{base_url}/v1",
            common_kwargs={
                "model": model,
                "api_key": SecretStr(api_key),
                "base_url": f"{base_url}/v1",
                "check_embedding_ctx_length": False,
                "max_retries": 0,
            },
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    if provider == "omlx":
        from langchain_openai import OpenAIEmbeddings

        base_url = str(_get_setting(settings, "omlx_base_url", "http://host.docker.internal:8000") or "http://host.docker.internal:8000").rstrip("/")
        api_key = str(_get_setting(settings, "omlx_api_key", "") or "omlx-local")
        return _build_guarded(
            factory=OpenAIEmbeddings,
            endpoint=f"{base_url}/v1",
            common_kwargs={
                "model": model,
                "api_key": SecretStr(api_key),
                "base_url": f"{base_url}/v1",
                "check_embedding_ctx_length": False,
                "max_retries": 0,
            },
            document_extra_kwargs={"timeout": httpx.Timeout(configured_timeout, connect=min(configured_timeout, 5.0))},
            query_extra_kwargs={"timeout": httpx.Timeout(query_timeout, connect=connect_timeout)},
        )

    message = f"Unknown embedding provider: {provider}"
    if return_none_on_error:
        log.warning(message)
        return None
    raise build_embedding_configuration_error(settings, operation="configure", cause=ValueError(message))


# =============================================================================
# pgvector Similarity Search
# =============================================================================


async def search_pgvector_embeddings(
    table_name: str,
    query_embedding: List[float],
    *,
    index_name: Optional[str] = None,
    max_results: int = 10,
    columns: Optional[List[str]] = None,
    extra_where: Optional[str] = None,
    logger_override=None,
) -> List[Dict[str, Any]]:
    """
    Generic pgvector similarity search for any embeddings table.

    This is the canonical search implementation - all indexers should use this
    instead of duplicating the SQL pattern.

    Args:
        table_name: The embeddings table to search (e.g., 'filesystem_embeddings')
        query_embedding: The query vector
        index_name: Optional index name filter
        max_results: Maximum results to return
        columns: Columns to select (defaults vary by table, uses FILESYSTEM_COLUMNS)
        extra_where: Additional WHERE clause fragment (e.g., "AND document_type = 'SLDPRT'")
        logger_override: Optional logger to use

    Returns:
        List of dicts with selected columns plus 'similarity' score
    """
    log = logger_override or logger

    if columns is None:
        columns = FILESYSTEM_COLUMNS

    try:
        db = await get_db()

        # Build embedding vector string for SQL
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

        # Build WHERE clause components
        where_parts = []
        if table_name == "filesystem_embeddings":
            if index_name and index_name.startswith(FILESYSTEM_STAGING_PREFIX):
                raise ValueError("Filesystem staging indexes cannot be searched")
            where_parts.append(f"LEFT(index_name, {len(FILESYSTEM_STAGING_PREFIX)}) <> '{FILESYSTEM_STAGING_PREFIX}'")
        if index_name:
            # Escape single quotes to prevent SQL injection
            safe_index_name = index_name.replace("'", "''")
            where_parts.append(f"index_name = '{safe_index_name}'")
        if extra_where:
            where_parts.append(extra_where)

        where_clause = ""
        if where_parts:
            where_clause = "WHERE " + " AND ".join(where_parts)

        # Build column list
        column_list = ", ".join(columns)

        # Execute similarity search using cosine distance
        query = f"""
            SELECT
                {column_list},
                1 - (embedding <=> '{embedding_str}'::vector) as similarity
            FROM {table_name}
            {where_clause}
            ORDER BY embedding <=> '{embedding_str}'::vector
            LIMIT {max_results}
        """

        results = await db.query_raw(query)

        # Convert to list of dicts with proper types
        return [
            {
                **{col: row.get(col) for col in columns},
                "similarity": float(row.get("similarity", 0)),
            }
            for row in results
        ]

    except Exception as e:
        log.error(f"Error searching {table_name}: {e}")
        # Check if it's a pgvector not installed error
        if "vector" in str(e).lower() and "type" in str(e).lower():
            raise RuntimeError("pgvector extension not installed. Run: CREATE EXTENSION IF NOT EXISTS vector;") from e
        raise


async def get_pgvector_table_size_bytes(
    table_name: str,
    index_name: str,
    logger_override=None,
) -> int:
    """
    Calculate the total size in bytes of rows in a pgvector table for a given index.

    Uses PostgreSQL's pg_column_size to calculate the actual storage size of the
    rows matching the index_name.

    Args:
        table_name: The pgvector table name (e.g., 'filesystem_embeddings')
        index_name: The index name to filter by
        logger_override: Optional logger to use

    Returns:
        Total size in bytes
    """
    log = logger_override or logger
    try:
        db = await get_db()
        safe_index_name = index_name.replace("'", "''")

        result = await db.query_raw(f"""
            SELECT COALESCE(SUM(pg_column_size(t.*)), 0)::bigint as total_bytes
            FROM {table_name} t
            WHERE index_name = '{safe_index_name}'
        """)

        if result and result[0]["total_bytes"]:
            return int(result[0]["total_bytes"])
        return 0
    except Exception as e:
        log.error(f"Error calculating size for {table_name} index {index_name}: {e}")
        return 0


# =============================================================================
# Embedding Dimension Helpers
# =============================================================================


def get_embedding_dimension_warning(
    dimension: Optional[int],
    provider: str = "",
    model: str = "",
    limit: int = PGVECTOR_MAX_INDEX_DIM,
) -> Optional[str]:
    """
    Check if embedding dimension exceeds pgvector's index limit.

    Args:
        dimension: Known embedding dimension (configured or tracked)
        provider: Embedding provider name (for heuristic defaults)
        model: Embedding model name (for heuristic defaults)
        limit: Maximum dimension for IVFFlat indexing (default 2000)

    Returns:
        Warning message if dimension exceeds limit, None otherwise
    """
    effective_dim = dimension

    # Heuristic defaults for OpenAI text-embedding-3 models when dimension not set
    if effective_dim is None and provider.lower() == "openai":
        if model.startswith("text-embedding-3-large"):
            effective_dim = 3072
        elif model.startswith("text-embedding-3-small"):
            effective_dim = 1536

    if effective_dim is not None and effective_dim > limit:
        return (
            f"Embedding dimension {effective_dim} exceeds pgvector's {limit}-dim index limit. "
            "Search will fall back to exact (non-indexed). "
            "Use a <=2000-dim model (e.g., set Embedding Dimensions to 1536 for OpenAI text-embedding-3-*) "
            "or choose a lower-dimension embedding model."
        )

    return None


async def append_embedding_dimension_warning(
    warnings: List[str],
    settings: Any = None,
    logger_override=None,
) -> None:
    """
    Append embedding dimension warning to warnings list if applicable.

    This is the canonical implementation - indexers should use this instead of
    duplicating the warning logic.

    Args:
        warnings: List to append warning to (modified in place)
        settings: Optional settings object (will load from repository if None)
        logger_override: Optional logger to use
    """
    log = logger_override or logger

    try:
        if settings is None:
            from ragtime.indexer.repository import IndexerRepository

            repo = IndexerRepository()
            settings = await repo.get_settings()

        provider = _get_setting(settings, "embedding_provider", "ollama")
        model = _get_setting(settings, "embedding_model", "nomic-embed-text")
        configured_dim = _get_setting(settings, "embedding_dimensions")
        tracked_dim = _get_setting(settings, "embedding_dimension")

        # Prefer explicit configuration, otherwise use tracked dimension
        dimension = configured_dim or tracked_dim

        warning = get_embedding_dimension_warning(dimension, provider, model)
        if warning:
            warnings.insert(0, warning)

    except Exception as e:
        log.debug(f"Could not check embedding dimension warning: {e}")
