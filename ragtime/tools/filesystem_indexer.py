"""
Filesystem Indexer Tool - Search indexed filesystem content.

This tool provides semantic search over filesystem content that has been
indexed using either pgvector (PostgreSQL) or FAISS (in-memory) embeddings.
The actual indexing is handled by the filesystem indexer service; this tool
only performs searches.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ragtime.core import app_settings, database
from ragtime.core.app_settings import get_app_settings
from ragtime.core.logging import get_logger
from ragtime.indexer.embedding_errors import EmbeddingOperationError, build_embedding_configuration_error
from ragtime.indexer.faiss_refresh import QueryEmbeddingCache, embed_folder_query
from ragtime.indexer.repository import repository
from ragtime.indexer.vector_backends import get_faiss_backend, get_pgvector_backend
from ragtime.indexer.vector_utils import get_embeddings_model, public_index_name
from ragtime.search.contracts import SearchScope
from ragtime.search.retrieval import format_hit
from ragtime.search.retrieval.legacy import legacy_identity
from ragtime.search.storage import SearchStore

logger = get_logger(__name__)
_DENIED = "Error: Filesystem index is unavailable."
_Authorize = Callable[[SearchScope], Awaitable[bool]]


class _FilesystemSearchOptions(BaseModel):
    """Common input options for filesystem search tools."""

    query: str = Field(description="Natural language search query to find relevant documents/files")
    max_results: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of results to return (1-50, default 10)",
    )
    max_chars_per_result: int = Field(
        default=500,
        ge=0,
        le=10000,
        description="Maximum characters per result (default: 500). Use 0 for full content when you need complete file content. Increase when results are truncated.",
    )


class FilesystemSearchInput(_FilesystemSearchOptions):
    """Input schema for filesystem search tool."""

    index_name: Optional[str] = Field(
        default=None,
        description="Optional: specific index name to search (searches all if not specified)",
    )


@dataclass(frozen=True)
class _Folder:
    name: str
    backend: str
    mode: str | None
    grant: _Authorize | None

    @classmethod
    def from_config(cls, config: dict, grant: _Authorize | None) -> "_Folder":
        return cls(config.get("index_name", ""), config.get("vector_store_type", "pgvector"), config.get("search_mode"), grant)

    async def allowed(self, scope: SearchScope) -> bool:
        live = await repository.get_tool_config(scope.index_id)
        if not live or not live.enabled or live.tool_type != "filesystem_indexer" or self.from_config(live.connection_config, self.grant) != self:
            return False
        return self.grant is None or await self.grant(scope)


async def search_filesystem_index(
    query: str,
    index_name: Optional[str] = None,
    max_results: int = 10,
    max_chars_per_result: int = 500,
    *,
    tool_config_id: str | None = None,
    reauthorize: Callable[[SearchScope], Awaitable[bool]] | None = None,
    mode: str = "hybrid",
) -> str:
    """Search a configured folder by durable tool ID, not a caller-supplied backend name."""
    if not index_name or not public_index_name(index_name):
        return _DENIED
    if tool_config_id is not None and not tool_config_id.strip():
        return _DENIED
    if reauthorize is not None and not tool_config_id:
        return _DENIED
    max_results = max(1, min(max_results, 50))
    max_chars_per_result = max(0, min(max_chars_per_result, 10000))
    try:
        if tool_config_id:
            config = await repository.get_tool_config(tool_config_id)
            if not config or (config.connection_config or {}).get("index_name") != index_name:
                return _DENIED
            scope = SearchScope("filesystem", tool_config_id)
            folder = _Folder.from_config(config.connection_config, reauthorize)
            return await _search_folders(query, {scope: folder}, max_results, max_chars_per_result, mode)

        # Compatibility for a named pgvector store without a ToolConfig.
        settings = await get_app_settings()
        if mode == "text" or settings.get("search_mode") == "text":
            return "Error: Semantic search unavailable." if mode == "semantic" else "No text index available."
        embedding, _ = await _get_query_embedding(query, settings)
        all_results = await get_pgvector_backend().search(query_embedding=embedding, index_name=index_name, max_results=max_results)
        all_results = [result for result in all_results if result.get("index_name") == index_name]
        if not all_results:
            return f"No relevant documents found in index '{index_name}' for query: {query}"

        return _format_legacy(all_results, max_results, max_chars_per_result)

    except EmbeddingOperationError as e:
        logger.error(f"Filesystem search error: {e}")
        return f"Error: {str(e)}"
    except Exception as e:
        logger.error(f"Filesystem search error: {e}")
        return _DENIED


def _format_legacy(rows: list[dict], limit: int, max_chars: int) -> str:
    unique: dict[tuple[str, str, int | str], dict] = {}
    for row in sorted(rows, key=lambda item: item["similarity"], reverse=True):
        key = (row["index_name"], row["file_path"], row.get("chunk_index", row["content"]))
        unique.setdefault(key, row)
        if len(unique) == limit:
            break
    parts = [f"Found {len(unique)} relevant document(s):\n"]
    for i, result in enumerate(unique.values(), 1):
        parts.append(f"--- Result {i} ---")
        parts.append(f"File: {result['file_path']}")
        parts.append(f"Index: {result['index_name']}")
        parts.append(f"Similarity: {result['similarity']:.3f}")
        content = result["content"]
        if max_chars and len(content) > max_chars:
            content = content[:max_chars] + "... (truncated)"
        parts.append(f"Content:\n{content}\n")
    return "\n".join(parts)


async def _get_query_embedding(query: str, app_settings: dict, *, cache: QueryEmbeddingCache | None = None) -> tuple[list[float], str]:
    """Generate embedding for the search query using configured provider."""
    embeddings = await get_embeddings_model(
        app_settings,
        return_none_on_error=True,
        logger_override=logger,
    )
    if embeddings is None:
        raise build_embedding_configuration_error(app_settings, operation="query")

    return await embed_folder_query(query, app_settings, embeddings, cache=cache)


async def _legacy_candidates(
    query: str, folders: dict[SearchScope, _Folder], limit: int, store: SearchStore, cache: QueryEmbeddingCache
) -> dict[SearchScope, list[dict]]:
    settings = dict(await get_app_settings())
    proof = legacy_identity(settings)
    if proof is None:
        return {}

    async def compatible() -> bool:
        return legacy_identity(await get_app_settings()) == proof

    if not await compatible():
        return {}
    candidates = {}
    embedding = None
    for scope, folder in folders.items():
        if not await folder.allowed(scope) or await store.active(scope) is not None:
            continue
        if embedding is None:
            embedding = await _get_query_embedding(query, settings, cache=cache)
            if settings.get("embedding_dimension") and len(embedding[0]) != settings["embedding_dimension"]:
                return {}
            if not await compatible():
                return {}
            if not await folder.allowed(scope) or await store.active(scope) is not None:
                continue
        vector, model = embedding
        if folder.backend == "faiss":
            rows = await get_faiss_backend().search(query_embedding=vector, index_name=folder.name, max_results=limit, query_model=model)
        else:
            rows = await get_pgvector_backend().search(query_embedding=vector, index_name=folder.name, max_results=limit)
        candidates[scope] = [row for row in rows if row.get("index_name") == folder.name]
    return candidates if await compatible() else {}


async def _search_folders(query: str, folders: dict[SearchScope, _Folder], limit: int, max_chars: int, mode: str) -> str:
    from ragtime.search.retrieval.server import search_server  # inline-import: keep; Desktop discovery must not load the server adapter.

    selected = {
        scope: folder
        for scope, folder in folders.items()
        if public_index_name(folder.name) and folder.backend in {"faiss", "pgvector"} and await folder.allowed(scope)
    }
    if not selected or not query.strip():
        return _DENIED

    async def allowed(scope: SearchScope) -> bool:
        return scope in selected and await selected[scope].allowed(scope)

    # Pin each original generation before another folder can yield across a refresh.
    store = SearchStore(await database.get_db()) if len(selected) > 1 else None
    generations = {scope: await store.active(scope) for scope in selected} if store else {}
    faiss = get_faiss_backend() if any(folder.backend == "faiss" and folder.mode != "text" for folder in selected.values()) else None
    pinned = {scope: faiss._loaded_indexes.get(folder.name) for scope, folder in selected.items() if faiss and folder.backend == "faiss"}
    names = {scope: folder.name for scope, folder in selected.items()}
    cache: QueryEmbeddingCache = {}
    native = await search_server(query, scopes=list(selected), reauthorize=allowed, index_names=names, limit=limit, mode=mode, query_cache=cache)
    legacy = {
        scope: selected[scope]
        for scope in native.missing_scopes
        if scope in selected and selected[scope].mode is None and mode != "text" and generations.get(scope) is None
    }
    candidates = {}
    if legacy:
        store = store or SearchStore(await database.get_db())
        candidates = await _legacy_candidates(query, legacy, limit, store, cache)
    visible = set()
    for scope in selected:
        if not await allowed(scope):
            continue
        if store and await store.active(scope) != generations.get(scope):
            continue
        visible.add(scope)

    # No awaits after this point: later searches can invalidate earlier FAISS hits.
    if faiss:
        vector_scopes = set(candidates) | {hit.scope for hit in native.hits if hit.channel == "semantic"}
        for scope, original in pinned.items():
            if scope not in vector_scopes:
                continue
            name = names[scope]
            if faiss._loaded_indexes.get(name) is not original or (original is not None and not faiss.is_loaded(name)):
                visible.discard(scope)
    if not visible:
        return _DENIED
    citations = {}
    for hit in native.hits:
        if hit.scope not in visible or hit.identity in citations:
            continue
        citation = format_hit(hit)
        if max_chars and len(citation) > max_chars:
            citation = citation[:max_chars] + "... (truncated)"
        citations[hit.identity] = citation
        if len(citations) == limit:
            break
    parts = list(citations.values())
    rows = [row for scope, hits in candidates.items() if scope in visible for row in hits]
    if rows and len(parts) < limit:
        parts.append(_format_legacy(rows, limit - len(parts), max_chars))
    if not parts and mode == "semantic" and not native.semantic_available and not candidates:
        return "Error: Semantic search unavailable."
    notices = {notice for scope in visible if (notice := native.semantic_notice(scope))}
    return "\n\n".join(["\n\n".join(parts) or "No relevant documents found.", *sorted(notices)])


# The tool is created dynamically in components.py based on tool configs
# This is a template/base that can be used for creating tool instances
def create_filesystem_search_tool(
    tool_name: str,
    description: str,
    index_name: Optional[str] = None,
) -> StructuredTool:
    """
    Create a filesystem search tool instance.

    Args:
        tool_name: Name for the tool (used by LangChain)
        description: Description shown to the LLM
        index_name: Optional index name to restrict searches to
    """

    async def _search(query: str, max_results: int = 10, max_chars_per_result: int = 500) -> str:
        return await search_filesystem_index(
            query=query,
            index_name=index_name,
            max_results=max_results,
            max_chars_per_result=max_chars_per_result,
        )

    # Create a specific input schema for this instance
    class SearchInput(_FilesystemSearchOptions):
        pass

    return StructuredTool.from_function(
        coroutine=_search,
        name=tool_name,
        description=description,
        args_schema=SearchInput,
    )


async def _search_configured_folders(query: str, index_name: str | None = None, max_results: int = 10, max_chars_per_result: int = 500) -> str:
    from ragtime.rag.components import tool_search_access  # inline-import: keep; components imports this tool.

    folders = {}
    for config in await app_settings.get_enabled_tool_configs():
        if config.get("tool_type") != "filesystem_indexer" or not config.get("enabled") or not config.get("id"):
            continue
        name = (config.get("connection_config") or {}).get("index_name")
        if not name or (index_name is not None and index_name != name):
            continue
        scope = SearchScope("filesystem", config["id"])
        folders[scope] = _Folder.from_config(config["connection_config"], tool_search_access(config, "filesystem"))
    try:
        return await _search_folders(query, folders, max_results, max_chars_per_result, "hybrid")
    except EmbeddingOperationError as exc:
        return f"Error: {exc}"
    except Exception:
        logger.warning("Configured folder search unavailable", exc_info=True)
        return _DENIED


filesystem_indexer_tool = StructuredTool.from_function(
    coroutine=_search_configured_folders,
    name="filesystem_search",
    description="""Search through indexed filesystem content using semantic similarity.
Use this tool to find relevant documents, files, or text content that has been
indexed from configured filesystem sources (network shares, local paths, etc.).
The search uses vector embeddings for semantic matching, so natural language
queries work well.""",
    args_schema=FilesystemSearchInput,
)
