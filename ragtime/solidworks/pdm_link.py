"""PDM link configuration and indexed vault operations."""

import json
import logging
import re
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable

from ragtime.core.database import get_db
from ragtime.indexer.repository import repository
from ragtime.indexer.utils import safe_tool_name
from ragtime.rag.components import _search_grant
from ragtime.search.contracts import SearchScope
from ragtime.solidworks.linking import (
    any_effective_write as any_effective_write,
)
from ragtime.solidworks.linking import (
    effective_link_write as effective_link_write,
)
from ragtime.solidworks.linking import (
    links_of as links_of,
)
from ragtime.solidworks.linking import (
    normalize_vault_folder as normalize_vault_folder,
)
from ragtime.solidworks.linking import (
    validate_approved_folders as validate_approved_folders,
)

logger = logging.getLogger(__name__)

PDM_HOST_OPERATION_PREFIX = "pdm."
PDM_INDEX_OPERATIONS = ("pdm.search", "pdm.lookup")
PDM_WRITE_OPERATIONS = frozenset(
    {
        "pdm.folder.create",
        "pdm.file.add",
        "pdm.file.checkout",
        "pdm.file.undo_checkout",
        "pdm.file.checkin",
        "pdm.variables.set",
    }
)
_NOTE = "Indexed snapshot of checked-in vault data; it can lag the vault. Use pdm.file.info for live state."
PDM_DOCUMENT_TYPES = ("SLDPRT", "SLDASM", "SLDDRW")
PDM_DETAILS = ("summary", "full")
MAX_LOOKUP_OFFSET = 1000
MAX_RESULT_BYTES = 32768
TOO_LARGE_NOTE = "One item is too large for detail=full; use detail=summary or document_id."
SEMANTIC_UNAVAILABLE_NOTE = f"Semantic search is unavailable; matches may be limited to text and filenames. {_NOTE}"
_SEARCH_ARGUMENTS = frozenset({"limit", "query", "document_type", "vault"})
_LOOKUP_ARGUMENTS = frozenset({"limit", "document_id", "filename", "part_number", "configuration", "document_type", "offset", "detail", "vault"})
_LOOKUP_KEYS = ("document_id", "filename", "part_number")


class PdmLinkError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class PdmArgumentError(ValueError):
    def __init__(self, message: str, *, vaults: list[str] | None = None):
        self.vaults = vaults
        super().__init__(message)


@dataclass(frozen=True)
class PdmLink:
    tool_id: str
    tool_name: str
    index_name: str
    vault: str
    allow_write: bool = False
    approved_folders: tuple[str, ...] = ()


async def load_stored_pdm_settings(config: dict) -> dict | None:
    tool_id = config.get("id")
    if not isinstance(tool_id, str):
        return None
    tool = await repository.get_tool_config(tool_id)
    if tool is None:
        raise PdmLinkError("no_link")
    return {
        "allow_write": bool(tool.allow_write),
        "pdm_links": links_of(tool.model_dump()),
        "enabled": bool(tool.enabled),
    }


async def vault_linked(connection: dict) -> bool:
    """True when the connection links an enabled solidworks_pdm tool. A failed lookup counts as not linked."""
    for entry in links_of(connection):
        try:
            tool = await repository.get_tool_config(entry["pdm_tool_id"])
        except Exception as exc:
            logger.warning("Could not read the linked PDM tool (%s); treating the vault as not linked.", type(exc).__name__)
            continue
        if tool is not None and tool.tool_type == "solidworks_pdm" and tool.enabled:
            return True
    return False


async def resolve_pdm_links(config: dict, *, require_any: bool = True, resolve_indexes: bool = False) -> list[PdmLink]:
    raw_links = links_of(config)
    if not raw_links:
        if require_any:
            raise PdmLinkError("no_link")
        return []
    enabled = []
    found = False
    invalid = False
    vaults: set[str] = set()
    for entry in raw_links:
        tool = await repository.get_tool_config(entry["pdm_tool_id"])
        if tool is None or tool.tool_type != "solidworks_pdm":
            continue
        found = True
        if not tool.enabled:
            continue
        vault = (tool.connection_config or {}).get("database")
        if not isinstance(vault, str) or not vault.strip():
            invalid = True
            continue
        if vault.casefold() in vaults:
            raise PdmLinkError("duplicate_vault")
        vaults.add(vault.casefold())
        enabled.append((entry, tool, vault))
    if not enabled:
        if require_any:
            raise PdmLinkError("linked_vault_invalid" if invalid else "linked_tool_disabled" if found else "linked_tool_missing")
        return []
    links = []
    for entry, tool, vault in enabled:
        tool_id = entry["pdm_tool_id"]
        link = PdmLink(tool_id, tool.name, "", vault, bool(entry.get("allow_write", False)), tuple(entry.get("approved_folders") or ()))
        if resolve_indexes:
            link = replace(link, index_name=await resolve_link_index_name(link))
        links.append(link)
    return links


async def resolve_link_index_name(link: PdmLink) -> str:
    if link.index_name:
        return link.index_name
    index_name = f"pdm_{safe_tool_name(link.tool_name)}"
    db = await get_db()
    rows = await db.query_raw(
        """
        SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM native_search_scopes WHERE source = 'pdm' AND index_id = $2 AND generation IS NOT NULL)
          AND (EXISTS (SELECT 1 FROM pdm_document_state WHERE index_name = $1)
               OR EXISTS (SELECT 1 FROM pdm_document_metadata WHERE index_name = $1)
               OR EXISTS (SELECT 1 FROM pdm_embeddings WHERE index_name = $1))
        """,
        index_name,
        link.tool_id,
    )
    return index_name if rows else f"pdm_{link.tool_id}"


def _linked_access(config: dict, link: PdmLink) -> Callable[[SearchScope], Awaitable[bool]]:
    async def allowed(scope: SearchScope) -> bool:
        if scope != SearchScope("pdm", link.tool_id):
            return False
        stored = await load_stored_pdm_settings(config)
        if not stored or not stored["enabled"]:
            return False
        if not any(item["pdm_tool_id"] == link.tool_id for item in stored["pdm_links"]):
            return False
        tool = await repository.get_tool_config(link.tool_id)
        if not (
            tool
            and tool.enabled
            and tool.tool_type == "solidworks_pdm"
            and str((tool.connection_config or {}).get("database") or "").casefold() == link.vault.casefold()
        ):
            return False
        grant = _search_grant.get()
        return grant is None or await grant(link.tool_id)

    return allowed


def select_pdm_link(links: list[PdmLink], vault: str | None) -> PdmLink:
    available = [link.vault for link in links]
    if vault is None:
        if len(links) == 1:
            return links[0]
        raise PdmArgumentError(f"Multiple PDM vaults are linked ({', '.join(available)}). Specify vault.", vaults=available)
    if not isinstance(vault, str) or not vault.strip():
        raise PdmArgumentError("vault must be a non-empty vault name.", vaults=available)
    for link in links:
        if link.vault.casefold() == vault.strip().casefold():
            return link
    raise PdmArgumentError(f"Unknown vault '{vault.strip()}'. Linked vaults: {', '.join(available)}.", vaults=available)


async def resolve_actor_label() -> str:
    try:
        from ragtime.content_protection.service import current_context
        from ragtime.core.database import get_db

        context = current_context()
        if context and context.user_id:
            db = await get_db()
            user = await db.user.find_unique(where={"id": context.user_id})
            if user and user.username:
                return user.username
    except Exception:
        pass
    return "unknown"


PDM_ADMIN_OPERATIONS = frozenset(
    {
        "pdm.folder.rights",
        "pdm.folder.children",
        "pdm.files.readable",
        "pdm.access.preview",
        "pdm.access.apply",
    }
)


def pdm_context_tool_id(config: dict) -> str:
    tool_id = config.get("id")
    if not isinstance(tool_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool_id) is None:
        return "unsaved"
    return tool_id


def build_pdm_context(config: dict, link: PdmLink, actor: str) -> dict:
    def clean(value: str) -> str:
        chars = []
        units = 0
        for char in value:
            if ord(char) < 32 or ord(char) == 127 or char in "[];":
                continue
            size = 2 if ord(char) > 0xFFFF else 1
            if units + size > 60:
                break
            chars.append(char)
            units += size
        return "".join(chars)

    return {
        "tool_id": pdm_context_tool_id(config),
        "vault": link.vault,
        "approved_folders": list(link.approved_folders)
        if link.approved_folders or "pdm_links" in (config.get("connection_config") or {})
        else list((config.get("connection_config") or {}).get("pdm_approved_folders") or []),
        "comment_prefix": f"[Ragtime: {clean(config.get('name') or '')}; user: {clean(actor)}] ",
    }


def _limit_argument(arguments: dict) -> int:
    limit = arguments.get("limit", 10)
    if type(limit) is not int or not 1 <= limit <= 25:
        raise PdmArgumentError("limit must be an integer from 1 to 25.")
    return limit


def _document_type_argument(arguments: dict) -> str | None:
    if "document_type" not in arguments:
        return None
    value = arguments["document_type"]
    if not isinstance(value, str) or value.upper() not in PDM_DOCUMENT_TYPES:
        raise PdmArgumentError("Invalid document_type.")
    return value.upper()


def _search_query(arguments: dict) -> str:
    query = arguments.get("query")
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
        raise PdmArgumentError("query must contain 1-500 characters.")
    return query.strip()


def _validate_lookup_arguments(arguments: dict) -> None:
    if not any(key in arguments for key in _LOOKUP_KEYS):
        raise PdmArgumentError("Provide a document_id, filename or part_number.")
    if "document_id" in arguments and type(arguments["document_id"]) is not int:
        raise PdmArgumentError("document_id must be an integer.")
    for key in ("filename", "part_number", "configuration"):
        if key in arguments and (not isinstance(arguments[key], str) or not 1 <= len(arguments[key]) <= 260):
            raise PdmArgumentError(f"{key} must contain 1-260 characters.")


def _offset_argument(arguments: dict) -> int:
    offset = arguments.get("offset", 0)
    if type(offset) is not int or not 0 <= offset <= MAX_LOOKUP_OFFSET:
        raise PdmArgumentError("offset must be an integer from 0 to 1000.")
    return offset


def _detail_argument(arguments: dict) -> str:
    detail = arguments.get("detail", "summary")
    if detail not in PDM_DETAILS:
        raise PdmArgumentError("detail must be summary or full.")
    return detail


def _fit_to_budget(result: dict) -> dict:
    """Drop trailing items until the JSON result fits the byte budget, marking it truncated."""
    while len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > MAX_RESULT_BYTES and result["items"]:
        result["items"] = result["items"][:-1]
        result["truncated"] = True
    return result


async def _index_result(link: PdmLink, items: list[dict]) -> dict:
    from ragtime.indexer.pdm_service import get_pdm_index_summary  # inline-import: keep

    summary = await get_pdm_index_summary(link.index_name)
    return {"items": items, "index": {**summary, "tool": link.tool_name, "vault": link.vault}, "note": _NOTE}


async def execute_index_operation(config: dict, link_or_links: PdmLink | list[PdmLink], operation: str, arguments: dict) -> dict:
    from ragtime.indexer.pdm_service import PARTIAL_SEMANTIC_NOTE, lookup_pdm_document_page, search_pdm_documents  # inline-import: keep

    allowed = _SEARCH_ARGUMENTS if operation == "pdm.search" else _LOOKUP_ARGUMENTS
    if operation not in PDM_INDEX_OPERATIONS or not isinstance(arguments, dict) or arguments.keys() - allowed:
        raise PdmArgumentError("Invalid arguments.")
    limit = _limit_argument(arguments)
    document_type = _document_type_argument(arguments)
    links = [link_or_links] if isinstance(link_or_links, PdmLink) else list(link_or_links)
    if operation == "pdm.search":
        query = _search_query(arguments)

        def search_note(partial: bool, unavailable: bool) -> str:
            if partial:
                return f"{PARTIAL_SEMANTIC_NOTE} {_NOTE}"
            return SEMANTIC_UNAVAILABLE_NOTE if unavailable else _NOTE

        async def search_link(link: PdmLink):
            return await search_pdm_documents(
                query, link.index_name, document_type, limit, tool_config_id=link.tool_id, reauthorize=_linked_access(config, link)
            )

        if arguments.get("vault") is not None or len(links) <= 1:
            link = select_pdm_link(links, arguments.get("vault"))
            link = replace(link, index_name=await resolve_link_index_name(link))
            found = await search_link(link)
            result = await _index_result(link, found.items)
            result["note"] = search_note(found.semantic_partial, found.semantic_unavailable)
            return _fit_to_budget(result)
        item_lists = []
        summaries = []
        unavailable = []
        semantic_unavailable = False
        semantic_partial = False
        for link in links:
            try:
                link = replace(link, index_name=await resolve_link_index_name(link))
                found = await search_link(link)
                index_result = await _index_result(link, found.items)
            except Exception:
                unavailable.append({"vault": link.vault, "tool": link.tool_name, "error": "Search failed for this vault."})
                continue
            summaries.append(index_result["index"])
            item_lists.append([{**item, "vault": link.vault, "tool": link.tool_name} for item in found.items])
            semantic_unavailable |= found.semantic_unavailable
            semantic_partial |= found.semantic_partial
        items = [items[i] for i in range(limit) for items in item_lists if i < len(items)][:limit]
        result = {"items": items, "indexes": summaries, "note": search_note(semantic_partial, semantic_unavailable)}
        if unavailable:
            result["unavailable"] = unavailable
        return _fit_to_budget(result)

    _validate_lookup_arguments(arguments)
    link = select_pdm_link(links, arguments.get("vault"))
    link = replace(link, index_name=await resolve_link_index_name(link))
    offset = _offset_argument(arguments)
    page = await lookup_pdm_document_page(
        link.index_name,
        arguments.get("document_id"),
        arguments.get("filename"),
        arguments.get("part_number"),
        limit=limit,
        offset=offset,
        document_type=document_type,
        configuration=arguments.get("configuration"),
        detail=_detail_argument(arguments),
        tool_config_id=link.tool_id,
        reauthorize=_linked_access(config, link),
    )
    result = _fit_to_budget({**await _index_result(link, page.items), "next_offset": None})
    kept = len(result["items"])
    if result.get("truncated"):
        # Rows after the last kept item are read again next page; a lone over-budget item is skipped past.
        result["next_offset"] = offset + (page.positions[kept - 1] if kept else page.positions[0])
    elif page.has_more:
        # Every examined row was returned or is unparseable, so all of them count as consumed.
        result["next_offset"] = offset + page.examined
    if page.items and not kept:
        result["note"] = TOO_LARGE_NOTE
    return result
