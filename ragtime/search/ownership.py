"""Arbitrate shared public index names inside the caller's PostgreSQL transaction.

Lock all old/new names and display aliases before taking any job, tool, inventory
or native-scope row locks. The subsequent statement sees the preceding owner's
commit under READ COMMITTED, including when the name did not exist at admission.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ragtime.indexer.faiss_refresh import folder_key
from ragtime.indexer.utils import safe_tool_name

_DOCUMENTS = {"upload", "git"}
_SOURCES = _DOCUMENTS | {"filesystem", "schema", "pdm"}
_CONFLICT = "Index name is in use or its storage ownership is ambiguous."

# Match safe_tool_name, including display names and older noncanonical spellings.
# Keep the large inventory/embedding tables on indexed, exact physical-name probes.
_CLAIMS = """
WITH tools AS (
    SELECT id, name, tool_type, connection_config->>'index_name' AS folder,
           trim(both '_' from lower(regexp_replace(name COLLATE "C", '[^a-zA-Z0-9]+', '_', 'g'))) AS slug
    FROM tool_configs WHERE tool_type IN ('filesystem_indexer', 'solidworks_pdm', 'postgres', 'mysql', 'mssql')
), claims(kind, source, owner_id, name, alias, job_id) AS (
    SELECT 'owner', source_type, id, name, display_name, NULL::text FROM index_metadata
    UNION ALL
    SELECT 'owner', 'filesystem', id, folder, name, NULL FROM tools WHERE tool_type = 'filesystem_indexer'
    UNION ALL
    SELECT 'owner', prefix, id, prefix || '_' || suffix, NULL, NULL
    FROM tools
    CROSS JOIN LATERAL (VALUES (CASE WHEN tool_type = 'solidworks_pdm' THEN 'pdm' ELSE 'schema' END)) AS label(prefix)
    CROSS JOIN LATERAL (VALUES (slug), (id)) AS keys(suffix)
    WHERE tool_type <> 'filesystem_indexer'
    UNION ALL
    SELECT 'job', source_type, NULL, name, NULL, id FROM index_jobs WHERE status IN ('pending', 'processing')
    UNION ALL
    SELECT 'job', 'filesystem', tool_config_id, index_name, NULL, id FROM filesystem_index_jobs WHERE status IN ('pending', 'indexing')
    UNION ALL
    SELECT 'job', 'schema', tool_config_id, index_name, NULL, id::text FROM schema_index_jobs WHERE status IN ('pending', 'indexing')
    UNION ALL
    SELECT 'job', 'pdm', tool_config_id, index_name, NULL, id::text FROM pdm_index_jobs WHERE status IN ('pending', 'indexing')
    UNION ALL
    SELECT 'native', source, NULL, index_id, NULL, NULL FROM native_search_scopes WHERE source IN ('upload', 'git')
    UNION ALL
    SELECT 'private', 'userspace', workspace_id, index_name, NULL, NULL FROM workspace_code_index_states
), physical AS (
    SELECT DISTINCT unnest(ARRAY[$1::text, $2::text, $3::text]) AS name
)
SELECT kind, source, owner_id, name, job_id FROM claims
WHERE trim(both '_' from lower(regexp_replace(name COLLATE "C", '[^a-zA-Z0-9]+', '_', 'g'))) = $1
   OR trim(both '_' from lower(regexp_replace(alias COLLATE "C", '[^a-zA-Z0-9]+', '_', 'g'))) = $1
UNION ALL
SELECT 'inventory', 'filesystem', NULL, name, NULL FROM physical
WHERE EXISTS (SELECT 1 FROM filesystem_file_metadata WHERE index_name = physical.name)
UNION ALL
SELECT 'vector', 'filesystem', NULL, name, NULL FROM physical
WHERE EXISTS (SELECT 1 FROM filesystem_embeddings WHERE index_name = physical.name)
UNION ALL
SELECT 'inventory', 'schema', NULL, name, NULL FROM physical
WHERE EXISTS (SELECT 1 FROM schema_embeddings WHERE index_name = physical.name)
UNION ALL
SELECT 'inventory', 'pdm', NULL, name, NULL FROM physical
WHERE EXISTS (SELECT 1 FROM pdm_document_metadata WHERE index_name = physical.name)
   OR EXISTS (SELECT 1 FROM pdm_document_state WHERE index_name = physical.name)
   OR EXISTS (SELECT 1 FROM pdm_embeddings WHERE index_name = physical.name)
"""


class IndexOwnershipError(ValueError):
    """The proposed operation cannot be bound to one current index owner."""


@dataclass(frozen=True)
class IndexOwner:
    source: str
    owner_id: str


def _name_key(name: str) -> str:
    key = safe_tool_name(name)
    if not key or key == "workspace_code" or key.startswith(("userspace_", "filesystem_staging_")):
        raise IndexOwnershipError("Reserved or empty index name.")
    return key


async def lock_index_names(tx: Any, *names: str) -> None:
    """Acquire transaction-scoped locks in the same order for both directions of a rename."""
    for key in sorted({_name_key(name) for name in names}):
        await tx.execute_raw("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))", f"ragtime:index-name:{key}")


async def _claims(db: Any, name: str) -> tuple[IndexOwner | None, list[dict[str, Any]]]:
    rows = await db.query_raw(_CLAIMS, _name_key(name), name, folder_key(name))
    owners = {IndexOwner(row["source"], row["owner_id"]) for row in rows if row["kind"] == "owner"}
    if len(owners) > 1 or any(row["name"] != name for row in rows):
        raise IndexOwnershipError(_CONFLICT)
    owner = next(iter(owners), None)
    if owner is not None and (owner.source not in _SOURCES or not owner.owner_id):
        raise IndexOwnershipError(_CONFLICT)
    jobs = []
    for row in rows:
        kind = row["kind"]
        if kind == "job":
            jobs.append(row)
            if owner is None and row["source"] in _DOCUMENTS:
                # A queued document job precedes its optimistic metadata.
                continue
        if owner is None or (row["owner_id"] is not None and row["owner_id"] != owner.owner_id):
            raise IndexOwnershipError(_CONFLICT)
        # External document vectors share this table with folders; only folders own file inventories.
        if kind == "vector" and owner.source in _DOCUMENTS:
            continue
        if row["source"] != owner.source:
            raise IndexOwnershipError(_CONFLICT)
    return owner, jobs


async def index_owner(db: Any, name: str) -> IndexOwner | None:
    """Resolve one exact public name in a read-only snapshot; display aliases are not grants."""
    owner, _ = await _claims(db, name)
    return owner


async def check_index_owner(
    tx: Any,
    name: str,
    source: str,
    *,
    owner_id: str | None = None,
    job_id: str | None = None,
    allow_new: bool = False,
    require_idle: bool = False,
) -> IndexOwner | None:
    await lock_index_names(tx, name)
    owner, jobs = await _claims(tx, name)
    if source not in _SOURCES or any(job["source"] != source or (require_idle and job["job_id"] != job_id) for job in jobs):
        raise IndexOwnershipError(_CONFLICT)
    if owner is None:
        if not allow_new or owner_id is not None:
            raise IndexOwnershipError("Index owner no longer exists.")
        await _retire(tx, name)
    elif owner.source != source or (owner_id is not None and owner_id != owner.owner_id):
        raise IndexOwnershipError(_CONFLICT)
    return owner


async def check_unknown_document_delete(tx: Any, name: str, *, owner_id: str | None = None) -> IndexOwner:
    """Authorize deletion of an idle legacy 'unknown' index_metadata row with no conflicting claims."""
    await lock_index_names(tx, name)
    rows = await tx.query_raw(_CLAIMS, _name_key(name), name, folder_key(name))
    if any(row["name"] != name or row["kind"] not in {"owner", "vector"} for row in rows):
        raise IndexOwnershipError(_CONFLICT)
    owners = [row for row in rows if row["kind"] == "owner"]
    if not owners:
        raise IndexOwnershipError("Index owner no longer exists.")
    if len(owners) > 1:
        raise IndexOwnershipError(_CONFLICT)
    owner_row = owners[0]
    resolved_owner_id = owner_row["owner_id"]
    if (
        owner_row["source"] != "unknown"
        or not isinstance(resolved_owner_id, str)
        or not resolved_owner_id.strip()
        or (owner_id is not None and owner_id != resolved_owner_id)
    ):
        raise IndexOwnershipError(_CONFLICT)
    if any(row["owner_id"] is not None and row["owner_id"] != resolved_owner_id for row in rows if row["kind"] == "vector"):
        raise IndexOwnershipError(_CONFLICT)
    return IndexOwner("unknown", resolved_owner_id)


async def reserve_index_name(tx: Any, name: str, *, job_id: str | None = None) -> None:
    """Require a vacant destination. Never let a legacy orphan grant attach to its next occupant."""
    await lock_index_names(tx, name)
    owner, jobs = await _claims(tx, name)
    if owner is not None or any(job["job_id"] != job_id for job in jobs):
        raise IndexOwnershipError(_CONFLICT)
    await _retire(tx, name)


async def _retire(tx: Any, name: str) -> None:
    await tx.execute_raw("DELETE FROM workspace_index_grants WHERE index_name = $1", name)


async def retire_index_grants(tx: Any, *names: str) -> None:
    await lock_index_names(tx, *names)
    for name in sorted(set(names)):
        await _retire(tx, name)


async def move_index_grants(tx: Any, old_name: str, new_name: str) -> None:
    """Move grants only with their owner after reserving the destination in this transaction."""
    await lock_index_names(tx, old_name, new_name)
    await tx.execute_raw("UPDATE workspace_index_grants SET index_name = $2 WHERE index_name = $1", old_name, new_name)
