"""PostgreSQL native records. Callers authorize the exact scope before access."""

import asyncio
import json
import math
import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from datetime import timedelta
from typing import Any, Literal
from uuid import uuid4

from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope

_BATCH_SIZE = 100
_MAX_STAGE_BYTES = 1024 * 1024
_VECTOR_DIMENSION = 384
_MAX_CHANNEL_RESULTS = 200
_TX_TIMEOUT = timedelta(seconds=60)

_STAGE = """
WITH batch AS (
    SELECT * FROM jsonb_to_recordset($2::jsonb) AS r(
        path text, ordinal int, content text, start_line int, end_line int,
        identifiers text[], exact_terms text[], primary_terms text[], metadata jsonb, embedding text
    )
), files AS (
    INSERT INTO native_search_files (scope_id, staged, path)
    SELECT DISTINCT $1::bigint, true, path FROM batch
    ON CONFLICT (scope_id, staged, path) DO UPDATE SET removed = false
    RETURNING id, path
)
INSERT INTO native_search_records
    (file_id, ordinal, content, start_line, end_line, identifiers, exact_terms, primary_terms, metadata, embedding)
SELECT id, ordinal, content, start_line, end_line, identifiers, exact_terms, primary_terms, metadata, embedding::vector
FROM files JOIN batch USING (path)
"""

# Inline the scoped relation for GIN scans. Keep sorts narrow and hydrate only top-k keys in the same snapshot.
_SCOPED_RECORDS = """
    FROM native_search_scopes s
    JOIN native_search_files f ON f.scope_id = s.id
    JOIN native_search_records r ON r.file_id = f.id
    WHERE s.source = $1 AND s.index_id = $2 AND s.generation IS NOT NULL AND NOT f.staged"""

_LEXICAL_HITS = """
    (SELECT file_id, ordinal, path,
            CASE WHEN $3 = ANY(primary_terms)
                   OR (primary_terms IS NULL AND $3 IN (raw_path, regexp_replace(raw_path, '^.*/', '')))
                 THEN 2.0 ELSE 1.0 END::float8 AS score, 'exact' AS channel
     FROM visible
     WHERE exact_terms @> ARRAY[$3::text] ORDER BY score DESC, path, ordinal LIMIT $4)
    UNION ALL
    (SELECT file_id, ordinal, path, ts_rank_cd(body, terms)::float8 AS score, 'text' FROM visible
     WHERE body @@ terms ORDER BY score DESC, path, ordinal LIMIT $4)
    UNION ALL
    (SELECT file_id, ordinal, path, ts_rank_cd(structure, terms)::float8 AS score, 'structure' FROM visible
     WHERE structure @@ terms ORDER BY score DESC, path, ordinal LIMIT $4)
    UNION ALL
"""

_SEMANTIC_HITS = """
    SELECT file_id, ordinal, path, 1 - distance AS score, 'semantic' AS channel
    FROM (
        SELECT file_id, ordinal, path, embedding <=> $5::text::vector AS distance FROM visible
        WHERE $5::text IS NOT NULL AND embedding IS NOT NULL
          AND policy->>'config_hash' <> ''
          AND policy @> '{"mode":"hybrid","backend":"pgvector","provider":"builtin","dimension":384}'::jsonb
        ORDER BY distance ASC, path, ordinal LIMIT $4
    ) nearest
"""

_HYDRATE = """
)
SELECT hits.path, hits.ordinal, content, start_line, end_line, identifiers, metadata, score, channel
FROM hits CROSS JOIN LATERAL (
    SELECT content, start_line, end_line, identifiers, metadata
    FROM native_search_records r WHERE r.file_id = hits.file_id AND r.ordinal = hits.ordinal LIMIT 1
) record
ORDER BY channel, score DESC, path, ordinal
"""

_VISIBLE = """
WITH visible AS NOT MATERIALIZED (
    SELECT f.path, r.file_id, r.ordinal, r.embedding, s.policy, $3::text AS query_text"""
_LEXICAL_FIELDS = """,
           r.exact_terms, r.primary_terms, lower(replace(f.path, chr(92), '/')) AS raw_path,
           r.body, r.structure, plainto_tsquery('simple', $3::text) AS terms"""
_HITS = "\n), hits AS MATERIALIZED (\n"
_PDM_FILTER = "\n      AND upper(r.metadata->>'document_type') = $6"
_GIT_FILTER = "\n      AND r.metadata->>'type' = $6"
_RANKED_HITS = _HITS + _LEXICAL_HITS + _SEMANTIC_HITS + _HYDRATE
_CANDIDATES = _VISIBLE + _LEXICAL_FIELDS + _SCOPED_RECORDS + _RANKED_HITS
_PDM_CANDIDATES = _VISIBLE + _LEXICAL_FIELDS + _SCOPED_RECORDS + _PDM_FILTER + _RANKED_HITS
_GIT_CANDIDATES = _VISIBLE + _LEXICAL_FIELDS + _SCOPED_RECORDS + _GIT_FILTER + _RANKED_HITS
_SEMANTIC_CANDIDATES = _VISIBLE + _SCOPED_RECORDS + _HITS + _SEMANTIC_HITS + _HYDRATE
_PDM_SEMANTIC_CANDIDATES = _VISIBLE + _SCOPED_RECORDS + _PDM_FILTER + _HITS + _SEMANTIC_HITS + _HYDRATE
_GIT_SEMANTIC_CANDIDATES = _VISIBLE + _SCOPED_RECORDS + _GIT_FILTER + _HITS + _SEMANTIC_HITS + _HYDRATE


def _filter_value(scope: SearchScope, document_type: str | None, record_type: str | None) -> str | None:
    if record_type is not None:
        if scope.source != "git" or record_type != "git_commit" or document_type is not None:
            raise ValueError("Only git_commit on a Git scope is supported as a record type filter")
        return record_type
    if document_type is None:
        return None
    if scope.source != "pdm" or not document_type.strip():
        raise ValueError("A document type filter requires a PDM scope and a nonempty type")
    return document_type.strip().upper()


def _normalize(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold().replace("\\", "/")


def _vector(values: Sequence[float]) -> str:
    if len(values) != _VECTOR_DIMENSION or not all(math.isfinite(v) for v in values) or not any(values):
        raise ValueError("Expected a finite, nonzero 384-dimensional built-in embedding")
    return json.dumps([float(v) for v in values])


def _builtin_pgvector(policy: SearchPolicy) -> bool:
    return policy.mode == "hybrid" and policy.provider == "builtin" and policy.backend == "pgvector" and policy.dimension == _VECTOR_DIMENSION


def _declaration_terms(metadata: dict[str, Any]) -> Iterator[str]:
    structure = metadata.get("structure")
    if not isinstance(structure, dict):
        return
    definitions = structure.get("definitions")
    if not isinstance(definitions, (list, tuple)):
        return
    for definition in definitions:
        if isinstance(definition, str):
            yield _normalize(definition)
        elif isinstance(definition, dict):
            for field in ("name", "qualified_name"):
                value = definition.get(field)
                if isinstance(value, str):
                    yield _normalize(value)


def _row(record: SearchRecord, policy: SearchPolicy) -> dict[str, Any]:
    path = _normalize(record.path)
    if not path:
        raise ValueError("Search records require a path")
    if record.embedding is not None and not (_builtin_pgvector(policy) and policy.config_hash):
        raise ValueError("Only fingerprint-bound built-in pgvector records accept embeddings")
    components = path.split("/")
    primary = {path, components[-1], *_declaration_terms(record.metadata)}
    terms = primary.union(components, map(_normalize, record.identifiers))
    return {
        "path": record.path,
        "ordinal": record.ordinal,
        "content": record.content,
        "start_line": record.start_line,
        "end_line": record.end_line,
        "identifiers": record.identifiers,
        "exact_terms": sorted(terms - {""}),
        "primary_terms": sorted(primary - {""}),
        "metadata": record.metadata,
        "embedding": _vector(record.embedding) if record.embedding is not None else None,
    }


def _stage_batches(records: Sequence[SearchRecord], policy: SearchPolicy) -> Iterator[tuple[str, int]]:
    # Account for the array brackets and separators without re-encoding the growing batch.
    rows: list[str] = []
    size = 2
    for record in records:
        encoded = json.dumps(_row(record, policy), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        length = len(encoded.encode("utf-8"))
        if length + 2 > _MAX_STAGE_BYTES:
            raise ValueError("Encoded search record exceeds staging byte limit")
        if len(rows) == _BATCH_SIZE or size + length + bool(rows) > _MAX_STAGE_BYTES:
            yield "[" + ",".join(rows) + "]", len(rows)
            rows = []
            size = 2
        size += length + bool(rows)
        rows.append(encoded)
    if rows:
        yield "[" + ",".join(rows) + "]", len(rows)


def _record(row: dict[str, Any]) -> SearchRecord:
    return SearchRecord(row["path"], row["content"], row["ordinal"], row["start_line"], row["end_line"], tuple(row["identifiers"]), row["metadata"])


class SearchStore:
    """An injected Prisma client; no connection setup, model loading or global state."""

    def __init__(self, db: Any) -> None:
        self._db = db

    async def active(self, scope: SearchScope) -> SearchGeneration | None:
        rows = await self._db.query_raw(
            "SELECT generation, policy FROM native_search_scopes WHERE source = $1 AND index_id = $2 AND generation IS NOT NULL",
            scope.source,
            scope.index_id,
        )
        if not rows:
            return None
        return SearchGeneration(scope, rows[0]["generation"], SearchPolicy(**rows[0]["policy"]))

    async def begin(self, scope: SearchScope, policy: SearchPolicy, *, rebuild: bool = False) -> SearchGeneration:
        if policy.mode == "text":
            if policy != SearchPolicy("text", "", "", 0, policy.backend):
                raise ValueError("Text mode cannot bind an embedding model")
        elif policy.mode != "hybrid" or not policy.provider or not policy.model or policy.dimension <= 0:
            raise ValueError("Hybrid mode requires an embedding identity")
        if policy.provider == "builtin" and policy.dimension != _VECTOR_DIMENSION:
            raise ValueError("Invalid built-in model dimension")
        generation = SearchGeneration(scope, uuid4().hex, policy)
        async with self._db.tx(timeout=_TX_TIMEOUT) as tx:
            # Supersede abandoned work. The token fences stale writes, aborts and publication.
            rows = await tx.query_raw(
                """
                INSERT INTO native_search_scopes (source, index_id, pending_generation, pending_policy, rebuild)
                VALUES ($1, $2, $3, $4::jsonb, $5)
                ON CONFLICT (source, index_id) DO UPDATE SET
                    pending_generation = excluded.pending_generation,
                    pending_policy = excluded.pending_policy, rebuild = excluded.rebuild
                WHERE excluded.rebuild OR native_search_scopes.policy IS NULL
                   OR native_search_scopes.policy = excluded.pending_policy
                   OR (
                       excluded.pending_policy->>'provider' = 'builtin'
                       AND excluded.pending_policy->>'config_hash' <> ''
                       AND native_search_scopes.policy = excluded.pending_policy || '{"config_hash":""}'::jsonb
                       AND NOT EXISTS (
                           SELECT 1 FROM native_search_files f JOIN native_search_records r ON r.file_id = f.id
                           WHERE f.scope_id = native_search_scopes.id AND NOT f.staged AND r.embedding IS NOT NULL
                       )
                   )
                RETURNING id
                """,
                scope.source,
                scope.index_id,
                generation.generation,
                json.dumps(asdict(policy)),
                rebuild,
            )
            if not rows:
                raise ValueError("A policy change requires a full rebuild")
            await tx.execute_raw("DELETE FROM native_search_files WHERE scope_id = $1 AND staged", rows[0]["id"])
        return generation

    @asynccontextmanager
    async def _pending(self, generation: SearchGeneration, transaction: Any = None) -> AsyncIterator[tuple[Any, int]]:
        async with self._db.tx(timeout=_TX_TIMEOUT) if transaction is None else nullcontext(transaction) as tx:
            rows = await tx.query_raw(
                """
                SELECT id FROM native_search_scopes WHERE source = $1 AND index_id = $2
                    AND pending_generation = $3 AND pending_policy = $4::jsonb FOR UPDATE
                """,
                generation.scope.source,
                generation.scope.index_id,
                generation.generation,
                json.dumps(asdict(generation.policy)),
            )
            if not rows:
                raise RuntimeError("Search generation is no longer pending")
            yield tx, rows[0]["id"]

    async def stage(self, generation: SearchGeneration, records: Sequence[SearchRecord]) -> None:
        try:
            async with self._pending(generation) as (tx, scope_id):
                batches = _stage_batches(records, generation.policy)
                while batch := await asyncio.to_thread(next, batches, None):
                    payload, count = batch
                    inserted = await tx.execute_raw(_STAGE, scope_id, payload)
                    if inserted != count:
                        raise RuntimeError("Incomplete native record batch")
        except BaseException:
            await self.abort(generation)
            raise

    async def remove(self, generation: SearchGeneration, paths: Sequence[str]) -> None:
        try:
            async with self._pending(generation) as (tx, scope_id):
                for offset in range(0, len(paths), _BATCH_SIZE):
                    batch = paths[offset : offset + _BATCH_SIZE]
                    await tx.execute_raw(
                        """
                        WITH removed AS (
                            INSERT INTO native_search_files (scope_id, staged, path, removed)
                            SELECT DISTINCT $1::bigint, true, jsonb_array_elements_text($2::jsonb), true
                            ON CONFLICT (scope_id, staged, path) DO UPDATE SET removed = true
                            RETURNING id
                        )
                        DELETE FROM native_search_records WHERE file_id IN (SELECT id FROM removed)
                        """,
                        scope_id,
                        json.dumps(batch),
                    )
        except BaseException:
            await self.abort(generation)
            raise

    async def publish(self, generation: SearchGeneration, *, tx: Any = None, before_publish: Callable[[Any], Awaitable[None]] | None = None) -> None:
        """Join an inventory transaction or promote the adapter's sidecar under the same scope lock."""
        async with self._pending(generation, tx) as (tx, scope_id):
            if before_publish is not None:
                await before_publish(tx)
            await tx.execute_raw(
                """
                DELETE FROM native_search_files f USING native_search_scopes s
                WHERE f.scope_id = s.id AND s.id = $1 AND NOT f.staged
                    AND (s.rebuild OR EXISTS (
                        SELECT 1 FROM native_search_files delta
                        WHERE delta.scope_id = s.id AND delta.staged AND delta.path = f.path
                    ))
                """,
                scope_id,
            )
            await tx.execute_raw("DELETE FROM native_search_files WHERE scope_id = $1 AND staged AND removed", scope_id)
            await tx.execute_raw("UPDATE native_search_files SET staged = false WHERE scope_id = $1 AND staged", scope_id)
            promoted = await tx.execute_raw(
                """
                UPDATE native_search_scopes SET generation = pending_generation, policy = pending_policy,
                    pending_generation = NULL, pending_policy = NULL, rebuild = false
                WHERE id = $1 AND pending_generation = $2
                  AND NOT EXISTS (SELECT 1 FROM native_search_files WHERE scope_id = $1 AND staged)
                """,
                scope_id,
                generation.generation,
            )
            if promoted != 1:
                raise RuntimeError("Incomplete native generation promotion")

    async def abort(self, generation: SearchGeneration) -> None:
        async with self._db.tx(timeout=_TX_TIMEOUT) as tx:
            rows = await tx.query_raw(
                """
                UPDATE native_search_scopes SET pending_generation = NULL, pending_policy = NULL, rebuild = false
                WHERE source = $1 AND index_id = $2 AND pending_generation = $3 RETURNING id
                """,
                generation.scope.source,
                generation.scope.index_id,
                generation.generation,
            )
            if rows:
                await tx.execute_raw("DELETE FROM native_search_files WHERE scope_id = $1 AND staged", rows[0]["id"])
                await tx.execute_raw("DELETE FROM native_search_scopes WHERE id = $1 AND generation IS NULL", rows[0]["id"])

    async def delete(self, scope: SearchScope) -> None:
        await self._db.execute_raw("DELETE FROM native_search_scopes WHERE source = $1 AND index_id = $2", scope.source, scope.index_id)

    async def rename(self, scope: SearchScope, new_scope: SearchScope) -> None:
        if scope.source != new_scope.source:
            raise ValueError("Cannot rename across search sources")
        async with self._db.tx(timeout=_TX_TIMEOUT) as tx:
            rows = await tx.query_raw(
                """
                UPDATE native_search_scopes SET index_id = $3, pending_generation = NULL, pending_policy = NULL, rebuild = false
                WHERE source = $1 AND index_id = $2 RETURNING id
                """,
                scope.source,
                scope.index_id,
                new_scope.index_id,
            )
            if rows:
                await tx.execute_raw("DELETE FROM native_search_files WHERE scope_id = $1 AND staged", rows[0]["id"])

    @staticmethod
    async def _lock_active(tx: Any, generation: SearchGeneration) -> int | None:
        rows = await tx.query_raw(
            """
            SELECT id FROM native_search_scopes WHERE source = $1 AND index_id = $2
                AND generation = $3 AND policy = $4::jsonb FOR SHARE
            """,
            generation.scope.source,
            generation.scope.index_id,
            generation.generation,
            json.dumps(asdict(generation.policy)),
        )
        return rows[0]["id"] if rows else None

    async def embedding_coverage(
        self, generation: SearchGeneration, *, document_type: str | None = None, record_type: str | None = None
    ) -> Literal["empty", "none", "partial", "complete"] | None:
        """Check for both populations in one active snapshot, without counting either."""
        kind = _filter_value(generation.scope, document_type, record_type)
        predicate = "r.metadata->>'type' = $5" if record_type is not None else "($5::text IS NULL OR upper(r.metadata->>'document_type') = $5)"
        rows = await self._db.query_raw(
            f"""
            WITH visible AS NOT MATERIALIZED (
                SELECT f.scope_id, r.embedding
                FROM native_search_files f JOIN native_search_records r ON r.file_id = f.id
                WHERE NOT f.staged AND {predicate}
            )
            SELECT EXISTS (SELECT 1 FROM visible WHERE scope_id = s.id AND embedding IS NULL) AS missing,
                   EXISTS (SELECT 1 FROM visible WHERE scope_id = s.id AND embedding IS NOT NULL) AS embedded
            FROM native_search_scopes s
            WHERE s.source = $1 AND s.index_id = $2 AND s.generation = $3 AND s.policy = $4::jsonb
            """,
            generation.scope.source,
            generation.scope.index_id,
            generation.generation,
            json.dumps(asdict(generation.policy)),
            kind,
        )
        if not rows:
            return None
        if rows[0]["embedded"]:
            return "partial" if rows[0]["missing"] else "complete"
        return "none" if rows[0]["missing"] else "empty"

    async def missing_embeddings(self, generation: SearchGeneration, *, limit: int = 50, after: tuple[str, int] | None = None) -> list[SearchRecord]:
        if limit <= 0 or not _builtin_pgvector(generation.policy):
            return []
        rows = await self._db.query_raw(
            """
            SELECT path, ordinal, content, start_line, end_line, identifiers, metadata
            FROM native_search_scopes s
            JOIN native_search_files f ON f.scope_id = s.id
            JOIN native_search_records r ON r.file_id = f.id
            WHERE s.source = $1 AND s.index_id = $2 AND s.generation = $3 AND s.policy = $4::jsonb
                AND NOT f.staged AND r.embedding IS NULL
                AND f.path >= $6 AND (f.path, r.ordinal) > ($6, $7::int)
            ORDER BY path, ordinal LIMIT $5
            """,
            generation.scope.source,
            generation.scope.index_id,
            generation.generation,
            json.dumps(asdict(generation.policy)),
            min(limit, _BATCH_SIZE),
            *(after or ("", -1)),
        )
        return [_record(row) for row in rows]

    async def fill_embeddings(self, generation: SearchGeneration, records: Sequence[SearchRecord]) -> int:
        if not _builtin_pgvector(generation.policy) or not generation.policy.config_hash:
            raise ValueError("Embedding retry requires a fingerprint-bound built-in pgvector policy")
        if not records:
            return 0
        count = 0
        async with self._db.tx(timeout=_TX_TIMEOUT) as tx:
            scope_id = await self._lock_active(tx, generation)
            if scope_id is None:
                return 0
            for offset in range(0, len(records), _BATCH_SIZE):
                batch = []
                for record in records[offset : offset + _BATCH_SIZE]:
                    if record.embedding is None:
                        raise ValueError("Missing retry embedding")
                    batch.append(dict(path=record.path, ordinal=record.ordinal, content=record.content, embedding=_vector(record.embedding)))
                count += await tx.execute_raw(
                    """
                    UPDATE native_search_records r SET embedding = b.embedding::vector
                    FROM native_search_files f
                    JOIN jsonb_to_recordset($2::jsonb) AS b(path text, ordinal int, content text, embedding text)
                        ON f.path = b.path
                    WHERE f.scope_id = $1 AND NOT f.staged AND r.file_id = f.id
                        AND r.ordinal = b.ordinal AND r.content = b.content AND r.embedding IS NULL
                    """,
                    scope_id,
                    json.dumps(batch),
                )
        return count

    async def lookup(self, generation: SearchGeneration, keys: Sequence[tuple[str, int]]) -> list[SearchRecord]:
        """Resolve external hits in request order, without crossing a generation switch."""
        if not keys:
            return []
        records: list[SearchRecord] = []
        async with self._db.tx(timeout=_TX_TIMEOUT) as tx:
            scope_id = await self._lock_active(tx, generation)
            if scope_id is None:
                return []
            for offset in range(0, len(keys), _BATCH_SIZE):
                batch = await tx.query_raw(
                    """
                    SELECT path, ordinal, content, start_line, end_line, identifiers, metadata
                    FROM jsonb_array_elements($2::jsonb) WITH ORDINALITY AS k(item, position)
                    JOIN native_search_files f ON f.scope_id = $1 AND NOT f.staged AND f.path = k.item->>0
                    JOIN native_search_records r ON r.file_id = f.id AND r.ordinal = (k.item->>1)::int
                    ORDER BY k.position
                    """,
                    scope_id,
                    json.dumps(keys[offset : offset + _BATCH_SIZE]),
                )
                records.extend(_record(row) for row in batch)
        return records

    async def candidates(
        self,
        scope: SearchScope,
        query: str,
        *,
        limit: int = 50,
        embedding: Sequence[float] | None = None,
        document_type: str | None = None,
        semantic_only: bool = False,
        record_type: str | None = None,
    ) -> list[SearchHit]:
        """Return up to limit hits per channel in descending channel score order."""
        kind = _filter_value(scope, document_type, record_type)
        term = _normalize(query)
        if not term or limit <= 0 or (semantic_only and embedding is None):
            return []
        vector = _vector(embedding) if embedding is not None else None
        params = (scope.source, scope.index_id, term, min(limit, _MAX_CHANNEL_RESULTS), vector)
        if kind is None:
            rows = await self._db.query_raw(_SEMANTIC_CANDIDATES if semantic_only else _CANDIDATES, *params)
        elif record_type is not None:
            rows = await self._db.query_raw(_GIT_SEMANTIC_CANDIDATES if semantic_only else _GIT_CANDIDATES, *params, kind)
        else:
            rows = await self._db.query_raw(_PDM_SEMANTIC_CANDIDATES if semantic_only else _PDM_CANDIDATES, *params, kind)
        return [SearchHit(scope, _record(row), float(row["score"]), row["channel"]) for row in rows]
