"""Synchronous persistence for local desktop folder chunks."""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ragtime.search.contracts import SearchHit, SearchRecord, SearchScope
from ragtime.search.local import BUILTIN_DIMENSION
from ragtime.search.retrieval import rank_hits

_MAX_RESULTS = 100
_DELETE = "DELETE FROM desktop_folder_chunks WHERE grant_id=%s"
_UPSERT_INDEX = """
    INSERT INTO desktop_folder_indexes (grant_id, fingerprint, last_indexed_at, source_revision)
    VALUES (%s, %s, now(), %s)
    ON CONFLICT (grant_id) DO UPDATE
    SET fingerprint = excluded.fingerprint, last_indexed_at = excluded.last_indexed_at,
        source_revision = COALESCE(excluded.source_revision, desktop_folder_indexes.source_revision)
"""
_INSERT = """
    INSERT INTO desktop_folder_chunks(grant_id, path, ordinal, fingerprint, source_hash, content, embedding, metadata)
    VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
"""
_COMPATIBLE = """
    c.grant_id = ANY(%(hybrid)s) AND c.fingerprint = %(fingerprint)s
    AND coalesce(i.fingerprint, c.fingerprint) = %(fingerprint)s AND c.embedding IS NOT NULL
"""
_SIMILARITY = "CASE WHEN " + _COMPATIBLE + " THEN 1 - (c.embedding <=> %(vector)s::vector) END"
_SEARCH = """
    WITH matches AS (
        SELECT c.grant_id, path, ordinal, source_hash, content,
               metadata->'start_line' AS start_line, metadata->'end_line' AS end_line,
               strpos(lower(regexp_replace(path, '^.*/', '')), lower(%(query)s)) > 0 AS name_hit,
               strpos(lower(content), lower(%(query)s)) > 0 AS content_hit,
               EXISTS (SELECT FROM jsonb_array_elements_text(metadata->'identifiers') AS id(value)
                       WHERE lower(value) = lower(%(query)s))
                   OR strpos(lower(coalesce(metadata #>> '{structure,heading}', '')), lower(%(query)s)) > 0 AS structure_hit,
               ts_rank_cd(to_tsvector('simple', content), plainto_tsquery('simple', %(query)s)) AS text_score,
               {similarity} AS similarity
        FROM desktop_folder_chunks c LEFT JOIN desktop_folder_indexes i USING (grant_id)
        WHERE c.grant_id = ANY(%(ids)s)
          AND (c.grant_id = ANY(%(code)s) OR NOT coalesce((metadata->>'is_code')::boolean, false))
    ), channel_files AS (
        SELECT DISTINCT ON (channel, grant_id, path) channel, grant_id, path, ordinal, relevance
        FROM matches CROSS JOIN LATERAL (VALUES
            ('exact', CASE WHEN name_hit OR content_hit THEN 2 * name_hit::integer + content_hit::integer END),
            ('structure', CASE WHEN structure_hit THEN 1 END),
            ('text', nullif(text_score, 0)),
            ('semantic', nullif(similarity, 'NaN'::double precision))
        ) AS scores(channel, relevance)
        WHERE relevance IS NOT NULL
        ORDER BY channel, grant_id, path, relevance DESC, ordinal
    ), candidates AS (
        SELECT grant_id, path, ordinal,
               row_number() OVER (PARTITION BY channel ORDER BY relevance DESC, grant_id, path, ordinal) AS channel_rank
        FROM channel_files
    )
    SELECT matches.* FROM matches
    JOIN (SELECT DISTINCT grant_id, path, ordinal FROM candidates WHERE channel_rank <= %(depth)s) AS selected
    USING (grant_id, path, ordinal)
"""


@dataclass(frozen=True)
class FileState:
    signature: str
    count: int
    enriched: bool
    source_hash: str = ""


@dataclass(frozen=True)
class FolderInventory:
    fingerprint: str
    files: dict[str, FileState]


@dataclass
class FolderDelta:
    fingerprint: str
    removed: set[str] = field(default_factory=set)
    changed: dict[str, list[SearchRecord]] = field(default_factory=dict)
    repairs: set[str] = field(default_factory=set)


def valid_embedding(embedding: Sequence[float]) -> bool:
    return len(embedding) == BUILTIN_DIMENSION and any(embedding) and all(type(value) in (int, float) and math.isfinite(value) for value in embedding)


def _vector(embedding: Sequence[float]) -> str:
    if not valid_embedding(embedding):
        raise ValueError(f"Expected a nonzero vector of {BUILTIN_DIMENSION} finite numbers")
    return json.dumps(embedding, allow_nan=False)


def _rank(rows: Sequence[dict], limit: int) -> list[dict]:
    candidates: list[SearchHit] = []
    by_key: dict[tuple[SearchScope, str, int], dict] = {}
    for row in rows:
        scope = SearchScope("desktop", row["grant_id"])
        record = SearchRecord(row["path"], row["content"], row["ordinal"], row["start_line"], row["end_line"])
        by_key[scope, record.path, record.ordinal] = row
        if row["name_hit"] or row["content_hit"]:
            candidates.append(SearchHit(scope, record, 2 * row["name_hit"] + row["content_hit"], "exact"))
        if row["structure_hit"]:
            candidates.append(SearchHit(scope, record, 1.0, "structure"))
        if row["text_score"]:
            candidates.append(SearchHit(scope, record, row["text_score"], "text"))
        if row["similarity"] is not None:
            candidates.append(SearchHit(scope, record, row["similarity"], "semantic"))

    ranked = rank_hits(candidates, limit=len(by_key))
    # Preserve Desktop's literal filename and excerpt priority across independent grants.
    ordered = sorted(ranked, key=lambda hit: (not by_key[hit.identity]["name_hit"], not by_key[hit.identity]["content_hit"]))
    results = []
    seen = set()
    for hit in ordered:
        key = (hit.scope, hit.record.path)
        if key in seen:
            continue
        seen.add(key)
        row = by_key[hit.identity]
        result = {k: row[k] for k in ("grant_id", "path", "ordinal", "source_hash", "content")}
        result["score"] = row["similarity"] if row["similarity"] is not None and math.isfinite(row["similarity"]) else hit.score
        if hit.record.start_line is not None:
            result.update(start_line=hit.record.start_line, end_line=hit.record.end_line)
        results.append(result)
        if len(results) >= limit:
            break
    return results


class FolderStore:
    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def inventory(self, grant_id: str) -> FolderInventory:
        """Read only cheap per-file state. A legacy grant already has a pinned identity."""
        import psycopg

        with psycopg.connect(self._database_url) as db, db.cursor() as cursor:
            cursor.execute("SELECT fingerprint FROM desktop_folder_indexes WHERE grant_id=%s", (grant_id,))
            binding = cursor.fetchone()
            cursor.execute(
                """SELECT path, min(metadata->>'signature'), count(*), min(fingerprint),
                          bool_and(embedding IS NOT NULL) AND min(fingerprint) = max(fingerprint),
                          min(metadata->>'source_hash')
                   FROM desktop_folder_chunks WHERE grant_id=%s GROUP BY path""",
                (grant_id,),
            )
            rows = cursor.fetchall()
        fingerprint = binding[0] if binding else next((row[3] for row in rows if row[3]), "")
        return FolderInventory(
            fingerprint,
            {
                path: FileState(signature or "", count, bool(fingerprint and identity == fingerprint and complete), digest or "")
                for path, signature, count, identity, complete, digest in rows
            },
        )

    def vectors(self, grant_id: str, fingerprint: str, paths: list[str]) -> dict[str, list[float]]:
        """Reuse only exact content in this grant and the same verified embedding space."""
        import psycopg

        with psycopg.connect(self._database_url) as db:
            rows = db.execute(
                """SELECT content, embedding::text FROM desktop_folder_chunks
                   WHERE grant_id=%s AND fingerprint=%s AND path=ANY(%s) AND embedding IS NOT NULL""",
                (grant_id, fingerprint, paths),
            )
            return {content: json.loads(vector) for content, vector in rows}

    def publish(
        self,
        grant_id: str,
        delta: FolderDelta,
        *,
        before_commit: Callable[[], None] | None = None,
        source_revision: str | None = None,
    ) -> None:
        values = [
            (
                grant_id,
                path,
                record.ordinal,
                delta.fingerprint,
                record.metadata["source_hash"],
                record.content,
                _vector(record.embedding) if record.embedding is not None else None,
                json.dumps(record.metadata),
            )
            for path, records in delta.changed.items()
            if path not in delta.repairs
            for record in records
        ]
        repairs = [
            (delta.fingerprint, _vector(record.embedding), grant_id, path, record.ordinal, record.metadata["source_hash"], record.content, delta.fingerprint)
            for path in delta.repairs
            for record in delta.changed[path]
            if record.embedding is not None
        ]
        import psycopg

        # A transaction publishes the entire delta. Readers see the old or new index, never a partial refresh.
        with psycopg.connect(self._database_url) as db, db.cursor() as cursor:
            cursor.execute(
                _UPSERT_INDEX,
                (grant_id, delta.fingerprint, source_revision),
            )
            paths = list(delta.removed | (delta.changed.keys() - delta.repairs))
            if paths:
                cursor.execute(_DELETE + " AND path=ANY(%s)", (grant_id, paths))
            if values:
                cursor.executemany(_INSERT, values)
            if repairs:
                cursor.executemany(
                    """UPDATE desktop_folder_chunks SET fingerprint=%s, embedding=%s::vector
                       WHERE grant_id=%s AND path=%s AND ordinal=%s AND source_hash=%s AND content=%s
                         AND (embedding IS NULL OR fingerprint <> %s)""",
                    repairs,
                )
            if before_commit is not None:
                before_commit()

    def touch_indexed(
        self,
        grant_id: str,
        fingerprint: str,
        *,
        before_commit: Callable[[], None] | None = None,
        source_revision: str | None = None,
    ) -> None:
        import psycopg

        with psycopg.connect(self._database_url) as db:
            db.execute(_UPSERT_INDEX, (grant_id, fingerprint, source_revision))
            if before_commit is not None:
                before_commit()

    def source_revisions(self, grant_ids: list[str]) -> dict[str, str | None]:
        if not grant_ids:
            return {}
        import psycopg

        with psycopg.connect(self._database_url) as db:
            rows = db.execute(
                "SELECT grant_id, source_revision FROM desktop_folder_indexes WHERE grant_id = ANY(%s)",
                (grant_ids,),
            ).fetchall()
        return {row[0]: row[1] for row in rows}

    def stats(self, grant_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not grant_ids:
            return {}
        import psycopg

        with psycopg.connect(self._database_url) as db:
            rows = db.execute(
                """SELECT k.grant_id,
                          count(DISTINCT c.path) AS file_count,
                          count(c.path) AS chunk_count,
                          coalesce(sum(octet_length(c.content) + CASE WHEN c.embedding IS NOT NULL THEN 1536 ELSE 0 END + octet_length(c.path)), 0) AS size_bytes,
                          i.last_indexed_at,
                          count(c.path) FILTER (WHERE c.embedding IS NOT NULL AND coalesce(i.fingerprint, c.fingerprint) <> '' AND c.fingerprint = coalesce(i.fingerprint, c.fingerprint)) AS embedded_count,
                          coalesce(max(i.fingerprint), max(c.fingerprint), '') AS fingerprint
                   FROM unnest(%s::text[]) AS k(grant_id)
                   LEFT JOIN desktop_folder_indexes i ON i.grant_id = k.grant_id
                   LEFT JOIN desktop_folder_chunks c ON c.grant_id = k.grant_id
                   GROUP BY k.grant_id, i.last_indexed_at""",
                (grant_ids,),
            )
            return {
                grant_id: {
                    "file_count": int(file_count),
                    "chunk_count": int(chunk_count),
                    "size_bytes": int(size_bytes),
                    "last_indexed_at": timestamp.isoformat() if timestamp is not None else None,
                    "embedded_count": int(embedded_count),
                    "fingerprint": str(fingerprint or ""),
                }
                for grant_id, file_count, chunk_count, size_bytes, timestamp, embedded_count, fingerprint in rows
                if file_count or chunk_count or timestamp is not None or fingerprint
            }

    def remove(self, grant_id: str) -> None:
        import psycopg

        with psycopg.connect(self._database_url) as db:
            db.execute(_DELETE, (grant_id,))
            db.execute("DELETE FROM desktop_folder_indexes WHERE grant_id=%s", (grant_id,))

    def prune_prefix(self, prefix: str, keep_ids: Sequence[str]) -> None:
        if not prefix or any(c in prefix for c in "%_"):
            raise ValueError("Invalid prefix")
        import psycopg

        with psycopg.connect(self._database_url) as db:
            db.execute("DELETE FROM desktop_folder_chunks WHERE starts_with(grant_id, %s) AND NOT (grant_id = ANY(%s))", (prefix, list(keep_ids)))
            db.execute("DELETE FROM desktop_folder_indexes WHERE starts_with(grant_id, %s) AND NOT (grant_id = ANY(%s))", (prefix, list(keep_ids)))

    def has_vectors(self, ids: list[str], fingerprint: str) -> bool:
        import psycopg

        with psycopg.connect(self._database_url) as db:
            return (
                db.execute(
                    "SELECT 1 FROM desktop_folder_chunks c LEFT JOIN desktop_folder_indexes i USING (grant_id) WHERE " + _COMPATIBLE + " LIMIT 1",
                    {"hybrid": ids, "fingerprint": fingerprint},
                ).fetchone()
                is not None
            )

    def search(
        self,
        grant_ids: list[str],
        fingerprint: str,
        query: str,
        embedding: list[float] | None,
        limit: int = 10,
        *,
        hybrid_ids: list[str] | None = None,
        code_ids: list[str] | None = None,
    ) -> list[dict]:
        query = query.strip()
        if not grant_ids or not query or limit <= 0:
            return []
        vector = _vector(embedding) if embedding is not None and fingerprint else None
        import psycopg
        from psycopg.rows import dict_row

        params = {
            "ids": grant_ids,
            "hybrid": grant_ids if hybrid_ids is None else hybrid_ids,
            "code": code_ids or [],
            "fingerprint": fingerprint,
            "query": query,
            "vector": vector,
            "depth": _MAX_RESULTS,
        }
        with psycopg.connect(self._database_url) as db, db.cursor(row_factory=dict_row) as cursor:
            cursor.execute(_SEARCH.replace("{similarity}", _SIMILARITY if vector else "NULL::double precision"), params)
            return _rank(cursor.fetchall(), min(limit, _MAX_RESULTS))
