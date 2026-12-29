"""Synchronous persistence for local desktop folder chunks."""

import json
import math

_DIMENSIONS = 384
_MAX_RESULTS = 100
_DELETE = "DELETE FROM desktop_folder_chunks WHERE grant_id=%s"
_INSERT = """
    INSERT INTO desktop_folder_chunks(grant_id, path, ordinal, fingerprint, source_hash, content, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
"""
_SEARCH = """
    WITH ranked AS (
        SELECT grant_id, path, ordinal, source_hash, content,
               1 - (embedding <=> %s::vector) AS score,
               strpos(lower(regexp_replace(path, '^.*/', '')), lower(%s)) > 0 AS name_hit,
               strpos(lower(content), lower(%s)) > 0 AS content_hit
        FROM desktop_folder_chunks
        WHERE grant_id = ANY(%s) AND fingerprint = %s
    ), best AS (
        SELECT DISTINCT ON (grant_id, path) *
        FROM ranked
        ORDER BY grant_id, path, content_hit DESC, score DESC, ordinal
    )
    SELECT grant_id, path, ordinal, source_hash, content, score
    FROM best
    ORDER BY name_hit DESC, content_hit DESC, score DESC, grant_id, path
    LIMIT %s
"""


def _vector(embedding: list[float]) -> str:
    if len(embedding) != _DIMENSIONS or not all(type(value) in (int, float) and math.isfinite(value) for value in embedding):
        raise ValueError(f"Expected {_DIMENSIONS} finite numbers")
    return json.dumps(embedding, allow_nan=False)


class FolderStore:
    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def replace(self, grant_id: str, rows: list[tuple[str, int, str, str, str, list[float]]]) -> None:
        values = [
            (grant_id, path, ordinal, fingerprint, source_hash, content, _vector(vector)) for path, ordinal, fingerprint, source_hash, content, vector in rows
        ]
        import psycopg

        with psycopg.connect(self._database_url) as db, db.cursor() as cursor:
            cursor.execute(_DELETE, (grant_id,))
            if values:
                cursor.executemany(_INSERT, values)

    def remove(self, grant_id: str) -> None:
        self.replace(grant_id, [])

    def search(self, grant_ids: list[str], fingerprint: str, query: str, embedding: list[float], limit: int = 10) -> list[dict]:
        query = query.strip()
        if not grant_ids or not query or limit <= 0:
            return []
        vector = _vector(embedding)
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(self._database_url) as db, db.cursor(row_factory=dict_row) as cursor:
            cursor.execute(_SEARCH, (vector, query, query, grant_ids, fingerprint, min(limit, _MAX_RESULTS)))
            return cursor.fetchall()
