"""Portable PostgreSQL discovery and query helpers."""

import asyncio
import math
from typing import Any

import psycopg
import sqlglot

_MAX_TIMEOUT = 86400.0


def _timeout(value: float, *, allow_zero: bool = False) -> float:
    if not math.isfinite(value) or value < 0 or value > _MAX_TIMEOUT or (value == 0 and not allow_zero):
        raise ValueError("Invalid timeout")
    return value


async def _connect(host: str, port: int, user: str, password: str, database: str, timeout: float, **kwargs: Any) -> Any:
    return await psycopg.AsyncConnection.connect(
        host=host, port=port, user=user, password=password, dbname=database, connect_timeout=max(1, math.ceil(timeout)) if timeout else 0, **kwargs
    )


async def discover_postgres_databases_psycopg(host: str, port: int, user: str, password: str, timeout: float = 15.0) -> list[tuple[str, bool]]:
    _timeout(timeout)

    async def work() -> list[tuple[str, bool]]:
        async with await _connect(host, port, user, password, "postgres", timeout) as conn:
            async with conn.cursor() as cursor:
                await cursor.execute(
                    "SELECT datname, has_database_privilege(current_user, datname, 'CONNECT') FROM pg_database WHERE datistemplate = false AND datallowconn = true ORDER BY datname"
                )
                return await cursor.fetchall()

    return await asyncio.wait_for(work(), timeout=timeout)


async def test_postgres_connection_psycopg(host: str, port: int, user: str, password: str, database: str, timeout: float = 10.0) -> str:
    _timeout(timeout)

    async def work() -> str:
        async with await _connect(host, port, user, password, database, timeout) as conn:
            async with conn.cursor() as cursor:
                await cursor.execute("SELECT version()")
                return str((await cursor.fetchone())[0])

    return await asyncio.wait_for(work(), timeout=timeout)


async def execute_postgres_query_psycopg(
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
    query: str,
    *,
    allow_write: bool = False,
    max_results: int = 100,
    timeout_seconds: float = 30.0,
) -> str:
    _timeout(timeout_seconds, allow_zero=True)
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
        raise ValueError("max_results must be a positive integer")
    if not allow_write and len([statement for statement in sqlglot.parse(query, read="postgres") if statement is not None]) != 1:
        raise ValueError("Only a single SQL statement is allowed in read-only mode")
    options = []
    if not allow_write:
        options.append("-c default_transaction_read_only=on")
    if timeout_seconds > 0:
        options.append(f"-c statement_timeout={max(1, int(timeout_seconds * 1000))}")

    async def work() -> str:
        async with await _connect(host, port, user, password, database, timeout_seconds, options=" ".join(options), autocommit=allow_write) as conn:
            if not allow_write:
                await conn.set_read_only(True)
            async with conn.cursor() as cursor:
                await cursor.execute(query)
                if cursor.description is None:
                    if not allow_write:
                        await conn.rollback()
                    return f"{cursor.rowcount} rows affected"
                rows = await cursor.fetchmany(max_results + 1)
                headers = [str(column[0]) for column in cursor.description]

                def cell(value: Any) -> str:
                    return str(value if value is not None else "").replace("\t", " ").replace("\r", " ").replace("\n", " ")

                lines = ["\t".join(headers)]
                lines.extend("\t".join(cell(value) for value in row) for row in rows[:max_results])
                if len(rows) > max_results:
                    lines.append(f"Results truncated to {max_results} rows.")
                if not allow_write:
                    await conn.rollback()
                return "\n".join(lines)

    return await asyncio.wait_for(work(), timeout=timeout_seconds or None)
