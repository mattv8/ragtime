"""Bounded synchronous libpq work, compatible with the Windows subprocess loop."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, LiteralString, TypeVar
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import UUID

if TYPE_CHECKING:
    from psycopg import Connection

_POOL_SIZE = 4
_STATEMENT_SECONDS = 30
_T = TypeVar("_T")
_Settlement = tuple[LiteralString, tuple[str, ...]]


class DesktopDatabaseError(RuntimeError):
    """A safe diagnostic. Never attach the query, row or connection string."""

    def __init__(self, message: str, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


class DesktopCommitError(DesktopDatabaseError):
    """Commit wasn't confirmed. Never infer a rollback or repeat the write."""


class UniqueViolationError(DesktopDatabaseError):
    code = "P2002"


class TableNotFoundError(DesktopDatabaseError):
    code = "P2021"


def _connection_options(url: str) -> dict[str, str]:
    try:
        parts = urlsplit(url)
        params = parse_qs(parts.query, keep_blank_values=True, strict_parsing=True)
        (certificate,) = params["sslrootcert"]
        root = Path(certificate)
        if (
            parts.scheme != "postgresql"
            or parts.hostname != "127.0.0.1"
            or not parts.port
            or parts.username != "ragtime_app"
            or not parts.password
            or parts.path != "/ragtime"
            or parts.fragment
            or params.keys() != {"sslrootcert", "sslmode", "connect_timeout"}
            or params["sslmode"] != ["verify-full"]
            or params["connect_timeout"] != ["5"]
            or not root.is_absolute()
            or not root.is_file()
        ):
            raise ValueError
        return {
            "host": "127.0.0.1",
            "hostaddr": "127.0.0.1",
            "port": str(parts.port),
            "user": "ragtime_app",
            "dbname": "ragtime",
            "password": unquote(parts.password),
            "sslmode": "verify-full",
            "sslrootcert": certificate,
            "gssencmode": "disable",
            "connect_timeout": "5",
            "options": f"-c timezone=UTC -c statement_timeout={_STATEMENT_SECONDS * 1000} -c idle_in_transaction_session_timeout=60000",
        }
    except (KeyError, OSError, ValueError):
        raise DesktopDatabaseError("Invalid private database configuration") from None


def _translate_error(error: Exception) -> Exception:
    state = getattr(error, "sqlstate", None)
    if state == "57014":
        return TimeoutError("Database operation timed out")
    if state == "23505":
        return UniqueViolationError("Duplicate database key", state)
    if state == "42P01":
        return TableNotFoundError("Missing database table", state)
    message = {
        "23503": "Invalid database relation",
        "23502": "Required database value missing",
        "42501": "Database access denied",
    }.get(state or "", "Desktop database operation failed")
    return DesktopDatabaseError(message, state)


def raw_value(value: Any) -> Any:
    """Match the shared repository's JSON-compatible raw wire format."""
    if isinstance(value, datetime):
        value = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, datetime | time):
        precision = "microseconds" if value.microsecond % 1000 else "milliseconds" if value.microsecond else "seconds"
        return value.isoformat(timespec=precision)
    if isinstance(value, date | UUID):
        return str(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, list):
        return [raw_value(item) for item in value]
    return value


async def _drain(future: asyncio.Future[Any]) -> None:
    # A second cancellation must not return an in-flight connection to the pool.
    while not future.done():
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.shield(future)
    if not future.cancelled():
        future.exception()


class _Slot:
    def __init__(self, options: dict[str, str]) -> None:
        self.options = options
        self.connection: Connection[Any] | None = None

    def open(self) -> None:
        import psycopg
        from psycopg.conninfo import make_conninfo

        if self.connection is None or self.connection.closed:
            # Some shared raw statements contain one-off literals. Disabling
            # the threshold also prevents Psycopg's client-side SQL count cache.
            self.connection = psycopg.connect(make_conninfo(**self.options), prepare_threshold=None)

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def cancel(self) -> None:
        if self.connection is not None and not self.connection.closed:
            self.connection.cancel_safe(timeout=2)

    def finish(self, commit: bool) -> None:
        if self.connection is None:
            raise DesktopDatabaseError("Missing database connection")
        try:
            if commit:
                self.connection.commit()
            else:
                self.connection.rollback()
        except Exception:
            self.close()
            raise

    def settle(self, statements: list[_Settlement]) -> None:
        # A failed COMMIT discarded its connection. Reopen this same slot
        # with the pinned settings, even if the pool is already draining.
        self.open()
        connection = self.connection
        if connection is None:
            raise DesktopDatabaseError("Missing settlement connection")
        try:
            with connection.transaction():
                connection.execute("SET LOCAL transaction_timeout = '6s'")
                connection.execute("SET LOCAL statement_timeout = '4s'")
                connection.execute("SET LOCAL lock_timeout = '2s'")
                for statement, parameters in statements:
                    connection.execute(statement, parameters)
        except Exception:
            self.close()
            raise


class Session:
    """One exclusive lease; a transaction never reconnects or replays work."""

    def __init__(self, slot: _Slot, executor: ThreadPoolExecutor) -> None:
        self.slot = slot
        self.executor = executor
        self.active = True
        self.failed = False
        self.lock = asyncio.Lock()
        self._settlements: list[_Settlement] = []

    def on_undelivered_commit(self, statement: LiteralString, *parameters: str) -> None:
        """Register a guarded settlement for cancellation or missing commit acknowledgement."""
        self._settlements.append((statement, parameters))

    async def worker(self, operation: Callable[[], _T]) -> _T:
        future = asyncio.get_running_loop().run_in_executor(self.executor, operation)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            self.failed = True
            cancel = asyncio.create_task(asyncio.to_thread(self.slot.cancel))
            await _drain(cancel)
            await _drain(future)
            raise
        except Exception as error:
            self.failed = True
            raise _translate_error(error) from None

    async def execute(self, sql: str, parameters: tuple[Any, ...]) -> tuple[list[dict[str, Any]], int]:
        def run() -> tuple[list[dict[str, Any]], int]:
            from psycopg import RawCursor
            from psycopg.rows import dict_row

            connection = self.slot.connection
            if connection is None:
                raise DesktopDatabaseError("Database is disconnected")
            # RawCursor binds PostgreSQL's $n natively, including repeated,
            # out-of-order and array parameters. SQL text is never rewritten.
            with RawCursor(connection, row_factory=dict_row) as cursor:
                cursor.execute(sql.encode("utf-8"), parameters)
                return (cursor.fetchall() if cursor.description else [], cursor.rowcount)

        async with self.lock:
            if not self.active or self.failed:
                raise DesktopDatabaseError("Database transaction is closed")
            return await self.worker(run)

    async def _complete(self, operation: Callable[[], None]) -> tuple[asyncio.CancelledError | None, BaseException | None]:
        # Never cancel libpq midway through COMMIT or reconciliation. A caller
        # may interrupt either step repeatedly; retain both outcomes.
        outcome = asyncio.get_running_loop().run_in_executor(self.executor, operation)
        try:
            await asyncio.shield(outcome)
        except asyncio.CancelledError as cancellation:
            await _drain(outcome)
            return cancellation, outcome.exception()
        except Exception as error:
            return None, error
        return None, None

    async def finish(self, commit: bool) -> None:
        async with self.lock:
            self.active = False
            committing = commit and not self.failed
            cancellation, failure = await self._complete(lambda: self.slot.finish(committing))
            error: DesktopDatabaseError | None = None
            if failure is not None:
                if committing:
                    error = DesktopCommitError("Database commit was not confirmed", getattr(failure, "sqlstate", None))
                else:
                    error = DesktopDatabaseError("Database rollback failed", getattr(failure, "sqlstate", None))
            if committing and self._settlements and (cancellation is not None or failure is not None):
                interrupted, problem = await self._complete(lambda: self.slot.settle(self._settlements))
                cancellation = cancellation or interrupted
                if problem is not None:
                    recovery = DesktopDatabaseError("Pending task requires startup recovery", getattr(problem, "sqlstate", None))
                    if error is None:
                        error = recovery
                    else:
                        error.__cause__ = recovery
            if cancellation is not None:
                raise cancellation from error
            if error is not None:
                raise error
            if commit and self.failed:
                raise DesktopDatabaseError("Database transaction aborted")


class Pool:
    def __init__(self, url: str) -> None:
        self._options = _connection_options(url)
        self._lifecycle = asyncio.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._available: asyncio.LifoQueue[_Slot] = asyncio.LifoQueue()
        self._drained = asyncio.Event()
        self._drained.set()

    def is_connected(self) -> bool:
        return self._executor is not None

    async def connect(self) -> None:
        async with self._lifecycle:
            if self.is_connected():
                return
            executor = ThreadPoolExecutor(max_workers=_POOL_SIZE, thread_name_prefix="desktop-db")
            slots = [_Slot(self._options) for _ in range(_POOL_SIZE)]
            try:
                await Session(slots[-1], executor).worker(slots[-1].open)
            except BaseException:
                slots[-1].close()
                executor.shutdown(wait=False)
                raise
            for slot in slots:
                self._available.put_nowait(slot)
            self._executor = executor

    async def disconnect(self) -> None:
        async with self._lifecycle:
            executor, self._executor = self._executor, None
            if executor is None:
                return

            async def shutdown() -> None:
                await self._drained.wait()
                while not self._available.empty():
                    self._available.get_nowait().close()
                await asyncio.to_thread(executor.shutdown)

            cleanup = asyncio.create_task(shutdown())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await _drain(cleanup)
                raise

    @asynccontextmanager
    async def transaction(self, wait: float = 2.0, timeout: float = _STATEMENT_SECONDS) -> AsyncIterator[Session]:
        executor = self._executor
        if executor is None:
            raise DesktopDatabaseError("Database is disconnected")
        async with asyncio.timeout(wait):
            slot = await self._available.get()
        if executor is not self._executor:
            self._available.put_nowait(slot)
            raise DesktopDatabaseError("Database is disconnected")
        self._drained.clear()
        session = Session(slot, executor)
        try:
            await session.worker(slot.open)
            try:
                async with asyncio.timeout(timeout):
                    yield session
            except BaseException:
                cleanup = asyncio.create_task(session.finish(False))
                await _drain(cleanup)
                raise
            else:
                await session.finish(True)
        finally:
            self._available.put_nowait(slot)
            if self._available.qsize() == _POOL_SIZE:
                self._drained.set()
