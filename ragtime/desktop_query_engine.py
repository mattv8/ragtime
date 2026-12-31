"""Private GraphQL transport for the pinned Prisma Python compatibility client."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import suppress
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx
from prisma._async_http import Response
from prisma.engine import utils
from prisma.engine._abstract import AsyncAbstractEngine

_MAX_FRAME = 64 * 1024 * 1024


class DesktopEngineError(RuntimeError):
    """A protocol or lifecycle fault with no datasource or query text."""


def _prisma_url(url: str) -> str:
    parts = urlsplit(url)
    query = parse_qs(parts.query)
    if parts.hostname != "127.0.0.1" or parts.username != "ragtime_app" or query.get("sslmode") != ["verify-full"]:
        raise DesktopEngineError("Invalid private database URL")
    root = Path(query["sslrootcert"][0])
    if not root.is_absolute() or not root.is_file():
        raise DesktopEngineError("Missing private database trust root")
    return url.split("?", 1)[0] + f"?sslmode=require&sslaccept=strict&sslcert={quote(str(root), safe='')}&connection_limit=4"


class DesktopQueryEngine(AsyncAbstractEngine):
    def __init__(self, payload: Path, url: str) -> None:
        self._directory = payload / "engine"
        self._url = _prisma_url(url)
        self._process: asyncio.subprocess.Process | None = None
        self._serial = asyncio.Lock()
        self._sequence = 0

    @property
    def pid(self) -> int:
        if self._process is None:
            raise DesktopEngineError("Database engine is not running")
        return self._process.pid

    async def connect(self, timeout: timedelta = timedelta(seconds=15), datasources: Any = None) -> None:
        if self._process is not None or datasources:
            raise DesktopEngineError("Cannot replace the private database")
        node = self._directory / ("node.exe" if sys.platform == "win32" else "node")
        self._process = await asyncio.create_subprocess_exec(
            str(node),
            str(self._directory / "query-bridge.cjs"),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR") if name in os.environ},
            limit=_MAX_FRAME,
        )
        try:
            await asyncio.wait_for(self._call("connect", content=self._url), timeout.total_seconds())
        except BaseException:
            await self.aclose()
            raise

    async def _exchange(self, process: asyncio.subprocess.Process, frame: bytes) -> dict:
        if process.stdin is None or process.stdout is None:
            raise DesktopEngineError("Engine pipes are unavailable")
        process.stdin.write(frame)
        await process.stdin.drain()
        response = await process.stdout.readline()
        if not response.endswith(b"\n"):
            raise DesktopEngineError("Database engine stopped")
        reply = json.loads(response)
        if not isinstance(reply, dict) or reply.get("id") != self._sequence or "error" in reply or not isinstance(reply.get("result"), dict):
            raise DesktopEngineError("Database engine rejected a request")
        return reply["result"]

    async def _call(self, method: str, *, content: str = "", tx: str | None = None) -> dict:
        async with self._serial:
            process = self._process
            if process is None or process.returncode is not None:
                raise DesktopEngineError("Database engine is unavailable")
            self._sequence += 1
            frame = json.dumps({"id": self._sequence, "method": method, "content": content, "tx": tx}, ensure_ascii=False).encode() + b"\n"
            if len(frame) > _MAX_FRAME:
                raise DesktopEngineError("Database request is too large")
            # A cancelled caller may leave a reply in the pipe. Consume it while
            # holding the serialization lock so the next request cannot steal it.
            exchange = asyncio.create_task(asyncio.wait_for(self._exchange(process, frame), 60))
            try:
                result = await asyncio.shield(exchange)
            except asyncio.CancelledError:
                with suppress(Exception):
                    await exchange
                raise
            except (ValueError, OSError, asyncio.TimeoutError, DesktopEngineError):
                self.close()
                raise DesktopEngineError("Database engine communication failed") from None
            if result.get("errors"):
                # Prisma's comparison transport maps typed errors using the
                # GraphQL body; no live HTTP endpoint or request is involved.
                utils.handle_response_errors(Response(httpx.Response(400)), result["errors"])
            if result.get("error_code") or result.get("error"):
                raise DesktopEngineError("Database transaction failed")
            return result

    async def query(self, content: str, *, tx_id: Any = None) -> Any:
        return await self._call("query", content=content, tx=tx_id)

    async def start_transaction(self, *, content: str) -> Any:
        return (await self._call("begin", content=content))["id"]

    async def commit_transaction(self, tx_id: Any) -> None:
        await self._call("commit", tx=tx_id)

    async def rollback_transaction(self, tx_id: Any) -> None:
        await self._call("rollback", tx=tx_id)

    async def metrics(self, *, format: Any, global_labels: dict[str, str] | None) -> Any:
        raise DesktopEngineError("Engine metrics are unavailable on desktop")

    def close(self, *, timeout: timedelta | None = None) -> None:
        if self._process is not None and self._process.stdin is not None:
            self._process.stdin.close()

    async def aclose(self, *, timeout: timedelta | None = None) -> None:
        process = self._process
        if process is None:
            return
        self.close()
        try:
            await asyncio.wait_for(process.wait(), timeout.total_seconds() if timeout else 5)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()
        finally:
            self._process = None
