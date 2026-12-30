"""MCP SDK transports for explicitly configured desktop connections."""

import asyncio
import ipaddress
import logging
import math
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

REQUEST_TIMEOUT_SECONDS = 30
_desktop_mcp_logging = ContextVar("desktop_mcp_logging", default=False)
_SDK_LOGGERS = (
    "client",
    "mcp.client.stdio",
    "mcp.client.streamable_http",
    "mcp.client.sse",
    "mcp.client.auth.oauth2",
    "mcp.client.auth.utils",
    "mcp.shared.tool_name_validation",
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


class _DesktopLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _desktop_mcp_logging.get()


_log_filter = _DesktopLogFilter()


@contextmanager
def _suppress_sdk_logs():
    for name in _SDK_LOGGERS:
        logging.getLogger(name).addFilter(_log_filter)
    token = _desktop_mcp_logging.set(True)
    try:
        yield
    finally:
        _desktop_mcp_logging.reset(token)


@dataclass
class McpTransport:
    transport: Literal["stdio", "streamable_http", "sse"]
    url: str | None = None
    command: str | None = None
    args: list[str] = field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict, repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)


def _validate(config: McpTransport) -> None:
    if config.transport == "stdio":
        if not config.command or not Path(config.command).is_absolute():
            raise ValueError("An absolute executable path is required")
        if not Path(config.command).is_file() or not os.access(config.command, os.X_OK):
            raise ValueError("The executable is unavailable")
        if config.cwd is not None and (not Path(config.cwd).is_absolute() or not Path(config.cwd).is_dir()):
            raise ValueError("The working directory is unavailable")
        return
    if config.transport not in ("streamable_http", "sse") or not config.url:
        raise ValueError("Invalid MCP transport")
    try:
        url = urlsplit(config.url)
        host = url.hostname
        port = url.port
        if not host or url.username is not None or url.password is not None or url.fragment:
            raise ValueError
        if port is not None and port == 0:
            raise ValueError
        if url.scheme == "http":
            if host.lower() != "localhost" and not ipaddress.ip_address(host).is_loopback:
                raise ValueError
        elif url.scheme != "https":
            raise ValueError
    except ValueError:
        raise ValueError("Invalid MCP endpoint") from None


async def _reject_redirect(response: httpx.Response) -> None:
    if response.is_redirect:
        raise RuntimeError("MCP redirects are not allowed")


def _http_client(headers: dict[str, str] | None = None, timeout: httpx.Timeout | None = None, auth: httpx.Auth | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers=headers,
        auth=auth,
        timeout=timeout or httpx.Timeout(REQUEST_TIMEOUT_SECONDS),
        follow_redirects=False,
        trust_env=False,
        event_hooks={"response": [_reject_redirect]},
    )


@asynccontextmanager
async def open_mcp_session(config: McpTransport, *, auth: httpx.Auth | None = None, setup_timeout: float = 30.0) -> AsyncIterator[ClientSession]:
    _validate(config)
    if config.transport == "stdio" and auth is not None:
        raise ValueError("HTTP authentication is not valid for stdio")
    if not math.isfinite(setup_timeout) or setup_timeout <= 0:
        raise ValueError("Invalid MCP setup timeout")
    async with AsyncExitStack() as stack:
        stack.enter_context(_suppress_sdk_logs())
        try:
            async with asyncio.timeout(setup_timeout):
                clients: list[httpx.AsyncClient] = []

                def create_client(
                    headers: dict[str, str] | None = None, timeout: httpx.Timeout | None = None, auth: httpx.Auth | None = None
                ) -> httpx.AsyncClient:
                    client = _http_client(headers=headers, timeout=timeout, auth=auth)
                    clients.append(client)
                    return client

                if config.transport == "stdio":
                    assert config.command is not None
                    errlog = stack.enter_context(open(os.devnull, "w"))
                    params = StdioServerParameters(command=config.command, args=config.args, cwd=config.cwd, env=config.env)
                    streams = await stack.enter_async_context(stdio_client(params, errlog=errlog))
                elif config.transport == "streamable_http":
                    assert config.url is not None
                    client = await stack.enter_async_context(create_client(headers=config.headers, auth=auth, timeout=httpx.Timeout(setup_timeout)))
                    streams = await stack.enter_async_context(streamable_http_client(config.url, http_client=client))
                else:
                    assert config.url is not None
                    streams = await stack.enter_async_context(
                        sse_client(
                            config.url,
                            headers=config.headers,
                            auth=auth,
                            timeout=setup_timeout,
                            sse_read_timeout=setup_timeout,
                            httpx_client_factory=create_client,
                        )
                    )
                session = await stack.enter_async_context(ClientSession(streams[0], streams[1], read_timeout_seconds=timedelta(seconds=setup_timeout)))
                await session.initialize()
                # SDK 1.x stores the default request timeout here; initialize has no timeout argument.
                session._session_read_timeout_seconds = timedelta(seconds=REQUEST_TIMEOUT_SECONDS)
                for client in clients:
                    client.timeout = httpx.Timeout(REQUEST_TIMEOUT_SECONDS)
        except Exception:
            try:
                await stack.aclose()
            except Exception:
                pass
            raise RuntimeError("Could not initialize MCP connection") from None
        yield session
