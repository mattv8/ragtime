"""Profile-local MCP connection catalog and guarded tool execution."""

from __future__ import annotations

import asyncio
import builtins
import json
import threading
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragtime.desktop_mcp_client import McpTransport, open_mcp_session
from ragtime.desktop_mcp_oauth import McpOAuthFlow
from ragtime.desktop_mcp_store import McpStore

_MAX_JSON_BYTES = 256 * 1024
_MAX_TOOLS = 100
_TIMEOUT = 30
_INTERACTIVE_TIMEOUT = 300


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class McpAuth(_Model):
    mode: Literal["none", "bearer", "headers", "oauth"] = "none"
    token: str | None = Field(default=None, max_length=8192, repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)


class McpConnectionConfig(_Model):
    name: str = Field(min_length=1, max_length=200)
    transport: Literal["stdio", "streamable_http", "sse"]
    url: str | None = Field(default=None, max_length=4096)
    command: str | None = Field(default=None, max_length=4096)
    args: list[str] = Field(default_factory=list, max_length=100)
    cwd: str | None = Field(default=None, max_length=4096)
    env: dict[str, str] = Field(default_factory=dict, repr=False)
    auth: McpAuth = Field(default_factory=McpAuth, repr=False)

    @field_validator("url")
    @classmethod
    def reject_url_secrets(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                parsed = urlsplit(value)
                if parsed.username is not None or parsed.password is not None or "?" in value or "#" in value:
                    raise ValueError
            except ValueError:
                raise ValueError("MCP URLs must not contain userinfo, query, or fragment") from None
        return value


class McpTool(_Model):
    name: str = Field(min_length=1, max_length=256)
    description: str = Field(default="", max_length=8192)
    input_schema: dict = Field(default_factory=dict)


class PublicMcpServer(_Model):
    id: str
    name: str
    transport: Literal["stdio", "streamable_http", "sse"]
    url: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    auth_mode: str
    has_secrets: bool
    status: str
    tools: list[McpTool]


def _bounded(value: object) -> None:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid MCP data") from None
    if len(encoded) > _MAX_JSON_BYTES:
        raise ValueError("MCP data exceeds limit")


def _transport(config: McpConnectionConfig) -> McpTransport:
    _bounded(config.model_dump())
    headers = {}
    if config.auth.mode == "bearer":
        if not config.auth.token:
            raise ValueError("MCP bearer token required")
        headers = {"Authorization": f"Bearer {config.auth.token}"}
    elif config.auth.mode == "headers":
        headers = dict(config.auth.headers)
    if config.transport == "stdio" and config.auth.mode != "none":
        raise ValueError("MCP authentication requires HTTP")
    return McpTransport(config.transport, config.url, config.command, list(config.args), config.cwd, dict(config.env), headers)


def _tools(values: list[McpTool]) -> list[McpTool]:
    if len(values) > _MAX_TOOLS:
        raise ValueError("Too many MCP tools")
    result = [McpTool.model_validate(value) for value in values]
    if len({tool.name for tool in result}) != len(result):
        raise ValueError("Duplicate MCP tool")
    _bounded([tool.model_dump() for tool in result])
    return result


class McpConnections:
    def __init__(self, profile_root: Path):
        self._store = McpStore(profile_root)
        self._lock = threading.RLock()
        self._items = self._store.load()
        self._oauth_versions: dict[str, int] = dict.fromkeys(self._items, 0)
        self._oauth_locks: dict[str, asyncio.Lock] = {}
        self.revision = 0
        self._closed = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.revision += 1

    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("MCP connections are closed")

    def saved(self, server_id: str) -> tuple[McpConnectionConfig, dict, int]:
        with self._lock:
            self._require_open()
            try:
                row = self._items[server_id]
            except KeyError:
                raise ValueError("Unknown MCP connection") from None
            return McpConnectionConfig.model_validate(deepcopy(row["config"])), deepcopy(row["oauth"]), self.revision

    def saved_with_oauth_version(self, server_id: str) -> tuple[McpConnectionConfig, dict, int, int]:
        with self._lock:
            config, oauth, revision = self.saved(server_id)
            return config, oauth, revision, self._oauth_versions.get(server_id, 0)

    def oauth_lock(self, server_id: str) -> asyncio.Lock:
        with self._lock:
            lock = self._oauth_locks.get(server_id)
            if lock is None:
                lock = self._oauth_locks[server_id] = asyncio.Lock()
            return lock

    def _public(self, server_id: str, row: dict) -> PublicMcpServer:
        config = McpConnectionConfig.model_validate(row["config"])
        return PublicMcpServer(
            id=server_id,
            name=config.name,
            transport=config.transport,
            url=config.url,
            command=config.command,
            args=config.args,
            cwd=config.cwd,
            auth_mode=config.auth.mode,
            has_secrets=bool(config.env or config.auth.token or config.auth.headers or row["oauth"]),
            status="ready",
            tools=_tools(row["tools"]),
        )

    def list(self) -> list[PublicMcpServer]:
        with self._lock:
            self._require_open()
            return [self._public(key, row) for key, row in self._items.items()]

    def save(
        self,
        config: McpConnectionConfig,
        tools: builtins.list[McpTool],
        *,
        oauth: dict,
        server_id: str | None,
        expected_revision: int,
        expected_oauth_version: int | None = None,
        preserve_oauth: bool = False,
    ) -> PublicMcpServer:
        _transport(config)
        validated_tools = _tools(tools)
        _bounded(oauth)
        with self._lock:
            self._require_open()
            if expected_revision != self.revision:
                raise ValueError("MCP connections changed")
            if server_id is not None and server_id not in self._items:
                raise ValueError("Unknown MCP connection")
            if server_id is not None and preserve_oauth:
                effective_oauth = deepcopy(self._items[server_id]["oauth"])
            else:
                if server_id is not None and expected_oauth_version is not None and self._oauth_versions.get(server_id, 0) != expected_oauth_version:
                    raise ValueError("MCP OAuth credentials changed")
                effective_oauth = deepcopy(oauth)
            server_id = server_id or uuid.uuid4().hex
            updated = deepcopy(self._items)
            updated[server_id] = {"config": config.model_dump(), "tools": [t.model_dump() for t in validated_tools], "oauth": effective_oauth}
            self._store.save(updated)
            self._items = updated
            if not preserve_oauth or server_id not in self._oauth_versions:
                self._oauth_versions[server_id] = self._oauth_versions.get(server_id, 0) + 1
            self.revision += 1
            return self._public(server_id, updated[server_id])

    def remove(self, server_id: str) -> None:
        with self._lock:
            self._require_open()
            if server_id not in self._items:
                raise ValueError("Unknown MCP connection")
            updated = deepcopy(self._items)
            del updated[server_id]
            self._store.save(updated)
            self._items = updated
            self._oauth_versions.pop(server_id, None)
            self._oauth_locks.pop(server_id, None)
            self.revision += 1

    def choices(self) -> dict[str, str]:
        return {f"mcp:{server.id}:{tool.name}": f"{server.name}: {tool.name}" for server in self.list() for tool in server.tools}

    def _find_tool(self, item: str) -> tuple[str, McpTool]:
        for server in self.list():
            for tool in server.tools:
                if item == f"mcp:{server.id}:{tool.name}":
                    return server.id, tool
        raise ValueError("Unknown MCP tool")

    def description(self, item: str) -> str:
        server_id, tool = self._find_tool(item)
        server = next(server for server in self.list() if server.id == server_id)
        return f"Source: {server.name}. {tool.description} Arguments: {json.dumps(tool.input_schema)}"

    async def probe(self, config: McpConnectionConfig, *, auth: httpx.Auth | None) -> builtins.list[McpTool]:
        try:
            interactive = config.auth.mode == "oauth" and auth is not None
            timeout = _INTERACTIVE_TIMEOUT if interactive else _TIMEOUT
            setup_options = {"setup_timeout": timeout} if interactive else {}
            async with asyncio.timeout(timeout):
                async with open_mcp_session(_transport(config), auth=auth, **setup_options) as session:
                    result: builtins.list[McpTool] = []
                    cursor = None
                    seen: set[str] = set()
                    while True:
                        page = await session.list_tools(cursor=cursor)
                        result.extend(McpTool(name=t.name, description=t.description or "", input_schema=t.inputSchema) for t in page.tools)
                        _tools(result)
                        cursor = page.nextCursor
                        if not cursor:
                            return result
                        if cursor in seen or len(seen) >= _MAX_TOOLS:
                            raise ValueError("Invalid MCP catalog")
                        seen.add(cursor)
        except Exception:
            raise ValueError("MCP connection test failed") from None

    def _check(self, revision: int, admitted: Callable[[], bool]) -> None:
        with self._lock:
            self._require_open()
            if revision != self.revision or not admitted():
                raise ValueError("MCP access changed")

    def _save_oauth(self, server_id: str, revision: int, oauth: dict, expected_oauth_version: int) -> None:
        _bounded(oauth)
        with self._lock:
            if self._closed or revision != self.revision or server_id not in self._items:
                raise ValueError("MCP access changed")
            if self._oauth_versions.get(server_id, 0) != expected_oauth_version:
                raise ValueError("MCP OAuth record changed")
            updated = deepcopy(self._items)
            updated[server_id]["oauth"] = deepcopy(oauth)
            self._store.save(updated)
            self._items = updated
            # Token rotation does not change tool grants, so the revision stays put.
            self._oauth_versions[server_id] = expected_oauth_version + 1

    async def call(self, item: str, arguments: dict, *, admitted: Callable[[], bool]) -> dict:
        _bounded(arguments)
        with self._lock:
            server_id, tool = self._find_tool(item)
            config, _, _, _ = self.saved_with_oauth_version(server_id)
        if config.auth.mode != "oauth":
            return await self._call(server_id, tool, arguments, admitted=admitted)
        async with self.oauth_lock(server_id):
            return await self._call(server_id, tool, arguments, admitted=admitted, oauth_locked=True)

    async def _call(self, server_id: str, tool: McpTool, arguments: dict, *, admitted: Callable[[], bool], oauth_locked: bool = False) -> dict:
        config, oauth, revision, oauth_version = self.saved_with_oauth_version(server_id)
        if config.auth.mode == "oauth" and not oauth_locked:
            raise ValueError("MCP access changed")
        self._check(revision, admitted)
        flow = None
        # Mutable tracker: each SDK write inside this call advances the expected OAuth version.
        version = [oauth_version]

        def persist(record: dict) -> None:
            self._save_oauth(server_id, revision, record, version[0])
            version[0] += 1

        try:
            async with asyncio.timeout(_TIMEOUT):
                auth = None
                if config.auth.mode == "oauth":
                    flow = McpOAuthFlow(config.url or "", oauth, on_update=persist)
                    auth = await flow.start()
                async with open_mcp_session(_transport(config), auth=auth) as session:
                    self._check(revision, admitted)
                    response = await session.call_tool(tool.name, arguments)
                    self._check(revision, admitted)
                    result = response.model_dump(mode="json", exclude_none=True)
                    _bounded(result)
        except Exception:
            raise ValueError("MCP tool call failed or access changed") from None
        finally:
            if flow is not None:
                try:
                    await flow.close()
                except Exception:
                    raise ValueError("MCP tool call failed") from None
        self._check(revision, admitted)
        return result
