"""Desktop MCP connection test operations and narrow HTTP routes."""

import asyncio
import secrets
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ragtime.desktop_mcp import McpConnectionConfig, McpConnections, McpTool
from ragtime.desktop_mcp_oauth import McpOAuthFlow

_LIFETIME = 300
_MAX_OPERATIONS = 32


@dataclass
class _Operation:
    config: McpConnectionConfig
    server_id: str | None
    revision: int
    oauth: dict
    expires: float
    refresh: bool = False
    inherited_oauth: bool = False
    initial_oauth: dict = field(default_factory=dict)
    oauth_version: int | None = None
    oauth_changed: bool = False
    status: str = "testing"
    tools: list[McpTool] = field(default_factory=list)
    task: asyncio.Task | None = None
    flow: McpOAuthFlow | None = None
    expiry_handle: asyncio.TimerHandle | None = None


def _identity(config: McpConnectionConfig) -> tuple:
    return (config.transport, config.url, config.command, tuple(config.args), config.cwd, config.auth.mode)


def _secret_values(value: object) -> list[str]:
    if isinstance(value, dict):
        return [item for child in value.values() for item in _secret_values(child)]
    if isinstance(value, list):
        return [item for child in value for item in _secret_values(child)]
    return [value] if isinstance(value, str) and value else []


def _catalog_strings(value: object) -> list[str]:
    if isinstance(value, dict):
        return [*map(str, value.keys()), *(item for child in value.values() for item in _catalog_strings(child))]
    if isinstance(value, list):
        return [item for child in value for item in _catalog_strings(child)]
    return [value] if isinstance(value, str) else []


def _check_catalog(operation: _Operation) -> None:
    config = operation.config
    private = [config.env, config.auth.token, config.auth.headers, operation.oauth]
    catalog = _catalog_strings([tool.model_dump(mode="json") for tool in operation.tools])
    if any(secret in value for secret in _secret_values(private) for value in catalog):
        raise ValueError("Catalog contains private data")


def _inherit_secrets(config: McpConnectionConfig, previous: McpConnectionConfig) -> McpConnectionConfig:
    if _identity(config) != _identity(previous):
        return config
    updates: dict[str, Any] = {}
    if "env" not in config.model_fields_set:
        updates["env"] = deepcopy(previous.env)
    auth_updates = {name: deepcopy(getattr(previous.auth, name)) for name in ("token", "headers") if name not in config.auth.model_fields_set}
    if auth_updates:
        updates["auth"] = config.auth.model_copy(update=auth_updates, deep=True)
    return config.model_copy(update=updates, deep=True)


class McpOperations:
    def __init__(self, connections: McpConnections):
        self.connections = connections
        self._operations: dict[str, _Operation] = {}
        self._tasks: set[asyncio.Task] = set()
        self._closed = False

    def _expire(self) -> None:
        now = time.monotonic()
        for operation_id, operation in list(self._operations.items()):
            if now >= operation.expires:
                self._operations.pop(operation_id)
                if operation.expiry_handle:
                    operation.expiry_handle.cancel()
                if operation.task:
                    operation.task.cancel()

    def begin(
        self,
        config: McpConnectionConfig,
        server_id: str | None = None,
        *,
        refresh: bool = False,
        reauthorize: bool = False,
    ) -> dict:
        self._expire()
        if self._closed or len(self._operations) >= _MAX_OPERATIONS:
            raise ValueError("Cannot start operation")
        config = config.model_copy(deep=True)
        oauth = {}
        inherited_oauth = False
        revision = self.connections.revision
        if reauthorize and (server_id is None or refresh or config.auth.mode != "oauth"):
            raise ValueError("Invalid reauthorization")
        if server_id is not None:
            previous, saved_oauth, revision = self.connections.saved(server_id)
            if _identity(config) == _identity(previous):
                inherited_oauth = not refresh and not reauthorize and config.auth.mode == "oauth"
                config = _inherit_secrets(config, previous)
                if reauthorize and config != previous:
                    raise ValueError("Invalid reauthorization")
                if not reauthorize:
                    oauth = deepcopy(saved_oauth)
            elif reauthorize:
                raise ValueError("Invalid reauthorization")
        operation_id = secrets.token_urlsafe(24)
        operation = _Operation(config, server_id, revision, oauth, time.monotonic() + _LIFETIME, refresh, inherited_oauth)
        self._operations[operation_id] = operation
        operation.task = asyncio.create_task(self._run(operation))
        self._tasks.add(operation.task)
        operation.task.add_done_callback(self._tasks.discard)
        operation.expiry_handle = asyncio.get_running_loop().call_later(_LIFETIME, self._expire)
        return self.status(operation_id)

    def refresh(self, server_id: str) -> dict:
        config, _, _ = self.connections.saved(server_id)
        return self.begin(config, server_id, refresh=True)

    async def _run(self, operation: _Operation) -> None:
        try:
            if (operation.refresh or operation.inherited_oauth) and operation.config.auth.mode == "oauth" and operation.server_id is not None:
                async with self.connections.oauth_lock(operation.server_id):
                    saved_config, saved_oauth, saved_revision, oauth_version = self.connections.saved_with_oauth_version(operation.server_id)
                    if saved_revision != operation.revision or _identity(saved_config) != _identity(operation.config):
                        raise ValueError("MCP access changed")
                    if time.monotonic() >= operation.expires:
                        raise TimeoutError()
                    operation.oauth = deepcopy(saved_oauth)
                    operation.initial_oauth = deepcopy(saved_oauth)
                    operation.oauth_version = oauth_version
                    await self._probe_and_save(operation)
            else:
                await self._probe_and_save(operation)
            operation.status = "ready"
        except asyncio.CancelledError:
            raise
        except Exception:
            operation.status = "failed"
        finally:
            if operation.flow:
                try:
                    await operation.flow.close()
                except Exception:
                    operation.status = "failed"

    async def _probe_and_save(self, operation: _Operation) -> None:
        auth = None
        if operation.config.auth.mode == "oauth":
            if not operation.config.url:
                raise ValueError("MCP OAuth requires an HTTP endpoint")
            operation.flow = McpOAuthFlow(operation.config.url, operation.oauth)
            auth = await operation.flow.start()
        remaining = max(0, operation.expires - time.monotonic())
        operation.tools = await asyncio.wait_for(self.connections.probe(operation.config, auth=auth), remaining)
        if operation.flow:
            operation.oauth = deepcopy(operation.flow.record)
        operation.oauth_changed = operation.oauth != operation.initial_oauth
        _check_catalog(operation)
        if time.monotonic() >= operation.expires:
            raise TimeoutError()
        if operation.refresh:
            self.connections.save(
                operation.config,
                operation.tools,
                oauth=operation.oauth,
                server_id=operation.server_id,
                expected_revision=operation.revision,
                preserve_oauth=operation.oauth_version is not None and not operation.oauth_changed,
                expected_oauth_version=operation.oauth_version if operation.oauth_changed else None,
            )

    def status(self, operation_id: str) -> dict:
        self._expire()
        operation = self._operations.get(operation_id)
        if not operation:
            raise ValueError("Unknown operation")
        result: dict[str, Any] = {"id": operation_id, "status": operation.status}
        if operation.status == "testing" and operation.flow and operation.flow.authorization_url:
            result.update(status="sign_in", authorization_url=operation.flow.authorization_url)
        if operation.status == "ready":
            result["tools"] = [tool.model_dump(mode="json") for tool in operation.tools]
        if operation.status == "failed":
            result["error"] = "The server could not be verified."
        return result

    async def cancel(self, operation_id: str) -> None:
        self._expire()
        operation = self._operations.pop(operation_id, None)
        if not operation:
            raise ValueError("Unknown operation")
        if operation.expiry_handle:
            operation.expiry_handle.cancel()
        if operation.task:
            operation.task.cancel()
            await asyncio.gather(operation.task, return_exceptions=True)

    def save(self, operation_id: str, server_id: str | None) -> object:
        self._expire()
        operation = self._operations.get(operation_id)
        if operation is None or operation.refresh or operation.server_id != server_id:
            raise ValueError("Invalid test receipt")
        self._operations.pop(operation_id)
        if operation.expiry_handle:
            operation.expiry_handle.cancel()
        if operation.status != "ready":
            if operation.task:
                operation.task.cancel()
            raise ValueError("Invalid test receipt")
        return self.connections.save(
            operation.config,
            operation.tools,
            oauth=operation.oauth,
            server_id=server_id,
            expected_revision=operation.revision,
            preserve_oauth=operation.inherited_oauth and not operation.oauth_changed,
            expected_oauth_version=operation.oauth_version if operation.inherited_oauth and operation.oauth_changed else None,
        )

    async def close(self) -> None:
        self._closed = True
        tasks = list(self._tasks)
        for item in self._operations.values():
            if item.expiry_handle:
                item.expiry_handle.cancel()
        self._operations.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


router = APIRouter(prefix="/desktop/mcp/servers")


def _operations(request: Request) -> McpOperations:
    return request.app.state.mcp_operations


@router.get("")
async def list_servers(request: Request):
    return _operations(request).connections.list()


@router.post("/test")
async def test_server(request: Request):
    try:
        body = await request.json()
        config = McpConnectionConfig.model_validate(body["config"])
        reauthorize = body.get("reauthorize", False)
        if not isinstance(reauthorize, bool):
            raise ValueError("Invalid reauthorization")
        return _operations(request).begin(config, body.get("server_id"), reauthorize=reauthorize)
    except Exception:
        raise HTTPException(422, "Unable to start the test.") from None


@router.get("/test/{operation_id}")
async def test_status(request: Request, operation_id: str):
    try:
        return _operations(request).status(operation_id)
    except ValueError:
        raise HTTPException(404, "Unknown test.") from None


@router.delete("/test/{operation_id}")
async def cancel_test(request: Request, operation_id: str):
    try:
        await _operations(request).cancel(operation_id)
    except ValueError:
        raise HTTPException(404, "Unknown test.") from None
    return None


@router.post("")
async def create_server(request: Request):
    try:
        body = await request.json()
        return _operations(request).save(body["test_id"], None)
    except Exception:
        raise HTTPException(422, "Unable to save the server.") from None


@router.put("/{server_id}")
async def update_server(request: Request, server_id: str):
    try:
        body = await request.json()
        return _operations(request).save(body["test_id"], server_id)
    except Exception:
        raise HTTPException(422, "Unable to save the server.") from None


@router.delete("/{server_id}")
async def delete_server(request: Request, server_id: str):
    try:
        _operations(request).connections.remove(server_id)
    except Exception:
        raise HTTPException(404, "Unknown server.") from None
    return None


@router.post("/{server_id}/refresh")
async def refresh_server(request: Request, server_id: str):
    try:
        return _operations(request).refresh(server_id)
    except Exception:
        raise HTTPException(422, "Unable to refresh the server.") from None
