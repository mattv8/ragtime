import asyncio
import copy
import json
import unittest
from contextlib import ExitStack, asynccontextmanager
from typing import Any
from unittest import mock

import httpx
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import ListToolsRequest, ListToolsResult, Tool
from starlette.applications import Starlette

from ragtime.mcp import routes
from ragtime.mcp import server as server_module
from ragtime.mcp.server import _register_handlers, mcp_tool_adapter, run_mcp_server
from ragtime.mcp.tools import McpRouteFilter, MCPToolAdapter, MCPToolDefinition
from ragtime.tools.ssh_transfer import SSHTransferInput


def _shell_schema(adapter: MCPToolAdapter, timeout_max_seconds: int) -> dict[str, Any]:
    schema = adapter._build_input_schema({"tool_type": "ssh_shell", "timeout_max_seconds": timeout_max_seconds})
    assert schema is not None
    return schema


async def _list_tools(server: Server) -> list[Tool]:
    result = await server.request_handlers[ListToolsRequest](ListToolsRequest())
    assert isinstance(result.root, ListToolsResult)
    return result.root.tools


class McpHttpTimeoutLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = MCPToolAdapter()
        self.executor = mock.AsyncMock(return_value="ok")
        self.definition = MCPToolDefinition(
            name="ssh_test",
            description="test",
            input_schema=_shell_schema(self.adapter, 300),
            tool_config={"timeout_max_seconds": 300},
            execute_fn=self.executor,
        )
        self.adapter._tool_definitions["ssh_test"] = self.definition
        self.proxy_timeout_patch = mock.patch("ragtime.mcp.tools.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=90))
        self.proxy_timeout_patch.start()
        self.addCleanup(self.proxy_timeout_patch.stop)

    async def test_http_caps_and_copies_arguments(self) -> None:
        for request, expected in [({}, 80), ({"timeout": 0}, 80), ({"timeout": 300}, 80), ({"timeout": 30}, 30)]:
            with self.subTest(request=request):
                original = request.copy()
                self.assertEqual(await self.adapter.execute_tool("ssh_test", request), "ok")
                self.executor.assert_awaited_with(timeout=expected)
                self.assertEqual(request, original)

    async def test_stdio_preserves_unlimited_and_omitted_behavior(self) -> None:
        self.adapter.http_call_limit_enabled = False
        with mock.patch("ragtime.mcp.tools.asyncio.wait_for", wraps=asyncio.wait_for) as wait_for:
            await self.adapter.execute_tool("ssh_test", {})
            self.executor.assert_awaited_with()
            self.assertEqual(wait_for.call_args.kwargs["timeout"], 310)
            wait_for.reset_mock()
            await self.adapter.execute_tool("ssh_test", {"timeout": 0})
            self.executor.assert_awaited_with(timeout=0)
            wait_for.assert_not_called()

    async def test_unlimited_configuration_with_stdio_does_not_wait_for(self) -> None:
        self.adapter.http_call_limit_enabled = False
        self.definition.tool_config["timeout_max_seconds"] = 0
        with mock.patch("ragtime.mcp.tools.asyncio.wait_for", wraps=asyncio.wait_for) as wait_for:
            await self.adapter.execute_tool("ssh_test", {"timeout": 0})
            wait_for.assert_not_called()

    async def test_listed_schema_is_capped_without_mutating_definitions(self) -> None:
        second = MCPToolDefinition(
            name="ssh_short",
            description="test",
            input_schema=_shell_schema(self.adapter, 45),
            tool_config={"timeout_max_seconds": 45},
            execute_fn=self.executor,
        )
        original = copy.deepcopy(self.definition.input_schema)
        server = Server("test")
        _register_handlers(server, self.adapter)
        with mock.patch.object(self.adapter, "get_available_tools", new=mock.AsyncMock(return_value=[self.definition, second])):
            tools = await _list_tools(server)
        for tool, expected in zip(tools, [80, 45], strict=True):
            timeout = tool.inputSchema["properties"]["timeout"]
            self.assertEqual(timeout["default"], expected)
            self.assertEqual(timeout["maximum"], expected)
            self.assertIn(str(expected), timeout["description"])
        self.assertEqual(self.definition.input_schema, original)

    async def test_hung_executor_reports_http_limit(self) -> None:
        async def hang(**_kwargs: object) -> str:
            await asyncio.Event().wait()
            return "unreachable"

        self.definition.execute_fn = hang
        with (
            mock.patch("ragtime.mcp.tools.get_http_proxy_safe_timeout_seconds", new=mock.AsyncMock(return_value=1)),
            mock.patch("ragtime.mcp.tools.MCP_TOOL_TIMEOUT_GRACE_SECONDS", 0),
        ):
            result = await self.adapter.execute_tool("ssh_test", {})
        self.assertIn("timed out after 1 second", result)
        self.assertIn("JSON-only", result)
        self.assertIn("text/event-stream", result)

    async def test_http_explains_inner_ssh_timeout_without_corrupting_terminal_json(self) -> None:
        failure = {"status": "command_failed", "error": "SSH command failed (exit -1)", "stderr": "[Command execution timed out after 80 seconds]"}
        self.executor.return_value = json.dumps(failure)
        result = json.loads(await self.adapter.execute_tool("ssh_test", {}))
        self.assertIn("JSON-only", result["error"])
        self.assertEqual(result["stderr"], failure["stderr"])
        self.executor.return_value = json.dumps({"status": "completed", "stdout": "timed out after 80 seconds"})
        self.assertEqual(await self.adapter.execute_tool("ssh_test", {}), self.executor.return_value)

    async def test_http_starts_cancellation_at_deadline_not_after_cleanup_grace(self) -> None:
        cancelled = asyncio.Event()

        async def hang(**_kwargs: object) -> str:
            try:
                await asyncio.sleep(1.4)
                return "finished too late"
            finally:
                cancelled.set()

        self.definition.execute_fn = hang
        result = await self.adapter.execute_tool("ssh_test", {"timeout": 1})
        self.assertTrue(cancelled.is_set())
        self.assertIn("timed out after 1 second", result)

    async def test_http_explains_nested_solidworks_timeout(self) -> None:
        error = {"code": "operation_timeout", "message": "operation timed out", "details": {"id": 2}}
        self.executor.return_value = json.dumps({"ok": False, "error": error})
        result = json.loads(await self.adapter.execute_tool("ssh_test", {}))
        self.assertIn("JSON-only", result["error"]["message"])
        self.assertEqual(result["error"]["details"], error["details"])

    async def test_listing_and_execution_respect_smaller_solidworks_cap(self) -> None:
        config = {"tool_type": "solidworks", "timeout_max_seconds": 35}
        schema = self.adapter._build_input_schema(config)
        assert schema is not None
        tool = MCPToolDefinition("solidworks_test", "test", schema, config, self.executor)
        server = Server("test")
        _register_handlers(server, self.adapter)
        with mock.patch.object(self.adapter, "get_available_tools", new=mock.AsyncMock(return_value=[tool])):
            listed = await _list_tools(server)
        self.assertEqual(listed[0].inputSchema["properties"]["timeout"]["maximum"], 35)
        await self.adapter._execute_tool_definition(tool, {"operation": "describe"})
        self.executor.assert_awaited_once_with(operation="describe", timeout=35)

    async def test_list_preserves_transfer_and_unlimited_and_timeout_free_schemas(self) -> None:
        transfer_schema = SSHTransferInput.model_json_schema()
        unlimited_schema = _shell_schema(self.adapter, 0)
        no_timeout_schema = {"type": "object", "properties": {"query": {"type": "string"}}}
        schemas: list[dict[str, Any]] = [transfer_schema, unlimited_schema, no_timeout_schema]
        originals = copy.deepcopy(schemas)
        definitions = [
            MCPToolDefinition(name=f"tool_{index}", description="test", input_schema=schema, tool_config={}, execute_fn=self.executor)
            for index, schema in enumerate(schemas)
        ]
        server = Server("test")
        _register_handlers(server, self.adapter)
        with mock.patch.object(self.adapter, "get_available_tools", new=mock.AsyncMock(return_value=definitions)):
            listed = await _list_tools(server)
        transfer_timeout = listed[0].inputSchema["properties"]["timeout"]
        self.assertEqual(transfer_timeout["minimum"], 1)
        self.assertEqual((transfer_timeout["default"], transfer_timeout["maximum"]), (80, 80))
        self.assertIn(originals[0]["properties"]["timeout"]["description"], transfer_timeout["description"])
        unlimited_timeout = listed[1].inputSchema["properties"]["timeout"]
        self.assertEqual((unlimited_timeout["default"], unlimited_timeout["maximum"]), (80, 80))
        self.assertIn("Command timeout in seconds (default and maximum: 80)", unlimited_timeout["description"])
        self.assertIn("Use 0 or omit to use the maximum.", unlimited_timeout["description"])
        self.assertEqual(listed[2].inputSchema, no_timeout_schema)
        self.assertEqual(schemas, originals)

    async def test_stdio_restores_http_limit_flag(self) -> None:
        original = mcp_tool_adapter.http_call_limit_enabled
        self.addCleanup(setattr, mcp_tool_adapter, "http_call_limit_enabled", original)
        mcp_tool_adapter.http_call_limit_enabled = True

        @asynccontextmanager
        async def stdio():
            yield mock.sentinel.read, mock.sentinel.write

        async def run(*_args: object) -> None:
            self.assertFalse(mcp_tool_adapter.http_call_limit_enabled)

        server = mock.Mock()
        server.run = mock.AsyncMock(side_effect=run)
        with (
            mock.patch("ragtime.mcp.server.connect_db", new=mock.AsyncMock()),
            mock.patch("ragtime.mcp.server.disconnect_db", new=mock.AsyncMock()),
            mock.patch("ragtime.mcp.server.rag.initialize", new=mock.AsyncMock()),
            mock.patch("ragtime.mcp.server.get_mcp_server", new=mock.AsyncMock(return_value=server)),
            mock.patch("mcp.server.stdio.stdio_server", stdio),
        ):
            await run_mcp_server("stdio")
        self.assertTrue(mcp_tool_adapter.http_call_limit_enabled)

    async def test_tool_without_timeout_is_unchanged(self) -> None:
        self.definition.input_schema = {"properties": {"query": {"type": "string"}}}
        await self.adapter.execute_tool("ssh_test", {"query": "hello"})
        self.executor.assert_awaited_with(query="hello")


JSON = "application/json"
STREAM = "application/json, text/event-stream"


class McpStreamableHttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        stack = self.enterContext(ExitStack())
        adapter = MCPToolAdapter()
        server = Server("test")
        _register_handlers(server, adapter)
        manager = StreamableHTTPSessionManager(app=server, json_response=True, stateless=True)
        self.manager = manager

        async def report_timeout(**kwargs: Any) -> str:
            return str(kwargs["timeout"])

        definitions = [
            MCPToolDefinition(name, name, _shell_schema(adapter, maximum), {"timeout_max_seconds": maximum}, report_timeout)
            for name, maximum in [("long", 300), ("short", 20), ("unlimited", 0)]
        ]
        self.definitions = {tool.name: tool for tool in definitions}
        self.adapter = adapter
        self.server = server
        adapter._tool_definitions.update(self.definitions)
        stack.enter_context(mock.patch.object(adapter, "get_available_tools", mock.AsyncMock(return_value=definitions)))
        stack.enter_context(mock.patch.object(adapter, "_get_configs_for_name_resolution", mock.AsyncMock(return_value=[])))
        # Seeded tools are not ToolConfig rows, so grant them without a database.
        stack.enter_context(
            mock.patch.object(MCPToolAdapter, "resolve_effective_route_filter", mock.AsyncMock(return_value=(McpRouteFilter(tool_config_ids=[]), None)))
        )
        stack.enter_context(mock.patch.object(MCPToolAdapter, "is_tool_allowed_by_route_filter", mock.AsyncMock(return_value=True)))
        stack.enter_context(mock.patch("ragtime.mcp.tools.get_http_proxy_safe_timeout_seconds", mock.AsyncMock(return_value=90)))
        stack.enter_context(mock.patch("ragtime.mcp.server.authorize_external_content", mock.AsyncMock()))
        stack.enter_context(mock.patch("ragtime.mcp.server.get_default_route_skills", mock.AsyncMock(return_value=[])))
        stack.enter_context(mock.patch.object(routes, "get_session_manager", mock.AsyncMock(return_value=manager)))
        stack.enter_context(mock.patch.object(routes, "_check_mcp_enabled", mock.AsyncMock(return_value=True)))
        self.auth = stack.enter_context(
            mock.patch.object(routes, "_get_default_route_auth_config", mock.AsyncMock(return_value=("password", "secret", None, None)))
        )
        stack.enter_context(mock.patch.object(routes, "_validate_route_password", mock.AsyncMock(return_value=True)))
        stack.enter_context(mock.patch.object(routes, "_resolve_default_development_principal", mock.AsyncMock(return_value=None)))
        stack.enter_context(mock.patch.object(routes, "_log_mcp", mock.AsyncMock()))
        stack.enter_context(mock.patch.object(routes, "get_custom_route_server_cached", mock.AsyncMock(return_value=(server, False, None, "none", None, None))))
        stack.enter_context(mock.patch.object(routes, "_validate_oauth2_or_password_fallback", mock.AsyncMock(return_value=(True, "oauth2", None))))
        stack.enter_context(mock.patch.object(routes, "_get_user_matching_filter", mock.AsyncMock(return_value="filter")))
        stack.enter_context(mock.patch.object(routes, "get_filtered_server", mock.AsyncMock(return_value=server)))
        app = Starlette(routes=routes.get_mcp_routes())
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))

    async def _request(self, accept: str, name: str = "", path: str = "/mcp", **arguments: int) -> httpx.Response:
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        if name:
            message.update(method="tools/call", params={"name": name, "arguments": {"command": "true", **arguments}})
        response = await self.client.post(path, json=message, headers={"Accept": accept})
        self.assertEqual(response.status_code, 200, response.text)
        return response

    async def _call(self, accept: str, name: str, path: str = "/mcp", **arguments: int) -> str:
        response = await self._request(accept, name, path, **arguments)
        if accept == STREAM:
            self.assertIn("text/event-stream", response.headers["content-type"])
            payload = json.loads(next(line[5:] for line in response.text.splitlines() if line.startswith("data:") and line[5:].strip()))
        else:
            payload = response.json()
        self.assertFalse(payload["result"].get("isError"), payload)
        return str(payload["result"]["content"][0]["text"])

    async def test_streamed_calls_use_tool_cap_on_default_filtered_and_custom_routes(self) -> None:
        async with self.manager.run():
            for path in ("/mcp", "/mcp/custom", "/mcp"):
                self.assertEqual(await self._call(STREAM, "long", path), "300")
                self.assertEqual(await self._call(JSON, "long", path), "80")
                if path.endswith("custom"):
                    self.auth.return_value = ("oauth2", None, None, None)

    async def test_streamed_calls_honor_shorter_requests_and_zero_means_tool_default(self) -> None:
        async with self.manager.run():
            self.assertEqual(await self._call(STREAM, "long", timeout=0), "300")
            self.assertEqual(await self._call(STREAM, "long", timeout=12), "12")
            self.assertEqual(await self._call(STREAM, "short", timeout=0), "20")
            self.assertEqual(await self._call(STREAM, "unlimited"), "0")
            self.assertEqual(await self._call(STREAM, "unlimited", timeout=16), "16")
            self.assertEqual(await self._call(JSON, "short", timeout=0), "20")
            self.assertEqual(await self._call(JSON, "unlimited"), "80")

    async def test_list_budget_follows_accept_but_does_not_poison_later_sdk_validation(self) -> None:
        async with self.manager.run():
            for accept, maximum in ((STREAM, 300), (JSON, 80)):
                response = await self._request(accept)
                timeouts = {item["name"]: item["inputSchema"]["properties"]["timeout"] for item in response.json()["result"]["tools"]}
                self.assertEqual(timeouts["long"]["maximum"], maximum)
                self.assertEqual(timeouts["long"]["default"], maximum)
                self.assertEqual(timeouts["short"]["maximum"], 20)
                self.assertIn("text/event-stream", timeouts["long"]["description"])
                self.assertEqual(timeouts["unlimited"].get("maximum"), None if accept == STREAM else 80)
            self.assertEqual(await self._call(STREAM, "long", timeout=250), "250")
            self.assertEqual(await self._call(JSON, "long", timeout=250), "80")

    async def test_sse_refusal_and_simultaneous_clients_do_not_share_budget(self) -> None:
        async with self.manager.run():
            results = await asyncio.gather(self._call(STREAM, "long"), self._call(f"{STREAM};q=0", "long"), self._call(JSON, "long"))
        self.assertEqual(results, ["300", "80", "80"])

    async def test_sdk_agrees_with_case_insensitive_and_repeated_accept_fields(self) -> None:
        async with self.manager.run():
            for accept in ([("Accept", JSON), ("Accept", "text/event-stream")], [("Accept", "Application/JSON, Text/Event-Stream")]):
                with self.subTest(accept=accept):
                    listed = await self.client.post("/mcp", headers=accept, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                    self.assertEqual(listed.json()["result"]["tools"][0]["inputSchema"]["properties"]["timeout"]["maximum"], 300)
                    call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "long", "arguments": {"command": "true"}}}
                    reply = await self.client.post("/mcp", headers=accept, json=call)
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertIn("text/event-stream", reply.headers["content-type"])
                    self.assertIn('"text":"300"', reply.text)

    async def test_raising_solidworks_cap_does_not_require_relisting(self) -> None:
        definition = self.definitions["long"]
        definition.tool_config = {"tool_type": "solidworks", "timeout_max_seconds": 35}
        schema = self.adapter._build_input_schema(definition.tool_config)
        assert schema is not None
        definition.input_schema = schema
        async with self.manager.run():
            listed = await self._request(STREAM)
            self.assertEqual(listed.json()["result"]["tools"][0]["inputSchema"]["properties"]["timeout"]["maximum"], 35)
            definition.tool_config["timeout_max_seconds"] = 90
            with mock.patch.dict(server_module._mcp_server_state, {"server": self.server}):
                server_module.notify_tools_changed()
            call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "long", "arguments": {"operation": "describe", "timeout": 60}}}
            reply = await self.client.post("/mcp", headers={"Accept": STREAM}, json=call)
            self.assertIn('"text":"60"', reply.text)


if __name__ == "__main__":
    unittest.main()
