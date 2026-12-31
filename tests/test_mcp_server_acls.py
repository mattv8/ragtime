"""Per-caller MCP ACLs on the shared default Server (W2-B4).

Every caller hits the same Server instance. Each test binds one principal with
mcp_request_context and drives the real list/call/resource handlers.
"""

import asyncio
import contextlib
import contextvars
import copy
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

from mcp.server import Server
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ListResourcesRequest,
    ListToolsRequest,
    ReadResourceRequest,
    ReadResourceRequestParams,
    TextContent,
)
from pydantic import AnyUrl

import ragtime.mcp.server as mcp_server
from ragtime.core.tool_access import AccessSubject
from ragtime.mcp.tools import McpRouteFilter, MCPToolAdapter, MCPToolDefinition
from ragtime.rag import rag
from ragtime.skills.contract import SKILL_OWNER_TOOL, build_skill_uri

SKILL = {"id": "skill-1", "name": "rules", "description": "Rules", "content": "Rules body", "mode": "on_demand", "sort_order": 0}
DOCUMENTS = ["docA", "docB"]
CONFIGS: list[dict[str, Any]] = [
    {
        "id": "orders",
        "name": "Orders",
        "tool_type": "postgres",
        "enabled": True,
        "allow_write": True,
        "timeout_max_seconds": 30,
        "connection_config": {},
        "skills": [SKILL],
    },
    {
        "id": "draw",
        "name": "Draw",
        "tool_type": "solidworks",
        "enabled": True,
        "allow_write": True,
        "timeout_max_seconds": 60,
        "connection_config": {"allow_scripts": True, "pdm_links": []},
        "skills": [],
    },
    {
        "id": "billing",
        "name": "Billing",
        "tool_type": "postgres",
        "enabled": True,
        "allow_write": True,
        "timeout_max_seconds": 30,
        "connection_config": {},
        "skills": [SKILL],
    },
]
# Group deny on "user-c" overrides the user's own grant; "shared_credential" is the no-user default.
LEVELS: dict[str, dict[str, str]] = {
    "user-a": {"orders": "read_write", "draw": "read_write", "billing": "read_write"},
    "user-b": {"orders": "read", "draw": "read", "billing": "deny"},
    "user-c": {"orders": "deny", "draw": "read_write", "billing": "deny"},
    "shared_credential": {"orders": "read", "draw": "deny", "billing": "deny"},
}
DOCUMENT_GRANTS: dict[str, list[str]] = {
    "user-a": DOCUMENTS,
    "user-b": ["docA"],
    "user-c": [],
    "shared_credential": [],
}
PROPOSAL_ARGUMENTS = {"tool": "Billing", "name": "rules", "description": "Use it", "content": "Body", "reason": "Needed"}


def _subject_key(subject: AccessSubject) -> str:
    return subject.user_id if subject.kind == "user" and subject.user_id else subject.kind


def _resolve_levels(*, subject: AccessSubject, surface: str, tool_config_ids: list[str]) -> dict[str, str]:
    grants = LEVELS[_subject_key(subject)]
    return {tool_id: grants.get(tool_id, "deny") for tool_id in tool_config_ids}


def _filter_documents(*, subject: AccessSubject, surface: str, index_names: list[str]) -> list[str]:
    granted = DOCUMENT_GRANTS[_subject_key(subject)]
    return [name for name in index_names if name in granted]


def _document_indexes(selected: list[str] | None = None) -> dict[str, dict[str, Any]]:
    names = DOCUMENTS if selected is None else [name for name in DOCUMENTS if name in selected]
    return {name: {} for name in names}


def _in_context(fn: Any, *args: Any) -> Any:
    return contextvars.Context().run(fn, *args)


class MCPServerAclTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = MCPToolAdapter()
        self.server = Server("acl-test")
        self.executed: list[tuple[str, bool, dict[str, Any]]] = []
        self.settings: dict[str, Any] = {"aggregate_search": True}
        self.names = {config["id"]: self.adapter._build_tool_name(config) for config in CONFIGS}
        self.resolve = self._patch("ragtime.mcp.tools.resolve_tool_access", mock.AsyncMock(side_effect=_resolve_levels))
        self._patch("ragtime.mcp.tools.filter_index_names_by_access", mock.AsyncMock(side_effect=_filter_documents))
        self._patch("ragtime.mcp.tools.get_tool_configs", mock.AsyncMock(side_effect=lambda *_a, **_k: copy.deepcopy(CONFIGS)))
        self._patch("ragtime.mcp.tools.get_enabled_tool_configs", mock.AsyncMock(side_effect=lambda *_a, **_k: copy.deepcopy(CONFIGS)))
        self._patch("ragtime.mcp.tools.get_app_settings", mock.AsyncMock(side_effect=lambda *_a, **_k: dict(self.settings)))
        self._patch_object(rag, "document_indexes", mock.Mock(side_effect=_document_indexes))
        self._patch_object(self.adapter, "_check_heartbeats", mock.AsyncMock(return_value={}))
        self._patch_object(self.adapter, "_create_tool_definition", mock.AsyncMock(side_effect=self._create_definition))
        self._patch_object(self.adapter, "_create_knowledge_search_tool", mock.AsyncMock(side_effect=self._knowledge_definition))
        self._patch_object(self.adapter, "_create_per_index_search_tools", mock.AsyncMock(side_effect=self._per_index_definitions))
        self._patch_object(self.adapter, "_create_git_history_tools", mock.AsyncMock(return_value=[]))
        self._patch_object(self.adapter, "_create_schema_search_tool_definition", mock.AsyncMock(return_value=None))
        self.propose = self._patch("ragtime.mcp.server.propose_skill", mock.AsyncMock(return_value={"proposed": True}))
        self._patch("ragtime.mcp.server.authorize_external_content", mock.AsyncMock(return_value=None))
        self._patch("ragtime.mcp.server.external_protection_context", lambda *_a, **_k: contextlib.nullcontext())
        mcp_server._register_handlers(self.server, self.adapter, None, development_tools=False, route_id="default", route_skills_loader=None)

    def _patch(self, target: str, replacement: Any) -> Any:
        patcher = mock.patch(target, replacement)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _patch_object(self, owner: Any, attribute: str, replacement: Any) -> Any:
        patcher = mock.patch.object(owner, attribute, replacement)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _create_definition(self, config: dict[str, Any], *, route_filter: Any = None) -> MCPToolDefinition:
        tool_id = str(config["id"])

        async def execute(**_kwargs: Any) -> str:
            self.executed.append((tool_id, bool(config.get("allow_write")), dict(config.get("connection_config") or {})))
            return f"{tool_id}:allow_write={config.get('allow_write')}"

        properties: dict[str, Any] = {"sql": {"type": "string"}}
        if config["tool_type"] == "solidworks":
            properties["timeout"] = {"type": "integer", "minimum": 0, "maximum": 60, "default": 60}
        return MCPToolDefinition(
            name=self.adapter._build_tool_name(config),
            description=f"{config['name']} tool",
            input_schema={"type": "object", "properties": properties},
            tool_config=config,
            execute_fn=execute,
        )

    @staticmethod
    def _knowledge_definition(**_kwargs: Any) -> MCPToolDefinition:
        return MCPToolDefinition(
            name="search_knowledge",
            description="Search documents",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            tool_config={},
            execute_fn=mock.AsyncMock(return_value="knowledge"),
        )

    def _per_index_definitions(self, route_filter: Any = None, **_kwargs: Any) -> list[MCPToolDefinition]:
        selected = route_filter.documents() if route_filter is not None else None
        names = DOCUMENTS if selected is None else selected
        return [
            MCPToolDefinition(
                name=f"search_{name}",
                description=f"Search {name}",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
                tool_config={},
                execute_fn=mock.AsyncMock(return_value=name),
            )
            for name in names
        ]

    @staticmethod
    def _principal(user_id: str) -> SimpleNamespace:
        return SimpleNamespace(user_id=user_id, is_admin=False, general_tools_allowed=True)

    async def _list(self, principal: Any) -> list[Any]:
        with mcp_server.mcp_request_context(principal, "default"):
            result = await self.server.request_handlers[ListToolsRequest](ListToolsRequest())
        return list(result.root.tools)  # type: ignore[union-attr]

    async def _call(self, principal: Any, name: str, arguments: dict[str, Any]) -> CallToolResult:
        request = CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))
        with mcp_server.mcp_request_context(principal, "default"):
            result = await self.server.request_handlers[CallToolRequest](request)
        return result.root  # type: ignore[return-value]

    async def _list_resources(self, principal: Any) -> list[str]:
        with mcp_server.mcp_request_context(principal, "default"):
            result = await self.server.request_handlers[ListResourcesRequest](ListResourcesRequest())
        return [str(resource.uri) for resource in result.root.resources]  # type: ignore[union-attr]

    @staticmethod
    def _text(result: CallToolResult) -> str:
        return "\n".join(block.text for block in result.content if isinstance(block, TextContent))

    def _skill_uri(self, tool_id: str) -> str:
        return build_skill_uri(SKILL_OWNER_TOOL, tool_id, "rules")

    async def test_list_hides_tools_skills_and_indexes_denied_to_each_caller(self) -> None:
        tools_a = {tool.name for tool in await self._list(self._principal("user-a"))}
        tools_b = {tool.name for tool in await self._list(self._principal("user-b"))}
        tools_c = {tool.name for tool in await self._list(self._principal("user-c"))}

        self.assertTrue({self.names["orders"], self.names["draw"], self.names["billing"], "search_knowledge", "read_skill"} <= tools_a)
        self.assertTrue({self.names["orders"], self.names["draw"], "search_knowledge", "read_skill"} <= tools_b)
        self.assertNotIn(self.names["billing"], tools_b)
        self.assertEqual({self.names["draw"]}, tools_c & set(self.names.values()))
        self.assertNotIn("search_knowledge", tools_c)
        self.assertNotIn("read_skill", tools_c)

    async def test_per_index_search_names_follow_each_callers_document_grants(self) -> None:
        self.settings["aggregate_search"] = False

        names_a = {tool.name for tool in await self._list(self._principal("user-a"))}
        names_b = {tool.name for tool in await self._list(self._principal("user-b"))}

        self.assertTrue({"search_docA", "search_docB"} <= names_a)
        self.assertIn("search_docA", names_b)
        self.assertNotIn("search_docB", names_b)

    async def test_list_marks_solidworks_read_only_for_read_callers(self) -> None:
        tools_a = {tool.name: tool for tool in await self._list(self._principal("user-a"))}
        tools_b = {tool.name: tool for tool in await self._list(self._principal("user-b"))}

        draw = self.names["draw"]
        self.assertFalse(tools_a[draw].annotations.readOnlyHint)
        self.assertTrue(tools_b[draw].annotations.readOnlyHint)
        self.assertFalse(tools_b[draw].annotations.destructiveHint)

    async def test_call_rejects_denied_tools_and_index_searches(self) -> None:
        denied = await self._call(self._principal("user-b"), self.names["billing"], {"sql": "DELETE FROM orders"})
        self.assertIn("not available", self._text(denied))
        denied_search = await self._call(self._principal("user-b"), "search_docB", {"query": "x"})
        self.assertIn("not available", self._text(denied_search))

        self.assertNotIn("billing", [tool_id for tool_id, _, _ in self.executed])

    async def test_call_rejects_denied_skill_reads_and_resources(self) -> None:
        billing_uri = self._skill_uri("billing")
        orders_uri = self._skill_uri("orders")

        denied = await self._call(self._principal("user-b"), "read_skill", {"uri": billing_uri})
        self.assertTrue(denied.isError)
        self.assertNotIn("Rules body", self._text(denied))

        allowed = await self._call(self._principal("user-b"), "read_skill", {"uri": orders_uri})
        self.assertIn("Rules body", self._text(allowed))

        self.assertEqual([orders_uri], await self._list_resources(self._principal("user-b")))
        self.assertEqual([], await self._list_resources(self._principal("user-c")))
        with mcp_server.mcp_request_context(self._principal("user-b"), "default"), self.assertRaises(ValueError):
            await self.server.request_handlers[ReadResourceRequest](ReadResourceRequest(params=ReadResourceRequestParams(uri=AnyUrl(billing_uri))))

    async def test_propose_skill_catalog_excludes_denied_tools(self) -> None:
        await self._call(self._principal("user-b"), "propose_skill", PROPOSAL_ARGUMENTS)

        self.propose.assert_awaited_once()
        catalog = self.propose.await_args.args[0]
        self.assertNotIn("billing", catalog.tools)
        self.assertIn("orders", catalog.tools)

    async def test_interleaved_callers_do_not_poison_shared_tool_state(self) -> None:
        # User C lists first; the SDK's shared _tool_cache then lacks "orders".
        _, result_a, result_b = await asyncio.gather(
            self._list(self._principal("user-c")),
            self._call(self._principal("user-a"), self.names["orders"], {"sql": "UPDATE orders SET x = 1"}),
            self._call(self._principal("user-b"), self.names["orders"], {"sql": "UPDATE orders SET x = 1"}),
        )

        self.assertFalse(result_a.isError)
        self.assertIn("orders:allow_write=True", self._text(result_a))
        self.assertIn("orders:allow_write=False", self._text(result_b))

    async def test_single_tool_call_lists_no_catalog_and_resolves_access_once(self) -> None:
        catalog = self._patch_object(self.adapter, "get_available_tools", mock.AsyncMock(return_value=[]))

        result = await self._call(self._principal("user-a"), self.names["orders"], {"sql": "UPDATE orders SET x = 1"})

        self.assertIn("orders:allow_write=True", self._text(result))
        catalog.assert_not_awaited()
        self.assertEqual(self.resolve.await_count, 1)

    async def test_route_excluded_filesystem_tool_reports_unavailable_not_its_schema(self) -> None:
        docs = {
            "id": "docs",
            "name": "Docs",
            "tool_type": "filesystem_indexer",
            "enabled": True,
            "allow_write": False,
            "timeout_max_seconds": 30,
            "connection_config": {},
            "skills": [],
        }
        configs = [*copy.deepcopy(CONFIGS), docs]
        self._patch("ragtime.mcp.tools.get_enabled_tool_configs", mock.AsyncMock(return_value=configs))
        self._patch("ragtime.mcp.tools.get_tool_configs", mock.AsyncMock(return_value=configs))
        self.resolve.side_effect = lambda *, subject, surface, tool_config_ids: {tool_id: "read_write" for tool_id in tool_config_ids}
        server = Server("acl-filesystem")
        route = McpRouteFilter(tool_config_ids=["docs"], selected_filesystem_indexes=[])
        mcp_server._register_handlers(server, self.adapter, route, development_tools=False, route_id="default", route_skills_loader=None)
        request = CallToolRequest(params=CallToolRequestParams(name="search_docs", arguments={"query": 5}))

        with mcp_server.mcp_request_context(self._principal("user-a"), "default"):
            response = await server.request_handlers[CallToolRequest](request)

        assert isinstance(response.root, CallToolResult)
        text = self._text(response.root)
        self.assertIn("is not available", text)
        self.assertNotIn("validation", text.lower())
        self.assertEqual([], self.executed)

    async def test_synthetic_ssh_transfer_definition_is_built_once_per_request(self) -> None:
        shell = {
            "id": "build",
            "name": "Build Host",
            "tool_type": "ssh_shell",
            "enabled": True,
            "allow_write": True,
            "timeout_max_seconds": 60,
            "connection_config": {"host": "host", "user": "user", "working_directory": "/srv"},
            "skills": [],
        }
        configs = [*copy.deepcopy(CONFIGS), shell]
        self._patch("ragtime.mcp.tools.get_enabled_tool_configs", mock.AsyncMock(return_value=configs))
        self._patch("ragtime.mcp.tools.get_tool_configs", mock.AsyncMock(return_value=configs))
        self.resolve.side_effect = lambda *, subject, surface, tool_config_ids: {tool_id: "read_write" for tool_id in tool_config_ids}
        lookup = self._patch_object(self.adapter, "get_ssh_transfer_definition", mock.AsyncMock(side_effect=self.adapter.get_ssh_transfer_definition))
        transfer = self._patch_object(self.adapter, "execute_ssh_transfer", mock.AsyncMock(return_value="transferred"))
        request = CallToolRequest(
            params=CallToolRequestParams(
                name="ssh_transfer",
                arguments={"source": "inline", "destination": "ssh://build/x", "content": "x", "workspace_id": "w1"},
            )
        )

        with mcp_server.mcp_request_context(self._principal("user-a"), "default"):
            response = await self.server.request_handlers[CallToolRequest](request)

        assert isinstance(response.root, CallToolResult)
        self.assertEqual("transferred", self._text(response.root))
        self.assertEqual(1, transfer.await_count)
        self.assertEqual(1, lookup.await_count)

    async def test_search_git_history_scans_repositories_once_per_call(self) -> None:
        git_tool = MCPToolDefinition(
            name="search_git_history",
            description="",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            tool_config={},
            execute_fn=mock.AsyncMock(return_value="git"),
        )
        scan = self._patch_object(self.adapter, "_create_git_history_tools", mock.AsyncMock(return_value=[git_tool]))

        result = await self._call(self._principal("user-a"), "search_git_history", {"query": "x"})

        self.assertEqual("git", self._text(result))
        self.assertEqual(1, scan.await_count)

    async def test_read_skill_reads_the_catalog_once_and_builds_no_executors(self) -> None:
        sources = self._patch_object(self.adapter, "get_available_skill_sources", mock.AsyncMock(side_effect=self.adapter.get_available_skill_sources))
        build = cast(mock.AsyncMock, self.adapter._create_tool_definition)  # pyright: ignore[reportPrivateUsage]
        knowledge = cast(mock.AsyncMock, self.adapter._create_knowledge_search_tool)  # pyright: ignore[reportPrivateUsage]

        result = await self._call(self._principal("user-a"), "read_skill", {"uri": self._skill_uri("orders")})

        self.assertIn("Rules body", self._text(result))
        self.assertEqual(1, sources.await_count)
        build.assert_not_awaited()
        knowledge.assert_not_awaited()

    async def test_read_callers_execute_with_read_only_tool_config(self) -> None:
        orders = await self._call(self._principal("user-b"), self.names["orders"], {"sql": "UPDATE orders SET x = 1"})
        draw = await self._call(self._principal("user-b"), self.names["draw"], {"sql": "x"})
        self.assertIn("orders:allow_write=False", self._text(orders))
        self.assertIn("draw:allow_write=False", self._text(draw), msg=self._text(draw))

        by_tool = {tool_id: (allow_write, connection) for tool_id, allow_write, connection in self.executed}
        self.assertEqual(False, by_tool["orders"][0])
        self.assertEqual(False, by_tool["draw"][0])
        self.assertIs(False, by_tool["draw"][1].get("allow_scripts"))

    async def test_invalid_arguments_are_rejected_before_execution(self) -> None:
        result = await self._call(self._principal("user-a"), self.names["orders"], {"sql": 5})

        self.assertTrue(result.isError)
        self.assertIn("Input validation error", self._text(result))
        self.assertEqual([], self.executed)

    async def test_shared_credential_on_default_route_uses_default_mcp_access(self) -> None:
        tools = {tool.name for tool in await self._list(None)}
        result = await self._call(None, self.names["orders"], {"sql": "UPDATE orders SET x = 1"})

        self.assertEqual({self.names["orders"], "read_skill"}, tools)
        self.assertIn("orders:allow_write=False", self._text(result))
        self.assertEqual(AccessSubject.shared_credential(), self.resolve.await_args.kwargs["subject"])

    async def test_unbound_in_process_calls_keep_unscoped_listing(self) -> None:
        result = await self.server.request_handlers[ListToolsRequest](ListToolsRequest())

        names = {tool.name for tool in result.root.tools}  # type: ignore[union-attr]
        self.assertTrue(set(self.names.values()) <= names)
        self.resolve.assert_not_awaited()

    async def test_request_subject_is_derived_from_the_bound_principal(self) -> None:
        def derive(principal: Any) -> Any:
            with mcp_server.mcp_request_context(principal, "default"):
                return mcp_server._request_mcp_acl_subject(principal)

        self.assertIsNone(_in_context(mcp_server._request_mcp_acl_subject, self._principal("user-a")))
        self.assertEqual(AccessSubject.service_baseline(), derive(SimpleNamespace(user_id="x", acl_subject=AccessSubject.service_baseline())))
        self.assertEqual(AccessSubject.authenticated_user("user-a", False), derive(self._principal(" user-a ")))
        self.assertEqual(AccessSubject.shared_credential(), derive(None))
        self.assertEqual(AccessSubject.shared_credential(), derive(SimpleNamespace(user_id="")))

    async def test_session_callbacks_restore_the_request_subject(self) -> None:
        class _Session:
            pass

        session = _Session()
        fake_server = mock.Mock()
        fake_server.request_context.session = session
        principal = self._principal("user-a")

        def bind_from_request_then_callback() -> Any:
            with mcp_server.mcp_request_context(principal, "default"):
                mcp_server._bind_session_request_context(fake_server)
            mcp_server._bind_session_request_context(fake_server)
            return mcp_server._request_mcp_acl_subject(mcp_server.get_request_development_principal())

        self.assertEqual(AccessSubject.authenticated_user("user-a", False), _in_context(bind_from_request_then_callback))

    async def test_stdio_run_binds_the_shared_credential(self) -> None:
        bound: list[Any] = []

        async def run(*_args: object) -> None:
            bound.append(mcp_server._request_mcp_acl_subject(mcp_server.get_request_development_principal()))

        default_server = mock.Mock()
        default_server.run = mock.AsyncMock(side_effect=run)

        @contextlib.asynccontextmanager
        async def stdio():
            yield mock.sentinel.read, mock.sentinel.write

        with (
            mock.patch("ragtime.mcp.server.connect_db", new=mock.AsyncMock()),
            mock.patch("ragtime.mcp.server.disconnect_db", new=mock.AsyncMock()),
            mock.patch("ragtime.mcp.server.rag.initialize", new=mock.AsyncMock()),
            mock.patch("ragtime.mcp.server.get_mcp_server", new=mock.AsyncMock(return_value=default_server)),
            mock.patch("mcp.server.stdio.stdio_server", stdio),
        ):
            await mcp_server.run_mcp_server("stdio")

        self.assertEqual([AccessSubject.shared_credential()], bound)
