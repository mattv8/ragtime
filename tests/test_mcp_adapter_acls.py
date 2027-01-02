import unittest
from typing import Any, cast
from unittest import mock

from ragtime.core.tool_access import AccessSubject
from ragtime.mcp.tools import McpRouteFilter, MCPToolAdapter, MCPToolDefinition
from ragtime.rag import rag

SUBJECT = AccessSubject.authenticated_user("user-1")


def _first_arg(async_mock: mock.AsyncMock) -> Any:
    """First positional argument of the mock's most recent await."""
    call = async_mock.await_args
    assert call is not None
    return call.args[0]


def _postgres(tool_id: str = "t1", name: str = "Orders", *, allow_write: bool = True) -> dict[str, Any]:
    return {
        "id": tool_id,
        "name": name,
        "tool_type": "postgres",
        "enabled": True,
        "allow_write": allow_write,
        "timeout_max_seconds": 30,
        "connection_config": {},
    }


def _ssh(tool_id: str = "ssh1", name: str = "Build Host") -> dict[str, Any]:
    return {
        "id": tool_id,
        "name": name,
        "tool_type": "ssh_shell",
        "enabled": True,
        "allow_write": True,
        "timeout_max_seconds": 60,
        "connection_config": {},
    }


def _solidworks(pdm_links: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "id": "sw1",
        "name": "Draw",
        "tool_type": "solidworks",
        "enabled": True,
        "allow_write": True,
        "timeout_max_seconds": 60,
        "connection_config": {"allow_scripts": True, "pdm_links": pdm_links or []},
    }


def _pdm(tool_id: str, name: str) -> dict[str, Any]:
    return {
        "id": tool_id,
        "name": name,
        "tool_type": "solidworks_pdm",
        "enabled": True,
        "allow_write": False,
        "timeout_max_seconds": 30,
        "connection_config": {},
    }


def _definition(config: dict[str, Any], output: str = "ok") -> MCPToolDefinition:
    return MCPToolDefinition(
        name=str(config.get("name")),
        description="",
        input_schema={"properties": {}},
        tool_config=config,
        execute_fn=mock.AsyncMock(return_value=output),
    )


class MCPToolAdapterAccessTests(unittest.IsolatedAsyncioTestCase):
    def _patch_access(
        self,
        *,
        configs: list[dict[str, Any]],
        levels: dict[str, str],
        documents: dict[str, dict[str, Any]] | None = None,
        allowed_documents: tuple[str, ...] = (),
    ) -> dict[str, mock.AsyncMock | mock.Mock]:
        def document_indexes(selected: list[str] | None = None) -> dict[str, dict[str, Any]]:
            if selected == []:
                return {}
            return dict(documents or {})

        patchers = {
            "resolve_tool_access": mock.patch(
                "ragtime.mcp.tools.resolve_tool_access",
                mock.AsyncMock(return_value=levels),
            ),
            "filter_index_names_by_access": mock.patch(
                "ragtime.mcp.tools.filter_index_names_by_access",
                mock.AsyncMock(side_effect=lambda **kwargs: [name for name in kwargs["index_names"] if name in allowed_documents]),
            ),
            "get_tool_configs": mock.patch("ragtime.mcp.tools.get_tool_configs", mock.AsyncMock(return_value=configs)),
            "get_enabled_tool_configs": mock.patch("ragtime.mcp.tools.get_enabled_tool_configs", mock.AsyncMock(return_value=configs)),
            "get_app_settings": mock.patch("ragtime.mcp.tools.get_app_settings", mock.AsyncMock(return_value={"aggregate_search": True})),
            "document_indexes": mock.patch.object(rag, "document_indexes", side_effect=document_indexes),
        }
        started: dict[str, mock.AsyncMock | mock.Mock] = {}
        for key, patcher in patchers.items():
            started[key] = patcher.start()
            self.addCleanup(patcher.stop)
        return started

    async def test_without_subject_returns_base_filter_and_no_levels(self) -> None:
        base = McpRouteFilter(tool_config_ids=["t1"])
        adapter = MCPToolAdapter(route_filter=base)

        effective, levels = await adapter.resolve_effective_route_filter()

        self.assertIs(effective, base)
        self.assertIsNone(levels)

    async def test_narrows_tools_and_documents_without_mutating_base(self) -> None:
        mocks = self._patch_access(
            configs=[_postgres("t1"), _postgres("t2", "Billing")],
            levels={"t1": "read", "t2": "deny"},
            documents={"docA": {}, "docB": {}},
            allowed_documents=("docA",),
        )
        base = McpRouteFilter(tool_config_ids=["t1", "t2"], selected_filesystem_indexes=["t1", "t2"])

        effective, levels = await MCPToolAdapter().resolve_effective_route_filter(base, subject=SUBJECT)

        self.assertEqual(levels, {"t1": "read", "t2": "deny"})
        resolve_call = mocks["resolve_tool_access"].await_args
        assert resolve_call is not None
        self.assertEqual(resolve_call.kwargs["surface"], "mcp")
        self.assertEqual(resolve_call.kwargs["tool_config_ids"], ["t1", "t2"])
        self.assertIsNot(effective, base)
        assert effective is not None
        self.assertEqual(effective.tool_config_ids, ["t1"])
        self.assertEqual(effective.selected_document_indexes, ["docA"])
        self.assertEqual(effective.selected_filesystem_indexes, ["t1"])
        self.assertIsNone(effective.selected_schema_indexes)
        self.assertTrue(effective.include_knowledge_search)
        self.assertTrue(effective.include_git_history)
        self.assertEqual(base.tool_config_ids, ["t1", "t2"])
        self.assertEqual(base.selected_filesystem_indexes, ["t1", "t2"])
        self.assertIsNone(base.selected_document_indexes)

    async def test_denies_knowledge_and_git_when_no_document_index_is_allowed(self) -> None:
        self._patch_access(configs=[_postgres()], levels={"t1": "read"}, documents={"docA": {}})

        effective, _ = await MCPToolAdapter().resolve_effective_route_filter(subject=SUBJECT)

        assert effective is not None
        self.assertEqual(effective.selected_document_indexes, [])
        self.assertFalse(effective.include_knowledge_search)
        self.assertFalse(effective.include_git_history)

    async def test_git_history_is_exposed_without_knowledge_search_when_repo_is_granted(self) -> None:
        self._patch_access(configs=[], levels={}, documents={"repo_a": {}}, allowed_documents=("repo_a",))
        route = McpRouteFilter(
            tool_config_ids=[],
            include_knowledge_search=False,
            include_git_history=True,
            selected_document_indexes=["repo_a"],
        )
        adapter = MCPToolAdapter(route_filter=route)
        git_tool = _definition({"id": "git", "name": "search_git_history"}, output="git")

        with (
            mock.patch.object(adapter, "_check_heartbeats", mock.AsyncMock(return_value={})),
            mock.patch.object(adapter, "_create_git_history_tools", mock.AsyncMock(return_value=[git_tool])),
        ):
            tools = await adapter.get_available_tools(route_filter=route, subject=SUBJECT)
            result = await adapter.execute_tool("search_git_history", {"action": "search_commits"}, route_filter=route, subject=SUBJECT)

        names = {tool.name for tool in tools}
        self.assertIn("search_git_history", names)
        self.assertNotIn("search_knowledge", names)
        self.assertEqual(result, "git")

    async def test_preserves_search_revocation_on_effective_copy(self) -> None:
        self._patch_access(configs=[_postgres()], levels={"t1": "read"})
        base = McpRouteFilter(tool_config_ids=["t1"])
        base.search_revoked = True

        effective, _ = await MCPToolAdapter().resolve_effective_route_filter(base, subject=SUBJECT)

        assert effective is not None
        self.assertTrue(effective.search_revoked)

    async def test_read_only_caller_cannot_write_through_write_capable_tool(self) -> None:
        self._patch_access(configs=[_postgres(allow_write=True)], levels={"t1": "read"})
        adapter = MCPToolAdapter()
        create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config))

        with mock.patch.object(adapter, "_create_tool_definition", create):
            result = await adapter.execute_tool("query_orders", {}, subject=SUBJECT)

        self.assertEqual(result, "ok")
        scoped = _first_arg(create)
        self.assertFalse(scoped["allow_write"])
        self.assertTrue(scoped["_caller_read_only"])

    async def test_read_write_caller_keeps_configured_write_without_escalation(self) -> None:
        for configured, expected in ((True, True), (False, False)):
            with self.subTest(configured=configured):
                self._patch_access(configs=[_postgres(allow_write=configured)], levels={"t1": "read_write"})
                adapter = MCPToolAdapter()
                create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config))

                with mock.patch.object(adapter, "_create_tool_definition", create):
                    await adapter.execute_tool("query_orders", {}, subject=SUBJECT)

                scoped = _first_arg(create)
                self.assertEqual(scoped["allow_write"], expected)
                self.assertFalse(scoped["_caller_read_only"])

    async def test_scoped_definitions_are_reused_and_kept_out_of_unscoped_cache(self) -> None:
        self._patch_access(configs=[_postgres(allow_write=True)], levels={"t1": "read"})
        adapter = MCPToolAdapter()
        create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config))

        with mock.patch.object(adapter, "_create_tool_definition", create):
            await adapter.execute_tool("query_orders", {}, subject=SUBJECT)
            await adapter.execute_tool("query_orders", {}, subject=SUBJECT)

        self.assertEqual(create.await_count, 1)
        self.assertEqual(adapter._tool_definitions, {})  # pyright: ignore[reportPrivateUsage]

    async def test_unscoped_cached_definition_is_not_used_for_subject(self) -> None:
        self._patch_access(configs=[_postgres(allow_write=True)], levels={"t1": "read"})
        adapter = MCPToolAdapter()
        unscoped = _definition(_postgres(allow_write=True), output="unscoped")
        adapter._tool_definitions["query_orders"] = unscoped  # pyright: ignore[reportPrivateUsage]
        create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config, output="scoped"))

        with mock.patch.object(adapter, "_create_tool_definition", create):
            result = await adapter.execute_tool("query_orders", {}, subject=SUBJECT)

        self.assertEqual(result, "scoped")
        cast(mock.AsyncMock, unscoped.execute_fn).assert_not_awaited()

    async def test_denied_tool_is_unavailable_to_subject(self) -> None:
        self._patch_access(configs=[_postgres()], levels={"t1": "deny"})
        adapter = MCPToolAdapter()
        create = mock.AsyncMock()

        with mock.patch.object(adapter, "_create_tool_definition", create):
            result = await adapter.execute_tool("query_orders", {}, subject=SUBJECT)

        self.assertEqual(result, "Error: Tool 'query_orders' is not available")
        create.assert_not_awaited()

    async def test_knowledge_search_is_unavailable_when_no_document_index_is_allowed(self) -> None:
        self._patch_access(configs=[_postgres()], levels={"t1": "read"}, documents={"docA": {}})

        result = await MCPToolAdapter().execute_tool("search_knowledge", {"query": "x"}, subject=SUBJECT)

        self.assertEqual(result, "Error: Tool 'search_knowledge' is not available")

    async def test_per_request_narrowed_route_overrides_broader_adapter_route(self) -> None:
        adapter = MCPToolAdapter(route_filter=McpRouteFilter(tool_config_ids=["t1"], include_knowledge_search=True))
        narrowed = McpRouteFilter(tool_config_ids=[], include_knowledge_search=False)
        create_knowledge = mock.AsyncMock(return_value=_definition({"id": "knowledge"}, output="wrong"))

        with (
            mock.patch("ragtime.mcp.tools.get_enabled_tool_configs", mock.AsyncMock(return_value=[])),
            mock.patch("ragtime.mcp.tools.get_app_settings", mock.AsyncMock(return_value={"aggregate_search": True})),
            mock.patch.object(adapter, "_create_knowledge_search_tool", create_knowledge),
        ):
            result = await adapter.execute_tool("search_knowledge", {"query": "x"}, route_filter=narrowed)

        self.assertEqual(result, "Error: Search tool is not available.")
        create_knowledge.assert_not_awaited()

    async def _captured_solidworks_config(self, levels: dict[str, str]) -> dict[str, Any]:
        pdm_links = [
            {"pdm_tool_id": "pdm1", "allow_write": True, "approved_folders": []},
            {"pdm_tool_id": "pdm2", "allow_write": True, "approved_folders": []},
        ]
        configs = [_solidworks(pdm_links), _pdm("pdm1", "Vault One"), _pdm("pdm2", "Vault Two")]
        self._patch_access(configs=configs, levels=levels)
        adapter = MCPToolAdapter()
        adapter.http_call_limit_enabled = False
        create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config))

        with mock.patch.object(adapter, "_create_tool_definition", create):
            await adapter.execute_tool(adapter._build_tool_name(configs[0]), {}, subject=SUBJECT)  # pyright: ignore[reportPrivateUsage]

        return _first_arg(create)

    async def test_solidworks_read_caller_loses_scripts_and_pdm_writes(self) -> None:
        scoped = await self._captured_solidworks_config({"sw1": "read", "pdm1": "read_write", "pdm2": "deny"})

        self.assertFalse(scoped["connection_config"]["allow_scripts"])
        self.assertEqual(
            scoped["connection_config"]["pdm_links"],
            [{"pdm_tool_id": "pdm1", "allow_write": False, "approved_folders": []}],
        )
        self.assertEqual(scoped["_authorized_pdm_tool_ids"], frozenset({"pdm1"}))
        self.assertEqual(scoped["_writable_pdm_tool_ids"], frozenset())

    async def test_solidworks_read_write_caller_keeps_scripts_and_linked_pdm_write(self) -> None:
        scoped = await self._captured_solidworks_config({"sw1": "read_write", "pdm1": "read_write", "pdm2": "deny"})

        self.assertTrue(scoped["connection_config"]["allow_scripts"])
        self.assertEqual(scoped["_writable_pdm_tool_ids"], frozenset({"pdm1"}))

    async def test_invalidate_cache_drops_scoped_definitions(self) -> None:
        self._patch_access(configs=[_postgres()], levels={"t1": "read"})
        adapter = MCPToolAdapter()
        create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config))

        with mock.patch.object(adapter, "_create_tool_definition", create):
            await adapter.execute_tool("query_orders", {}, subject=SUBJECT)
        self.assertTrue(adapter._scoped_tool_definitions)  # pyright: ignore[reportPrivateUsage]

        adapter.invalidate_cache()

        self.assertEqual(adapter._scoped_tool_definitions, {})  # pyright: ignore[reportPrivateUsage]

    async def test_is_solidworks_tool_resolves_name_from_configs(self) -> None:
        configs = [_solidworks(), _postgres()]
        adapter = MCPToolAdapter()

        with mock.patch("ragtime.mcp.tools.get_enabled_tool_configs", mock.AsyncMock(return_value=configs)):
            self.assertTrue(await adapter.is_solidworks_tool(adapter._build_tool_name(configs[0])))  # pyright: ignore[reportPrivateUsage]
            self.assertFalse(await adapter.is_solidworks_tool("query_orders"))

    async def test_ssh_transfer_clamps_write_to_caller_level(self) -> None:
        for level, expected in (("read", False), ("read_write", True)):
            with self.subTest(level=level):
                ssh = _ssh()
                self._patch_access(configs=[ssh], levels={"ssh1": level})
                build = mock.Mock(return_value=mock.AsyncMock(return_value="ok"))

                with (
                    mock.patch("ragtime.mcp.tools.build_ssh_transfer_tool", build),
                    mock.patch("ragtime.mcp.tools.describe_transfer_endpoints", return_value="Build Host"),
                ):
                    definition = await MCPToolAdapter().get_ssh_transfer_definition(None, configs=[ssh], subject=SUBJECT)

                self.assertIsNotNone(definition)
                self.assertEqual(build.call_args.args[0][0]["allow_write"], expected)

    async def test_ssh_transfer_hidden_from_denied_subject(self) -> None:
        ssh = _ssh()
        self._patch_access(configs=[ssh], levels={"ssh1": "deny"})

        with mock.patch("ragtime.mcp.tools.describe_transfer_endpoints", return_value="Build Host"):
            definition = await MCPToolAdapter().get_ssh_transfer_definition(None, configs=[ssh], subject=SUBJECT)

        self.assertIsNone(definition)

    async def test_route_excluded_filesystem_tool_resolves_to_none_without_building(self) -> None:
        docs = {
            "id": "docs",
            "name": "Docs",
            "tool_type": "filesystem_indexer",
            "enabled": True,
            "allow_write": False,
            "timeout_max_seconds": 30,
            "connection_config": {},
        }
        self._patch_access(configs=[docs], levels={"docs": "read_write"})
        route = McpRouteFilter(tool_config_ids=["docs"], selected_filesystem_indexes=[])
        create = mock.AsyncMock()

        with mock.patch.object(MCPToolAdapter, "_create_tool_definition", create):
            definition = await MCPToolAdapter().resolve_tool_definition_for_call("search_docs", route_filter=route, subject=SUBJECT)

        self.assertIsNone(definition)
        create.assert_not_awaited()

    async def test_selected_filesystem_tool_resolves_once_for_validation_and_execution(self) -> None:
        docs = {
            "id": "docs",
            "name": "Docs",
            "tool_type": "filesystem_indexer",
            "enabled": True,
            "allow_write": False,
            "timeout_max_seconds": 30,
            "connection_config": {},
        }
        self._patch_access(configs=[docs], levels={"docs": "read_write"})
        route = McpRouteFilter(tool_config_ids=["docs"])
        create = mock.AsyncMock(side_effect=lambda config, **_: _definition(config))

        with mock.patch.object(MCPToolAdapter, "_create_tool_definition", create):
            definition = await MCPToolAdapter().resolve_tool_definition_for_call("search_docs", route_filter=route, subject=SUBJECT)

        self.assertIsNotNone(definition)
        self.assertEqual(1, create.await_count)

    async def test_excluded_filesystem_alias_falls_through_to_allowed_document_search(self) -> None:
        docs_fs = {
            "id": "fs-1",
            "name": "docs",
            "tool_type": "filesystem_indexer",
            "enabled": True,
            "allow_write": False,
            "timeout_max_seconds": 30,
            "connection_config": {},
        }
        self._patch_access(configs=[docs_fs], levels={"fs-1": "read"}, documents={"docs": {}}, allowed_documents=("docs",))
        route = McpRouteFilter(tool_config_ids=["fs-1"], selected_filesystem_indexes=[])
        document_search = _definition({"id": "index-docs", "name": "search_docs"}, output="document")
        adapter = MCPToolAdapter()
        create_fs = mock.AsyncMock(return_value=_definition(docs_fs, output="filesystem"))

        with (
            mock.patch("ragtime.mcp.tools.get_app_settings", mock.AsyncMock(return_value={"aggregate_search": False})),
            mock.patch.object(adapter, "_create_per_index_search_tools", mock.AsyncMock(return_value=[document_search])),
            mock.patch.object(adapter, "_create_tool_definition", create_fs),
        ):
            definition = await adapter.resolve_tool_definition_for_call("search_docs", route_filter=route, subject=SUBJECT)
            result = await adapter.execute_tool("search_docs", {"query": "x"}, route_filter=route, subject=SUBJECT)

        self.assertIs(definition, document_search)
        self.assertEqual(result, "document")
        create_fs.assert_not_awaited()

    async def test_skill_sources_carry_skills_without_building_executors(self) -> None:
        skill = {"id": "s1", "name": "rules", "description": "Rules", "content": "Body", "mode": "on_demand", "sort_order": 0}
        orders = {**_postgres("t1"), "skills": [skill]}
        self._patch_access(configs=[orders], levels={"t1": "read"})
        adapter = MCPToolAdapter()
        build = mock.AsyncMock()

        with (
            mock.patch.object(adapter, "_check_heartbeats", mock.AsyncMock(return_value={})),
            mock.patch.object(adapter, "_create_tool_definition", build),
        ):
            sources = await adapter.get_available_skill_sources(subject=SUBJECT)

        self.assertEqual([[skill]], [source.tool_config["skills"] for source in sources])
        build.assert_not_awaited()
