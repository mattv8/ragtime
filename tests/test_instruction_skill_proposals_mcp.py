import json
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

from mcp.server import Server
from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult, ListToolsRequest, ListToolsResult, TextContent

import ragtime.mcp.server as mcp_server
from ragtime.core.tool_access import AccessSubject
from ragtime.mcp.skills import RouteSkillSet, proposal_catalog
from ragtime.mcp.tools import McpRouteFilter, MCPToolAdapter, MCPToolDefinition
from ragtime.skills import proposal_repository
from ragtime.skills.contract import SKILL_CONTENT_MAX_LENGTH, SkillRecord, build_skill_uri
from ragtime.skills.proposals import SkillProposalError, SkillProposer


def first_text(result: CallToolResult) -> str:
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


class ProposalMcpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.skill: SkillRecord = {"id": "skill-1", "name": "guide", "description": "Guide", "content": "Text", "mode": "on_demand", "sort_order": 0}
        self.pdm = {"id": "pdm-1", "name": "PDM", "skills": [self.skill]}
        self.config = {"id": "tool-1", "name": "Example", "skills": [], "pdm_link": self.pdm}
        self.definition = MCPToolDefinition(
            name="query_example", description="Example", input_schema={"type": "object"}, tool_config=self.config, execute_fn=mock.AsyncMock()
        )
        self.adapter = MCPToolAdapter()
        self.available_tools = mock.AsyncMock(return_value=[self.definition])
        self.execute_tool = mock.AsyncMock(return_value={"configured": True})
        for name, replacement in (
            ("get_available_tools", self.available_tools),
            ("get_available_skill_sources", self.available_tools),
            ("resolve_canonical_tool_id", mock.AsyncMock(return_value=None)),
            ("is_tool_allowed_by_route_filter", mock.AsyncMock(return_value=True)),
            ("execute_tool", self.execute_tool),
        ):
            patcher = mock.patch.object(self.adapter, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.filter = McpRouteFilter(tool_config_ids=["tool-1"])
        self.server = Server("test")
        route_skill = self.skill.copy()
        route_skill["name"] = "route"
        self.route_skills = mock.AsyncMock(return_value=RouteSkillSet([route_skill], False))
        mcp_server._register_handlers(self.server, self.adapter, self.filter, route_id="route", route_skills_loader=self.route_skills)
        self.user = SimpleNamespace(user_id="user-1", general_tools_allowed=True)
        self.arguments: dict[str, Any] = {"tool": "Example", "name": "new", "description": "d", "content": "c", "reason": "r"}

    async def listed(self):
        result = await self.server.request_handlers[ListToolsRequest](ListToolsRequest())
        assert isinstance(result.root, ListToolsResult)
        return [tool.name for tool in result.root.tools]

    async def call(self):
        request = CallToolRequest(params=CallToolRequestParams(name="propose_skill", arguments=self.arguments))
        result = await self.server.request_handlers[CallToolRequest](request)
        assert isinstance(result.root, CallToolResult)
        return result.root

    async def test_user_listing_call_and_catalog(self):
        with (
            mcp_server.mcp_request_context(self.user, "custom"),
            mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()) as guard,
            mock.patch.object(mcp_server, "propose_skill", new=mock.AsyncMock(return_value={"status": "pending_review"})) as propose,
        ):
            self.assertIn("propose_skill", await self.listed())
            self.assertEqual(self.available_tools.await_count, 1)
            result = await self.call()
        self.assertEqual(json.loads(first_text(result)), {"status": "pending_review"})
        assert propose.await_args is not None
        catalog, proposer, arguments = propose.await_args.args
        self.assertEqual(proposer, SkillProposer("user-1", "mcp", "custom"))
        self.assertEqual(arguments, self.arguments)
        self.assertEqual(catalog.tools, {"query_example": self.config, "example": self.config})
        self.assertEqual(catalog.skills, {build_skill_uri("tool", "pdm-1", "guide"): (self.pdm, self.skill)})
        self.assertEqual(guard.await_count, 1)
        self.available_tools.assert_awaited_with(route_filter=self.filter, subject=AccessSubject.authenticated_user("user-1"))

    async def test_refused_identities_and_empty_catalog(self):
        cases = [
            (None, [self.definition]),
            (SimpleNamespace(general_tools_allowed=True), [self.definition]),
            (SimpleNamespace(user_id="user-1", general_tools_allowed=False), [self.definition]),
            (self.user, []),
        ]
        for principal, definitions in cases:
            with self.subTest(principal=principal, definitions=definitions):
                self.available_tools.return_value = definitions
                with (
                    mcp_server.mcp_request_context(principal),
                    mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()),
                    mock.patch.object(mcp_server, "propose_skill", new=mock.AsyncMock()) as propose,
                ):
                    self.assertNotIn("propose_skill", await self.listed())
                    result = await self.call()
                self.assertTrue(result.isError)
                self.assertEqual(json.loads(first_text(result))["error"]["code"], "tool_not_available")
                propose.assert_not_awaited()

    async def test_collision_preserves_configured_tool(self):
        self.definition.name = "propose_skill"
        with (
            mcp_server.mcp_request_context(self.user),
            mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()),
            mock.patch.object(mcp_server, "propose_skill", new=mock.AsyncMock()) as propose,
            mock.patch.object(self.adapter, "resolve_effective_route_filter", new=mock.AsyncMock(return_value=(self.filter, None))),
            mock.patch.object(self.adapter, "resolve_tool_definition_for_call", new=mock.AsyncMock(return_value=self.definition)),
        ):
            self.assertEqual((await self.listed()).count("propose_skill"), 1)
            await self.call()
        propose.assert_not_awaited()
        self.execute_tool.assert_awaited_once()

    async def test_service_error(self):
        with (
            mcp_server.mcp_request_context(self.user),
            mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()),
            mock.patch.object(mcp_server, "propose_skill", new=mock.AsyncMock(side_effect=SkillProposalError("daily_limit_reached", "Limit"))),
        ):
            result = await self.call()
        self.assertTrue(result.isError)
        self.assertEqual(json.loads(first_text(result))["error"]["code"], "daily_limit_reached")

    def test_catalog_skips_missing_ids(self):
        missing = MCPToolDefinition(name="missing", description="", input_schema={}, tool_config={"name": "Missing"}, execute_fn=mock.AsyncMock())
        self.assertEqual(proposal_catalog([missing]).tools, {})

    async def test_synthetic_transfer_is_not_a_proposal_target(self):
        transfer = await self.adapter.get_ssh_transfer_definition(configs=[{"id": "ssh-1", "name": "SSH", "tool_type": "ssh_shell", "enabled": True}])
        assert transfer is not None
        self.available_tools.return_value = [self.definition, transfer]
        with (
            mcp_server.mcp_request_context(self.user),
            mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()),
            mock.patch.object(mcp_server, "propose_skill", new=mock.AsyncMock(return_value={"status": "pending_review"})) as propose,
        ):
            self.assertIn("propose_skill", await self.listed())
            result = await self.call()
        self.assertFalse(result.isError)
        assert propose.await_args is not None
        catalog = propose.await_args.args[0]
        self.assertNotIn("ssh_transfer", catalog.tools)
        self.assertEqual(catalog.tools["example"], self.config)

    def test_catalog_accepts_config_without_display_name(self):
        definition = MCPToolDefinition(name="unnamed", description="", input_schema={}, tool_config={"id": "tool-2"}, execute_fn=mock.AsyncMock())
        self.assertEqual(proposal_catalog([definition]).tools, {"unnamed": definition.tool_config})

    async def test_invalid_arguments_and_refused_identity_do_not_insert_or_echo(self):
        secret = "sensitive-submitted-text"
        cases = [
            (self.user, dict(self.arguments, content=secret * (SKILL_CONTENT_MAX_LENGTH // len(secret) + 1)), True),
            (self.user, {key: secret for key in self.arguments if key != "reason"}, False),
            (self.user, dict(self.arguments, **{secret: "value"}), True),
            (None, dict(self.arguments, content=secret), False),
        ]
        with (
            mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()),
            mock.patch.object(proposal_repository, "insert_with_limits", new=mock.AsyncMock()) as insert,
        ):
            for principal, arguments, expect_code in cases:
                with self.subTest(principal=principal, expect_code=expect_code):
                    self.arguments = arguments
                    with mcp_server.mcp_request_context(principal):
                        result = await self.call()
                    self.assertTrue(result.isError)
                    text = first_text(result)
                    self.assertNotIn(secret, text)
                    if expect_code:
                        self.assertEqual(json.loads(text)["error"]["code"], "invalid_arguments")
                    insert.assert_not_awaited()

    async def test_wrong_type_does_not_insert(self):
        self.arguments["content"] = {"value": "sensitive-submitted-text"}
        with (
            mcp_server.mcp_request_context(self.user),
            mock.patch.object(mcp_server, "authorize_external_content", new=mock.AsyncMock()),
            mock.patch.object(proposal_repository, "insert_with_limits", new=mock.AsyncMock()) as insert,
        ):
            await self.call()
        insert.assert_not_awaited()
