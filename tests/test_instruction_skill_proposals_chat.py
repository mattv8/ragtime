"""Request-scoped chat proposal tool."""

import json
import types
import unittest
from typing import cast
from unittest import mock

from prisma.models import User

from ragtime.content_protection.hosted import wrap_tools
from ragtime.indexer.models import Conversation
from ragtime.indexer.routes import _build_current_user_prompt_context, _shared_conversation_request_actor
from ragtime.skills.chat_tool import build_propose_skill_tool
from ragtime.skills.proposals import ProposalCatalog, SkillProposalError, SkillProposer
from tests.content_protection_support import use_disabled_content_protection
from tests.test_instruction_skills_chat import tool_config
from tests.test_tool_skill_shared import make_noop_tool, make_rag_components, make_sql_bundle_tools


class ProposalToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_result_and_error(self):
        config = tool_config()
        catalog = ProposalCatalog(tools={"demo sql": config}, skills={})
        proposer = SkillProposer("user-1", "chat")
        tool = build_propose_skill_tool(catalog, proposer)
        assert tool is not None
        arguments = {"tool": "Demo SQL", "name": "new", "description": "d", "content": "c", "reason": "r"}
        with mock.patch("ragtime.skills.chat_tool.propose_skill", new=mock.AsyncMock(return_value={"status": "pending_review"})) as service:
            self.assertEqual(json.loads(await tool.ainvoke(arguments)), {"status": "pending_review"})
            service.assert_awaited_once_with(catalog, proposer, arguments)
        with mock.patch("ragtime.skills.chat_tool.propose_skill", new=mock.AsyncMock(side_effect=SkillProposalError("no", "Not available"))):
            self.assertEqual(json.loads(await tool.ainvoke(arguments)), {"error": {"code": "no", "message": "Not available"}})
        self.assertIsNone(build_propose_skill_tool(ProposalCatalog(tools={}, skills={}), proposer))

    async def test_validation_is_sanitized_after_wrapping(self):
        tool = build_propose_skill_tool(ProposalCatalog(tools={"demo": tool_config()}, skills={}), SkillProposer("user-1", "chat"))
        rag = make_rag_components(tool_skills_enabled=False)
        wrapped = wrap_tools([tool], rag._clone_structured_tool)[0]
        with mock.patch("ragtime.skills.chat_tool.propose_skill", new=mock.AsyncMock()) as service:
            result = await wrapped.ainvoke({"content": "secret text"})
        self.assertEqual(
            json.loads(result),
            {"error": {"code": "invalid_arguments", "message": "Invalid propose_skill arguments. Check the required fields and length limits."}},
        )
        service.assert_not_awaited()

    async def test_protection_denial_stops_service(self):
        tool = build_propose_skill_tool(ProposalCatalog(tools={"demo": tool_config()}, skills={}), SkillProposer("user-1", "chat"))
        rag = make_rag_components(tool_skills_enabled=False)
        wrapped = wrap_tools([tool], rag._clone_structured_tool)[0]
        with (
            mock.patch("ragtime.skills.chat_tool.propose_skill", new=mock.AsyncMock()) as proposal,
            mock.patch("ragtime.content_protection.hosted._tool_context", new=mock.AsyncMock(return_value=(None, None))),
            mock.patch("ragtime.content_protection.hosted._service") as service,
        ):
            service.return_value.authorize_content = mock.AsyncMock(side_effect=RuntimeError("denied"))
            with self.assertRaisesRegex(RuntimeError, "denied"):
                await wrapped.ainvoke({"tool": "demo", "name": "new", "description": "d", "content": "c", "reason": "r"})
            proposal.assert_not_awaited()


class ProposalRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        use_disabled_content_protection(self)
        patcher = mock.patch(
            "ragtime.rag.components.resolve_tool_access",
            new=mock.AsyncMock(side_effect=lambda **kwargs: dict.fromkeys(kwargs["tool_config_ids"], "read")),
        )
        self.resolve_tool_access = patcher.start()
        self.addCleanup(patcher.stop)
        self.rag = make_rag_components(tool_skills_enabled=False)
        self.rag._tool_configs = [tool_config()]

    async def context(self, user_id=None, blocked=None, tools=None, current_user_context=None, workspace_context=None):
        with mock.patch.object(self.rag, "_create_ssh_transfer_tool", new=mock.AsyncMock(return_value=None)):
            return await self.rag._build_request_runtime_context(
                is_ui=False,
                executor=None,
                blocked_tool_names=blocked,
                workspace_context=workspace_context,
                add_chat_visualization_prompt=False,
                runtime_tool_source_override=tools if tools is not None else make_sql_bundle_tools(),
                user_id=user_id,
                current_user_context=current_user_context,
            )

    async def test_binding_and_catalog(self):
        with mock.patch("ragtime.skills.chat_tool.propose_skill", new=mock.AsyncMock(return_value={"status": "ok"})) as service:
            context = await self.context("user-1", current_user_context={"user_id": "user-1", "authenticated_actor": True})
            tools = {tool.name: tool for tool in context["runtime_tools"]}
            self.assertIn("read_skill", tools)
            self.assertIn("propose_skill", tools)
            await tools["propose_skill"].ainvoke({"tool": "Demo SQL", "name": "new", "description": "d", "content": "c", "reason": "r"})
            assert service.await_args is not None
            catalog, proposer, _ = service.await_args.args
            self.assertEqual(proposer, SkillProposer("user-1", "chat"))
            self.assertIs(catalog.tools["demo sql"], self.rag._tool_configs[0])
            for name in self.rag._derive_config_tool_names(self.rag._tool_configs[0]):
                self.assertIn(name.casefold(), catalog.tools)
            self.assertIn("skill://tools/tool-1/details/SKILL.md", catalog.skills)
            self.assertEqual(catalog.skills["skill://tools/tool-1/details/SKILL.md"][0], self.rag._tool_configs[0])

    async def test_anonymous_and_blocked(self):
        actor = await _shared_conversation_request_actor(cast(Conversation, types.SimpleNamespace(user_id="owner")), types.SimpleNamespace(), None)
        anonymous_context = _build_current_user_prompt_context(actor)
        self.assertIsNot(anonymous_context.get("authenticated_actor"), True)
        for context in (
            await self.context(),
            await self.context("user-1", blocked={"propose_skill"}, current_user_context={"user_id": "user-1", "authenticated_actor": True}),
            await self.context("owner", current_user_context=anonymous_context),
            await self.context("user-1", current_user_context={"user_id": "user-1"}),
            await self.context("user-1", workspace_context={"user_id": "user-1"}),
            await self.context("user-1", current_user_context={"authenticated_actor": True}),
        ):
            self.assertNotIn("propose_skill", [tool.name for tool in context["runtime_tools"]])
            self.assertIn("read_skill", [tool.name for tool in context["runtime_tools"]])

    async def test_collision(self):
        with self.assertLogs("ragtime.rag.components", level="WARNING"):
            context = await self.context(
                "user-1",
                tools=make_sql_bundle_tools() + [make_noop_tool("propose_skill")],
                current_user_context={"user_id": "user-1", "authenticated_actor": True},
            )
        self.assertEqual(sum(tool.name == "propose_skill" for tool in context["runtime_tools"]), 1)

    async def test_authenticated_shared_actor_context(self):
        user = cast(User, types.SimpleNamespace(id="user-1", username="alice", displayName="Alice", role="user"))
        actor = await _shared_conversation_request_actor(cast(Conversation, types.SimpleNamespace(user_id="owner")), types.SimpleNamespace(), user)
        current_context = _build_current_user_prompt_context(actor)
        self.assertIs(current_context["authenticated_actor"], True)
        context = await self.context(current_user_context=current_context)
        self.assertIn("propose_skill", [tool.name for tool in context["runtime_tools"]])

    async def test_access_resolution_failure_hides_skill_tools(self):
        self.resolve_tool_access.side_effect = RuntimeError("access unavailable")
        context = await self.context("user-1", current_user_context={"user_id": "user-1", "authenticated_actor": True})
        names = {tool.name for tool in context["runtime_tools"]}
        self.assertNotIn("read_skill", names)
        self.assertNotIn("propose_skill", names)
