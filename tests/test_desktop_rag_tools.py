"""Desktop request-scoped tool access."""

import asyncio
import unittest
from unittest import mock

from langchain_core.tools import StructuredTool

from tests.content_protection_support import use_disabled_content_protection
from tests.test_instruction_skills_chat import tool_config
from tests.test_tool_skill_shared import make_noop_tool, make_rag_components


class DesktopRagToolsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        use_disabled_content_protection(self)
        self.rag = make_rag_components(tool_skills_enabled=False)
        self.config = {**tool_config(), "allow_write": True}
        self.rag._tool_configs = [self.config, {"id": "other", "name": "Other", "tool_type": "postgres"}]
        self.rag._runtime_tools = [
            make_noop_tool(name)
            for name in (
                "query_demo_sql",
                "query_other",
                "ssh_transfer",
                "create_chart",
            )
        ]
        self.rag._runtime_tools_ui = list(self.rag._runtime_tools)
        self.desktop = mock.Mock()
        self.desktop.for_chat = mock.AsyncMock(return_value=[])
        self.desktop.selected_tool_configs_for_chat = mock.AsyncMock(return_value=(["tool-1"], frozenset()))
        self.desktop.can_dispatch.return_value = True
        self.rag.desktop_tools = self.desktop

    async def context(self):
        with (
            mock.patch("ragtime.rag.components.desktop_launch", return_value=object()),
            mock.patch.object(self.rag, "_create_ssh_transfer_tool", new=mock.AsyncMock(return_value=None)),
        ):
            return await self.rag._build_request_runtime_context(
                is_ui=True,
                executor=None,
                blocked_tool_names=None,
                workspace_context=None,
                add_chat_visualization_prompt=False,
                conversation_id="chat",
                current_user_context={"user_id": "user", "username": "user", "display_name": "User", "authenticated_actor": True, "desktop_grant": "stamp"},
            )

    async def test_selection_read_only_and_skills(self):
        async def read_only():
            return "read-only"

        async def rebuild(cfg):
            self.assertFalse(cfg["allow_write"])
            return [StructuredTool.from_function(coroutine=read_only, name="query_demo_sql", description="Read")]

        with mock.patch.object(self.rag, "build_tools_from_runtime_config", side_effect=rebuild):
            context = await self.context()
        names = {tool.name for tool in context["runtime_tools"]}
        self.assertIn("query_demo_sql", names)
        selected = next(tool for tool in context["runtime_tools"] if tool.name == "query_demo_sql")
        self.assertEqual(await selected.ainvoke({}), "read-only")
        self.assertIn("read_skill", names)
        self.assertFalse(names & {"query_other", "ssh_transfer", "propose_skill", "create_chart"})
        loader = next(tool for tool in context["runtime_tools"] if tool.name == "read_skill")
        self.assertIn("Instructions", await loader.ainvoke({"uri": "skill://tools/tool-1/details/SKILL.md"}))
        prompt = self.rag._build_request_system_prompt(
            is_ui=False,
            mode="chat",
            allowed_tool_config_ids=["tool-1"],
            runtime_tools=context["runtime_tools"],
        )
        self.assertIn("Instructions", prompt)
        self.assertIn("`details`", prompt)

    async def test_writable_selection_does_not_rebuild(self):
        async def writable():
            return "write-enabled"

        self.rag._runtime_tools[0] = StructuredTool.from_function(coroutine=writable, name="query_demo_sql", description="Write")
        self.desktop.selected_tool_configs_for_chat.return_value = (["tool-1"], frozenset({"tool-1"}))
        with mock.patch.object(self.rag, "build_tools_from_runtime_config", new=mock.AsyncMock()) as rebuild:
            context = await self.context()
        rebuild.assert_not_awaited()
        selected = next(tool for tool in context["runtime_tools"] if tool.name == "query_demo_sql")
        self.assertEqual(await selected.ainvoke({}), "write-enabled")

    async def test_revocation_before_and_during_call(self):
        async def secret():
            self.desktop.can_dispatch.return_value = False
            return "secret"

        tool = StructuredTool.from_function(coroutine=secret, name="query_demo_sql", description="Test")
        wrapped = self.rag._wrap_desktop_tool_with_revocation(tool, conversation_id="chat", stamp="stamp")
        self.desktop.can_dispatch.return_value = False
        self.assertEqual(await wrapped.ainvoke({}), "Access was revoked.")
        self.desktop.can_dispatch.return_value = True
        self.assertEqual(await wrapped.ainvoke({}), "Access was revoked.")

    async def test_postgres_uses_psycopg_on_desktop(self):
        cfg = {"name": "Demo", "connection_config": {"host": "localhost", "port": 5432, "user": "u", "password": "p", "database": "d"}}
        with (
            mock.patch("ragtime.rag.components.desktop_launch", return_value=object()),
            mock.patch("ragtime.core.postgres_probe.execute_postgres_query_psycopg", new=mock.AsyncMock(return_value="result")) as query,
            mock.patch("ragtime.rag.components.asyncio.create_subprocess_exec", new=mock.AsyncMock()) as subprocess,
        ):
            tool = await self.rag._create_postgres_tool(cfg, "demo", "id")
            result = await tool.ainvoke({"query": "SELECT 1 LIMIT 1", "reason": "test"})
        self.assertEqual(result, "result")
        query.assert_awaited_once()
        subprocess.assert_not_awaited()

    async def test_postgres_tunnel_stops_on_query_cancellation(self):
        cfg = {"name": "Demo", "connection_config": {"host": "db", "port": 5432}}
        tunnel = mock.Mock()
        tunnel.start.return_value = 9876
        query = mock.AsyncMock(side_effect=asyncio.CancelledError)
        with (
            mock.patch("ragtime.rag.components.desktop_launch", return_value=object()),
            mock.patch("ragtime.rag.components.build_ssh_tunnel_config", return_value={"enabled": True}),
            mock.patch("ragtime.rag.components.ssh_tunnel_config_from_dict", return_value=object()),
            mock.patch("ragtime.rag.components.SSHTunnel", return_value=tunnel),
            mock.patch("ragtime.core.postgres_probe.execute_postgres_query_psycopg", query),
        ):
            tool = await self.rag._create_postgres_tool(cfg, "demo", "id")
            with self.assertRaises(asyncio.CancelledError):
                await tool.ainvoke({"query": "SELECT 1 LIMIT 1", "reason": "test"})
        tunnel.stop.assert_called_once()
