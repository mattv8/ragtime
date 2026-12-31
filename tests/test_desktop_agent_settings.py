import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from ragtime import desktop_agent_settings as settings


class DesktopAgentSettingsTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.saved = SimpleNamespace(max_iterations=30, max_tool_output_chars=5000, scratchpad_window_size=6, tool_skills_enabled=False)
        self.enterContext(patch.object(settings.repository, "get_settings", return_value=self.saved))
        self.update = self.enterContext(patch.object(settings.repository, "update_settings", side_effect=self.persist))
        self.enterContext(patch.object(settings, "invalidate_settings_cache"))
        self.rag = SimpleNamespace(_app_settings={"other": "kept"}, agent_executor=object(), agent_executor_ui=object(), _request_prompt_cache={"old": 1})
        self.enterContext(patch.object(settings, "rag", self.rag))
        app = FastAPI()
        app.include_router(settings.router)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))

    async def persist(self, values):
        vars(self.saved).update(values)
        return self.saved

    async def test_save_publishes_settings_without_replacing_other_fields(self):
        data = {"max_iterations": 100, "max_tool_output_chars": 50000, "scratchpad_window_size": 30, "tool_skills_enabled": False}
        self.assertEqual((await self.client.put("/desktop/agent-settings", json=data)).json(), data)
        self.assertEqual((await self.client.get("/desktop/agent-settings")).json(), data)
        self.assertEqual(self.rag._app_settings, {"other": "kept", **data})
        self.assertIsNone(self.rag.agent_executor)
        self.assertEqual(self.rag._request_prompt_cache, {})

    async def test_rejects_out_of_range_values(self):
        data = {"max_iterations": 101, "max_tool_output_chars": 5000, "scratchpad_window_size": 6, "tool_skills_enabled": False}
        self.assertEqual((await self.client.put("/desktop/agent-settings", json=data)).status_code, 422)
        self.update.assert_not_awaited()

    async def test_get_clamps_legacy_values_but_put_rejects_them(self):
        data = {"max_iterations": 0, "max_tool_output_chars": 100000, "scratchpad_window_size": 100, "tool_skills_enabled": False}
        vars(self.saved).update(data)
        self.assertEqual(
            (await self.client.get("/desktop/agent-settings")).json(),
            {
                "max_iterations": 1,
                "max_tool_output_chars": 50000,
                "scratchpad_window_size": 30,
                "tool_skills_enabled": False,
            },
        )
        for key in ("max_iterations", "max_tool_output_chars", "scratchpad_window_size"):
            valid = {"max_iterations": 1, "max_tool_output_chars": 0, "scratchpad_window_size": 0, "tool_skills_enabled": False}
            self.assertEqual((await self.client.put("/desktop/agent-settings", json={**valid, key: data[key]})).status_code, 422)

    async def test_get_uses_defaults_for_invalid_integers(self):
        vars(self.saved).update(max_iterations=True, max_tool_output_chars=None, scratchpad_window_size="10", tool_skills_enabled=1)
        self.assertEqual(
            (await self.client.get("/desktop/agent-settings")).json(),
            {
                "max_iterations": 30,
                "max_tool_output_chars": 5000,
                "scratchpad_window_size": 6,
                "tool_skills_enabled": True,
            },
        )

    async def test_rejects_unknown_fields_and_preserves_runtime_on_store_failure(self):
        data = {"max_iterations": 1, "max_tool_output_chars": 0, "scratchpad_window_size": 0, "tool_skills_enabled": False}
        self.assertEqual((await self.client.put("/desktop/agent-settings", json={**data, "enabled_tools": ["all"]})).status_code, 422)
        self.update.side_effect = RuntimeError("synthetic failure")
        with self.assertRaises(RuntimeError):
            await self.client.put("/desktop/agent-settings", json=data)
        self.assertEqual(self.rag._app_settings, {"other": "kept"})
        self.assertEqual(self.rag._request_prompt_cache, {"old": 1})
