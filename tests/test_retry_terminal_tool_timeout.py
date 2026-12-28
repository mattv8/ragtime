from __future__ import annotations

import asyncio
import json
import unittest
from unittest import mock

from starlette.types import Message

from ragtime.indexer import routes


class _HangingRetryTool:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()

    async def ainvoke(self, tool_input: dict[str, object]) -> str:
        self.started.set()
        try:
            await asyncio.Event().wait()
            return "unreachable"
        finally:
            self.stopped.set()


class _SuccessfulRetryTool:
    async def ainvoke(self, tool_input: dict[str, object]) -> str:
        return f"ok: {tool_input['query']} ({tool_input.get('timeout')})"


class RetryTerminalToolTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_tool_stops_at_tool_deadline(self) -> None:
        tool = _HangingRetryTool()
        result = await routes._invoke_retry_terminal_tool(tool, {"timeout": 0}, 1)
        self.assertIn("timed out after 1 second", result.output or "")
        self.assertTrue(tool.started.is_set())
        self.assertTrue(tool.stopped.is_set())

    async def test_replay_preserves_shorter_timeout_and_cannot_bypass_maximum(self) -> None:
        for timeout, maximum, expected in [(None, 300, 300), (0, 300, 300), (0, 0, 0), (30, 300, 30), (500, 300, 300)]:
            with self.subTest(timeout=timeout, maximum=maximum):
                arguments: dict[str, object] = {"query": "select 1"}
                if timeout is not None:
                    arguments["timeout"] = timeout
                result = await routes._invoke_retry_terminal_tool(_SuccessfulRetryTool(), arguments, maximum)
                self.assertEqual(result.output, f"ok: select 1 ({expected})")

    async def test_unlimited_replay_keeps_json_alive_and_stops_on_disconnect(self) -> None:
        tool = _HangingRetryTool()
        with mock.patch.object(routes, "_REPLAY_KEEPALIVE_SECONDS", 0.01):
            response = routes._terminal_replay_response(tool, {}, 0)
            messages: list[Message] = []

            async def send(message: Message) -> None:
                messages.append(message)

            async def disconnect() -> dict:
                await tool.started.wait()
                while len(messages) < 2:
                    await asyncio.sleep(0.005)
                return {"type": "http.disconnect"}

            await asyncio.wait_for(response({"type": "http"}, disconnect, send), timeout=1)
            self.assertTrue(messages[1]["body"].isspace())
            self.assertTrue(tool.stopped.is_set())

    async def test_replay_stream_is_still_one_json_response(self) -> None:
        response = routes._terminal_replay_response(_SuccessfulRetryTool(), {"query": "select 1"}, 300)
        chunks: list[bytes] = []

        async def send(message: Message) -> None:
            chunks.append(message.get("body", b""))

        await response({"type": "http"}, asyncio.Queue().get, send)
        self.assertEqual(response.media_type, "application/json")
        self.assertEqual(json.loads(b"".join(chunks)), {"success": True, "output": "ok: select 1 (300)", "error": None})


if __name__ == "__main__":
    unittest.main()
