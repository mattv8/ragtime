from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ragtime.core.claude_code import (
    ClaudeCodeExecutableLookup,
    ClaudeCodeLoginSession,
    ClaudeCodeStatus,
    set_claude_code_executable_resolver,
)
from ragtime.desktop_claude_auth import (
    ClaudeCodeAuthResult,
    DesktopClaudeAuth,
    DesktopClaudeAuthError,
    router,
)
from ragtime.desktop_claude_executable import _SETUP_REQUIRED_MESSAGE, SETTINGS_FILE_NAME, profile_claude_config_dir

AUTH_URL = "https://claude.com/cai/oauth/authorize?state=abc"
RAW_SECRET = "sk-raw-SECRET-123"
GENERIC_ERROR = "Claude Code could not be verified. Try again, or choose the executable in Settings."


class _FakeProcess:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.kill_calls = 0

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = -9

    def terminate(self) -> None:
        self.returncode = -15

    async def wait(self) -> int | None:
        return self.returncode


@dataclass
class _FakeLoginSession(ClaudeCodeLoginSession):
    process: Any


def _session(expires_in: float = 600.0) -> _FakeLoginSession:
    return _FakeLoginSession(
        process=_FakeProcess(),
        authorization_url=AUTH_URL,
        state="abc",
        expires_at=time.monotonic() + expires_in,
    )


def _status(**overrides: object) -> ClaudeCodeStatus:
    values: dict[str, object] = {
        "installed": True,
        "command": "/approved/claude",
        "version": "2.1.290 (Claude Code)",
        "has_oauth_token": False,
        "has_cli_auth": True,
        "auth_method": "claude.ai",
        "subscription_type": "max",
        "available": True,
        "error": None,
    }
    values.update(overrides)
    return ClaudeCodeStatus(**values)  # type: ignore[arg-type]


def _no_spawn(*args: object, **kwargs: object) -> None:
    raise AssertionError(f"unexpected process spawn: {args}")


class _ServiceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name) / "profile"
        self.service = DesktopClaudeAuth(self.root)
        self.spawn_patches = [
            mock.patch("asyncio.create_subprocess_exec", side_effect=_no_spawn),
            mock.patch("subprocess.Popen", side_effect=_no_spawn),
        ]
        for patcher in self.spawn_patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in self.spawn_patches:
            patcher.stop()
        set_claude_code_executable_resolver(None)
        self._temp.cleanup()

    def run_async(self, coro):  # noqa: ANN001
        return asyncio.run(coro)


class DesktopClaudeAuthStatusTests(_ServiceTestCase):
    def test_status_without_selection_is_setup_required_and_never_spawns(self) -> None:
        status = self.run_async(self.service.status())

        self.assertFalse(status.installed)
        self.assertFalse(status.connected)
        self.assertIsNone(status.command)
        self.assertEqual(status.error, _SETUP_REQUIRED_MESSAGE)

    def test_status_reports_only_allowlisted_fields(self) -> None:
        with mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())):
            status = self.run_async(self.service.status())

        self.assertTrue(status.connected)
        self.assertTrue(status.installed)
        self.assertEqual(status.command, "/approved/claude")
        self.assertEqual(status.version, "2.1.290 (Claude Code)")
        self.assertEqual(status.auth_method, "claude.ai")
        self.assertEqual(status.subscription_type, "max")
        self.assertIsNone(status.error)

    def test_raw_cli_output_and_exception_text_never_reach_the_response(self) -> None:
        raw = _status(
            available=False,
            version=f"{RAW_SECRET} token dump\nsecond line",
            auth_method=f"claude.ai {RAW_SECRET}\n",
            subscription_type="max; rm -rf /",
            error=f"Traceback: {RAW_SECRET}",
        )
        with mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=raw)):
            status = self.run_async(self.service.status())

        payload = json.dumps(status.model_dump())
        self.assertNotIn(RAW_SECRET, payload)
        self.assertIsNone(status.version)
        self.assertIsNone(status.auth_method)
        self.assertIsNone(status.subscription_type)
        self.assertEqual(status.error, GENERIC_ERROR)
        self.assertFalse(status.connected)

    def test_known_safe_error_text_passes_through(self) -> None:
        safe = _status(available=False, error="claude --version timed out.")
        with mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=safe)):
            status = self.run_async(self.service.status())

        self.assertEqual(status.error, "claude --version timed out.")

    def test_command_path_is_dropped_when_not_installed(self) -> None:
        missing = _status(installed=False, command=None, available=False, error=_SETUP_REQUIRED_MESSAGE)
        with mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=missing)):
            status = self.run_async(self.service.status())

        self.assertIsNone(status.command)
        self.assertEqual(status.error, _SETUP_REQUIRED_MESSAGE)


class DesktopClaudeAuthStartTests(_ServiceTestCase):
    def test_start_without_selected_executable_does_not_start_login(self) -> None:
        start = mock.AsyncMock()
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", start):
            with self.assertRaises(DesktopClaudeAuthError) as raised:
                self.run_async(self.service.start())

        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.message, _SETUP_REQUIRED_MESSAGE)
        start.assert_not_awaited()

    def test_start_returns_request_id_and_keeps_session(self) -> None:
        session = _session()
        login = mock.Mock(authorization_url=AUTH_URL, state="abc", expires_in=600)
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", mock.AsyncMock(return_value=(login, session))):
            response = self.run_async(self.service.start())

        self.assertTrue(response.success)
        self.assertEqual(response.authorization_url, AUTH_URL)
        self.assertEqual(response.state, "abc")
        self.assertEqual(response.expires_in, 600)
        self.assertIn(response.request_id, self.service._sessions)

    def test_start_failure_text_from_cli_is_replaced(self) -> None:
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))
        failing = mock.AsyncMock(side_effect=RuntimeError(f"raw CLI output {RAW_SECRET}"))
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", failing):
            with self.assertRaises(DesktopClaudeAuthError) as raised:
                self.run_async(self.service.start())

        self.assertNotIn(RAW_SECRET, raised.exception.message)
        self.assertEqual(raised.exception.status_code, 409)

    def test_spawn_os_error_is_replaced(self) -> None:
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))
        failing = mock.AsyncMock(side_effect=OSError(f"exec format error {RAW_SECRET}"))
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", failing):
            with self.assertRaises(DesktopClaudeAuthError) as raised:
                self.run_async(self.service.start())

        self.assertNotIn(RAW_SECRET, raised.exception.message)

    def test_expired_sessions_are_stopped_before_new_start(self) -> None:
        stale = _session(expires_in=-1)
        self.service._sessions["stale"] = stale
        login = mock.Mock(authorization_url=AUTH_URL, state=None, expires_in=600)
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", mock.AsyncMock(return_value=(login, _session()))):
            self.run_async(self.service.start())

        self.assertNotIn("stale", self.service._sessions)
        self.assertEqual(stale.process.kill_calls, 1)

    def test_session_cap_stops_the_oldest_session(self) -> None:
        oldest = _session()
        self.service._sessions["oldest"] = oldest
        for index in range(3):
            self.service._sessions[f"s{index}"] = _session()
        login = mock.Mock(authorization_url=AUTH_URL, state=None, expires_in=600)
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", mock.AsyncMock(return_value=(login, _session()))):
            self.run_async(self.service.start())

        self.assertNotIn("oldest", self.service._sessions)
        self.assertEqual(oldest.process.kill_calls, 1)
        self.assertEqual(len(self.service._sessions), 4)


class DesktopClaudeAuthCompleteTests(_ServiceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.session = _session()
        self.service._sessions["req"] = self.session

    def test_complete_connects_and_consumes_session(self) -> None:
        complete = mock.AsyncMock(return_value="")
        with (
            mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete),
            mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
        ):
            result = self.run_async(self.service.complete("req", "code-value"))

        complete.assert_awaited_once_with(self.session, "code-value")
        self.assertTrue(result.success)
        self.assertEqual(result.status, "connected")
        self.assertNotIn("req", self.service._sessions)

    def test_unknown_request_is_expired(self) -> None:
        result = self.run_async(self.service.complete("missing", "code"))

        self.assertFalse(result.success)
        self.assertEqual(result.status, "expired")

    def test_invalid_code_keeps_session_pending(self) -> None:
        complete = mock.AsyncMock(side_effect=ValueError("Paste the Claude callback URL or authorization code."))
        with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete):
            result = self.run_async(self.service.complete("req", "bad"))

        self.assertEqual(result.status, "pending")
        self.assertIn("req", self.service._sessions)
        self.assertEqual(self.session.process.kill_calls, 0)

    def test_runtime_failure_text_is_replaced_and_session_stopped(self) -> None:
        complete = mock.AsyncMock(side_effect=RuntimeError(f"exit status 1 {RAW_SECRET}"))
        with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete):
            result = self.run_async(self.service.complete("req", "code"))

        self.assertEqual(result.status, "failed")
        self.assertNotIn(RAW_SECRET, result.message)
        self.assertEqual(self.session.process.kill_calls, 1)
        self.assertNotIn("req", self.service._sessions)

    def test_timeout_fails_and_stops_session(self) -> None:
        complete = mock.AsyncMock(side_effect=TimeoutError())
        with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete):
            result = self.run_async(self.service.complete("req", "code"))

        self.assertEqual(result.status, "failed")
        self.assertEqual(self.session.process.kill_calls, 1)

    def test_unverified_status_after_complete_fails_with_safe_error(self) -> None:
        complete = mock.AsyncMock(return_value="")
        unverified = _status(available=False, error=f"raw {RAW_SECRET}")
        with (
            mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete),
            mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=unverified)),
        ):
            result = self.run_async(self.service.complete("req", "code"))

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.message, GENERIC_ERROR)
        self.assertNotIn(RAW_SECRET, result.message)


class DesktopClaudeAuthCancelAndCloseTests(_ServiceTestCase):
    def test_cancel_stops_process_and_removes_session(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        result = self.run_async(self.service.cancel("req"))

        self.assertTrue(result.success)
        self.assertEqual(result.status, "failed")
        self.assertEqual(session.process.kill_calls, 1)
        self.assertNotIn("req", self.service._sessions)

    def test_cancel_unknown_request_is_neutral_and_claims_nothing(self) -> None:
        result = self.run_async(self.service.cancel("missing"))

        self.assertFalse(result.success)
        self.assertEqual(result.status, "expired")
        self.assertEqual(result.message, "Claude Code authorization already ended. Nothing was cancelled.")

    def test_close_stops_all_sessions_and_refuses_new_starts(self) -> None:
        first, second = _session(), _session()
        self.service._sessions["a"] = first
        self.service._sessions["b"] = second

        self.run_async(self.service.close())

        self.assertEqual(first.process.kill_calls, 1)
        self.assertEqual(second.process.kill_calls, 1)
        self.assertEqual(self.service._sessions, {})
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))
        start = mock.AsyncMock()
        with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", start):
            with self.assertRaises(DesktopClaudeAuthError) as raised:
                self.run_async(self.service.start())

        self.assertEqual(raised.exception.status_code, 409)
        start.assert_not_awaited()

    def test_complete_after_close_is_refused_before_taking_a_session(self) -> None:
        self.service._sessions["req"] = _session()
        self.run_async(self.service.close())

        with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", mock.AsyncMock()) as complete:
            result = self.run_async(self.service.complete("req", "code"))

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.message, "Claude Code sign-in is no longer available in this session. Reopen Settings to continue.")
        complete.assert_not_awaited()


class _BrokenStdin:
    """A stdin whose pipe is gone: writes or drains fail with an OS error."""

    def __init__(self, error: OSError, *, fail_on_drain: bool) -> None:
        self._error = error
        self._fail_on_drain = fail_on_drain

    def write(self, data: bytes) -> None:
        if not self._fail_on_drain:
            raise self._error

    async def drain(self) -> None:
        if self._fail_on_drain:
            raise self._error

    def close(self) -> None:
        pass


class DesktopClaudeAuthRaceTests(_ServiceTestCase):
    """Regressions for work that is in flight when cancel, close, or a change arrives."""

    def _selected(self) -> None:
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))

    def test_cancel_after_cli_saved_login_reports_connected_not_cancelled(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        async def scenario() -> tuple[ClaudeCodeAuthResult, ClaudeCodeAuthResult, bool]:
            finished = False

            async def complete_then_finish(_session: ClaudeCodeLoginSession, _code: str) -> str:
                nonlocal finished
                entered.set()
                while session.process.kill_calls == 0:
                    await asyncio.sleep(0)
                finished = True
                return ""

            entered = asyncio.Event()
            with (
                mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete_then_finish),
                mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
            ):
                completion = asyncio.ensure_future(self.service.complete("req", "code"))
                await entered.wait()
                cancelled = await self.service.cancel("req")
                return await completion, cancelled, finished

        completed, cancelled, finished = self.run_async(scenario())

        self.assertTrue(finished)
        self.assertEqual(session.process.kill_calls, 1)
        self.assertEqual(cancelled.status, "connected")
        self.assertTrue(cancelled.success)
        self.assertEqual(completed.status, "connected")
        self.assertNotIn("req", self.service._sessions)
        self.assertEqual(self.service._completing, {})

    def test_cancel_during_completion_stops_child_and_reports_cancelled(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        async def scenario() -> tuple[ClaudeCodeAuthResult, ClaudeCodeAuthResult]:
            entered = asyncio.Event()

            async def killed_mid_flight(_session: ClaudeCodeLoginSession, _code: str) -> str:
                entered.set()
                while session.process.kill_calls == 0:
                    await asyncio.sleep(0)
                raise RuntimeError(f"exit status -9 {RAW_SECRET}")

            with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", killed_mid_flight):
                completion = asyncio.ensure_future(self.service.complete("req", "code"))
                await entered.wait()
                cancelled = await self.service.cancel("req")
                return await completion, cancelled

        completed, cancelled = self.run_async(scenario())

        self.assertEqual(session.process.kill_calls, 1)
        self.assertEqual(cancelled.status, "failed")
        self.assertEqual(cancelled.message, "Claude Code authorization cancelled.")
        self.assertEqual(completed.status, "failed")
        self.assertNotIn(RAW_SECRET, completed.message)
        self.assertNotIn(RAW_SECRET, cancelled.message)

    def test_close_waits_for_completing_child_to_be_reaped(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        async def scenario() -> bool:
            entered = asyncio.Event()

            async def hangs_until_killed(_session: ClaudeCodeLoginSession, _code: str) -> str:
                entered.set()
                while session.process.kill_calls == 0:
                    await asyncio.sleep(0)
                await asyncio.sleep(0)
                raise RuntimeError("exit status -9")

            with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", hangs_until_killed):
                completion = asyncio.ensure_future(self.service.complete("req", "code"))
                await entered.wait()
                await self.service.close()
                # close() must not return before the completion task has settled.
                settled = completion.done()
                await completion
                return settled

        settled_at_close = self.run_async(scenario())

        self.assertTrue(settled_at_close)
        self.assertEqual(session.process.kill_calls, 1)
        self.assertEqual(self.service._completing, {})

    def test_close_waits_for_start_still_awaiting_url_then_kills_its_child(self) -> None:
        session = _session()
        login = mock.Mock(authorization_url=AUTH_URL, state=None, expires_in=600)
        self._selected()

        async def scenario() -> tuple[bool, bool]:
            entered = asyncio.Event()
            release = asyncio.Event()

            async def awaiting_url(*_args: object) -> tuple[object, ClaudeCodeLoginSession]:
                entered.set()
                await release.wait()
                return login, session

            with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", awaiting_url):
                start = asyncio.ensure_future(self.service.start())
                await entered.wait()
                closing = asyncio.ensure_future(self.service.close())
                for _ in range(5):
                    await asyncio.sleep(0)
                close_returned_early = closing.done()
                release.set()
                await closing
                start_rejected = False
                try:
                    await start
                except DesktopClaudeAuthError as exc:
                    start_rejected = exc.status_code == 409
                return close_returned_early, start_rejected

        close_returned_early, start_rejected = self.run_async(scenario())

        self.assertFalse(close_returned_early)
        self.assertTrue(start_rejected)
        self.assertEqual(session.process.kill_calls, 1)
        self.assertEqual(self.service._sessions, {})

    def test_change_executable_waits_for_pending_start_and_rejects_its_result(self) -> None:
        session = _session()
        login = mock.Mock(authorization_url=AUTH_URL, state=None, expires_in=600)
        executable = Path(self._temp.name) / "claude"
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
        self._selected()

        async def scenario() -> tuple[bool, bool, bool]:
            entered = asyncio.Event()
            release = asyncio.Event()

            async def awaiting_url(*_args: object) -> tuple[object, ClaudeCodeLoginSession]:
                entered.set()
                await release.wait()
                return login, session

            with (
                mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", awaiting_url),
                mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
            ):
                start = asyncio.ensure_future(self.service.start())
                await entered.wait()
                changing = asyncio.ensure_future(self.service.choose_executable(str(executable)))
                for _ in range(5):
                    await asyncio.sleep(0)
                changed_early = changing.done()
                release.set()
                await changing
                killed_before_return = session.process.kill_calls == 1
                start_rejected = False
                try:
                    await start
                except DesktopClaudeAuthError as exc:
                    start_rejected = exc.status_code == 409
                return changed_early, killed_before_return, start_rejected

        changed_early, killed_before_return, start_rejected = self.run_async(scenario())

        self.assertFalse(changed_early)
        self.assertTrue(killed_before_return)
        self.assertTrue(start_rejected)
        self.assertEqual(self.service._sessions, {})
        self.assertTrue((self.root / SETTINGS_FILE_NAME).is_file())

    def test_change_executable_stops_pending_completion_before_returning(self) -> None:
        session = _session()
        self.service._sessions["req"] = session
        executable = Path(self._temp.name) / "claude"
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)

        async def scenario() -> tuple[bool, ClaudeCodeAuthResult]:
            entered = asyncio.Event()

            async def hangs_until_killed(_session: ClaudeCodeLoginSession, _code: str) -> str:
                entered.set()
                while session.process.kill_calls == 0:
                    await asyncio.sleep(0)
                return ""

            with (
                mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", hangs_until_killed),
                mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
            ):
                completion = asyncio.ensure_future(self.service.complete("req", "code"))
                await entered.wait()
                await self.service.choose_executable(str(executable))
                settled = completion.done()
                return settled, await completion

        settled, result = self.run_async(scenario())

        self.assertTrue(settled)
        self.assertEqual(session.process.kill_calls, 1)
        # The login finished under the previous executable, so it is never reported as connected.
        self.assertFalse(result.success)
        self.assertNotEqual(result.status, "connected")
        self.assertEqual(self.service._completing, {})

    def test_completion_that_finishes_after_change_is_not_reported_connected(self) -> None:
        session = _session()
        self.service._sessions["req"] = session
        executable = Path(self._temp.name) / "claude"
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)

        async def scenario() -> ClaudeCodeAuthResult:
            entered = asyncio.Event()
            release = asyncio.Event()

            async def finishes_late(_session: ClaudeCodeLoginSession, _code: str) -> str:
                entered.set()
                await release.wait()
                return ""

            with (
                mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", finishes_late),
                mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
            ):
                completion = asyncio.ensure_future(self.service.complete("req", "code"))
                await entered.wait()
                self.service._generation += 1  # executable changed while the CLI was finishing
                release.set()
                return await completion

        result = self.run_async(scenario())

        self.assertFalse(result.success)
        self.assertEqual(result.message, "The Claude Code executable changed during sign-in. Start authorization again.")

    def test_start_handler_cancelled_still_tracks_child_until_close(self) -> None:
        session = _session()
        login = mock.Mock(authorization_url=AUTH_URL, state=None, expires_in=600)
        self._selected()

        async def scenario() -> None:
            entered = asyncio.Event()
            release = asyncio.Event()

            async def awaiting_url(*_args: object) -> tuple[object, ClaudeCodeLoginSession]:
                entered.set()
                await release.wait()
                return login, session

            with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", awaiting_url):
                start = asyncio.ensure_future(self.service.start())
                await entered.wait()
                start.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await start
                release.set()
                for _ in range(5):
                    await asyncio.sleep(0)
                await self.service.close()

        self.run_async(scenario())

        self.assertEqual(session.process.kill_calls, 1)
        self.assertEqual(self.service._sessions, {})


class DesktopClaudeAuthBrokenPipeTests(_ServiceTestCase):
    """Broken stdin pipes from the real core completion path become a fixed message."""

    def _run_with_stdin(self, stdin: _BrokenStdin) -> ClaudeCodeAuthResult:
        session = _session()
        session.process.stdin = stdin
        session.process.stdout = None
        self.service._sessions["req"] = session
        return self.run_async(self.service.complete("req", "abc123"))

    def test_broken_pipe_on_write_gives_fixed_message(self) -> None:
        raw = BrokenPipeError(32, f"Broken pipe {RAW_SECRET}")
        result = self._run_with_stdin(_BrokenStdin(raw, fail_on_drain=False))

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.message, "Claude Code sign-in failed. Start authorization again.")
        self.assertNotIn(RAW_SECRET, result.message)
        self.assertNotIn("req", self.service._sessions)

    def test_connection_reset_on_drain_gives_fixed_message(self) -> None:
        raw = ConnectionResetError(104, f"reset {RAW_SECRET}")
        result = self._run_with_stdin(_BrokenStdin(raw, fail_on_drain=True))

        self.assertEqual(result.status, "failed")
        self.assertNotIn(RAW_SECRET, result.message)
        self.assertEqual(result.message, "Claude Code sign-in failed. Start authorization again.")


class DesktopClaudeAuthExecutableTests(_ServiceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.executable = Path(self._temp.name) / "claude"
        self.executable.write_text("#!/bin/sh\nexit 0\n")
        self.executable.chmod(0o755)

    def test_choosing_executable_persists_it_and_stops_pending_sessions(self) -> None:
        pending = _session()
        self.service._sessions["req"] = pending
        with mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())):
            status = self.run_async(self.service.choose_executable(str(self.executable)))

        self.assertEqual(pending.process.kill_calls, 1)
        self.assertEqual(self.service._sessions, {})
        self.assertTrue((self.root / SETTINGS_FILE_NAME).is_file())
        self.assertEqual(stat.S_IMODE(os.stat(self.root / SETTINGS_FILE_NAME).st_mode), 0o600)
        self.assertTrue(status.connected)

    def test_invalid_path_is_refused_without_writing_or_stopping(self) -> None:
        pending = _session()
        self.service._sessions["req"] = pending
        with self.assertRaises(DesktopClaudeAuthError) as raised:
            self.run_async(self.service.choose_executable("relative/claude"))

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("absolute", raised.exception.message)
        self.assertFalse((self.root / SETTINGS_FILE_NAME).exists())
        self.assertEqual(pending.process.kill_calls, 0)

    def test_choosing_executable_after_close_is_refused(self) -> None:
        self.run_async(self.service.close())

        with self.assertRaises(DesktopClaudeAuthError) as raised:
            self.run_async(self.service.choose_executable(str(self.executable)))

        self.assertEqual(raised.exception.status_code, 409)
        self.assertFalse((self.root / SETTINGS_FILE_NAME).exists())


async def _settle() -> None:
    for _ in range(8):
        await asyncio.sleep(0)


class _PausedProcess(_FakeProcess):
    """A CLI process whose reap waits on a test-controlled gate, so shutdown can be paused."""

    def __init__(self, release: asyncio.Event) -> None:
        super().__init__()
        self._release = release

    async def wait(self) -> int | None:
        await self._release.wait()
        return self.returncode


class DesktopClaudeAuthPausedShutdownTests(_ServiceTestCase):
    """Deterministic pauses inside retirement and executable change."""

    def _selected(self) -> None:
        set_claude_code_executable_resolver(lambda: ClaudeCodeExecutableLookup(command="/approved/claude"))

    def test_paused_close_refuses_admissions_and_drains_both_waiting_sessions(self) -> None:
        async def scenario() -> dict[str, Any]:
            release = asyncio.Event()
            first = _session()
            first.process = _PausedProcess(release)
            second = _session()
            self.service._sessions["a"] = first
            self.service._sessions["b"] = second
            self._selected()
            start_mock = mock.AsyncMock()
            complete_mock = mock.AsyncMock(return_value="")
            with (
                mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", start_mock),
                mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete_mock),
            ):
                closing = asyncio.ensure_future(self.service.close())
                await _settle()
                observed: dict[str, Any] = {
                    "close_paused": not closing.done(),
                    "second_killed_while_paused": second.process.kill_calls,
                    "sessions_detached": dict(self.service._sessions),
                }
                try:
                    await self.service.start()
                except DesktopClaudeAuthError as exc:
                    observed["start_status"] = exc.status_code
                    observed["start_message"] = exc.message
                observed["complete_b"] = await self.service.complete("b", "code")
                cancel_b = asyncio.ensure_future(self.service.cancel("b"))
                cancel_a = asyncio.ensure_future(self.service.cancel("a"))
                await _settle()
                observed["cancels_waiting_while_paused"] = not cancel_b.done() and not cancel_a.done()
                observed["start_spawned"] = start_mock.await_count
                observed["code_sent"] = complete_mock.await_count
                release.set()
                await closing
                observed["cancel_b"] = await cancel_b
                observed["cancel_a"] = await cancel_a
                observed["first_killed"] = first.process.kill_calls
                observed["second_killed"] = second.process.kill_calls
                observed["sessions_after"] = dict(self.service._sessions)
            return observed

        observed = self.run_async(scenario())

        self.assertTrue(observed["close_paused"])
        self.assertEqual(observed["second_killed_while_paused"], 1)
        self.assertEqual(observed["sessions_detached"], {})
        self.assertEqual(observed["start_status"], 409)
        self.assertEqual(observed["start_message"], "Claude Code sign-in is no longer available in this session. Reopen Settings to continue.")
        self.assertEqual(observed["complete_b"].status, "failed")
        self.assertTrue(observed["cancels_waiting_while_paused"])
        self.assertEqual(observed["start_spawned"], 0)
        self.assertEqual(observed["code_sent"], 0)
        self.assertFalse(observed["cancel_b"].success)
        self.assertEqual(observed["cancel_b"].status, "expired")
        self.assertEqual(observed["cancel_b"].message, "Claude Code authorization already ended. Nothing was cancelled.")
        self.assertEqual(observed["cancel_a"].message, "Claude Code authorization already ended. Nothing was cancelled.")
        self.assertEqual(observed["first_killed"], 1)
        self.assertEqual(observed["second_killed"], 1)
        self.assertEqual(observed["sessions_after"], {})

    def test_paused_executable_change_refuses_then_reopens_after_drain(self) -> None:
        executable = Path(self._temp.name) / "claude"
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
        login = mock.Mock(authorization_url=AUTH_URL, state=None, expires_in=600)

        async def scenario() -> tuple[bool, str, bool]:
            release = asyncio.Event()
            waiting = _session()
            waiting.process = _PausedProcess(release)
            self.service._sessions["old"] = waiting
            self._selected()
            with (
                mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
                mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", mock.AsyncMock(return_value=(login, _session()))),
            ):
                changing = asyncio.ensure_future(self.service.choose_executable(str(executable)))
                await _settle()
                paused = not changing.done()
                message = ""
                try:
                    await self.service.start()
                except DesktopClaudeAuthError as exc:
                    message = exc.message
                release.set()
                await changing
                reopened = await self.service.start()
            return paused, message, bool(reopened.request_id)

        paused, refused_message, reopened = self.run_async(scenario())

        self.assertTrue(paused)
        self.assertEqual(refused_message, "Claude Code is changing its executable. Try again when Settings finishes updating.")
        self.assertTrue(reopened)

    def test_admitted_completion_before_shutdown_sends_no_code(self) -> None:
        session = _session()
        self.service._sessions["req"] = session
        complete_mock = mock.AsyncMock(return_value="")

        async def scenario() -> ClaudeCodeAuthResult:
            with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", complete_mock):
                # Scheduled order: complete takes the session before close runs.
                completing = asyncio.ensure_future(self.service.complete("req", "code"))
                closing = asyncio.ensure_future(self.service.close())
                result = await completing
                await closing
            return result

        result = self.run_async(scenario())

        self.assertFalse(result.success)
        self.assertNotEqual(result.status, "connected")
        self.assertEqual(complete_mock.await_count, 0)
        self.assertEqual(session.process.kill_calls, 1)
        self.assertEqual(self.service._completing, {})

    def test_admitted_start_before_shutdown_spawns_nothing(self) -> None:
        self._selected()

        async def scenario() -> tuple[int, str]:
            start_mock = mock.AsyncMock()
            with mock.patch("ragtime.desktop_claude_auth.start_claude_code_login", start_mock):
                starting = asyncio.ensure_future(self.service.start())
                closing = asyncio.ensure_future(self.service.close())
                message = ""
                status = 0
                try:
                    await starting
                except DesktopClaudeAuthError as exc:
                    status = exc.status_code
                    message = exc.message
                await closing
                return start_mock.await_count, f"{status}:{message}"

        spawned, outcome = self.run_async(scenario())

        self.assertEqual(spawned, 0)
        self.assertTrue(outcome.startswith("409:"))
        self.assertEqual(self.service._sessions, {})


class DesktopClaudeAuthSettledCancelTests(_ServiceTestCase):
    """A cancel that arrives after a sign-in has ended reports that neutrally."""

    ENDED = "Claude Code authorization already ended. Nothing was cancelled."

    def test_cancel_after_connected_sign_in_is_neutral(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        async def scenario() -> tuple[ClaudeCodeAuthResult, ClaudeCodeAuthResult]:
            with (
                mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", mock.AsyncMock(return_value="")),
                mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
            ):
                completed = await self.service.complete("req", "code")
            return completed, await self.service.cancel("req")

        completed, late_cancel = self.run_async(scenario())

        self.assertEqual(completed.status, "connected")
        self.assertFalse(late_cancel.success)
        self.assertEqual(late_cancel.status, "expired")
        self.assertEqual(late_cancel.message, self.ENDED)
        self.assertEqual(session.process.kill_calls, 0)

    def test_repeated_cancel_after_cancelled_sign_in_is_neutral(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        first = self.run_async(self.service.cancel("req"))
        second = self.run_async(self.service.cancel("req"))

        self.assertTrue(first.success)
        self.assertEqual(first.message, "Claude Code authorization cancelled.")
        self.assertFalse(second.success)
        self.assertEqual(second.message, self.ENDED)
        self.assertEqual(session.process.kill_calls, 1)

    def test_cancel_after_failed_sign_in_is_neutral(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        async def scenario() -> ClaudeCodeAuthResult:
            with mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", mock.AsyncMock(side_effect=RuntimeError("raw"))):
                await self.service.complete("req", "code")
            return await self.service.cancel("req")

        late_cancel = self.run_async(scenario())

        self.assertFalse(late_cancel.success)
        self.assertEqual(late_cancel.message, self.ENDED)


class DesktopClaudeAuthRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name) / "profile"
        self.service = DesktopClaudeAuth(self.root)
        self.app = FastAPI()
        self.app.state.claude_code_auth = self.service
        self.app.include_router(router)
        self.client = TestClient(self.app)
        self.spawn_patch = mock.patch("subprocess.Popen", side_effect=_no_spawn)
        self.spawn_patch.start()

    def tearDown(self) -> None:
        self.spawn_patch.stop()
        set_claude_code_executable_resolver(None)
        self._temp.cleanup()

    def test_status_route_returns_setup_required_without_selection(self) -> None:
        response = self.client.get("/desktop/provider-auth/claude_code/status")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["installed"])
        self.assertEqual(body["error"], _SETUP_REQUIRED_MESSAGE)

    def test_start_route_without_selection_returns_conflict_with_safe_detail(self) -> None:
        response = self.client.post("/desktop/provider-auth/claude_code/start")

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], _SETUP_REQUIRED_MESSAGE)

    def test_complete_route_validates_body_and_reports_expired(self) -> None:
        empty = self.client.post("/desktop/provider-auth/claude_code/complete", json={"request_id": "x", "code": ""})
        expired = self.client.post("/desktop/provider-auth/claude_code/complete", json={"request_id": "x", "code": "c"})

        self.assertEqual(empty.status_code, 422)
        self.assertEqual(expired.status_code, 200)
        self.assertEqual(expired.json()["status"], "expired")

    def test_cancel_route_is_idempotent(self) -> None:
        response = self.client.post("/desktop/provider-auth/claude_code/cancel", json={"request_id": "missing"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "expired")

    def test_executable_route_rejects_relative_path_with_safe_message(self) -> None:
        response = self.client.put("/desktop/provider-auth/claude_code/executable", json={"path": "claude"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("absolute", response.json()["detail"])

    def test_executable_route_requires_path_field(self) -> None:
        response = self.client.put("/desktop/provider-auth/claude_code/executable", json={})

        self.assertEqual(response.status_code, 422)


class DesktopClaudeAuthSettingsCacheTests(_ServiceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.config_dir = profile_claude_config_dir(self.root)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.credentials = self.config_dir / ".credentials.json"
        invalidate_patch = mock.patch("ragtime.desktop_claude_auth.invalidate_settings_cache")
        self.invalidate = invalidate_patch.start()
        self.addCleanup(invalidate_patch.stop)

    def test_finish_invalidates_settings_cache_on_connected(self) -> None:
        session = _session()
        self.service._sessions["req"] = session
        with (
            mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", mock.AsyncMock(return_value="")),
            mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
        ):
            result = self.run_async(self.service.complete("req", "code-value"))

        self.assertEqual(result.status, "connected")
        self.invalidate.assert_called_once_with()

    def test_finish_failure_does_not_invalidate_settings_cache(self) -> None:
        self.service._sessions["req"] = _session()
        with (
            mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", mock.AsyncMock(return_value="")),
            mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status(error=None, available=False))),
        ):
            result = self.run_async(self.service.complete("req", "code-value"))

        self.assertEqual(result.status, "failed")
        self.invalidate.assert_not_called()

    def test_disconnect_stops_pending_login_sessions(self) -> None:
        session = _session()
        self.service._sessions["req"] = session

        self.run_async(self.service.disconnect())

        self.assertNotIn("req", self.service._sessions)
        self.assertEqual(session.process.kill_calls, 1)

    def test_disconnect_deletes_regular_credentials_file(self) -> None:
        self.credentials.write_text("{}", encoding="utf-8")

        self.run_async(self.service.disconnect())

        self.assertFalse(self.credentials.exists())
        self.invalidate.assert_called_once_with()

    def test_disconnect_without_credentials_file_is_a_no_op(self) -> None:
        self.run_async(self.service.disconnect())

        self.assertFalse(self.credentials.exists())
        self.invalidate.assert_called_once_with()

    def test_disconnect_never_follows_or_deletes_a_symlink_target(self) -> None:
        outside = Path(self._temp.name) / "host-credentials.json"
        outside.write_text("{}", encoding="utf-8")
        self.credentials.symlink_to(outside)

        self.run_async(self.service.disconnect())

        self.assertTrue(outside.exists())
        self.assertEqual(outside.read_text(encoding="utf-8"), "{}")
        self.assertTrue(os.path.islink(self.credentials))
        self.invalidate.assert_called_once_with()

    def test_disconnect_skips_a_symlinked_config_directory(self) -> None:
        host_dir = Path(self._temp.name) / "host-config"
        host_dir.mkdir()
        host_file = host_dir / ".credentials.json"
        host_file.write_text("{}", encoding="utf-8")
        self.config_dir.rename(Path(self._temp.name) / "moved-config")
        self.config_dir.symlink_to(host_dir, target_is_directory=True)

        self.run_async(self.service.disconnect())

        self.assertTrue(host_file.exists())
        self.invalidate.assert_called_once_with()

    def test_remove_credentials_propagates_unlink_failure(self) -> None:
        self.credentials.write_text("{}")
        with mock.patch("ragtime.core.claude_code.os.unlink", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.service.remove_credentials()

    @unittest.skipIf(os.name == "nt", "POSIX directory-handle behaviour")
    def test_remove_credentials_unlinks_through_the_checked_directory_after_a_swap(self) -> None:
        self.credentials.write_text("{}", encoding="utf-8")
        canary_dir = Path(self._temp.name) / "canary"
        canary_dir.mkdir()
        canary = canary_dir / ".credentials.json"
        canary.write_text("canary", encoding="utf-8")
        moved = Path(self._temp.name) / "moved-config"
        real_open = os.open
        swapped: list[bool] = []

        def swap_after_directory_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(path, flags, *args, **kwargs)
            if not swapped and "dir_fd" not in kwargs and os.fspath(path) == os.fspath(self.config_dir):
                swapped.append(True)
                self.config_dir.rename(moved)
                self.config_dir.symlink_to(canary_dir, target_is_directory=True)
            return fd

        with mock.patch("os.open", side_effect=swap_after_directory_open):
            self.service.remove_credentials()

        self.assertEqual(swapped, [True])
        self.assertFalse((moved / ".credentials.json").exists())
        self.assertEqual(canary.read_text(encoding="utf-8"), "canary")

    def test_disconnect_hold_blocks_and_reopens_admission(self) -> None:
        async def scenario():
            with mock.patch("ragtime.desktop_claude_auth.resolve_claude_code_command") as lookup:
                lookup.return_value.command = "/approved/claude"
                async with self.service.hold_for_disconnect():
                    self.assertFalse(self.service._admitting)
                    with self.assertRaises(DesktopClaudeAuthError):
                        await self.service.start()
                    self.assertEqual((await self.service.complete("req", "code")).status, "failed")
                self.assertTrue(self.service._admitting)

        self.run_async(scenario())

    def test_connected_completion_invalidates_old_admission(self) -> None:
        from ragtime.rag import rag

        session = _session()
        self.service._sessions["req"] = session
        settings = {
            "llm_provider": "claude_code",
            "_desktop_verified_models": {"claude_code::old": 100, "other::model": 200},
            "_desktop_verified_identities": {"claude_code": "old", "other": "keep"},
        }
        with (
            mock.patch.object(rag, "_app_settings", settings),
            mock.patch.object(rag, "llm", object()),
            mock.patch.object(rag, "desktop_context", object()),
            mock.patch.object(rag, "agent_executor", object()),
            mock.patch.object(rag, "agent_executor_ui", object()),
            mock.patch.object(rag, "desktop_tools", None),
            mock.patch("ragtime.desktop_claude_auth.complete_claude_code_login", mock.AsyncMock(return_value="")),
            mock.patch("ragtime.desktop_claude_auth.get_claude_code_status", mock.AsyncMock(return_value=_status())),
        ):
            result = self.run_async(self.service.complete("req", "code"))
            self.assertEqual(result.status, "connected")
            assert rag._app_settings is not None
            self.assertEqual(rag._app_settings["_desktop_verified_models"], {"other::model": 200})
            self.assertEqual(rag._app_settings["_desktop_verified_identities"], {"other": "keep"})
            self.assertIsNone(rag.llm)

    def test_executable_choice_invalidates_old_admission(self) -> None:
        from ragtime.rag import rag

        settings = {
            "llm_provider": "other",
            "_desktop_verified_models": {"claude_code::old": 100},
            "_desktop_verified_identities": {"claude_code": "old"},
        }
        with (
            mock.patch.object(rag, "_app_settings", settings),
            mock.patch("ragtime.desktop_claude_auth.approve"),
            mock.patch.object(self.service, "status", mock.AsyncMock()),
        ):
            self.run_async(self.service.choose_executable("/approved/claude"))
            assert rag._app_settings is not None
            self.assertEqual(rag._app_settings["_desktop_verified_models"], {})
            self.assertEqual(rag._app_settings["_desktop_verified_identities"], {})


if __name__ == "__main__":
    unittest.main()
