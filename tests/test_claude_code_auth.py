import asyncio
import contextlib
import json
import os
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from ragtime.core import claude_code_auth as auth


class ClaudeCodeAuthTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env = mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": self.directory.name}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        auth._refresh_tasks.clear()
        auth._supported_command = None
        auth._failures = 0
        auth._cooldown_until = 0.0
        auth._ended_logged = False
        auth._refresh_child = None
        self.version = mock.patch.object(auth, "_supported_cli", new=mock.AsyncMock(return_value="claude"))
        self.version.start()
        self.addCleanup(self.version.stop)
        interval = mock.patch.object(auth, "_PROCESS_POLL_INTERVAL_SECONDS", 0.001)
        interval.start()
        self.addCleanup(interval.stop)

    def write_login(self, *, expires: float = 0, access: str = "old", refresh: str = "renew") -> None:
        payload = {"claudeAiOauth": {"accessToken": access, "refreshToken": refresh, "expiresAt": int((time.time() + expires) * 1000)}}
        Path(self.directory.name, ".credentials.json").write_text(json.dumps(payload))

    async def assert_event(self, event: threading.Event) -> None:
        self.assertTrue(await asyncio.to_thread(event.wait, 2.0), "timed out waiting for supervisor")

    async def test_expired_access_refreshes_and_adopts_new_file(self) -> None:
        self.write_login(expires=-10)
        process = mock.Mock(returncode=0)

        def wait(timeout: float) -> int:
            self.write_login(expires=3600, access="new")
            return 0

        process.wait.side_effect = wait
        with mock.patch.object(auth.subprocess, "Popen", return_value=process) as spawn:
            state = await auth.ensure_claude_code_token_fresh()
        self.assertEqual(state, auth.ClaudeCodeTokenState.OK)
        spawn.assert_called_once()
        self.assertEqual(spawn.call_args.kwargs["start_new_session"], os.name != "nt")
        self.assertEqual(spawn.call_args.kwargs["stdin"], auth.subprocess.DEVNULL)
        self.assertIn("--safe-mode", spawn.call_args.args[0])
        self.assertEqual(auth._failures, 0)
        process.poll.assert_not_called()

    async def test_fresh_missing_env_and_missing_expiry_do_not_spawn(self) -> None:
        with mock.patch.object(auth.subprocess, "Popen") as spawn:
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.NOT_APPLICABLE)
            self.write_login(expires=3600)
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.OK)
            with mock.patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": "env"}):
                self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.NOT_APPLICABLE)
            Path(self.directory.name, ".credentials.json").write_text('{"claudeAiOauth":{"accessToken":"x","refreshToken":"y"}}')
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.NOT_APPLICABLE)
            spawn.assert_not_called()

    async def test_five_callers_share_refresh_and_cancellation_does_not_kill(self) -> None:
        self.write_login()
        started, release = threading.Event(), threading.Event()
        process = mock.Mock(returncode=0)

        def wait(timeout: float) -> int:
            started.set()
            if not release.wait(timeout):
                raise auth.subprocess.TimeoutExpired("claude", timeout)
            self.write_login(expires=3600, access="new")
            return 0

        process.wait.side_effect = wait
        with mock.patch.object(auth.subprocess, "Popen", return_value=process) as spawn, mock.patch.object(auth.os, "killpg", create=True):
            callers = [asyncio.create_task(auth.ensure_claude_code_token_fresh()) for _ in range(5)]
            child = None
            try:
                await self.assert_event(started)
                child = auth._refresh_child
                assert child is not None
                callers[0].cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await callers[0]
                release.set()
                self.assertEqual(await asyncio.wait_for(asyncio.gather(*callers[1:]), 2), [auth.ClaudeCodeTokenState.OK] * 4)
                spawn.assert_called_once()
                process.terminate.assert_not_called()
            finally:
                release.set()
                if child is None:
                    child = auth._refresh_child
                if child is not None:
                    await self.assert_event(child.finished)

    async def test_unchanged_file_is_transient_and_cooldown_prevents_spawn(self) -> None:
        self.write_login(expires=-1)
        process = mock.Mock()
        process.wait.return_value = 1
        with mock.patch.object(auth.subprocess, "Popen", return_value=process) as spawn:
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.TRANSIENT)
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.TRANSIENT)
            spawn.assert_called_once()

    async def test_blanked_refresh_is_expired(self) -> None:
        self.write_login()
        process = mock.Mock(returncode=1)

        def wait(timeout: float) -> int:
            self.write_login(access="", refresh="")
            return 1

        process.wait.side_effect = wait
        with mock.patch.object(auth.subprocess, "Popen", return_value=process):
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.EXPIRED)

    @unittest.skipIf(os.name == "nt", "process group signals are POSIX only")
    async def test_cancelled_refresh_is_still_supervised_until_escalation(self) -> None:
        self.write_login()
        started, release = threading.Event(), threading.Event()
        process = mock.Mock(pid=1234)

        def wait(timeout: float) -> int:
            started.set()
            if not release.wait(timeout):
                raise auth.subprocess.TimeoutExpired("claude", timeout)
            return -9

        process.wait.side_effect = wait

        def signal_child(pid: int, sig: int) -> None:
            if sig == signal.SIGKILL:
                release.set()

        with (
            mock.patch.object(auth.subprocess, "Popen", return_value=process),
            mock.patch.object(auth, "_REFRESH_TIMEOUT_SECONDS", 0.05),
            mock.patch.object(auth, "_PROCESS_TERMINATE_GRACE_SECONDS", 0.01),
            mock.patch.object(auth.os, "killpg", side_effect=signal_child) as killpg,
        ):
            task = asyncio.create_task(auth._refresh("claude"))
            child = None
            try:
                await self.assert_event(started)
                child = auth._refresh_child
                assert child is not None
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                killpg.assert_not_called()
                await self.assert_event(child.finished)
                self.assertEqual(killpg.call_args_list, [mock.call(1234, signal.SIGTERM), mock.call(1234, signal.SIGKILL)])
                process.poll.assert_not_called()
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                if child is None:
                    child = auth._refresh_child
                if child is not None:
                    await self.assert_event(child.finished)

    @unittest.skipIf(os.name == "nt", "process group signals are POSIX only")
    async def test_timeout_escalates_process_group_after_grace(self) -> None:
        process = mock.Mock(pid=1234)
        process.wait.side_effect = [auth.subprocess.TimeoutExpired("claude", 0.001), auth.subprocess.TimeoutExpired("claude", 0.001), 0]
        child = auth._RefreshChild()
        with (
            mock.patch.object(auth, "_REFRESH_TIMEOUT_SECONDS", 0.001),
            mock.patch.object(auth, "_PROCESS_TERMINATE_GRACE_SECONDS", 0.001),
            mock.patch.object(auth.os, "killpg") as killpg,
        ):
            thread = auth.threading.Thread(target=auth._supervise_refresh_process, args=(process, child))
            thread.start()
            try:
                await self.assert_event(child.finished)
                self.assertEqual(killpg.call_args_list, [mock.call(1234, signal.SIGTERM), mock.call(1234, signal.SIGKILL)])
                self.assertTrue(child.timed_out)
                self.assertEqual(process.wait.call_count, 3)
            finally:
                thread.join(timeout=2)
                self.assertFalse(thread.is_alive())

    async def test_windows_timeout_uses_process_methods(self) -> None:
        process = mock.Mock()
        process.wait.side_effect = [auth.subprocess.TimeoutExpired("claude", 0.001), auth.subprocess.TimeoutExpired("claude", 0.001), 0]
        with (
            mock.patch.object(auth.os, "name", "nt"),
            mock.patch.object(auth, "_PROCESS_TERMINATE_GRACE_SECONDS", 0.001),
        ):
            auth._supervise_refresh_process(process, auth._RefreshChild())
        process.terminate.assert_called_once()
        process.kill.assert_called_once()

    @unittest.skipIf(os.name == "nt", "process group signals are POSIX only")
    async def test_stuck_child_blocks_another_spawn_until_exit(self) -> None:
        self.write_login()
        stuck, release = threading.Event(), threading.Event()
        process = mock.Mock(pid=1234)
        calls = 0

        def wait(timeout: float) -> int:
            nonlocal calls
            calls += 1
            if calls >= 4:
                stuck.set()
            if not release.wait(timeout):
                raise auth.subprocess.TimeoutExpired("claude", timeout)
            return -9

        process.wait.side_effect = wait
        with (
            mock.patch.object(auth.subprocess, "Popen", return_value=process) as spawn,
            mock.patch.object(auth, "_REFRESH_TIMEOUT_SECONDS", 0.01),
            mock.patch.object(auth, "_PROCESS_TERMINATE_GRACE_SECONDS", 0.01),
            mock.patch.object(auth.os, "killpg"),
        ):
            first = auth._spawn_refresh("claude")
            assert first is not None
            try:
                await self.assert_event(stuck)
                self.assertEqual(await auth._refresh("claude"), auth.ClaudeCodeTokenState.TRANSIENT)
                spawn.assert_called_once()
                self.assertFalse(first.finished.is_set())
            finally:
                release.set()
                await self.assert_event(first.finished)
            second = auth._spawn_refresh("claude")
            assert second is not None
            try:
                await self.assert_event(second.finished)
                self.assertEqual(spawn.call_count, 2)
                process.poll.assert_not_called()
            finally:
                release.set()
                await self.assert_event(second.finished)

    async def test_spawn_error_is_transient(self) -> None:
        self.write_login()
        with mock.patch.object(auth.subprocess, "Popen", side_effect=OSError):
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.TRANSIENT)

    @unittest.skipIf(os.name == "nt", "process group signals are POSIX only")
    async def test_supervisor_start_failure_stops_child_and_allows_retry(self) -> None:
        self.write_login()
        first = mock.Mock(pid=1234)
        first.wait.side_effect = [auth.subprocess.TimeoutExpired("claude", 0.01), -9]
        second = mock.Mock(pid=5678)
        second.wait.return_value = 0
        with (
            mock.patch.object(auth.subprocess, "Popen", side_effect=[first, second]) as spawn,
            mock.patch.object(auth.os, "killpg") as killpg,
        ):
            with mock.patch.object(auth.threading.Thread, "start", side_effect=RuntimeError("thread start failed")):
                self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.TRANSIENT)
            self.assertEqual(killpg.call_args_list, [mock.call(1234, signal.SIGTERM), mock.call(1234, signal.SIGKILL)])
            self.assertIsNone(auth._refresh_child)
            self.assertEqual(auth._failures, 1)
            auth._cooldown_until = 0
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.TRANSIENT)
            self.assertEqual(spawn.call_count, 2)

    async def test_single_flight_accounts_once_after_all_waiters_time_out(self) -> None:
        self.write_login()
        release = asyncio.Event()

        async def fail_probe() -> str:
            await release.wait()
            raise RuntimeError("probe failed")

        with mock.patch.object(auth, "_supported_cli", side_effect=fail_probe) as probe:
            results = await asyncio.gather(*(auth.ensure_claude_code_token_fresh(0.01) for _ in range(5)))
            self.assertEqual(results, [auth.ClaudeCodeTokenState.TRANSIENT] * 5)
            task = auth._refresh_tasks[asyncio.get_running_loop()]
            release.set()
            self.assertEqual(await task, auth.ClaudeCodeTokenState.TRANSIENT)
            self.assertEqual(auth._failures, 1)
            self.assertEqual(probe.await_count, 1)

    async def test_keeper_cancels_and_sleeps_for_not_applicable(self) -> None:
        with mock.patch.object(auth.asyncio, "sleep", new=mock.AsyncMock(side_effect=asyncio.CancelledError)) as sleep:
            with self.assertRaises(asyncio.CancelledError):
                await auth.run_claude_code_token_keeper()
            sleep.assert_awaited_once_with(900.0)

    async def test_version_gate_rejects_old_cli_and_caches_supported_version(self) -> None:
        self.version.stop()
        result = mock.Mock(timed_out=False, error=None, returncode=0, output="2.1.112")
        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/bin/claude"),
            mock.patch.object(auth, "_run_claude_command", new=mock.AsyncMock(return_value=result)) as probe,
            mock.patch.object(auth.subprocess, "Popen") as spawn,
        ):
            self.assertIsNone(await auth._supported_cli())
            self.write_login()
            self.assertEqual(await auth.ensure_claude_code_token_fresh(), auth.ClaudeCodeTokenState.NOT_APPLICABLE)
            spawn.assert_not_called()
            result.output = "2.1.290"
            self.assertEqual(await auth._supported_cli(), "/bin/claude")
            self.assertEqual(await auth._supported_cli(), "/bin/claude")
            self.assertEqual(probe.await_count, 3)

    async def test_backoff_caps_and_success_resets_it(self) -> None:
        self.write_login(expires=60)
        fresh = auth.read_stored_claude_code_login()
        self.write_login(expires=-60)
        expired = auth.read_stored_claude_code_login()
        with mock.patch.object(auth.random, "uniform", return_value=1), mock.patch.object(auth.time, "monotonic", return_value=100):
            auth._failures = 20
            auth._record_state(auth.ClaudeCodeTokenState.TRANSIENT, fresh)
            self.assertEqual(auth._cooldown_until, 160)
            auth._record_state(auth.ClaudeCodeTokenState.TRANSIENT, expired)
            self.assertEqual(auth._cooldown_until, 1000)
            auth._record_state(auth.ClaudeCodeTokenState.OK, fresh)
            self.assertEqual((auth._failures, auth._cooldown_until), (0, 0))

    async def test_request_timeout_leaves_refresh_running(self) -> None:
        self.write_login()
        started, release = threading.Event(), threading.Event()
        process = mock.Mock(returncode=0)

        def wait(timeout: float) -> int:
            started.set()
            if not release.wait(timeout):
                raise auth.subprocess.TimeoutExpired("claude", timeout)
            self.write_login(expires=3600, access="new")
            return 0

        process.wait.side_effect = wait
        with mock.patch.object(auth.subprocess, "Popen", return_value=process), mock.patch.object(auth.os, "killpg", create=True):
            child = None
            try:
                self.assertEqual(await auth.ensure_claude_code_token_fresh(0.01), auth.ClaudeCodeTokenState.TRANSIENT)
                await self.assert_event(started)
                child = auth._refresh_child
                assert child is not None
                task = auth._refresh_tasks[asyncio.get_running_loop()]
                release.set()
                self.assertEqual(await asyncio.wait_for(task, 2), auth.ClaudeCodeTokenState.OK)
            finally:
                release.set()
                if child is None:
                    child = auth._refresh_child
                if child is not None:
                    await self.assert_event(child.finished)

    async def test_keeper_clamps_fresh_and_transient_delays(self) -> None:
        self.write_login(expires=10000)
        with mock.patch.object(auth.asyncio, "sleep", new=mock.AsyncMock(side_effect=asyncio.CancelledError)) as sleep:
            with self.assertRaises(asyncio.CancelledError):
                await auth.run_claude_code_token_keeper()
            sleep.assert_awaited_once_with(900.0)
        self.write_login(expires=-10)
        auth._cooldown_until = time.monotonic() + 1
        with mock.patch.object(auth.asyncio, "sleep", new=mock.AsyncMock(side_effect=asyncio.CancelledError)) as sleep:
            with self.assertRaises(asyncio.CancelledError):
                await auth.run_claude_code_token_keeper()
            sleep.assert_awaited_once_with(15.0)
