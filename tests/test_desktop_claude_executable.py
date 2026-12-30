from __future__ import annotations

import asyncio
import ctypes
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from ragtime.core import claude_code, claude_code_auth
from ragtime.core.claude_code import (
    ClaudeCodeExecutableLookup,
    get_claude_code_status,
    host_profile_config_dir,
    resolve_claude_code_command,
    set_claude_code_executable_resolver,
    start_claude_code_login,
)
from ragtime.core.claude_code_chat import ClaudeCodeChatModel
from ragtime.desktop_claude_executable import (
    SETTINGS_FILE_NAME,
    active_profile_binding_matches,
    approve,
    is_profile_claude_config_dir,
    register_desktop_resolution,
    resolve,
)


def _make_executable(directory: Path, name: str = "claude") -> Path:
    path = directory / name
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


class _SpawnForbidden:
    """Fails the test if any Claude CLI process is spawned."""

    def __init__(self, test: unittest.TestCase) -> None:
        self.test = test
        self.calls: list[tuple[object, ...]] = []

    async def __call__(self, *args: object, **kwargs: object) -> None:
        self.calls.append(args)
        raise AssertionError(f"unexpected spawn: {args}")

    def sync(self, *args: object, **kwargs: object) -> None:
        self.calls.append(args)
        raise AssertionError(f"unexpected spawn: {args}")


class DesktopClaudeExecutableApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)

    def tearDown(self) -> None:
        set_claude_code_executable_resolver(None)
        self._temp.cleanup()

    def test_approve_persists_absolute_path_with_owner_only_permissions(self) -> None:
        selection = approve(self.profile, str(self.executable))

        self.assertEqual(selection.path, str(self.executable))
        settings_file = self.profile / SETTINGS_FILE_NAME
        self.assertEqual(json.loads(settings_file.read_text())["path"], str(self.executable))
        self.assertEqual(settings_file.stat().st_mode & 0o777, 0o600)
        leftovers = [name for name in os.listdir(self.profile) if name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_approve_never_spawns_the_executable(self) -> None:
        forbidden = _SpawnForbidden(self)
        with mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden), mock.patch("subprocess.Popen", side_effect=forbidden.sync):
            approve(self.profile, str(self.executable))

        self.assertEqual(forbidden.calls, [])

    def test_approve_rejects_invalid_selections_without_saving(self) -> None:
        directory = self.root / "a-directory"
        directory.mkdir()
        not_executable = self.root / "plain.txt"
        not_executable.write_text("data")
        not_executable.chmod(0o644)
        cases = {
            "relative": "claude",
            "empty": "",
            "nul": f"{self.executable}\x00",
            "missing": str(self.root / "missing"),
            "directory": str(directory),
            "not executable": str(not_executable),
            "non-string": 42,
        }
        for label, raw in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                approve(self.profile, raw)  # type: ignore[arg-type]
        self.assertFalse((self.profile / SETTINGS_FILE_NAME).exists())

    def test_approve_rejects_oversized_path(self) -> None:
        with self.assertRaises(ValueError):
            approve(self.profile, "/" + "a" * 5000)

    def test_approve_treats_shell_metacharacters_as_plain_path_text(self) -> None:
        tricky = self.root / "claude; rm -rf x $(id)"
        tricky.write_text("#!/bin/sh\n")
        tricky.chmod(0o755)

        approve(self.profile, str(tricky))
        lookup = resolve(self.profile)

        self.assertEqual(lookup.command, str(tricky))


class DesktopClaudeExecutableResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)

    def tearDown(self) -> None:
        set_claude_code_executable_resolver(None)
        self._temp.cleanup()

    def test_resolve_without_selection_requires_setup_and_returns_no_command(self) -> None:
        lookup = resolve(self.profile)

        self.assertIsNone(lookup.command)
        self.assertIn("Choose the Claude Code executable", lookup.error or "")

    def test_resolve_returns_approved_path_unchanged(self) -> None:
        approve(self.profile, str(self.executable))

        lookup = resolve(self.profile)

        self.assertEqual(lookup.command, str(self.executable))
        self.assertIsNone(lookup.error)
        self.assertIsNotNone(lookup.identity)

    def test_resolve_refuses_a_replaced_file(self) -> None:
        approve(self.profile, str(self.executable))
        replacement = self.root / "replacement"
        replacement.write_text("#!/bin/sh\necho changed\n")
        replacement.chmod(0o755)
        os.replace(replacement, self.executable)

        lookup = resolve(self.profile)

        self.assertIsNone(lookup.command)
        self.assertIn("changed since it was approved", lookup.error or "")

    def test_resolve_refuses_an_in_place_edit(self) -> None:
        approve(self.profile, str(self.executable))
        with self.executable.open("a") as stream:
            stream.write("echo tampered\n")

        lookup = resolve(self.profile)

        self.assertIsNone(lookup.command)
        self.assertIn("changed since it was approved", lookup.error or "")

    def test_resolve_refuses_a_missing_file(self) -> None:
        approve(self.profile, str(self.executable))
        self.executable.unlink()

        lookup = resolve(self.profile)

        self.assertIsNone(lookup.command)
        self.assertIn("missing or invalid", lookup.error or "")

    def test_resolve_refuses_corrupt_or_oversized_settings(self) -> None:
        self.profile.mkdir(parents=True)
        settings_file = self.profile / SETTINGS_FILE_NAME
        cases = {
            "not json": b"{not json",
            "wrong version": json.dumps({"version": 99, "path": str(self.executable)}).encode(),
            "bad fingerprint": json.dumps({"version": 1, "path": str(self.executable), "device": "x"}).encode(),
            "oversized": b" " * (16 * 1024 + 1),
        }
        for label, raw in cases.items():
            with self.subTest(label):
                settings_file.write_bytes(raw)
                lookup = resolve(self.profile)
                self.assertIsNone(lookup.command)
                self.assertTrue(lookup.error)

    def test_resolve_does_not_fall_back_to_path_for_an_unselected_profile(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/local/bin/claude"):
            lookup = resolve(self.profile)

        self.assertIsNone(lookup.command)

    def test_register_routes_core_resolution_through_the_profile(self) -> None:
        register_desktop_resolution(self.profile)
        with mock.patch("shutil.which", return_value="/usr/local/bin/claude") as which:
            self.assertIsNone(resolve_claude_code_command().command)
            which.assert_not_called()

        approve(self.profile, str(self.executable))
        self.assertEqual(resolve_claude_code_command().command, str(self.executable))

    def test_register_ignores_configured_command_on_desktop(self) -> None:
        register_desktop_resolution(self.profile)

        self.assertIsNone(resolve_claude_code_command("claude").command)


class DesktopClaudeExecutableCoreHookTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)

    async def test_status_without_selection_is_setup_required_and_never_spawns(self) -> None:
        register_desktop_resolution(self.profile)
        forbidden = _SpawnForbidden(self)
        with mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden), mock.patch("shutil.which", return_value="/usr/local/bin/claude"):
            status = await get_claude_code_status()

        self.assertFalse(status.installed)
        self.assertFalse(status.available)
        self.assertIn("Choose the Claude Code executable", status.error or "")
        self.assertEqual(forbidden.calls, [])

    async def test_status_uses_the_approved_executable(self) -> None:
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)
        with mock.patch.object(
            claude_code, "_run_claude_command", return_value=claude_code._ClaudeCommandResult(returncode=0, output="2.1.300 (Claude Code)")
        ) as run:
            status = await get_claude_code_status()

        self.assertTrue(status.installed)
        self.assertEqual(status.command, str(self.executable))
        self.assertEqual(run.call_args_list[0].args[0], str(self.executable))

    async def test_status_reports_changed_executable_without_spawning(self) -> None:
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)
        self.executable.write_text("#!/bin/sh\necho changed\n")
        forbidden = _SpawnForbidden(self)
        with mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden):
            status = await get_claude_code_status()

        self.assertFalse(status.installed)
        self.assertIn("changed since it was approved", status.error or "")
        self.assertEqual(forbidden.calls, [])

    async def test_login_without_selection_raises_setup_message_without_spawning(self) -> None:
        register_desktop_resolution(self.profile)
        forbidden = _SpawnForbidden(self)
        with mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden), self.assertRaisesRegex(RuntimeError, "Choose the Claude Code executable"):
            await start_claude_code_login()

        self.assertEqual(forbidden.calls, [])

    async def test_refresh_support_check_uses_only_the_approved_executable(self) -> None:
        register_desktop_resolution(self.profile)
        forbidden = _SpawnForbidden(self)
        with mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden):
            self.assertIsNone(await claude_code_auth._supported_cli())

        self.assertEqual(forbidden.calls, [])

        approve(self.profile, str(self.executable))
        with mock.patch.object(claude_code_auth, "_run_claude_command", return_value=claude_code._ClaudeCommandResult(returncode=0, output="2.1.300")) as run:
            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
        self.assertEqual(run.call_args.args[0], str(self.executable))

    async def test_chat_refuses_to_spawn_without_selection(self) -> None:
        register_desktop_resolution(self.profile)
        model = ClaudeCodeChatModel(model="sonnet")
        forbidden = _SpawnForbidden(self)
        with (
            mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden),
            mock.patch("ragtime.core.claude_code_chat.ensure_claude_code_token_fresh", new=mock.AsyncMock(return_value=None)),
        ):
            with self.assertRaisesRegex(RuntimeError, "Choose the Claude Code executable"):
                await model._invoke_cli(b"{}\n", "system")

        self.assertEqual(forbidden.calls, [])

    async def test_chat_spawns_only_the_approved_executable(self) -> None:
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)
        model = ClaudeCodeChatModel(model="sonnet", command="claude")
        process = mock.Mock(returncode=0, pid=None)
        process.communicate = mock.AsyncMock(
            return_value=(b'{"type":"result","is_error":false,"subtype":"success","terminal_reason":"completed","result":"ok"}\n', b"")
        )
        with (
            mock.patch("asyncio.create_subprocess_exec", new=mock.AsyncMock(return_value=process)) as spawn,
            mock.patch("ragtime.core.claude_code_chat.ensure_claude_code_token_fresh", new=mock.AsyncMock(return_value=None)),
        ):
            await model._invoke_cli(b"{}\n", "system")

        self.assertEqual(spawn.call_args.args[0], str(self.executable))


class _BlockingStdout:
    """A CLI stdout that never produces a URL until it is cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def read(self, size: int) -> bytes:
        self.started.set()
        await asyncio.Event().wait()
        return b""


class _EmptyStdout:
    async def read(self, size: int) -> bytes:
        return b""


class _LoginProcess:
    """Synthetic login CLI process that records terminate, kill, and reap calls."""

    def __init__(self, stdout: object) -> None:
        self.returncode: int | None = None
        self.pid = None
        self.stdin = None
        self.stdout = stdout
        self.terminated = False
        self.killed = False
        self.waited = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int | None:
        self.waited = True
        return self.returncode


class ClaudeLoginProcessRetirementTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)

    async def test_cancel_while_waiting_for_the_url_terminates_and_reaps_the_process(self) -> None:
        stdout = _BlockingStdout()
        process = _LoginProcess(stdout)
        with mock.patch("asyncio.create_subprocess_exec", new=mock.AsyncMock(return_value=process)):
            task = asyncio.create_task(start_claude_code_login())
            await asyncio.wait_for(stdout.started.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertTrue(process.terminated)
        self.assertTrue(process.waited)
        self.assertIsNotNone(process.returncode)

    async def test_missing_url_still_reaps_the_process_and_raises(self) -> None:
        process = _LoginProcess(_EmptyStdout())
        with mock.patch("asyncio.create_subprocess_exec", new=mock.AsyncMock(return_value=process)):
            with self.assertRaisesRegex(RuntimeError, "did not return an authorization URL"):
                await start_claude_code_login()

        self.assertTrue(process.waited)
        self.assertIsNotNone(process.returncode)


class SupportCacheInvalidationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.ok = claude_code._ClaudeCommandResult(returncode=0, output="2.1.300")
        claude_code_auth._supported_command = None
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)
        self.addCleanup(setattr, claude_code_auth, "_supported_command", None)

    async def test_reapproval_of_the_same_path_reverifies_the_cli(self) -> None:
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)
        with mock.patch.object(claude_code_auth, "_run_claude_command", return_value=self.ok) as run:
            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
            self.assertEqual(run.call_count, 1)

            self.executable.write_text("#!/bin/sh\necho v2\n")
            approve(self.profile, str(self.executable))

            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
            self.assertEqual(run.call_count, 2)

    async def test_web_support_cache_is_kept_across_calls(self) -> None:
        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/bin/claude"),
            mock.patch.object(claude_code_auth, "_run_claude_command", return_value=self.ok) as run,
        ):
            self.assertEqual(await claude_code_auth._supported_cli(), "/usr/bin/claude")
            self.assertEqual(await claude_code_auth._supported_cli(), "/usr/bin/claude")

        self.assertEqual(run.call_count, 1)


_FAR_FUTURE_MS = 4_102_444_800_000
_AMBIENT_ENV = {
    "PATH": "/usr/bin:/bin",
    "LC_CTYPE": "UTF-8",
    "TMPDIR": "/tmp",
    "HOME": "/Users/host",
    "ANTHROPIC_API_KEY": "sk-ambient",
    "ANTHROPIC_AUTH_TOKEN": "auth-ambient",
    "CLAUDE_CODE_OAUTH_TOKEN": "oauth-ambient",
    "OPENAI_API_KEY": "openai-ambient",
    "HTTPS_PROXY": "http://user:proxy-secret@proxy.example:3128",
    "CLAUDE_CONFIG_DIR": "/Users/host/.claude",
}


class DesktopProfileBoundaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.config_dir = self.profile / "claude-code-config"
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)

    def test_desktop_environment_is_allowlisted_and_profile_scoped(self) -> None:
        environment = claude_code.build_claude_code_subscription_env(_AMBIENT_ENV)

        self.assertEqual(environment["PATH"], "/usr/bin:/bin")
        self.assertEqual(environment["LC_CTYPE"], "UTF-8")
        self.assertEqual(environment["CLAUDE_CONFIG_DIR"], str(self.config_dir))
        self.assertEqual(environment["CLAUDE_SECURESTORAGE_CONFIG_DIR"], str(self.config_dir))
        for forbidden in (
            "HOME",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "OPENAI_API_KEY",
            "HTTPS_PROXY",
        ):
            with self.subTest(forbidden):
                self.assertNotIn(forbidden, environment)
        self.assertNotIn("proxy-secret", repr(environment))

    async def test_desktop_login_spawn_receives_the_sanitized_environment(self) -> None:
        process = _LoginProcess(_EmptyStdout())
        with (
            mock.patch.dict(os.environ, _AMBIENT_ENV, clear=True),
            mock.patch("asyncio.create_subprocess_exec", new=mock.AsyncMock(return_value=process)) as spawn,
        ):
            with self.assertRaises(RuntimeError):
                await start_claude_code_login()

        env = spawn.call_args.kwargs["env"]
        self.assertEqual(env["CLAUDE_CONFIG_DIR"], str(self.config_dir))
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", env)
        self.assertNotIn("ANTHROPIC_API_KEY", env)

    async def test_ambient_oauth_token_is_ignored_on_desktop(self) -> None:
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-ambient"}, clear=False):
            self.assertEqual(claude_code._environment_oauth_token(), "")
            self.assertIsNone(await claude_code.get_claude_code_oauth_token())

    async def test_keychain_is_never_read_on_desktop(self) -> None:
        forbidden = _SpawnForbidden(self)
        with (
            mock.patch("sys.platform", "darwin"),
            mock.patch("shutil.which", return_value="/usr/bin/security"),
            mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden),
        ):
            self.assertIsNone(await claude_code.get_claude_code_oauth_token())

        self.assertEqual(forbidden.calls, [])

    async def test_host_home_credentials_are_not_read_on_desktop(self) -> None:
        home_claude = self.root / "host-home" / ".claude"
        home_claude.mkdir(parents=True)
        (home_claude / ".credentials.json").write_text(
            json.dumps({"claudeAiOauth": {"accessToken": "host-token", "refreshToken": "r", "expiresAt": _FAR_FUTURE_MS}})
        )
        with mock.patch.object(claude_code, "_default_claude_code_dir", return_value=home_claude):
            self.assertIsNone(claude_code.read_stored_claude_code_login())
            self.assertIsNone(await claude_code.get_claude_code_oauth_token())

            (self.config_dir / ".credentials.json").write_text(
                json.dumps({"claudeAiOauth": {"accessToken": "profile-token", "refreshToken": "r", "expiresAt": _FAR_FUTURE_MS}})
            )
            self.assertEqual(await claude_code.get_claude_code_oauth_token(), "profile-token")

    def test_profile_config_directory_exists_after_registration(self) -> None:
        self.assertTrue(self.config_dir.is_dir())

    def test_profile_credentials_symlink_is_rejected(self) -> None:
        target = self.root / "credentials.json"
        target.write_text(json.dumps({"claudeAiOauth": {"accessToken": "token", "expiresAt": _FAR_FUTURE_MS}}))
        (self.config_dir / ".credentials.json").symlink_to(target)
        self.assertIsNone(claude_code.read_stored_claude_code_login())


_CLOCK_NOW = 1_700_000_000.0


class DesktopClaudeLoginUsabilityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.config_dir = self.profile / "claude-code-config"
        self.credentials = self.config_dir / ".credentials.json"
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)
        clock = mock.patch.object(claude_code.time, "time", return_value=_CLOCK_NOW)
        clock.start()
        self.addCleanup(clock.stop)

    def _login(self, oauth: dict[str, object]) -> claude_code.StoredClaudeCodeLogin | None:
        return claude_code._stored_login_from_payload({"claudeAiOauth": oauth})

    def _expiring_in(self, seconds: float) -> dict[str, object]:
        return {"accessToken": "profile-token", "refreshToken": "profile-refresh", "expiresAt": int((_CLOCK_NOW + seconds) * 1000)}

    def test_usable_predicate_rejects_missing_malformed_and_boundary_expiry(self) -> None:
        self.assertFalse(claude_code.is_usable_desktop_claude_login(None))
        self.assertFalse(claude_code.is_usable_desktop_claude_login(self._login({"accessToken": "profile-token"})))
        self.assertFalse(claude_code.is_usable_desktop_claude_login(self._login({"accessToken": "profile-token", "expiresAt": "soon"})))
        self.assertFalse(claude_code.is_usable_desktop_claude_login(self._login(self._expiring_in(60))))
        self.assertTrue(claude_code.is_usable_desktop_claude_login(self._login(self._expiring_in(61))))

    def test_usable_predicate_rejects_an_empty_access_token(self) -> None:
        self.assertFalse(claude_code.is_usable_desktop_claude_login(self._login(self._expiring_in(600) | {"accessToken": ""})))

    async def _status_for(self, oauth: dict[str, object]) -> claude_code.ClaudeCodeStatus:
        self.credentials.write_text(json.dumps({"claudeAiOauth": oauth}), encoding="utf-8")
        version = claude_code._ClaudeCommandResult(returncode=0, output="2.1.300 (Claude Code)")
        auth = claude_code._ClaudeCommandResult(returncode=0, output=json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))

        async def fake_run(command: str, *args: str, timeout: float) -> claude_code._ClaudeCommandResult:
            return version if args[0] == "--version" else auth

        with mock.patch.object(claude_code, "_run_claude_command", side_effect=fake_run):
            return await get_claude_code_status()

    async def test_status_is_connected_only_with_a_usable_profile_login(self) -> None:
        cases: dict[str, tuple[dict[str, object], bool]] = {
            "missing expiry": ({"accessToken": "profile-token", "refreshToken": "profile-refresh"}, False),
            "malformed expiry": ({"accessToken": "profile-token", "refreshToken": "profile-refresh", "expiresAt": "soon"}, False),
            "exactly sixty seconds": (self._expiring_in(60), False),
            "sixty-one seconds": (self._expiring_in(61), True),
        }
        for name, (oauth, connected) in cases.items():
            with self.subTest(name):
                status = await self._status_for(oauth)
                self.assertEqual(status.has_cli_auth, connected)
                self.assertEqual(status.available, connected)

    def test_snapshot_reads_the_original_directory_after_a_swap_following_the_check(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX directory-handle behaviour")
        self.credentials.write_text(json.dumps({"claudeAiOauth": self._expiring_in(600)}), encoding="utf-8")
        canary_dir = self.root / "canary"
        canary_dir.mkdir()
        (canary_dir / ".credentials.json").write_text(
            json.dumps({"claudeAiOauth": {"accessToken": "canary-token", "expiresAt": 4102444800000}}), encoding="utf-8"
        )
        real_open = os.open
        swapped: list[bool] = []

        def swap_after_directory_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(path, flags, *args, **kwargs)
            if not swapped and "dir_fd" not in kwargs and os.fspath(path) == os.fspath(self.config_dir):
                swapped.append(True)
                self.config_dir.rename(self.root / "moved-config")
                self.config_dir.symlink_to(canary_dir, target_is_directory=True)
            return fd

        with mock.patch("os.open", side_effect=swap_after_directory_open):
            snapshot = claude_code.read_profile_credentials_snapshot()

        self.assertEqual(swapped, [True])
        assert snapshot is not None
        data, login = snapshot
        self.assertEqual(login.access_token, "profile-token")
        self.assertNotIn(b"canary-token", data)


class RevalidationWhileWaitingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.ok = claude_code._ClaudeCommandResult(returncode=0, output="2.1.300 (Claude Code)")
        claude_code_auth._supported_command = None
        claude_code_auth._failures = 0
        claude_code_auth._cooldown_until = 0.0
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)
        self.addCleanup(setattr, claude_code_auth, "_supported_command", None)
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)

    def _swap_in_place(self) -> None:
        self.executable.write_text("#!/bin/sh\necho swapped\n")

    def _reapprove_new_file(self) -> None:
        self.executable.write_text("#!/bin/sh\necho reapproved\n")
        approve(self.profile, str(self.executable))

    async def test_status_does_not_spawn_auth_after_in_place_replacement_during_probe(self) -> None:
        spawned: list[tuple[str, ...]] = []

        async def fake_run(command: str, *args: str, timeout: float) -> claude_code._ClaudeCommandResult:
            spawned.append((command, *args))
            if args == ("--version",):
                self._swap_in_place()
                return self.ok
            raise AssertionError("auth status must not spawn after replacement")

        with mock.patch.object(claude_code, "_run_claude_command", side_effect=fake_run):
            status = await get_claude_code_status()

        self.assertFalse(status.installed)
        self.assertIsNone(status.command)
        self.assertIn("changed since it was approved", status.error or "")
        self.assertEqual(spawned, [(str(self.executable), "--version")])

    async def test_status_refuses_reapproved_executable_that_was_swapped_during_probe(self) -> None:
        spawned: list[tuple[str, ...]] = []

        async def fake_run(command: str, *args: str, timeout: float) -> claude_code._ClaudeCommandResult:
            spawned.append((command, *args))
            if args == ("--version",):
                self._reapprove_new_file()
                return self.ok
            raise AssertionError("auth status must not spawn for a swapped executable")

        with mock.patch.object(claude_code, "_run_claude_command", side_effect=fake_run):
            status = await get_claude_code_status()

        self.assertFalse(status.installed)
        self.assertIn("changed since it was approved", status.error or "")
        self.assertEqual(len(spawned), 1)

    async def test_chat_refuses_spawn_after_replacement_during_token_refresh_await(self) -> None:
        model = ClaudeCodeChatModel(model="sonnet")

        async def swap_during_refresh_check(wait_timeout: float | None = None) -> None:
            self._swap_in_place()

        forbidden = _SpawnForbidden(self)
        with (
            mock.patch("ragtime.core.claude_code_chat.ensure_claude_code_token_fresh", side_effect=swap_during_refresh_check),
            mock.patch("asyncio.create_subprocess_exec", side_effect=forbidden),
        ):
            with self.assertRaisesRegex(RuntimeError, "changed since it was approved"):
                await model._invoke_cli(b"{}\n", "system")

        self.assertEqual(forbidden.calls, [])

    async def test_refresh_refuses_spawn_after_replacement_during_support_probe(self) -> None:
        self.config_dir = self.profile / "claude-code-config"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        expiring_ms = int(time.time() * 1000) + 60_000
        (self.config_dir / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {"accessToken": "old", "refreshToken": "r", "expiresAt": expiring_ms}}))

        async def fake_run(command: str, *args: str, timeout: float) -> claude_code._ClaudeCommandResult:
            self._swap_in_place()
            return self.ok

        forbidden = _SpawnForbidden(self)
        with (
            mock.patch.object(claude_code_auth, "_run_claude_command", side_effect=fake_run),
            mock.patch("ragtime.core.claude_code_auth.subprocess.Popen", side_effect=forbidden.sync),
        ):
            state = await claude_code_auth._refresh_single_flight()

        self.assertEqual(state, claude_code_auth.ClaudeCodeTokenState.TRANSIENT)
        self.assertEqual(forbidden.calls, [])


class PermissionPortabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)

    def test_approve_never_calls_fchmod(self) -> None:
        with mock.patch.object(os, "fchmod", side_effect=AssertionError("fchmod must not be used"), create=True):
            approve(self.profile, str(self.executable))

        self.assertTrue((self.profile / SETTINGS_FILE_NAME).is_file())

    def test_approve_succeeds_where_fchmod_is_absent(self) -> None:
        with mock.patch.object(os, "fchmod", None, create=True):
            approve(self.profile, str(self.executable))
            self.assertEqual(json.loads((self.profile / SETTINGS_FILE_NAME).read_text())["path"], str(self.executable))

    @unittest.skipIf(os.name == "nt", "POSIX owner-only mode")
    def test_settings_are_owner_only_on_posix(self) -> None:
        approve(self.profile, str(self.executable))

        self.assertEqual((self.profile / SETTINGS_FILE_NAME).stat().st_mode & 0o777, 0o600)


class SupportCacheRaceTests(unittest.IsolatedAsyncioTestCase):
    """Deterministic interleavings: the version probe is held open with events, never sleeps."""

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.executable = _make_executable(self.root)
        self.ok = claude_code._ClaudeCommandResult(returncode=0, output="2.1.300 (Claude Code)")
        claude_code_auth._supported_command = None
        claude_code_auth._supported_identity = None
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)
        self.addCleanup(setattr, claude_code_auth, "_supported_command", None)
        self.addCleanup(setattr, claude_code_auth, "_supported_identity", None)
        approve(self.profile, str(self.executable))
        register_desktop_resolution(self.profile)

    def _gated_probe(self) -> tuple[list[str], asyncio.Event, asyncio.Event]:
        calls: list[str] = []
        started = asyncio.Event()
        gate = asyncio.Event()

        async def fake_run(command: str, *args: str, timeout: float) -> claude_code._ClaudeCommandResult:
            calls.append(command)
            if len(calls) == 1:
                started.set()
                await gate.wait()
            return self.ok

        self._fake_run = fake_run
        return calls, started, gate

    async def test_stale_probe_cannot_repopulate_cache_after_reapproval(self) -> None:
        calls, started, gate = self._gated_probe()
        with mock.patch.object(claude_code_auth, "_run_claude_command", side_effect=self._fake_run):
            stale = asyncio.create_task(claude_code_auth._supported_cli())
            await asyncio.wait_for(started.wait(), timeout=2)

            self.executable.write_text("#!/bin/sh\necho v2\n")
            approve(self.profile, str(self.executable))
            gate.set()

            self.assertIsNone(await stale)
            self.assertIsNone(claude_code_auth._supported_command)
            self.assertIsNone(claude_code_auth._supported_identity)

            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
            self.assertEqual(len(calls), 2)

    async def test_forget_during_probe_blocks_publish_even_when_identity_is_unchanged(self) -> None:
        calls, started, gate = self._gated_probe()
        with mock.patch.object(claude_code_auth, "_run_claude_command", side_effect=self._fake_run):
            stale = asyncio.create_task(claude_code_auth._supported_cli())
            await asyncio.wait_for(started.wait(), timeout=2)

            claude_code_auth.forget_supported_cli()
            gate.set()

            self.assertIsNone(await stale)
            self.assertIsNone(claude_code_auth._supported_command)

    async def test_in_place_swap_during_probe_does_not_publish(self) -> None:
        calls, started, gate = self._gated_probe()
        with mock.patch.object(claude_code_auth, "_run_claude_command", side_effect=self._fake_run):
            stale = asyncio.create_task(claude_code_auth._supported_cli())
            await asyncio.wait_for(started.wait(), timeout=2)

            self.executable.write_text("#!/bin/sh\necho swapped\n")
            gate.set()

            self.assertIsNone(await stale)
            self.assertIsNone(claude_code_auth._supported_command)

    async def test_published_verdict_is_reused_while_identity_is_unchanged(self) -> None:
        with mock.patch.object(claude_code_auth, "_run_claude_command", return_value=self.ok) as run:
            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))
            self.assertEqual(await claude_code_auth._supported_cli(), str(self.executable))

        self.assertEqual(run.call_count, 1)


class ProfileBindingEqualityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.profile = self.root / "profile"
        self.other = self.root / "other-profile"
        self.executable = _make_executable(self.root)
        self.addCleanup(self._temp.cleanup)
        self.addCleanup(set_claude_code_executable_resolver, None)

    def test_exact_profile_config_directory_matches_as_str_or_path(self) -> None:
        config = self.profile / "claude-code-config"

        self.assertTrue(is_profile_claude_config_dir(str(config), self.profile))
        self.assertTrue(is_profile_claude_config_dir(config, self.profile))

    def test_sibling_parent_and_other_profile_directories_do_not_match(self) -> None:
        other_config = self.other / "claude-code-config"
        cases = {
            "sibling": str(self.profile / "claude-code-other"),
            "parent": str(self.profile),
            "traversal out": str(self.profile / "claude-code-config" / ".." / "elsewhere"),
            "other profile": str(other_config),
        }
        for label, candidate in cases.items():
            with self.subTest(label):
                self.assertFalse(is_profile_claude_config_dir(candidate, self.profile))

    @unittest.skipIf(os.name == "nt", "symlink creation needs privileges on Windows")
    def test_symlink_into_another_profile_does_not_match(self) -> None:
        other_config = self.other / "claude-code-config"
        other_config.mkdir(parents=True)
        self.profile.mkdir(parents=True)
        link = self.profile / "claude-code-config"
        link.symlink_to(other_config, target_is_directory=True)

        self.assertFalse(is_profile_claude_config_dir(link, self.profile))

    def test_invalid_candidates_are_rejected(self) -> None:
        cases = {
            "none": None,
            "empty": "",
            "relative": "claude-code-config",
            "nul": f"{self.profile / 'claude-code-config'}\x00",
            "integer": 7,
            "list": [str(self.profile / "claude-code-config")],
        }
        for label, candidate in cases.items():
            with self.subTest(label):
                self.assertFalse(is_profile_claude_config_dir(candidate, self.profile))  # type: ignore[arg-type]

    def test_active_binding_matches_only_the_registered_launch_profile(self) -> None:
        self.assertFalse(active_profile_binding_matches(self.profile))

        register_desktop_resolution(self.profile)

        self.assertTrue(active_profile_binding_matches(self.profile))
        self.assertFalse(active_profile_binding_matches(self.other))

    def test_active_binding_is_false_once_unbound(self) -> None:
        register_desktop_resolution(self.profile)
        set_claude_code_executable_resolver(None)

        self.assertFalse(active_profile_binding_matches(self.profile))

    def test_web_has_no_profile_binding(self) -> None:
        set_claude_code_executable_resolver(None)

        self.assertIsNone(host_profile_config_dir())
        self.assertFalse(active_profile_binding_matches(self.profile))


class WebClaudeExecutableUnchangedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        set_claude_code_executable_resolver(None)
        self.addCleanup(set_claude_code_executable_resolver, None)

    async def test_web_status_still_uses_path_lookup(self) -> None:
        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/bin/claude") as which,
            mock.patch.object(claude_code, "_run_claude_command", return_value=claude_code._ClaudeCommandResult(returncode=0, output="2.1.300")),
        ):
            status = await get_claude_code_status()

        which.assert_called_with("claude")
        self.assertEqual(status.command, "/usr/bin/claude")

    def test_web_resolution_uses_configured_command_without_path_lookup(self) -> None:
        with mock.patch("ragtime.core.claude_code.shutil.which") as which:
            lookup = resolve_claude_code_command("claude")

        which.assert_not_called()
        self.assertEqual(lookup.command, "claude")

    def test_web_resolution_reports_missing_path_command_without_error_text(self) -> None:
        with mock.patch("ragtime.core.claude_code.shutil.which", return_value=None):
            lookup = resolve_claude_code_command()

        self.assertEqual(lookup, ClaudeCodeExecutableLookup(command=None, error=None))


class _WinInfo(ctypes.Structure):
    _fields_ = [
        ("dwFileAttributes", ctypes.c_uint32),
        ("nFileSizeHigh", ctypes.c_uint32),
        ("nFileSizeLow", ctypes.c_uint32),
    ]


class _WinUnicodeString(ctypes.Structure):
    _fields_ = [("Length", ctypes.c_uint16), ("MaximumLength", ctypes.c_uint16), ("Buffer", ctypes.c_void_p)]


class _WinObjectAttributes(ctypes.Structure):
    _fields_ = [
        ("Length", ctypes.c_uint32),
        ("RootDirectory", ctypes.c_void_p),
        ("ObjectName", ctypes.POINTER(_WinUnicodeString)),
        ("Attributes", ctypes.c_uint32),
        ("SecurityDescriptor", ctypes.c_void_p),
        ("SecurityQualityOfService", ctypes.c_void_p),
    ]


class _WinIoStatus(ctypes.Structure):
    _fields_ = [("Status", ctypes.c_int32), ("Information", ctypes.c_size_t)]


class _WinDisposition(ctypes.Structure):
    _fields_ = [("DeleteFile", ctypes.c_bool)]


class _FakeWindowsHandles:
    """Synthetic Win32/NT surface that records calls. Not a native Windows run."""

    DIRECTORY_HANDLE = 101
    LEAF_HANDLE = 201
    DIRECTORY_ATTRIBUTE = 0x10
    OPEN_REPARSE_POINT_OPTION = 0x00200000

    def __init__(self, *, leaf_attributes: int = 0, leaf_status: int = 0, data: bytes = b"{}") -> None:
        self.leaf_attributes = leaf_attributes
        self.leaf_status = leaf_status
        self.data = data
        self.created: list[str] = []
        self.nt_calls: list[dict[str, Any]] = []
        self.disposed: list[int] = []
        self.closed: list[int] = []
        self.kernel32 = SimpleNamespace(
            CreateFileW=self._create_file,
            GetFileInformationByHandle=self._information,
            ReadFile=self._read_file,
            SetFileInformationByHandle=self._set_information,
            CloseHandle=self._close,
        )
        self.ntdll = SimpleNamespace(NtOpenFile=self._nt_open_file, RtlNtStatusToDosError=lambda status: 2)
        self.information = _WinInfo
        self.disposition = _WinDisposition
        self.unicode_string = _WinUnicodeString
        self.object_attributes = _WinObjectAttributes
        self.io_status = _WinIoStatus
        self.wintypes = SimpleNamespace(HANDLE=ctypes.c_void_p, DWORD=ctypes.c_uint32)

    def _create_file(self, path: str, *args: object) -> int:
        self.created.append(path)
        if path.endswith(".credentials.json"):
            raise AssertionError("the credential file must be opened relative to the directory handle")
        return self.DIRECTORY_HANDLE

    def _nt_open_file(self, handle_ref: Any, access: int, attributes_ref: Any, io_ref: Any, share: int, options: int) -> int:
        attributes = attributes_ref._obj
        leaf = attributes.ObjectName.contents
        name = ctypes.wstring_at(leaf.Buffer, leaf.Length // 2)
        self.nt_calls.append({"root": attributes.RootDirectory, "name": name, "access": access, "share": share, "options": options})
        if self.leaf_status:
            return self.leaf_status
        handle_ref._obj.value = self.LEAF_HANDLE
        return 0

    def _information(self, handle: int, information_ref: Any) -> int:
        information = information_ref._obj
        information.dwFileAttributes = self.DIRECTORY_ATTRIBUTE if handle == self.DIRECTORY_HANDLE else self.leaf_attributes
        information.nFileSizeLow = len(self.data)
        return 1

    def _read_file(self, handle: int, address: Any, length: int, read_ref: Any, overlapped: object) -> int:
        chunk, self.data = self.data[:length], self.data[length:]
        ctypes.memmove(address.value, chunk, len(chunk))
        read_ref._obj.value = len(chunk)
        return 1

    def _set_information(self, handle: int, info_class: int, address: object, size: int) -> int:
        self.disposed.append(handle)
        return 1

    def _close(self, handle: int) -> int:
        self.closed.append(handle)
        return 1


class WindowsHandleRelativeCredentialTests(unittest.TestCase):
    NAME = ".credentials.json"

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.config_dir = Path(self._temp.name) / "claude-config"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _api(self, *, leaf_attributes: int = 0, leaf_status: int = 0, data: bytes = b"{}") -> _FakeWindowsHandles:
        api = _FakeWindowsHandles(leaf_attributes=leaf_attributes, leaf_status=leaf_status, data=data)
        patcher = mock.patch.object(claude_code, "_windows_api", return_value=api)
        patcher.start()
        self.addCleanup(patcher.stop)
        return api

    def test_read_opens_only_the_leaf_relative_to_the_checked_directory(self) -> None:
        api = self._api(data=b'{"claudeAiOauth":{}}')
        self.assertEqual(claude_code._windows_read_profile_file(self.config_dir), b'{"claudeAiOauth":{}}')
        self.assertEqual(api.created, [os.fspath(self.config_dir)])
        [call] = api.nt_calls
        self.assertEqual(call["root"], _FakeWindowsHandles.DIRECTORY_HANDLE)
        self.assertEqual(call["name"], self.NAME)
        self.assertTrue(call["options"] & _FakeWindowsHandles.OPEN_REPARSE_POINT_OPTION)

    def test_remove_disposes_only_the_leaf_opened_relative_to_the_checked_directory(self) -> None:
        api = self._api()
        claude_code._windows_remove_profile_file(self.config_dir)
        [call] = api.nt_calls
        self.assertEqual(call["root"], _FakeWindowsHandles.DIRECTORY_HANDLE)
        self.assertEqual(call["name"], self.NAME)
        self.assertEqual(api.disposed, [_FakeWindowsHandles.LEAF_HANDLE])
        self.assertIn(_FakeWindowsHandles.LEAF_HANDLE, api.closed)

    def test_reparse_point_leaf_is_rejected_on_read_and_remove(self) -> None:
        api = self._api(leaf_attributes=0x400)
        self.assertIsNone(claude_code._windows_read_profile_file(self.config_dir))
        claude_code._windows_remove_profile_file(self.config_dir)
        self.assertEqual(api.disposed, [])

    def test_missing_leaf_is_none_on_read_and_a_no_op_on_remove(self) -> None:
        api = self._api(leaf_status=0xC0000034)
        self.assertIsNone(claude_code._windows_read_profile_file(self.config_dir))
        claude_code._windows_remove_profile_file(self.config_dir)
        self.assertEqual(api.disposed, [])
        self.assertNotIn(_FakeWindowsHandles.LEAF_HANDLE, api.closed)

    def test_directory_leaf_is_none_on_read_and_left_alone_on_remove(self) -> None:
        api = self._api(leaf_status=0xC00000BA)
        with mock.patch.object(claude_code.os, "name", "nt"):
            self.assertIsNone(claude_code._read_profile_credentials_document(self.config_dir))
        claude_code._windows_remove_profile_file(self.config_dir)
        self.assertEqual(api.disposed, [])
        self.assertIn(_FakeWindowsHandles.DIRECTORY_HANDLE, api.closed)
        self.assertNotIn(_FakeWindowsHandles.LEAF_HANDLE, api.closed)

    def test_other_nt_status_errors_still_raise_on_remove(self) -> None:
        api = self._api(leaf_status=0xC0000022)
        api.ntdll.RtlNtStatusToDosError = lambda _status: 5
        with (
            mock.patch.object(claude_code.ctypes, "WinError", side_effect=lambda code: OSError(code, "access denied"), create=True) as win_error,
            self.assertRaises(OSError) as raised,
        ):
            claude_code._windows_remove_profile_file(self.config_dir)
        win_error.assert_called_once_with(5)
        self.assertEqual(raised.exception.errno, 5)
        self.assertEqual(api.disposed, [])
        self.assertIn(_FakeWindowsHandles.DIRECTORY_HANDLE, api.closed)

    def test_relative_open_rejects_anything_but_a_bare_leaf_name(self) -> None:
        api = self._api()
        for name in ("sub/.credentials.json", "sub\\.credentials.json", "C:.credentials.json", "bad\x00name", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                claude_code._windows_open_relative(api, _FakeWindowsHandles.DIRECTORY_HANDLE, name, 0, 0)
        self.assertEqual(api.nt_calls, [])
