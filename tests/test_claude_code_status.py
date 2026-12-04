from __future__ import annotations

import asyncio
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ragtime.core import claude_code
from ragtime.core.claude_code import CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE, ClaudeCodeStatus, StoredClaudeCodeLogin

_PAST_MS = 1_700_000_000_000
_FAR_FUTURE_MS = 4_102_444_800_000


class _HangingProcess:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.pid: int | None = None
        self.communicate_started = asyncio.Event()
        self.terminated = False
        self.killed = False
        self.waited = False

    async def communicate(self):  # type: ignore[no-untyped-def]
        self.communicate_started.set()
        await asyncio.Event().wait()

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int | None:
        self.waited = True
        return self.returncode


class _PidProcess(_HangingProcess):
    def __init__(self, *, wait_timeouts: int = 0) -> None:
        super().__init__()
        self.pid = 12345
        self.wait_timeouts = wait_timeouts

    async def wait(self) -> int | None:
        self.waited = True
        if self.wait_timeouts > 0:
            self.wait_timeouts -= 1
            raise asyncio.TimeoutError()
        return self.returncode


class ClaudeCodeStatusTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        claude_code._STATUS_IN_FLIGHT = None
        self._config_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._config_dir.cleanup)
        environment = mock.patch.dict(
            os.environ,
            {
                "CLAUDE_CONFIG_DIR": self._config_dir.name,
                claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: "",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(claude_code.CLAUDE_CODE_SECURE_STORAGE_DIR_ENV, None)

    async def asyncTearDown(self) -> None:
        claude_code._STATUS_IN_FLIGHT = None

    def _write_credentials(self, oauth: dict[str, object]) -> None:
        with open(os.path.join(self._config_dir.name, ".credentials.json"), "w", encoding="utf-8") as handle:
            json.dump({"claudeAiOauth": oauth}, handle)

    async def _probe_with_auth_output(self, auth_output: str, auth_returncode: int) -> ClaudeCodeStatus:
        results = [
            claude_code._ClaudeCommandResult(returncode=0, output="2.1.290 (Claude Code)"),
            claude_code._ClaudeCommandResult(returncode=auth_returncode, output=auth_output),
        ]
        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/bin/claude"),
            mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=results),
        ):
            return await claude_code._probe_claude_code_status()

    async def test_blanked_login_reports_expired_reconnect_message(self) -> None:
        # The CLI blanks the saved login when it cannot refresh it (invalid_grant).
        self._write_credentials({"accessToken": "", "refreshToken": "", "expiresAt": 0})

        status = await self._probe_with_auth_output('{"loggedIn": false, "authMethod": "none"}', auth_returncode=1)

        self.assertEqual(status.error, CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE)
        self.assertFalse(status.has_cli_auth)
        self.assertFalse(status.available)

    async def test_refresh_token_past_its_expiry_reports_expired_message(self) -> None:
        self._write_credentials({"accessToken": "access", "refreshToken": "refresh", "expiresAt": _PAST_MS, "refreshTokenExpiresAt": _PAST_MS})

        status = await self._probe_with_auth_output('{"loggedIn": false}', auth_returncode=1)

        self.assertEqual(status.error, CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE)
        self.assertFalse(status.available)

    async def test_expired_login_keeps_oauth_environment_token_available(self) -> None:
        self._write_credentials({"accessToken": "", "refreshToken": "", "expiresAt": 0})

        with mock.patch.dict(os.environ, {claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: "oauth-token"}):
            status = await self._probe_with_auth_output('{"loggedIn": false}', auth_returncode=1)

        self.assertIsNone(status.error)
        self.assertTrue(status.has_oauth_token)
        self.assertTrue(status.available)

    async def test_live_refresh_token_is_not_reported_as_expired(self) -> None:
        # The access token is past its expiry, but the CLI can still refresh it.
        self._write_credentials({"accessToken": "access", "refreshToken": "refresh", "expiresAt": _PAST_MS, "refreshTokenExpiresAt": _FAR_FUTURE_MS})

        status = await self._probe_with_auth_output('{"loggedIn": false}', auth_returncode=1)

        self.assertIsNone(status.error)
        self.assertFalse(status.available)

    async def test_missing_credentials_file_keeps_plain_logged_out_status(self) -> None:
        status = await self._probe_with_auth_output('{"loggedIn": false}', auth_returncode=1)

        self.assertIsNone(status.error)
        self.assertFalse(status.available)

    async def test_run_claude_command_reaps_timed_out_process(self) -> None:
        process = _HangingProcess()

        async def fake_create_subprocess_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
            return process

        with mock.patch("asyncio.create_subprocess_exec", fake_create_subprocess_exec):
            result_task = asyncio.create_task(claude_code._run_claude_command("claude", "--version", timeout=0.01))
            await asyncio.wait_for(process.communicate_started.wait(), timeout=1.0)
            result = await result_task

        self.assertTrue(result.timed_out)
        self.assertTrue(process.terminated)
        self.assertTrue(process.waited)

    async def test_terminate_process_uses_group_signal_only_when_requested(self) -> None:
        process = _PidProcess()

        with mock.patch("os.killpg") as killpg:
            await claude_code._terminate_process(process, process_group=False)  # type: ignore[arg-type]

        killpg.assert_not_called()
        self.assertTrue(process.terminated)
        self.assertTrue(process.waited)

    async def test_terminate_process_can_signal_process_group(self) -> None:
        process = _PidProcess()

        with mock.patch("os.killpg") as killpg:
            await claude_code._terminate_process(process, process_group=True)  # type: ignore[arg-type]

        killpg.assert_called_once_with(12345, signal.SIGTERM)
        self.assertFalse(process.terminated)
        self.assertTrue(process.waited)

    async def test_terminate_process_escalates_group_signal_after_timeout(self) -> None:
        process = _PidProcess(wait_timeouts=1)

        with mock.patch("os.killpg") as killpg:
            await claude_code._terminate_process(process, process_group=True)  # type: ignore[arg-type]

        self.assertEqual(
            killpg.mock_calls,
            [mock.call(12345, signal.SIGTERM), mock.call(12345, signal.SIGKILL)],
        )
        self.assertTrue(process.waited)

    async def test_get_claude_code_status_coalesces_concurrent_live_probes(self) -> None:
        calls = 0

        async def fake_probe() -> ClaudeCodeStatus:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            return ClaudeCodeStatus(
                installed=True,
                command="/usr/local/bin/claude",
                version="1.0.0",
                has_oauth_token=False,
                has_cli_auth=True,
                auth_method="oauth",
                subscription_type="pro",
                available=True,
                error=None,
            )

        with mock.patch("ragtime.core.claude_code._probe_claude_code_status", fake_probe):
            results = await asyncio.gather(
                claude_code.get_claude_code_status(),
                claude_code.get_claude_code_status(),
                claude_code.get_claude_code_status(),
            )

        self.assertEqual(calls, 1)
        self.assertTrue(all(result.available for result in results))

    async def test_status_requires_logged_in_claude_ai_subscription(self) -> None:
        async def probe_result(*_args: str, **_kwargs: object) -> claude_code._ClaudeCommandResult:
            if _args[1:] == ("--version",):
                return claude_code._ClaudeCommandResult(returncode=0, output="2.1.290 (Claude Code)")
            return claude_code._ClaudeCommandResult(
                returncode=0,
                output='{"loggedIn": false, "authMethod": "claude.ai", "subscriptionType": "pro"}',
            )

        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=probe_result),
            mock.patch.dict(os.environ, {claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: ""}, clear=False),
        ):
            status = await claude_code._probe_claude_code_status()

        self.assertFalse(status.has_cli_auth)
        self.assertFalse(status.available)

    async def test_status_parses_logged_out_json_with_nonzero_exit(self) -> None:
        results = [
            claude_code._ClaudeCommandResult(returncode=0, output="2.1.290"),
            claude_code._ClaudeCommandResult(returncode=1, output='{"loggedIn": false, "authMethod": "claude.ai"}'),
        ]
        with (
            tempfile.TemporaryDirectory() as config_dir,
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/bin/claude"),
            mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=results),
            mock.patch.dict(
                os.environ,
                {
                    "HOME": config_dir,
                    "CLAUDE_CONFIG_DIR": config_dir,
                    "CLAUDE_SECURESTORAGE_CONFIG_DIR": "",
                    claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: "",
                },
            ),
        ):
            status = await claude_code._probe_claude_code_status()
        self.assertEqual(status.auth_method, "claude.ai")
        self.assertIsNone(status.error)

    async def test_status_rejects_malformed_and_api_key_auth_payloads(self) -> None:
        for payload in ("not-json", '{"loggedIn": true, "authMethod": "apiKey"}'):
            with self.subTest(payload=payload):

                async def probe_result(*_args: str, **_kwargs: object) -> claude_code._ClaudeCommandResult:
                    if _args[1:] == ("--version",):
                        return claude_code._ClaudeCommandResult(returncode=0, output="2.1.290 (Claude Code)")
                    return claude_code._ClaudeCommandResult(returncode=0, output=payload)

                with (
                    mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
                    mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=probe_result),
                    mock.patch.dict(os.environ, {claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: ""}, clear=False),
                ):
                    status = await claude_code._probe_claude_code_status()

                self.assertFalse(status.has_cli_auth)
                self.assertFalse(status.available)

    async def test_status_accepts_subscription_auth_or_oauth_environment_token(self) -> None:
        async def subscription_probe(*_args: str, **_kwargs: object) -> claude_code._ClaudeCommandResult:
            if _args[1:] == ("--version",):
                return claude_code._ClaudeCommandResult(returncode=0, output="2.1.290 (Claude Code)")
            return claude_code._ClaudeCommandResult(
                returncode=0,
                output='{"logged_in": true, "auth_method": "claude.ai", "subscription_type": "pro"}',
            )

        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=subscription_probe),
            mock.patch.dict(os.environ, {claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: ""}, clear=False),
        ):
            subscription_status = await claude_code._probe_claude_code_status()

        self.assertTrue(subscription_status.has_cli_auth)
        self.assertTrue(subscription_status.available)

    async def test_status_rejects_legacy_cli_version_before_auth_probe(self) -> None:
        async def old_version_probe(*_args: str, **_kwargs: object) -> claude_code._ClaudeCommandResult:
            self.assertEqual(_args[1:], ("--version",))
            return claude_code._ClaudeCommandResult(returncode=0, output="2.1.186 (Claude Code)")

        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=old_version_probe),
            mock.patch.dict(os.environ, {claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: "oauth-token"}, clear=False),
        ):
            status = await claude_code._probe_claude_code_status()

        self.assertFalse(status.available)
        self.assertIn("2.1.290 or later", status.error or "")

    async def test_status_accepts_oauth_environment_token_without_cli_login(self) -> None:
        async def token_probe(*_args: str, **_kwargs: object) -> claude_code._ClaudeCommandResult:
            if _args[1:] == ("--version",):
                return claude_code._ClaudeCommandResult(returncode=0, output="2.1.290 (Claude Code)")
            return claude_code._ClaudeCommandResult(returncode=0, output='{"loggedIn": false}')

        with (
            mock.patch("ragtime.core.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            mock.patch("ragtime.core.claude_code._run_claude_command", side_effect=token_probe),
            mock.patch.dict(os.environ, {claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: "oauth-token"}, clear=False),
        ):
            status = await claude_code._probe_claude_code_status()

        self.assertTrue(status.has_oauth_token)
        self.assertFalse(status.has_cli_auth)
        self.assertTrue(status.available)

    def test_subscription_environment_filters_competing_auth_without_mutating_parent(self) -> None:
        parent_environment = {
            "HOME": "/home/ragtime",
            "CLAUDE_CONFIG_DIR": "/home/ragtime/.claude",
            "CLAUDE_SECURESTORAGE_CONFIG_DIR": "",
            claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV: "oauth-token",
            "ANTHROPIC_API_KEY": "api-key",
            "ANTHROPIC_AUTH_TOKEN": "auth-token",
            "ANTHROPIC_BASE_URL": "https://gateway.example",
            "ANTHROPIC_PROFILE": "work",
            "ANTHROPIC_FEDERATION_REGION": "example",
            "ANTHROPIC_VERTEX_PROJECT_ID": "project-id",
            "CLAUDE_CODE_BEDROCK_REGION": "us-east-1",
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "CLAUDE_CODE_USE_VERTEX": "1",
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "CLAUDE_CODE_DISABLE_ATTACHMENTS": "0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "0",
            "DISABLE_TELEMETRY": "0",
            "DISABLE_ERROR_REPORTING": "0",
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
            "CLAUDE_CODE_SIMPLE": "1",
            "OTEL_LOG_USER_PROMPTS": "1",
            "CLAUDE_CODE_DEBUG_LOGS_DIR": "/tmp/claude-debug",
            "DEBUG": "1",
        }

        environment = claude_code.build_claude_code_subscription_env(parent_environment)

        self.assertEqual(environment["HOME"], parent_environment["HOME"])
        self.assertEqual(environment["CLAUDE_CONFIG_DIR"], parent_environment["CLAUDE_CONFIG_DIR"])
        self.assertEqual(environment["CLAUDE_SECURESTORAGE_CONFIG_DIR"], "")
        self.assertEqual(environment[claude_code.CLAUDE_CODE_OAUTH_TOKEN_ENV], "oauth-token")
        self.assertFalse(any(key.startswith("ANTHROPIC_") for key in environment))
        self.assertFalse(any(key.startswith("CLAUDE_CODE_BEDROCK_") for key in environment))
        self.assertFalse(any(key.startswith("CLAUDE_CODE_USE_") for key in environment))
        self.assertEqual(environment["CLAUDE_CODE_DISABLE_ATTACHMENTS"], "1")
        self.assertEqual(environment["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")
        self.assertEqual(environment["DISABLE_TELEMETRY"], "1")
        self.assertEqual(environment["DISABLE_ERROR_REPORTING"], "1")
        self.assertNotIn("CLAUDE_CODE_ENABLE_TELEMETRY", environment)
        self.assertNotIn("CLAUDE_CODE_SIMPLE", environment)
        self.assertNotIn("OTEL_LOG_USER_PROMPTS", environment)
        self.assertNotIn("CLAUDE_CODE_DEBUG_LOGS_DIR", environment)
        self.assertNotIn("DEBUG", environment)
        self.assertEqual(parent_environment["ANTHROPIC_API_KEY"], "api-key")
        self.assertEqual(parent_environment["CLAUDE_CODE_DISABLE_ATTACHMENTS"], "0")
        self.assertEqual(parent_environment["DEBUG"], "1")


class ClaudeCodeCredentialsDirTests(unittest.TestCase):
    _HOME = "/home/tester"

    def test_relative_overrides_are_absolute_in_child_environment(self) -> None:
        variables = {"CLAUDE_CONFIG_DIR": "config", "CLAUDE_SECURESTORAGE_CONFIG_DIR": "secure"}
        with mock.patch.dict(os.environ, variables, clear=True):
            environment = claude_code.build_claude_code_subscription_env()
            self.assertEqual(environment["CLAUDE_CONFIG_DIR"], os.path.abspath(claude_code.claude_code_config_dir()))
            self.assertEqual(environment["CLAUDE_SECURESTORAGE_CONFIG_DIR"], os.path.abspath(claude_code.claude_code_credentials_dir()))

    def _resolve(self, **variables: str) -> tuple[Path, Path, Path]:
        environment = {"HOME": self._HOME, **variables}
        with mock.patch.dict(os.environ, environment, clear=True):
            return (
                claude_code.claude_code_config_dir(),
                claude_code.claude_code_credentials_dir(),
                claude_code.claude_code_credentials_file(),
            )

    def test_defaults_to_home_claude_directory(self) -> None:
        config_dir, credentials_dir, credentials_file = self._resolve()

        self.assertEqual(config_dir, Path(self._HOME) / ".claude")
        self.assertEqual(credentials_dir, Path(self._HOME) / ".claude")
        self.assertEqual(credentials_file, Path(self._HOME) / ".claude" / ".credentials.json")

    def test_config_dir_variable_moves_settings_and_credentials(self) -> None:
        config_dir, credentials_dir, credentials_file = self._resolve(CLAUDE_CONFIG_DIR="/data/claude")

        self.assertEqual(config_dir, Path("/data/claude"))
        self.assertEqual(credentials_dir, Path("/data/claude"))
        self.assertEqual(credentials_file, Path("/data/claude/.credentials.json"))

    def test_secure_storage_variable_overrides_only_credentials(self) -> None:
        config_dir, credentials_dir, credentials_file = self._resolve(
            CLAUDE_CONFIG_DIR="/data/claude",
            CLAUDE_SECURESTORAGE_CONFIG_DIR="/secure/claude",
        )

        self.assertEqual(config_dir, Path("/data/claude"))
        self.assertEqual(credentials_dir, Path("/secure/claude"))
        self.assertEqual(credentials_file, Path("/secure/claude/.credentials.json"))

    def test_empty_secure_storage_variable_falls_back_to_home_claude_directory(self) -> None:
        config_dir, credentials_dir, credentials_file = self._resolve(
            CLAUDE_CONFIG_DIR="/data/claude",
            CLAUDE_SECURESTORAGE_CONFIG_DIR="",
        )

        self.assertEqual(config_dir, Path("/data/claude"))
        self.assertEqual(credentials_dir, Path(self._HOME) / ".claude")
        self.assertEqual(credentials_file, Path(self._HOME) / ".claude" / ".credentials.json")


class StoredClaudeCodeLoginTests(unittest.TestCase):
    _NOW = 1_700_000_000.0

    def test_nonfinite_huge_timestamps_and_non_string_tokens_are_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(value=value):
                login = stored_login({"expiresAt": value, "refreshTokenExpiresAt": value, "accessToken": 123, "refreshToken": {}})
                assert login is not None
                self.assertIsNone(login.expires_at_ms)
                self.assertIsNone(login.refresh_token_expires_at_ms)
                self.assertEqual((login.access_token, login.refresh_token), ("", ""))

    def test_epoch_values_in_seconds_and_milliseconds_are_normalized(self) -> None:
        in_seconds = stored_login({"expiresAt": 1_700_000_000, "refreshTokenExpiresAt": 1_800_000_000})
        in_milliseconds = stored_login({"expiresAt": 1_700_000_000_000, "refreshTokenExpiresAt": 1_800_000_000_000})
        assert in_seconds is not None and in_milliseconds is not None

        self.assertEqual(in_seconds.expires_at_ms, 1_700_000_000_000)
        self.assertEqual(in_seconds.refresh_token_expires_at_ms, 1_800_000_000_000)
        self.assertEqual(in_milliseconds.expires_at_ms, 1_700_000_000_000)
        self.assertEqual(in_milliseconds.refresh_token_expires_at_ms, 1_800_000_000_000)

    def test_missing_or_invalid_fields_become_none_or_empty(self) -> None:
        login = stored_login({"expiresAt": 0, "refreshTokenExpiresAt": True})

        self.assertIsNotNone(login)
        assert login is not None
        self.assertEqual(login.access_token, "")
        self.assertEqual(login.refresh_token, "")
        self.assertIsNone(login.expires_at_ms)
        self.assertIsNone(login.refresh_token_expires_at_ms)
        self.assertIsNone(login.seconds_until_expiry(now=self._NOW))
        self.assertTrue(login.has_ended(now=self._NOW))

    def test_payloads_without_a_login_object_are_not_a_login(self) -> None:
        payloads: tuple[object, ...] = (None, [], "text", {}, {"claudeAiOauth": "not-an-object"})
        for payload in payloads:
            with self.subTest(payload=payload):
                self.assertIsNone(claude_code._stored_login_from_payload(payload))

    def test_repr_never_contains_token_values(self) -> None:
        login = stored_login({"accessToken": "sk-ant-oat01-secret-access", "refreshToken": "sk-ant-ort01-secret-refresh"})

        self.assertIsNotNone(login)
        assert login is not None
        rendered = repr(login)
        self.assertNotIn("secret-access", rendered)
        self.assertNotIn("secret-refresh", rendered)

    def test_seconds_until_expiry_uses_the_given_clock(self) -> None:
        login = stored_login({"accessToken": "a", "refreshToken": "r", "expiresAt": 1_700_000_100_000})
        assert login is not None

        self.assertEqual(login.seconds_until_expiry(now=self._NOW), 100.0)
        self.assertEqual(login.seconds_until_expiry(now=self._NOW + 150), -50.0)

    def test_has_ended_when_both_tokens_are_blank(self) -> None:
        login = stored_login({"accessToken": "", "refreshToken": "", "expiresAt": 0})
        assert login is not None

        self.assertTrue(login.has_ended(now=self._NOW))

    def test_access_token_without_refresh_token_lasts_until_it_expires(self) -> None:
        valid = stored_login({"accessToken": "still-valid", "refreshToken": "", "expiresAt": 1_700_003_600_000})
        expired = stored_login({"accessToken": "old", "refreshToken": "", "expiresAt": 1_699_999_000_000})
        assert valid is not None and expired is not None

        self.assertFalse(valid.has_ended(now=self._NOW))
        self.assertTrue(expired.has_ended(now=self._NOW))

    def test_has_ended_follows_refresh_token_expiry(self) -> None:
        live = stored_login({"accessToken": "a", "refreshToken": "r", "refreshTokenExpiresAt": 1_700_100_000_000})
        ended = stored_login({"accessToken": "a", "refreshToken": "r", "refreshTokenExpiresAt": 1_699_000_000_000})
        unknown = stored_login({"accessToken": "a", "refreshToken": "r"})
        assert live is not None and ended is not None and unknown is not None

        self.assertFalse(live.has_ended(now=self._NOW))
        self.assertTrue(ended.has_ended(now=self._NOW))
        self.assertFalse(unknown.has_ended(now=self._NOW))


def stored_login(oauth: dict[str, object]) -> StoredClaudeCodeLogin | None:
    return claude_code._stored_login_from_payload({"claudeAiOauth": oauth})


if __name__ == "__main__":
    unittest.main()
