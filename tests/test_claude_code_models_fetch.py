"""Claude Code model catalog fetch: token refresh wiring and login-expiry messages."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any
from unittest import IsolatedAsyncioTestCase, mock

import ragtime.core.model_limits as model_limits
from ragtime.core.claude_code import CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE, CLAUDE_CODE_OAUTH_TOKEN_ENV, CLAUDE_CODE_SECURE_STORAGE_DIR_ENV
from ragtime.core.claude_code_auth import REQUEST_PATH_WAIT_SECONDS, ClaudeCodeTokenState
from ragtime.indexer import routes as indexer_routes

_MODELS_PAYLOAD = {"data": [{"id": "claude-opus-4-8", "display_name": "Claude Opus 4.8"}]}
_PAST_MS = 1_700_000_000_000
_FAR_FUTURE_MS = 4_102_444_800_000


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return _MODELS_PAYLOAD


def _capturing_client(requests: list[dict[str, Any]]) -> type:
    class _FakeAsyncClient:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *_exc_info: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResponse:
            requests.append({"url": url, "headers": headers or {}})
            return _FakeResponse()

    return _FakeAsyncClient


class ClaudeCodeModelsFetchTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        model_limits.invalidate_cache()
        self.addCleanup(model_limits.invalidate_cache)
        config_dir = tempfile.TemporaryDirectory()
        self.addCleanup(config_dir.cleanup)
        self.config_dir = config_dir.name
        environment = mock.patch.dict(
            os.environ,
            {"CLAUDE_CONFIG_DIR": self.config_dir, CLAUDE_CODE_OAUTH_TOKEN_ENV: ""},
        )
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(CLAUDE_CODE_SECURE_STORAGE_DIR_ENV, None)

    def _write_credentials(self, oauth: dict[str, object]) -> None:
        with open(os.path.join(self.config_dir, ".credentials.json"), "w", encoding="utf-8") as handle:
            json.dump({"claudeAiOauth": oauth}, handle)

    async def _fetch(
        self,
        ensure: ClaudeCodeTokenState | Callable[..., Any] | Exception,
        token_lookup: mock.AsyncMock | None = None,
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Run the catalog fetch with a fake HTTP client.

        ``token_lookup`` replaces ``get_claude_code_oauth_token``; when None the real
        lookup runs against the temporary credentials file.
        """
        requests: list[dict[str, Any]] = []
        if isinstance(ensure, ClaudeCodeTokenState):
            ensure_mock = mock.AsyncMock(return_value=ensure)
        else:
            ensure_mock = mock.AsyncMock(side_effect=ensure)
        with ExitStack() as stack:
            stack.enter_context(mock.patch("ragtime.indexer.routes.ensure_claude_code_token_fresh", new=ensure_mock))
            if token_lookup is not None:
                stack.enter_context(mock.patch("ragtime.indexer.routes.get_claude_code_oauth_token", new=token_lookup))
            stack.enter_context(mock.patch("ragtime.indexer.routes.httpx.AsyncClient", _capturing_client(requests)))
            result = await indexer_routes._fetch_claude_code_models()
        ensure_mock.assert_awaited_once_with(REQUEST_PATH_WAIT_SECONDS)
        return result, requests

    async def test_expired_access_token_is_refreshed_before_the_catalog_fetch(self) -> None:
        # Regression: the stored access token had expired while the refresh token was still
        # valid, so the catalog request reported "not authenticated" instead of refreshing first.
        self._write_credentials(
            {"accessToken": "stale-access", "refreshToken": "refresh-token", "expiresAt": _PAST_MS, "refreshTokenExpiresAt": _FAR_FUTURE_MS}
        )

        async def refresh(_wait_timeout: float | None = None) -> ClaudeCodeTokenState:
            self._write_credentials(
                {
                    "accessToken": "fresh-access",
                    "refreshToken": "refresh-token",
                    "expiresAt": int(time.time() * 1000) + 3_600_000,
                    "refreshTokenExpiresAt": _FAR_FUTURE_MS,
                }
            )
            return ClaudeCodeTokenState.OK

        result, requests = await self._fetch(refresh)

        self.assertTrue(result.success, result.message)
        self.assertEqual(requests[0]["headers"].get("Authorization"), "Bearer fresh-access")

    async def test_expired_login_returns_the_reconnect_message_without_fetching(self) -> None:
        token_lookup = mock.AsyncMock(return_value=None)

        result, requests = await self._fetch(ClaudeCodeTokenState.EXPIRED, token_lookup)

        self.assertFalse(result.success)
        self.assertEqual(result.message, CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE)
        self.assertEqual(requests, [])
        token_lookup.assert_not_awaited()

    async def test_transient_refresh_without_a_token_asks_to_retry(self) -> None:
        result, requests = await self._fetch(ClaudeCodeTokenState.TRANSIENT, mock.AsyncMock(return_value=None))

        self.assertFalse(result.success)
        self.assertIn("temporarily failing", result.message)
        self.assertNotIn("not authenticated", result.message)
        self.assertEqual(requests, [])

    async def test_transient_refresh_with_a_usable_token_still_fetches(self) -> None:
        result, requests = await self._fetch(ClaudeCodeTokenState.TRANSIENT, mock.AsyncMock(return_value="usable-token"))

        self.assertTrue(result.success, result.message)
        self.assertEqual(requests[0]["headers"].get("Authorization"), "Bearer usable-token")

    async def test_not_applicable_falls_through_to_the_token_lookup(self) -> None:
        # Env token, missing credentials file, or macOS keychain hosts keep their existing path.
        token_lookup = mock.AsyncMock(return_value="keychain-token")

        result, requests = await self._fetch(ClaudeCodeTokenState.NOT_APPLICABLE, token_lookup)

        self.assertTrue(result.success, result.message)
        token_lookup.assert_awaited_once()
        self.assertEqual(requests[0]["headers"].get("Authorization"), "Bearer keychain-token")

    async def test_not_applicable_without_any_token_keeps_the_not_authenticated_message(self) -> None:
        result, requests = await self._fetch(ClaudeCodeTokenState.NOT_APPLICABLE, mock.AsyncMock(return_value=None))

        self.assertFalse(result.success)
        self.assertIn("Claude Code is not authenticated", result.message)
        self.assertEqual(requests, [])

    async def test_refresh_check_failure_falls_back_to_the_stored_token(self) -> None:
        result, requests = await self._fetch(RuntimeError("refresh check crashed"), mock.AsyncMock(return_value="stored-token"))

        self.assertTrue(result.success, result.message)
        self.assertEqual(requests[0]["headers"].get("Authorization"), "Bearer stored-token")
