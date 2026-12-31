import os
import secrets
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
from fastapi import FastAPI
from fastapi.routing import APIRoute

from ragtime.core.profiles import LaunchContext


class DesktopToolRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def test_refresh_holds_selection_lock_and_mutation_fence(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"INDEX_DATA_PATH": directory}):
            from ragtime import desktop_models
            from ragtime.rag import components

            instance = Mock()
            instance.desktop_tools = MagicMock()

            async def load_configs():
                self.assertTrue(desktop_models.selection_lock.locked())
                return [{"id": "tool"}]

            async def create_agent():
                self.assertTrue(desktop_models.selection_lock.locked())

            instance._create_agent = AsyncMock(side_effect=create_agent)
            with patch.object(components, "get_tool_configs", side_effect=load_configs), patch.object(components, "invalidate_settings_cache") as invalidate:
                await components.RAGComponents.refresh_desktop_tool_configs(instance)

            self.assertEqual(instance._tool_configs, [{"id": "tool"}])
            invalidate.assert_called_once_with()
            instance.desktop_tools.mutation_fence.assert_called_once_with()
            instance.desktop_tools.mutation_fence.return_value.__enter__.assert_called_once()
            instance.desktop_tools.mutation_fence.return_value.__exit__.assert_called_once()

    async def test_candidate_rejects_undecryptable_tool_configs(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"INDEX_DATA_PATH": directory}):
            from ragtime import application  # inline-import: keep; use the test's temporary index path.

            app = Mock()
            app.state.folders.list_folders = AsyncMock()
            context = Mock()
            with (
                patch.object(application.repository, "list_tool_configs", new_callable=AsyncMock) as configs,
                patch.object(application, "encryption_key_mismatch_detected", return_value=True),
            ):
                with self.assertRaisesRegex(ValueError, "Cannot verify saved tool credentials"):
                    await application._validate_candidate(app, context)
            configs.assert_awaited_once_with()


PORT = 45134
NOT_ADMITTED_ROUTES = (
    "/indexes/docker/discover",
    "/indexes/remote-pairings",
    "/indexes/tools/t1/access",
    "/indexes/mcp-routes/r1/skills",
    "/indexes/tools/health/events",
)


@contextmanager
def _desktop_app(directory: str) -> Iterator[tuple[FastAPI, str]]:
    from ragtime import application  # inline-import: keep; the caller sets up the temporary index path.
    from ragtime.skills import routes as skill_routes  # inline-import: keep; use the same test environment as the app.

    profile = Path(directory) / "profile"
    payload = Path(directory) / "payload"
    profile.mkdir()
    payload.mkdir()
    token = secrets.token_urlsafe(32)
    context = LaunchContext(1, profile, payload, token, secrets.token_urlsafe(32), secrets.token_urlsafe(32), profile / "launch.crt", profile / "launch.key")
    with patch.object(application, "desktop_launch", return_value=context), patch.object(skill_routes, "desktop_launch", return_value=context):
        app = application.create_desktop_app(context, PORT)
    app.state.desktop_owner = Mock(id="owner-1", role="user")
    app.state.desktop_tools = Mock()
    app.state.pending_activation = False
    app.state.quiescing = False
    yield app, token


def _client(app: FastAPI, token: str | None) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=f"https://127.0.0.1:{PORT}",
        headers=headers,
        trust_env=False,
    )


class DesktopToolRouteAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_desktop_skill_proposals_are_empty_for_owned_tool(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"INDEX_DATA_PATH": directory}))
        from ragtime import application  # inline-import: keep; use the test's temporary index path.
        from ragtime.skills import routes  # inline-import: keep; use the same test environment as the app.

        self.assertIn(("GET", "/indexes/tools/{tool_id}/skill-proposals"), application._SKILL_ROUTES)
        with (
            patch.object(routes, "desktop_launch", return_value=object()),
            patch.object(routes, "_list_owned", new_callable=AsyncMock, return_value=[]) as owned,
            patch.object(routes.proposal_repository, "list_proposals", new_callable=AsyncMock) as proposals,
        ):
            self.assertEqual(await routes.list_tool_skill_proposals("tool"), [])
            owned.assert_awaited_once_with("tool", "tool")
            proposals.assert_not_awaited()

    async def test_admits_exactly_the_tool_and_skill_routes(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"INDEX_DATA_PATH": directory}), _desktop_app(directory) as (app, _token):
            from ragtime import application  # inline-import: keep; use the test's temporary index path.

            included = [router for route in app.routes if (router := getattr(route, "original_router", None)) is not None]
            mounted = {
                (method, route.path) for router in included for route in router.routes if isinstance(route, APIRoute) for method in route.methods or set()
            }

            self.assertLessEqual(application._TOOL_ROUTES | application._SKILL_ROUTES, mounted)

    async def test_server_only_routes_are_not_mounted(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"INDEX_DATA_PATH": directory}), _desktop_app(directory) as (app, token):
            async with _client(app, token) as client:
                for path in NOT_ADMITTED_ROUTES:
                    with self.subTest(path=path):
                        self.assertEqual((await client.get(path)).status_code, 404)

    async def test_admin_guarded_routes_admit_desktop_owner_and_reject_missing_token(self):
        from ragtime.indexer import repository as indexer_repository

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"INDEX_DATA_PATH": directory}), _desktop_app(directory) as (app, token):
            from ragtime.skills import routes as skill_routes  # inline-import: keep; use the same test environment as the app.

            with (
                patch.object(indexer_repository.repository, "list_tool_configs", AsyncMock(return_value=[])),
                patch.object(indexer_repository.repository, "list_tool_groups", AsyncMock(return_value=[])),
                patch.object(skill_routes.repository, "instruction_skill_summary", AsyncMock(return_value={"tools": 0})),
                patch.object(skill_routes, "desktop_launch", return_value=object()),
            ):
                async with _client(app, token) as client:
                    self.assertEqual((await client.get("/indexes/tools")).status_code, 200)
                    self.assertEqual((await client.get("/indexes/tool-groups")).status_code, 200)
                    self.assertEqual((await client.get("/indexes/skills/summary")).status_code, 200)
                async with _client(app, None) as anonymous:
                    self.assertEqual((await anonymous.get("/indexes/tools")).status_code, 401)
