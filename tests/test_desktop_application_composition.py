"""Prove the desktop agent, device sign-in and Claude sign-in routers compose into the app lifecycle."""

from __future__ import annotations

import asyncio
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
PORT = 45133
SETTINGS = {
    "max_iterations": 10,
    "max_tool_output_chars": 1000,
    "scratchpad_window_size": 5,
    "tool_skills_enabled": False,
}


class DesktopApplicationCompositionTests(unittest.TestCase):
    def test_auth_and_agent_routes_compose_with_launch_gates_and_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="desktop-composition-") as directory:
            pythonpath = os.pathsep.join(path for path in (str(ROOT), os.environ.get("PYTHONPATH", "")) if path)
            env = dict(os.environ, PYTHONPATH=pythonpath, INDEX_DATA_PATH=str(Path(directory) / "index-data"))
            flags = ["-I"] if sys.flags.isolated else []
            result = subprocess.run(
                [sys.executable, *flags, "-B", str(Path(__file__).resolve())],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=110,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-4000:])


@asynccontextmanager
async def _startup(app: Any, events: list[str], *, startup_error: Exception | None = None) -> AsyncIterator[None]:
    from ragtime.indexer.background_tasks import background_task_service  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep
    from ragtime.rag import rag  # inline-import: keep

    @asynccontextmanager
    async def database() -> AsyncIterator[None]:
        try:
            yield
        finally:
            events.append("db-close")

    async def folders_close() -> None:
        events.append("folders-close")

    async def rag_initialize() -> None:
        events.append("rag-init")
        if startup_error is not None:
            raise startup_error

    async def chat_stop() -> None:
        events.append("chat-stop")

    settings = Mock(llm_provider="ollama", openai_compatible_api_key=None, **SETTINGS)
    with (
        patch("ragtime.application.db_lifespan", database),
        patch("ragtime.application._initialize_owner", AsyncMock(return_value=Mock(id="owner-1"))),
        patch("ragtime.application.DesktopFolders", Mock(return_value=Mock(close=folders_close))),
        patch("ragtime.application.saved_device", Mock(return_value=None)),
        patch("ragtime.application._start_maintenance", AsyncMock()),
        patch.object(repository, "get_settings", AsyncMock(return_value=settings)),
        patch.object(repository, "update_settings", AsyncMock()) as update_settings,
        patch.object(rag, "initialize", rag_initialize),
        patch.object(background_task_service, "stop", chat_stop),
    ):
        app.state.update_settings = update_settings
        async with app.router.lifespan_context(app):
            yield


def _client(app: Any, token: str | None):
    import httpx  # inline-import: keep

    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=f"https://127.0.0.1:{PORT}",
        headers=headers,
        trust_env=False,
    )


async def _routes_shadowing_and_gates(context: Any) -> None:
    from ragtime.application import create_desktop_app  # inline-import: keep
    from ragtime.desktop_device_auth import DesktopDeviceAuth  # inline-import: keep

    app = create_desktop_app(context, PORT)
    device_status = AsyncMock(return_value={"connected": False, "base_url": "https://api.githubcopilot.com"})
    spawn = AssertionError("no CLI spawn in composition tests")
    with (
        patch.object(DesktopDeviceAuth, "status", device_status),
        patch("asyncio.create_subprocess_exec", side_effect=spawn),
        patch("subprocess.Popen", side_effect=spawn),
        patch("ragtime.desktop_git_sources.resolve_git_executable", Mock(return_value=(None, False))),
    ):
        async with _startup(app, []):
            async with _client(app, context.launch_token) as client:
                from ragtime.core.model_providers import LLM_PROVIDER_NAMES  # inline-import: keep

                profile = await client.get("/desktop/profile")
                assert profile.status_code == 200
                assert profile.json()["providers"] == list(LLM_PROVIDER_NAMES)
                assert len(profile.json()["providers"]) == 11
                assert "mcp" in profile.json()["capabilities"]
                # Claude's fixed-path status answers before the generic device router could 404 it.
                claude = await client.get("/desktop/provider-auth/claude_code/status")
                assert claude.status_code == 200, claude.text
                assert claude.json()["installed"] is False and "base_url" not in claude.json()
                assert (await client.post("/desktop/provider-auth/claude_code/start")).status_code == 409
                assert (await client.put("/desktop/provider-auth/claude_code/executable", json={"path": "relative/claude"})).status_code == 400
                assert (await client.get("/desktop/provider-auth/unknown/status")).status_code == 404

                copilot = await client.get("/desktop/provider-auth/github_copilot/status")
                assert copilot.status_code == 200 and copilot.json()["connected"] is False
                assert (await client.get("/desktop/provider-auth/openai_codex/status")).status_code == 200
                device_status.assert_awaited()

                agent = await client.get("/desktop/agent-settings")
                assert agent.status_code == 200 and agent.json() == SETTINGS
                assert (await client.put("/desktop/agent-settings", json={**SETTINGS, "extra": 1})).status_code == 422
                assert (await client.put("/desktop/agent-settings", json={**SETTINGS, "max_iterations": 0})).status_code == 422
                assert (await client.put("/desktop/agent-settings", json={**SETTINGS, "tool_skills_enabled": "yes"})).status_code == 422
                saved = {**SETTINGS, "max_iterations": 12, "tool_skills_enabled": True}
                assert (await client.put("/desktop/agent-settings", json=saved)).json() == saved
                app.state.update_settings.assert_awaited_once_with(saved)

                # Git sources: local fixtures stay refused in the product app, and the routers answer without spawning git.
                assert app.state.git_sources._allow_local_fixture is False
                git_status = await client.get("/desktop/git")
                assert git_status.status_code == 200 and git_status.json()["git_available"] is False

                # Launch gates: private boundary, activation and quiescing all apply to the new prefixes.
                async with _client(app, None) as anonymous:
                    assert (await anonymous.get("/desktop/agent-settings")).status_code == 401
                    assert (await anonymous.get("/desktop/provider-auth/claude_code/status")).status_code == 401
                    assert (await anonymous.get("/desktop/git")).status_code == 401
                    assert (await anonymous.post("/desktop/indexer/drafts/draft-1/analyze", json={})).status_code == 401
                    assert (await anonymous.delete("/desktop/indexer/git-drafts/draft-1")).status_code == 401
                foreign = {"Origin": "https://office.example"}
                assert (await client.get("/desktop/provider-auth/claude_code/status", headers=foreign)).status_code == 403
                assert (await client.get("/desktop/git", headers=foreign)).status_code == 403
                assert (await client.post("/desktop/indexer/drafts/draft-1/analyze", json={}, headers=foreign)).status_code == 403
                assert (await client.delete("/desktop/indexer/git-drafts/draft-1", headers=foreign)).status_code == 403
                app.state.pending_activation = True
                assert (await client.get("/desktop/agent-settings")).status_code == 409
                assert (await client.get("/desktop/provider-auth/claude_code/status")).status_code == 409
                assert (await client.get("/desktop/git")).status_code == 409
                assert (await client.post("/desktop/indexer/drafts/draft-1/analyze", json={})).status_code == 409
                app.state.pending_activation = False
                app.state.quiescing = True
                assert (await client.put("/desktop/agent-settings", json=saved)).status_code == 409
                assert (await client.post("/desktop/indexer/drafts/draft-1/analyze", json={})).status_code == 409
                assert (await client.delete("/desktop/indexer/git-drafts/draft-1")).status_code == 409
                app.state.quiescing = False
                assert (await client.get("/desktop/provider-auth/claude_code/status")).status_code == 200


def _stub_claude(events: list[str], created: list[Any]) -> type:
    from ragtime.desktop_claude_auth import ClaudeCodeAuthStatus  # inline-import: keep

    class StubClaude:
        def __init__(self, profile_root: Path) -> None:
            events.append("claude-init")
            self.profile_root = profile_root
            created.append(self)

        async def status(self) -> ClaudeCodeAuthStatus:
            return ClaudeCodeAuthStatus(connected=False, installed=False, has_oauth_token=False, has_cli_auth=False)

        async def close(self) -> None:
            events.append("claude-close")

    return StubClaude


async def _lifecycle(context: Any) -> None:
    from ragtime.application import create_desktop_app  # inline-import: keep
    from ragtime.desktop_device_auth import DesktopDeviceAuth  # inline-import: keep
    from ragtime.desktop_git_sources import DesktopGitSources  # inline-import: keep

    events: list[str] = []
    created: list[Any] = []
    original_device_close = DesktopDeviceAuth.close
    original_git_close = DesktopGitSources.close

    async def device_close(self: DesktopDeviceAuth) -> None:
        events.append("device-close")
        await original_device_close(self)

    async def git_close(self: DesktopGitSources) -> None:
        events.append("git-close")
        await original_git_close(self)

    with (
        patch("ragtime.application.DesktopClaudeAuth", _stub_claude(events, created)),
        patch.object(DesktopDeviceAuth, "close", device_close),
        patch.object(DesktopGitSources, "close", git_close),
    ):
        app = create_desktop_app(context, PORT)
        async with _startup(app, events):
            # The Claude service exists, and is registered, before startup resolution runs.
            assert events[:2] == ["claude-init", "rag-init"], events
            assert app.state.claude_code_auth is created[0]
            assert isinstance(app.state.desktop_device_auth, DesktopDeviceAuth) and not app.state.desktop_device_auth.closed
        assert app.state.desktop_device_auth.closed
    # Retirement: chats stop first, then sign-ins, then the profile store, then the database.
    assert events.index("chat-stop") < events.index("device-close") < events.index("claude-close")
    assert events.index("claude-close") < events.index("git-close") < events.index("folders-close") < events.index("db-close")
    assert events.count("claude-close") == 1
    assert events.count("git-close") == 1


async def _startup_failure(context: Any) -> None:
    from ragtime.application import create_desktop_app  # inline-import: keep

    events: list[str] = []
    created: list[Any] = []
    with patch("ragtime.application.DesktopClaudeAuth", _stub_claude(events, created)):
        app = create_desktop_app(context, PORT)
        try:
            async with _startup(app, events, startup_error=RuntimeError("fixture startup failure")):
                raise AssertionError("startup must not complete")
        except RuntimeError as error:
            assert str(error) == "fixture startup failure"
    # A failed startup still retires the Claude service before the profile store and database close.
    assert events.index("rag-init") < events.index("claude-close") < events.index("folders-close") < events.index("db-close"), events


async def _main() -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep

    with tempfile.TemporaryDirectory(prefix="desktop-composition-profile-") as directory:
        root = Path(directory).resolve()
        profile = root / "profile"
        payload = root / "payload"
        profile.mkdir()
        payload.mkdir()
        context = LaunchContext(
            1,
            profile,
            payload,
            secrets.token_urlsafe(32),
            secrets.token_urlsafe(32),
            secrets.token_urlsafe(32),
            profile / "launch.crt",
            profile / "launch.key",
        )
        select_desktop_profile(context)
        set_desktop_database_url("postgresql://fixture@127.0.0.1:9/ragtime")
        await _routes_shadowing_and_gates(context)
        await _lifecycle(context)
        await _startup_failure(context)


if __name__ == "__main__":
    asyncio.run(_main())
