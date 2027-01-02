"""Prove desktop MCP routes compose into the profile-scoped application lifecycle."""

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
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
PORT = 45131
SECRET = "synthetic-mcp-bearer-value"


class DesktopMcpApplicationTests(unittest.TestCase):
    def test_profile_scoped_mcp_routes_and_shutdown_compose_into_the_desktop_app(self) -> None:
        with tempfile.TemporaryDirectory(prefix="desktop-mcp-app-") as directory:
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
async def _startup(app) -> AsyncIterator[None]:
    from ragtime.indexer.repository import repository  # inline-import: keep
    from ragtime.rag import rag  # inline-import: keep

    @asynccontextmanager
    async def database() -> AsyncIterator[None]:
        yield

    settings = Mock(llm_provider="ollama", openai_compatible_api_key=None)
    with (
        patch("ragtime.application.db_lifespan", database),
        patch("ragtime.application._initialize_owner", AsyncMock(return_value=Mock(id="owner-1"))),
        patch("ragtime.application.DesktopFolders", Mock(return_value=Mock(close=AsyncMock()))),
        patch("ragtime.application.saved_device", Mock(return_value=None)),
        patch("ragtime.application._start_maintenance", AsyncMock()),
        patch.object(repository, "get_settings", AsyncMock(return_value=settings)),
        patch.object(rag, "initialize", AsyncMock()),
    ):
        async with app.router.lifespan_context(app):
            yield


async def _routes_and_storage(app, context, profile: Path) -> None:
    import httpx  # inline-import: keep

    from ragtime.desktop_mcp import McpAuth, McpConnectionConfig, McpTool  # inline-import: keep

    headers = {"Authorization": f"Bearer {context.launch_token}"}
    async with (
        _startup(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=f"https://127.0.0.1:{PORT}", headers=headers, trust_env=False) as client,
    ):
        assert "mcp" in (await client.get("/desktop/profile")).json()["capabilities"]
        paths = app.openapi()["paths"]
        assert "/desktop/paired-servers" in paths and "/desktop/mcp/servers" in paths and "/desktop/mcp/servers/{server_id}" in paths
        assert not any(path.startswith("/mcp") for path in paths)
        assert (await client.get("/desktop/mcp/servers")).json() == []
        assert app.state.desktop_tools.mcp is app.state.mcp_operations.connections

        assert (await client.get("/desktop/mcp/servers", headers={"Authorization": "Bearer outdated"})).status_code == 401
        assert (await client.get("/desktop/mcp/servers", headers={"Origin": "https://office.example"})).status_code == 403
        assert (await client.get("/desktop/mcp/servers?workspace_id=fixture")).status_code == 400

        connections = app.state.mcp_operations.connections
        connections.save(
            McpConnectionConfig(
                name="Synthetic",
                transport="streamable_http",
                url="https://mcp.example.test/mcp",
                auth=McpAuth(mode="bearer", token=SECRET),
            ),
            [McpTool(name="lookup", description="Synthetic lookup", input_schema={"type": "object"})],
            oauth={},
            server_id=None,
            expected_revision=connections.revision,
        )
        assert (profile / "mcp-connections.json").is_file()
        listing = await client.get("/desktop/mcp/servers")
        assert listing.status_code == 200
        [server] = listing.json()
        assert server["name"] == "Synthetic" and server["has_secrets"] is True
        assert server["tools"][0]["name"] == "lookup"
        assert SECRET not in listing.text
        assert (await client.delete(f"/desktop/mcp/servers/{server['id']}")).status_code == 200
        assert (await client.get("/desktop/mcp/servers")).json() == []


async def _shutdown_drains_operations_first(context) -> None:
    from ragtime.application import create_desktop_app  # inline-import: keep
    from ragtime.desktop_mcp import McpConnectionConfig, McpConnections  # inline-import: keep

    events: list[str] = []
    checks: list[bool] = []
    original_close = McpConnections.close

    async def hang(self, config, **kwargs) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    def close_after_drain(self) -> None:
        checks.append(events == ["cancelled"])
        original_close(self)

    with patch.object(McpConnections, "probe", hang), patch.object(McpConnections, "close", close_after_drain):
        app = create_desktop_app(context, PORT)
        async with _startup(app):
            operations = app.state.mcp_operations
            operations.begin(McpConnectionConfig(name="Pending", transport="streamable_http", url="https://mcp.example.test/mcp"))
            await asyncio.sleep(0)
            assert len(operations._tasks) == 1
    assert events == ["cancelled"], events
    assert checks == [True], checks
    assert app.state.mcp_operations._closed


async def _main() -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep

    with tempfile.TemporaryDirectory(prefix="desktop-mcp-profile-") as directory:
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
        from ragtime.application import create_desktop_app  # inline-import: keep

        await _routes_and_storage(create_desktop_app(context, PORT), context, profile)
        await _shutdown_drains_operations_first(context)


if __name__ == "__main__":
    asyncio.run(_main())
