import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from ragtime.desktop_mcp import McpConnectionConfig, McpConnections, McpTool


def config():
    return McpConnectionConfig.model_validate(
        {
            "name": "Example",
            "transport": "streamable_http",
            "url": "https://example.com/mcp",
            "auth": {"mode": "bearer", "token": "secret"},
        }
    )


def oauth_config():
    return McpConnectionConfig.model_validate(
        {
            "name": "Example",
            "transport": "streamable_http",
            "url": "https://example.com/mcp",
            "auth": {"mode": "oauth"},
        }
    )


def test_overlapping_oauth_calls_serialize_rotations(tmp_path, monkeypatch):
    connections = McpConnections(tmp_path)
    tool = McpTool(name="search", input_schema={})
    server = connections.save(oauth_config(), [tool], oauth={"tokens": {"refresh_token": "r0"}}, server_id=None, expected_revision=0)
    seen_refresh_tokens = []

    class RotatingFlow:
        def __init__(self, url, record, *, on_update=None):
            self.record = deepcopy(record)
            self._on_update = on_update

        async def start(self):
            current = self.record["tokens"]["refresh_token"]
            seen_refresh_tokens.append(current)
            await asyncio.sleep(0)
            self.record = {"tokens": {"refresh_token": f"{current}+"}}
            assert self._on_update is not None
            self._on_update(deepcopy(self.record))
            return None

        async def close(self):
            pass

    class Session:
        async def call_tool(self, name, arguments):
            return SimpleNamespace(model_dump=lambda **kwargs: {"content": []})

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session()

    async def run():
        return await asyncio.gather(
            connections.call(f"mcp:{server.id}:search", {}, admitted=lambda: True),
            connections.call(f"mcp:{server.id}:search", {}, admitted=lambda: True),
        )

    monkeypatch.setattr("ragtime.desktop_mcp.McpOAuthFlow", RotatingFlow)
    monkeypatch.setattr("ragtime.desktop_mcp.open_mcp_session", session)
    assert asyncio.run(run()) == [{"content": []}, {"content": []}]
    assert seen_refresh_tokens == ["r0", "r0+"]
    assert connections.saved(server.id)[1] == {"tokens": {"refresh_token": "r0++"}}
    assert connections.revision == 1


def test_save_oauth_rejects_stale_version_without_revoking_grants(tmp_path):
    connections = McpConnections(tmp_path)
    tool = McpTool(name="search", input_schema={})
    server = connections.save(oauth_config(), [tool], oauth={"tokens": {"refresh_token": "r0"}}, server_id=None, expected_revision=0)
    _, _, revision, version = connections.saved_with_oauth_version(server.id)
    with pytest.raises(ValueError):
        connections._save_oauth(server.id, revision, {"tokens": {}}, version + 1)
    connections._save_oauth(server.id, revision, {"tokens": {"refresh_token": "r1"}}, version)
    assert connections.revision == revision
    assert connections.saved_with_oauth_version(server.id)[3] == version + 1
    with pytest.raises(ValueError):
        connections._save_oauth(server.id, revision, {"tokens": {}}, version)


def test_save_redacts_and_revision_invalidates(tmp_path):
    connections = McpConnections(tmp_path)
    tool = McpTool(name="search", description="Search", input_schema={"type": "object"})
    server = connections.save(config(), [tool], oauth={}, server_id=None, expected_revision=0)
    assert '"secret"' not in server.model_dump_json()
    assert connections.choices() == {f"mcp:{server.id}:search": "Example: search"}
    assert connections.saved(server.id)[0].auth.token == "secret"
    with pytest.raises(ValueError):
        connections.save(config(), [tool], oauth={}, server_id=server.id, expected_revision=0)
    connections.remove(server.id)
    assert connections.choices() == {}


def test_call_rechecks_admission_after_result(tmp_path, monkeypatch):
    connections = McpConnections(tmp_path)
    tool = McpTool(name="search", description="", input_schema={})
    server = connections.save(config(), [tool], oauth={}, server_id=None, expected_revision=0)
    allowed = True

    class Session:
        async def call_tool(self, name, arguments):
            nonlocal allowed
            allowed = False
            return SimpleNamespace(model_dump=lambda **kwargs: {"content": []})

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session()

    monkeypatch.setattr("ragtime.desktop_mcp.open_mcp_session", session)
    with pytest.raises(ValueError):
        asyncio.run(connections.call(f"mcp:{server.id}:search", {}, admitted=lambda: allowed))


def test_probe_bounds_and_paginates(tmp_path, monkeypatch):
    connections = McpConnections(tmp_path)

    class Session:
        async def list_tools(self, cursor=None):
            tool = SimpleNamespace(name=cursor or "first", description=None, inputSchema={})
            return SimpleNamespace(tools=[tool], nextCursor="second" if cursor is None else None)

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session()

    monkeypatch.setattr("ragtime.desktop_mcp.open_mcp_session", session)
    assert [tool.name for tool in asyncio.run(connections.probe(config(), auth=None))] == ["first", "second"]


def test_call_checks_revision_and_close(tmp_path, monkeypatch):
    connections = McpConnections(tmp_path)
    tool = McpTool(name="search", input_schema={})
    server = connections.save(config(), [tool], oauth={}, server_id=None, expected_revision=0)

    class Session:
        async def call_tool(self, name, arguments):
            connections.remove(server.id)
            return SimpleNamespace(model_dump=lambda **kwargs: {"content": []})

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session()

    monkeypatch.setattr("ragtime.desktop_mcp.open_mcp_session", session)
    with pytest.raises(ValueError):
        asyncio.run(connections.call(f"mcp:{server.id}:search", {}, admitted=lambda: True))
    connections.close()
    with pytest.raises(ValueError):
        connections.list()


def test_call_returns_bounded_result_and_reloads_store(tmp_path, monkeypatch):
    connections = McpConnections(tmp_path)
    server = connections.save(config(), [McpTool(name="search")], oauth={}, server_id=None, expected_revision=0)
    connections = McpConnections(tmp_path)

    class Session:
        async def call_tool(self, name, arguments):
            assert (name, arguments) == ("search", {"query": "text"})
            return SimpleNamespace(model_dump=lambda **kwargs: {"content": [{"text": "result"}]})

    @asynccontextmanager
    async def session(transport, **kwargs):
        assert transport.headers == {"Authorization": "Bearer secret"}
        assert kwargs == {"auth": None}
        yield Session()

    monkeypatch.setattr("ragtime.desktop_mcp.open_mcp_session", session)
    result = asyncio.run(connections.call(f"mcp:{server.id}:search", {"query": "text"}, admitted=lambda: True))
    assert result == {"content": [{"text": "result"}]}
    with pytest.raises(ValueError):
        asyncio.run(connections.call(f"mcp:{server.id}:search", {"query": "x" * 300000}, admitted=lambda: True))


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pass@example.com/mcp",
        "https://example.com/mcp?token=private",
        "https://example.com/mcp#private",
    ],
)
def test_connection_rejects_urls_with_credential_containers(url):
    with pytest.raises(ValidationError):
        McpConnectionConfig(name="Example", transport="streamable_http", url=url)


def test_interactive_probe_has_longer_timeout_than_ordinary_probe(tmp_path, monkeypatch):
    connections = McpConnections(tmp_path)
    setup_timeouts = []
    monkeypatch.setattr("ragtime.desktop_mcp._TIMEOUT", 0.01)
    monkeypatch.setattr("ragtime.desktop_mcp._INTERACTIVE_TIMEOUT", 0.2, raising=False)

    class Session:
        async def list_tools(self, cursor=None):
            return SimpleNamespace(tools=[], nextCursor=None)

    @asynccontextmanager
    async def session(*args, **kwargs):
        setup_timeouts.append(kwargs.get("setup_timeout"))
        await asyncio.sleep(0.04)
        yield Session()

    monkeypatch.setattr("ragtime.desktop_mcp.open_mcp_session", session)
    with pytest.raises(ValueError):
        asyncio.run(connections.probe(config(), auth=None))
    data = config().model_dump()
    data["auth"] = {"mode": "oauth"}
    interactive = McpConnectionConfig.model_validate(data)
    with pytest.raises(ValueError):
        asyncio.run(connections.probe(interactive, auth=None))
    with pytest.raises(ValueError):
        asyncio.run(connections.probe(config(), auth=httpx.Auth()))
    assert asyncio.run(connections.probe(interactive, auth=httpx.Auth())) == []
    assert setup_timeouts == [None, None, None, 0.2]
