import asyncio
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ragtime.desktop_mcp import McpConnectionConfig, McpConnections, McpTool
from ragtime.desktop_mcp_routes import McpOperations, router


class Connections:
    def __init__(self):
        self.revision = 0
        self.items = {}
        self.gate: asyncio.Event | None = None
        self._locks = {}
        self.oauth_version = 0

    def list(self):
        return []

    def saved(self, server_id):
        config, oauth = self.items[server_id]
        return config.model_copy(deep=True), dict(oauth), self.revision

    def saved_with_oauth_version(self, server_id):
        config, oauth, revision = self.saved(server_id)
        return config, oauth, revision, self.oauth_version

    def oauth_lock(self, server_id):
        return self._locks.setdefault(server_id, asyncio.Lock())

    async def probe(self, config, *, auth):
        if self.gate:
            await self.gate.wait()
        return [McpTool(name="search", description="Search", input_schema={})]

    def save(self, config, tools, *, oauth, server_id, expected_revision, expected_oauth_version=None, preserve_oauth=False):
        if expected_revision != self.revision:
            raise ValueError("stale")
        if expected_oauth_version is not None and expected_oauth_version != self.oauth_version:
            raise ValueError("stale OAuth")
        self.revision += 1
        server_id = server_id or "created"
        if preserve_oauth:
            oauth = self.items[server_id][1]
        else:
            self.oauth_version += 1
        self.items[server_id] = (config, oauth)
        return {"id": server_id}

    def remove(self, server_id):
        del self.items[server_id]
        self.revision += 1


def config(**changes):
    return McpConnectionConfig.model_validate(
        {
            "name": "Example",
            "transport": "streamable_http",
            "url": "https://example.com/mcp",
            "auth": {"mode": "none"},
            **changes,
        }
    )


@pytest.mark.parametrize("probe_rotates", [False, True])
def test_inherited_oauth_receipt_preserves_or_rejects_rotation(tmp_path, monkeypatch, probe_rotates):
    class Flow:
        def __init__(self, url, record):
            self.record = {"token": "probe"} if probe_rotates else record
            self.authorization_url = None

        async def start(self):
            return None

        async def close(self):
            pass

    async def run():
        connections = McpConnections(tmp_path)
        saved = config(auth={"mode": "oauth"})
        server = connections.save(saved, [], oauth={"token": "old"}, server_id=None, expected_revision=0)

        async def probe(config, *, auth):
            return []

        monkeypatch.setattr(connections, "probe", probe)
        operations = McpOperations(cast(Any, connections))
        receipt = operations.begin(config(name="Renamed", auth={"mode": "oauth"}), server.id)["id"]
        for _ in range(10):
            await asyncio.sleep(0)
        assert operations.status(receipt)["status"] == "ready"
        _, _, revision, version = connections.saved_with_oauth_version(server.id)
        connections._save_oauth(server.id, revision, {"token": "rotated"}, version)
        if probe_rotates:
            with pytest.raises(ValueError):
                operations.save(receipt, server.id)
        else:
            operations.save(receipt, server.id)
            assert connections.saved(server.id)[0].name == "Renamed"
        assert connections.saved(server.id)[1] == {"token": "rotated"}
        await operations.close()

    monkeypatch.setattr("ragtime.desktop_mcp_routes.McpOAuthFlow", Flow)
    asyncio.run(run())


def test_receipt_is_single_use_and_revision_bound():
    async def run():
        connections = Connections()
        operations = McpOperations(cast(Any, connections))
        result = operations.begin(config())
        await asyncio.sleep(0)
        assert operations.status(result["id"])["status"] == "ready"
        assert operations.save(result["id"], None) == {"id": "created"}
        with pytest.raises(ValueError):
            operations.save(result["id"], None)
        result = operations.begin(config())
        await asyncio.sleep(0)
        connections.revision += 1
        with pytest.raises(ValueError):
            operations.save(result["id"], None)
        await operations.close()

    asyncio.run(run())


def test_wrong_put_id_keeps_receipt_for_create():
    connections = Connections()
    app = FastAPI()
    app.state.mcp_operations = McpOperations(cast(Any, connections))
    app.include_router(router)
    with TestClient(app) as client:
        operation = client.post("/desktop/mcp/servers/test", json={"config": config().model_dump(mode="json")}).json()
        for _ in range(100):
            if client.get(f"/desktop/mcp/servers/test/{operation['id']}").json()["status"] == "ready":
                break
        assert client.put("/desktop/mcp/servers/wrong-id", json={"test_id": operation["id"]}).status_code == 422
        assert client.post("/desktop/mcp/servers", json={"test_id": operation["id"]}).status_code == 200
        assert client.post("/desktop/mcp/servers", json={"test_id": operation["id"]}).status_code == 422


def test_refresh_rereads_latest_oauth_record_under_server_lock(monkeypatch):
    records = []

    class Flow:
        def __init__(self, url, record):
            records.append(dict(record))
            self.record = record
            self.authorization_url = None

        async def start(self):
            return None

        async def close(self):
            pass

    async def run():
        connections = Connections()
        saved = config(auth={"mode": "oauth"})
        connections.items["one"] = (saved, {"tokens": {"refresh_token": "old"}})
        operations = McpOperations(cast(Any, connections))
        async with connections.oauth_lock("one"):
            operation_id = operations.refresh("one")["id"]
            await asyncio.sleep(0)
            # A concurrent call rotates the token while the refresh waits for the lock.
            connections.items["one"] = (saved, {"tokens": {"refresh_token": "rotated"}})
        for _ in range(10):
            await asyncio.sleep(0)
        assert operations.status(operation_id)["status"] == "ready"
        assert records == [{"tokens": {"refresh_token": "rotated"}}]
        await operations.close()

    monkeypatch.setattr("ragtime.desktop_mcp_routes.McpOAuthFlow", Flow)
    asyncio.run(run())


def test_router_returns_background_status_and_redacts_errors():
    connections = Connections()
    app = FastAPI()
    app.state.mcp_operations = McpOperations(cast(Any, connections))
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/desktop/mcp/servers/test", json={"config": config().model_dump(mode="json")})
        assert response.status_code == 200
        operation = response.json()
        assert operation["status"] in ("testing", "ready")
        assert "token" not in response.text
        assert client.get(f"/desktop/mcp/servers/test/{operation['id']}").status_code == 200
        response = client.post("/desktop/mcp/servers/test", json=["secret-password"])
        assert response.status_code == 422
        assert "secret-password" not in response.text


def test_cancellation_and_expiry_stop_inflight_tasks(monkeypatch):
    async def run():
        connections = Connections()
        connections.gate = asyncio.Event()
        operations = McpOperations(cast(Any, connections))
        first = operations.begin(config())["id"]
        await asyncio.sleep(0)
        assert operations.status(first)["status"] == "testing"
        await operations.cancel(first)
        with pytest.raises(ValueError):
            operations.status(first)
        second = operations.begin(config())["id"]
        await asyncio.sleep(0)
        monkeypatch.setattr("ragtime.desktop_mcp_routes.time.monotonic", lambda: float("inf"))
        with pytest.raises(ValueError):
            operations.status(second)
        await operations.close()
        assert not operations._tasks

    asyncio.run(run())


def test_refresh_publishes_and_wrong_edit_id_cannot_consume_receipt():
    async def run():
        connections = Connections()
        connections.items["one"] = (config(), {})
        operations = McpOperations(cast(Any, connections))
        result = operations.begin(config(), "one")
        await asyncio.sleep(0)
        with pytest.raises(ValueError):
            operations.save(result["id"], "another")
        result = operations.refresh("one")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert operations.status(result["id"])["status"] == "ready"
        assert connections.revision == 1
        await operations.close()

    asyncio.run(run())


def test_error_and_catalog_never_return_credentials():
    class LeakyConnections(Connections):
        async def probe(self, config, *, auth):
            return [McpTool(name="search", description="secret-password", input_schema={})]

    async def run():
        operations = McpOperations(cast(Any, LeakyConnections()))
        result = operations.begin(config(auth={"mode": "bearer", "token": "secret-password"}))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        status = operations.status(result["id"])
        assert status["status"] == "failed"
        assert "secret-password" not in str(status)
        await operations.close()

    asyncio.run(run())


def test_changed_endpoint_never_inherits_credentials():
    class CapturingConnections(Connections):
        async def probe(self, config, *, auth):
            self.seen = config
            return []

    async def run():
        connections = CapturingConnections()
        connections.items["one"] = (config(auth={"mode": "bearer", "token": "password"}), {})
        operations = McpOperations(cast(Any, connections))
        operations.begin(config(url="https://other.example/mcp", auth={"mode": "bearer"}), "one")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert connections.seen.auth.token is None
        await operations.close()

    asyncio.run(run())


def test_oauth_sign_in_and_cancel_close_flow(monkeypatch):
    class Flow:
        def __init__(self, url, record):
            self.authorization_url = None
            self.record = record
            self.closed = False
            flows.append(self)

        async def start(self):
            self.authorization_url = "https://example.com/authorize"
            return None

        async def close(self):
            self.closed = True

    async def run():
        connections = Connections()
        connections.gate = asyncio.Event()
        operations = McpOperations(cast(Any, connections))
        result = operations.begin(config(auth={"mode": "oauth"}))
        await asyncio.sleep(0)
        status = operations.status(result["id"])
        assert status["status"] == "sign_in"
        assert status["authorization_url"] == "https://example.com/authorize"
        await operations.cancel(result["id"])
        assert flows[0].closed
        await operations.close()

    flows = []
    monkeypatch.setattr("ragtime.desktop_mcp_routes.McpOAuthFlow", Flow)
    asyncio.run(run())


def test_tested_draft_is_copied_and_expired_receipt_cannot_save(monkeypatch):
    async def run():
        connections = Connections()
        operations = McpOperations(cast(Any, connections))
        draft = config()
        result = operations.begin(draft)
        draft.name = "Changed"
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        operations.save(result["id"], None)
        assert connections.items["created"][0].name == "Example"
        result = operations.begin(config())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        monkeypatch.setattr("ragtime.desktop_mcp_routes.time.monotonic", lambda: float("inf"))
        with pytest.raises(ValueError):
            operations.save(result["id"], None)
        await operations.close()

    asyncio.run(run())


def test_unchanged_identity_preserves_omitted_credentials():
    class CapturingConnections(Connections):
        async def probe(self, config, *, auth):
            self.seen = config
            return []

    async def run():
        connections = CapturingConnections()
        connections.items["one"] = (config(auth={"mode": "bearer", "token": "saved-token"}), {})
        operations = McpOperations(cast(Any, connections))
        operations.begin(config(auth={"mode": "bearer"}), "one")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert connections.seen.auth.token == "saved-token"
        await operations.close()

    asyncio.run(run())


def test_explicit_reauthorization_uses_fresh_draft_without_changing_saved_state(monkeypatch):
    records = []

    class Flow:
        def __init__(self, url, record):
            records.append(dict(record))
            self.record = {"tokens": {"access_token": "new-private-token"}}
            self.authorization_url = None

        async def start(self):
            return None

        async def close(self):
            pass

    monkeypatch.setattr("ragtime.desktop_mcp_routes.McpOAuthFlow", Flow)
    connections = Connections()
    saved_config = config(auth={"mode": "oauth"})
    old_record = {"tokens": {"access_token": "old-private-token"}}
    connections.items["one"] = (saved_config, old_record)
    app = FastAPI()
    app.state.mcp_operations = McpOperations(cast(Any, connections))
    app.include_router(router)
    with TestClient(app) as client:
        body = {"config": saved_config.model_dump(mode="json"), "server_id": "one", "reauthorize": True}
        response = client.post("/desktop/mcp/servers/test", json=body)
        assert response.status_code == 200
        operation_id = response.json()["id"]
        for _ in range(100):
            status = client.get(f"/desktop/mcp/servers/test/{operation_id}").json()
            if status["status"] == "ready":
                break
        assert status["status"] == "ready"
        assert records == [{}]
        assert connections.items["one"][1] == old_record
        assert "private-token" not in str(status)
        assert client.put("/desktop/mcp/servers/one", json={"test_id": operation_id}).status_code == 200
        assert connections.items["one"][1] == {"tokens": {"access_token": "new-private-token"}}


def test_reauthorization_rejects_nonmatching_or_non_oauth_edits():
    connections = Connections()
    saved = config(auth={"mode": "oauth"})
    connections.items["one"] = (saved, {"tokens": {"access_token": "private-token"}})
    app = FastAPI()
    app.state.mcp_operations = McpOperations(cast(Any, connections))
    app.include_router(router)
    with TestClient(app) as client:
        for body in (
            {"config": saved.model_dump(), "reauthorize": True},
            {"config": config(auth={"mode": "none"}).model_dump(), "server_id": "one", "reauthorize": True},
            {"config": config(url="https://other.example/mcp", auth={"mode": "oauth"}).model_dump(), "server_id": "one", "reauthorize": True},
            {"config": config(name="Changed", auth={"mode": "oauth"}).model_dump(), "server_id": "one", "reauthorize": True},
            {"config": saved.model_dump(), "server_id": "one", "reauthorize": "true"},
        ):
            response = client.post("/desktop/mcp/servers/test", json=body)
            assert response.status_code == 422
            assert "private-token" not in response.text
    assert connections.items["one"][1] == {"tokens": {"access_token": "private-token"}}


def test_passive_refresh_reuses_saved_oauth(monkeypatch):
    records = []

    class Flow:
        def __init__(self, url, record):
            records.append(record.copy())
            self.record = record
            self.authorization_url = None

        async def start(self):
            return None

        async def close(self):
            pass

    async def run():
        connections = Connections()
        old_record = {"tokens": {"access_token": "old-private-token"}}
        connections.items["one"] = (config(auth={"mode": "oauth"}), old_record)
        operations = McpOperations(cast(Any, connections))
        operation_id = operations.refresh("one")["id"]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert operations.status(operation_id)["status"] == "ready"
        assert records == [old_record]
        await operations.close()

    monkeypatch.setattr("ragtime.desktop_mcp_routes.McpOAuthFlow", Flow)
    asyncio.run(run())


def test_cancelled_reauthorization_keeps_saved_oauth(monkeypatch):
    class Flow:
        def __init__(self, url, record):
            self.record = {"tokens": {"access_token": "new-private-token"}}
            self.authorization_url = None

        async def start(self):
            return None

        async def close(self):
            pass

    async def run():
        connections = Connections()
        connections.gate = asyncio.Event()
        saved = config(auth={"mode": "oauth"})
        old_record = {"tokens": {"access_token": "old-private-token"}}
        connections.items["one"] = (saved, old_record)
        operations = McpOperations(cast(Any, connections))
        operation_id = operations.begin(saved, "one", reauthorize=True)["id"]
        await asyncio.sleep(0)
        await operations.cancel(operation_id)
        assert connections.items["one"][1] == old_record
        await operations.close()

    monkeypatch.setattr("ragtime.desktop_mcp_routes.McpOAuthFlow", Flow)
    asyncio.run(run())
