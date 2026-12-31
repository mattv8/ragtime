"""Tests for the paired Desktop hosted catalog and live event stream."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

from ragtime.core.tool_access import AccessSubject
from ragtime.desktop_pairing import catalog, routes
from ragtime.desktop_pairing.auth import DefaultRouteFilterConstraint, PairedPrincipal, authenticate_paired_desktop
from ragtime.indexer.tool_health import ToolHealthCheckResult, ToolHeartbeatStatus

PG_ID = "11111111-1111-4111-8111-111111111111"
PG_RO_ID = "22222222-2222-4222-8222-222222222222"
PDM_ID = "33333333-3333-4333-8333-333333333333"
SW_ID = "44444444-4444-4444-8444-444444444444"
FS_ID = "55555555-5555-4555-8555-555555555555"
GROUP_ID = "66666666-6666-4666-8666-666666666666"
INDEX_ID = "77777777-7777-4777-8777-777777777777"


class FakeMonitor:
    def __init__(self, statuses: dict[str, ToolHeartbeatStatus], stale: set[str] | None = None) -> None:
        self.statuses = statuses
        self.stale = stale or set()

    def get_status(self, tool_id: str | None) -> ToolHeartbeatStatus | None:
        return self.statuses.get(tool_id or "")

    def is_status_fresh(self, status: ToolHeartbeatStatus | None, *, now: datetime | None = None) -> bool:
        return status is not None and status.tool_id not in self.stale

    async def subscribe(self) -> asyncio.Queue[ToolHealthCheckResult]:
        return asyncio.Queue()

    async def unsubscribe(self, queue: asyncio.Queue[ToolHealthCheckResult]) -> None:
        return None


class _MonitorProxy:
    """Delegates to whichever FakeMonitor the fixture currently holds."""

    def __init__(self, state: SimpleNamespace) -> None:
        self._state = state

    def __getattr__(self, name: str) -> Any:
        return getattr(self._state.monitor, name)


class FakeRequest:
    headers: dict[str, str] = {}

    async def is_disconnected(self) -> bool:
        return False


def _status(tool_id: str, *, alive: bool = True) -> ToolHeartbeatStatus:
    return ToolHeartbeatStatus(tool_id=tool_id, alive=alive, checked_at=datetime.now(timezone.utc))


def _postgres(tool_id: str = PG_ID, name: str = "Sales Warehouse", **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "id": tool_id,
        "name": name,
        "tool_type": "postgres",
        "description": "Warehouse data",
        "connection_config": {"host": "db.internal.example", "port": 5432, "database": "sales", "user": "reader", "password": "hunter2"},
        "max_results": 100,
        "timeout_max_seconds": 300,
        "allow_write": True,
        "skills": [],
    }
    config.update(overrides)
    return config


def _principal(route_filter: DefaultRouteFilterConstraint | None = None, *, exp: datetime | None = None) -> PairedPrincipal:
    return PairedPrincipal(
        user=SimpleNamespace(),
        user_id="user-1",
        username="alex",
        display_name="Alex",
        is_admin=False,
        grant_id="grant-1",
        exp=exp or datetime.now(timezone.utc) + timedelta(hours=1),
        server_origin="https://ragtime.example",
        access_subject=AccessSubject.authenticated_user("user-1"),
        route_filter=route_filter,
    )


def _route(**overrides: Any) -> DefaultRouteFilterConstraint:
    values: dict[str, Any] = {
        "tool_config_ids": frozenset({PG_ID}),
        "include_knowledge_search": True,
        "include_git_history": True,
        "selected_document_indexes": None,
        "selected_filesystem_indexes": None,
        "selected_schema_indexes": None,
    }
    values.update(overrides)
    return DefaultRouteFilterConstraint(**values)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(
        configs=[],
        tool_levels={},
        index_levels={},
        indexes=[],
        groups=[SimpleNamespace(id=GROUP_ID, name="Databases", description="", sort_order=0)],
        memberships={},
        monitor=FakeMonitor({}),
    )

    async def get_configs() -> list[dict[str, Any]]:
        return [dict(cfg) for cfg in state.configs]

    async def resolve_tools(*, subject, surface, tool_config_ids):
        return {tool_id: state.tool_levels.get(tool_id, "read_write") for tool_id in tool_config_ids}

    async def resolve_indexes(*, subject, surface, index_names):
        return {name: state.index_levels.get(name, "read") for name in index_names}

    async def list_groups():
        return state.groups

    async def list_tool_configs(enabled_only: bool = False):
        return [SimpleNamespace(id=tool_id, group_id=group_id) for tool_id, group_id in state.memberships.items()]

    async def list_indexes():
        return state.indexes

    monkeypatch.setattr(catalog, "get_enabled_tool_configs", get_configs)
    monkeypatch.setattr(catalog, "resolve_tool_access", resolve_tools)
    monkeypatch.setattr(catalog, "resolve_index_access", resolve_indexes)
    monkeypatch.setattr(catalog.repository, "list_tool_groups", list_groups)
    monkeypatch.setattr(catalog.repository, "list_tool_configs", list_tool_configs)
    monkeypatch.setattr(catalog.repository, "list_index_metadata", list_indexes)
    monkeypatch.setattr(catalog, "tool_health_monitor", _MonitorProxy(state))
    return state


def _build(principal: PairedPrincipal | None = None):
    return asyncio.run(catalog.build_paired_catalog(principal or _principal()))


def test_tool_item_reports_effective_write_from_acl_and_tool_flag(env):
    env.configs = [_postgres(), _postgres(PG_RO_ID, "Reporting", allow_write=False)]
    env.tool_levels = {PG_ID: "read_write"}
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID), PG_RO_ID: _status(PG_RO_ID)})

    response = _build()
    items = {item.item_id: item for item in response.items}

    assert items[PG_ID].effective_allow_write is True
    assert items[PG_ID].kind == "tool_config"
    assert items[PG_RO_ID].effective_allow_write is False
    assert items[PG_RO_ID].write_input_schema == items[PG_RO_ID].read_input_schema


def test_read_only_acl_clamps_write_even_when_tool_allows_write(env):
    env.configs = [_postgres()]
    env.tool_levels = {PG_ID: "read"}
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID)})

    item = _build().items[0]

    assert item.effective_allow_write is False


def test_denied_tools_are_excluded(env):
    env.configs = [_postgres(), _postgres(PG_RO_ID, "Reporting")]
    env.tool_levels = {PG_ID: "deny", PG_RO_ID: "read"}
    env.monitor = FakeMonitor({PG_RO_ID: _status(PG_RO_ID)})

    assert [item.item_id for item in _build().items] == [PG_RO_ID]


def test_route_filter_limits_tools_and_filesystem_selection(env):
    env.configs = [
        _postgres(),
        _postgres(PG_RO_ID, "Reporting"),
        {"id": FS_ID, "name": "Docs", "tool_type": "filesystem_indexer", "connection_config": {}, "allow_write": False, "skills": []},
    ]
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID), PG_RO_ID: _status(PG_RO_ID), FS_ID: _status(FS_ID)})
    route = _route(tool_config_ids=frozenset({PG_ID, FS_ID}), selected_filesystem_indexes=frozenset())

    assert [item.item_id for item in _build(_principal(route)).items] == [PG_ID]


def test_heartbeat_mapping_reports_missing_stale_failed_and_healthy(env):
    env.configs = [_postgres(PG_ID), _postgres(PG_RO_ID, "Reporting"), _postgres(PDM_ID, "Stale"), _postgres(SW_ID, "Broken")]
    env.monitor = FakeMonitor(
        {PG_RO_ID: _status(PG_RO_ID), PDM_ID: _status(PDM_ID), SW_ID: _status(SW_ID, alive=False)},
        stale={PDM_ID},
    )

    by_id = {item.item_id: item for item in _build().items}

    assert (by_id[PG_ID].available, by_id[PG_ID].unavailable_code) == (False, "heartbeat_missing")
    assert (by_id[PG_RO_ID].available, by_id[PG_RO_ID].unavailable_code) == (True, None)
    assert (by_id[PDM_ID].available, by_id[PDM_ID].unavailable_code) == (False, "heartbeat_missing")
    assert (by_id[SW_ID].available, by_id[SW_ID].unavailable_code) == (False, "heartbeat_failed")


def test_linked_pdm_is_hidden_when_linking_solidworks_tool_is_authorized(env):
    pdm = {"id": PDM_ID, "name": "Vault", "tool_type": "solidworks_pdm", "connection_config": {}, "allow_write": False, "skills": []}
    linked = {
        "id": SW_ID,
        "name": "Workstation",
        "tool_type": "solidworks",
        "connection_config": {"pdm_links": [{"pdm_tool_id": PDM_ID, "allow_write": False, "approved_folders": []}]},
        "allow_write": False,
        "skills": [{"id": "skill-1", "name": "pdm-notes", "description": "Vault notes", "content": "", "mode": "on_demand"}],
    }
    env.configs = [pdm, linked]
    env.monitor = FakeMonitor({PDM_ID: _status(PDM_ID), SW_ID: _status(SW_ID)})

    items = {item.item_id: item for item in _build().items}

    assert PDM_ID not in items
    assert [skill.skill_id for skill in items[SW_ID].skills] == ["skill-1"]


def test_pdm_stays_visible_when_linking_solidworks_tool_is_denied(env):
    pdm = {"id": PDM_ID, "name": "Vault", "tool_type": "solidworks_pdm", "connection_config": {}, "allow_write": False, "skills": []}
    linked = {
        "id": SW_ID,
        "name": "Workstation",
        "tool_type": "solidworks",
        "connection_config": {"pdm_links": [{"pdm_tool_id": PDM_ID, "allow_write": False, "approved_folders": []}]},
        "allow_write": False,
        "skills": [],
    }
    env.configs = [pdm, linked]
    env.tool_levels = {SW_ID: "deny"}
    env.monitor = FakeMonitor({PDM_ID: _status(PDM_ID)})

    assert [item.item_id for item in _build().items] == [PDM_ID]


def test_reserved_tool_names_and_connection_secrets_never_leak(env):
    env.configs = [_postgres(), _postgres(FS_ID, "transfer", tool_type="ssh_shell")]
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID), FS_ID: _status(FS_ID)})

    payload = json.dumps(_build().model_dump(mode="json"))

    assert FS_ID not in payload
    assert "db.internal.example" not in payload
    assert "hunter2" not in payload
    assert "connection_config" not in payload


def test_document_indexes_follow_route_and_acl(env):
    git = SimpleNamespace(id=INDEX_ID, name="repo", displayName=None, description="Code", sourceType="git", enabled=True)
    knowledge = SimpleNamespace(id="88888888-8888-4888-8888-888888888888", name="wiki", displayName="Wiki", description="", sourceType="upload", enabled=True)
    disabled = SimpleNamespace(id="99999999-9999-4999-8999-999999999999", name="old", displayName=None, description="", sourceType="upload", enabled=False)
    env.indexes = [git, knowledge, disabled]
    env.index_levels = {"wiki": "deny"}

    route = _route(include_git_history=False, include_knowledge_search=True)
    items = _build(_principal(route)).items

    assert [item.item_id for item in items] == [INDEX_ID]
    assert items[0].kind == "document_index"
    assert items[0].tool_type == "git_index"
    assert items[0].effective_allow_write is False
    assert items[0].read_input_schema["required"] == ["query"]
    assert not _build(_principal(_route(include_git_history=True, include_knowledge_search=False))).items


def test_catalog_hash_is_stable_and_changes_with_items(env):
    env.configs = [_postgres()]
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID)})
    first = _build().catalog_hash

    assert _build().catalog_hash == first

    env.configs = [_postgres(name="Renamed Warehouse")]
    assert _build().catalog_hash != first


def test_groups_list_only_referenced_groups_and_items_carry_group(env):
    env.configs = [_postgres(), _postgres(PG_RO_ID, "Reporting")]
    env.memberships = {PG_ID: GROUP_ID}
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID), PG_RO_ID: _status(PG_RO_ID)})

    response = _build()
    by_id = {item.item_id: item for item in response.items}

    assert [group.id for group in response.groups] == [GROUP_ID]
    assert (by_id[PG_ID].group_id, by_id[PG_ID].group_name) == (GROUP_ID, "Databases")
    assert by_id[PG_RO_ID].group_id is None


def test_expired_principal_emits_token_expired(env):
    env.configs = [_postgres()]
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID)})
    principal = _principal(exp=datetime.now(timezone.utc) - timedelta(seconds=1))

    async def collect() -> list[str]:
        return [chunk async for chunk in catalog.stream_paired_events(cast(Request, FakeRequest()), principal)]

    assert asyncio.run(collect()) == ["event: token_expired\ndata: {}\n\n"]


def test_stream_emits_heartbeat_only_for_authorized_items(env, monkeypatch):
    env.configs = [_postgres()]
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID)})
    monkeypatch.setattr(catalog, "GRANT_RECHECK_SECONDS", 1_000_000.0)
    queue: asyncio.Queue[ToolHealthCheckResult] = asyncio.Queue()
    queue.put_nowait(ToolHealthCheckResult(statuses={}, changed_tool_ids={PG_ID, PG_RO_ID}))

    async def subscribe() -> asyncio.Queue[ToolHealthCheckResult]:
        return queue

    async def unsubscribe(_queue: asyncio.Queue[ToolHealthCheckResult]) -> None:
        return None

    env.monitor.subscribe = subscribe
    env.monitor.unsubscribe = unsubscribe

    async def first_heartbeat() -> str:
        stream = catalog.stream_paired_events(cast(Request, FakeRequest()), _principal())
        try:
            async for chunk in stream:
                return chunk
        finally:
            await stream.aclose()
        raise AssertionError("stream ended without heartbeat")

    message = asyncio.run(first_heartbeat())

    assert message.startswith("event: heartbeat\n")
    assert json.loads(message.split("data: ", 1)[1]) == {"item_id": PG_ID, "available": True, "unavailable_code": None}


def test_stream_emits_access_revoked_when_grant_fails(env, monkeypatch):
    env.configs = [_postgres()]
    env.monitor = FakeMonitor({PG_ID: _status(PG_ID)})
    monkeypatch.setattr(catalog, "GRANT_RECHECK_SECONDS", 0.0)

    async def revoked(_request: Any) -> PairedPrincipal:
        raise HTTPException(status_code=403, detail="General server tools are not enabled for this account")

    monkeypatch.setattr(catalog, "authenticate_paired_desktop", revoked)

    async def collect() -> list[str]:
        return [chunk async for chunk in catalog.stream_paired_events(cast(Request, FakeRequest()), _principal())]

    assert asyncio.run(collect()) == ['event: access_revoked\ndata: {"reason":"grant_revoked"}\n\n']


def test_new_stream_for_same_grant_supersedes_previous():
    principal = _principal()
    first = catalog._supersede_grant_stream(principal.grant_id)
    second = catalog._supersede_grant_stream(principal.grant_id)

    assert first.is_set() is True
    assert second.is_set() is False
    assert catalog._active_grant_streams[principal.grant_id] is second
    catalog._active_grant_streams.pop(principal.grant_id, None)


def test_long_description_is_capped_and_skill_lines_removed():
    text = "keep\nskill://tools/x/y/SKILL.md leaked\n" + "a" * 2000

    cleaned = catalog._strip_skill_lines_and_truncate(text)

    assert "skill://" not in cleaned
    assert len(cleaned) <= catalog.DESCRIPTION_MAX_CHARS
    assert cleaned.startswith("keep")


def test_http_api_connection_secrets_never_leak(env):
    env.configs = [
        _postgres(
            tool_type="http_api",
            connection_config={
                "base_url": "https://example.test",
                "bearer_token": "secret-bearer-123",
                "request_headers": [{"name": "X-Secret", "value": "secret-header-456"}],
            },
        )
    ]
    payload = json.dumps(_build().model_dump(mode="json"))
    assert "secret-bearer-123" not in payload
    assert "secret-header-456" not in payload


@pytest.mark.anyio
async def test_mounted_events_stream(env):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[authenticate_paired_desktop] = lambda: _principal(exp=datetime.now(timezone.utc) - timedelta(seconds=1))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async with client.stream("GET", "/desktop-pairing/v1/events") as response:
            assert response.status_code == 200
            assert "event: token_expired" in (await response.aread()).decode()
