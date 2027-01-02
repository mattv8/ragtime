from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from ragtime.desktop_pairing import execution
from ragtime.desktop_pairing.models import HostedSkillReadRequest, HostedToolCallRequest
from ragtime.search.contracts import SearchScope
from ragtime.solidworks import pdm_link
from ragtime.solidworks.pdm_link import PdmLink


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def principal():
    return SimpleNamespace(user_id="u1", is_admin=False, access_subject=object(), route_filter=None)


@pytest.fixture
def tool_setup(monkeypatch):
    cfg = {"id": "t1", "enabled": True, "tool_type": "generic", "allow_write": True}
    monkeypatch.setattr(execution, "get_tool_configs", AsyncMock(return_value=[cfg]))
    monkeypatch.setattr(execution, "resolve_tool_access", AsyncMock(return_value={"t1": "read"}))
    monkeypatch.setattr(execution.tool_health_monitor, "is_tool_healthy", lambda _: True)
    monkeypatch.setattr(execution, "authorize_external_content", AsyncMock())
    return cfg


@pytest.mark.anyio
async def test_tool_execution_caps_write_and_checks_content(monkeypatch, principal, tool_setup):
    execute = AsyncMock(return_value="result")
    adapter = SimpleNamespace(
        _create_tool_definition=AsyncMock(return_value=SimpleNamespace(execute_fn=execute, input_schema={"type": "object"})),
        get_http_call_timeout_limit=AsyncMock(return_value=5),
    )
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    request = HostedToolCallRequest(call_id="c1", kind="tool_config", item_id="t1", arguments={"q": "x"}, allow_write=True)
    response = await execution.execute_paired_tool(principal, request)
    assert response.content == "result"
    assert adapter._create_tool_definition.await_args.args[0]["allow_write"] is False
    assert execution.authorize_external_content.await_count == 2
    assert execution.authorize_external_content.await_args.kwargs["execution_completed"] is True


@pytest.mark.anyio
async def test_tool_rejects_unhealthy(principal, tool_setup, monkeypatch):
    monkeypatch.setattr(execution.tool_health_monitor, "is_tool_healthy", lambda _: False)
    request = HostedToolCallRequest(call_id="c1", kind="tool_config", item_id="t1", arguments={})
    with pytest.raises(HTTPException) as exc:
        await execution.execute_paired_tool(principal, request)
    assert exc.value.status_code == 409


@pytest.mark.anyio
async def test_skill_read_is_protected(principal, tool_setup):
    tool_setup["skills"] = [{"id": "s1", "name": "Skill", "content": "secret"}]
    response = await execution.read_paired_skill(principal, HostedSkillReadRequest(tool_id="t1", skill_id="s1"))
    assert response.content == "secret"
    assert execution.authorize_external_content.await_args.kwargs["resource_id"] == "s1"


@pytest.mark.anyio
async def test_linked_skills_require_linked_tool_access(monkeypatch, principal, tool_setup):
    tool_setup.update(tool_type="solidworks", connection_config={"pdm_tool_id": "pdm"})
    linked = {"id": "pdm", "skills": [{"id": "s2", "name": "Linked", "content": "private"}]}
    monkeypatch.setattr(execution, "get_tool_configs", AsyncMock(return_value=[tool_setup, linked]))
    with pytest.raises(HTTPException) as exc:
        await execution.read_paired_skill(principal, HostedSkillReadRequest(tool_id="t1", skill_id="s2"))
    assert exc.value.status_code == 404


@pytest.mark.anyio
async def test_document_search_respects_route_filter(monkeypatch, principal):
    principal.route_filter = SimpleNamespace(include_knowledge_search=False, include_git_history=False, selected_document_indexes=None)
    index = SimpleNamespace(name="docs", enabled=True, sourceType="file")
    db = SimpleNamespace(indexmetadata=SimpleNamespace(find_unique=AsyncMock(return_value=index)))
    monkeypatch.setattr(execution, "get_db", AsyncMock(return_value=db))
    request = HostedToolCallRequest(call_id="c1", kind="document_index", item_id="i1", arguments={})
    with pytest.raises(HTTPException) as exc:
        await execution.execute_paired_tool(principal, request)
    assert exc.value.status_code == 403


@pytest.mark.anyio
async def test_document_search_is_bound_to_authorized_index(monkeypatch, principal):
    index = SimpleNamespace(name="docs", enabled=True, sourceType="file")
    db = SimpleNamespace(indexmetadata=SimpleNamespace(find_unique=AsyncMock(return_value=index)))
    execute = AsyncMock(return_value="matches")
    adapter = SimpleNamespace(
        _create_knowledge_search_tool=AsyncMock(return_value=SimpleNamespace(execute_fn=execute)),
        get_http_call_timeout_limit=AsyncMock(return_value=5),
    )
    monkeypatch.setattr(execution, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(execution, "resolve_index_access", AsyncMock(return_value={"docs": "read"}))
    monkeypatch.setattr(execution, "authorize_external_content", AsyncMock())
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    request = HostedToolCallRequest(call_id="c1", kind="document_index", item_id="i1", arguments={"query": "hello"})
    response = await execution.execute_paired_tool(principal, request)
    assert response.content == "matches"
    assert execute.await_args is not None
    assert execute.await_args.kwargs["index_name"] == "docs"


@pytest.mark.anyio
@pytest.mark.parametrize("arguments", [{"query": None}, {"query": "x", "k": True}, {"query": "x", "k": 2.5}, {"query": "x", "index_name": "other"}])
async def test_document_search_rejects_invalid_arguments(monkeypatch, principal, arguments):
    index = SimpleNamespace(name="docs", enabled=True)
    monkeypatch.setattr(execution, "get_db", AsyncMock(return_value=SimpleNamespace(indexmetadata=SimpleNamespace(find_unique=AsyncMock(return_value=index)))))
    monkeypatch.setattr(execution, "resolve_index_access", AsyncMock(return_value={"docs": "read"}))
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: SimpleNamespace(_create_knowledge_search_tool=AsyncMock(return_value=object())))
    req = HostedToolCallRequest(call_id="c", kind="document_index", item_id="i", arguments=arguments)
    with pytest.raises(HTTPException) as exc:
        await execution.execute_paired_tool(principal, req)
    assert exc.value.status_code == 422


@pytest.mark.anyio
@pytest.mark.parametrize("level,authorized,writable", [("deny", [], []), ("read", ["pdm"], [])])
async def test_solidworks_linked_pdm_acl(monkeypatch, principal, tool_setup, level, authorized, writable):
    tool_setup.update(tool_type="solidworks", connection_config={"pdm_tool_id": "pdm"})
    pdm = {"id": "pdm", "name": "Vault", "tool_type": "solidworks_pdm", "allow_write": True}
    monkeypatch.setattr(execution, "get_tool_configs", AsyncMock(return_value=[tool_setup, pdm]))
    monkeypatch.setattr(execution, "resolve_tool_access", AsyncMock(side_effect=[{"t1": "read_write"}, {"pdm": level}]))
    monkeypatch.setattr(execution, "tool_type_supports_write", lambda _: True)
    adapter = SimpleNamespace(
        _create_tool_definition=AsyncMock(return_value=SimpleNamespace(execute_fn=AsyncMock(return_value="ok"), input_schema={})),
        get_http_call_timeout_limit=AsyncMock(return_value=5),
    )
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    await execution.execute_paired_tool(principal, HostedToolCallRequest(call_id="c", kind="tool_config", item_id="t1", arguments={}, allow_write=True))
    cfg = adapter._create_tool_definition.await_args.args[0]
    assert cfg["_authorized_pdm_tool_ids"] == authorized
    assert cfg["_writable_pdm_tool_ids"] == writable
    assert [link["id"] for link in cfg["pdm_links"]] == authorized


@pytest.mark.anyio
async def test_search_revocation_before_release(monkeypatch, principal):
    index = SimpleNamespace(name="docs", enabled=True)
    db = SimpleNamespace(indexmetadata=SimpleNamespace(find_unique=AsyncMock(return_value=index)))
    adapter = SimpleNamespace(
        _create_knowledge_search_tool=AsyncMock(return_value=SimpleNamespace(execute_fn=AsyncMock(return_value="private"))),
        get_http_call_timeout_limit=AsyncMock(return_value=5),
    )
    monkeypatch.setattr(execution, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(execution, "resolve_index_access", AsyncMock(side_effect=[{"docs": "read"}, {"docs": "deny"}]))
    monkeypatch.setattr(execution, "authorize_external_content", AsyncMock())
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    req = HostedToolCallRequest(call_id="c", kind="document_index", item_id="i", arguments={"query": "test"})
    with pytest.raises(HTTPException) as exc:
        await execution.execute_paired_tool(principal, req)
    assert exc.value.status_code == 403
    assert execution.authorize_external_content.await_count == 1


@pytest.mark.anyio
async def test_search_rejects_replaced_index_before_release(monkeypatch, principal):
    db = SimpleNamespace(
        indexmetadata=SimpleNamespace(
            find_unique=AsyncMock(
                side_effect=[
                    SimpleNamespace(name="docs", enabled=True),
                    SimpleNamespace(name="replacement", enabled=True),
                ]
            )
        )
    )
    adapter = SimpleNamespace(
        _create_knowledge_search_tool=AsyncMock(return_value=SimpleNamespace(execute_fn=AsyncMock(return_value="private"))),
        get_http_call_timeout_limit=AsyncMock(return_value=5),
    )
    monkeypatch.setattr(execution, "get_db", AsyncMock(return_value=db))
    monkeypatch.setattr(execution, "resolve_index_access", AsyncMock(return_value={"docs": "read"}))
    monkeypatch.setattr(execution, "authorize_external_content", AsyncMock())
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    req = HostedToolCallRequest(call_id="c", kind="document_index", item_id="i", arguments={"query": "test"})
    with pytest.raises(HTTPException) as exc:
        await execution.execute_paired_tool(principal, req)
    assert exc.value.status_code == 403


@pytest.mark.anyio
async def test_invalid_tool_arguments_are_rejected(monkeypatch, principal, tool_setup):
    run = AsyncMock()
    adapter = SimpleNamespace(
        _create_tool_definition=AsyncMock(return_value=SimpleNamespace(execute_fn=run, input_schema={"type": "object", "required": ["query"]}))
    )
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    req = HostedToolCallRequest(call_id="c", kind="tool_config", item_id="t1", arguments={})
    with pytest.raises(HTTPException) as exc:
        await execution.execute_paired_tool(principal, req)
    assert exc.value.status_code == 422
    run.assert_not_awaited()


@pytest.mark.anyio
async def test_linked_pdm_grant_flip_mid_search_denies_delivery(monkeypatch, principal, tool_setup):
    acl = {"t1": "read", "pdm": "read"}

    async def resolve(*, subject, surface, tool_config_ids):
        return {tool_id: acl.get(tool_id, "deny") for tool_id in tool_config_ids}

    monkeypatch.setattr(execution, "resolve_tool_access", resolve)
    monkeypatch.setattr(pdm_link, "load_stored_pdm_settings", AsyncMock(return_value={"enabled": True, "pdm_links": [{"pdm_tool_id": "pdm"}]}))
    vault = SimpleNamespace(enabled=True, tool_type="solidworks_pdm", connection_config={"database": "Vault"})
    monkeypatch.setattr(pdm_link, "repository", SimpleNamespace(get_tool_config=AsyncMock(return_value=vault)))
    reauthorize = pdm_link._linked_access({"id": "t1"}, PdmLink("pdm", "Vault", "pdm_vault", "Vault"))
    scope = SearchScope("pdm", "pdm")
    observed: list[bool] = []

    async def search(**_):
        observed.append(await reauthorize(scope))
        acl["pdm"] = "deny"
        observed.append(await reauthorize(scope))
        if not observed[-1]:
            raise PermissionError("linked vault access revoked")
        return "private vault result"

    adapter = SimpleNamespace(
        _create_tool_definition=AsyncMock(return_value=SimpleNamespace(execute_fn=search, input_schema={"type": "object"})),
        get_http_call_timeout_limit=AsyncMock(return_value=5),
    )
    monkeypatch.setattr(execution, "MCPToolAdapter", lambda: adapter)
    request = HostedToolCallRequest(call_id="c1", kind="tool_config", item_id="t1", arguments={}, allow_write=False)
    with pytest.raises(PermissionError):
        await execution.execute_paired_tool(principal, request)
    assert observed == [True, False]
    assert execution.authorize_external_content.await_count == 1
