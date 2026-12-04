import asyncio
import json
from unittest import mock

from fastapi import HTTPException
from mcp.types import TextContent

from ragtime.core.runtime_manager_client import RuntimeSessionStale
from ragtime.mcp import server


def test_compact_context_is_opt_in_and_type_checked():
    asyncio.run(_check_compact_context())


async def _check_compact_context():
    principal = mock.Mock(scopes={"read"})
    operations = [{"name": "context", "scope": "read", "input_schema": {}}]
    with (
        server.development_principal_context(principal),
        mock.patch.object(server.development_service, "list_operations", return_value=operations),
        mock.patch.object(server.development_service, "execute", new=mock.AsyncMock(return_value={})),
        mock.patch.object(server, "build_compact_context", return_value={}) as build,
        mock.patch.object(server, "authorize_external_content", new=mock.AsyncMock()),
    ):
        await server._execute_development_tool("workspace_development_context", {"workspace_id": "w", "compact": True})
        assert build.call_args.kwargs["compact"] is True
        await server._execute_development_tool("workspace_development_context", {"workspace_id": "w"})
        assert build.call_args.kwargs["compact"] is False
        result = await server._execute_development_tool("workspace_development_context", {"workspace_id": "w", "compact": "true"})
        assert isinstance(result.content[0], TextContent)
        assert json.loads(result.content[0].text)["error"]["code"] == "invalid_arguments"
        tools = await server._development_tools_for_principal(principal)
        context = next(tool for tool in tools if tool.name == "workspace_development_context")
        assert context.inputSchema["properties"]["compact"]["type"] == "boolean"


def test_signature_and_typed_recovery_are_scope_filtered():
    asyncio.run(_check_signature_and_recovery())


async def _check_signature_and_recovery():
    principal = mock.Mock(scopes={"read"})
    operations = [
        {"name": "context", "scope": "read", "input_schema": {"properties": {"query": {"type": "string"}}, "required": ["query"]}},
        {"name": "runtime_start", "scope": "exec", "input_schema": {}},
    ]
    with (
        server.development_principal_context(principal),
        mock.patch.object(server.development_service, "list_operations", return_value=operations),
        mock.patch.object(
            server.development_service,
            "execute",
            new=mock.AsyncMock(side_effect=HTTPException(status_code=409, detail={"code": "runtime_session_stale", "session": "s"})),
        ),
    ):
        tools = await server._development_tools_for_principal(principal)
        assert tools[0].description is not None
        assert "context(query)" in tools[0].description
        assert "runtime_start" not in tools[0].description
        result = await server._execute_development_tool("workspace_development_context", {"workspace_id": "w"})
        assert isinstance(result.content[0], TextContent)
        error = json.loads(result.content[0].text)["error"]
        assert error["code"] == "runtime_session_stale"
        assert error["message"]["session"] == "s"
        assert "hint" in error
        assert error.get("next_operation") != "runtime_start"


def test_signatures_are_bounded_and_include_optional_fields():
    operations = [{"name": f"op{i}", "input_schema": {"properties": {"path": {}, "offset": {}}, "required": ["path"]}} for i in range(1000)]
    signatures = server._operation_signatures(operations)
    assert "op0(path, offset?)" in signatures
    assert len(signatures.encode()) <= 6 * 1024
    assert "truncated" in signatures
    assert server._operation_signatures([{"input_schema": {}}, {"name": "safe", "input_schema": {"required": None}}]) == "safe()"
    signatures = server._operation_signatures(server.development_service.list_operations())
    assert "files_apply(" in signatures
    assert len(signatures.encode()) <= 6 * 1024


def test_exact_conflict_and_unknown_error_hints():
    asyncio.run(_check_error_hints())


def test_authority_and_missing_job_recovery():
    asyncio.run(_check_authority_and_missing_job_recovery())


async def _check_authority_and_missing_job_recovery():
    principal = mock.Mock(scopes={"read", "exec"})
    operations = [{"name": name, "scope": "read", "input_schema": {}} for name in ("context", "files_manifest", "exec_list")]
    with (
        server.development_principal_context(principal),
        mock.patch.object(server.development_service, "list_operations", return_value=operations),
        mock.patch.object(server.development_service, "execute", new=mock.AsyncMock()) as execute,
    ):
        for code, expected in (("file_authority_changed", "files_manifest"), ("exec_job_not_found", "exec_list")):
            execute.side_effect = HTTPException(status_code=409, detail={"code": code})
            result = await server._execute_development_tool("workspace_development_context", {"workspace_id": "w"})
            assert isinstance(result.content[0], TextContent)
            error = json.loads(result.content[0].text)["error"]
            assert error["next_operation"] == expected
            assert error["hint"]


async def _check_error_hints():
    principal = mock.Mock(scopes={"read"})
    operations = [
        {"name": "context", "scope": "read", "input_schema": {}},
        {"name": "file_read", "scope": "read", "input_schema": {}},
    ]
    with (
        server.development_principal_context(principal),
        mock.patch.object(server.development_service, "list_operations", return_value=operations),
        mock.patch.object(server.development_service, "execute", new=mock.AsyncMock()) as execute,
    ):
        execute.side_effect = HTTPException(status_code=409, detail={"code": "content_hash_conflict", "actual_hash": "abc"})
        result = await server._execute_development_tool("workspace_development_context", {"workspace_id": "w"})
        assert isinstance(result.content[0], TextContent)
        error = json.loads(result.content[0].text)["error"]
        assert error["message"]["actual_hash"] == "abc"
        assert error["next_operation"] == "file_read"
        execute.side_effect = HTTPException(status_code=404, detail="upstream session not found")
        result = await server._execute_development_tool("workspace_development_context", {"workspace_id": "w"})
        assert isinstance(result.content[0], TextContent)
        error = json.loads(result.content[0].text)["error"]
        assert error["code"] == "http_404"
        assert "hint" not in error


def test_real_stale_runtime_and_revision_recovery():
    asyncio.run(_check_real_stale_runtime_and_revision())


async def _check_real_stale_runtime_and_revision():
    principal = mock.Mock(scopes={"read"})
    operations = [{"name": name, "scope": "read", "input_schema": {}} for name in ("context", "runtime_status")]
    with (
        server.development_principal_context(principal),
        mock.patch.object(server.development_service, "list_operations", return_value=operations),
        mock.patch.object(server.development_service, "execute", new=mock.AsyncMock(side_effect=RuntimeSessionStale("manager"))),
        mock.patch.object(server.development_service, "list_authorized_operations", new=mock.AsyncMock(return_value=operations)),
        mock.patch.object(server, "read_document", side_effect=HTTPException(status_code=409, detail={"code": "stale_revision", "revision": "new"})),
    ):
        result = await server._execute_development_tool("workspace_development_context", {"workspace_id": "w"})
        assert isinstance(result.content[0], TextContent)
        error = json.loads(result.content[0].text)["error"]
        assert error["next_operation"] == "runtime_status"
        assert "next_operation" not in error["message"]
        assert "hint" not in error["message"]
        assert "owner" in error["hint"]
        result = await server._execute_development_tool("workspace_development_document", {"workspace_id": "w", "document_id": "workspace"})
        assert isinstance(result.content[0], TextContent)
        error = json.loads(result.content[0].text)["error"]
        assert error["next_operation"] == "context"
        assert "workspace_development_document" in error["hint"]
        assert error["message"]["revision"] == "new"
