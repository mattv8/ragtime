"""Focused integration of files_export, transfer_stage_create and staged files_apply.

Uses a real TransferService over a real TransferStore; only identity, the
classifier gate, the workspace file reads and the runtime authority are fakes.
"""

import asyncio
import contextlib
import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from mcp.types import TextContent

import ragtime.userspace.runtime_service as runtime_module
from ragtime.content_protection import service as content_protection_service
from ragtime.content_protection.external import external_protection_context
from ragtime.mcp import server as mcp_server
from ragtime.userspace import development_service as dev
from ragtime.userspace import development_transfer as transfer_module
from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_changesets import INLINE_LIMITS, STAGED_LIMITS, parse_changeset
from ragtime.userspace.development_service import TransferTicket
from ragtime.userspace.development_transfer import UPLOAD_CONTENT_TYPE, TransferService
from ragtime.userspace.development_transfer_store import TransferStore
from ragtime.userspace.templates import ragtime_mirror

WORKSPACE = "ws-1"
ROUTE = "route-1"
GRANT = "X-Ragtime-Transfer-Grant"
TICKET_PREFIX = "/indexes/userspace/development/transfers/"
MIB = 1024 * 1024
BINARY = object()


class DenyError(Exception):
    def public_detail(self) -> dict[str, str]:
        return {"code": "content_denied", "message": "Denied.", "reason": "policy", "next_step": "Remove the content.", "request_id": "req-1"}


class Gate:
    """One classifier stand-in shared by every authorization layer."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, dict]] = []
        self.deny_direction: str | None = None

    async def __call__(self, candidate, **kwargs) -> None:
        self.calls.append((candidate, kwargs))
        if self.deny_direction is not None and kwargs.get("direction") == self.deny_direction:
            raise DenyError()


class Authority:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.entered = 0
        self.exited = 0

    @contextlib.asynccontextmanager
    async def enter(self, workspace_id):
        if self.error is not None:
            raise self.error
        self.entered += 1
        try:
            yield
        finally:
            self.exited += 1


def install_identity(monkeypatch, live: dict[str, DevelopmentPrincipal]) -> None:
    """Replace the module-level identity and role lookups that TransferService calls live."""

    async def resolve(auth_kind, auth_ref):
        return live[auth_ref]

    monkeypatch.setattr(transfer_module, "development_transfer_binding_reference", lambda p: ("credential", p.credential_selector))
    monkeypatch.setattr(transfer_module, "resolve_transfer_principal", resolve)
    monkeypatch.setattr(transfer_module, "userspace_service", SimpleNamespace(enforce_workspace_role=AsyncMock(return_value=None)))


def make_principal(**overrides) -> DevelopmentPrincipal:
    base = dict(
        user_id="user-1",
        is_admin=False,
        credential_id="cred-1",
        workspace_id=WORKSPACE,
        scopes=frozenset({"read", "write"}),
        auth_source="workspace_credential",
        credential_selector="sel-1",
    )
    return DevelopmentPrincipal(**{**base, **overrides})


def run(coro):
    return asyncio.run(coro)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def chunked(data: bytes, size: int):
    for start in range(0, len(data), size):
        yield data[start : start + size]


def changeset_bytes(count: int = 1) -> bytes:
    changes = [{"op": "write", "path": f"f{i}.txt", "base_hash": None, "content": "x"} for i in range(count)]
    return json.dumps({"changes": changes}).encode("utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    principal = make_principal()
    gate = Gate()
    install_identity(monkeypatch, {"sel-1": principal})
    monkeypatch.setattr(transfer_module, "authorize_external_content", gate)
    service = TransferService(TransferStore(tmp_path / "data"))
    files: dict[str, object] = {}
    authority = Authority()
    userspace = SimpleNamespace(
        enforce_workspace_role=AsyncMock(return_value=None),
        list_workspace_mounts=AsyncMock(return_value=[SimpleNamespace(target_path="/workspace/mounted")]),
        list_workspace_files=AsyncMock(
            side_effect=lambda *a, **k: [
                SimpleNamespace(path=path, entry_type="file", size_bytes=10 if content is BINARY else len(cast(str, content).encode("utf-8")), updated_at=None)
                for path, content in sorted(files.items())
            ]
        ),
        get_workspace_file=AsyncMock(side_effect=lambda ws, path, user, **k: _read(files, path)),
        _is_reserved_internal_path=lambda path: path.startswith(".ragtime/reserved"),
    )
    monkeypatch.setattr(dev, "get_transfer_service", lambda: service)
    monkeypatch.setattr(dev, "authorize_external_content", gate)
    monkeypatch.setattr(dev, "userspace_service", userspace)
    monkeypatch.setattr(mcp_server, "authorize_external_content", gate)
    monkeypatch.setattr(content_protection_service, "classification_required", AsyncMock(return_value=False))
    monkeypatch.setattr(runtime_module, "userspace_runtime_service", SimpleNamespace(_audit=AsyncMock(), workspace_file_authority=authority.enter))
    return SimpleNamespace(service=service, gate=gate, files=files, authority=authority, principal=principal, userspace=userspace)


def _read(files: dict[str, object], path: str):
    if path not in files:
        raise HTTPException(status_code=404, detail="File not found")
    content = files[path]
    if content is BINARY:
        raise HTTPException(status_code=415, detail="Binary file")
    return SimpleNamespace(path=path, content=content, updated_at=None)


def call(env, operation, arguments=None, principal=None):
    principal = principal or env.principal

    async def invoke():
        with external_protection_context(principal, surface="mcp", mcp_route=ROUTE):
            return await dev.development_service.execute(principal, WORKSPACE, operation, arguments or {})

    return run(invoke())


def assert_bearer_never_classified(gate: Gate, bearer: str) -> None:
    for candidate, _ in gate.calls:
        assert bearer not in json.dumps(candidate, default=str)


# ---- registry and argument contract ---------------------------------------


def test_registry_scopes_and_staged_schema_are_fixed():
    operations = {item["name"]: item for item in dev.development_service.list_operations()}
    assert operations["files_export"]["scope"] == "read"
    assert operations["transfer_stage_create"]["scope"] == "write"
    apply_schema = operations["files_apply"]["input_schema"]
    assert "staged_id" in apply_schema["properties"]
    assert "changes" not in apply_schema.get("required", [])


def test_files_apply_requires_exactly_one_of_inline_changes_or_staged_id():
    schema = next(item["input_schema"] for item in dev.development_service.list_operations() if item["name"] == "files_apply")
    change = {"op": "delete", "path": "a.txt", "base_hash": "0" * 64}
    dev.development_service._validate_arguments(schema, {"changes": [change]})
    dev.development_service._validate_arguments(schema, {"staged_id": "a" * 32})
    for invalid in ({}, {"changes": [change], "staged_id": "a" * 32}):
        with pytest.raises(HTTPException) as caught:
            dev.development_service._validate_arguments(schema, invalid)
        assert caught.value.status_code == 422


def test_export_surface_and_route_come_only_from_verified_context():
    with pytest.raises(HTTPException) as caught:
        dev._transfer_origin()
    assert caught.value.status_code == 403
    with external_protection_context(make_principal(), surface="mcp", mcp_route=ROUTE):
        assert dev._transfer_origin() == ("mcp", ROUTE)


# ---- files_export ----------------------------------------------------------


def test_export_returns_relative_ticket_and_gate_sees_only_projection(env):
    env.files.update({"a.txt": "h\u00e9llo", "img.png": BINARY, "mounted/x.txt": "m", ".ragtime/reserved/r.json": "{}", ".git/HEAD": "ref"})

    ticket = call(env, "files_export")

    assert ticket["path"].startswith(TICKET_PREFIX) and ticket["method"] == "GET"
    assert ticket["expires_in"] == 300 and "staged_id" not in ticket
    bearer = ticket["headers"][GRANT]
    export = json.loads(run(env.service.redeem_download(ticket["path"].rsplit("/", 1)[1], bearer)).decode("utf-8"))
    assert export["workspace_id"] == WORKSPACE and export["complete"] is True
    assert export["files"] == [{"path": "a.txt", "sha256": digest("h\u00e9llo".encode()), "content": "h\u00e9llo"}]
    assert {(item["path"], item["reason"]) for item in export["skipped"]} == {
        ("mounted/x.txt", "mounted"),
        (".ragtime/reserved/r.json", "reserved"),
        ("img.png", "binary"),
    }
    assert "mounted" in export["excluded_prefixes"]
    assert_bearer_never_classified(env.gate, bearer)
    projections = [
        candidate
        for candidate, kwargs in env.gate.calls
        if kwargs.get("operation") == "files_export" and kwargs.get("direction") == "outbound" and isinstance(candidate, dict) and "headers" in candidate
    ]
    assert projections == [{"path": ticket["path"], "method": "GET", "bytes": ticket["bytes"], "expires_in": 300, "headers": [GRANT]}]


def test_export_unpacks_without_materializing_excluded_text(env, tmp_path):
    env.files.update({"app.txt": "editable", ".env.example": "KEY=fixture", "nested/.venv/cache.txt": "cache"})
    ticket = call(env, "files_export")
    archive = run(env.service.redeem_download(ticket["path"].rsplit("/", 1)[1], ticket["headers"][GRANT]))
    export = tmp_path / "export.json"
    export.write_bytes(archive)
    mirror = tmp_path / "mirror"
    ragtime_mirror.unpack(export, mirror)

    assert (mirror / "app.txt").read_text() == "editable"
    assert not (mirror / ".env.example").exists()
    assert {item["path"] for item in json.loads(archive)["skipped"]} == {".env.example", "nested/.venv/cache.txt"}


def test_export_is_refused_when_aggregate_cap_is_exceeded(env, monkeypatch):
    env.files.update({"a.txt": "x" * 2000})
    monkeypatch.setattr(dev, "EXPORT_MAX_BYTES", 1000)
    issue = AsyncMock()
    monkeypatch.setattr(env.service, "issue_export", issue)

    with pytest.raises(HTTPException) as caught:
        call(env, "files_export")
    assert caught.value.status_code == 413
    issue.assert_not_awaited()


def test_export_over_one_mib_candidate_is_refused_when_classification_is_required(env, monkeypatch):
    env.files.update({f"f{i}.txt": "y" * 60_000 for i in range(20)})
    monkeypatch.setattr(content_protection_service, "classification_required", AsyncMock(return_value=True))
    real_issue = env.service.issue_export
    issue = AsyncMock()
    monkeypatch.setattr(env.service, "issue_export", issue)

    with pytest.raises(HTTPException) as caught:
        call(env, "files_export")
    assert caught.value.status_code == 413
    issue.assert_not_awaited()

    monkeypatch.setattr(content_protection_service, "classification_required", AsyncMock(return_value=False))
    monkeypatch.setattr(env.service, "issue_export", real_issue)
    assert call(env, "files_export")["method"] == "GET"


def test_export_reads_under_file_authority_and_withholds_ticket_when_unavailable(env):
    env.files.update({"a.txt": "x"})
    call(env, "files_export")
    assert (env.authority.entered, env.authority.exited) == (1, 1)

    env.authority.error = HTTPException(status_code=409, detail="Runtime session is changing state")
    with pytest.raises(HTTPException) as caught:
        call(env, "files_export")
    assert caught.value.status_code == 409


def test_denied_outbound_export_releases_no_ticket(env):
    env.files.update({"a.txt": "x"})
    env.gate.deny_direction = "outbound"

    with pytest.raises(HTTPException) as caught:
        call(env, "files_export")
    assert caught.value.status_code == 403
    detail = cast(Any, caught.value.detail)
    assert isinstance(detail, dict)
    assert detail["code"] == "content_denied"


def test_export_arguments_reject_caller_supplied_surface(env):
    with pytest.raises(HTTPException) as caught:
        call(env, "files_export", {"surface": "mcp"})
    assert caught.value.status_code == 422


# ---- transfer_stage_create ------------------------------------------------


def test_stage_create_issues_relative_put_ticket_with_staged_id(env):
    body = changeset_bytes()
    ticket = call(env, "transfer_stage_create", {"sha256": digest(body), "bytes": len(body)})

    assert ticket["method"] == "PUT" and ticket["bytes"] == len(body)
    assert ticket["path"] == TICKET_PREFIX + ticket["staged_id"]
    assert_bearer_never_classified(env.gate, ticket["headers"][GRANT])


@pytest.mark.parametrize(
    "arguments",
    [
        {"sha256": "A" * 64, "bytes": 10},
        {"sha256": "a" * 63, "bytes": 10},
        {"sha256": "a" * 64, "bytes": 0},
        {"sha256": "a" * 64, "bytes": 25 * MIB + 1},
        {"sha256": "a" * 64, "bytes": True},
    ],
)
def test_stage_create_rejects_malformed_digest_or_size(env, arguments):
    with pytest.raises(HTTPException) as caught:
        call(env, "transfer_stage_create", arguments)
    assert caught.value.status_code == 422


# ---- staged files_apply ---------------------------------------------------


def stage(env, body: bytes) -> str:
    ticket = call(env, "transfer_stage_create", {"sha256": digest(body), "bytes": len(body)})
    run(
        env.service.redeem_upload(
            ticket["staged_id"],
            ticket["headers"][GRANT],
            content_type=UPLOAD_CONTENT_TYPE,
            content_encoding=None,
            content_length=len(body),
            chunks=chunked(body, 7),
        )
    )
    return ticket["staged_id"]


def test_staged_apply_parses_returned_bytes_once_and_is_single_use(env, monkeypatch):
    body = changeset_bytes(2)
    staged_id = stage(env, body)
    apply = AsyncMock(return_value={"workspace_id": WORKSPACE, "results": [], "touched": [], "requires_manifest_refresh": False})
    monkeypatch.setattr(dev, "apply_changeset", apply)

    result = call(env, "files_apply", {"staged_id": staged_id, "checkpoint": True})

    assert result["requires_manifest_refresh"] is False
    assert apply.await_args is not None
    args, kwargs = apply.await_args.args, apply.await_args.kwargs
    assert args[2] == {"changes": json.loads(body)["changes"], "checkpoint": True}
    assert args[3] is STAGED_LIMITS and kwargs == {"encoded_bytes": len(body)}
    with pytest.raises(HTTPException):
        call(env, "files_apply", {"staged_id": staged_id})
    assert apply.await_count == 1


def test_staged_checkpoint_cannot_be_specified_twice(env, monkeypatch):
    body = json.dumps({"changes": json.loads(changeset_bytes())["changes"], "checkpoint": False}).encode("utf-8")
    staged_id = stage(env, body)
    apply = AsyncMock()
    monkeypatch.setattr(dev, "apply_changeset", apply)

    with pytest.raises(HTTPException) as caught:
        call(env, "files_apply", {"staged_id": staged_id, "checkpoint": True})
    assert caught.value.status_code == 422
    apply.assert_not_awaited()


def test_denied_staged_content_is_never_applied(env, monkeypatch):
    staged_id = stage(env, changeset_bytes())
    apply = AsyncMock()
    monkeypatch.setattr(dev, "apply_changeset", apply)
    env.gate.deny_direction = "inbound"

    with pytest.raises(HTTPException) as caught:
        call(env, "files_apply", {"staged_id": staged_id})
    assert caught.value.status_code == 403
    apply.assert_not_awaited()


def test_staged_take_from_another_route_fails_closed(env, monkeypatch):
    staged_id = stage(env, changeset_bytes())
    apply = AsyncMock()
    monkeypatch.setattr(dev, "apply_changeset", apply)

    async def other_route():
        with external_protection_context(env.principal, surface="mcp", mcp_route="other-route"):
            return await dev.development_service.execute(env.principal, WORKSPACE, "files_apply", {"staged_id": staged_id})

    with pytest.raises(HTTPException) as caught:
        run(other_route())
    assert caught.value.status_code == 404
    apply.assert_not_awaited()


def test_inline_and_staged_changeset_limits_are_distinct():
    inline_count = {"changes": json.loads(changeset_bytes(INLINE_LIMITS.changes))["changes"]}
    parse_changeset(inline_count)
    with pytest.raises(HTTPException) as caught:
        parse_changeset({"changes": json.loads(changeset_bytes(INLINE_LIMITS.changes + 1))["changes"]})
    assert caught.value.status_code == 422

    staged_payload = {"changes": json.loads(changeset_bytes(STAGED_LIMITS.changes))["changes"]}
    assert len(parse_changeset(staged_payload, STAGED_LIMITS, encoded_bytes=MIB).changes) == STAGED_LIMITS.changes
    with pytest.raises(HTTPException) as caught:
        parse_changeset({"changes": json.loads(changeset_bytes(STAGED_LIMITS.changes + 1))["changes"]}, STAGED_LIMITS)
    assert caught.value.status_code == 422


def test_inline_byte_limit_is_five_mib_and_staged_is_twenty_five(env):
    small = {"changes": json.loads(changeset_bytes())["changes"]}
    with pytest.raises(HTTPException) as caught:
        parse_changeset(small, INLINE_LIMITS, encoded_bytes=5 * MIB + 1)
    assert caught.value.status_code == 413
    assert parse_changeset(small, STAGED_LIMITS, encoded_bytes=5 * MIB + 1).changes
    with pytest.raises(HTTPException) as caught:
        parse_changeset(small, STAGED_LIMITS, encoded_bytes=25 * MIB + 1)
    assert caught.value.status_code == 413


# ---- outbound gate layers ----------------------------------------------------


def test_mcp_gate_authorizes_projection_and_still_returns_actual_ticket(env):
    ticket = TransferTicket(path=TICKET_PREFIX + "abc", method="GET", headers={GRANT: "secret-bearer"}, bytes=3, expires_in=300)

    async def release():
        with mcp_server.mcp_request_context(env.principal, ROUTE):
            return await mcp_server._development_result(ticket, operation="files_export")

    result = run(release())
    assert isinstance(result.content[0], TextContent)
    assert "secret-bearer" in result.content[0].text
    assert_bearer_never_classified(env.gate, "secret-bearer")
    assert env.gate.calls[-1][0] == {"path": TICKET_PREFIX + "abc", "method": "GET", "bytes": 3, "expires_in": 300, "headers": [GRANT]}


def test_mcp_gate_denial_returns_no_ticket(env):
    env.gate.deny_direction = "outbound"
    ticket = TransferTicket(path=TICKET_PREFIX + "abc", method="GET", headers={GRANT: "secret-bearer"}, bytes=3, expires_in=300)

    async def release():
        with mcp_server.mcp_request_context(env.principal, ROUTE):
            return await mcp_server._development_result(ticket, operation="files_export")

    with pytest.raises(DenyError):
        run(release())


def test_generic_user_data_is_not_masked_by_projection(env):
    payload = {"headers": {GRANT: "user-supplied-value"}, "path": "a.txt"}

    async def generic():
        return await dev.development_service._execute_with_context(env.principal, WORKSPACE, "resources_catalog", dispatch=AsyncMock(return_value=payload))

    assert run(generic()) == payload
    outbound = [candidate for candidate, kwargs in env.gate.calls if kwargs.get("direction") == "outbound"]
    assert outbound == [payload]
    assert dev.release_candidate(payload) is payload

    with mcp_server.mcp_request_context(env.principal, ROUTE):
        run(mcp_server._development_result(payload, operation="resources"))
    assert env.gate.calls[-1][0] == payload


def test_manifest_runs_under_file_authority(env):
    result = call(env, "files_manifest")
    assert result["files"] == []
    assert (env.authority.entered, env.authority.exited) == (1, 1)
