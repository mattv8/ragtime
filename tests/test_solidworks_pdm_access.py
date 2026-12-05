import asyncio
import functools
import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ragtime.core.security import require_admin
from ragtime.indexer import pdm_service
from ragtime.solidworks import pdm_access, routes
from ragtime.solidworks.pdm_link import PdmLink
from ragtime.solidworks.routes import router
from ragtime.solidworks.service import SolidworksService
from ragtime.solidworks.transport import SolidworksTransportError

PASSWORD = "a-super-secret-password"
CONFIG = {
    "id": "solidworks",
    "allow_write": True,
    "connection_config": {
        "pdm_links": [{"pdm_tool_id": "pdm", "allow_write": False, "approved_folders": ["\\Approved\\Child"]}],
    },
}
CONTEXT = {"pdm": {"vault": "Vault", "approved_folders": []}, "allow_write": False}


def async_test(function):
    @functools.wraps(function)
    def run(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return run


def plan(applied=False):
    return {
        "vault": "Vault",
        "connected_user": "user",
        "admin_user": "Admin",
        "group": {"name": "Ragtime access (user)", "exists": True},
        "write": False,
        "write_activation": False,
        "changes": [],
        "unchanged": 1,
        "notes": [],
        "plan_hash": "a" * 64,
        "applied": applied,
        "verified": True if applied else None,
    }


class Transport:
    def __init__(self):
        self.requests = []
        self.failure = None
        self.statuses = {}
        self.changes = []
        self.timeouts = []
        self.write_activation = None

    async def call(self, request, *, timeout_seconds, via_stdin=False):
        self.requests.append((request, via_stdin))
        self.timeouts.append(timeout_seconds)
        response = {"id": request["id"], "operation": request["operation"], "ok": self.failure is None}
        if self.failure:
            response["error"] = self.failure
        elif request["operation"] == "pdm.files.readable":
            response["result"] = {
                "user": "user",
                "items": [{"vault_path": path, "status": self.statuses[path]} for path in request["arguments"]["paths"]],
            }
        else:
            response["result"] = plan(request["operation"].endswith("apply"))
            response["result"]["changes"] = self.changes
            response["result"]["write_activation"] = (
                self.write_activation
                if self.write_activation is not None
                else any(
                    change["kind"] == "state" and any(right in change["add"] for right in ("check_out_file", "add_or_rename_file")) for change in self.changes
                )
            )
        return response


class FakeAccessService(pdm_access.PdmAccessService):
    async def preview(self, *args, principal_id="admin-1", **kwargs):
        return await super().preview(*args, principal_id=principal_id, **kwargs)

    async def apply(self, *args, principal_id="admin-1", **kwargs):
        return await super().apply(*args, principal_id=principal_id, **kwargs)


@pytest.fixture
def access(monkeypatch):
    transport = Transport()
    link = PdmLink("pdm", "PDM", "idx", "Vault")
    monkeypatch.setattr(pdm_access, "resolve_pdm_links", AsyncMock(return_value=[link]))
    monkeypatch.setattr(pdm_access, "resolve_link_index_name", AsyncMock(return_value="idx"))
    monkeypatch.setattr(pdm_access.pdm_rights_service, "pdm_context", AsyncMock(side_effect=lambda *_: (json.loads(json.dumps(CONTEXT)), 30)))
    monkeypatch.setattr(pdm_access.pdm_rights_service, "transport_factory", lambda _: transport)
    monkeypatch.setattr(pdm_access.repository, "get_tool_config", AsyncMock(return_value=SimpleNamespace(tool_type="solidworks", model_dump=lambda: CONFIG)))
    monkeypatch.setattr(pdm_access.SolidworksHostStatusService, "host_status", AsyncMock(return_value={"host_version": "0.7.0", "error": None}))
    return FakeAccessService(), transport


@async_test
async def test_grouping_and_root(access, monkeypatch):
    service, transport = access
    samples = {"\\": ["\\root.txt"], "\\A": ["\\A\\one", "\\A\\two"], "\\B": ["\\B\\one"]}
    transport.statuses = {"\\root.txt": "not_found", "\\A\\one": "denied", "\\A\\two": "readable", "\\B\\one": "denied"}
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value=samples))
    result = await service.check(CONFIG, "pdm")
    assert [item["status"] for item in result["folders"]] == ["unknown", "readable", "denied"]
    assert result["summary"] == {"total": 3, "readable": 1, "denied": 1, "unknown": 1}
    assert transport.requests[0][1] is False


@async_test
async def test_empty_index(access, monkeypatch):
    service, transport = access
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value={}))
    result = await service.check(CONFIG, "pdm")
    assert not result["checked"] and result["error"]["code"] == "no_index"
    assert result["host_key_pinned"] is False
    assert not transport.requests


@async_test
async def test_check_reports_pinning_for_success_and_failure(access, monkeypatch):
    service, transport = access
    config = {**CONFIG, "connection_config": {**CONFIG["connection_config"], "host_keys": ["pinned"]}}
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value={"\\": ["\\file"]}))
    transport.statuses = {"\\file": "readable"}
    success = await service.check(config, "pdm")
    assert success["host_key_pinned"] is True
    transport.failure = {"code": "unknown_operation", "details": {}}
    failure = await service.check(config, "pdm")
    assert failure["host_key_pinned"] is True and failure["error"]["code"] == "host_update_required"


@async_test
async def test_check_batches_at_fifty_paths(access, monkeypatch):
    service, transport = access
    samples = {f"\\Folder{i}": [f"\\Folder{i}\\a", f"\\Folder{i}\\b"] for i in range(40)}
    transport.statuses = {path: "readable" for paths in samples.values() for path in paths}
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value=samples))
    result = await service.check(CONFIG, "pdm")
    assert result["summary"]["readable"] == 40
    assert [len(request["arguments"]["paths"]) for request, _ in transport.requests] == [50, 30]


@async_test
async def test_long_paths_fit_two_bounded_requests(access, monkeypatch):
    service, transport = access
    samples = {f"\\Folder{i}": [f"\\Folder{i}\\" + "a" * 240] for i in range(40)}
    transport.statuses = {path: "readable" for paths in samples.values() for path in paths}
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value=samples))
    result = await service.check(CONFIG, "pdm")
    assert result["checked"]
    assert 0 < result["summary"]["total"] <= 40
    assert len(transport.requests) <= 2
    assert result["summary"]["readable"] == result["summary"]["total"]


@async_test
async def test_preview_apply_password_never_logged_or_returned(access, caplog):
    service, transport = access
    with caplog.at_level("INFO"):
        preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
        result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert preview["plan"]["applied"] is False
    assert result["plan"]["applied"] is True
    assert all(stdin for _, stdin in transport.requests)
    assert PASSWORD not in caplog.text
    assert PASSWORD not in json.dumps([preview, result])


@async_test
async def test_success_log_never_includes_agent_text(access, monkeypatch, caplog):
    service, _ = access
    preview = plan()
    applied = plan(applied=True)
    applied["group"] = {"name": PASSWORD, "exists": True}
    applied["vault"] = PASSWORD
    monkeypatch.setattr(pdm_access.pdm_rights_service, "_call", AsyncMock(side_effect=[(preview, None), (applied, None)]))
    with caplog.at_level("INFO"):
        await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert "PDM access granted: tool=solidworks pdm_tool=pdm principal=admin-1 changes=0 verified=True" in caplog.text
    assert PASSWORD not in caplog.text


@async_test
async def test_short_password_does_not_hide_agent_result(access, monkeypatch):
    service, _ = access
    returned = plan()
    returned["notes"] = ["a normal note"]
    monkeypatch.setattr(pdm_access.pdm_rights_service, "_call", AsyncMock(return_value=(returned, None)))
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr("a"))
    assert result["plan"]["notes"] == ["a normal note"]


@async_test
async def test_rejects_apply_without_verification(access, monkeypatch):
    service, _ = access
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    returned = plan(applied=True)
    returned["verified"] = None
    monkeypatch.setattr(pdm_access.pdm_rights_service, "_call", AsyncMock(return_value=(returned, None)))
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["error"]["code"] == "outcome_unknown"


@async_test
@pytest.mark.parametrize(
    ("code", "details", "expected"),
    [
        ("pdm_admin_login_failed", {}, "pdm_admin_login_failed"),
        ("pdm_admin_not_authorized", {}, "pdm_admin_not_authorized"),
        ("pdm_conflict", {"reason": "plan_changed"}, "plan_changed"),
        ("unknown_operation", {}, "host_update_required"),
        ("pdm_error", {"reason": "user_not_found"}, "pdm_error"),
        ("pdm_error", {"stage": "folder_permissions"}, "apply_failed"),
        ("pdm_access_outcome_unknown", {}, "outcome_unknown"),
        ("pdm_conflict", {"reason": "group_has_other_members"}, "group_has_other_members"),
        ("pdm_conflict", {"reason": "group_has_other_permissions"}, "group_has_other_permissions"),
        ("pdm_conflict", {"reason": "group_name_too_long"}, "group_name_too_long"),
        ("host_busy", {}, "host_busy"),
    ],
)
async def test_admin_errors_are_safe(access, code, details, expected):
    service, transport = access
    transport.failure = {"code": code, "details": details, "message": PASSWORD}
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["error"]["code"] == expected
    assert PASSWORD not in json.dumps(result)


@async_test
async def test_old_agent_check(access, monkeypatch):
    service, transport = access
    transport.failure = {"code": "unknown_operation", "details": {}}
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value={"\\": ["\\a"]}))
    result = await service.check(CONFIG, "pdm")
    assert result["error"]["code"] == "host_update_required"
    assert "check file access" in result["error"]["message"]


@async_test
async def test_scope_ancestor_and_acknowledgment(access, monkeypatch):
    service, transport = access
    link = PdmLink("pdm", "PDM", "idx", "Vault", True, ("\\Approved\\Child",))
    monkeypatch.setattr(pdm_access, "resolve_pdm_links", AsyncMock(return_value=[link]))
    saved = {**CONFIG, "connection_config": {"pdm_links": [{"pdm_tool_id": "pdm", "allow_write": True, "approved_folders": ["\\Approved\\Child"]}]}}
    monkeypatch.setattr(pdm_access.repository, "get_tool_config", AsyncMock(return_value=SimpleNamespace(tool_type="solidworks", model_dump=lambda: saved)))
    transport.changes = [{"kind": "state", "target": "Workflow / State", "add": ["check_out_file"], "remove": []}]
    rights = {"read": True, "add_files": True, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))
    monkeypatch.setattr(
        pdm_access.pdm_rights_service,
        "folders",
        AsyncMock(
            return_value={
                "error": None,
                "items": [{"vault_path": "\\Approved", "rights": rights}, {"vault_path": "\\Leak", "rights": rights}],
                "next_offset": None,
                "snapshot": "a" * 64,
            }
        ),
    )
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert preview["write_scope"]["root"] is True
    assert preview["write_scope"]["folders"] == ["\\Approved", "\\Leak"]
    assert preview["write_scope"]["complete"] is True
    request, via_stdin = transport.requests[0]
    assert via_stdin
    assert request["context"]["allow_write"] is True
    assert request["context"]["pdm"]["approved_folders"] == ["\\Approved\\Child"]
    assert 1 <= request["context"]["deadline_seconds"] <= transport.timeouts[0]
    with pytest.raises(HTTPException) as error:
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert error.value.status_code == 409
    assert len(transport.requests) == 1
    with pytest.raises(HTTPException) as changed:
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, "f" * 64)
    detail = cast(dict, changed.value.detail)
    assert detail["code"] == "write_scope_changed"
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, preview["write_scope"]["hash"])
    assert result["plan"]["applied"]


@async_test
async def test_old_agent_rejected_before_sending_credentials(access, monkeypatch):
    service, transport = access
    monkeypatch.setattr(pdm_access.SolidworksHostStatusService, "host_status", AsyncMock(return_value={"host_version": "0.6.0", "error": None}))
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["error"]["code"] == "host_update_required"
    assert result["host_key_pinned"] is False
    assert not transport.requests


@async_test
async def test_group_conflict_preserves_agent_group_name(access):
    service, transport = access
    message = "A PDM group named Ragtime access (user) already exists and has other members. Rename or remove it in PDM Administration."
    transport.failure = {"code": "pdm_conflict", "details": {"reason": "group_has_other_members"}, "message": message}
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["error"]["message"] == message


@async_test
async def test_group_other_permissions_message(access):
    service, transport = access
    message = "A PDM group named Ragtime access (user) already exists and has permissions Ragtime doesn't manage. Remove those permissions or rename the group in PDM Administration."
    transport.failure = {"code": "pdm_conflict", "details": {"reason": "group_has_other_permissions"}, "message": message}
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["error"]["code"] == "group_has_other_permissions"
    assert result["error"]["message"] == message


@async_test
async def test_partial_apply_recovery_membership_requires_acknowledgment(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "add_member", "target": "user", "add": [], "remove": []}]
    transport.write_activation = True
    scope = {"root": False, "folders": [], "complete": True, "hash": "e" * 64}
    monkeypatch.setattr(service, "_scope", AsyncMock(return_value=scope))
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert preview["plan"]["write_activation"] is True
    with pytest.raises(HTTPException) as error:
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert cast(dict, error.value.detail)["code"] == "write_scope_not_acknowledged"
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, scope["hash"])
    assert result["plan"]["applied"] is True


@async_test
async def test_false_write_activation_does_not_request_acknowledgment(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["check_out_file"], "remove": []}]
    transport.write_activation = False
    scan = AsyncMock(side_effect=AssertionError("scope should not be scanned"))
    monkeypatch.setattr(service, "_scope", scan)
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["plan"]["applied"] is True
    scan.assert_not_awaited()


@async_test
async def test_invalid_write_activation_is_rejected(access, monkeypatch):
    service, _ = access
    malformed = plan()
    malformed["write_activation"] = "true"
    monkeypatch.setattr(pdm_access.pdm_rights_service, "_call", AsyncMock(return_value=(malformed, None)))
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["error"]["code"] == "internal_error"


@async_test
async def test_create_group_failure_and_unknown_apply_outcome(access):
    service, transport = access
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    transport.failure = {"code": "pdm_error", "details": {"stage": "create_group", "member_added": False}}
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["error"]["code"] == "apply_failed"
    assert result["error"]["stage"] == "create_group"
    assert result["error"]["member_added"] is False
    assert "nothing was changed" in result["error"]["message"]
    transport.failure = None
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    transport.failure = {"code": "pdm_access_outcome_unknown", "details": {}}
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["error"]["code"] == "outcome_unknown"


@async_test
async def test_apply_transport_timeout_is_unknown_outcome(access, monkeypatch):
    service, _ = access
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    monkeypatch.setattr(pdm_access.pdm_rights_service, "_call", AsyncMock(return_value=(None, {"code": "operation_timeout"})))
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["error"]["code"] == "outcome_unknown"


@async_test
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("lost", "outcome_unknown"),
        ("malformed_envelope", "outcome_unknown"),
        ("malformed_success", "outcome_unknown"),
        ("auth", "ssh_auth_failed"),
    ],
)
async def test_unconfirmed_apply_results(access, monkeypatch, failure, expected):
    service, transport = access
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))

    async def broken(request, *, timeout_seconds, via_stdin=False):
        if failure == "lost":
            raise SolidworksTransportError("no_response", "lost response")
        if failure == "auth":
            raise SolidworksTransportError("ssh_auth_failed", "authentication failed")
        if failure == "malformed_envelope":
            return {"ok": True}
        return {"id": request["id"], "operation": request["operation"], "ok": True, "result": {}}

    monkeypatch.setattr(transport, "call", broken)
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["error"]["code"] == expected


@async_test
async def test_scope_scans_pages_and_ancestors_without_backoff(access, monkeypatch):
    service, _ = access
    rights = {"read": True, "add_files": True, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))

    async def folders(config, tool, path, offset, snapshot, **kwargs):
        assert kwargs["update_backoff"] is False
        item = "\\Late" if path == "\\" and offset else "\\Approved\\Sibling"
        if path == "\\" and offset == 0:
            return {"error": None, "items": [], "next_offset": 50, "snapshot": "a" * 64}
        return {"error": None, "items": [{"vault_path": item, "rights": rights}], "next_offset": None, "snapshot": "a" * 64}

    monkeypatch.setattr(pdm_access.pdm_rights_service, "folders", folders)
    result = await service._scope(CONFIG, "pdm", ("\\Approved\\Child",), "a" * 64)
    assert result["folders"] == ["\\Approved\\Sibling", "\\Late"]
    assert result["complete"] is True


@async_test
async def test_writable_ancestor_is_in_scope(access, monkeypatch):
    service, _ = access
    rights = {"read": True, "add_files": True, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))
    monkeypatch.setattr(
        pdm_access.pdm_rights_service,
        "folders",
        AsyncMock(
            return_value={
                "error": None,
                "items": [{"vault_path": "\\Engineering", "rights": rights}],
                "next_offset": None,
                "snapshot": "a" * 64,
            }
        ),
    )
    scope = await service._scope(CONFIG, "pdm", ("\\Engineering\\Ragtime",), "a" * 64)
    assert scope["folders"] == ["\\Engineering"]


@async_test
async def test_state_add_requires_ack_even_with_no_leaks(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["add_or_rename_file"], "remove": []}]
    no_rights = {"read": True, "add_files": False, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": no_rights}}))
    monkeypatch.setattr(
        pdm_access.pdm_rights_service,
        "folders",
        AsyncMock(
            return_value={
                "error": None,
                "items": [],
                "next_offset": None,
                "snapshot": "a" * 64,
            }
        ),
    )
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert preview["write_scope"]["root"] is False and preview["write_scope"]["folders"] == []
    with pytest.raises(HTTPException):
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert len(transport.requests) == 1


@async_test
async def test_admin_error_does_not_touch_backoff(access, monkeypatch):
    service, transport = access
    backoff = AsyncMock()
    monkeypatch.setattr(pdm_access, "_update_backoff", backoff)
    transport.failure = {"code": "pdm_admin_login_failed", "details": {}}
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    backoff.assert_not_called()
    transport.failure = None
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    backoff.assert_not_called()


@async_test
async def test_failed_admin_logins_are_throttled_and_expire(access, monkeypatch):
    service, transport = access
    clock = [1000.0]
    monkeypatch.setattr(pdm_access, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    status = AsyncMock(return_value={"host_version": "0.7.0", "error": None})
    monkeypatch.setattr(pdm_access.SolidworksHostStatusService, "host_status", status)
    transport.failure = {"code": "pdm_admin_login_failed", "details": {}}
    for _ in range(5):
        result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
        assert result["error"]["code"] == "pdm_admin_login_failed"
    assert len(transport.requests) == 5
    blocked = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert blocked["error"]["code"] == "too_many_attempts"
    blocked_apply = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert blocked_apply["error"]["code"] == "too_many_attempts"
    assert len(transport.requests) == 5
    assert status.await_count == 5
    assert PASSWORD not in repr(service._login_failures)
    clock[0] += 901
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert len(transport.requests) == 6


@async_test
async def test_successful_preview_clears_failed_admin_logins(access):
    service, transport = access
    transport.failure = {"code": "pdm_admin_login_failed", "details": {}}
    for _ in range(4):
        await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    transport.failure = None
    success = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert success["error"] is None
    assert not service._login_failures
    transport.failure = {"code": "pdm_admin_login_failed", "details": {}}
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["error"]["code"] == "pdm_admin_login_failed"


@async_test
async def test_login_throttle_keys_are_isolated_and_bounded(access, monkeypatch):
    service, transport = access
    monkeypatch.setattr(pdm_access, "_MAX_LOGIN_BUCKETS", 2)
    clock = [1000.0]
    monkeypatch.setattr(pdm_access, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    transport.failure = {"code": "pdm_admin_login_failed", "details": {}}
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), principal_id="admin-1")
    for _ in range(5):
        clock[0] += 1
        await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), principal_id="admin-2")
    clock[0] += 1
    clean = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), principal_id="admin-3")
    assert clean["error"]["code"] == "pdm_admin_login_failed"
    blocked = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), principal_id="admin-2")
    assert blocked["error"]["code"] == "too_many_attempts"
    assert len(service._login_failures) == 2
    assert {key[0] for key in service._login_failures} == {"admin-2", "admin-3"}
    assert len(transport.requests) == 7


def test_failed_login_limit_is_scoped_to_all_key_components():
    service = pdm_access.PdmAccessService()
    key = ("user-1", "tool-1", "pdm-1", "hash-1")
    for _ in range(5):
        service._record_login_failure(key)
    assert service._login_blocked(key)
    for other in (
        ("user-2", "tool-1", "pdm-1", "hash-1"),
        ("user-1", "tool-2", "pdm-1", "hash-1"),
        ("user-1", "tool-1", "pdm-2", "hash-1"),
        ("user-1", "tool-1", "pdm-1", "hash-2"),
    ):
        assert not service._login_blocked(other)


def test_login_capacity_prunes_expired_before_evicting_recent(monkeypatch):
    service = pdm_access.PdmAccessService()
    monkeypatch.setattr(pdm_access, "_MAX_LOGIN_BUCKETS", 2)
    clock = [1000.0]
    monkeypatch.setattr(pdm_access, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    old = ("u1", "tool", "pdm", "a")
    recent = ("u2", "tool", "pdm", "b")
    new = ("u3", "tool", "pdm", "c")
    service._record_login_failure(old)
    clock[0] += 800
    service._record_login_failure(recent)
    clock[0] += 101
    service._record_login_failure(new)
    assert set(service._login_failures) == {recent, new}


@async_test
async def test_saved_config_controls_write_and_pinning(access, monkeypatch):
    service, transport = access
    saved = {**CONFIG, "allow_write": False, "connection_config": {**CONFIG["connection_config"], "host_keys": ["pinned"]}}
    monkeypatch.setattr(pdm_access.repository, "get_tool_config", AsyncMock(return_value=SimpleNamespace(tool_type="solidworks", model_dump=lambda: saved)))
    result = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert result["host_key_pinned"] is True
    assert transport.requests[0][0]["context"]["allow_write"] is False


@async_test
async def test_write_enabled_without_state_additions_never_scans(access, monkeypatch):
    service, transport = access
    saved = {**CONFIG, "connection_config": {"pdm_links": [{"pdm_tool_id": "pdm", "allow_write": True, "approved_folders": ["\\Approved"]}]}}
    monkeypatch.setattr(pdm_access.repository, "get_tool_config", AsyncMock(return_value=SimpleNamespace(tool_type="solidworks", model_dump=lambda: saved)))
    scan = AsyncMock(side_effect=AssertionError("scope should not be scanned"))
    monkeypatch.setattr(service, "_scope", scan)
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert preview["write_scope"] is None and transport.requests[0][0]["context"]["allow_write"] is True
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, None)
    assert result["plan"]["applied"]
    scan.assert_not_awaited()


@async_test
async def test_scope_stops_at_page_cap(access, monkeypatch):
    service, _ = access
    rights = {"read": True, "add_files": False, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))
    calls = []

    async def folders(config, tool, path, offset, snapshot, **kwargs):
        calls.append((path, offset))
        return {"error": None, "items": [], "next_offset": offset + 50, "snapshot": "a" * 64}

    monkeypatch.setattr(pdm_access.pdm_rights_service, "folders", folders)
    result = await service._scope(CONFIG, "pdm", ("\\A",), "a" * 64)
    assert result["complete"] is False
    assert len(calls) == 10


@async_test
async def test_two_previews_bind_root_and_admin(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["check_out_file"], "remove": []}]
    rights = {"read": True, "add_files": False, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))
    monkeypatch.setattr(
        pdm_access.pdm_rights_service, "folders", AsyncMock(return_value={"error": None, "items": [], "next_offset": None, "snapshot": "a" * 64})
    )
    first = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), principal_id="admin-1")
    rights["add_files"] = True
    second = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), principal_id="admin-1")
    assert first["write_scope"]["hash"] != second["write_scope"]["hash"]
    with pytest.raises(HTTPException) as stale:
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, first["write_scope"]["hash"], principal_id="admin-1")
    assert cast(dict, stale.value.detail)["code"] == "write_scope_changed"
    other = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, second["write_scope"]["hash"], principal_id="admin-2")
    assert other["error"]["code"] == "plan_changed"
    assert all(request["operation"] != "pdm.access.apply" for request, _ in transport.requests)


@async_test
@pytest.mark.parametrize(("approved", "sibling"), [("\\Strasse", "\\Straße"), ("\\I", "\\ı")])
async def test_ordinal_approval_keeps_ambiguous_sibling(access, monkeypatch, approved, sibling):
    service, _ = access
    rights = {"read": True, "add_files": True, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))
    monkeypatch.setattr(
        pdm_access.pdm_rights_service,
        "folders",
        AsyncMock(return_value={"error": None, "items": [{"vault_path": sibling, "rights": rights}], "next_offset": None, "snapshot": "a" * 64}),
    )
    scope = await service._scope(CONFIG, "pdm", (approved,), "a" * 64)
    assert scope["folders"] == [sibling]


@async_test
async def test_bad_sample_is_skipped_without_losing_good_sample(access, monkeypatch):
    service, transport = access
    samples = {"\\A": ["\\A\\bad?.sldprt", "\\A\\good.sldprt"], "\\B": ["\\B\\" + "😀" * 130]}
    transport.statuses = {"\\A\\good.sldprt": "readable"}
    monkeypatch.setattr(pdm_access, "sample_pdm_paths_by_top_folder", AsyncMock(return_value=samples))
    result = await service.check(CONFIG, "pdm")
    assert result["summary"]["readable"] == 1
    assert transport.requests[0][0]["arguments"]["paths"] == ["\\A\\good.sldprt"]


@async_test
async def test_apply_has_fresh_deadline_after_scope_scan(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["check_out_file"], "remove": []}]
    clock = [1000.0]
    monkeypatch.setattr(pdm_access, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    async def scope(config, tool, approved, plan_hash, *, progress=None):
        clock[0] += 40
        return {"root": False, "folders": [], "complete": True, "hash": "e" * 64}

    monkeypatch.setattr(service, "_scope", scope)
    await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, "e" * 64)
    assert result["plan"]["applied"]
    request, _ = transport.requests[-1]
    assert transport.timeouts[-1] == 60
    assert 1 <= request["context"]["deadline_seconds"] <= transport.timeouts[-1]


@async_test
async def test_scope_timeout_is_bounded_and_marked_incomplete(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["check_out_file"], "remove": []}]

    async def timed_out(coroutine, *, timeout):
        assert timeout == 60
        coroutine.close()
        raise TimeoutError

    monkeypatch.setattr(pdm_access.asyncio, "wait_for", timed_out)
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    assert preview["write_scope"]["complete"] is False
    assert len(preview["write_scope"]["hash"]) == 64


@async_test
@pytest.mark.parametrize("changed", [False, True])
async def test_scope_timeout_preserves_findings_and_acknowledgment(access, monkeypatch, changed):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["check_out_file"], "remove": []}]
    rights = {"read": True, "add_files": True, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": rights}}))
    folder = ["\\Leak"]

    async def children(config, tool, path, offset, snapshot, **kwargs):
        if offset == 0:
            return {"error": None, "items": [{"vault_path": folder[0], "rights": rights}], "next_offset": 50, "snapshot": "a" * 64}
        await asyncio.Event().wait()

    monkeypatch.setattr(pdm_access.pdm_rights_service, "folders", children)
    wait_for = asyncio.wait_for

    async def short_wait(coroutine, *, timeout):
        assert timeout == 60
        return await wait_for(coroutine, timeout=0.01)

    monkeypatch.setattr(pdm_access.asyncio, "wait_for", short_wait)
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    scope = preview["write_scope"]
    assert scope["root"] is True
    assert scope["folders"] == ["\\Leak"]
    assert scope["complete"] is False
    assert scope["hash"] == pdm_access._scope_hash("a" * 64, True, ["\\Leak"], False)
    if changed:
        folder[0] = "\\Other"
        with pytest.raises(HTTPException) as error:
            await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, scope["hash"])
        assert cast(dict, error.value.detail)["code"] == "write_scope_changed"
        assert len(transport.requests) == 1
    else:
        result = await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, scope["hash"])
        assert result["plan"]["applied"] is True
        assert result["write_scope"] == scope


@async_test
async def test_root_rights_change_invalidates_acknowledgment(access, monkeypatch):
    service, transport = access
    transport.changes = [{"kind": "state", "target": "W / S", "add": ["check_out_file"], "remove": []}]
    root = {"read": True, "add_files": False, "check_out": False, "add_folders": False}
    monkeypatch.setattr(pdm_access.pdm_rights_service, "rights", AsyncMock(return_value={"error": None, "root": {"checked": True, "rights": root}}))
    monkeypatch.setattr(
        pdm_access.pdm_rights_service,
        "folders",
        AsyncMock(
            return_value={
                "error": None,
                "items": [],
                "next_offset": None,
                "snapshot": "a" * 64,
            }
        ),
    )
    preview = await service.preview(CONFIG, "pdm", "Admin", SecretStr(PASSWORD))
    root["add_files"] = True
    with pytest.raises(HTTPException) as changed:
        await service.apply(CONFIG, "pdm", "Admin", SecretStr(PASSWORD), "a" * 64, preview["write_scope"]["hash"])
    assert cast(dict, changed.value.detail)["code"] == "write_scope_changed"


@async_test
@pytest.mark.parametrize("operation", ["pdm.files.readable", "pdm.access.preview", "pdm.access.apply"])
async def test_chat_refuses_admin_operations(operation):
    result = json.loads(await SolidworksService().execute({}, operation))
    assert result["error"]["code"] == "unknown_operation"


@async_test
async def test_describe_hides_all_access_operations():
    operations = ["pdm.files.readable", "pdm.access.preview", "pdm.access.apply"]

    class DescribeTransport:
        async def call(self, request, *, timeout_seconds):
            return {
                "id": request["id"],
                "operation": "describe",
                "ok": True,
                "result": {"operations": [{"name": name} for name in operations]},
            }

    result = await SolidworksService()._describe(DescribeTransport(), None, {}, 30, {})  # type: ignore[arg-type]
    assert not {item["name"] for item in result["result"]["operations"]} & set(operations)


def test_validation_never_echoes_password(caplog):
    app = FastAPI()
    global_handler = AsyncMock(return_value=JSONResponse(status_code=422, content={"error": "global"}))
    app.add_exception_handler(RequestValidationError, global_handler)
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin-1")
    client = TestClient(app)
    with caplog.at_level("DEBUG"):
        response = client.post(
            "/indexes/solidworks/tools/test/pdm/access/apply",
            json={
                "pdm_tool_id": "pdm",
                "admin_user": "",
                "admin_password": PASSWORD,
                "plan_hash": "invalid",
            },
        )
    assert response.status_code == 422
    assert response.headers["cache-control"] == "no-store"
    assert PASSWORD not in response.text
    assert PASSWORD not in caplog.text
    malformed = client.post(
        "/indexes/solidworks/tools/test/pdm/access/preview", content='{"admin_password":"secret",', headers={"content-type": "application/json"}
    )
    invalid = client.post(
        "/indexes/solidworks/tools/test/pdm/access/preview", json={"pdm_tool_id": "pdm", "admin_user": "Admin", "admin_password": PASSWORD * 20}
    )
    assert malformed.status_code == invalid.status_code == 422
    global_handler.assert_not_awaited()
    assert PASSWORD not in invalid.text and "secret" not in malformed.text


@pytest.mark.parametrize("operation", ["preview", "apply"])
def test_declared_oversized_access_body_is_rejected_before_auth(operation, monkeypatch):
    app = FastAPI()
    app.include_router(router)
    auth = AsyncMock(return_value=SimpleNamespace(id="admin-1"))
    app.dependency_overrides[require_admin] = auth
    service = AsyncMock()
    monkeypatch.setattr(routes.pdm_access_service, operation, service)
    response = TestClient(app).post(
        f"/indexes/solidworks/tools/test/pdm/access/{operation}",
        content=b"{}",
        headers={"content-type": "application/json", "content-length": "16385"},
    )
    assert response.status_code == 413
    assert response.json() == {"code": "request_too_large"}
    assert response.headers["cache-control"] == "no-store"
    auth.assert_not_awaited()
    service.assert_not_awaited()


@pytest.mark.parametrize("operation", ["preview", "apply"])
def test_chunked_oversized_access_body_is_rejected(operation, monkeypatch, caplog):
    app = FastAPI()
    app.include_router(router)
    auth = AsyncMock(return_value=SimpleNamespace(id="admin-1"))
    app.dependency_overrides[require_admin] = auth
    service = AsyncMock()
    monkeypatch.setattr(routes.pdm_access_service, operation, service)
    with caplog.at_level("DEBUG"):
        response = TestClient(app).post(
            f"/indexes/solidworks/tools/test/pdm/access/{operation}",
            content=iter([b"x" * 9000, b"y" * 9000]),
            headers={"content-type": "application/json", "transfer-encoding": "chunked"},
        )
    assert response.status_code == 413
    assert response.json() == {"code": "request_too_large"}
    assert "x" * 100 not in caplog.text
    auth.assert_not_awaited()
    service.assert_not_awaited()


@async_test
async def test_chunked_access_stream_stops_reading_at_limit(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    auth = AsyncMock(return_value=SimpleNamespace(id="admin-1"))
    app.dependency_overrides[require_admin] = auth
    service = AsyncMock()
    monkeypatch.setattr(routes.pdm_access_service, "preview", service)
    chunks = [
        {"type": "http.request", "body": b"a" * 9000, "more_body": True},
        {"type": "http.request", "body": b"b" * 9000, "more_body": True},
        {"type": "http.request", "body": b"c", "more_body": False},
    ]
    sent = []

    async def receive():
        return chunks.pop(0)

    async def send(message):
        sent.append(message)

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/indexes/solidworks/tools/test/pdm/access/preview",
            "raw_path": b"/indexes/solidworks/tools/test/pdm/access/preview",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
            "client": ("127.0.0.1", 1),
            "server": ("localhost", 80),
        },
        receive,
        send,
    )
    assert sent[0]["status"] == 413
    assert len(chunks) == 1
    auth.assert_not_awaited()
    service.assert_not_awaited()


def test_invalid_control_character_does_not_echo_password():
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin-1")
    response = TestClient(app).post(
        "/indexes/solidworks/tools/test/pdm/access/preview",
        json={
            "pdm_tool_id": "pdm",
            "admin_user": "bad\u0085name",
            "admin_password": PASSWORD,
        },
    )
    assert response.status_code == 422
    assert PASSWORD not in response.text


def test_apply_acknowledgment_409_shape(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin-1")
    monkeypatch.setattr(routes, "_tool_config", AsyncMock(return_value=CONFIG))
    monkeypatch.setattr(
        routes.pdm_access_service, "apply", AsyncMock(side_effect=HTTPException(status_code=409, detail={"code": "write_scope_not_acknowledged"}))
    )
    response = TestClient(app).post(
        "/indexes/solidworks/tools/test/pdm/access/apply",
        json={
            "pdm_tool_id": "pdm",
            "admin_user": "Admin",
            "admin_password": PASSWORD,
            "plan_hash": "a" * 64,
        },
    )
    assert response.status_code == 409
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"detail": {"code": "write_scope_not_acknowledged"}}
    assert PASSWORD not in response.text


def test_check_error_responses_report_pinning(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin-1")
    config = {**CONFIG, "connection_config": {**CONFIG["connection_config"], "host_keys": ["pinned"]}}
    monkeypatch.setattr(routes, "_tool_config", AsyncMock(return_value=config))
    monkeypatch.setattr(routes.pdm_access_service, "check", AsyncMock(side_effect=HTTPException(status_code=409, detail={"code": "pdm_link_not_saved"})))
    client = TestClient(app)
    response = client.post("/indexes/solidworks/tools/test/pdm/access/check", json={"pdm_tool_id": "missing"})
    assert response.status_code == 409 and response.json() == {"detail": {"code": "pdm_link_not_saved"}, "host_key_pinned": True}
    invalid = client.post("/indexes/solidworks/tools/test/pdm/access/check", json={})
    assert invalid.status_code == 422 and invalid.json()["host_key_pinned"] is False


@pytest.mark.parametrize("path", ["\\A\\ bad", "\\A\\bad.", "\\A\\..\\bad", "\\A\\bad*", "\\A\\\\bad", "\\A\\bad\x01", "\\A\\" + "😀" * 130])
def test_sample_path_rejects_agent_invalid_paths(path):
    assert not pdm_service.valid_pdm_sample_path(path)


def test_successful_preview_is_not_cached_by_browser(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin-1")
    monkeypatch.setattr(routes, "_tool_config", AsyncMock(return_value=CONFIG))
    preview = AsyncMock(return_value={"plan": plan(), "write_scope": None, "error": None, "host_key_pinned": False})
    monkeypatch.setattr(routes.pdm_access_service, "preview", preview)
    response = TestClient(app).post(
        "/indexes/solidworks/tools/test/pdm/access/preview",
        json={
            "pdm_tool_id": "pdm",
            "admin_user": "Admin",
            "admin_password": PASSWORD,
        },
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert PASSWORD not in response.text
    assert preview.call_args.kwargs["principal_id"] == "admin-1"


def test_unexpected_failure_logs_only_phase_and_type(monkeypatch, caplog):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin-1")
    monkeypatch.setattr(routes, "_tool_config", AsyncMock(return_value=CONFIG))
    monkeypatch.setattr(routes.pdm_access_service, "preview", AsyncMock(side_effect=RuntimeError(PASSWORD)))
    with caplog.at_level("ERROR"):
        response = TestClient(app).post(
            "/indexes/solidworks/tools/test/pdm/access/preview",
            json={
                "pdm_tool_id": "pdm",
                "admin_user": "Admin",
                "admin_password": PASSWORD,
            },
        )
    assert response.status_code == 500
    assert "phase=handler exception=RuntimeError" in caplog.text
    assert PASSWORD not in caplog.text and PASSWORD not in response.text


@async_test
async def test_sample_paths_uses_bounded_query_and_groups_root(monkeypatch):
    db = SimpleNamespace(
        query_raw=AsyncMock(
            return_value=[
                {"filename": "one.SLDPRT", "folder_paths": ["\\Folder"]},
                {"filename": "root.txt", "folder_paths": ["\\"]},
                {"filename": "two.SLDASM", "folder_paths": ["\\Folder\\Sub"]},
            ]
        )
    )
    monkeypatch.setattr(pdm_service, "get_db", AsyncMock(return_value=db))
    result = await pdm_service.sample_pdm_paths_by_top_folder("idx")
    assert result == {"\\Folder": ["\\Folder\\one.SLDPRT", "\\Folder\\Sub\\two.SLDASM"], "\\": ["\\root.txt"]}
    assert "LIMIT 10000" in db.query_raw.call_args.args[0]
