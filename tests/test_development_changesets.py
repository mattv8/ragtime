import asyncio
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from ragtime.core.runtime_manager_client import RuntimeSessionStale
from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_changesets import Write, _ChangesetRun, _upsert_request, count_matches, parse_changeset
from ragtime.userspace.development_service import development_service


def test_exact_file_read_pages_preserve_raw_line_terminators_and_unicode():
    content = "first\r\nsecond\rthird\nlast\u2028value"
    principal = DevelopmentPrincipal(
        user_id="user",
        is_admin=False,
        credential_id="credential",
        workspace_id="workspace",
        scopes=frozenset({"read"}),
        auth_source="workspace_credential",
    )
    file = SimpleNamespace(path="file.txt", content=content, updated_at=None)

    async def read_pages():
        first = await development_service._read_with_hash(principal, "workspace", "file.txt", max_lines=2, exact=True)
        second = await development_service._read_with_hash(principal, "workspace", "file.txt", start_line=first["next_start_line"], exact=True)
        return first, second

    with patch("ragtime.userspace.development_service.userspace_service.get_workspace_file", new=AsyncMock(return_value=file)):
        first, second = asyncio.run(read_pages())

    assert first["content"] + second["content"] == content
    assert first["content_hash"] == hashlib.sha256(content.encode()).hexdigest()
    assert second["total_lines"] == 4


def test_ordered_edits_require_unique_nonempty_matches():
    apply = development_service._apply_ordered_edits
    assert apply("alpha beta", [{"old": "alpha", "new": "gamma"}, {"old": "gamma beta", "new": "done"}]) == "done"
    for old in ("", "a", "missing"):
        with pytest.raises(HTTPException):
            apply("alpha alpha", [{"old": old, "new": "x"}])


def test_patch_schema_accepts_strict_edits_and_rejects_mixed_forms():
    schema = next(item["input_schema"] for item in development_service.list_operations() if item["name"] == "file_patch")
    valid = {"path": "a", "expected_hash": "hash", "edits": [{"old": "a", "new": "b"}]}
    development_service._validate_arguments(schema, valid)
    for invalid in ({**valid, "old": "a", "new": "b"}, {**valid, "edits": [{"old": "a", "new": "b", "extra": 1}]}, {**valid, "edits": []}):
        with pytest.raises(HTTPException):
            development_service._validate_arguments(schema, invalid)


def test_exec_start_waits_without_replaying_and_reads_from_zero_cursor():
    principal = DevelopmentPrincipal(
        user_id="user",
        is_admin=False,
        credential_id="credential",
        workspace_id="workspace",
        scopes=frozenset({"exec"}),
        auth_source="workspace_credential",
    )
    request = AsyncMock(side_effect=[{"id": "job", "status": "running"}, {"id": "job", "status": "completed", "output": "ok", "next_cursor": 2}])
    runtime = SimpleNamespace(
        get_runtime_session=AsyncMock(return_value=SimpleNamespace(session=SimpleNamespace(provider_session_id="provider"))),
        _runtime_manager_request=request,
    )
    with (
        patch("ragtime.userspace.runtime_service.userspace_runtime_service", runtime),
        patch("ragtime.core.app_settings.get_app_settings", new=AsyncMock(return_value=SimpleNamespace())),
        patch("ragtime.core.userspace_limits.resolve_userspace_exec_timeout", return_value=5),
        patch("ragtime.userspace.development_service.get_http_proxy_safe_timeout_seconds", new=AsyncMock(return_value=60)),
    ):
        result = asyncio.run(development_service._exec(principal, "workspace", "exec_start", {"command": "true", "wait_seconds": 1}))
    assert result["output"] == "ok"
    assert [call.args[0] for call in request.await_args_list] == ["POST", "GET"]
    assert "cursor=0" in request.await_args_list[1].args[1]


def test_changeset_rejects_nested_unknown_fields_and_duplicate_paths():
    write = {"op": "write", "path": "a.txt", "base_hash": None, "content": "x"}
    assert parse_changeset({"changes": [write]}).changes[0].path == "a.txt"
    for changes in ([{**write, "extra": True}], [write, {**write, "path": "./a.txt"}]):
        with pytest.raises(HTTPException):
            parse_changeset({"changes": changes})


def test_manifest_excludes_mounts_and_reserved_paths_and_hashes_utf8():
    principal = DevelopmentPrincipal(
        user_id="user",
        is_admin=False,
        credential_id="credential",
        workspace_id="workspace",
        scopes=frozenset({"read"}),
        auth_source="workspace_credential",
    )
    entries = [
        SimpleNamespace(path=path, entry_type="file", size_bytes=1, updated_at=None)
        for path in ("a.txt", "mounted/secret", ".ragtime/runtime-entrypoint.json", ".ragtime/private")
    ]
    files = {"a.txt": "x", ".ragtime/runtime-entrypoint.json": "{}"}

    async def read(workspace, path, user, **kwargs):
        return SimpleNamespace(path=path, content=files[path], updated_at=None)

    service = SimpleNamespace(
        list_workspace_files=AsyncMock(return_value=entries),
        list_workspace_mounts=AsyncMock(return_value=[SimpleNamespace(target_path="/workspace/mounted")]),
        _is_reserved_internal_path=lambda path: path == ".ragtime/private",
        get_workspace_file=read,
    )
    with (
        patch("ragtime.userspace.development_service.userspace_service", service),
        patch("ragtime.userspace.development_service.authorize_external_content", new=AsyncMock()),
    ):
        manifest = asyncio.run(development_service._files_manifest(principal, "workspace", {}))
    assert [item["path"] for item in manifest["files"]] == [".ragtime/runtime-entrypoint.json", "a.txt"]
    assert manifest["files"][1]["sha256"] == hashlib.sha256(b"x").hexdigest()
    assert manifest["complete"] is True
    assert "mounted" in manifest["excluded_prefixes"]


def test_file_absence_does_not_include_runtime_session_missing():
    assert development_service._is_file_not_found(HTTPException(status_code=404, detail="File not found"))
    assert not development_service._is_file_not_found(HTTPException(status_code=404, detail="Runtime session not found"))
    assert not development_service._is_file_not_found(HTTPException(status_code=404, detail={"code": "runtime_session_stale"}))


def test_patch_defaults_request_only_live_data_requested():
    current = SimpleNamespace(artifact_type=None, live_data_connections=None, live_data_checks=None)
    result = development_service._build_file_write_request(content="x", arguments={}, existing_file=current)
    assert result.live_data_requested is False


# ---- files_apply executor -------------------------------------------------
from ragtime.userspace.development_changesets import apply_changeset  # noqa: E402

PRINCIPAL = DevelopmentPrincipal(
    user_id="user",
    is_admin=False,
    credential_id="credential",
    workspace_id="workspace",
    scopes=frozenset({"write"}),
    auth_source="workspace_credential",
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeAuthority:
    def __init__(self, *, enter_error: Exception | None = None, is_saved: bool = False) -> None:
        self.enter_error = enter_error
        self.is_saved = is_saved
        self.entered = 0
        self.exited = 0

    async def __aenter__(self):
        if self.enter_error is not None:
            raise self.enter_error
        self.entered += 1
        return self

    async def __aexit__(self, *exc_info) -> bool:
        self.exited += 1
        return False


class FakeWorkspace:
    """Stands in for the userspace service seam used by the executor."""

    def __init__(self, files=None, *, mounts=(), metadata=None, scm_connected=False):
        self.files = dict(files or {})
        self.metadata = dict(metadata or {})
        self.mounts = [SimpleNamespace(target_path=target) for target in mounts]
        self.scm_connected = scm_connected
        self.mutations: list[tuple] = []
        self.requests: dict[str, Any] = {}
        self.snapshots: list[bool] = []
        self.read_failures: set[str] = set()
        self.raise_on: dict[str, Exception] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.lock_requests: list[list[str]] = []

    async def get_workspace_file(self, workspace_id, path, user_id, *, is_admin=False, initialize_git=True):
        if path in self.read_failures:
            raise HTTPException(status_code=500, detail="boom")
        if path not in self.files:
            raise HTTPException(status_code=404, detail="File not found")
        return SimpleNamespace(
            path=path,
            content=self.files[path],
            updated_at=None,
            artifact_type=self.metadata.get(path),
            live_data_connections=None,
            live_data_checks=None,
        )

    async def list_workspace_files(self, workspace_id, user_id, include_dirs=False, is_admin=False, *, initialize_git=True):
        return [SimpleNamespace(path=path, entry_type="file") for path in self.files]

    async def list_workspace_mounts(self, workspace_id, user_id, *, is_admin=False):
        return self.mounts

    def is_reserved_internal_path(self, path):
        return path.startswith(".ragtime/private")

    async def _get_workspace_file_mutation_locks(self, workspace_id, paths):
        ordered = sorted(set(paths))
        self.lock_requests.append(ordered)
        return [self.locks.setdefault(path, asyncio.Lock()) for path in ordered]

    async def get_workspace_scm_connection(self, workspace_id, user_id):
        return SimpleNamespace(scm=SimpleNamespace(connected=self.scm_connected))

    async def create_snapshot(self, workspace_id, user_id, message=None, *, auto_sync_to_scm=True):
        self.snapshots.append(auto_sync_to_scm)
        return SimpleNamespace(id="snap-1")

    def _cas(self, path, expected, required):
        current = _sha(self.files[path]) if path in self.files else None
        if required and current != expected:
            raise HTTPException(status_code=409, detail={"code": "content_hash_conflict"})
        if path in self.raise_on:
            raise self.raise_on[path]

    async def upsert_workspace_file(
        self, workspace_id, path, request, user_id, *, expected_content_hash=None, require_content_hash=False, mutation_lock_held=False
    ):
        self._cas(path, expected_content_hash, require_content_hash)
        self.mutations.append(("upsert", path, expected_content_hash, require_content_hash, mutation_lock_held))
        self.files[path] = request.content
        self.metadata[path] = request.artifact_type
        self.requests[path] = request
        return SimpleNamespace(path=path, updated_at=None)

    async def delete_workspace_file(self, workspace_id, path, user_id, *, expected_content_hash=None, require_content_hash=False, mutation_lock_held=False):
        self._cas(path, expected_content_hash, require_content_hash)
        self.mutations.append(("delete", path, expected_content_hash, require_content_hash, mutation_lock_held))
        del self.files[path]

    async def move_workspace_file(self, workspace_id, old, new, user_id, *, expected_content_hash=None, require_content_hash=False, mutation_lock_held=False):
        self._cas(old, expected_content_hash, require_content_hash)
        self.mutations.append(("move", old, expected_content_hash, require_content_hash, mutation_lock_held, new))
        self.files[new] = self.files.pop(old)


def _apply(payload, fake: FakeWorkspace, *, authority: FakeAuthority | None = None, workspace_id="workspace", principal=PRINCIPAL):
    authority = authority or FakeAuthority()
    runtime = SimpleNamespace(workspace_file_authority=lambda workspace_id: authority)
    with (
        patch("ragtime.userspace.development_changesets.userspace_service", fake),
        patch("ragtime.userspace.runtime_service.userspace_runtime_service", runtime),
    ):
        result = asyncio.run(apply_changeset(principal, workspace_id, payload))
    return result, authority


def _statuses(result):
    return [(item["path"], item["status"], item.get("code")) for item in result["results"]]


def test_files_apply_is_a_write_scoped_registry_operation_with_strict_arguments():
    operation = next(item for item in development_service.list_operations() if item["name"] == "files_apply")
    assert operation["scope"] == "write"
    valid = {"changes": [{"op": "delete", "path": "a.txt", "base_hash": _sha("a")}]}
    development_service._validate_arguments(operation["input_schema"], valid)
    with pytest.raises(HTTPException):
        development_service._validate_arguments(operation["input_schema"], {**valid, "extra": True})


def test_batch_applies_write_patch_delete_and_move_in_path_order_and_reports_touched():
    fake = FakeWorkspace({"a.txt": "alpha beta", "c.txt": "gone", "m.txt": "moved"})
    payload = {
        "changes": [
            {"op": "write", "path": "new.txt", "base_hash": None, "content": "new"},
            {"op": "patch", "path": "a.txt", "base_hash": _sha("alpha beta"), "edits": [{"old": "alpha", "new": "gamma"}]},
            {"op": "delete", "path": "c.txt", "base_hash": _sha("gone")},
            {"op": "move", "path": "m.txt", "to": "n.txt", "base_hash": _sha("moved")},
        ]
    }
    result, authority = _apply(payload, fake)
    assert [status for _, status, _ in _statuses(result)] == ["applied"] * 4
    assert fake.files == {"a.txt": "gamma beta", "new.txt": "new", "n.txt": "moved"}
    assert [item[0] for item in fake.mutations] == ["upsert", "upsert", "delete", "move"]
    assert all(item[4] is True for item in fake.mutations)
    assert {"path": "c.txt", "content_hash": None} in result["touched"]
    assert {"path": "new.txt", "content_hash": _sha("new")} in result["touched"]
    assert result["results"][0]["content_hash"] == _sha("new")
    assert result["requires_manifest_refresh"] is False
    assert (authority.entered, authority.exited) == (1, 1)


def test_base_hash_conflict_is_reported_before_any_write():
    fake = FakeWorkspace({"a.txt": "changed"})
    payload = {
        "changes": [
            {"op": "write", "path": "x.txt", "base_hash": None, "content": "x"},
            {"op": "patch", "path": "a.txt", "base_hash": _sha("stale"), "edits": [{"old": "changed", "new": "y"}]},
        ]
    }
    result, _ = _apply(payload, fake)
    assert _statuses(result) == [("x.txt", "not_attempted", None), ("a.txt", "conflict", "content_hash_conflict")]
    assert fake.mutations == [] and "x.txt" not in fake.files
    assert result["requires_manifest_refresh"] is True


def test_ambiguous_or_missing_patch_matches_are_rejected_before_any_write():
    fake = FakeWorkspace({"a.txt": "alpha alpha", "b.txt": "b"})
    payload = {
        "changes": [
            {"op": "write", "path": "x.txt", "base_hash": None, "content": "x"},
            {"op": "patch", "path": "a.txt", "base_hash": _sha("alpha alpha"), "edits": [{"old": "alpha", "new": "z"}]},
        ]
    }
    result, _ = _apply(payload, fake)
    assert _statuses(result)[1] == ("a.txt", "rejected", "edit_not_unique")
    assert fake.mutations == []


def test_read_errors_are_not_treated_as_file_absence():
    fake = FakeWorkspace({})
    fake.read_failures.add("new.txt")
    result, _ = _apply({"changes": [{"op": "write", "path": "new.txt", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("new.txt", "rejected", "observe_failed")]
    assert fake.mutations == []


def test_transport_failure_stops_serial_writes_and_reports_unknown_outcome():
    fake = FakeWorkspace({})
    fake.raise_on["two.txt"] = RuntimeError("socket reset")
    payload = {
        "changes": [
            {"op": "write", "path": "one.txt", "base_hash": None, "content": "1"},
            {"op": "write", "path": "two.txt", "base_hash": None, "content": "2"},
            {"op": "write", "path": "three.txt", "base_hash": None, "content": "3"},
        ]
    }
    result, authority = _apply(payload, fake)
    assert _statuses(result) == [
        ("one.txt", "applied", None),
        ("two.txt", "unknown", "outcome_unknown"),
        ("three.txt", "not_attempted", None),
    ]
    assert set(fake.files) == {"one.txt"}
    assert result["requires_manifest_refresh"] is True
    assert (authority.entered, authority.exited) == (1, 1)


def test_authority_entry_failure_writes_nothing_and_reports_every_path():
    fake = FakeWorkspace({})
    authority = FakeAuthority(enter_error=RuntimeError("runtime unavailable"))
    result, _ = _apply({"changes": [{"op": "write", "path": "one.txt", "base_hash": None, "content": "1"}]}, fake, authority=authority)
    assert _statuses(result) == [("one.txt", "not_attempted", "authority_unavailable")]
    assert fake.mutations == [] and fake.files == {}


@pytest.mark.parametrize("phase", ["capture", "read"])
def test_confirmed_stale_preflight_keeps_recovery_signal(phase):
    fake = FakeWorkspace({})
    stale = RuntimeSessionStale("worker")
    authority = FakeAuthority(enter_error=stale if phase == "capture" else None)
    if phase == "read":
        fake.get_workspace_file = AsyncMock(side_effect=stale)
    result, _ = _apply({"changes": [{"op": "write", "path": "one.txt", "base_hash": None, "content": "1"}]}, fake, authority=authority)

    assert _statuses(result) == [("one.txt", "not_attempted", "runtime_session_stale")]
    assert result["recovery"]["code"] == "runtime_session_stale"
    assert "next_operation" not in result["recovery"]
    assert result["requires_manifest_refresh"] is True
    assert not fake.mutations


def test_reserved_and_mounted_paths_are_rejected_before_any_write():
    fake = FakeWorkspace({}, mounts=["/workspace/mounted"])
    payload = {
        "changes": [
            {"op": "write", "path": ".ragtime/private/x", "base_hash": None, "content": "x"},
            {"op": "write", "path": "mounted/x", "base_hash": None, "content": "x"},
            {"op": "write", "path": "ok.txt", "base_hash": None, "content": "x"},
        ]
    }
    result, _ = _apply(payload, fake)
    assert _statuses(result) == [
        (".ragtime/private/x", "rejected", "reserved_path"),
        ("mounted/x", "rejected", "mounted_path"),
        ("ok.txt", "not_attempted", None),
    ]
    assert fake.mutations == []


def test_explicit_entrypoint_with_dashboard_rewiring_is_rejected_before_any_write():
    fake = FakeWorkspace({})
    payload = {
        "changes": [
            {"op": "write", "path": "dashboard/main.ts", "base_hash": None, "content": "x"},
            {"op": "write", "path": "dashboard/widgets.tsx", "base_hash": None, "content": "y", "artifact_type": "module_ts"},
        ]
    }
    result, _ = _apply(payload, fake)
    assert [code for _, _, code in _statuses(result)] == ["entrypoint_overlap", "entrypoint_overlap"]
    assert fake.mutations == []


def test_dashboard_rewiring_locks_the_entrypoint_in_sorted_order():
    fake = FakeWorkspace({})
    payload = {"changes": [{"op": "write", "path": "dashboard/widgets.tsx", "base_hash": None, "content": "y", "artifact_type": "module_ts"}]}
    _apply(payload, fake)
    assert fake.lock_requests == [["dashboard/main.ts", "dashboard/widgets.tsx"]]


def test_patch_preserves_existing_artifact_metadata_when_omitted():
    fake = FakeWorkspace({"dashboard/widgets.tsx": "old", "dashboard/main.ts": "entry"}, metadata={"dashboard/widgets.tsx": "module_ts"})
    payload = {"changes": [{"op": "patch", "path": "dashboard/widgets.tsx", "base_hash": _sha("old"), "edits": [{"old": "old", "new": "new"}]}]}
    result, _ = _apply(payload, fake)
    assert _statuses(result) == [("dashboard/widgets.tsx", "applied", None)]
    assert fake.requests["dashboard/widgets.tsx"].artifact_type == "module_ts"


def test_move_destination_must_be_create_only():
    fake = FakeWorkspace({"m.txt": "x", "n.txt": "y"})
    result, _ = _apply({"changes": [{"op": "move", "path": "m.txt", "to": "n.txt", "base_hash": _sha("x")}]}, fake)
    assert _statuses(result) == [("m.txt", "conflict", "already_exists")]
    assert fake.mutations == []


def test_case_fold_alias_of_an_existing_file_is_rejected_on_create():
    fake = FakeWorkspace({"Readme.md": "x"})
    result, _ = _apply({"changes": [{"op": "write", "path": "README.md", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("README.md", "rejected", "path_alias")]
    assert fake.mutations == []


def test_case_fold_alias_of_existing_directory_is_rejected():
    fake = FakeWorkspace({"Dir/existing.txt": "x"})
    result, _ = _apply({"changes": [{"op": "write", "path": "dir/new.txt", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("dir/new.txt", "rejected", "path_alias")]


def test_case_fold_parent_alias_in_batch_is_rejected():
    fake = FakeWorkspace()
    changes = [{"op": "write", "path": path, "base_hash": None, "content": "x"} for path in ("Dir/a", "dir/b")]
    result, _ = _apply({"changes": changes}, fake)
    assert any(code == "path_alias" for _, _, code in _statuses(result))
    assert not fake.mutations


def test_checkpoint_stale_retains_recovery():
    fake = FakeWorkspace()
    fake.create_snapshot = AsyncMock(side_effect=RuntimeSessionStale("worker"))
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "write", "path": "x", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("x", "not_attempted", "runtime_session_stale")]
    assert result["recovery"]["code"] == "runtime_session_stale"
    assert result["recovery"]["hint"]
    assert "next_operation" not in result["recovery"]
    assert not fake.mutations
    readable = replace(PRINCIPAL, scopes=frozenset({"read", "write"}))
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "write", "path": "x", "base_hash": None, "content": "x"}]}, fake, principal=readable)
    assert result["recovery"]["next_operation"] == "runtime_status"
    assert not fake.mutations


def test_create_already_exists_refusal_is_a_conflict():
    fake = FakeWorkspace()
    fake.raise_on["x"] = HTTPException(status_code=409, detail={"code": "already_exists"})
    result, _ = _apply({"changes": [{"op": "write", "path": "x", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("x", "conflict", "already_exists")]
    assert not fake.mutations


def test_rewired_entrypoint_is_reported_once_with_final_hash():
    class RewiringWorkspace(RecordingWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            await super().upsert_workspace_file(workspace_id, path, request, user_id, **kwargs)
            self.files["dashboard/main.ts"] = path

    fake = RewiringWorkspace({"dashboard/main.ts": "initial"})
    changes = [
        {"op": "write", "path": path, "base_hash": None, "content": "x", "artifact_type": "module_ts"} for path in ("dashboard/a.tsx", "dashboard/b.tsx")
    ]
    result, _ = _apply({"changes": changes}, fake)
    assert result["touched"] == [
        {"path": "dashboard/a.tsx", "content_hash": _sha("x")},
        {"path": "dashboard/main.ts", "content_hash": _sha("dashboard/b.tsx")},
        {"path": "dashboard/b.tsx", "content_hash": _sha("x")},
    ]
    assert sum(path == "dashboard/main.ts" for path, _ in fake.reads) == 2


@pytest.mark.parametrize("saved", [False, True])
def test_directory_after_uncertain_write_is_not_reported_as_deleted(saved):
    class DirectoryWorkspace(FakeWorkspace):
        async def upsert_workspace_file(self, *args, **kwargs):
            self.read_failures.add("x")
            raise RuntimeError("uncertain")

        async def get_workspace_file(self, workspace_id, path, user_id, **kwargs):
            if path in self.read_failures:
                raise HTTPException(status_code=400, detail="Workspace path is not a regular file")
            return await super().get_workspace_file(workspace_id, path, user_id, **kwargs)

    result, _ = _apply(
        {"changes": [{"op": "write", "path": "x", "base_hash": None, "content": "x"}]}, DirectoryWorkspace(), authority=FakeAuthority(is_saved=saved)
    )
    assert _statuses(result) == [("x", "unknown", "outcome_unknown")]
    assert result["touched"] == []
    assert result["requires_manifest_refresh"]


def test_live_data_requested_defaults_false_even_if_read_object_has_field():
    change = Write(op="write", path="x", base_hash=None, content="x")
    request = _upsert_request("x", change, SimpleNamespace(live_data_requested=True))
    assert request.live_data_requested is False


@pytest.mark.parametrize("existing,other", [({"dashboard/Main.ts": "x"}, None), ({}, "dashboard/Main.ts"), ({}, "Dashboard/other.ts")])
def test_implicit_entrypoint_alias_rejected(existing, other):
    fake = FakeWorkspace(existing)
    changes = [{"op": "write", "path": "dashboard/widget.tsx", "base_hash": None, "content": "x", "artifact_type": "module_ts"}]
    if other:
        changes.append({"op": "write", "path": other, "base_hash": None, "content": "y"})
    result, _ = _apply({"changes": changes}, fake)
    assert any(code == "path_alias" for _, _, code in _statuses(result))
    assert not fake.mutations


def test_overdeep_path_is_not_scanned_for_collisions():
    path = "/".join(["x"] * 1000)
    fake = FakeWorkspace()
    with patch.object(_ChangesetRun, "_is_alias", side_effect=AssertionError("overdeep path scanned")):
        result, _ = _apply({"changes": [{"op": "write", "path": path, "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [(path, "rejected", "path_too_deep")]
    run = _ChangesetRun(PRINCIPAL, "workspace", parse_changeset({"changes": [{"op": "write", "path": path, "base_hash": None, "content": "x"}]}))
    run.plans[0].fail("rejected", "path_too_deep")

    class RejectScan(dict):
        def setdefault(self, key, default=None):
            raise AssertionError("rejected path traversed")

    run.batch_prefixes = RejectScan()
    run._reject_path_collisions()
    assert run.plans[0].code == "path_too_deep"


@pytest.mark.parametrize("entrypoint", [False, True])
def test_live_absence_after_mutation_is_indeterminate(entrypoint):
    class LiveWorkspace(FakeWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            if entrypoint:
                await super().upsert_workspace_file(workspace_id, path, request, user_id, **kwargs)
                self.files.pop("dashboard/main.ts")
            else:
                self.files.pop(path)
                raise RuntimeError("uncertain")

    path = "dashboard/widget.tsx" if entrypoint else "file"
    fake = LiveWorkspace({"dashboard/main.ts": "old"} if entrypoint else {"file": "old"})
    change = {"op": "write", "path": path, "base_hash": None if entrypoint else _sha("old"), "content": "x"}
    if entrypoint:
        change["artifact_type"] = "module_ts"
    result, _ = _apply({"changes": [change]}, fake)
    assert result["results"][0]["status"] == "unknown"
    assert all(item["content_hash"] is not None for item in result["touched"])
    assert result["requires_manifest_refresh"]


@pytest.mark.parametrize("entrypoint", [False, True])
@pytest.mark.parametrize("saved", [False, True])
def test_reobserved_missing_file_depends_on_authority(entrypoint, saved):
    class MissingWorkspace(FakeWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            self.files.pop("dashboard/main.ts" if entrypoint else path)
            raise RuntimeError("uncertain")

    path = "dashboard/widget.tsx" if entrypoint else "file"
    missing_path = "dashboard/main.ts" if entrypoint else path
    fake = MissingWorkspace({missing_path: "old"})
    change = {"op": "write", "path": path, "base_hash": None if entrypoint else _sha("old"), "content": "x"}
    if entrypoint:
        change["artifact_type"] = "module_ts"
    result, _ = _apply({"changes": [change]}, fake, authority=FakeAuthority(is_saved=saved))
    assert result["results"][0]["status"] == "unknown"
    assert result["touched"] == ([{"path": missing_path, "content_hash": None}] if saved else [])
    assert result["requires_manifest_refresh"]


@pytest.mark.parametrize("entrypoint", [False, True])
@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("read_scope", [False, True])
def test_reobservation_retains_typed_recovery(entrypoint, stale, read_scope):
    error = RuntimeSessionStale("worker") if stale else HTTPException(status_code=409, detail={"code": "file_authority_changed", "hint": "refresh"})

    class LostWorkspace(FakeWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            self.read_failures.add("dashboard/main.ts" if entrypoint else path)
            raise RuntimeError("uncertain")

        async def get_workspace_file(self, workspace_id, path, user_id, **kwargs):
            if path in self.read_failures:
                raise error
            return await super().get_workspace_file(workspace_id, path, user_id, **kwargs)

    path = "dashboard/widget.tsx" if entrypoint else "file"
    change = {"op": "write", "path": path, "base_hash": None, "content": "x"}
    if entrypoint:
        change["artifact_type"] = "module_ts"
    principal = replace(PRINCIPAL, scopes=frozenset({"write", "read"} if read_scope else {"write"}))
    result, _ = _apply({"changes": [change, {"op": "write", "path": "later", "base_hash": None, "content": "y"}]}, LostWorkspace(), principal=principal)
    assert _statuses(result)[0] == (path, "unknown", "outcome_unknown")
    assert result["recovery"]["code"] == ("runtime_session_stale" if stale else "file_authority_changed")
    assert result["recovery"]["hint"]
    if read_scope:
        assert result["recovery"]["next_operation"] == ("runtime_status" if stale else "files_manifest")
    else:
        assert "next_operation" not in result["recovery"]
    assert result["results"][1]["status"] == "not_attempted"


@pytest.mark.parametrize("stale", [False, True])
def test_reobservation_recovery_next_operation_requires_read_scope(stale):
    error = RuntimeSessionStale("worker") if stale else HTTPException(status_code=409, detail={"code": "file_authority_changed", "hint": "refresh"})
    run = _ChangesetRun(
        SimpleNamespace(scopes={"read"}), "workspace", parse_changeset({"changes": [{"op": "write", "path": "x", "base_hash": None, "content": "x"}]})
    )
    run.mark_authority_failure(error)
    assert run.recovery and run.recovery["next_operation"] == ("runtime_status" if stale else "files_manifest")


def test_partial_rewiring_receipt_has_final_ordered_entrypoint():
    class PartialWorkspace(FakeWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            if path.endswith("b.tsx"):
                self.files["dashboard/main.ts"] = "after failure"
                raise RuntimeError("uncertain")
            await super().upsert_workspace_file(workspace_id, path, request, user_id, **kwargs)
            self.files["dashboard/main.ts"] = "after first"

    fake = PartialWorkspace({"dashboard/main.ts": "initial"})
    changes = [{"op": "write", "path": f"dashboard/{name}.tsx", "base_hash": None, "content": "x", "artifact_type": "module_ts"} for name in ("a", "b")]
    result, _ = _apply({"changes": changes}, fake)
    assert result["touched"] == [
        {"path": "dashboard/a.tsx", "content_hash": _sha("x")},
        {"path": "dashboard/main.ts", "content_hash": _sha("after failure")},
    ]
    assert result["requires_manifest_refresh"]


def test_checkpoint_is_local_only_and_skipped_for_connected_scm_or_no_changes():
    fake = FakeWorkspace({})
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}]}, fake)
    assert result["checkpoint_id"] == "snap-1" and fake.snapshots == [False]

    connected = FakeWorkspace({}, scm_connected=True)
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}]}, connected)
    assert result["checkpoint_skipped"] == "scm_connected" and connected.snapshots == []

    conflicted = FakeWorkspace({"a.txt": "a"})
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "delete", "path": "a.txt", "base_hash": _sha("stale")}]}, conflicted)
    # A checkpoint is taken only after a clean preflight, so a conflicting batch creates none.
    assert "checkpoint_id" not in result and "checkpoint_skipped" not in result and conflicted.snapshots == []


def test_failed_checkpoint_withholds_every_write():
    fake = FakeWorkspace({})

    async def broken(*args, **kwargs):
        raise RuntimeError("snapshot unavailable")

    fake.create_snapshot = broken
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}]}, fake)
    assert result["checkpoint_skipped"] == "checkpoint_failed"
    assert [item["status"] for item in result["results"]] == ["not_attempted"]
    assert fake.mutations == [] and result["requires_manifest_refresh"] is True


def test_trimmed_alias_paths_are_rejected_at_parse_time():
    write = {"op": "write", "path": " a.txt", "base_hash": None, "content": "x"}
    with pytest.raises(HTTPException):
        parse_changeset({"changes": [write]})


def test_overlapping_occurrences_make_an_edit_ambiguous():
    assert count_matches("aaa", "aa") == 2
    assert count_matches("abc", "z") == 0


def test_directory_target_is_rejected_before_any_write():
    fake = FakeWorkspace({"a.txt": "a"})

    async def observe_directory(workspace_id, path, user_id, *, is_admin=False, initialize_git=True):
        if path == "docs":
            raise HTTPException(status_code=400, detail="Workspace path is not a regular file")
        return await FakeWorkspace.get_workspace_file(fake, workspace_id, path, user_id, is_admin=is_admin)

    fake.get_workspace_file = observe_directory
    result, _ = _apply({"changes": [{"op": "patch", "path": "docs", "base_hash": _sha("x"), "edits": [{"old": "a", "new": "b"}]}]}, fake)
    assert _statuses(result) == [("docs", "unknown", "directory_target")]
    assert result["requires_manifest_refresh"]
    assert fake.mutations == []


@pytest.mark.parametrize("paths", [("a", "a/b"), ("a/b", "a"), ("a", "a")])
def test_batch_overlap_is_rejected_without_mutation(paths):
    changes = [{"op": "write", "path": path, "base_hash": None, "content": "x"} for path in paths]
    fake = FakeWorkspace()
    result, _ = _apply({"changes": changes}, fake)
    assert any(code == "path_overlap" for _, _, code in _statuses(result))
    assert not fake.mutations


def test_authority_changed_during_preflight_preserves_code():
    fake = FakeWorkspace()
    fake.get_workspace_file = AsyncMock(
        side_effect=HTTPException(status_code=409, detail={"code": "file_authority_changed", "message": "changed", "hint": "refresh"})
    )
    result, _ = _apply({"changes": [{"op": "write", "path": "x", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("x", "not_attempted", "file_authority_changed")]


def test_dispatch_routes_files_apply_through_the_executor_under_normal_policy():
    write = {"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}
    executor = AsyncMock(return_value={"workspace_id": "workspace", "results": []})
    with (
        patch.object(development_service, "_workspace", new=AsyncMock(return_value=None)) as workspace,
        patch.object(development_service, "_audit_operation", new=AsyncMock()) as audit,
        patch("ragtime.userspace.development_service.apply_changeset", new=executor),
    ):
        result = asyncio.run(development_service._execute_unprotected(PRINCIPAL, "workspace", "files_apply", {"changes": [write]}))
    assert result == {"workspace_id": "workspace", "results": []}
    workspace.assert_awaited_once_with(PRINCIPAL, "workspace", "write", sync_runtime_bootstrap=False)
    audit.assert_awaited_once()
    executor.assert_awaited_once_with(PRINCIPAL, "workspace", {"changes": [write]})


# ---- P2 regressions: side-effect-free reads, ordering, outcomes and exec observation ----


class RecordingWorkspace(FakeWorkspace):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads: list[tuple[str, bool]] = []
        self.events: list[str] = []

    async def get_workspace_file(self, workspace_id, path, user_id, *, is_admin=False, initialize_git=True):
        self.reads.append((path, initialize_git))
        return await super().get_workspace_file(workspace_id, path, user_id, is_admin=is_admin, initialize_git=initialize_git)

    async def create_snapshot(self, workspace_id, user_id, message=None, *, auto_sync_to_scm=True):
        self.events.append("snapshot")
        return await super().create_snapshot(workspace_id, user_id, message, auto_sync_to_scm=auto_sync_to_scm)

    async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
        self.events.append("upsert")
        return await super().upsert_workspace_file(workspace_id, path, request, user_id, **kwargs)


def test_reserved_and_mounted_paths_are_rejected_before_any_read():
    fake = RecordingWorkspace({"a.txt": "a"}, mounts=("mounted",))
    changes = [
        {"op": "patch", "path": "a.txt", "base_hash": _sha("a"), "edits": [{"old": "a", "new": "b"}]},
        {"op": "patch", "path": ".ragtime/private/x", "base_hash": _sha("z"), "edits": [{"old": "a", "new": "b"}]},
    ]
    result, _ = _apply({"changes": changes}, fake)
    assert _statuses(result) == [("a.txt", "not_attempted", None), (".ragtime/private/x", "rejected", "reserved_path")]
    assert all(path != ".ragtime/private/x" for path, _ in fake.reads)
    assert ("a.txt", False) in fake.reads and all(initialize_git is False for _, initialize_git in fake.reads)
    assert fake.mutations == []


def test_checkpoint_is_taken_after_clean_preflight_and_before_the_first_mutation():
    fake = RecordingWorkspace({})
    result, _ = _apply({"checkpoint": True, "changes": [{"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}]}, fake)
    assert fake.events == ["snapshot", "upsert"] and result["checkpoint_id"] == "snap-1"


def test_live_data_rejection_reports_a_rewired_entrypoint_that_changed():
    class RejectingWorkspace(RecordingWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            if path == "dashboard/widgets.tsx":
                self.files["dashboard/main.ts"] = "rewired"
                raise HTTPException(status_code=422, detail="Live data rejected")
            return await super().upsert_workspace_file(workspace_id, path, request, user_id, **kwargs)

    fake = RejectingWorkspace({"dashboard/main.ts": "entry"})
    result, _ = _apply({"changes": [{"op": "write", "path": "dashboard/widgets.tsx", "base_hash": None, "content": "y", "artifact_type": "module_ts"}]}, fake)
    assert _statuses(result) == [("dashboard/widgets.tsx", "rejected", "http_422")]
    assert "content_hash" not in result["results"][0]
    assert {"path": "dashboard/main.ts", "content_hash": _sha("rewired")} in result["touched"]
    assert result["requires_manifest_refresh"] is True


def test_uncertain_outcome_has_no_intended_hash_and_forces_refresh():
    fake = RecordingWorkspace(
        {},
    )
    fake.raise_on["x.txt"] = RuntimeError("connection reset")
    result, _ = _apply({"changes": [{"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}]}, fake)
    assert _statuses(result) == [("x.txt", "unknown", "outcome_unknown")]
    assert "content_hash" not in result["results"][0]
    assert result["requires_manifest_refresh"] is True


def test_typed_stale_refusal_is_preserved_and_is_not_ambiguous():
    class StaleWorkspace(RecordingWorkspace):
        async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
            raise HTTPException(status_code=409, detail={"code": "runtime_session_stale"})

    result, _ = _apply({"changes": [{"op": "write", "path": "x.txt", "base_hash": None, "content": "x"}]}, StaleWorkspace({}))
    assert _statuses(result) == [("x.txt", "conflict", "runtime_session_stale")]


def test_overlapping_occurrences_make_a_patch_ambiguous_in_both_branches():
    fake = RecordingWorkspace({"a.txt": "aaa"})
    result, _ = _apply({"changes": [{"op": "patch", "path": "a.txt", "base_hash": _sha("aaa"), "edits": [{"old": "aa", "new": "b"}]}]}, fake)
    assert _statuses(result) == [("a.txt", "rejected", "edit_not_unique")]
    with pytest.raises(HTTPException) as caught:
        development_service._apply_ordered_edits("aaa", [{"old": "aa", "new": "b"}])
    assert caught.value.status_code == 409


def test_transient_failure_after_an_acknowledged_exec_start_keeps_the_job_and_never_replays():
    runtime = SimpleNamespace(_runtime_manager_request=AsyncMock(side_effect=RuntimeError("manager restarting")))
    created = {"id": "job-1", "status": "running"}
    result = asyncio.run(development_service._wait_for_exec(runtime, "provider", "job-1", 0, 16384, 1, initial=created))
    assert result["id"] == "job-1" and result["status"] == "running"
    assert result["observation_code"] == "observation_unavailable"
    assert runtime._runtime_manager_request.await_count == 1
    assert all(call.args[0] == "GET" for call in runtime._runtime_manager_request.await_args_list)
