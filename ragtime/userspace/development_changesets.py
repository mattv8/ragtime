"""Strict changeset requests and the serial, hash-checked changeset executor."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, cast

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragtime.core.runtime_manager_client import RuntimeSessionStale
from ragtime.userspace.models import UpsertWorkspaceFileRequest, UserSpaceLiveDataCheck, UserSpaceLiveDataConnection
from ragtime.userspace.service import _USERSPACE_PREVIEW_ENTRY_PATH, _requires_entrypoint_wiring, userspace_service

MAX_INLINE_CHANGES = 200
MAX_INLINE_BYTES = 5 * 1024 * 1024
MAX_STAGED_CHANGES = 1000
MAX_STAGED_BYTES = 25 * 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024
MAX_PATH_DEPTH = 16
MAX_CODE_LENGTH = 64
CHECKPOINT_MESSAGE = "Changeset checkpoint"
_METADATA_FIELDS = ("artifact_type", "live_data_connections", "live_data_checks")
_METADATA_DEFAULTS: dict[str, Any] = {"artifact_type": None, "live_data_connections": None, "live_data_checks": None}
_TYPED_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


@dataclass(frozen=True)
class ChangesetLimits:
    changes: int
    bytes: int


INLINE_LIMITS = ChangesetLimits(MAX_INLINE_CHANGES, MAX_INLINE_BYTES)
STAGED_LIMITS = ChangesetLimits(MAX_STAGED_CHANGES, MAX_STAGED_BYTES)


class StrictConnection(UserSpaceLiveDataConnection):
    model_config = ConfigDict(extra="forbid", strict=True)


class StrictCheck(UserSpaceLiveDataCheck):
    model_config = ConfigDict(extra="forbid", strict=True)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Edit(StrictModel):
    old: str = Field(min_length=1)
    new: str


class Metadata(StrictModel):
    artifact_type: Literal["module_ts"] | None = None
    live_data_requested: bool = False
    live_data_connections: list[StrictConnection] | None = None
    live_data_checks: list[StrictCheck] | None = None


class Write(Metadata):
    op: Literal["write"]
    path: str
    base_hash: Hash | None
    content: str


class Patch(Metadata):
    op: Literal["patch"]
    path: str
    base_hash: Hash
    edits: list[Edit] = Field(min_length=1, max_length=200)


class Delete(StrictModel):
    op: Literal["delete"]
    path: str
    base_hash: Hash


class Move(StrictModel):
    op: Literal["move"]
    path: str
    to: str
    base_hash: Hash


Change = Annotated[Write | Patch | Delete | Move, Field(discriminator="op")]


class Changeset(StrictModel):
    changes: list[Change] = Field(min_length=1, max_length=MAX_STAGED_CHANGES)
    checkpoint: bool = False


def parse_changeset(payload: dict, limits: ChangesetLimits = INLINE_LIMITS, *, encoded_bytes: int | None = None) -> Changeset:
    try:
        size = encoded_bytes if encoded_bytes is not None else len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        if size > limits.bytes:
            raise HTTPException(status_code=413, detail="Changeset exceeds size limit")
        result = Changeset.model_validate(payload)
    except (ValidationError, TypeError, ValueError, UnicodeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid changeset") from exc
    if len(result.changes) > limits.changes:
        raise HTTPException(status_code=422, detail="Invalid changeset")
    for change in result.changes:
        for path in (change.path, change.to) if isinstance(change, Move) else (change.path,):
            # Trimmed and non-canonical spellings are aliases of other paths, never new files.
            if (
                not path
                or path != path.strip()
                or path.startswith("/")
                or "\\" in path
                or path != posixpath.normpath(path)
                or path in {".", ".."}
                or path.startswith("../")
            ):
                raise HTTPException(status_code=422, detail="Changeset paths must be canonical workspace-relative paths")
    return result


def sha256_text(content: str) -> str:
    """SHA-256 of the raw UTF-8 bytes; the one hash used for comparisons and reports."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def count_matches(content: str, needle: str) -> int:
    """Count every occurrence, overlapping ones included, so uniqueness cannot be fooled."""
    if not needle:
        return 0
    count, start = 0, content.find(needle)
    while start != -1:
        count += 1
        start = content.find(needle, start + 1)
    return count


@dataclass(frozen=True)
class _Observed:
    present: bool
    file: Any = None
    content_hash: str | None = None
    directory: bool = False


@dataclass
class _Plan:
    change: Any
    status: str = "not_attempted"
    code: str | None = None
    generated_hash: str | None = None
    request: UpsertWorkspaceFileRequest | None = None
    wires_entrypoint: bool = False
    entrypoint_before: str | None = None
    touched: list[dict[str, Any]] = field(default_factory=list)

    @property
    def op(self) -> str:
        return self.change.op

    @property
    def path(self) -> str:
        return self.change.path

    @property
    def target(self) -> str | None:
        return getattr(self.change, "to", None)

    def paths(self) -> list[str]:
        return [self.path] if self.target is None else [self.path, self.target]

    def fail(self, status: str, code: str) -> None:
        self.status, self.code = status, code


def _existing_metadata(existing: Any, name: str) -> Any:
    value = getattr(existing, name, None) if existing is not None else None
    return _METADATA_DEFAULTS[name] if value is None else value


def _upsert_request(content: str, change: Any, existing: Any) -> UpsertWorkspaceFileRequest:
    """Explicit metadata wins; omitted metadata keeps the current file's values."""
    payload: dict[str, Any] = {"content": content, "live_data_requested": change.live_data_requested}
    for name in _METADATA_FIELDS:
        payload[name] = getattr(change, name) if name in change.model_fields_set else _existing_metadata(existing, name)
    return UpsertWorkspaceFileRequest(**payload)


def _failure_outcome(exc: Exception) -> tuple[str, str]:
    """Map a mutation error to a bounded status and code without echoing its text.

    A definite HTTP refusal is never ambiguous: its typed code (for example a
    stale runtime session or a hash conflict) is preserved so callers can react.
    """
    if isinstance(exc, HTTPException):
        detail_code = exc.detail.get("code") if isinstance(exc.detail, dict) else None
        typed = detail_code if isinstance(detail_code, str) and _TYPED_CODE.fullmatch(detail_code) else None
        if exc.status_code == 409:
            return "conflict", typed or "conflict"
        if exc.status_code == 404:
            return "conflict", "not_found"
        if 400 <= exc.status_code < 500:
            return "rejected", typed or f"http_{exc.status_code}"
    return "unknown", "outcome_unknown"


class _ChangesetRun:
    """One preflighted, serially applied changeset. Results survive partial failure."""

    def __init__(self, principal: Any, workspace_id: str, changeset: Changeset) -> None:
        self.principal = principal
        self.workspace_id = workspace_id
        self.checkpoint = changeset.checkpoint
        self.plans = [_Plan(change) for change in changeset.changes]
        self.observed: dict[str, _Observed | None] = {}
        self.guard_entrypoint = False
        self.mount_prefixes: list[str] = []
        self.root_mounted = False
        self.inventory: dict[str, str] = {}
        self.batch_prefixes: dict[str, str] = {}
        self.checkpoint_id: str | None = None
        self.checkpoint_skipped: str | None = None
        self.authority_failed = False
        self.refresh_required = False
        self.recovery: dict[str, str] | None = None
        self.saved_authority = False

    async def execute(self) -> None:
        async with AsyncExitStack() as locks:
            if not await self._preflight(locks):
                return
            # The checkpoint is taken only after a clean preflight under the locks, and before the first mutation.
            if self.checkpoint and not await self._checkpoint_before_writes():
                return
            await self._write_serially()

    def mark_authority_failure(self, exc: Exception) -> None:
        self.authority_failed = True
        started = any(plan.status in {"applied", "unknown"} for plan in self.plans)
        code = "authority_lost" if started else "authority_unavailable"
        if isinstance(exc, RuntimeSessionStale):
            detail = cast(dict[str, str], exc.detail)
            code = detail["code"]
            self.recovery = {
                "code": code,
                "message": detail["message"],
                "hint": detail["hint"],
            }
            if "read" in self.principal.scopes:
                self.recovery["next_operation"] = "runtime_status"
        elif isinstance(exc, HTTPException) and isinstance(exc.detail, dict) and exc.detail.get("code") == "file_authority_changed":
            code = "file_authority_changed"
            detail = cast(dict[str, Any], exc.detail)
            self.recovery = {key: detail[key] for key in ("code", "message", "hint") if isinstance(detail.get(key), str)}
            if "read" in self.principal.scopes:
                self.recovery["next_operation"] = "files_manifest"
        for plan in self.plans:
            if plan.status == "not_attempted" and plan.code is None:
                plan.code = code

    def report(self) -> dict[str, Any]:
        clean = not self.authority_failed and not self.refresh_required and all(plan.status == "applied" for plan in self.plans)
        result: dict[str, Any] = {
            "workspace_id": self.workspace_id,
            "results": [self._result_entry(plan) for plan in self.plans],
            "touched": list({item["path"]: item for plan in self.plans for item in plan.touched}.values()),
            "requires_manifest_refresh": not clean,
        }
        if self.checkpoint_id is not None:
            result["checkpoint_id"] = self.checkpoint_id
        if self.checkpoint_skipped is not None:
            result["checkpoint_skipped"] = self.checkpoint_skipped
        if self.recovery is not None:
            result["recovery"] = self.recovery
        return result

    @staticmethod
    def _result_entry(plan: _Plan) -> dict[str, Any]:
        entry: dict[str, Any] = {"path": plan.path, "op": plan.op, "status": plan.status}
        if plan.target is not None:
            entry["to"] = plan.target
        # An intended hash is reported only for a confirmed write; never for an attempt that failed or was withheld.
        if plan.status == "applied" and plan.generated_hash is not None:
            entry["content_hash"] = plan.generated_hash
        if plan.code is not None:
            entry["code"] = plan.code[:MAX_CODE_LENGTH]
        return entry

    async def _preflight(self, locks: AsyncExitStack) -> bool:
        """Lock, validate policy, then observe and check every path before the first write."""
        try:
            await self._acquire_locks(locks)
            await self._load_guards()
            self._reject_policy()
            self._reject_path_collisions()
            await self._observe_paths()
            for plan in self.plans:
                if plan.code is None:
                    self._evaluate(plan)
            self._reject_entrypoint_overlap()
        except RuntimeSessionStale:
            raise
        except Exception as exc:
            if isinstance(exc, HTTPException) and isinstance(exc.detail, dict) and exc.detail.get("code") == "file_authority_changed":
                raise
            for plan in self.plans:
                if plan.status == "not_attempted" and plan.code is None:
                    plan.fail("rejected", "preflight_failed")
            return False
        return all(plan.status == "not_attempted" and plan.code is None for plan in self.plans)

    async def _acquire_locks(self, locks: AsyncExitStack) -> None:
        self.guard_entrypoint = any(plan.op in {"write", "patch"} and _requires_entrypoint_wiring(plan.path, "module_ts") for plan in self.plans)
        paths = {path for plan in self.plans for path in plan.paths()}
        if self.guard_entrypoint:
            paths.add(_USERSPACE_PREVIEW_ENTRY_PATH)
        for lock in await userspace_service._get_workspace_file_mutation_locks(self.workspace_id, sorted(paths)):
            await locks.enter_async_context(lock)

    async def _load_guards(self) -> None:
        from runtime.core.workspace_ops import workspace_mount_target_repo_relative_path

        mounts = await userspace_service.list_workspace_mounts(self.workspace_id, self.principal.user_id, is_admin=self.principal.is_admin)
        for mount in mounts:
            target = str(getattr(mount, "target_path", "") or "")
            if target.rstrip("/") == "/workspace":
                self.root_mounted = True
            prefix = workspace_mount_target_repo_relative_path(target)
            if prefix:
                self.mount_prefixes.append(prefix)
        entries = await userspace_service.list_workspace_files(
            self.workspace_id,
            self.principal.user_id,
            is_admin=self.principal.is_admin,
            include_dirs=True,
            initialize_git=False,
        )
        for entry in entries:
            parts = entry.path.split("/")
            for index in range(1, len(parts) + 1):
                prefix = "/".join(parts[:index])
                self.inventory.setdefault(prefix.casefold(), prefix)

    def _reject_path_collisions(self) -> None:
        prefixes = self.batch_prefixes
        files: set[str] = set()
        descendants: set[str] = set()
        for plan in self.plans:
            if plan.code is not None:
                continue
            for path in plan.paths():
                parts = path.split("/")
                folded = path.casefold()
                for index in range(1, len(parts) + 1):
                    prefix = "/".join(parts[:index])
                    key = prefix.casefold()
                    existing = prefixes.setdefault(key, prefix)
                    if existing != prefix:
                        plan.fail("rejected", "path_alias")
                    if index < len(parts):
                        if key in files:
                            plan.fail("rejected", "path_overlap")
                        descendants.add(key)
                if folded in files or folded in descendants:
                    plan.fail("rejected", "path_overlap")
                files.add(folded)

    def _reject_policy(self) -> None:
        """Reject reserved, mounted and over-deep paths before any read, including the generated entrypoint."""
        entry_code = self._path_code(_USERSPACE_PREVIEW_ENTRY_PATH) if self.guard_entrypoint else None
        for plan in self.plans:
            code = next((item for item in (self._path_code(path) for path in plan.paths()) if item is not None), None)
            if code is None and any(self._is_alias(path) for path in plan.paths()):
                code = "path_alias"
            if code is None and entry_code is not None and plan.op in {"write", "patch"} and _requires_entrypoint_wiring(plan.path, "module_ts"):
                code = entry_code
            if code is not None:
                plan.fail("rejected", code)

    async def _observe_paths(self) -> None:
        paths = {path for plan in self.plans if plan.code is None for path in plan.paths()}
        if self.guard_entrypoint and self._path_code(_USERSPACE_PREVIEW_ENTRY_PATH) is None:
            paths.add(_USERSPACE_PREVIEW_ENTRY_PATH)
        for path in sorted(paths):
            try:
                self.observed[path] = await self._observe(path)
            except RuntimeSessionStale:
                raise
            except Exception as exc:
                if isinstance(exc, HTTPException) and isinstance(exc.detail, dict) and exc.detail.get("code") == "file_authority_changed":
                    raise
                self.observed[path] = None

    async def _observe(self, path: str) -> _Observed:
        try:
            file = await userspace_service.get_workspace_file(
                self.workspace_id,
                path,
                self.principal.user_id,
                is_admin=self.principal.is_admin,
                initialize_git=False,
            )
        except HTTPException as exc:
            if exc.status_code == 404 and exc.detail == "File not found":
                return _Observed(present=False)
            if exc.status_code == 400 and exc.detail == "Workspace path is not a regular file":
                return _Observed(present=True, directory=True)
            raise
        return _Observed(present=True, file=file, content_hash=sha256_text(file.content))

    def _path_code(self, path: str | None) -> str | None:
        from runtime.core.workspace_ops import workspace_path_matches_mount_prefix

        if path is None:
            return None
        if userspace_service.is_reserved_internal_path(path):
            return "reserved_path"
        if self.root_mounted or any(workspace_path_matches_mount_prefix(path, prefix) for prefix in self.mount_prefixes):
            return "mounted_path"
        if len(path.split("/")) > MAX_PATH_DEPTH:
            return "path_too_deep"
        return None

    def _is_alias(self, path: str) -> bool:
        parts = path.split("/")
        for index in range(1, len(parts) + 1):
            prefix = "/".join(parts[:index])
            existing = self.inventory.get(prefix.casefold())
            if existing is not None and existing != prefix:
                return True
        return False

    @staticmethod
    def _hash_conflict(current: _Observed | None, expected: str) -> str | None:
        if current is None:
            return None
        if not current.present:
            return "not_found"
        return None if current.content_hash == expected else "content_hash_conflict"

    def _evaluate(self, plan: _Plan) -> None:
        if any(self.observed.get(path) is None for path in plan.paths()):
            plan.fail("rejected", "observe_failed")
            return
        if any(observed.directory for path in plan.paths() if (observed := self.observed[path]) is not None):
            plan.fail("unknown", "directory_target")
            self.refresh_required = True
            return
        if plan.op == "write":
            self._evaluate_write(plan)
        elif plan.op == "patch":
            self._evaluate_patch(plan)
        elif plan.op == "delete":
            conflict = self._hash_conflict(self.observed[plan.path], plan.change.base_hash)
            if conflict is not None:
                plan.fail("conflict", conflict)
        else:
            self._evaluate_move(plan)

    def _evaluate_write(self, plan: _Plan) -> None:
        current = self.observed[plan.path]
        assert current is not None
        if plan.change.base_hash is None:
            if current.present:
                plan.fail("conflict", "already_exists")
            else:
                self._generate(plan, plan.change.content, None)
            return
        conflict = self._hash_conflict(current, plan.change.base_hash)
        if conflict is not None:
            plan.fail("conflict", conflict)
        else:
            self._generate(plan, plan.change.content, current.file)

    def _evaluate_patch(self, plan: _Plan) -> None:
        current = self.observed[plan.path]
        assert current is not None
        conflict = self._hash_conflict(current, plan.change.base_hash)
        if conflict is not None:
            plan.fail("conflict", conflict)
            return
        content = current.file.content
        for edit in plan.change.edits:
            matches = count_matches(content, edit.old)
            if matches == 0:
                plan.fail("rejected", "edit_not_found")
                return
            if matches > 1:
                plan.fail("rejected", "edit_not_unique")
                return
            content = content.replace(edit.old, edit.new, 1)
        self._generate(plan, content, current.file)

    def _evaluate_move(self, plan: _Plan) -> None:
        target = plan.target
        assert target is not None
        destination = self.observed[target]
        assert destination is not None
        conflict = self._hash_conflict(self.observed[plan.path], plan.change.base_hash)
        if conflict is not None:
            plan.fail("conflict", conflict)
        elif destination.present:
            plan.fail("conflict", "already_exists")

    def _generate(self, plan: _Plan, content: str, existing: Any) -> None:
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            plan.fail("rejected", "content_too_large")
            return
        plan.generated_hash = sha256_text(content)
        try:
            plan.request = _upsert_request(content, plan.change, existing)
        except ValidationError:
            plan.fail("rejected", "invalid_metadata")
            return
        plan.wires_entrypoint = _requires_entrypoint_wiring(plan.path, plan.request.artifact_type)
        if plan.wires_entrypoint:
            entrypoint = self.observed.get(_USERSPACE_PREVIEW_ENTRY_PATH)
            if entrypoint is None:
                plan.fail("rejected", "observe_failed")
                return
            plan.entrypoint_before = entrypoint.content_hash

    def _reject_entrypoint_overlap(self) -> None:
        explicit = [plan for plan in self.plans if _USERSPACE_PREVIEW_ENTRY_PATH in plan.paths()]
        rewiring = [plan for plan in self.plans if plan.wires_entrypoint and plan.path != _USERSPACE_PREVIEW_ENTRY_PATH]
        parts = _USERSPACE_PREVIEW_ENTRY_PATH.split("/")
        aliases = bool(rewiring) and (
            self._is_alias(_USERSPACE_PREVIEW_ENTRY_PATH)
            or any(
                (existing := self.batch_prefixes.get(prefix.casefold())) is not None and existing != prefix
                for index in range(1, len(parts) + 1)
                for prefix in ["/".join(parts[:index])]
            )
        )
        if aliases:
            for plan in rewiring:
                if plan.code is None:
                    plan.fail("rejected", "path_alias")
        if explicit and rewiring:
            for plan in explicit + rewiring:
                if plan.code is None:
                    plan.fail("rejected", "entrypoint_overlap")

    async def _checkpoint_before_writes(self) -> bool:
        """Local snapshot only; a failed checkpoint withholds every write."""
        try:
            scm = (await userspace_service.get_workspace_scm_connection(self.workspace_id, self.principal.user_id)).scm
            if scm.connected:
                self.checkpoint_skipped = "scm_connected"
                return True
            snapshot = await userspace_service.create_snapshot(
                self.workspace_id,
                self.principal.user_id,
                CHECKPOINT_MESSAGE,
                auto_sync_to_scm=False,
            )
        except RuntimeSessionStale:
            raise
        except Exception as exc:
            if isinstance(exc, HTTPException) and isinstance(exc.detail, dict) and exc.detail.get("code") == "file_authority_changed":
                raise
            self.checkpoint_skipped = "checkpoint_failed"
            for plan in self.plans:
                plan.fail("not_attempted", "checkpoint_failed")
            return False
        self.checkpoint_id = snapshot.id
        return True

    async def _write_serially(self) -> None:
        rewiring: _Plan | None = None
        for plan in self.plans:
            if plan.wires_entrypoint and rewiring is None:
                rewiring = plan
            try:
                await self._mutate(plan)
            except Exception as exc:
                status, code = _failure_outcome(exc)
                plan.fail(status, code)
                if isinstance(exc, RuntimeSessionStale) or code == "file_authority_changed":
                    self.mark_authority_failure(exc)
                # Re-read whenever the outcome is uncertain or a rewired entrypoint may have changed (e.g. live-data rejection).
                if status == "unknown" or plan.wires_entrypoint:
                    await self._observe_after_failure(plan)
                break
        if rewiring is not None:
            await self._note_entrypoint(rewiring)

    async def _mutate(self, plan: _Plan) -> None:
        workspace_id, user_id, change = self.workspace_id, self.principal.user_id, plan.change
        if plan.op in {"write", "patch"}:
            assert plan.request is not None
            await userspace_service.upsert_workspace_file(
                workspace_id,
                plan.path,
                plan.request,
                user_id,
                expected_content_hash=change.base_hash,
                require_content_hash=True,
                mutation_lock_held=True,
            )
            plan.touched.append({"path": plan.path, "content_hash": plan.generated_hash})
        elif plan.op == "delete":
            await userspace_service.delete_workspace_file(
                workspace_id,
                plan.path,
                user_id,
                expected_content_hash=change.base_hash,
                require_content_hash=True,
                mutation_lock_held=True,
            )
            plan.touched.append({"path": plan.path, "content_hash": None})
        else:
            await userspace_service.move_workspace_file(
                workspace_id,
                plan.path,
                change.to,
                user_id,
                expected_content_hash=change.base_hash,
                require_content_hash=True,
                mutation_lock_held=True,
            )
            plan.touched.extend([{"path": plan.path, "content_hash": None}, {"path": change.to, "content_hash": change.base_hash}])
        plan.status = "applied"

    async def _note_entrypoint(self, plan: _Plan) -> None:
        """Report a rewired entrypoint only when its observed bytes changed."""
        try:
            observed = await self._observe(_USERSPACE_PREVIEW_ENTRY_PATH)
        except Exception as exc:
            if isinstance(exc, RuntimeSessionStale) or _failure_outcome(exc)[1] == "file_authority_changed":
                self.mark_authority_failure(exc)
            self.refresh_required = True
            return
        if observed.directory or (not observed.present and not self.saved_authority):
            if plan.status == "applied":
                plan.fail("unknown", "outcome_unknown")
            self.refresh_required = True
            return
        if observed.content_hash != plan.entrypoint_before:
            plan.touched.append({"path": _USERSPACE_PREVIEW_ENTRY_PATH, "content_hash": observed.content_hash})

    async def _observe_after_failure(self, plan: _Plan) -> None:
        """Re-read authoritative state after an uncertain or entrypoint-affecting outcome; report only what changed."""
        paths = plan.paths()
        for path in dict.fromkeys(paths):
            try:
                now = await self._observe(path)
            except Exception as exc:
                if isinstance(exc, RuntimeSessionStale) or _failure_outcome(exc)[1] == "file_authority_changed":
                    self.mark_authority_failure(exc)
                self.refresh_required = True
                continue
            if now.directory or (not now.present and not self.saved_authority):
                if plan.status == "applied":
                    plan.fail("unknown", "outcome_unknown")
                self.refresh_required = True
                continue
            before = self.observed.get(path)
            if before is None:
                self.refresh_required = True
                plan.touched.append({"path": path, "content_hash": now.content_hash if now.present else None})
            elif now.present != before.present or now.content_hash != before.content_hash:
                plan.touched.append({"path": path, "content_hash": now.content_hash if now.present else None})


async def apply_changeset(
    principal: Any,
    workspace_id: str,
    payload: dict[str, Any],
    limits: ChangesetLimits = INLINE_LIMITS,
    *,
    encoded_bytes: int | None = None,
) -> dict[str, Any]:
    """Apply a strict batch under the workspace file authority and report per-path results."""
    changeset = parse_changeset(payload, limits, encoded_bytes=encoded_bytes)
    run = _ChangesetRun(principal, workspace_id, changeset)
    try:
        from ragtime.userspace.runtime_service import userspace_runtime_service  # inline-import: keep

        async with userspace_runtime_service.workspace_file_authority(workspace_id) as authority:
            run.saved_authority = authority.is_saved
            await run.execute()
    except Exception as exc:
        run.mark_authority_failure(exc)
    return run.report()
