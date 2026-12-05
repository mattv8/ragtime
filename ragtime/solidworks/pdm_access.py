"""Administrative checks and grants for indexed PDM file access."""

import asyncio
import hashlib
import json
import logging
import re
import time

from fastapi import HTTPException
from pydantic import SecretStr

from ragtime.indexer.pdm_service import pdm_ordinal_key, sample_pdm_paths_by_top_folder, valid_pdm_sample_path
from ragtime.indexer.repository import repository
from ragtime.solidworks.host_activity import HostUpdatingError, host_activity, host_key
from ragtime.solidworks.host_status import SolidworksHostStatusService
from ragtime.solidworks.host_updater import parse_host_version
from ragtime.solidworks.linking import effective_link_write, links_of
from ragtime.solidworks.pdm_link import PdmLinkError, resolve_link_index_name, resolve_pdm_links
from ragtime.solidworks.pdm_rights import _error, _update_backoff, pdm_rights_service
from ragtime.solidworks.protocol import SolidworksProtocolError, build_request, encode_request

logger = logging.getLogger(__name__)
_HASH = re.compile(r"^[0-9a-f]{64}$")
_STATUSES = {"readable", "denied", "not_found", "error", "unchecked"}
_LOGIN_FAILURE_WINDOW_SECONDS = 15 * 60
_MAX_LOGIN_FAILURES = 5
_MAX_LOGIN_BUCKETS = 1024
_TOO_MANY_ATTEMPTS = {"code": "too_many_attempts", "message": "Too many failed PDM administrator logins. Try again in 15 minutes."}


def _scope_hash(plan_hash: str, root: bool, folders: list[str], complete: bool) -> str:
    payload = plan_hash + str(root).lower() + json.dumps(folders, ensure_ascii=True, separators=(",", ":")) + str(complete).lower()
    return hashlib.sha256(payload.encode()).hexdigest()


class _ScopeProgress:
    def __init__(self):
        self.root = False
        self.leaks: dict[tuple[str, str], str] = {}

    def result(self, plan_hash: str, complete: bool) -> dict:
        folders = sorted(self.leaks.values(), key=pdm_ordinal_key)
        return {"root": self.root, "folders": folders, "complete": complete, "hash": _scope_hash(plan_hash, self.root, folders, complete)}


_MESSAGES = {
    "pdm_admin_login_failed": "PDM refused the administrator login. Check the user name and password, and that the account may log in to this vault.",
    "pdm_admin_not_authorized": "This PDM account cannot manage users and permissions. Use an account with Can administrate users.",
    "plan_changed": "The vault changed since the preview. Preview again.",
    "host_busy": "The SolidWorks agent is busy. Try again in a minute.",
    "pdm_error": "The PDM permission change failed. Check the vault and try again.",
    "group_has_other_members": "A PDM group with this name already exists and has other members. Rename or remove it in PDM Administration.",
    "group_has_other_permissions": "A PDM group with this name already exists and has permissions Ragtime doesn't manage. Remove those permissions or rename the group in PDM Administration.",
    "group_name_too_long": "The Ragtime group name is too long for PDM.",
    "outcome_unknown": "The change may be partly applied. Preview again to see what is in place.",
}


def _access_error(code: object, details: object, agent_message: object = None, *, check: bool = False) -> dict:
    details = details if isinstance(details, dict) else {}
    if code == "unknown_operation":
        action = "check file access" if check else "fix access"
        return {"code": "host_update_required", "message": f"Update the SolidWorks agent to 0.7.0 or later to {action}."}
    if code == "pdm_conflict" and details.get("reason") in ("plan_changed", "group_has_other_members", "group_has_other_permissions", "group_name_too_long"):
        code = details["reason"]
    if code == "pdm_access_outcome_unknown":
        code = "outcome_unknown"
    if code == "pdm_error" and details.get("stage") in {"create_group", "folder_permissions", "state_permissions", "add_member", "snapshot"}:
        stage = details["stage"]
        message = (
            "PDM refused to create the group, so nothing was changed. You can create the Ragtime group "
            "with no members in PDM Administration, then preview again."
            if stage == "create_group"
            else f"The PDM permission change failed during {stage}."
        )
        member_added = details.get("member_added")
        return {"code": "apply_failed", "message": message, "stage": stage, "member_added": member_added if type(member_added) is bool else None}
    if isinstance(code, str) and code in _MESSAGES:
        message = _MESSAGES[code]
        if (
            code == "group_has_other_members"
            and isinstance(agent_message, str)
            and re.fullmatch(
                r"A PDM group named [^\x00-\x1f\x7f]{1,64} already exists and has other members\. Rename or remove it in PDM Administration\.", agent_message
            )
        ):
            message = agent_message
        if (
            code == "group_has_other_permissions"
            and isinstance(agent_message, str)
            and re.fullmatch(
                r"A PDM group named [^\x00-\x1f\x7f]{1,64} already exists and has permissions Ragtime doesn't manage\. Remove those permissions or rename the group in PDM Administration\.",
                agent_message,
            )
        ):
            message = agent_message
        if code == "pdm_error" and details.get("reason") == "user_not_found":
            message = "The connected vault user was not found in the vault's user list."
        return {"code": code, "message": message}
    reason = details.get("reason")
    if reason not in ("client_missing", "view_missing", "login_failed", "busy"):
        reason = None
    return _error(code if isinstance(code, str) else "internal_error", reason)


def _sample_items(result: object, paths: list[str]) -> tuple[str | None, list[dict]]:
    if not isinstance(result, dict) or "user" not in result or not isinstance(result["user"], (str, type(None))):
        raise ValueError("Invalid user")
    items = result.get("items")
    if not isinstance(items, list) or len(items) != len(paths):
        raise ValueError("Invalid items")
    for item, path in zip(items, paths, strict=True):
        if not isinstance(item, dict) or item.get("vault_path") != path or item.get("status") not in _STATUSES:
            raise ValueError("Invalid item")
    return result["user"], items


def _plan(result: object, *, apply: bool) -> dict:
    if not isinstance(result, dict):
        raise ValueError("Invalid plan")
    if not all(isinstance(result.get(key), str) for key in ("vault", "connected_user", "admin_user", "plan_hash")):
        raise ValueError("Invalid plan")
    group = result.get("group")
    if (
        not isinstance(group, dict)
        or not isinstance(group.get("name"), str)
        or type(group.get("exists")) is not bool
        or type(result.get("write")) is not bool
        or type(result.get("write_activation")) is not bool
        or type(result.get("unchanged")) is not int
        or result["unchanged"] < 0
        or type(result.get("applied")) is not bool
        or result["applied"] != apply
        or "verified" not in result
        or (result.get("verified") is not None and type(result.get("verified")) is not bool)
        or (not apply and result["verified"] is not None)
        or (apply and result["verified"] is None)
        or not _HASH.fullmatch(result["plan_hash"])
        or not isinstance(result.get("notes"), list)
        or not all(isinstance(note, str) for note in result["notes"])
    ):
        raise ValueError("Invalid plan")
    changes = result.get("changes")
    if not isinstance(changes, list) or len(changes) > 1000:
        raise ValueError("Invalid changes")
    for change in changes:
        if (
            not isinstance(change, dict)
            or change.get("kind") not in {"create_group", "folder", "state", "add_member"}
            or not isinstance(change.get("target"), str)
            or any(not isinstance(change.get(key), list) or not all(isinstance(x, str) for x in change[key]) for key in ("add", "remove"))
        ):
            raise ValueError("Invalid change")
    return result


class PdmAccessService:
    def __init__(self):
        self._plans: dict[tuple, tuple[float, bool, bool | None]] = {}
        self._login_failures: dict[tuple[str, str, str, str], list[float]] = {}

    def _login_blocked(self, key: tuple[str, str, str, str]) -> bool:
        now = time.monotonic()
        cutoff = now - _LOGIN_FAILURE_WINDOW_SECONDS
        for existing, timestamps in list(self._login_failures.items()):
            recent = [timestamp for timestamp in timestamps if timestamp > cutoff]
            if recent:
                self._login_failures[existing] = recent
            else:
                del self._login_failures[existing]
        failures = self._login_failures.get(key)
        return failures is not None and len(failures) >= _MAX_LOGIN_FAILURES

    def _record_login_failure(self, key: tuple[str, str, str, str]) -> None:
        self._login_blocked(key)
        if key not in self._login_failures and len(self._login_failures) >= _MAX_LOGIN_BUCKETS:
            oldest = min(self._login_failures, key=lambda existing: self._login_failures[existing][-1])
            del self._login_failures[oldest]
        failures = self._login_failures.setdefault(key, [])
        failures.append(time.monotonic())
        del failures[:-_MAX_LOGIN_FAILURES]

    async def _link(self, config: dict, pdm_tool_id: str):
        if not config.get("enabled", True):
            raise HTTPException(status_code=409, detail={"code": "tool_disabled"})
        try:
            links = await resolve_pdm_links(config)
        except PdmLinkError as exc:
            raise HTTPException(status_code=409, detail={"code": "pdm_link_not_saved"}) from exc
        link = next((item for item in links if item.tool_id == pdm_tool_id), None)
        if link is None:
            raise HTTPException(status_code=409, detail={"code": "pdm_link_not_saved"})
        return link

    async def check(self, config: dict, pdm_tool_id: str) -> dict:
        link = await self._link(config, pdm_tool_id)
        samples = await sample_pdm_paths_by_top_folder(await resolve_link_index_name(link))
        samples = {folder: valid for folder, paths in samples.items() if (valid := [path for path in paths if valid_pdm_sample_path(path)])}
        pinned = bool((config.get("connection_config") or {}).get("host_keys"))
        empty: dict = {
            "checked": False,
            "user": None,
            "folders": [],
            "summary": {"total": 0, "readable": 0, "denied": 0, "unknown": 0},
            "host_key_pinned": pinned,
        }
        if not samples:
            return {**empty, "error": {"code": "no_index", "message": "The search index has no files to test yet."}}
        context, timeout = await pdm_rights_service.pdm_context(config, pdm_tool_id)
        if context is None:
            return {**empty, "error": _error("pdm_vault_invalid")}
        paths = [values[index] for index in range(2) for values in samples.values() if index < len(values)]
        batches: list[tuple[dict, list[str]]] = []
        start = 0
        while start < len(paths) and len(batches) < 2:
            end = min(start + 50, len(paths))
            while end > start:
                request = build_request("pdm.files.readable", {"paths": paths[start:end]}, context)
                try:
                    encode_request(request)
                    break
                except SolidworksProtocolError:
                    end -= 1
            if end == start:
                return {**empty, "error": _error("internal_error")}
            batches.append((request, paths[start:end]))
            start = end
        selected = set(paths[:start])
        samples = {folder: chosen for folder, values in samples.items() if (chosen := [path for path in values if path in selected])}
        deadline = time.monotonic() + timeout

        async def work(ticket):
            user = None
            items = []
            transport = pdm_rights_service.transport_factory(config)
            for request, batch in batches:
                result, error = await pdm_rights_service._call(
                    transport,
                    request,
                    deadline - time.monotonic(),
                    error_mapper=lambda code, details, message: _access_error(code, details, message, check=True),
                )
                if error:
                    return None, [], error
                try:
                    batch_user, values = _sample_items(result, batch)
                except (ValueError, TypeError):
                    return None, [], _error("internal_error")
                user = user or batch_user
                items.extend(values)
            return user, items, None

        try:
            user, items, error = await host_activity.run_call(host_key(config), timeout, work)
        except HostUpdatingError:
            user, items, error = None, [], _error("host_updating")
        _update_backoff(config, context, error)
        if error:
            return {**empty, "error": error}
        statuses = {item["vault_path"]: item["status"] for item in items}
        folders = []
        summary = {"total": len(samples), "readable": 0, "denied": 0, "unknown": 0}
        for folder, values in samples.items():
            states = [statuses[path] for path in values]
            status = "readable" if "readable" in states else "denied" if "denied" in states else "unknown"
            summary[status] += 1
            folders.append({"folder": folder, "status": status, "samples": len(values), "denied": states.count("denied")})
        return {"checked": True, "user": user, "folders": folders, "summary": summary, "error": None, "host_key_pinned": pinned}

    async def _scope(self, config: dict, pdm_tool_id: str, approved: tuple[str, ...], plan_hash: str, *, progress: _ScopeProgress | None = None) -> dict:
        progress = progress if progress is not None else _ScopeProgress()
        rights = await pdm_rights_service.rights(config, pdm_tool_id, [], update_backoff=False)
        root_rights = rights["root"]["rights"]
        complete = not rights["error"] and rights["root"]["checked"] and root_rights is not None
        progress.root = bool(root_rights and (root_rights["add_files"] or root_rights["check_out"]))
        ancestors = {"\\"}
        approved_paths = [pdm_ordinal_key(path.rstrip("\\")) for path in approved]
        approved_folded = [path.rstrip("\\").casefold() for path in approved]
        for path in approved:
            segments = path.strip("\\").split("\\")
            for index in range(1, len(segments)):
                ancestors.add("\\" + "\\".join(segments[:index]))
        for parent in sorted(ancestors, key=pdm_ordinal_key):
            offset, snapshot = 0, None
            for _ in range(10):
                page = await pdm_rights_service.folders(config, pdm_tool_id, parent, offset, snapshot, update_backoff=False)
                if page["error"]:
                    complete = False
                    break
                for child in page["items"]:
                    child_rights = child["rights"]
                    if child_rights is None:
                        complete = False
                        continue
                    path = child["vault_path"]
                    folded = pdm_ordinal_key(path.rstrip("\\"))
                    casefolded = path.rstrip("\\").casefold()
                    covered = any(
                        (folded == allowed or folded.startswith(allowed + "\\")) and (casefolded == alternate or casefolded.startswith(alternate + "\\"))
                        for allowed, alternate in zip(approved_paths, approved_folded, strict=True)
                    )
                    if not covered and (child_rights["add_files"] or child_rights["check_out"]):
                        progress.leaks.setdefault((folded, casefolded), path)
                next_offset = page["next_offset"]
                if next_offset is None:
                    break
                if next_offset <= offset or (snapshot is not None and snapshot != page["snapshot"]):
                    complete = False
                    break
                offset, snapshot = next_offset, page["snapshot"]
            else:
                complete = False
        return progress.result(plan_hash, bool(complete))

    async def preview(self, config: dict, pdm_tool_id: str, admin_user: str, admin_password: SecretStr, *, principal_id: str) -> dict:
        return await self._grant(config, pdm_tool_id, admin_user, admin_password, None, None, principal_id)

    async def apply(
        self, config: dict, pdm_tool_id: str, admin_user: str, admin_password: SecretStr, plan_hash: str, write_scope_hash: str | None, *, principal_id: str
    ) -> dict:
        return await self._grant(config, pdm_tool_id, admin_user, admin_password, plan_hash, write_scope_hash, principal_id)

    async def _grant(self, config, pdm_tool_id, admin_user, admin_password, plan_hash, write_scope_hash, principal_id):
        login_key = (principal_id, str(config.get("id") or ""), pdm_tool_id, hashlib.sha256(admin_user.encode()).hexdigest())
        if self._login_blocked(login_key):
            result = {"plan": None, "write_scope": None, "error": dict(_TOO_MANY_ATTEMPTS)}
            if plan_hash is None:
                result["host_key_pinned"] = bool((config.get("connection_config") or {}).get("host_keys"))
            return result
        saved = await repository.get_tool_config(config.get("id"))
        if saved is None or saved.tool_type != "solidworks":
            raise HTTPException(status_code=404, detail="Tool configuration not found")
        config = saved.model_dump()
        link = await self._link(config, pdm_tool_id)
        entry = next(item for item in links_of(config) if item["pdm_tool_id"] == pdm_tool_id)
        pinned = bool((config.get("connection_config") or {}).get("host_keys"))
        response_base = {"host_key_pinned": pinned} if plan_hash is None else {}
        context, timeout = await pdm_rights_service.pdm_context(config, pdm_tool_id)
        if context is None:
            return {**response_base, "plan": None, "write_scope": None, "error": _error("pdm_vault_invalid")}
        status = await SolidworksHostStatusService(transport_factory=pdm_rights_service.transport_factory).host_status(config, include_pdm=False)
        version = parse_host_version(status.get("host_version"))
        if status.get("error"):
            return {**response_base, "plan": None, "write_scope": None, "error": status["error"]}
        if version is None or version < (0, 7, 0):
            return {**response_base, "plan": None, "write_scope": None, "error": _access_error("unknown_operation", {})}
        timeout = max(timeout, 60)
        context["allow_write"] = effective_link_write(config, entry)
        context["pdm"]["approved_folders"] = list(link.approved_folders)
        password = admin_password.get_secret_value()
        arguments = {"admin_user": admin_user, "admin_password": password}

        async def call(operation, args):
            deadline = time.monotonic() + timeout
            dispatched = False

            async def work(ticket):
                nonlocal dispatched
                if self._login_blocked(login_key):
                    return None, dict(_TOO_MANY_ATTEMPTS)
                remaining = deadline - time.monotonic()
                if remaining < 1:
                    return None, _error("timeout")
                request = build_request(operation, args, {**context, "deadline_seconds": max(1, int(remaining) - 10)})
                transport = pdm_rights_service.transport_factory(config)
                dispatched = True
                result, error = await pdm_rights_service._call(
                    transport,
                    request,
                    remaining,
                    via_stdin=True,
                    error_mapper=_access_error,
                    outcome_unknown_on_failure=operation == "pdm.access.apply",
                )
                if error and error.get("code") == "pdm_admin_login_failed":
                    self._record_login_failure(login_key)
                return result, error

            try:
                result, error = await host_activity.run_call(host_key(config), timeout, work)
            except HostUpdatingError:
                return None, _error("host_updating")
            except Exception as exc:
                logger.warning("PDM access call failed: exception=%s", type(exc).__name__)
                if operation == "pdm.access.apply" and dispatched:
                    return None, _access_error("pdm_access_outcome_unknown", {})
                return None, _error("internal_error")
            if (
                operation == "pdm.access.apply"
                and dispatched
                and error
                and error.get("code")
                in {"operation_timeout", "host_not_running", "ssh_unreachable", "internal_error", "pdm_error", "pdm_unavailable", "invalid_arguments"}
            ):
                return None, _access_error("pdm_access_outcome_unknown", {})
            if error is None:
                try:
                    result = _plan(result, apply=operation == "pdm.access.apply")
                except (ValueError, TypeError):
                    return None, _access_error("pdm_access_outcome_unknown", {}) if operation == "pdm.access.apply" else _error("internal_error")
                if operation == "pdm.access.preview":
                    self._login_failures.pop(login_key, None)
            return result, error

        admin_key = hashlib.sha256(admin_user.encode()).hexdigest()
        key = (
            principal_id,
            config.get("id"),
            pdm_tool_id,
            link.vault,
            admin_key,
            plan_hash,
            context["allow_write"],
            tuple(link.approved_folders),
            host_key(config),
        )
        if plan_hash is None:
            preview, error = await call("pdm.access.preview", arguments)
        else:
            cached = self._plans.get(key)
            if cached is None or cached[0] <= time.monotonic():
                self._plans.pop(key, None)
                return {"plan": None, "write_scope": None, "error": _access_error("pdm_conflict", {"reason": "plan_changed"})}
            preview, error = None, None
        scope = None
        if error is not None:
            return {**response_base, "plan": None, "write_scope": None, "error": error}
        if plan_hash is None:
            if not isinstance(preview, dict):
                return {**response_base, "plan": None, "write_scope": None, "error": _error("internal_error")}
            requires_scope = preview["write_activation"]
            key = (
                principal_id,
                config.get("id"),
                pdm_tool_id,
                link.vault,
                admin_key,
                preview["plan_hash"],
                context["allow_write"],
                tuple(link.approved_folders),
                host_key(config),
            )
            current_hash = preview["plan_hash"]
        else:
            assert cached is not None
            requires_scope = cached[1]
            current_hash = plan_hash
        if requires_scope:
            progress = _ScopeProgress()
            try:
                scope = await asyncio.wait_for(self._scope(config, pdm_tool_id, link.approved_folders, current_hash, progress=progress), timeout=timeout)
            except TimeoutError:
                scope = progress.result(current_hash, False)
        if plan_hash is None:
            self._plans = {item: value for item, value in self._plans.items() if value[0] > time.monotonic()}
            if len(self._plans) >= 256:
                self._plans.pop(next(iter(self._plans)))
            self._plans[key] = (time.monotonic() + 600, requires_scope, scope["root"] if scope is not None else None)
        if plan_hash is not None and requires_scope:
            if not write_scope_hash:
                raise HTTPException(status_code=409, detail={"code": "write_scope_not_acknowledged"})
            if scope is None or write_scope_hash != scope["hash"] or cached[2] != scope["root"]:
                raise HTTPException(status_code=409, detail={"code": "write_scope_changed"})
        if plan_hash is not None:
            self._plans.pop(key, None)
            result, error = await call("pdm.access.apply", {**arguments, "plan_hash": plan_hash})
        else:
            result = preview
        if error is None and plan_hash is not None and isinstance(result, dict):
            logger.info(
                "PDM access granted: tool=%s pdm_tool=%s principal=%s changes=%d verified=%s",
                config.get("id"),
                pdm_tool_id,
                principal_id,
                len(result["changes"]),
                result["verified"],
            )
        return {**response_base, "plan": result, "write_scope": scope, "error": error}


pdm_access_service = PdmAccessService()
