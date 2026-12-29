"""Per-launch, read-only SolidWorks and PDM selections for the desktop profile."""

import asyncio
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from ragtime.solidworks.desktop_transport import CAD_OPERATIONS, MAX_ARTIFACT_BYTES, OPERATIONS, PDM_OPERATIONS, AgentError, DesktopTransport

_VIEWS = ("front", "right", "top", "isometric")
_FORMATS = ("step", "stl", "3mf", "glb")
_TTL_SECONDS = 900
_MAX_ARTIFACTS = 8


def _valid_arguments(operation: str, args: dict) -> bool:
    if not isinstance(args, dict):
        return False
    if operation == "model.export":
        return set(args) == {"format"} and args["format"] in _FORMATS
    if operation == "model.preview":
        return set(args) <= {"view"} and args.get("view", "isometric") in _VIEWS
    if operation == "pdm.search":
        query, limit = args.get("query"), args.get("limit", 10)
        return (
            set(args) <= {"query", "limit"}
            and type(limit) is int
            and 1 <= limit <= 25
            and isinstance(query, str)
            and 0 < len(query) <= 255
            and bool(query.strip())
            and query.isprintable()
            and len(query.encode("utf-16-le")) <= 255 * 2
            and not any(c in query for c in '"<>|:*?\\/;[]%')
        )
    if operation in ("pdm.lookup", "pdm.references"):
        return set(args) == {"document_id", "folder_id"} and all(type(v) is int and 0 < v <= 2147483647 for v in args.values())
    return not args


def _valid_identity(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _vaults(result: dict) -> list[dict]:
    views = result.get("vaults")
    if not isinstance(views, list):
        raise AgentError("protocol_error")
    names: set[str] = set()
    for view in views:
        if (
            not isinstance(view, dict)
            or set(view) != {"vault", "user", "identity"}
            or not _valid_identity(view["identity"])
            or not all(isinstance(view[k], str) and view[k].strip() for k in ("vault", "user"))
            or view["vault"].casefold() in names
        ):
            raise AgentError("protocol_error")
        names.add(view["vault"].casefold())
    return views


def _check_vault_result(operation: str, arguments: dict, result: dict) -> None:
    items = result.get("items")
    if (
        set(result) != {"vault", "items", "incomplete"}
        or not isinstance(result["incomplete"], bool)
        or not isinstance(items, list)
        or len(items) > arguments.get("limit", 10 if operation == "pdm.search" else 25)
        or (operation == "pdm.lookup" and len(items) != 1)
    ):
        raise AgentError("protocol_error")
    for item in items:
        if not isinstance(item, dict) or set(item) - {"document_id", "folder_id", "name", "path", "version", "revision", "state"}:
            raise AgentError("protocol_error")
        path = item.get("path")
        if (
            not isinstance(path, str)
            or not path.startswith("\\")
            or ":" in path
            or "/" in path
            or any(part in ("", ".", "..") for part in path[1:].split("\\"))
            or path.rsplit("\\", 1)[-1] != item.get("name")
            or not all(type(item.get(key)) is int and item[key] > 0 for key in ("document_id", "folder_id", "version"))
            or not all(item.get(key) is None or isinstance(item[key], str) for key in ("revision", "state"))
            or (operation == "pdm.lookup" and not arguments.items() <= item.items())
        ):
            raise AgentError("protocol_error")


def _check_part_result(operation: str, result: dict) -> None:
    if operation == "documents.list":
        items = result.get("items")
        if set(result) != {"items"} or not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
            raise AgentError("protocol_error")
        result = items[0]
        if result.get("read_only") is not True or result.get("opened_by_host") is not True:
            raise AgentError("protocol_error")
    if result.get("type") != "part" or "path" in result or "items" in result:
        raise AgentError("protocol_error")


@dataclass(frozen=True)
class _Artifact:
    name: str
    data: bytes
    expires: float


class DesktopSolidworksService:
    """Selections come from trusted setup actions, never from model arguments."""

    def __init__(self, payload_root: Path, profile_root: Path) -> None:
        if not payload_root.is_absolute() or not profile_root.is_absolute():
            raise ValueError("Absolute desktop roots required.")
        self._transport = DesktopTransport(payload_root, profile_root)
        self._document: dict | None = None
        self._vault: dict | None = None
        self._artifacts: dict[str, _Artifact] = {}
        self._pending: dict[str, asyncio.Task[tuple[dict, bytes]]] = {}
        self._generation = {"cad": 0, "pdm": 0, "pdm_probe": 0}
        self._cad_idle = asyncio.Event()
        self._cad_idle.set()
        self._closed = False

    def _cancel(self, tool: str) -> None:
        self._generation[tool] += 1
        pending = self._pending.get(tool)
        if pending and not pending.done():
            pending.cancel()

    def revoke_document(self) -> None:
        self._document = None
        self._artifacts.clear()
        self._cancel("cad")

    def revoke_vault(self) -> None:
        self._vault = None
        self._cancel("pdm")
        self._cancel("pdm_probe")
        self._transport.disconnect()

    async def close(self) -> None:
        self._closed = True
        self.revoke_vault()
        self.revoke_document()
        await asyncio.gather(*self._pending.values(), return_exceptions=True)
        await self._transport.close()

    async def _call(self, operation: str, arguments: dict, grant: dict) -> tuple[dict, bytes]:
        if self._closed:
            raise AgentError("host_unavailable")
        tool = "pdm" if operation.startswith("pdm.") else "cad"
        # The signed-in view probe owns a separate, nonprompting child and must still detect logout during a read.
        if operation == "pdm.status" and not grant:
            tool = "pdm_probe"
        if tool in self._pending:
            raise AgentError("host_busy")
        generation = self._generation[tool]
        task = asyncio.create_task(self._transport.call(operation, arguments, grant))
        self._pending[tool] = task
        if tool == "cad":
            self._cad_idle.clear()
        try:
            response = await task
            if generation != self._generation[tool]:
                raise asyncio.CancelledError
            return response
        except asyncio.CancelledError:
            if tool == "pdm":
                self.revoke_vault()
            raise
        finally:
            del self._pending[tool]
            if tool == "cad":
                self._cad_idle.set()

    async def select_vault(self, vault: str, identity: str) -> dict:
        self.revoke_vault()
        if not isinstance(vault, str) or not vault.strip() or not _valid_identity(identity):
            return AgentError("invalid_arguments").response()
        try:
            grant = {"vault": vault, "identity": identity}
            result, _ = await self._call("pdm.status", {}, {**grant, "connect": True})
            view = _vaults({"vaults": [result]})[0]
            if not grant.items() <= view.items():
                raise AgentError("pdm_identity_changed")
            self._vault = grant
            return {"ok": True, "result": {"vault": vault, "user": view["user"]}}
        except AgentError as exc:
            self.revoke_vault()
            return exc.response()

    async def select_document(self, path: Path) -> dict:
        self.revoke_document()
        if (
            not path.is_absolute()
            or path.suffix.casefold() != ".sldprt"
            or ".." in path.parts
            or str(path).startswith(("\\\\", "//"))
            or path.is_relative_to(self._transport.profile_root)
            or path.is_relative_to(self._transport.payload_root)
        ):
            return AgentError("invalid_arguments").response()
        try:
            result, _ = await self._call("status", {}, {"document": str(path)})
            if not _valid_identity(result.get("identity")):
                raise AgentError("protocol_error")
            self._document = {"document": str(path), "identity": result["identity"]}
            return {"ok": True, "result": {"file_name": path.name}}
        except AgentError as exc:
            return exc.response()

    async def execute(self, operation: str, arguments: dict) -> dict:
        if not isinstance(operation, str) or operation not in OPERATIONS:
            return AgentError("operation_not_allowed").response()
        if not _valid_arguments(operation, arguments):
            return AgentError("invalid_arguments").response()
        try:
            arguments = dict(arguments)
            grant = self._document if operation in CAD_OPERATIONS else self._vault if operation in PDM_OPERATIONS else {}
            if grant is None:
                raise AgentError("selection_required")
            result, data = await self._call(operation, arguments, grant)
            if operation == "pdm.status":
                views = _vaults(result)
                if self._vault and not any(self._vault.items() <= v.items() for v in views):
                    self.revoke_vault()
                result = {"vaults": views}
            elif operation in PDM_OPERATIONS:
                if grant is not self._vault or result.pop("identity", None) != grant["identity"] or result.get("vault") != grant["vault"]:
                    raise AgentError("pdm_identity_changed")
                _check_vault_result(operation, arguments, result)
            elif operation in CAD_OPERATIONS:
                if grant is not self._document or result.pop("identity", None) != grant["identity"]:
                    raise AgentError("selection_changed")
                if data:
                    result = self._publish(result, data)
                else:
                    _check_part_result(operation, result)
            return {"ok": True, "result": result}
        except AgentError as exc:
            if operation.startswith("pdm.") and exc.code not in {"host_busy", "invalid_arguments", "pdm_access_denied", "result_too_large"}:
                self.revoke_vault()
            if exc.code == "selection_changed":
                self.revoke_document()
            return exc.response()

    def _publish(self, metadata: dict, data: bytes) -> dict:
        now = time.monotonic()
        self._artifacts = {key: item for key, item in self._artifacts.items() if item.expires > now}
        while len(self._artifacts) >= _MAX_ARTIFACTS or sum(len(item.data) for item in self._artifacts.values()) + len(data) > MAX_ARTIFACT_BYTES:
            del self._artifacts[next(iter(self._artifacts))]
        artifact_id = uuid.uuid4().hex
        name = "model." + metadata["format"]
        self._artifacts[artifact_id] = _Artifact(name, data, now + _TTL_SECONDS)
        return {**metadata, "artifact_id": artifact_id, "file_name": name}

    async def read_artifact(self, artifact_id: str) -> tuple[str, bytes]:
        # A concurrent inspection must not turn a valid export into a 404 and revoke the part.
        while "cad" in self._pending:
            await self._cad_idle.wait()
        grant = self._document
        artifact = self._artifacts.get(artifact_id)
        if not artifact or not grant or artifact.expires <= time.monotonic():
            raise FileNotFoundError
        try:
            result, _ = await self._call("status", {}, grant)
            if grant is not self._document or result.get("identity") != grant["identity"]:
                raise AgentError("selection_changed")
        except AgentError as exc:
            if exc.code != "host_busy":
                self.revoke_document()
            raise FileNotFoundError from None
        if artifact.expires <= time.monotonic():
            raise FileNotFoundError
        return artifact.name, artifact.data
