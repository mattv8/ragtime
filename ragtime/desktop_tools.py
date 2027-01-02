"""Construct tools from explicit per-conversation grants, with live checks at invocation."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import secrets
import tempfile
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator

import jsonschema
import referencing
import referencing.exceptions
from fastapi import APIRouter, HTTPException, Request
from jsonschema.validators import validator_for
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, StrictInt, create_model

from ragtime.core.tool_access import DESKTOP_ALLOWED_TOOL_TYPES
from ragtime.desktop_connections import Connections
from ragtime.desktop_folder_grants import GrantIdentityError
from ragtime.desktop_folders import DesktopFolders
from ragtime.tools.ragtime_connection import PairingError

_DESCRIPTIONS = {
    "postgres": "Read a PostgreSQL table. Arguments: fields (column names), limit (1-100), optional match (column) and value.",
    "mysql": "Read a MySQL table. Arguments: fields (column names), limit (1-100), optional match (column) and value.",
    "mssql": "Read a SQL Server table. Arguments: fields (column names), limit (1-100), optional match (column) and value.",
    "http": "Read the configured HTTPS resource. Pass empty arguments.",
    "ssh": "Read remote machine information. Argument command: hostname, uptime, or df -h.",
    "odoo": "Read Odoo records. Arguments: model, fields (column names), query (display name substring), limit (1-25).",
}


def _reject_external_schema_ref(uri: str) -> Any:
    raise referencing.exceptions.NoSuchResource(uri)


# Hosted schemas come from a remote server: no $ref may fetch over the network or disk.
# referencing exposes its retrieve field through an attrs alias that type checkers do not map to the keyword.
_REGISTRY_FACTORY: Any = referencing.Registry
_OFFLINE_SCHEMA_REGISTRY = _REGISTRY_FACTORY(retrieve=_reject_external_schema_ref)


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FolderQuery(_Closed):
    query: str = Field(min_length=1, max_length=512, description="Plain-text search of the granted local folder")


class GitQuery(_Closed):
    query: str = Field(min_length=1, max_length=512, description="Plain-text search of the granted Git repository")


class ReadArguments(_Closed):
    arguments: dict = Field(default_factory=dict, description="Read parameters for this selected connection only")


class EngineeringRead(ReadArguments):
    operation: str = Field(description="Read operation on the selected part or signed-in vault")


class ToolChoice(_Closed):
    ids: list[str] = Field(max_length=512)
    write_ids: list[str] = Field(default_factory=list, max_length=512)
    mcp_revision: StrictInt | None = None


class McpRevisionChanged(ValueError):
    pass


def _git_label(row: dict[str, Any]) -> str:
    return f"Git: {row['label']} ({row['branch']})" if row.get("branch") else f"Git: {row['label']}"


class DesktopTools:
    def __init__(
        self,
        owner: str,
        folders: DesktopFolders,
        connections: Connections,
        profile_root: Path | None = None,
        *,
        git_sources: Any = None,
        tool_configs_loader: Callable[[], Awaitable[list[Any]]] | None = None,
        tool_groups_loader: Callable[[], Awaitable[list[Any]]] | None = None,
    ) -> None:
        self.owner = owner
        self.folders = folders
        self.git_sources = git_sources
        self.connections = connections
        self.engineering: Any = None
        self.paired_servers: Any = None
        self.mcp: Any = None
        self._mcp_snapshot: tuple[int, int] | None = None
        self.document: str | None = None
        self.vault: tuple[str, str] | None = None
        self.vault_user: str | None = None
        self._selected: dict[str, frozenset[str]] = {}
        self._write_selected: dict[str, frozenset[str]] = {}
        self._tool_config_revision = 0
        self._mutating = 0
        self._configs_need_pruning = False
        self._tool_configs_loader = tool_configs_loader or self._load_tool_configs
        self._tool_groups_loader = tool_groups_loader or self._load_tool_groups
        self._revision = 0
        self._chat_revisions: dict[str, int] = {}
        self._session = secrets.token_hex(16)
        self._scope_file = profile_root / "chat-scopes.json" if profile_root else None
        self._scopes: dict[str, str] = json.loads(self._scope_file.read_bytes()) if self._scope_file and self._scope_file.is_file() else {}
        retained = {chat: scope for chat, scope in self._scopes.items() if not scope.startswith("company:")}
        scope_file = self._scope_file
        if scope_file is not None and retained != self._scopes:
            with tempfile.NamedTemporaryFile(dir=scope_file.parent, delete=False) as temporary:
                temporary.write(json.dumps(retained).encode())
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary.name, scope_file)
            self._scopes = retained

    @staticmethod
    async def _load_tool_configs() -> list[Any]:
        from ragtime.core.database import _manager

        if not _manager.is_connected():
            return []
        from ragtime.indexer.repository import repository

        return await repository.list_tool_configs(enabled_only=True)

    @staticmethod
    async def _load_tool_groups() -> list[Any]:
        from ragtime.core.database import _manager

        if not _manager.is_connected():
            return []
        from ragtime.indexer.repository import repository

        return await repository.list_tool_groups()

    async def _enabled_configs(self) -> list[Any]:
        revision = self._tool_config_revision
        configs = await self._tool_configs_loader()
        enabled = [
            cfg for cfg in configs if cfg.id and getattr(cfg, "enabled", True) and getattr(cfg.tool_type, "value", cfg.tool_type) in DESKTOP_ALLOWED_TOOL_TYPES
        ]
        if self._configs_need_pruning and revision == self._tool_config_revision:
            available = {f"toolconfig:{cfg.id}" for cfg in enabled}
            writable = {f"toolconfig:{cfg.id}" for cfg in enabled if bool(cfg.allow_write)}
            for chat, selected in self._selected.items():
                self._selected[chat] = frozenset(item for item in selected if not item.startswith("toolconfig:") or item in available)
                self._write_selected[chat] = self._write_selected.get(chat, frozenset()).intersection(writable, self._selected[chat])
            self._configs_need_pruning = False
        return enabled

    def bump_tool_configs(self) -> None:
        self._tool_config_revision += 1
        self._revision += 1
        self._configs_need_pruning = True

    @contextlib.contextmanager
    def mutation_fence(self) -> Iterator[None]:
        self._mutating += 1
        self.bump_tool_configs()
        try:
            yield
        finally:
            self._mutating = max(0, self._mutating - 1)
            self.bump_tool_configs()

    def _scope(self, kind: str) -> str | None:
        identity = self.vault if kind == "pdm" else None
        if not identity:
            return None
        return kind + ":" + hashlib.sha256(json.dumps([self.owner, identity]).encode()).hexdigest()

    def can_open(self, conversation_id: str) -> bool:
        expected = self._scopes.get(conversation_id)
        if expected is None:
            return True
        return expected == self._scope("pdm")

    def locked_chats(self) -> list[str]:
        allowed = {self._scope("pdm")}
        return [chat for chat, scope in self._scopes.items() if scope not in allowed]

    async def verify_history(self, conversation_id: str) -> bool:
        if not self.can_open(conversation_id):
            return False
        if self._scopes.get(conversation_id, "").startswith("pdm:") and self.engineering:
            result = await self.engineering_read("pdm.status", {})
            return bool(result.get("ok")) and self.can_open(conversation_id)
        return True

    def remove_choice(self, item: str) -> None:
        for chat, choices in self._selected.items():
            if item in choices or item in self._write_selected.get(chat, ()):
                self._selected[chat] = choices - {item}
                self._write_selected[chat] = self._write_selected.get(chat, frozenset()) - {item}
                self._chat_revisions[chat] = self._chat_revisions.get(chat, 0) + 1

    def revoke_write_choice(self, item: str) -> None:
        for chat, choices in self._write_selected.items():
            if item in choices:
                self._write_selected[chat] = choices - {item}
                self._chat_revisions[chat] = self._chat_revisions.get(chat, 0) + 1

    @staticmethod
    def _hosted_id(server: dict, item: dict) -> str:
        kind = "tool" if item["kind"] == "tool_config" else "index"
        return f"hosted:{server['id']}:{kind}:{item['item_id']}"

    def _hosted_items(self, views: list[dict] | None = None) -> Iterator[tuple[dict, dict]]:
        server_views = views if views is not None else (self.paired_servers.list_views() if self.paired_servers else [])
        for server in server_views:
            for item in server["items"]:
                yield server, item

    def on_paired_server_changed(self, server_id: str) -> None:
        prefix = f"hosted:{server_id}:"
        for chat, selected in self._selected.items():
            if any(item.startswith(prefix) for item in selected):
                self._chat_revisions[chat] = self._chat_revisions.get(chat, 0) + 1

    def reconcile_server_choices(self, server_id: str, valid_ids: frozenset[str], writable_ids: frozenset[str]) -> None:
        prefix = f"hosted:{server_id}:"
        for chat in self._selected.keys() | self._write_selected.keys():
            selected = self._selected.get(chat, frozenset())
            writes = self._write_selected.get(chat, frozenset())
            retained = frozenset(item for item in selected if not item.startswith(prefix) or item in valid_ids)
            retained_writes = frozenset(item for item in writes if not item.startswith(prefix) or (item in writable_ids and item in retained))
            if retained != selected or retained_writes != writes:
                self._selected[chat] = retained
                self._write_selected[chat] = retained_writes
                self._chat_revisions[chat] = self._chat_revisions.get(chat, 0) + 1

    def revoke_server_writes(self, server_id: str) -> None:
        prefix = f"hosted:{server_id}:"
        for chat, writes in self._write_selected.items():
            retained = frozenset(item for item in writes if not item.startswith(prefix))
            if retained != writes:
                self._write_selected[chat] = retained
                self._chat_revisions[chat] = self._chat_revisions.get(chat, 0) + 1

    def remove_server_choices(self, server_id: str) -> None:
        self.reconcile_server_choices(server_id, frozenset(), frozenset())

    def _bind_scope(self, conversation_id: str, family: str) -> None:
        scope = self._scope(family)
        if scope is None or self._scopes.get(conversation_id, scope) != scope:
            raise ValueError("Use a separate chat for this account")
        updated = self._scopes | {conversation_id: scope}
        if self._scope_file:
            with tempfile.NamedTemporaryFile(dir=self._scope_file.parent, delete=False) as temporary:
                temporary.write(json.dumps(updated).encode())
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary.name, self._scope_file)
        self._scopes = updated

    def queue_stamp(self, conversation_id: str) -> str:
        self._sync_mcp_grants()
        snapshot = [
            self._session,
            self._revision,
            self._tool_config_revision,
            conversation_id,
            self._chat_revisions.get(conversation_id, 0),
            sorted(self._selected.get(conversation_id, ())),
            sorted(self._write_selected.get(conversation_id, ())),
            self.vault,
            self.document,
        ]
        return hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()

    def _sync_mcp_grants(self) -> None:
        snapshot = (id(self.mcp), self.mcp.revision) if self.mcp is not None else None
        if snapshot != self._mcp_snapshot:
            for chat, selected in self._selected.items():
                retained = frozenset(item for item in selected if not item.startswith("mcp:"))
                if retained != selected:
                    self._selected[chat] = retained
                    self._chat_revisions[chat] = self._chat_revisions.get(chat, 0) + 1
            self._mcp_snapshot = snapshot

    def can_dispatch(self, conversation_id: str, stamp: object) -> bool:
        return (
            not self._mutating
            and self.can_open(conversation_id)
            and isinstance(stamp, str)
            and secrets.compare_digest(stamp, self.queue_stamp(conversation_id))
        )

    def clear(self) -> None:
        self._revision += 1
        self._chat_revisions.clear()
        self._selected.clear()
        self._write_selected.clear()

    async def choices(self, configs: list[Any] | None = None, *, paired_views: list[dict] | None = None) -> dict[str, str]:
        self._sync_mcp_grants()
        options = {f"folder:{folder['id']}": f"Folder: {folder['label']}" for folder in await self.folders.list_folders()}
        options.update({f"toolconfig:{cfg.id}": cfg.name for cfg in (configs if configs is not None else await self._enabled_configs())})
        options.update({f"connection:{row['id']}": row["name"] for row in self.connections.list()})
        if self.git_sources is not None:
            options.update({f"git:{row['id']}": _git_label(row) for row in await self.git_sources.list_for_tools()})
        if self.document:
            options["cad:part"] = f"SolidWorks: {self.document}"
        if self.vault:
            options["pdm:vault"] = f"PDM: {self.vault[0]}"
        for server, item in self._hosted_items(paired_views):
            options[self._hosted_id(server, item)] = item["name"]
        if self.mcp:
            options.update(self.mcp.choices())
        return options

    def sources(self) -> dict[str, str]:
        if not self.mcp:
            return {}
        return {f"mcp:{server.id}:{tool.name}": server.name for server in self.mcp.list() for tool in server.tools}

    async def select(self, conversation_id: str, ids: list[str], *, write_ids: list[str] | None = None, mcp_revision: int | None = None) -> None:
        stamp = self.queue_stamp(conversation_id)
        includes_mcp = any(item.startswith("mcp:") for item in ids)
        snapshot = self._mcp_snapshot
        if includes_mcp and (snapshot is None or mcp_revision != snapshot[1]):
            raise McpRevisionChanged("MCP connections changed")
        options = await self.choices()
        configs = await self._enabled_configs() if write_ids else []
        self._sync_mcp_grants()
        if includes_mcp and (snapshot != self._mcp_snapshot or self._mcp_snapshot is None or mcp_revision != self._mcp_snapshot[1]):
            raise McpRevisionChanged("MCP connections changed")
        if not conversation_id or not set(ids).issubset(options) or not self.can_dispatch(conversation_id, stamp):
            raise ValueError("Unavailable desktop tool")
        normalized_write_ids = frozenset(write_ids or ())
        writable = {f"toolconfig:{cfg.id}" for cfg in configs if bool(cfg.allow_write)}
        writable.update(self._hosted_id(server, item) for server, item in self._hosted_items() if item.get("effective_allow_write"))
        if not normalized_write_ids.issubset(set(ids)) or not normalized_write_ids.issubset(writable):
            raise ValueError("Write access is not enabled for this tool")
        if "pdm:vault" in ids:
            self._bind_scope(conversation_id, "pdm")
        self._selected[conversation_id] = frozenset(ids)
        self._write_selected[conversation_id] = normalized_write_ids
        self._chat_revisions[conversation_id] = self._chat_revisions.get(conversation_id, 0) + 1

    def revoke_vault(self) -> None:
        self.clear()
        self.vault = None
        self.vault_user = None
        self.engineering.revoke_vault()

    def revoke_document(self) -> None:
        self.clear()
        self.document = None
        self.engineering.revoke_document()

    async def engineering_read(self, operation: str, arguments: dict) -> dict:
        revision = self._revision
        try:
            result = await self.engineering.execute(operation, arguments)
        except asyncio.CancelledError:
            if operation.startswith("pdm.") and revision == self._revision:
                self.revoke_vault()
            raise
        if revision != self._revision:
            return {"ok": False, "error": {"code": "selection_changed", "message": "The active selection changed."}}
        code = result.get("error", {}).get("code")
        if operation.startswith("pdm.") and self.vault:
            if result.get("ok") and operation == "pdm.status":
                views = result["result"]["vaults"]
                if not any((view["vault"], view["identity"]) == self.vault for view in views):
                    self.revoke_vault()
            elif code and code not in {"host_busy", "invalid_arguments", "result_too_large"}:
                self.revoke_vault()
        elif code in {"selection_changed", "selection_required", "host_unavailable", "protocol_error"}:
            self.revoke_document()
        return result

    async def for_chat(self, owner: str, conversation_id: str, expected: str | None = None) -> list[StructuredTool]:
        if owner != self.owner or not conversation_id:
            return []
        stamp = expected if expected is not None else self.queue_stamp(conversation_id)
        if not self.can_dispatch(conversation_id, stamp):
            return []
        selected = self._selected.get(conversation_id)
        if not selected:
            return []
        options = await self.choices()
        if not self.can_dispatch(conversation_id, stamp):
            return []
        result = [
            self._tool(conversation_id, item, options[item]) for item in sorted(selected) if item in options and not item.startswith(("toolconfig:", "hosted:"))
        ]
        skill_servers: dict[str, set[str]] = {}
        for server, item in self._hosted_items():
            choice = self._hosted_id(server, item)
            if choice not in selected or server["state"] != "online" or not item.get("available", True):
                continue
            writes = self._write_selected.get(conversation_id, frozenset())
            write_enabled = choice in writes and bool(item.get("effective_allow_write"))
            result.append(self._hosted_tool(conversation_id, stamp, server, item, write_enabled))
            for companion in item.get("companions", []) if item["kind"] == "tool_config" else []:
                result.append(self._hosted_tool(conversation_id, stamp, server, item, False, companion))
            if item.get("skills"):
                skill_servers.setdefault(server["id"], set()).add(item["item_id"])
        for server_id, tool_ids in skill_servers.items():

            async def read_skill(tool_id: str, skill_id: str, *, _server_id: str = server_id, _tool_ids: set[str] = tool_ids) -> str:
                choice = f"hosted:{_server_id}:tool:{tool_id}"
                if (
                    tool_id not in _tool_ids
                    or choice not in await self.choices()
                    or not self.can_dispatch(conversation_id, stamp)
                    or choice not in self._selected.get(conversation_id, ())
                ):
                    return "Access was revoked."
                try:
                    output = await self.paired_servers.read_skill(_server_id, tool_id=tool_id, skill_id=skill_id)
                    return json.dumps(output, ensure_ascii=False) if self.can_dispatch(conversation_id, stamp) else "Access was revoked."
                except Exception:
                    return "This read failed. Check access in Tools."

            schema = create_model("HostedSkillArguments", tool_id=(str, ...), skill_id=(str, ...))
            result.append(
                StructuredTool.from_function(
                    name=f"desktop_hosted_skill_{server_id[:8]}",
                    description="Read an on-demand skill for a selected hosted tool.",
                    coroutine=read_skill,
                    args_schema=schema,
                )
            )
        return result

    def _hosted_tool(self, chat: str, grant: str, server: dict, item: dict, write_enabled: bool, companion: dict | None = None) -> StructuredTool:
        choice = self._hosted_id(server, item)
        kind = companion["companion_kind"] if companion else item["kind"]
        slug = re.sub(r"[^a-zA-Z0-9_]", "_", item.get("slug") or item["name"])
        suffix = hashlib.sha256((choice + (":" + kind if companion else "")).encode()).hexdigest()[:8]
        name = f"desktop_hosted_{slug[:32]}_{suffix}"
        if companion:
            description = companion.get("description") or "Hosted companion tool."
            schema = companion.get("input_schema") or {}
        else:
            description = item.get("write_description" if write_enabled else "read_description") or item.get("description") or item["name"]
            schema = item.get("write_input_schema" if write_enabled else "read_input_schema") or {}
            if item.get("skills"):
                description += f" On-demand skills (call desktop_hosted_skill_{server['id'][:8]} with tool_id='{item['item_id']}'): " + ", ".join(
                    f"{skill['name']} (skill_id='{skill['skill_id']}')" for skill in item["skills"]
                )
        description = f"[Server: {server['host']}] " + description

        async def invoke(**kwargs: Any) -> str:
            try:
                try:
                    validator_for(schema)(schema, registry=_OFFLINE_SCHEMA_REGISTRY).validate(kwargs)
                except jsonschema.ValidationError as exc:
                    return f"Invalid arguments: {exc.validator} constraint failed."
                except referencing.exceptions.Unresolvable:
                    return "Invalid arguments: schema reference could not be resolved."
                if (
                    choice not in await self.choices()
                    or not self.can_dispatch(chat, grant)
                    or choice not in self._selected.get(chat, ())
                    or (write_enabled and choice not in self._write_selected.get(chat, ()))
                ):
                    return "Access was revoked."
                output = await self.paired_servers.call_item(
                    server["id"],
                    kind=kind,
                    item_id=item["item_id"],
                    arguments=kwargs,
                    allow_write=write_enabled,
                    call_id=uuid.uuid4().hex,
                    admitted=lambda: (
                        self.can_dispatch(chat, grant)
                        and choice in self._selected.get(chat, ())
                        and (not write_enabled or choice in self._write_selected.get(chat, ()))
                    ),
                )
                return output if write_enabled or self.can_dispatch(chat, grant) else "Access was revoked."
            except PairingError as exc:
                if exc.code == "access_revoked":
                    return "Access was revoked."
                if write_enabled:
                    return "The server tool call failed or could not be confirmed. Do not automatically retry write operations without checking state."
                return "This read failed. Check access in Tools."
            except Exception:
                if write_enabled:
                    return "The server tool call failed or could not be confirmed. Do not automatically retry write operations without checking state."
                return "This read failed. Check access in Tools."

        return StructuredTool(name=name, description=description, coroutine=invoke, args_schema=schema)

    async def selected_tool_configs_for_chat(self, owner: str, conversation_id: str, expected: str | None = None) -> tuple[list[str], frozenset[str]]:
        if owner != self.owner or not conversation_id:
            return [], frozenset()
        stamp = expected if expected is not None else self.queue_stamp(conversation_id)
        if not self.can_dispatch(conversation_id, stamp):
            return [], frozenset()
        configs = await self._enabled_configs()
        if not self.can_dispatch(conversation_id, stamp):
            return [], frozenset()
        selected = self._selected.get(conversation_id, frozenset())
        writes = self._write_selected.get(conversation_id, frozenset())
        ids = sorted(cfg.id for cfg in configs if f"toolconfig:{cfg.id}" in selected)
        writable = frozenset(cfg.id for cfg in configs if cfg.id in ids and f"toolconfig:{cfg.id}" in writes and bool(cfg.allow_write))
        return ids, writable

    async def catalog(self, conversation_id: str) -> dict[str, Any]:
        while True:
            self._sync_mcp_grants()
            snapshot = self._mcp_snapshot
            stamp = self.queue_stamp(conversation_id)
            configs = await self._enabled_configs()
            paired_views = self.paired_servers.list_views() if self.paired_servers else []
            options = await self.choices(configs, paired_views=paired_views)
            groups = await self._tool_groups_loader()
            folders = await self.folders.list_folders()
            git_rows = await self.git_sources.list_for_tools() if self.git_sources is not None else []
            sources = self.sources()
            self._sync_mcp_grants()
            if snapshot != self._mcp_snapshot or stamp != self.queue_stamp(conversation_id):
                continue
            break
        selected = self._selected.get(conversation_id, frozenset())
        writes = self._write_selected.get(conversation_id, frozenset())
        scope_raw = self._scopes.get(conversation_id, "")
        scope = "pdm" if scope_raw.startswith("pdm:") else None
        catalog: list[dict[str, Any]] = []

        def add(
            item: str,
            name: str,
            tool_type: str,
            group_id: str | None,
            group_name: str | None,
            description: str | None = None,
            allow_write: bool = False,
            *,
            available: bool = True,
            unavailable_code: str | None = None,
            disabled_reason: str | None = None,
            source_label: str | None = None,
            server_id: str | None = None,
        ) -> None:
            if item not in options:
                return
            catalog.append(
                {
                    "id": item,
                    "name": name,
                    "tool_type": tool_type,
                    "description": description,
                    "group_id": group_id,
                    "group_name": group_name,
                    "allow_write": allow_write,
                    "available": available,
                    "unavailable_code": unavailable_code,
                    "disabled_reason": disabled_reason,
                    "source_label": source_label,
                    "server_id": server_id,
                }
            )

        for cfg in configs:
            add(
                f"toolconfig:{cfg.id}",
                cfg.name,
                getattr(cfg.tool_type, "value", cfg.tool_type),
                cfg.group_id,
                cfg.group_name,
                cfg.description,
                bool(cfg.allow_write),
            )
        for folder in folders:
            add(f"folder:{folder['id']}", f"Folder: {folder['label']}", "local_folder", "desktop:folders", "Local Folders")
        for repo in git_rows:
            add(f"git:{repo['id']}", _git_label(repo), "git_index", "desktop:git", "Git Repositories")
        for row in self.connections.list():
            add(f"connection:{row['id']}", row["name"], row.get("kind", ""), "desktop:legacy-connections", "Legacy Connections")
        for item, kind in (("cad:part", "solidworks"), ("pdm:vault", "solidworks_pdm")):
            if item in options:
                add(item, options[item], kind, "desktop:local", "On This Computer")
        if self.mcp:
            for server in self.mcp.list():
                for tool in server.tools:
                    item = f"mcp:{server.id}:{tool.name}"
                    if item in options:
                        add(item, options[item], "mcp", f"mcp:{server.id}", f"MCP: {server.name}")
        hosted_groups: dict[str, dict[str, Any]] = {}
        for server in paired_views:
            for item in server["items"]:
                choice = self._hosted_id(server, item)
                gid = f"hosted-group:{server['id']}:{item.get('group_id') or 'ungrouped'}"
                gname = item.get("group_name") or "Ungrouped"
                available = server["state"] == "online" and bool(item.get("available", True))
                code = (
                    None
                    if available
                    else {"auth_expired": "auth_expired", "offline": "server_offline", "checking": "checking"}.get(
                        server["state"], item.get("unavailable_code") or "heartbeat_missing"
                    )
                )
                reason = {
                    "auth_expired": "Sign-in expired",
                    "server_offline": "Server offline",
                    "checking": "Checking server",
                    "heartbeat_failed": "Heartbeat failed",
                    "heartbeat_missing": "No recent heartbeat",
                }.get(code or "")
                add(
                    choice,
                    item["name"],
                    item.get("tool_type", item["kind"]),
                    gid,
                    gname,
                    item.get("description"),
                    bool(item.get("effective_allow_write")),
                    available=available,
                    unavailable_code=code,
                    disabled_reason=reason,
                    source_label=server["host"],
                    server_id=server["id"],
                )
                group = hosted_groups.setdefault(
                    gid,
                    {
                        "id": gid,
                        "name": gname,
                        "source_label": server["host"],
                        "server_id": server["id"],
                        "available_count": 0,
                        "total_count": 0,
                        "server_state": server["state"],
                    },
                )
                group["total_count"] += 1
                group["available_count"] += int(available)
        group_ids = {entry["group_id"] for entry in catalog}
        ordered_groups = [{"id": group.id, "name": group.name} for group in groups if group.id in group_ids]
        seen = {group["id"] for group in ordered_groups}
        synthetic_order = {"desktop:folders": 0, "desktop:git": 1, "desktop:local": 2, "desktop:legacy-connections": 4, "desktop:company": 5}
        for entry in sorted(catalog, key=lambda item: synthetic_order.get(item["group_id"], 2)):
            group_id = entry["group_id"]
            if group_id and group_id not in seen:
                ordered_groups.append(hosted_groups.get(group_id, {"id": group_id, "name": entry["group_name"]}))
                seen.add(group_id)
        writable_options = {entry["id"] for entry in catalog if entry["allow_write"]}
        return {
            "options": options,
            "selected": sorted(selected.intersection(options)),
            "write_ids": sorted(writes.intersection(selected, options, writable_options)),
            "sources": sources,
            "mcp_revision": snapshot[1] if snapshot else None,
            "scope": scope,
            "catalog": catalog,
            "groups": ordered_groups,
            "paired_servers": [{key: server[key] for key in ("id", "host", "origin", "state")} for server in paired_views],
        }

    def _tool(self, conversation_id: str, item: str, label: str) -> StructuredTool:
        family, identifier = item.split(":", 1)
        grant = self.queue_stamp(conversation_id)
        schema: type[BaseModel] = ReadArguments
        description = label
        if family == "folder":
            schema = FolderQuery
            description += ". Search local documents. Cite the relative path with relevant excerpts."
        elif family == "git":
            schema = GitQuery
            description += ". Search indexed repository files. Cite the relative path with relevant excerpts."
        elif family == "connection":
            row = next(row for row in self.connections.list() if row["id"] == identifier)
            description += ". " + _DESCRIPTIONS[row["kind"]]
        elif family in {"cad", "pdm"}:
            schema = EngineeringRead
            description += (
                ". Use documents.list, model.summary, model.preview, or model.export (arguments.format: step, stl, 3mf, glb)."
                if family == "cad"
                else ". Use pdm.search (query) or pdm.lookup and pdm.references (document_id and folder_id)."
            )
        elif family == "mcp":
            description += ". " + self.mcp.description(item)

        async def read(**kwargs: Any) -> str:
            try:
                if item not in await self.choices() or not self.can_dispatch(conversation_id, grant) or item not in self._selected.get(conversation_id, ()):
                    return "Access was revoked."
                arguments = kwargs.get("arguments", {})
                result: list[dict] | dict
                folder_revision = None
                git_revision = None
                if family == "folder":
                    folder_revision = self.folders.revision(identifier)
                    try:
                        await asyncio.to_thread(self.folders.grants.require_current, identifier)
                    except GrantIdentityError:
                        return "Select this folder again in Ragtime to keep using its index."
                    result = await self.folders.search(kwargs["query"], identifier, 5)
                elif family == "git":
                    if self.git_sources is None:
                        return "Unknown desktop tool."
                    git_revision = self.git_sources.revision(identifier)
                    result = await self.git_sources.search(kwargs["query"], identifier, 5, local=False)
                elif family == "connection":
                    result = await self.connections.read(identifier, arguments)
                elif family == "mcp":
                    result = await self.mcp.call(
                        item,
                        arguments,
                        admitted=lambda: self.can_dispatch(conversation_id, grant) and item in self._selected.get(conversation_id, ()),
                    )
                elif family in {"cad", "pdm"}:
                    operation = kwargs.get("operation", "")
                    allowed = (
                        {"documents.list", "model.summary", "model.preview", "model.export"}
                        if family == "cad"
                        else {"pdm.search", "pdm.lookup", "pdm.references"}
                    )
                    if operation not in allowed:
                        return "This operation is unavailable."
                    result = await self.engineering_read(operation, arguments)
                else:
                    return "Unknown desktop tool."
                if item not in await self.choices() or not self.can_dispatch(conversation_id, grant) or item not in self._selected.get(conversation_id, ()):
                    return "Access was revoked."
                if family == "folder" and self.folders.revision(identifier) != folder_revision:
                    return "This folder changed while Ragtime was reading it. Try again."
                if family == "git" and self.git_sources.revision(identifier) != git_revision:
                    return "This repository changed while Ragtime was reading it. Try again."
                return json.dumps(result, default=str, ensure_ascii=False)[:32_768]
            except Exception:
                return "This read failed. Check access in Tools."

        suffix = hashlib.sha256(item.encode()).hexdigest()[:16]
        return StructuredTool.from_function(name=f"desktop_{family}_{suffix}", description=description, coroutine=read, args_schema=schema)


router = APIRouter(prefix="/desktop/tools")


async def _session(request: Request, conversation_id: str) -> DesktopTools:
    from ragtime.indexer.repository import repository  # inline-import: keep

    tools: DesktopTools = request.app.state.desktop_tools
    if not tools.can_open(conversation_id):
        raise HTTPException(403, "This chat requires its original account")
    conversation = await repository.get_conversation(conversation_id)
    if not conversation or conversation.user_id != tools.owner or conversation.workspace_id or conversation.parent_conversation_id:
        raise HTTPException(404, "Unknown local chat")
    return tools


@router.get("/{conversation_id}")
async def chat_tools(request: Request, conversation_id: str) -> dict:
    tools = await _session(request, conversation_id)
    return await tools.catalog(conversation_id)


@router.put("/{conversation_id}")
async def select_chat_tools(request: Request, conversation_id: str, choice: ToolChoice) -> dict:
    tools = await _session(request, conversation_id)
    try:
        await tools.select(conversation_id, choice.ids, write_ids=choice.write_ids, mcp_revision=choice.mcp_revision)
    except McpRevisionChanged as exc:
        raise HTTPException(409, await chat_tools(request, conversation_id)) from exc
    except ValueError as exc:
        raise HTTPException(422, "Unavailable or invalid desktop tool selection.") from exc
    return await chat_tools(request, conversation_id)
