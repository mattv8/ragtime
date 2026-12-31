"""Private logical backups and data-only imports across desktop releases."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal, LiteralString, cast
from urllib.parse import parse_qs, unquote, urlsplit

import psycopg
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, HTTPException, Request
from psycopg import sql
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ragtime.core.profiles import desktop_database_url, desktop_launch
from ragtime.desktop_backup import export_backup, import_backup
from ragtime.desktop_connection_schema import Connection, read_connection_store
from ragtime.desktop_history import _canonical, export_history, history_import, import_history
from ragtime.desktop_recovery import Publication, TransferRecoveryError, publication

_LEGACY_SETTINGS = (
    "llm_provider",
    "llm_model",
    "llm_ollama_protocol",
    "llm_ollama_host",
    "llm_ollama_port",
    "llm_ollama_base_url",
    "openai_compatible_base_url",
    "openai_compatible_api_key",
    "default_chat_model",
    "allowed_chat_models",
    "default_theme_pack",
)
_SETTINGS = (*_LEGACY_SETTINGS, "openai_api_key", "anthropic_api_key", "openai_compatible_model_limits")
_LOCAL_DEFAULTS = {"llama_cpp": 8080, "lmstudio": 1234, "omlx": 8000}
_PORTABLE_SETTINGS = (
    *_SETTINGS,
    *(f"llm_{name}_{part}" for name in _LOCAL_DEFAULTS for part in ("protocol", "host", "port", "base_url")),
)
_OLD_PROVIDERS = frozenset(("openai", "anthropic", "ollama", "openai_compatible"))
_OAUTH_STATE = frozenset({"oauth_session_id", "oauth_access_token", "oauth_refresh_token"})
_HTTP_SECRET_ROWS = ("request_headers", "token_request_headers", "token_request_fields", "request_body_fields")
_GROUP_COLUMNS = ("id", "name", "description", "sort_order", "created_at", "updated_at")
_TOOL_COLUMNS = (
    "id",
    "name",
    "tool_type",
    "enabled",
    "description",
    "connection_config",
    "max_results",
    "timeout_max_seconds",
    "allow_write",
    "group_id",
    "sort_order",
    "created_at",
    "updated_at",
)
_SKILL_COLUMNS = ("id", "tool_config_id", "name", "description", "content", "mode", "enabled", "sort_order", "created_at", "updated_at")


def _validate_provider(provider: dict[str, Any], *, extended: bool = False) -> None:
    from ragtime.core.model_providers import LLM_PROVIDER_NAMES  # inline-import: keep
    from ragtime.desktop_models import canonical_openai_root  # inline-import: keep
    from ragtime.desktop_providers import ProviderRequest  # inline-import: keep
    from ragtime.indexer.models import AppSettings  # inline-import: keep

    settings = AppSettings.model_validate(provider, strict=True)
    model = settings.llm_model
    if not model.strip() or model != model.strip() or not model.isprintable():
        raise ValueError("Invalid saved model")
    if settings.default_theme_pack not in ("default", "modern", "serif", "vscode"):
        raise ValueError("Invalid desktop theme")
    scoped = f"{settings.llm_provider}::{model}"
    if extended:
        allowed = settings.allowed_chat_models
        if len(allowed) != len(set(allowed)):
            raise ValueError("Invalid saved selection")
        for identifier in allowed:
            name, separator, model_id = identifier.partition("::")
            if not separator or name not in LLM_PROVIDER_NAMES or not model_id or model_id != model_id.strip() or not model_id.isprintable():
                raise ValueError("Invalid saved selection")
        if (settings.default_chat_model, allowed) != (None, []) and (settings.default_chat_model != scoped or scoped not in allowed):
            raise ValueError("Invalid saved selection")
    elif (settings.default_chat_model, settings.allowed_chat_models) not in ((None, []), (scoped, [scoped])):
        raise ValueError("Invalid saved selection")

    local = ProviderRequest(provider="ollama", base_url=settings.llm_ollama_base_url)
    url = urlsplit(local.base_url)
    if (url.scheme, url.hostname, url.port or 80) != (settings.llm_ollama_protocol, settings.llm_ollama_host, settings.llm_ollama_port):
        raise ValueError("Inconsistent local endpoint")
    compatible = provider["openai_compatible_base_url"]
    if settings.llm_provider not in (LLM_PROVIDER_NAMES if extended else _OLD_PROVIDERS):
        raise ValueError("Unsupported desktop provider")
    if extended and settings.llm_provider == "openai_compatible" and len(settings.allowed_chat_models) > 1 and canonical_openai_root(compatible):
        raise ValueError("Invalid saved selection")
    if (compatible or settings.llm_provider == "openai_compatible") and not canonical_openai_root(compatible):
        try:
            ProviderRequest(provider="openai_compatible", base_url=compatible)
        except HTTPException:
            raise ValueError("Invalid compatible endpoint") from None
    if extended:
        for name, default_port in _LOCAL_DEFAULTS.items():
            prefix = f"llm_{name}_"
            values = tuple(provider[prefix + part] for part in ("protocol", "host", "port", "base_url"))
            placeholder = ("http", "host.docker.internal", default_port, f"http://host.docker.internal:{default_port}")
            if settings.llm_provider != name and values == placeholder:
                continue
            endpoint = ProviderRequest(provider=name, base_url=values[3])
            parsed = urlsplit(endpoint.base_url)
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            if (parsed.scheme, parsed.hostname, port) != values[:3]:
                raise ValueError("Inconsistent local endpoint")
    for identifier, limit in settings.openai_compatible_model_limits.items():
        if (
            not identifier.strip()
            or not identifier.isprintable()
            or limit.context_limit is None
            or not 1024 <= limit.context_limit <= 10000000
            or (limit.max_output_tokens or 0) > limit.context_limit
        ):
            raise ValueError("Invalid model limits")


def _recover_openai(db: psycopg.Connection[DictRow]) -> None:
    from ragtime.desktop_models import canonical_openai_root  # inline-import: keep

    row = db.execute(
        """SELECT llm_model, openai_compatible_base_url FROM app_settings
           WHERE id='default' AND llm_provider='openai_compatible' AND openai_compatible_api_key <> '' FOR UPDATE"""
    ).fetchone()
    if not row or not canonical_openai_root(row["openai_compatible_base_url"]):
        return
    model = row["llm_model"]
    scoped = f"openai::{model}"
    db.execute(
        """UPDATE app_settings SET llm_provider='openai', openai_api_key=openai_compatible_api_key,
           openai_compatible_api_key='', openai_compatible_base_url='', openai_compatible_provider_name='',
           openai_compatible_catalog_provider='', default_chat_model=%s, allowed_chat_models=%s WHERE id='default'""",
        (scoped, [scoped]),
    )
    db.execute("UPDATE conversations SET model=%s WHERE model=%s", (scoped, f"openai_compatible::{model}"))
    db.execute("UPDATE users SET default_chat_model=%s WHERE default_chat_model=%s", (scoped, f"openai_compatible::{model}"))


def recover_openai_profile(url: str) -> None:
    with psycopg.Connection[DictRow].connect(url, row_factory=dict_row) as db:
        _recover_openai(db)


def _fernet(key: str) -> Fernet:
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(key.encode()).digest()))


def wrap(key: str, secret: str) -> str:
    return "enc::" + _fernet(key).encrypt(secret.encode()).decode("ascii") if secret else ""


def unwrap(key: str, field: str) -> str:
    if not field:
        return ""
    if not field.startswith("enc::"):
        raise ValueError("Backup contains an unprotected credential")
    return _fernet(key).decrypt(field[5:].encode("ascii")).decode()


def rewrap_encrypted_tree(node: Any, source_key: str, dest_key: str) -> Any:
    if isinstance(node, dict):
        return {key: rewrap_encrypted_tree(value, source_key, dest_key) for key, value in node.items()}
    if isinstance(node, list):
        return [rewrap_encrypted_tree(value, source_key, dest_key) for value in node]
    if isinstance(node, str) and node.startswith("enc::"):
        try:
            return wrap(dest_key, unwrap(source_key, node))
        except (InvalidToken, ValueError, TypeError) as exc:
            raise ValueError("Invalid encrypted credential") from exc
    return node


def _validate_tool_credentials(tool_type: str, config: dict[str, Any]) -> None:
    from ragtime.core.encryption import CONNECTION_CONFIG_PASSWORD_FIELDS  # inline-import: keep

    def check(value: Any) -> None:
        if value is not None and not isinstance(value, str):
            raise ValueError("Invalid tool credential type")
        if value and not value.startswith("enc::"):
            raise ValueError("Backup contains an unprotected credential")

    for field in CONNECTION_CONFIG_PASSWORD_FIELDS:
        if field in config:
            check(config[field])
    if tool_type == "http_api":
        for field in _HTTP_SECRET_ROWS:
            rows = config.get(field, [])
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError("Invalid tool credential type")
            for row in rows:
                check(row.get("value"))


def verify_tool_configs_decryptable(db: psycopg.Connection[DictRow], key: str) -> None:
    rows = db.execute("SELECT id, tool_type, connection_config FROM tool_configs WHERE tool_type::text <> 'filesystem_indexer'").fetchall()
    try:
        for row in rows:
            _validate_tool_credentials(row["tool_type"], row["connection_config"])
            rewrap_encrypted_tree(row["connection_config"], key, key)
    except (InvalidToken, ValueError, TypeError):
        raise ValueError("Cannot verify saved tool credentials") from None


def _strip_oauth_state(tool: dict[str, Any]) -> None:
    if tool["tool_type"] == "http_api":
        tool["connection_config"] = {key: value for key, value in tool["connection_config"].items() if key not in _OAUTH_STATE}
        if tool["connection_config"].get("auth_mode") != "oauth2":
            tool["connection_config"].pop("oauth_flow", None)


def _load_tools(path: Path, source_key: str, dest_key: str) -> dict[str, Any] | None:
    if path.is_symlink():
        raise ValueError("Invalid tools archive")
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError("Invalid tools archive")
    body = json.loads(path.read_bytes())
    if not isinstance(body, dict) or set(body) != {"version", "groups", "tools", "skills"} or type(body["version"]) is not int or body["version"] != 1:
        raise ValueError("Invalid tools archive")
    for name, columns in (("groups", _GROUP_COLUMNS), ("tools", _TOOL_COLUMNS), ("skills", _SKILL_COLUMNS)):
        rows = body[name]
        if not isinstance(rows, list):
            raise ValueError("Invalid tools archive")
        identifiers = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != set(columns) or not isinstance(row["id"], str) or not row["id"] or row["id"] in identifiers:
                raise ValueError("Invalid tools archive")
            identifiers.add(row["id"])
    return _validate_tools(body, source_key, dest_key)


def _validate_tools(body: dict[str, Any], source_key: str, dest_key: str) -> dict[str, Any]:
    # These load settings and the database client, which must not happen before a profile is selected.
    from ragtime.core.tool_access import DESKTOP_ALLOWED_TOOL_TYPES, validate_desktop_tool_config  # inline-import: keep
    from ragtime.indexer.models import CreateToolGroupRequest, ToolConfig  # inline-import: keep
    from ragtime.skills.models import CreateInstructionSkill  # inline-import: keep
    from ragtime.skills.repository import validate_instruction_skills  # inline-import: keep

    for group in body["groups"]:
        CreateToolGroupRequest.model_validate({key: group[key] for key in ("name", "description", "sort_order")}, strict=True)
        if not group["name"].strip():
            raise ValueError("Invalid tool group")
    group_ids = {row["id"] for row in body["groups"]}
    tool_ids = {row["id"] for row in body["tools"]}
    for tool in body["tools"]:
        config = tool["connection_config"]
        group_id = tool["group_id"]
        if not isinstance(tool["tool_type"], str) or tool["tool_type"] not in DESKTOP_ALLOWED_TOOL_TYPES or not isinstance(config, dict):
            raise ValueError("Invalid tool configuration")
        if group_id is not None and (not isinstance(group_id, str) or group_id not in group_ids):
            raise ValueError("Invalid tool configuration")
        _strip_oauth_state(tool)
        config = tool["connection_config"]
        validate_desktop_tool_config(tool["tool_type"], config)
        _validate_tool_credentials(tool["tool_type"], config)
        tool["connection_config"] = rewrap_encrypted_tree(config, source_key, dest_key)
        for field in ("max_results", "timeout_max_seconds", "sort_order"):
            if type(tool[field]) is not int:
                raise ValueError("Invalid tool configuration")
        for field in ("enabled", "allow_write"):
            if type(tool[field]) is not bool:
                raise ValueError("Invalid tool configuration")
        ToolConfig.model_validate(tool)
    skills_by_tool: dict[str, list[CreateInstructionSkill]] = {tool_id: [] for tool_id in tool_ids}
    for skill in body["skills"]:
        if not isinstance(skill["tool_config_id"], str) or skill["tool_config_id"] not in tool_ids or skill["mode"] not in ("always", "on_demand"):
            raise ValueError("Invalid tool skill")
        skills_by_tool[skill["tool_config_id"]].append(
            CreateInstructionSkill.model_validate({key: skill[key] for key in ("name", "description", "content", "mode", "enabled", "sort_order")}, strict=True)
        )
    for skills in skills_by_tool.values():
        validate_instruction_skills(skills, "tool")
    return body


def _insert_tools(db: psycopg.Connection[DictRow], body: dict[str, Any]) -> None:
    for name, table, columns in (
        ("groups", "tool_groups", _GROUP_COLUMNS),
        ("tools", "tool_configs", _TOOL_COLUMNS),
        ("skills", "instruction_skills", _SKILL_COLUMNS),
    ):
        query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(table),
            sql.SQL(", ").join(map(sql.Identifier, columns)),
            sql.SQL(", ").join(sql.Placeholder() for _ in columns),
        )
        for row in body[name]:
            values = [Jsonb(row[column]) if column == "connection_config" else row[column] for column in columns]
            db.execute(query, values)
            if name == "tools":
                db.execute(
                    "INSERT INTO tool_access_policies (id, tool_config_id, default_chat_access, default_workspace_access, default_mcp_access, updated_at) VALUES (%s, %s, 'read_write', 'deny', 'deny', CURRENT_TIMESTAMP)",
                    (str(uuid.uuid4()), row["id"]),
                )


def _publish_connections(staged: Path, destination: Path) -> None:
    # Both paths belong to the same private profile. Never overwrite an existing store.
    os.link(staged, destination)


class BackupService:
    def __init__(self, profile: Path, payload: Path, key: str) -> None:
        if len(key) < 32:
            raise ValueError("The desktop profile key is unavailable")
        self.profile = profile
        self.payload = payload
        self.key = key

    async def _dump(self, url: str, destination: Path) -> None:
        parsed = urlsplit(url)
        root = parse_qs(parsed.query)["sslrootcert"][0]
        env = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if name in os.environ}
        env.update(
            PGHOST="127.0.0.1",
            PGPORT=str(parsed.port),
            PGDATABASE="ragtime",
            PGUSER="ragtime_app",
            PGPASSWORD=unquote(parsed.password or ""),
            PGSSLMODE="verify-full",
            PGSSLROOTCERT=root,
        )
        program = self.payload / "pg" / "bin" / ("pg_dump.exe" if os.name == "nt" else "pg_dump")
        process = await asyncio.create_subprocess_exec(
            str(program),
            "-Fc",
            "--no-owner",
            "--no-privileges",
            "--no-password",
            "--table=public.app_settings",
            "--exclude-table-data=public.app_settings",
            "--table=public.users",
            "--table=public.tool_groups",
            "--table=public.tool_configs",
            "--exclude-table-data=public.tool_configs",
            "--table=public.instruction_skills",
            "--file",
            str(destination),
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            status = await asyncio.wait_for(process.wait(), 600)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if status or not destination.is_file() or not destination.stat().st_size:
            raise ValueError("Could not create the logical backup")

    def _write_portable_data(self, url: str, data: Path) -> None:
        export_history(url, self.profile, data / "history.json")
        with psycopg.Connection[DictRow].connect(url, row_factory=dict_row) as db:
            settings = db.execute(cast(LiteralString, f"SELECT {', '.join(_PORTABLE_SETTINGS)} FROM app_settings WHERE id='default'")).fetchone()
            if not settings:
                raise ValueError("No local provider settings")
            (data / "provider.json").write_text(json.dumps(settings), encoding="utf-8")
            cursor = db.execute(f"SELECT {', '.join(_GROUP_COLUMNS)} FROM tool_groups")
            groups = list(cursor.fetchall()) if hasattr(cursor, "fetchall") else []
            tool_columns = ", ".join("tool_type::text AS tool_type" if column == "tool_type" else column for column in _TOOL_COLUMNS)
            cursor = db.execute(f"SELECT {tool_columns} FROM tool_configs WHERE tool_type::text <> 'filesystem_indexer'")
            tools = list(cursor.fetchall()) if hasattr(cursor, "fetchall") else []
            cursor = db.execute(
                f"SELECT {', '.join(_SKILL_COLUMNS)} FROM instruction_skills WHERE tool_config_id IS NOT NULL "
                "AND tool_config_id IN (SELECT id FROM tool_configs WHERE tool_type::text <> 'filesystem_indexer')"
            )
            skills = list(cursor.fetchall()) if hasattr(cursor, "fetchall") else []
            if groups or tools:
                body = _validate_tools({"version": 1, "groups": groups, "tools": tools, "skills": skills}, self.key, self.key)
                (data / "tools.json").write_bytes(_canonical(body))
        connections = self.profile / "connections.json"
        if connections.is_file() and not connections.is_symlink():
            (data / "connections.json").write_bytes(connections.read_bytes())

    async def export(self, url: str, destination: Path, password: str) -> None:
        with publication(self.profile, url, encryption_key=self.key) as batch:
            source = batch.work
            data = source / "data"
            data.mkdir(mode=0o700)
            await self._dump(url, source / "database.dump")
            await asyncio.to_thread(self._write_portable_data, url, data)
            await asyncio.to_thread(export_backup, source, destination, password, self.key)

    def _restore_portable_data(self, url: str, data: Path, key: str, batch: Publication) -> int:
        # Never execute SQL supplied by an archive. Restore known data using
        # bound parameters, with a new local owner and newly wrapped secrets.
        tools = _load_tools(data / "tools.json", key, self.key)
        provider = json.loads((data / "provider.json").read_bytes())
        if not isinstance(provider, dict):
            raise ValueError("Invalid provider settings")
        extended = set(provider) == set(_PORTABLE_SETTINGS)
        if set(provider) == set(_LEGACY_SETTINGS):
            provider.update(openai_api_key="", anthropic_api_key="", openai_compatible_model_limits={})
        elif not extended and set(provider) != set(_SETTINGS):
            raise ValueError("Unsupported settings version")
        _validate_provider(provider, extended=extended)
        from ragtime.desktop_models import canonical_openai_root  # inline-import: keep

        legacy_alias = provider["llm_provider"] == "openai_compatible" and canonical_openai_root(provider["openai_compatible_base_url"])
        requires_reverification = extended and not legacy_alias
        if requires_reverification:
            provider["default_chat_model"] = None
            provider["allowed_chat_models"] = []
        for field in ("openai_compatible_api_key", "openai_api_key", "anthropic_api_key"):
            provider[field] = wrap(self.key, unwrap(key, provider[field]))
        provider["openai_compatible_model_limits"] = Jsonb(provider["openai_compatible_model_limits"])
        connections = data / "connections.json"
        saved = self.profile / "connections.json"
        if saved.exists():
            raise ValueError("Restore into a new profile only")
        records: dict[str, str] = {}
        if connections.exists():
            for identifier, blob in read_connection_store(connections).items():
                raw = unwrap(key, blob)
                Connection.model_validate_json(raw)
                records[identifier] = wrap(self.key, raw)
        staged = data / "rewrapped.json"
        if records:
            with staged.open("x", encoding="utf-8") as stream:
                staged.chmod(0o600)
                json.dump(records, stream)
                stream.flush()
                os.fsync(stream.fileno())
        with history_import(url, batch, data / "history.json", require_empty=True) as (db, count):
            fields = _PORTABLE_SETTINGS if extended else _SETTINGS
            assignments = sql.SQL(", ").join(sql.SQL("{}=%s").format(sql.Identifier(field)) for field in fields)
            result = db.execute(sql.SQL("UPDATE app_settings SET {} WHERE id='default'").format(assignments), [provider[field] for field in fields])
            if result.rowcount != 1:
                raise ValueError("No local provider settings")
            if not requires_reverification:
                _recover_openai(db)
            if tools is not None:
                _insert_tools(db, tools)
                verify_tool_configs_decryptable(db, self.key)
            if records:
                batch.add(staged, "connections.json", _publish_connections)
        return count

    def _restore(self, url: str, archive: Path, password: str) -> int:
        with publication(self.profile, url, encryption_key=self.key) as batch:
            destination = batch.work / "restore"
            key = import_backup(archive, destination, password)
            return self._restore_portable_data(url, destination / "data", key, batch)

    async def restore(self, url: str, archive: Path, password: str) -> int:
        return await asyncio.to_thread(self._restore, url, archive, password)


class Transfer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["backup", "restore", "export", "import"]
    path: Path
    password: SecretStr = Field(default=SecretStr(""))


router = APIRouter(prefix="/desktop/data")


async def _run_transfer(request: Request, service: BackupService, job: Transfer) -> dict:
    url = desktop_database_url()
    try:
        count = None
        if job.operation == "backup":
            await service.export(url, job.path, job.password.get_secret_value())
        elif job.operation == "restore":
            count = await service.restore(url, job.path, job.password.get_secret_value())
            request.app.state.restart_required = True
        elif job.operation == "export":
            await asyncio.to_thread(export_history, url, service.profile, job.path)
        else:
            count = await asyncio.to_thread(import_history, url, service.profile, job.path)
        return {"ok": True, "imported": count}
    except TransferRecoveryError:
        request.app.state.restart_required = True
        raise HTTPException(503, "Restart Ragtime to finish recovering this transfer.") from None
    except Exception:
        raise HTTPException(422, "Transfer failed. Check the file, free space, password and destination profile.") from None


@router.post("/transfer")
async def transfer(request: Request, job: Transfer) -> dict:
    from ragtime.indexer.background_tasks import background_task_service  # inline-import: keep

    launch = desktop_launch()
    if not launch or not job.path.is_absolute():
        raise HTTPException(422, "Select a separate backup location")
    try:
        destination = job.path.resolve()
        roots = (*request.app.state.protected_roots, launch.profile_root, launch.payload_root)
        if job.path.is_symlink() or any(destination.is_relative_to(root.resolve()) for root in roots):
            raise ValueError
        if destination.exists() and (not destination.is_file() or destination.stat().st_nlink != 1):
            raise ValueError
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(422, "Select a separate backup location") from None
    if (
        request.app.state.transfer_lock.locked()
        or request.app.state.active_writers > 1
        or request.app.state.folders.scanning
        or background_task_service._running_tasks
        or background_task_service._detached_completion_handlers
    ):
        raise HTTPException(409, "Wait for the current operation to finish")
    async with request.app.state.transfer_lock:
        service = BackupService(launch.profile_root, launch.payload_root, launch.encryption_key)
        # Cancelling a request cannot stop an already-running filesystem worker.
        # Hold the exclusive writer gate through SQL completion and publication.
        task = asyncio.create_task(_run_transfer(request, service, job.model_copy(update={"path": destination})))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not task.cancelled():
                raise cancelled from task.exception()
            raise
