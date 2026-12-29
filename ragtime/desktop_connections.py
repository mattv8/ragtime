"""Desktop connections are explicit, read-only and usable only after a successful probe."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import tempfile
from contextlib import closing
from importlib import import_module
from pathlib import Path
from typing import Any

import certifi
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ragtime.core.encryption import decrypt_secret, encrypt_secret
from ragtime.core.sql_utils import validate_sql_query
from ragtime.desktop_connection_schema import IDENTIFIER, SQL_KINDS, Connection, read_connection_store, table_identifiers

_MAX_RESPONSE = 1024 * 1024


class TableRead(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fields: list[str] = Field(default_factory=list, max_length=16)
    match: str | None = None
    value: str | None = Field(default=None, max_length=256)
    limit: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def valid_projection(self) -> TableRead:
        if (self.match is None) != (self.value is None):
            raise ValueError("Supply a column and its matching value")
        if any(not IDENTIFIER.fullmatch(name) for name in [*self.fields, *([self.match] if self.match is not None else [])]):
            raise ValueError("Only column identifiers are accepted")
        return self


def select_query(kind: str, table: str, request: TableRead) -> tuple[str, tuple[str, ...]]:
    if kind not in SQL_KINDS:
        raise ValueError("Unsupported database type")

    def quote(name: str) -> str:
        if kind == "mysql":
            return f"`{name}`"
        return f"[{name}]" if kind == "mssql" else f'"{name}"'

    source = ".".join(quote(part) for part in table_identifiers(table))
    fields = ", ".join(quote(name) for name in request.fields) or "*"
    top = f"TOP {request.limit} " if kind == "mssql" else ""
    where = f" WHERE {quote(request.match)} = %s" if request.match else ""
    limit = "" if kind == "mssql" else f" LIMIT {request.limit}"
    query = f"SELECT {top}{fields} FROM {source}{where}{limit}"
    if not validate_sql_query(query, db_type=kind)[0]:
        raise ValueError("Unsupported table projection")
    return query, (() if request.value is None else (request.value,))


def _database(config: Connection) -> Any:
    if config.kind == "postgres":
        import psycopg

        return psycopg.connect(
            host=config.host,
            port=config.port,
            user=config.username,
            password=config.password.get_secret_value(),
            dbname=config.database,
            sslmode="verify-full",
            sslrootcert=certifi.where(),
            connect_timeout=8,
            options="-c default_transaction_read_only=on -c statement_timeout=12000",
        )
    if config.kind == "mysql":
        import pymysql

        return pymysql.connect(
            host=config.host,
            port=config.port,
            user=config.username,
            password=config.password.get_secret_value(),
            database=config.database,
            ssl_ca=certifi.where(),
            ssl_verify_cert=True,
            ssl_verify_identity=True,
            connect_timeout=8,
            read_timeout=12,
            write_timeout=12,
            local_infile=False,
        )
    if config.kind != "mssql":
        raise ValueError("Unknown database provider")
    pytds = import_module("pytds")

    return pytds.connect(
        server=config.host,
        port=config.port,
        user=config.username,
        password=config.password.get_secret_value(),
        database=config.database,
        cafile=certifi.where(),
        validate_host=True,
        enc_login_only=False,
        readonly=True,
        disable_connect_retry=True,
        login_timeout=8,
        timeout=12,
    )


def _table_read(config: Connection, read: TableRead) -> dict:
    query, parameters = select_query(config.kind, config.table, read)
    with closing(_database(config)) as connection, closing(connection.cursor()) as cursor:
        if config.kind == "postgres":
            cursor.execute(
                """SELECT current_setting('transaction_read_only') = 'on'
                   AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)
                   AND NOT has_table_privilege(current_user, %s, 'INSERT,UPDATE,DELETE,TRUNCATE,TRIGGER')
                   FROM pg_roles WHERE rolname = current_user""",
                (config.table,),
            )
            allowed = cursor.fetchone()
            if not allowed or allowed[0] is not True:
                raise ValueError("Use a restricted database account")
        elif config.kind == "mysql":
            cursor.execute("SHOW GRANTS FOR CURRENT_USER")
            rights = [str(row[0]).upper() for row in cursor.fetchall()]
            if not rights or any(
                not re.match(r"^GRANT (?:USAGE|SELECT)(?:, (?:SELECT|SHOW VIEW))* ON ", grant) or "WITH GRANT OPTION" in grant for grant in rights
            ):
                raise ValueError("Use a SELECT-only account")
            cursor.execute("START TRANSACTION READ ONLY")
        elif config.kind == "mssql":
            cursor.execute(
                """SELECT IS_SRVROLEMEMBER('sysadmin'), IS_MEMBER('db_owner'), IS_MEMBER('db_datawriter'),
                          HAS_PERMS_BY_NAME(%s, 'OBJECT', 'INSERT'), HAS_PERMS_BY_NAME(%s, 'OBJECT', 'UPDATE'),
                          HAS_PERMS_BY_NAME(%s, 'OBJECT', 'DELETE'), HAS_PERMS_BY_NAME(%s, 'OBJECT', 'ALTER')""",
                (config.table,) * 4,
            )
            flags = cursor.fetchone()
            if not flags or any(flag != 0 for flag in flags):
                raise ValueError("Use a SELECT-only account")
        cursor.execute(query, parameters)
        columns = [item[0] for item in cursor.description]
        rows = cursor.fetchmany(read.limit)
        return {"columns": columns, "rows": [[str(value)[:4096] if value is not None else None for value in row] for row in rows]}


async def execute_read(config: Connection, arguments: dict) -> dict:
    if config.kind in SQL_KINDS:
        read = TableRead.model_validate(arguments)
        result = await asyncio.wait_for(asyncio.to_thread(_table_read, config, read), 23)
    else:
        from ragtime.desktop_network_reads import http_read, ssh_read

        fields = config.model_dump() | {"password": config.password.get_secret_value()}
        if config.kind == "http":
            if arguments:
                raise ValueError("Only the configured resource can be read")
            result = await http_read(fields)
        else:
            result = await ssh_read(fields, arguments)
    if len(json.dumps(result, default=str).encode()) > _MAX_RESPONSE:
        raise ValueError("The result exceeds the desktop limit")
    return result


def _probe(config: Connection) -> dict:
    if config.kind in SQL_KINDS:
        return {"limit": 1}
    if config.kind == "ssh":
        return {"command": "hostname"}
    if config.kind == "odoo":
        return {"model": "res.users", "fields": ["id"], "query": "", "limit": 1}
    return {}


class Connections:
    def __init__(self, profile_root: Path) -> None:
        self.path = profile_root / "connections.json"
        self._items = read_connection_store(self.path) if self.path.exists() or self.path.is_symlink() else {}

    def _store(self, items: dict[str, str]) -> None:
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as temporary:
            temporary.write(json.dumps(items).encode())
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, self.path)
        self._items = items

    def _resolve(self, connection_id: str) -> Connection:
        record = self._items.get(connection_id)
        if not record or not record.startswith("enc::"):
            raise ValueError("Unknown connection")
        return Connection.model_validate_json(decrypt_secret(record))

    def list(self) -> list[dict]:
        return [self._view(item, self._resolve(item)) for item in self._items]

    @staticmethod
    def _view(connection_id: str, config: Connection) -> dict:
        return {"id": connection_id, "kind": config.kind, "name": config.name, "host": config.host, "table": config.table}

    async def save(self, config: Connection) -> dict:
        await execute_read(config, _probe(config))
        record = json.dumps(config.model_dump() | {"password": config.password.get_secret_value()})
        connection_id = secrets.token_hex(16)
        self._store(self._items | {connection_id: encrypt_secret(record)})
        return self._view(connection_id, config)

    async def read(self, connection_id: str, arguments: dict) -> dict:
        result = await execute_read(self._resolve(connection_id), arguments)
        if connection_id not in self._items:
            raise ValueError("Connection was revoked")
        return result

    def remove(self, connection_id: str) -> None:
        self._store({key: value for key, value in self._items.items() if key != connection_id})


router = APIRouter(prefix="/desktop/connections")


@router.get("")
async def connections(request: Request) -> list[dict]:
    return request.app.state.connections.list()


@router.post("/test")
async def probe(config: Connection) -> dict:
    try:
        await execute_read(config, _probe(config))
        return {"ok": True}
    except Exception:
        raise HTTPException(422, "Read check failed. Verify the host, account and permissions.") from None


@router.post("")
async def save(request: Request, config: Connection) -> dict:
    try:
        return await request.app.state.connections.save(config)
    except Exception:
        raise HTTPException(422, "This connection could not be verified or saved.") from None


@router.delete("/{connection_id}")
async def remove(request: Request, connection_id: str) -> None:
    request.app.state.connections.remove(connection_id)
    if tools := getattr(request.app.state, "desktop_tools", None):
        tools.remove_choice(f"connection:{connection_id}")


@router.post("/{connection_id}/read")
async def read(request: Request, connection_id: str, arguments: dict) -> dict:
    try:
        return await request.app.state.connections.read(connection_id, arguments)
    except Exception:
        raise HTTPException(422, "The selected connection could not complete this read.") from None
