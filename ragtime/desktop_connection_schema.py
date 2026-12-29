"""Read-only connection validation, usable before selecting application settings."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,62}")
SQL_KINDS = frozenset({"postgres", "mysql", "mssql"})
_INVALID = "Cannot verify saved connections"


def table_identifiers(table: str) -> list[str]:
    parts = table.split(".")
    if len(parts) not in (1, 2) or not all(IDENTIFIER.fullmatch(part) for part in parts):
        raise ValueError("Set a table name, optionally qualified by schema")
    return parts


class Connection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    name: str = Field(min_length=1, max_length=48, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9 _.-]*$")
    kind: Literal["postgres", "mysql", "mssql", "http", "ssh", "odoo"]
    host: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9.-]*$", max_length=253)
    port: int = Field(ge=1, le=65535)
    username: str = Field(default="", max_length=128)
    password: SecretStr = SecretStr("")
    database: str = Field(default="", max_length=128)
    table: str = Field(default="", max_length=127)
    host_key: str = Field(default="", max_length=128)
    path: str = Field(default="", max_length=1024)
    odoo_user_id: int | None = Field(default=None, gt=1)

    @model_validator(mode="after")
    def valid_connection(self) -> Connection:
        if self.kind in SQL_KINDS:
            table_identifiers(self.table)
            if not self.username or not self.database or not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.database):
                raise ValueError("Set a database and a read-only user")
        if self.kind in {"odoo", "ssh"} and (not self.username or not self.host_key):
            raise ValueError("SSH connections require an identity and verified host key")
        if self.kind == "odoo" and (not self.database or not self.odoo_user_id):
            raise ValueError("Odoo needs a database and a restricted user")
        if self.password.get_secret_value().startswith("enc::"):
            raise ValueError("Enter an unencrypted credential")
        return self


def _unique_records(pairs: list[tuple[str, object]]) -> dict[str, str]:
    records: dict[str, str] = {}
    for identifier, value in pairs:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", identifier) or identifier in records or not isinstance(value, str) or not value.startswith("enc::"):
            raise ValueError(_INVALID)
        records[identifier] = value
    return records


def read_connection_store(path: Path) -> dict[str, str]:
    """An empty JSON mapping means the last saved connection was removed."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(_INVALID)
    try:
        records = json.loads(path.read_bytes(), object_pairs_hook=_unique_records)
    except (OSError, ValueError, RecursionError):
        raise ValueError(_INVALID) from None
    if not isinstance(records, dict):
        raise ValueError(_INVALID)
    return records


def validate_connection_store(path: Path, key: str | None) -> None:
    """Verify every envelope and its typed plaintext with the destination key only."""
    if not key or len(key) < 32:
        raise ValueError(_INVALID)
    cipher = Fernet(base64.urlsafe_b64encode(hashlib.sha256(key.encode()).digest()))
    try:
        for record in read_connection_store(path).values():
            Connection.model_validate_json(cipher.decrypt(record[5:].encode("ascii")))
    except (InvalidToken, ValueError):
        raise ValueError(_INVALID) from None
