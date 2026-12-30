"""Versioned data-only history transfer; never accepts tasks, permissions or credentials."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb

from ragtime.desktop_backup import publish_new_file
from ragtime.desktop_documents import DESKTOP_SUFFIXES
from ragtime.desktop_generations import _sync_directory
from ragtime.desktop_recovery import Publication, publication

_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_ATTACHMENT = 20 * 1024 * 1024
_ATTACHMENT = re.compile(r"[a-f0-9]{32}")
_PAYLOADS = frozenset(f"source{suffix}" for suffix in DESKTOP_SUFFIXES)
_CONVERSATION_COLUMNS = "id, title, model, messages, total_tokens, active_branch_id, created_at, updated_at"
_BRANCH_COLUMNS = "id, conversation_id, parent_branch_id, branch_point_index, branch_kind, preserved_messages, base_messages, created_at, updated_at"


def _canonical(data: object) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"), allow_nan=False).encode()


def _owner(db: Any) -> str:
    row = db.execute("SELECT id FROM users WHERE username='local:desktop-owner'").fetchone()
    if not row:
        raise ValueError("A local owner is required")
    return row["id"]


def _directory(profile: Path) -> Path:
    return profile / "data" / "_tmp" / "chat_attachments"


def _attachments(profile: Path, owner: str, conversations: set[str]) -> list[dict]:
    result = []
    for metadata in _directory(profile).glob("*/metadata.json"):
        folder = metadata.parent
        if folder.is_symlink() or metadata.is_symlink() or not _ATTACHMENT.fullmatch(folder.name):
            continue
        item = json.loads(metadata.read_bytes())
        if item.get("conversation_id") not in conversations or item.get("user_id") != owner or item.get("workspace_id") is not None:
            continue
        name = item["stored_name"]
        if name not in _PAYLOADS or (folder / name).is_symlink():
            raise ValueError("Unsupported attachment")
        data = (folder / name).read_bytes()
        if len(data) > _MAX_ATTACHMENT:
            raise ValueError("Oversized attachment")
        result.append(
            {
                "id": folder.name,
                "conversation_id": item["conversation_id"],
                "filename": Path(item["filename"]).name,
                "stored_name": name,
                "mime_type": item.get("mime_type", "text/plain"),
                "sha256": hashlib.sha256(data).hexdigest(),
                "content": base64.b64encode(data).decode(),
            }
        )
    return result


def export_history(url: str, profile: Path, archive: Path) -> None:
    with psycopg.Connection[DictRow].connect(url, row_factory=dict_row) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        owner = _owner(db)
        chats = db.execute(
            f"""SELECT {_CONVERSATION_COLUMNS} FROM conversations
                WHERE user_id=%s AND workspace_id IS NULL AND parent_conversation_id IS NULL ORDER BY id""",
            (owner,),
        ).fetchall()
        scopes = profile / "chat-scopes.json"
        if scopes.is_file():
            protected = json.loads(scopes.read_bytes())
            chats = [chat for chat in chats if chat["id"] not in protected]
        ids = {row["id"] for row in chats}
        branches = db.execute(f"SELECT {_BRANCH_COLUMNS} FROM conversation_branches WHERE conversation_id=ANY(%s) ORDER BY id", (list(ids),)).fetchall()
    body = {"version": 1, "chats": chats, "branches": branches, "attachments": _attachments(profile, owner, ids)}
    data = _canonical({"history": body, "sha256": hashlib.sha256(_canonical(body)).hexdigest()})
    if len(data) > _MAX_ARCHIVE_BYTES:
        raise ValueError("History exceeds the transfer size limit")
    output = tempfile.NamedTemporaryFile(dir=archive.parent, delete=False)
    try:
        with output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        publish_new_file(Path(output.name), archive)
        _sync_directory(archive.parent)
    finally:
        Path(output.name).unlink(missing_ok=True)


def _load(archive: Path) -> dict:
    if archive.is_symlink() or not archive.is_file() or archive.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("Expected a regular history archive")
    package = json.loads(archive.read_bytes())
    body = package["history"]
    if body.keys() != {"version", "chats", "branches", "attachments"} or body["version"] != 1:
        raise ValueError("Unsupported history version")
    if hashlib.sha256(_canonical(body)).hexdigest() != package["sha256"]:
        raise ValueError("History integrity check failed")
    return body


def _check_row(row: dict, columns: str) -> None:
    if set(row) != set(columns.split(", ")) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", row["id"]):
        raise ValueError("Unsupported history record")
    for key in ("created_at", "updated_at"):
        datetime.fromisoformat(row[key])
    for column in ("messages", "preserved_messages", "base_messages"):
        if row.get(column) is None:
            continue
        if not isinstance(row[column], list):
            raise ValueError("Invalid messages")
        for message in row[column]:
            if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "compaction"} or not isinstance(message.get("content"), str):
                raise ValueError("Unsupported message type")


def _restore_attachment(item: dict, directory: Path, owner: str) -> None:
    from ragtime.indexer.chat_attachments import CHAT_ATTACHMENT_TTL  # inline-import: keep

    if set(item) != {"id", "conversation_id", "filename", "stored_name", "mime_type", "sha256", "content"}:
        raise ValueError("Unexpected attachment fields")
    if not _ATTACHMENT.fullmatch(item["id"]) or item["stored_name"] not in _PAYLOADS:
        raise ValueError("Invalid attachment name")
    data = base64.b64decode(item["content"], validate=True)
    if len(data) > _MAX_ATTACHMENT or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Attachment checksum failed")
    directory.mkdir(mode=0o700)
    (directory / item["stored_name"]).write_bytes(data)
    metadata = {
        "attachment_id": item["id"],
        "conversation_id": item["conversation_id"],
        "user_id": owner,
        "workspace_id": None,
        "filename": item["filename"],
        "stored_name": item["stored_name"],
        "mime_type": item["mime_type"],
        "size_bytes": len(data),
        "source": "chat_upload",
        "expires_at": (datetime.now(UTC) + CHAT_ATTACHMENT_TTL).isoformat(),
    }
    (directory / "metadata.json").write_bytes(_canonical(metadata))


def import_history(url: str, profile: Path, archive: Path) -> int:
    with publication(profile, url) as batch, history_import(url, batch, archive) as (_, count):
        return count


@contextmanager
def history_import(url: str, batch: Publication, archive: Path, *, require_empty: bool = False) -> Iterator[tuple[psycopg.Connection[DictRow], int]]:
    """Publish files and all restored rows in one rollback scope, including commit failure."""
    body = _load(archive)
    imported: set[str] = set()
    with psycopg.Connection[DictRow].connect(url, row_factory=dict_row) as db:
        if require_empty:
            db.execute("LOCK TABLE conversations, app_settings, tool_configs, tool_groups IN SHARE ROW EXCLUSIVE MODE")
            if db.execute("SELECT 1 FROM conversations WHERE messages <> '[]'::jsonb OR active_task_id IS NOT NULL LIMIT 1").fetchone():
                raise ValueError("Restore into a new profile only")
            if db.execute("SELECT 1 FROM tool_configs LIMIT 1").fetchone() or db.execute("SELECT 1 FROM tool_groups LIMIT 1").fetchone():
                raise ValueError("Restore into a new profile only")
            if db.execute(
                """SELECT 1 FROM app_settings WHERE default_chat_model IS NOT NULL
                   OR openai_compatible_api_key <> '' OR openai_api_key <> '' OR anthropic_api_key <> ''"""
            ).fetchone():
                raise ValueError("Restore into a new profile only")
        owner = _owner(db)
        branch_ids = {row["id"]: row["conversation_id"] for row in body["branches"]}
        for row in body["chats"]:
            _check_row(row, _CONVERSATION_COLUMNS)
            if row["active_branch_id"] is not None and branch_ids.get(row["active_branch_id"]) != row["id"]:
                raise ValueError("Invalid active branch")
            existing = db.execute("SELECT user_id, messages, title FROM conversations WHERE id = %s", (row["id"],)).fetchone()
            if existing:
                if existing != {"user_id": owner, "messages": row["messages"], "title": row["title"]}:
                    raise ValueError("Conflicting history record")
                continue
            db.execute(
                """INSERT INTO conversations (id,title,model,messages,total_tokens,active_branch_id,created_at,updated_at,user_id,subagents_enabled)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,false)""",
                (
                    row["id"],
                    row["title"],
                    row["model"],
                    Jsonb(row["messages"]),
                    row["total_tokens"],
                    row["active_branch_id"],
                    row["created_at"],
                    row["updated_at"],
                    owner,
                ),
            )
            imported.add(row["id"])
        for branch in body["branches"]:
            _check_row(branch, _BRANCH_COLUMNS)
            if branch["conversation_id"] not in imported:
                continue
            if branch["parent_branch_id"] is not None and branch_ids.get(branch["parent_branch_id"]) != branch["conversation_id"]:
                raise ValueError("Invalid branch lineage")
            db.execute(
                """INSERT INTO conversation_branches (id,conversation_id,parent_branch_id,branch_point_index,branch_kind,
                        preserved_messages,base_messages,created_at,updated_at,created_by_user_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    branch["id"],
                    branch["conversation_id"],
                    branch["parent_branch_id"],
                    branch["branch_point_index"],
                    branch["branch_kind"],
                    Jsonb(branch["preserved_messages"]),
                    Jsonb(branch["base_messages"]) if branch["base_messages"] is not None else None,
                    branch["created_at"],
                    branch["updated_at"],
                    owner,
                ),
            )
        for file in body["attachments"]:
            if file["conversation_id"] not in imported:
                continue
            if not _ATTACHMENT.fullmatch(file["id"]):
                raise ValueError("Invalid attachment id")
            staging = batch.work / file["id"]
            _restore_attachment(file, staging, owner)
            batch.add(staging, file["id"], Path.rename)
        yield db, len(imported)
        batch.publish(db)
