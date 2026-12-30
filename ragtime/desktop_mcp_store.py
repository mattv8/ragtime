"""Encrypted per-profile MCP connection records."""

import json
import os
import stat
from pathlib import Path

from ragtime.core.encryption import decrypt_secret, encrypt_secret, is_encrypted
from ragtime.desktop_generations import _publish

_MAX_BYTES = 4 * 1024 * 1024


class McpStore:
    def __init__(self, profile_root: Path):
        self.path = profile_root / "mcp-connections.json"

    def _check_path(self) -> None:
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            return
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_size > _MAX_BYTES
            or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise ValueError("Invalid MCP connection store")

    def load(self) -> dict[str, dict]:
        self._check_path()
        try:
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return {}
        try:
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
                    raise ValueError("Invalid MCP connection store")
                raw = stream.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES:
                raise ValueError("Invalid MCP connection store")
            envelope = json.loads(raw)
            encrypted = envelope["records"]
            if not isinstance(encrypted, str) or not is_encrypted(encrypted):
                raise ValueError("Invalid MCP connection store")
            plaintext = decrypt_secret(encrypted)
            records = json.loads(plaintext)
            if not isinstance(records, dict) or any(not isinstance(k, str) or not isinstance(v, dict) for k, v in records.items()):
                raise ValueError("Invalid MCP connection store")
            return records
        except (KeyError, TypeError, ValueError, UnicodeError) as exc:
            raise ValueError("Invalid MCP connection store") from exc

    def save(self, items: dict[str, dict]) -> None:
        if not isinstance(items, dict) or any(not isinstance(k, str) or not isinstance(v, dict) for k, v in items.items()):
            raise ValueError("Invalid MCP connection records")
        self._check_path()
        plaintext = json.dumps(items, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        if len(plaintext.encode()) > _MAX_BYTES // 2:
            raise ValueError("MCP connection store is too large")
        _publish(self.path, {"records": encrypt_secret(plaintext)}, max_bytes=_MAX_BYTES)
