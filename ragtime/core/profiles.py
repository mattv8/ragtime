"""Product identity selected by the executable, before loading application settings."""

import json
import re
import sys
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import BinaryIO

PROFILE_VERSION = 1
MAX_LAUNCH_BYTES = 16_384
_SECRET = re.compile(r"[A-Za-z0-9_-]{32,128}")


class ProductProfile(str, Enum):
    SERVER = "server"
    DESKTOP = "desktop"


@dataclass(frozen=True)
class LaunchContext:
    version: int
    profile_root: Path
    payload_root: Path
    launch_token: str = field(repr=False)
    encryption_key: str = field(repr=False)
    database_secret: str = field(repr=False)
    tls_cert: Path
    tls_key: Path


_launch: LaunchContext | None = None
_database_url: str | None = None


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate desktop launch field")
        result[key] = value
    return result


def _absolute_path(value: object) -> Path:
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError("Invalid desktop launch path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Desktop launch paths must be absolute")
    return path


def _launch_secret(value: object) -> str:
    if not isinstance(value, str) or not _SECRET.fullmatch(value):
        raise ValueError("Invalid desktop launch secret")
    return value


def read_launch_context(stream: BinaryIO) -> LaunchContext:
    line = stream.readline(MAX_LAUNCH_BYTES + 1)
    if not line.endswith(b"\n") or len(line) > MAX_LAUNCH_BYTES:
        raise ValueError("Invalid desktop launch frame")
    data = json.loads(line, object_pairs_hook=_unique_fields)
    if not isinstance(data, dict) or data.keys() != {entry.name for entry in fields(LaunchContext)}:
        raise ValueError("Invalid desktop launch fields")
    if type(data["version"]) is not int or data["version"] != PROFILE_VERSION:
        raise ValueError("Unsupported desktop launch version")

    profile_root = _absolute_path(data["profile_root"])
    payload_root = _absolute_path(data["payload_root"])
    tls_cert = _absolute_path(data["tls_cert"])
    tls_key = _absolute_path(data["tls_key"])
    if tls_cert == tls_key or not all(path.is_relative_to(profile_root) and path != profile_root for path in (tls_cert, tls_key)):
        raise ValueError("Desktop TLS files must be inside the private profile")

    launch_token = _launch_secret(data["launch_token"])
    encryption_key = _launch_secret(data["encryption_key"])
    database_secret = _launch_secret(data["database_secret"])
    if len({launch_token, encryption_key, database_secret}) != 3:
        raise ValueError("Desktop launch secrets must be independent")

    return LaunchContext(PROFILE_VERSION, profile_root, payload_root, launch_token, encryption_key, database_secret, tls_cert, tls_key)


def select_desktop_profile(context: LaunchContext) -> None:
    global _launch
    if _launch is not None or "ragtime.config.settings" in sys.modules:
        raise RuntimeError("Desktop profile must be selected before application imports")
    _launch = context


def product_profile() -> ProductProfile:
    return ProductProfile.DESKTOP if _launch is not None else ProductProfile.SERVER


def desktop_launch() -> LaunchContext | None:
    return _launch


def set_desktop_database_url(url: str) -> None:
    global _database_url
    if _launch is None or _database_url is not None or "ragtime.config.settings" in sys.modules:
        raise RuntimeError("Desktop storage must be selected before application imports")
    _database_url = url


def desktop_database_url() -> str:
    if _database_url is None:
        raise RuntimeError("Desktop storage has not been initialized")
    return _database_url
