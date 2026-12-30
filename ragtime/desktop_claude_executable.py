"""Desktop-only Claude Code executable selection, stored per profile.

The user approves one absolute path to a regular executable file. Approval only
inspects the file; it never spawns it. Resolution re-inspects the file and refuses
it when its identity or metadata changed since approval. Callers run the returned
path with argv only (no shell).
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragtime.core.claude_code import (
    CLAUDE_CODE_EXECUTABLE_CHANGED_MESSAGE,
    ClaudeCodeExecutableLookup,
    ClaudeCodeHostProfile,
    host_profile_config_dir,
    set_claude_code_host_profile,
)
from ragtime.core.claude_code_auth import forget_supported_cli

SETTINGS_FILE_NAME = "claude_code_executable.json"
CLAUDE_CONFIG_DIR_NAME = "claude-code-config"
_SETTINGS_VERSION = 1
_MAX_SETTINGS_BYTES = 16 * 1024
_MAX_PATH_CHARACTERS = 4096
_FINGERPRINT_FIELDS = ("device", "inode", "size", "mtime_ns", "ctime_ns")
_SETUP_REQUIRED_MESSAGE = "Choose the Claude Code executable in Settings before using Claude Code."
_INVALID_MESSAGE = "The chosen Claude Code executable is missing or invalid. Choose it again in Settings."
_CHANGED_MESSAGE = CLAUDE_CODE_EXECUTABLE_CHANGED_MESSAGE
_CORRUPT_MESSAGE = "The saved Claude Code executable setting is unreadable. Choose it again in Settings."


@dataclass(frozen=True)
class ClaudeExecutableSelection:
    """The approved absolute path. It holds no secrets."""

    path: str


def _validated_stat(raw_path: object) -> tuple[str, os.stat_result]:
    """Return the approved path and its stat when it is a usable regular executable."""
    if not isinstance(raw_path, str) or not raw_path or len(raw_path) > _MAX_PATH_CHARACTERS or "\x00" in raw_path:
        raise ValueError("Choose an absolute path to the Claude Code executable.")
    if not os.path.isabs(raw_path):
        raise ValueError("Choose an absolute path to the Claude Code executable.")
    try:
        file_stat = os.stat(raw_path)
    except OSError as exc:
        raise ValueError("The Claude Code executable was not found.") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError("The Claude Code executable must be a regular file.")
    if not os.access(raw_path, os.X_OK):
        raise ValueError("The Claude Code executable is not marked executable.")
    return raw_path, file_stat


def _fingerprint(file_stat: os.stat_result) -> dict[str, int]:
    return {
        "device": file_stat.st_dev,
        "inode": file_stat.st_ino,
        "size": file_stat.st_size,
        "mtime_ns": file_stat.st_mtime_ns,
        "ctime_ns": file_stat.st_ctime_ns,
    }


def _identity(file_stat: os.stat_result) -> tuple[int, ...]:
    fingerprint = _fingerprint(file_stat)
    return tuple(fingerprint[field] for field in _FINGERPRINT_FIELDS)


def _restrict_to_owner(path: str) -> None:
    """Owner-only mode on POSIX. Windows files inherit the profile directory's ACL instead."""
    if os.name != "nt":
        os.chmod(path, 0o600)


def _write_settings(profile_root: Path, payload: dict[str, Any]) -> None:
    """Atomically replace the profile setting, restricted to the owner where the platform supports it."""
    profile_root.mkdir(parents=True, exist_ok=True)
    target = profile_root / SETTINGS_FILE_NAME
    encoded = json.dumps(payload, sort_keys=True).encode()
    fd, temp_name = tempfile.mkstemp(dir=profile_root, prefix=".claude-executable-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _restrict_to_owner(temp_name)
        os.replace(temp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


def approve(profile_root: Path, path: str) -> ClaudeExecutableSelection:
    """Record the user's approved executable for this profile. Never spawns it."""
    approved_path, file_stat = _validated_stat(path)
    _write_settings(
        Path(profile_root),
        {"version": _SETTINGS_VERSION, "path": approved_path, **_fingerprint(file_stat)},
    )
    # Re-approval may follow an in-place change at the same path; re-verify the CLI before next use.
    forget_supported_cli()
    return ClaudeExecutableSelection(path=approved_path)


def _read_settings(profile_root: Path) -> dict[str, Any] | None:
    """Return the saved setting, None when nothing is saved, or raise ValueError if corrupt."""
    target = Path(profile_root) / SETTINGS_FILE_NAME
    try:
        with open(target, "rb") as stream:
            raw = stream.read(_MAX_SETTINGS_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError("unreadable") from exc
    if len(raw) > _MAX_SETTINGS_BYTES:
        raise ValueError("too large")
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError("invalid json") from exc
    if not isinstance(payload, dict) or payload.get("version") != _SETTINGS_VERSION:
        raise ValueError("unsupported")
    if not all(isinstance(payload.get(field), int) and not isinstance(payload.get(field), bool) for field in _FINGERPRINT_FIELDS):
        raise ValueError("invalid fingerprint")
    if not isinstance(payload.get("path"), str):
        raise ValueError("invalid path")
    return payload


def resolve(profile_root: Path) -> ClaudeCodeExecutableLookup:
    """Return the approved executable, or a setup-required, changed, or invalid reason."""
    try:
        saved = _read_settings(profile_root)
    except ValueError:
        return ClaudeCodeExecutableLookup(command=None, error=_CORRUPT_MESSAGE)
    if saved is None:
        return ClaudeCodeExecutableLookup(command=None, error=_SETUP_REQUIRED_MESSAGE)
    try:
        approved_path, file_stat = _validated_stat(saved["path"])
    except ValueError:
        return ClaudeCodeExecutableLookup(command=None, error=_INVALID_MESSAGE)
    if _fingerprint(file_stat) != {field: saved[field] for field in _FINGERPRINT_FIELDS}:
        return ClaudeCodeExecutableLookup(command=None, error=_CHANGED_MESSAGE)
    return ClaudeCodeExecutableLookup(command=approved_path, identity=_identity(file_stat))


def profile_claude_config_dir(profile_root: Path) -> Path:
    """The Claude config directory that belongs to one profile root."""
    return Path(profile_root) / CLAUDE_CONFIG_DIR_NAME


def _expected_config_key(profile_root: Path) -> str:
    """Expected config path anchored to the resolved profile root; its last component is not followed."""
    return os.path.normcase(os.path.join(os.path.realpath(os.fspath(profile_root)), CLAUDE_CONFIG_DIR_NAME))


def is_profile_claude_config_dir(candidate: object, profile_root: Path) -> bool:
    """True only when ``candidate`` resolves to this profile's Claude config directory.

    ``profile_root`` must be the trusted launch profile root, never a value read from
    settings. Symlinks and ``..`` are resolved before comparison. This is a path-identity
    check only; it does not show that the Claude CLI honors the directory.
    """
    if not isinstance(candidate, (str, os.PathLike)):
        return False
    text = os.fspath(candidate)
    if not text or "\x00" in text or not os.path.isabs(text):
        return False
    return os.path.normcase(os.path.realpath(text)) == _expected_config_key(profile_root)


def active_profile_binding_matches(profile_root: Path) -> bool:
    """True when the registered core binding's config directory is this launch's profile directory.

    Returns False on web and when no binding is registered. It does not establish
    vendor-native credential isolation, which is unverified.
    """
    return is_profile_claude_config_dir(host_profile_config_dir(), profile_root)


def register_desktop_resolution(profile_root: Path) -> None:
    """Bind every core Claude Code status, login, refresh, and chat call to this profile.

    The CLI runs with the profile's own config directory and a sanitized environment,
    and never reads the host home or OS credential store through Ragtime.
    """
    root = Path(profile_root)
    config_dir = profile_claude_config_dir(root)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    set_claude_code_host_profile(ClaudeCodeHostProfile(resolve_executable=lambda: resolve(root), config_dir=config_dir))
