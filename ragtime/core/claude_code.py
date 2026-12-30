"""Claude Code CLI status and adapter scaffolding."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import errno
import functools
import json
import math
import os
import re
import shutil
import signal
import stat
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

CLAUDE_CODE_OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
CLAUDE_CODE_COMMAND = "claude"
CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE = "Claude Code login has expired. Reconnect Claude Code in Settings."
CLAUDE_CODE_AUTH_SESSION_TTL_SECONDS = 10 * 60
_AUTH_URL_RE = re.compile(r"https://claude\.com/cai/oauth/authorize\?\S+")
_CLAUDE_STATUS_PROCESS_TIMEOUT_SECONDS = 5.0
_CLAUDE_AUTH_STATUS_PROCESS_TIMEOUT_SECONDS = 10.0
# The CLI can wait two seconds for an in-flight refresh after SIGTERM.
_PROCESS_TERMINATE_GRACE_SECONDS = 5.0
_MINIMUM_CLAUDE_CODE_VERSION = (2, 1, 290)
_TIMEOUT_EXCEPTIONS = (TimeoutError, asyncio.TimeoutError)
_TIMEOUT_OR_CANCEL_EXCEPTIONS = (TimeoutError, asyncio.TimeoutError, asyncio.CancelledError)
_CLAUDE_CODE_SUBSCRIPTION_ENV_EXCLUDED = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_PROFILE",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    }
)
_CLAUDE_CODE_SUBSCRIPTION_ENV_EXCLUDED_PREFIXES = (
    "ANTHROPIC_BEDROCK_",
    "ANTHROPIC_FEDERATION_",
    "ANTHROPIC_FOUNDRY_",
    "ANTHROPIC_VERTEX_",
    "CLAUDE_CODE_BEDROCK_",
    "CLAUDE_CODE_FOUNDRY_",
    "CLAUDE_CODE_VERTEX_",
)
_CLAUDE_CODE_SUBSCRIPTION_ENV_REMOVED = frozenset(
    {
        "CLAUDE_CODE_DEBUG_LOGS_DIR",
        "CLAUDE_CODE_ENABLE_TELEMETRY",
        "CLAUDE_CODE_SIMPLE",
        "DEBUG",
        "OTEL_LOG_USER_PROMPTS",
    }
)
_CLAUDE_CODE_SUBSCRIPTION_ENV_FORCED = {
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "DISABLE_TELEMETRY": "1",
}

# Anthropic REST endpoint and headers for OAuth (Claude Code subscription) calls.
# This is the same public /v1/models endpoint used for API-key auth, but the
# Claude Code subscription token authenticates with a Bearer header plus the
# documented OAuth beta header instead of x-api-key.
ANTHROPIC_API_BASE = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20"
CLAUDE_CODE_CONFIG_DIR_ENV = "CLAUDE_CONFIG_DIR"
CLAUDE_CODE_SECURE_STORAGE_DIR_ENV = "CLAUDE_SECURESTORAGE_CONFIG_DIR"
_CLAUDE_CREDENTIALS_FILE_NAME = ".credentials.json"
_MAX_CREDENTIALS_BYTES = 64 * 1024
_EPOCH_MILLISECONDS_THRESHOLD = 10**12
_ACCESS_TOKEN_EXPIRY_SKEW_SECONDS = 60
_KEYCHAIN_SERVICE = "Claude Code-credentials"
_STATUS_IN_FLIGHT: tuple[asyncio.AbstractEventLoop, asyncio.Task["ClaudeCodeStatus"]] | None = None


CLAUDE_CODE_EXECUTABLE_CHANGED_MESSAGE = "The chosen Claude Code executable changed since it was approved. Choose it again in Settings."


@dataclass(frozen=True)
class ClaudeCodeExecutableLookup:
    """The Claude CLI executable a caller may run, or the reason none is available.

    ``identity`` is set only for host-approved executables; web lookups leave it None.
    """

    command: str | None
    error: str | None = None
    identity: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ClaudeCodeHostProfile:
    """Host (Desktop) binding: which executable to run and which config dir owns the login.

    While a profile is registered, every CLI spawn uses a sanitized environment, ambient
    OAuth/API credentials are ignored, and the host home and OS credential stores are not read.
    """

    resolve_executable: Callable[[], ClaudeCodeExecutableLookup]
    config_dir: Path | None = None


_host_profile: ClaudeCodeHostProfile | None = None


def set_claude_code_host_profile(profile: ClaudeCodeHostProfile | None) -> None:
    """Install or clear the host binding. Web leaves this unset."""
    global _host_profile
    _host_profile = profile


def set_claude_code_executable_resolver(resolver: Callable[[], ClaudeCodeExecutableLookup] | None) -> None:
    """Executable-only host binding, kept for callers that have no profile config dir."""
    set_claude_code_host_profile(None if resolver is None else ClaudeCodeHostProfile(resolve_executable=resolver))


def host_profile_config_dir() -> Path | None:
    """The config directory bound to the registered host profile, or None on web or when unbound."""
    if _host_profile is None:
        return None
    return _host_profile.config_dir


def resolve_claude_code_command(configured: str | None = None) -> ClaudeCodeExecutableLookup:
    """Return the executable every status, login, refresh, and chat call must use.

    With a registered host profile, that profile alone decides (no PATH fallback).
    Otherwise the configured command is used, or the CLI is looked up on PATH.
    """
    if _host_profile is not None:
        return _host_profile.resolve_executable()
    if configured:
        return ClaudeCodeExecutableLookup(command=configured)
    return ClaudeCodeExecutableLookup(command=shutil.which(CLAUDE_CODE_COMMAND))


def revalidate_claude_code_command(prior: ClaudeCodeExecutableLookup) -> ClaudeCodeExecutableLookup:
    """Re-check the executable immediately before a spawn that follows an await.

    Host lookups must still match the identity captured earlier; a replaced file or a
    re-approval of a different file fails closed. Web lookups carry no identity and pass through.
    """
    if prior.identity is None:
        return prior
    current = resolve_claude_code_command()
    if current.command is None:
        return current
    if current.command != prior.command or current.identity != prior.identity:
        return ClaudeCodeExecutableLookup(command=None, error=CLAUDE_CODE_EXECUTABLE_CHANGED_MESSAGE)
    return current


def _environment_oauth_token() -> str:
    """The ambient CLAUDE_CODE_OAUTH_TOKEN. Desktop ignores it; its sign-in state is profile-owned."""
    if _host_profile is not None:
        return ""
    return os.getenv(CLAUDE_CODE_OAUTH_TOKEN_ENV, "").strip()


def _spawn_environment_override() -> dict[str, str] | None:
    """Desktop login gets the sanitized environment; web keeps inheriting the process environment."""
    return build_claude_code_subscription_env() if _host_profile is not None else None


@dataclass(frozen=True)
class ClaudeCodeStatus:
    """Readiness details for the installed Claude Code CLI."""

    installed: bool
    command: str | None
    version: str | None
    has_oauth_token: bool
    has_cli_auth: bool
    auth_method: str | None
    subscription_type: str | None
    available: bool
    error: str | None = None


@dataclass
class ClaudeCodeLoginSession:
    """A running Claude Code login process waiting for an OAuth code."""

    process: asyncio.subprocess.Process
    authorization_url: str
    state: str | None
    expires_at: float


@dataclass(frozen=True)
class ClaudeCodeLoginStart:
    """Non-sensitive details needed by the frontend to complete login."""

    authorization_url: str
    state: str | None
    expires_in: int


@dataclass(frozen=True)
class _ClaudeCommandResult:
    returncode: int | None
    output: str
    timed_out: bool = False
    error: str | None = None


async def _terminate_process(process: asyncio.subprocess.Process, *, process_group: bool = False) -> None:
    """Terminate a CLI process and reap it so status probes cannot leak children."""
    if process.returncode is not None:
        return

    pid = getattr(process, "pid", None)
    if process_group and os.name != "nt" and isinstance(pid, int) and pid > 0:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGTERM)
    else:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()

    try:
        await asyncio.wait_for(process.wait(), timeout=_PROCESS_TERMINATE_GRACE_SECONDS)
        return
    except _TIMEOUT_EXCEPTIONS:
        pass

    if process_group and os.name != "nt" and isinstance(pid, int) and pid > 0:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
    else:
        with contextlib.suppress(ProcessLookupError):
            process.kill()

    with contextlib.suppress(*_TIMEOUT_EXCEPTIONS):
        await asyncio.wait_for(process.wait(), timeout=_PROCESS_TERMINATE_GRACE_SECONDS)


_DESKTOP_ENV_ALLOWLIST = frozenset(
    {
        "LANG",
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "NODE_EXTRA_CA_CERTS",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
    }
)


def _desktop_subscription_env(source: Mapping[str, str], config_dir: Path | None) -> dict[str, str]:
    """Allowlisted environment for a host-owned CLI: no ambient credentials, proxies, or home."""
    environment = {key: value for key, value in source.items() if key in _DESKTOP_ENV_ALLOWLIST or key.startswith("LC_")}
    environment.update(_CLAUDE_CODE_SUBSCRIPTION_ENV_FORCED)
    if config_dir is not None:
        environment[CLAUDE_CODE_CONFIG_DIR_ENV] = str(config_dir)
        environment[CLAUDE_CODE_SECURE_STORAGE_DIR_ENV] = str(config_dir)
    return environment


def build_claude_code_subscription_env(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a Claude subscription CLI environment without competing auth routes."""
    if _host_profile is not None:
        return _desktop_subscription_env(dict(os.environ if source is None else source), _host_profile.config_dir)
    environment = dict(os.environ if source is None else source)
    for key in tuple(environment):
        if (
            key in _CLAUDE_CODE_SUBSCRIPTION_ENV_EXCLUDED
            or key in _CLAUDE_CODE_SUBSCRIPTION_ENV_REMOVED
            or key.startswith(_CLAUDE_CODE_SUBSCRIPTION_ENV_EXCLUDED_PREFIXES)
        ):
            environment.pop(key)
    environment.update(_CLAUDE_CODE_SUBSCRIPTION_ENV_FORCED)
    for key in (CLAUDE_CODE_CONFIG_DIR_ENV, CLAUDE_CODE_SECURE_STORAGE_DIR_ENV):
        if environment.get(key):
            environment[key] = os.path.abspath(environment[key])
    return environment


def _is_supported_claude_code_version(version: str | None) -> bool:
    if not version:
        return False
    match = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", version)
    if not match:
        return False
    return tuple(int(part) for part in match.groups()) >= _MINIMUM_CLAUDE_CODE_VERSION


async def _run_claude_command(command: str, *args: str, timeout: float) -> _ClaudeCommandResult:
    """Run a short Claude CLI probe with hard timeout and guaranteed cleanup."""
    process: asyncio.subprocess.Process | None = None
    subprocess_kwargs: dict[str, Any] = {}
    use_process_group = os.name != "nt"
    if os.name != "nt":
        subprocess_kwargs["start_new_session"] = True

    try:
        process = await asyncio.create_subprocess_exec(
            command,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=build_claude_code_subscription_env(),
            **subprocess_kwargs,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except _TIMEOUT_EXCEPTIONS:
            await _terminate_process(process, process_group=use_process_group)
            return _ClaudeCommandResult(returncode=process.returncode, output="", timed_out=True)
        output = (stdout or stderr).decode(errors="replace").strip()
        return _ClaudeCommandResult(returncode=process.returncode, output=output)
    except asyncio.CancelledError:
        if process is not None:
            await _terminate_process(process, process_group=use_process_group)
        raise
    except OSError as exc:
        return _ClaudeCommandResult(returncode=None, output="", error=str(exc))


async def get_claude_code_status() -> ClaudeCodeStatus:
    """Return non-sensitive Claude Code CLI/token status.

    Concurrent callers share only the in-flight live probe. There is no TTL
    auth cache, so completed status checks never mask later auth changes.
    """
    global _STATUS_IN_FLIGHT

    loop = asyncio.get_running_loop()
    current = _STATUS_IN_FLIGHT
    if current is not None:
        task_loop, task = current
        if task_loop is loop and not task.done():
            return await asyncio.shield(task)

    task = loop.create_task(_probe_claude_code_status())
    _STATUS_IN_FLIGHT = (loop, task)

    def _clear_in_flight(done_task: asyncio.Task[ClaudeCodeStatus]) -> None:
        global _STATUS_IN_FLIGHT
        if _STATUS_IN_FLIGHT == (loop, done_task):
            _STATUS_IN_FLIGHT = None
        if not done_task.cancelled():
            with contextlib.suppress(Exception):
                done_task.exception()

    task.add_done_callback(_clear_in_flight)
    try:
        return await asyncio.shield(task)
    finally:
        if _STATUS_IN_FLIGHT == (loop, task) and task.done():
            _STATUS_IN_FLIGHT = None


async def _probe_claude_code_status() -> ClaudeCodeStatus:
    """Return non-sensitive Claude Code CLI/token status."""
    lookup = resolve_claude_code_command()
    command = lookup.command
    has_oauth_token = bool(_environment_oauth_token())

    if not command:
        return ClaudeCodeStatus(
            installed=False,
            command=None,
            version=None,
            has_oauth_token=has_oauth_token,
            has_cli_auth=False,
            auth_method=None,
            subscription_type=None,
            available=False,
            error=lookup.error or "Claude Code CLI is not installed or not on PATH.",
        )

    version: str | None = None
    error: str | None = None
    version_result = await _run_claude_command(command, "--version", timeout=_CLAUDE_STATUS_PROCESS_TIMEOUT_SECONDS)
    if version_result.timed_out:
        error = "claude --version timed out."
    elif version_result.error:
        error = version_result.error
    else:
        output = version_result.output
        version = output.splitlines()[0] if output else None
        if version_result.returncode not in (0, None):
            error = output or f"claude --version exited with status {version_result.returncode}."
        elif not _is_supported_claude_code_version(version):
            error = "Claude Code CLI 2.1.290 or later is required for chat. Upgrade Claude Code and try again."

    has_cli_auth = False
    auth_method: str | None = None
    subscription_type: str | None = None
    auth_error: str | None = None
    if not error:
        checked = revalidate_claude_code_command(lookup)
        if checked.command is None:
            return ClaudeCodeStatus(
                installed=False,
                command=None,
                version=None,
                has_oauth_token=has_oauth_token,
                has_cli_auth=False,
                auth_method=None,
                subscription_type=None,
                available=False,
                error=checked.error,
            )
        auth_result = await _run_claude_command(checked.command, "auth", "status", "--json", timeout=_CLAUDE_AUTH_STATUS_PROCESS_TIMEOUT_SECONDS)
        if auth_result.timed_out:
            auth_error = "claude auth status timed out."
        elif auth_result.error:
            auth_error = auth_result.error
        else:
            output = auth_result.output
            try:
                payload = json.loads(output) if output else {}
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                auth_method = str(payload.get("authMethod") or payload.get("auth_method") or "").strip() or None
                subscription_type = str(payload.get("subscriptionType") or payload.get("subscription_type") or "").strip() or None
                logged_in = payload.get("loggedIn") is True or payload.get("logged_in") is True
                has_cli_auth = logged_in and auth_method == "claude.ai"
                if _host_profile is not None:
                    has_cli_auth = has_cli_auth and is_usable_desktop_claude_login(read_stored_claude_code_login())
            elif output:
                auth_error = output

    if not error and not has_cli_auth and not has_oauth_token and _stored_claude_code_login_has_ended():
        error = CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE

    return ClaudeCodeStatus(
        installed=True,
        command=command,
        version=version,
        has_oauth_token=has_oauth_token,
        has_cli_auth=has_cli_auth,
        auth_method=auth_method,
        subscription_type=subscription_type,
        available=bool((has_oauth_token or has_cli_auth) and not error),
        error=error or (None if has_oauth_token else auth_error),
    )


@dataclass(frozen=True)
class StoredClaudeCodeLogin:
    """The Claude Code OAuth login as the CLI saved it. Token values stay out of repr."""

    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at_ms: int | None
    refresh_token_expires_at_ms: int | None

    def seconds_until_expiry(self, now: float | None = None) -> float | None:
        if self.expires_at_ms is None:
            return None
        return self.expires_at_ms / 1000.0 - (time.time() if now is None else now)

    def has_ended(self, now: float | None = None) -> bool:
        """Whether the CLI can no longer renew this login, so the user must sign in again.

        The CLI blanks both tokens when the login is revoked; the refresh token also ends
        at ``refresh_token_expires_at_ms``. An access token saved without a refresh token
        stays usable until it expires.
        """
        current = time.time() if now is None else now
        if self.refresh_token:
            return self.refresh_token_expires_at_ms is not None and self.refresh_token_expires_at_ms / 1000.0 <= current
        access_expired = self.expires_at_ms is not None and self.expires_at_ms / 1000.0 <= current
        return not self.access_token or access_expired


def is_usable_desktop_claude_login(login: StoredClaudeCodeLogin | None) -> bool:
    """True only when a Desktop profile login has a token and known expiry past the skew window."""
    if login is None or not login.access_token:
        return False
    remaining = login.seconds_until_expiry()
    return remaining is not None and remaining > _ACCESS_TOKEN_EXPIRY_SKEW_SECONDS


def _epoch_milliseconds(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 or value > 2**63 - 1:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value if value >= _EPOCH_MILLISECONDS_THRESHOLD else value * 1000)


def _stored_login_from_payload(payload: Any) -> StoredClaudeCodeLogin | None:
    if not isinstance(payload, dict):
        return None
    oauth = payload.get("claudeAiOauth")
    if not isinstance(oauth, dict):
        return None
    return StoredClaudeCodeLogin(
        access_token=oauth["accessToken"].strip() if isinstance(oauth.get("accessToken"), str) else "",
        refresh_token=oauth["refreshToken"].strip() if isinstance(oauth.get("refreshToken"), str) else "",
        expires_at_ms=_epoch_milliseconds(oauth.get("expiresAt")),
        refresh_token_expires_at_ms=_epoch_milliseconds(oauth.get("refreshTokenExpiresAt")),
    )


def _token_from_credentials_payload(payload: Any) -> str | None:
    """Extract a non-expired access token from a Claude credentials payload."""
    login = _stored_login_from_payload(payload)
    if login is None or not login.access_token:
        return None
    seconds_left = login.seconds_until_expiry()
    if seconds_left is not None and seconds_left <= _ACCESS_TOKEN_EXPIRY_SKEW_SECONDS:
        return None
    return login.access_token


def _default_claude_code_dir() -> Path:
    return Path.home() / ".claude"


def claude_code_config_dir() -> Path:
    """Return the directory where the Claude Code CLI keeps its settings and login state."""
    if _host_profile is not None and _host_profile.config_dir is not None:
        return _host_profile.config_dir
    configured = os.getenv(CLAUDE_CODE_CONFIG_DIR_ENV, "").strip()
    return Path(configured) if configured else _default_claude_code_dir()


def claude_code_credentials_dir() -> Path:
    """Return the directory of the CLI's credentials file, resolved the way the CLI resolves it."""
    if _host_profile is not None and _host_profile.config_dir is not None:
        return _host_profile.config_dir
    secure_storage_dir = os.getenv(CLAUDE_CODE_SECURE_STORAGE_DIR_ENV)
    if secure_storage_dir is not None:
        return Path(secure_storage_dir) if secure_storage_dir.strip() else _default_claude_code_dir()
    return claude_code_config_dir()


def claude_code_credentials_file() -> Path:
    return claude_code_credentials_dir() / _CLAUDE_CREDENTIALS_FILE_NAME


_WIN_GENERIC_READ = 0x80000000
_WIN_DELETE_ACCESS = 0x00010000
_WIN_FILE_READ_ATTRIBUTES = 0x0080
_WIN_SHARE_READ_WRITE = 0x1 | 0x2
_WIN_SHARE_ALL = 0x1 | 0x2 | 0x4
_WIN_OPEN_EXISTING = 3
_WIN_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_WIN_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_WIN_FILE_ATTRIBUTE_DIRECTORY = 0x10
_WIN_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_WIN_FILE_DISPOSITION_INFO_CLASS = 4
_WIN_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_WIN_UTF16_UNIT_BYTES = 2
_WIN_OBJ_CASE_INSENSITIVE = 0x40
_WIN_SYNCHRONIZE = 0x00100000
_WIN_FILE_NON_DIRECTORY_FILE = 0x00000040
_WIN_FILE_OPEN_REPARSE_POINT = 0x00200000
_WIN_FILE_SYNCHRONOUS_IO_NONALERT = 0x00000020
_WIN_STATUS_OBJECT_NAME_NOT_FOUND = 0xC0000034
_WIN_STATUS_OBJECT_PATH_NOT_FOUND = 0xC000003A
_WIN_STATUS_FILE_IS_A_DIRECTORY = 0xC00000BA
_POSIX_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)


@functools.lru_cache(maxsize=1)
def _windows_api() -> Any:
    """Win32 handle functions used to anchor profile credential reads and deletes (Windows only)."""
    from ctypes import wintypes  # inline-import: keep; used only with the Win32 API.

    class ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", wintypes.FILETIME),
            ("ftLastAccessTime", wintypes.FILETIME),
            ("ftLastWriteTime", wintypes.FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    class FileDispositionInfo(ctypes.Structure):
        _fields_ = [("DeleteFile", wintypes.BOOLEAN)]

    class UnicodeString(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", ctypes.c_void_p),
        ]

    class ObjectAttributes(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.ULONG),
            ("RootDirectory", wintypes.HANDLE),
            ("ObjectName", ctypes.POINTER(UnicodeString)),
            ("Attributes", wintypes.ULONG),
            ("SecurityDescriptor", ctypes.c_void_p),
            ("SecurityQualityOfService", ctypes.c_void_p),
        ]

    class IoStatusBlock(ctypes.Structure):
        _fields_ = [
            ("Status", wintypes.LONG),
            ("Information", ctypes.c_size_t),
        ]

    win_dll: Any = getattr(ctypes, "WinDLL")
    kernel32 = win_dll("kernel32", use_last_error=True)
    ntdll = win_dll("ntdll", use_last_error=True)
    ntdll.NtOpenFile.argtypes = (
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.DWORD,
        ctypes.POINTER(ObjectAttributes),
        ctypes.POINTER(IoStatusBlock),
        wintypes.DWORD,
        wintypes.DWORD,
    )
    ntdll.NtOpenFile.restype = wintypes.LONG
    ntdll.RtlNtStatusToDosError.argtypes = (wintypes.LONG,)
    ntdll.RtlNtStatusToDosError.restype = wintypes.DWORD
    kernel32.CreateFileW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(ByHandleFileInformation))
    kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.ReadFile.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    return SimpleNamespace(
        kernel32=kernel32,
        ntdll=ntdll,
        information=ByHandleFileInformation,
        disposition=FileDispositionInfo,
        unicode_string=UnicodeString,
        object_attributes=ObjectAttributes,
        io_status=IoStatusBlock,
        wintypes=wintypes,
    )


def _windows_error(code: int | None = None) -> OSError:
    win_error: Any = getattr(ctypes, "WinError")
    if code is None:
        get_last_error: Any = getattr(ctypes, "get_last_error")
        code = get_last_error()
    return win_error(code)


def _windows_open(api: Any, path: str, access: int, flags: int, share: int) -> int:
    handle = api.kernel32.CreateFileW(path, access, share, None, _WIN_OPEN_EXISTING, flags, None)
    if handle is None or handle == _WIN_INVALID_HANDLE_VALUE:
        raise _windows_error()
    return handle


def _windows_open_relative(api: Any, directory_handle: int, name: str, access: int, share: int) -> int:
    """Open one leaf relative to an already checked directory handle, never re-resolving its parent path."""
    if not name or any(char in name for char in "\\/:\x00"):
        raise ValueError("A relative Windows open takes a bare leaf name")
    name_buffer = ctypes.create_unicode_buffer(name)
    byte_length = len(name.encode("utf-16-le"))
    unicode_name = api.unicode_string(
        Length=byte_length,
        MaximumLength=byte_length + _WIN_UTF16_UNIT_BYTES,
        Buffer=ctypes.addressof(name_buffer),
    )
    attributes = api.object_attributes(
        Length=ctypes.sizeof(api.object_attributes),
        RootDirectory=directory_handle,
        ObjectName=ctypes.pointer(unicode_name),
        Attributes=_WIN_OBJ_CASE_INSENSITIVE,
    )
    io_status = api.io_status()
    handle = api.wintypes.HANDLE()
    status = api.ntdll.NtOpenFile(
        ctypes.byref(handle),
        access | _WIN_SYNCHRONIZE,
        ctypes.byref(attributes),
        ctypes.byref(io_status),
        share,
        _WIN_FILE_NON_DIRECTORY_FILE | _WIN_FILE_OPEN_REPARSE_POINT | _WIN_FILE_SYNCHRONOUS_IO_NONALERT,
    )
    status &= 0xFFFFFFFF
    if status in (_WIN_STATUS_OBJECT_NAME_NOT_FOUND, _WIN_STATUS_OBJECT_PATH_NOT_FOUND):
        raise FileNotFoundError(name)
    if status == _WIN_STATUS_FILE_IS_A_DIRECTORY:
        raise IsADirectoryError(name)
    if status:
        raise _windows_error(api.ntdll.RtlNtStatusToDosError(status))
    return handle.value


def _windows_information(api: Any, handle: int) -> Any:
    information = api.information()
    if not api.kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
        raise _windows_error()
    return information


def _windows_is_plain(information: Any, *, directory: bool) -> bool:
    attributes = information.dwFileAttributes
    if attributes & _WIN_FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    return bool(attributes & _WIN_FILE_ATTRIBUTE_DIRECTORY) == directory


def _windows_open_profile_directory(api: Any, config_dir: Path) -> int | None:
    """Open the config directory without following a reparse point, keeping it open.

    The handle is opened without FILE_SHARE_DELETE, so the directory cannot be renamed or
    replaced by a junction while it is held. Returns None when it is not a plain directory.
    """
    handle = _windows_open(
        api,
        os.fspath(config_dir),
        _WIN_FILE_READ_ATTRIBUTES,
        _WIN_FILE_FLAG_BACKUP_SEMANTICS | _WIN_FILE_FLAG_OPEN_REPARSE_POINT,
        _WIN_SHARE_READ_WRITE,
    )
    try:
        if _windows_is_plain(_windows_information(api, handle), directory=True):
            return handle
    except BaseException:
        api.kernel32.CloseHandle(handle)
        raise
    api.kernel32.CloseHandle(handle)
    return None


def _windows_read_profile_file(config_dir: Path) -> bytes | None:
    api = _windows_api()
    directory = _windows_open_profile_directory(api, config_dir)
    if directory is None:
        return None
    try:
        try:
            leaf = _windows_open_relative(api, directory, _CLAUDE_CREDENTIALS_FILE_NAME, _WIN_GENERIC_READ, _WIN_SHARE_READ_WRITE)
        except (FileNotFoundError, IsADirectoryError):
            return None
        try:
            information = _windows_information(api, leaf)
            size = (information.nFileSizeHigh << 32) | information.nFileSizeLow
            if not _windows_is_plain(information, directory=False) or size > _MAX_CREDENTIALS_BYTES:
                return None
            buffer = ctypes.create_string_buffer(_MAX_CREDENTIALS_BYTES + 1)
            total = 0
            while total <= _MAX_CREDENTIALS_BYTES:
                read = api.wintypes.DWORD(0)
                address = ctypes.c_void_p(ctypes.addressof(buffer) + total)
                if not api.kernel32.ReadFile(leaf, address, len(buffer) - total, ctypes.byref(read), None):
                    raise _windows_error()
                if read.value == 0:
                    break
                total += read.value
            return buffer.raw[:total] if total <= _MAX_CREDENTIALS_BYTES else None
        finally:
            api.kernel32.CloseHandle(leaf)
    finally:
        api.kernel32.CloseHandle(directory)


def _windows_remove_profile_file(config_dir: Path) -> None:
    api = _windows_api()
    directory = _windows_open_profile_directory(api, config_dir)
    if directory is None:
        return
    try:
        try:
            leaf = _windows_open_relative(
                api,
                directory,
                _CLAUDE_CREDENTIALS_FILE_NAME,
                _WIN_DELETE_ACCESS | _WIN_FILE_READ_ATTRIBUTES,
                _WIN_SHARE_ALL,
            )
        except (FileNotFoundError, IsADirectoryError):
            return
        try:
            if not _windows_is_plain(_windows_information(api, leaf), directory=False):
                return
            disposition = api.disposition(True)
            address = ctypes.c_void_p(ctypes.addressof(disposition))
            if not api.kernel32.SetFileInformationByHandle(leaf, _WIN_FILE_DISPOSITION_INFO_CLASS, address, ctypes.sizeof(disposition)):
                raise _windows_error()
        finally:
            api.kernel32.CloseHandle(leaf)
    finally:
        api.kernel32.CloseHandle(directory)


def _posix_read_profile_file(config_dir: Path) -> bytes | None:
    dir_fd = os.open(config_dir, _POSIX_DIRECTORY_OPEN_FLAGS)
    try:
        if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
            return None
        fd = os.open(
            _CLAUDE_CREDENTIALS_FILE_NAME,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0),
            dir_fd=dir_fd,
        )
        with os.fdopen(fd, "rb") as handle:
            entry = os.fstat(handle.fileno())
            if not stat.S_ISREG(entry.st_mode) or entry.st_size > _MAX_CREDENTIALS_BYTES:
                return None
            data = handle.read(_MAX_CREDENTIALS_BYTES + 1)
    finally:
        os.close(dir_fd)
    return data if len(data) <= _MAX_CREDENTIALS_BYTES else None


def _posix_remove_profile_file(config_dir: Path) -> None:
    try:
        dir_fd = os.open(config_dir, _POSIX_DIRECTORY_OPEN_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return
        raise
    try:
        if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
            return
        entry = os.lstat(_CLAUDE_CREDENTIALS_FILE_NAME, dir_fd=dir_fd)
        if not stat.S_ISREG(entry.st_mode):
            return
        os.unlink(_CLAUDE_CREDENTIALS_FILE_NAME, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _read_profile_credentials_document(config_dir: Path) -> tuple[bytes, Any] | None:
    """Read the bounded credentials bytes of a profile through its checked config directory."""
    try:
        data = _windows_read_profile_file(config_dir) if os.name == "nt" else _posix_read_profile_file(config_dir)
        if data is None:
            return None
        return data, json.loads(data)
    except (OSError, ValueError, RecursionError):
        return None


def read_profile_credentials_snapshot() -> tuple[bytes, StoredClaudeCodeLogin] | None:
    """The profile's credentials bytes and the login they hold, read through one checked directory.

    Returns None when no Desktop profile directory is bound or the file holds no login.
    """
    if _host_profile is None or _host_profile.config_dir is None:
        return None
    document = _read_profile_credentials_document(_host_profile.config_dir)
    if document is None:
        return None
    data, payload = document
    login = _stored_login_from_payload(payload)
    return None if login is None else (data, login)


def remove_profile_credentials_file(config_dir: Path) -> None:
    """Delete a profile's CLI credentials file, never following a link.

    Only a real file inside a real config directory is removed. A symlink, reparse point, or
    other entry is left alone, and a missing directory or file is a no-op.
    """
    try:
        if os.name == "nt":
            _windows_remove_profile_file(config_dir)
        else:
            _posix_remove_profile_file(config_dir)
    except (FileNotFoundError, NotADirectoryError):
        return


def _read_credentials_payload() -> Any:
    if _host_profile is not None:
        if _host_profile.config_dir is None:
            return None
        document = _read_profile_credentials_document(_host_profile.config_dir)
        return None if document is None else document[1]
    credentials_file = claude_code_credentials_file()
    try:
        if not credentials_file.is_file():
            return None
        return json.loads(credentials_file.read_text())
    except (OSError, ValueError, RecursionError):
        return None


def read_stored_claude_code_login() -> StoredClaudeCodeLogin | None:
    """Read the login saved in the CLI's credentials file, or None when there is none."""
    return _stored_login_from_payload(_read_credentials_payload())


def _stored_claude_code_login_has_ended() -> bool:
    login = read_stored_claude_code_login()
    return login is not None and login.has_ended()


def _read_credentials_file_token() -> str | None:
    if _host_profile is not None:
        login = _stored_login_from_payload(_read_credentials_payload())
        return login.access_token if login is not None and is_usable_desktop_claude_login(login) else None
    return _token_from_credentials_payload(_read_credentials_payload())


async def _read_keychain_token() -> str | None:
    """Read the Claude Code OAuth token from the macOS keychain (dev hosts)."""
    if sys.platform != "darwin" or _host_profile is not None:
        return None
    security = shutil.which("security")
    if not security:
        return None
    try:
        process = await asyncio.create_subprocess_exec(
            security,
            "find-generic-password",
            "-s",
            _KEYCHAIN_SERVICE,
            "-w",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=5.0)
    except (OSError, TimeoutError):
        return None
    if process.returncode not in (0, None):
        return None
    raw = (stdout or b"").decode(errors="replace").strip()
    if not raw:
        return None
    try:
        return _token_from_credentials_payload(json.loads(raw))
    except ValueError:
        return None


async def get_claude_code_oauth_token() -> str | None:
    """Resolve a usable Claude Code OAuth access token.

    Resolution order mirrors how Claude Code itself stores credentials:
    1. ``CLAUDE_CODE_OAUTH_TOKEN`` environment variable (preferred for
       containers; produced by ``claude setup-token``).
    2. The CLI credentials file (``~/.claude/.credentials.json``).
    3. The macOS keychain entry created by ``claude auth login`` (dev hosts).

    Returns ``None`` when no non-expired token is available.
    """
    env_token = _environment_oauth_token()
    if env_token:
        return env_token

    file_token = _read_credentials_file_token()
    if file_token:
        return file_token

    return await _read_keychain_token()


def build_claude_code_oauth_headers(token: str) -> dict[str, str]:
    """Build Anthropic REST headers for a Claude Code subscription OAuth token."""
    return {
        "Authorization": f"Bearer {token}",
        "anthropic-version": ANTHROPIC_VERSION,
        "anthropic-beta": ANTHROPIC_OAUTH_BETA,
    }


def extract_claude_code_oauth_code(value: str) -> str:
    """Extract the Claude OAuth code from a pasted callback URL or raw code."""
    raw = (value or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if parsed.query:
        code = parse_qs(parsed.query).get("code", [""])[0].strip()
        if code:
            return code
    return raw


async def start_claude_code_login() -> tuple[ClaudeCodeLoginStart, ClaudeCodeLoginSession]:
    """Start `claude auth login` and return the authorization URL it prints."""
    lookup = resolve_claude_code_command()
    command = lookup.command
    if not command:
        raise RuntimeError(lookup.error or "Claude Code CLI is not installed or not on PATH.")

    process = await asyncio.create_subprocess_exec(
        command,
        "auth",
        "login",
        "--claudeai",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=_spawn_environment_override(),
    )

    output = bytearray()
    authorization_url: str | None = None
    try:
        deadline = asyncio.get_running_loop().time() + 15.0
        while asyncio.get_running_loop().time() < deadline:
            if process.stdout is None:
                break
            try:
                chunk = await asyncio.wait_for(process.stdout.read(1), timeout=max(0.1, deadline - asyncio.get_running_loop().time()))
            except _TIMEOUT_EXCEPTIONS:
                break
            if not chunk:
                break
            output.extend(chunk)
            text = output.decode(errors="replace")
            match = _AUTH_URL_RE.search(text)
            if match:
                authorization_url = match.group(0)
                if "Paste code here" in text:
                    break
        if not authorization_url:
            text = output.decode(errors="replace").strip()
            raise RuntimeError(text or "Claude Code login did not return an authorization URL.")
    except BaseException:
        # Cancellation while waiting for the URL must also retire the CLI process.
        await _terminate_process(process)
        raise

    parsed = urlparse(authorization_url)
    state = parse_qs(parsed.query).get("state", [None])[0]
    expires_in = CLAUDE_CODE_AUTH_SESSION_TTL_SECONDS
    session = ClaudeCodeLoginSession(
        process=process,
        authorization_url=authorization_url,
        state=state,
        expires_at=asyncio.get_running_loop().time() + expires_in,
    )
    return ClaudeCodeLoginStart(authorization_url=authorization_url, state=state, expires_in=expires_in), session


async def complete_claude_code_login(session: ClaudeCodeLoginSession, pasted_code_or_url: str) -> str:
    """Feed the OAuth code to a waiting Claude Code login process."""
    code = extract_claude_code_oauth_code(pasted_code_or_url)
    if not code:
        raise ValueError("Paste the Claude callback URL or authorization code.")
    if session.process.returncode is not None:
        raise RuntimeError("Claude Code login session is no longer running. Start authorization again.")
    if session.process.stdin is None:
        raise RuntimeError("Claude Code login session is not accepting input. Start authorization again.")

    try:
        session.process.stdin.write(f"{code}\n".encode())
        await session.process.stdin.drain()
        session.process.stdin.close()
        if session.process.stdout is None:
            await asyncio.wait_for(session.process.wait(), timeout=60.0)
            return ""
        output = await asyncio.wait_for(session.process.stdout.read(), timeout=60.0)
        await asyncio.wait_for(session.process.wait(), timeout=5.0)
    except _TIMEOUT_OR_CANCEL_EXCEPTIONS:
        await _terminate_process(session.process)
        raise
    except Exception:
        await _terminate_process(session.process)
        raise
    text = output.decode(errors="replace").strip()
    if session.process.returncode not in (0, None):
        raise RuntimeError(text or f"Claude Code login exited with status {session.process.returncode}.")
    return text
