"""
SSH Utilities - Robust SSH execution with multiple auth methods.

Supports:
- Password-only authentication
- Key-only authentication (from file path or content)
- Key + passphrase authentication
"""

import asyncio
import base64
import contextlib
import errno
import hashlib
import importlib
import io
import ipaddress
import math
import os as _os
import re
import selectors
import shlex
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path as _Path
from pathlib import PurePosixPath
from typing import Any, Callable, Literal, Optional, TypeVar

import anyio
import paramiko

from ragtime.core._digest_shared import build_tree_state_fingerprint
from ragtime.core.logging import get_logger
from ragtime.core.type_coercion import coerce_int_metadata

logger = get_logger(__name__)

SSHSyncMode = Literal["merge", "source_authoritative", "target_authoritative"]
SSHSyncProgressCallback = Callable[[int, Optional[int], Optional[str]], None]
SSH_SYNC_PREVIEW_SAMPLE_LIMIT = 200
SSH_NEGOTIATION_ERROR_GRACE_SECONDS = 1.0


def _get_relay_manager() -> Any:
    """Load the relay only when a tunnel endpoint is needed to avoid its SSH dependency cycle."""
    return importlib.import_module("ragtime.remote_client.relay").relay_manager


# Sentinel written only by the PowerShell deadline supervisor, never inferred
# from a native program's exit code.
POWERSHELL_TIMEOUT_SENTINEL = "[RAGTIME_REMOTE_TIMEOUT]"

# Default scheduler values for userspace SSH mount auto-sync watch mode.
USERSPACE_MOUNT_WATCH_INTERVAL_SECONDS = 5.0
USERSPACE_MOUNT_WATCH_JITTER_SECONDS = 3.0

# Common stderr noise patterns to filter out (shell initialization artifacts)
# These occur when shell RC files run terminal commands without a TTY
STDERR_NOISE_PATTERNS = [
    "tput: No value for $TERM and no -T specified",
]


def _filter_stderr_noise(stderr: str) -> str:
    """Filter out known harmless stderr noise from SSH output.

    Some SSH servers have shell initialization scripts that produce
    stderr output when run without a TTY (e.g., tput commands).
    This filters those known-harmless warnings.
    """
    if not stderr:
        return stderr

    lines = stderr.splitlines()
    filtered_lines = [line for line in lines if not any(pattern in line for pattern in STDERR_NOISE_PATTERNS)]
    return "\n".join(filtered_lines)


class SSHAuthMethod(str, Enum):
    """SSH authentication methods."""

    PASSWORD = "password"
    KEY_FILE = "key_file"
    KEY_CONTENT = "key_content"


@dataclass
class SSHResult:
    """Result from SSH command execution."""

    stdout: str
    stderr: str
    exit_code: int
    success: bool

    @property
    def output(self) -> str:
        """Combined output, preferring stdout but including stderr if present."""
        if self.stderr and not self.stdout:
            return self.stderr
        if self.stderr:
            return f"{self.stdout}\n\nSTDERR:\n{self.stderr}"
        return self.stdout


@dataclass
class SSHConfig:
    """SSH connection configuration.

    Supports multiple authentication methods:
    - Password only: set password, leave key fields empty
    - Key file: set key_path (and optionally key_passphrase)
    - Key content: set key_content (and optionally key_passphrase)
    """

    host: str
    user: str
    port: int = 22
    password: Optional[str] = None
    key_path: Optional[str] = None
    key_content: Optional[str] = None
    key_passphrase: Optional[str] = None
    timeout: int | float = 30
    shell: Literal["posix", "powershell"] = "posix"
    host_keys: list[str] | None = None
    pairing_id: str | None = None
    transport: Literal["direct", "tunnel"] | None = None
    total_timeout: float | None = None
    max_output_bytes: int | None = None

    @property
    def auth_method(self) -> SSHAuthMethod:
        """Determine which auth method to use based on config."""
        if self.key_content:
            return SSHAuthMethod.KEY_CONTENT
        if self.key_path:
            return SSHAuthMethod.KEY_FILE
        return SSHAuthMethod.PASSWORD

    def validate(self) -> None:
        """Validate that required fields are present."""
        if not self.host:
            raise ValueError("SSH host is required")
        if not self.user:
            raise ValueError("SSH user is required")

        # Must have at least one auth method
        if not any([self.password, self.key_path, self.key_content]):
            raise ValueError("SSH authentication required: provide password, key_path, or key_content")
        if self.pairing_id and not self.host_keys:
            raise ValueError("Paired SSH connections require pinned host keys")
        if self.shell not in {"posix", "powershell"}:
            raise ValueError("SSH shell must be 'posix' or 'powershell'")


class _RagtimeTransport(paramiko.Transport):
    """Keep Paramiko logs together and preserve asynchronous negotiation errors."""

    def start_client(
        self,
        event: Optional[threading.Event] = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Leave time for the transport thread to store errors before timeout."""
        if event is None and timeout is not None:
            timeout += SSH_NEGOTIATION_ERROR_GRACE_SECONDS
        super().start_client(event=event, timeout=timeout)

    def _log(self, level: int, msg: Any, *args: Any) -> None:
        if isinstance(msg, list):
            msg = "\n".join(str(line) for line in msg)
        self.logger.log(level, msg, *args)


_PRIVATE_KEY_CACHE_MAX_ENTRIES = 64
_private_key_cache: OrderedDict[tuple[str, str], paramiko.PKey] = OrderedDict()
_private_key_cache_lock = threading.Lock()


def _clear_private_key_cache() -> None:
    with _private_key_cache_lock:
        _private_key_cache.clear()


def _build_private_key_cache_key(key_data: str, passphrase: Optional[str]) -> tuple[str, str]:
    passphrase_digest = hashlib.sha256(passphrase.encode("utf-8")).hexdigest() if passphrase else ""
    return hashlib.sha256(key_data.encode("utf-8")).hexdigest(), passphrase_digest


def _parse_private_key_data(key_data: str, passphrase: Optional[str]) -> paramiko.PKey:
    key_file = io.StringIO(key_data)
    passphrase_bytes = passphrase.encode() if passphrase else None
    key_classes: tuple[Any, ...] = (
        paramiko.RSAKey,
        paramiko.Ed25519Key,
        paramiko.ECDSAKey,
        paramiko.DSSKey,
    )

    last_error = None
    for key_class in key_classes:
        try:
            key_file.seek(0)
            return key_class.from_private_key(key_file, password=passphrase_bytes)
        except Exception as e:
            last_error = e
    raise ValueError(f"Failed to load private key: {last_error}")


def _load_private_key(
    key_content: Optional[str] = None,
    key_path: Optional[str] = None,
    passphrase: Optional[str] = None,
) -> paramiko.PKey:
    """Load a private key from content or file path."""
    if key_content:
        key_data = key_content
    elif key_path:
        with open(key_path, "r") as f:
            key_data = f.read()
    else:
        raise ValueError("Either key_content or key_path must be provided")

    cache_key = _build_private_key_cache_key(key_data, passphrase)
    with _private_key_cache_lock:
        if cache_key in _private_key_cache:
            _private_key_cache.move_to_end(cache_key)
            return _private_key_cache[cache_key]

    parsed_key = _parse_private_key_data(key_data, passphrase)

    with _private_key_cache_lock:
        if cache_key in _private_key_cache:
            _private_key_cache.move_to_end(cache_key)
            return _private_key_cache[cache_key]
        _private_key_cache[cache_key] = parsed_key
        while len(_private_key_cache) > _PRIVATE_KEY_CACHE_MAX_ENTRIES:
            _private_key_cache.popitem(last=False)
        return parsed_key


def _build_connect_kwargs(config: SSHConfig) -> dict:
    """Build paramiko connect kwargs from SSHConfig."""
    timeout = config.timeout if config.timeout > 0 else 30
    kwargs = {
        "hostname": config.host,
        "port": config.port,
        "username": config.user,
        "timeout": timeout,
        "banner_timeout": min(15, timeout * 0.8),
        "auth_timeout": timeout,
        "channel_timeout": timeout,
        "transport_factory": _RagtimeTransport,
        "allow_agent": False,
        "look_for_keys": False,
    }

    if config.auth_method == SSHAuthMethod.PASSWORD:
        kwargs["password"] = config.password
    else:
        kwargs["pkey"] = _load_private_key(
            key_content=config.key_content,
            key_path=config.key_path,
            passphrase=config.key_passphrase,
        )
        if config.password:
            kwargs["password"] = config.password

    return kwargs


def _resolve_connection_endpoint(config: SSHConfig) -> tuple[str, int]:
    """Resolve the endpoint immediately before opening a new SSH connection."""
    if config.transport != "tunnel":
        return config.host, config.port
    if not config.pairing_id:
        raise ValueError("Tunnel SSH connections require a pairing ID")
    endpoint = _get_relay_manager().endpoint_for(config.pairing_id)
    if endpoint is None:
        raise ConnectionError("Remote client tunnel is offline")
    return endpoint


def _parse_pinned_host_key(value: str) -> paramiko.PKey:
    """Parse one OpenSSH public-key line into a Paramiko key."""
    parts = value.strip().split()
    if len(parts) < 2:
        raise ValueError("Invalid pinned SSH host key")
    try:
        pkey_class: Any = paramiko.PKey
        return pkey_class.from_type_string(parts[0], base64.b64decode(parts[1], validate=True))
    except Exception as exc:
        raise ValueError("Invalid pinned SSH host key") from exc


def _configure_host_key_policy(client: paramiko.SSHClient, config: SSHConfig, host: str, port: int) -> None:
    """Require paired hosts to present one of their enrolled host keys before auth."""
    if not config.host_keys:
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        return
    host_keys = paramiko.HostKeys()
    for encoded_key in config.host_keys:
        key = _parse_pinned_host_key(encoded_key)
        host_keys.add(host, key.get_name(), key)
        if port != 22:
            host_keys.add(f"[{host}]:{port}", key.get_name(), key)
    client.get_host_keys().update(host_keys)
    client.set_missing_host_key_policy(paramiko.RejectPolicy())


_SSH_CONNECT_POLL_SLICE_SECONDS = 0.05


_WorkerResultT = TypeVar("_WorkerResultT")


class WorkerAbortController:
    """Thread-safe abort coordinator for blocking executor heartbeat workers."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._cancelled = False

    def register(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if not self._cancelled:
                self._callbacks.append(callback)
                return
        with contextlib.suppress(Exception):
            callback()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self.cancel_event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            with contextlib.suppress(Exception):
                callback()


async def run_abortable_worker(
    worker: Callable[[], _WorkerResultT],
    abort_controller: WorkerAbortController,
    *,
    timeout: Optional[float] = None,
) -> _WorkerResultT:
    """Run a sync worker in the executor and drain it before exiting on timeout/cancel."""
    loop = asyncio.get_running_loop()
    worker_future = loop.run_in_executor(None, worker)

    async def drain_worker() -> None:
        while not worker_future.done():
            try:
                await asyncio.shield(worker_future)
            except asyncio.CancelledError:
                abort_controller.cancel()
            except Exception:
                break
        if worker_future.done() and not worker_future.cancelled():
            worker_future.exception()

    try:
        if timeout is not None:
            return await asyncio.wait_for(asyncio.shield(worker_future), timeout=timeout)
        return await asyncio.shield(worker_future)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        abort_controller.cancel()
        with anyio.CancelScope(shield=True):
            await drain_worker()
        raise


@dataclass
class _InFlightDnsLookup:
    done: threading.Event
    result: list[Any]
    error: Optional[Exception] = None


_DNS_RESOLVER_MAX_WORKERS = 8
_dns_resolver_lock = threading.Lock()
_dns_resolver_cond = threading.Condition(_dns_resolver_lock)
_dns_resolver_active: int = 0
_dns_resolver_in_flight: dict[tuple[str, int], _InFlightDnsLookup] = {}


def _check_ssh_connect_abort(deadline: Optional[float], cancel_event: Optional[threading.Event], phase: str) -> Optional[float]:
    if cancel_event is not None and cancel_event.is_set():
        raise TimeoutError(f"SSH {phase} cancelled")
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise socket.timeout(f"SSH {phase} timed out")
        return remaining
    return None


def _resolve_host_addresses_cancellable(host: str, port: int, *, deadline: Optional[float], cancel_event: Optional[threading.Event]) -> list[Any]:
    _check_ssh_connect_abort(deadline, cancel_event, "DNS resolution")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return [(socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET, socket.SOCK_STREAM, 0, "", (host, port))]

    global _dns_resolver_active
    key = (host, port)
    entry: _InFlightDnsLookup
    with _dns_resolver_cond:
        while True:
            existing = _dns_resolver_in_flight.get(key)
            if existing is not None:
                entry = existing
                break
            if _dns_resolver_active < _DNS_RESOLVER_MAX_WORKERS:
                new_entry = _InFlightDnsLookup(done=threading.Event(), result=[])
                _dns_resolver_in_flight[key] = new_entry
                _dns_resolver_active += 1
                entry = new_entry

                def resolve() -> None:
                    global _dns_resolver_active
                    try:
                        new_entry.result = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
                    except Exception as exc:
                        new_entry.error = exc
                    finally:
                        with _dns_resolver_cond:
                            if _dns_resolver_in_flight.get(key) is new_entry:
                                _dns_resolver_in_flight.pop(key)
                            _dns_resolver_active -= 1
                            new_entry.done.set()
                            _dns_resolver_cond.notify_all()

                try:
                    threading.Thread(target=resolve, name="ragtime-dns", daemon=True).start()
                except BaseException:
                    if _dns_resolver_in_flight.get(key) is new_entry:
                        _dns_resolver_in_flight.pop(key)
                    _dns_resolver_active -= 1
                    new_entry.done.set()
                    _dns_resolver_cond.notify_all()
                    raise
                break
            remaining = _check_ssh_connect_abort(deadline, cancel_event, "DNS resolution")
            wait_slice = min(remaining, _SSH_CONNECT_POLL_SLICE_SECONDS) if remaining is not None else _SSH_CONNECT_POLL_SLICE_SECONDS
            _dns_resolver_cond.wait(timeout=max(0.001, wait_slice))

    while True:
        remaining = _check_ssh_connect_abort(deadline, cancel_event, "DNS resolution")
        wait_slice = min(remaining, _SSH_CONNECT_POLL_SLICE_SECONDS) if remaining is not None else _SSH_CONNECT_POLL_SLICE_SECONDS
        if entry.done.wait(timeout=max(0.001, wait_slice)):
            break
    _check_ssh_connect_abort(deadline, cancel_event, "DNS resolution")
    if entry.error is not None:
        raise entry.error
    return list(entry.result)


def _open_cancellable_tcp_socket(host: str, port: int, *, deadline: Optional[float], cancel_event: Optional[threading.Event]) -> socket.socket:
    addresses = _resolve_host_addresses_cancellable(host, port, deadline=deadline, cancel_event=cancel_event)
    last_error: Optional[BaseException] = None
    for family, socktype, proto, _canon, sockaddr in addresses:
        _check_ssh_connect_abort(deadline, cancel_event, "TCP connection")
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.setblocking(False)
            err = sock.connect_ex(sockaddr)
            if err in (errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EAGAIN):
                with selectors.DefaultSelector() as selector:
                    selector.register(sock.fileno(), selectors.EVENT_WRITE)
                    while True:
                        remaining = _check_ssh_connect_abort(deadline, cancel_event, "TCP connection")
                        wait_slice = min(remaining, _SSH_CONNECT_POLL_SLICE_SECONDS) if remaining is not None else _SSH_CONNECT_POLL_SLICE_SECONDS
                        if selector.select(max(0.001, wait_slice)):
                            so_err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                            if so_err:
                                raise OSError(so_err, _os.strerror(so_err))
                            break
            elif err:
                raise OSError(err, _os.strerror(err))
            remaining = _check_ssh_connect_abort(deadline, cancel_event, "TCP connection")
            sock.setblocking(True)
            if remaining is not None:
                sock.settimeout(max(0.1, remaining))
            return sock
        except (TimeoutError, socket.timeout):
            if sock is not None:
                sock.close()
            raise
        except OSError as exc:
            if sock is not None:
                sock.close()
            last_error = exc
    if last_error is not None:
        raise last_error
    raise OSError(f"Unable to connect to {host}:{port}")


def _create_ssh_client(
    config: SSHConfig,
    *,
    on_client_created: Callable[[paramiko.SSHClient], None] | None = None,
    tcp_connect_timeout: float | None = None,
    cancel_event: Optional[threading.Event] = None,
) -> paramiko.SSHClient:
    """Create and connect an SSH client."""
    host, port = _resolve_connection_endpoint(config)
    client = paramiko.SSHClient()
    _configure_host_key_policy(client, config, host, port)
    internal_cancel = threading.Event()
    pre_sock: Optional[socket.socket] = None
    orig_close = client.close

    class CombinedCancel(threading.Event):
        def is_set(self) -> bool:
            return internal_cancel.is_set() or (cancel_event is not None and cancel_event.is_set())

    effective_cancel = CombinedCancel()

    def close_with_abort() -> None:
        internal_cancel.set()
        if pre_sock is not None:
            try:
                pre_sock.close()
            except Exception:
                pass
        orig_close()

    setattr(client, "close", close_with_abort)
    if on_client_created is not None:
        on_client_created(client)
    connection_deadline_timer = None
    connection_deadline = None
    if config.total_timeout is not None and config.total_timeout > 0:
        connection_deadline = time.monotonic() + config.total_timeout
        connection_deadline_timer = threading.Timer(config.total_timeout, close_with_abort)
        connection_deadline_timer.daemon = True
        connection_deadline_timer.start()
    logger.debug(f"SSH connecting to {config.user}@{host}:{port} using {config.auth_method.value}")
    try:
        connect_kwargs = _build_connect_kwargs(config)
        connect_kwargs["hostname"] = host
        connect_kwargs["port"] = port
        if tcp_connect_timeout is not None:
            connect_kwargs["timeout"] = tcp_connect_timeout
        if cancel_event is not None or connection_deadline is not None:
            tcp_timeout = tcp_connect_timeout if tcp_connect_timeout is not None else (config.timeout if config.timeout > 0 else 30)
            pre_deadline = time.monotonic() + tcp_timeout
            if connection_deadline is not None:
                pre_deadline = min(pre_deadline, connection_deadline)
            pre_sock = _open_cancellable_tcp_socket(host, port, deadline=pre_deadline, cancel_event=effective_cancel)
            connect_kwargs["sock"] = pre_sock
        remaining_pre = _check_ssh_connect_abort(connection_deadline, effective_cancel, "connection")
        if pre_sock is not None and remaining_pre is not None:
            pre_sock.settimeout(max(0.1, remaining_pre))
        if connection_deadline is not None:
            remaining = connection_deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout("SSH total deadline expired before connection")
            for timeout_key in ("timeout", "banner_timeout", "auth_timeout", "channel_timeout"):
                connect_kwargs[timeout_key] = min(connect_kwargs[timeout_key], remaining)
        client.connect(**connect_kwargs)
    except Exception:
        try:
            close_with_abort()
        except Exception:
            pass
        raise
    finally:
        if connection_deadline_timer is not None:
            connection_deadline_timer.cancel()
    return client


def _drain_channel(
    channel,
    stdout_chunks: list[bytes],
    stderr_chunks: list[bytes],
    output_limit: int | None = None,
) -> bool:
    """Drain any remaining data from the channel buffers.

    Returns True when the combined output cap was exceeded; reading stops at the first overflowing chunk.
    """
    while channel.recv_ready():
        stdout_chunks.append(channel.recv(4096))
        if _output_limit_exceeded(output_limit, stdout_chunks, stderr_chunks):
            return True
    while channel.recv_stderr_ready():
        stderr_chunks.append(channel.recv_stderr(4096))
        if _output_limit_exceeded(output_limit, stdout_chunks, stderr_chunks):
            return True
    return False


def _error_result(message: str) -> SSHResult:
    """Create a failed SSHResult with the given error message."""
    return SSHResult(stdout="", stderr=message, exit_code=-1, success=False)


RAGTIME_OUTPUT_LIMIT_MARKER = "[RAGTIME_OUTPUT_LIMIT]"


def _output_limit_exceeded(limit: int | None, stdout_chunks: list[bytes], stderr_chunks: list[bytes]) -> bool:
    """Return True when combined buffered stdout and stderr exceed the optional cap."""
    if limit is None:
        return False
    buffered = sum(len(chunk) for chunk in stdout_chunks) + sum(len(chunk) for chunk in stderr_chunks)
    return buffered > limit


def _output_limit_result(limit: int | None) -> SSHResult:
    """Build the failure returned when a command produced more output than allowed."""
    message = f"{RAGTIME_OUTPUT_LIMIT_MARKER} Command output exceeded {limit} bytes and was stopped."
    return SSHResult(stdout="", stderr=message, exit_code=-1, success=False)


def _close_on_output_limit(channel, limit: int | None) -> SSHResult:
    """Stop reading at the cap: close the channel and return the limit failure."""
    logger.warning(f"SSH command output exceeded {limit} bytes; closing channel")
    channel.close()
    return _output_limit_result(limit)


def _wrap_posix_disconnect_supervisor(command: str, timeout_seconds: int | float = 0) -> str:
    """Keep SSH stdin as a liveness channel while the command sees EOF."""
    # GNU timeout owns a separate process group and forwards TERM to it.
    # On TERM keep its monitored shell alive through --kill-after. Waiting
    # for just the immediate child loses grandchildren that ignored TERM.
    watch = """
timer=$PPID
exec 3<&0
"${SHELL:-/bin/sh}" "$1" "$2" </dev/null 3<&- &
child=$!
trap 'while :; do sleep 2; done' TERM
(read -r line <&3 || kill -TERM "$timer") &
watcher=$!
wait "$child"
status=$?
kill "$watcher" 2>/dev/null
exit "$status"
"""
    # Some hosts (including macOS) do not ship GNU timeout.
    supervisor = """
import os, select, signal, subprocess, sys, time
command = sys.argv[1]
timeout = float(sys.argv[2])
stopping = False
def stop(_signal, _frame):
    global stopping
    stopping = True
signal.signal(signal.SIGHUP, stop)
signal.signal(signal.SIGTERM, stop)
child = subprocess.Popen([os.environ.get("SHELL") or "/bin/sh", "-lc" if timeout > 0 else "-c", command],
                         stdin=subprocess.DEVNULL, start_new_session=True)
deadline = time.monotonic() + timeout if timeout > 0 else None
timed_out = False
while child.poll() is None and not stopping:
    ready, _, _ = select.select([sys.stdin.buffer], [], [], 0.1)
    if ready and not os.read(sys.stdin.fileno(), 4096):
        stopping = True
    if deadline is not None and time.monotonic() >= deadline:
        timed_out = True
        stopping = True
if stopping and child.returncode is None:
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    time.sleep(0.5)
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    child.wait()
    sys.exit(124 if timed_out else 1)
sys.exit(child.returncode if child.returncode >= 0 else 128 - child.returncode)
"""
    shell_flag = "-lc" if timeout_seconds > 0 else "-c"
    return (
        f"set -- {shlex.quote(command)}; "
        'case "$(timeout --version 2>/dev/null)" in *"GNU coreutils"*) '
        f'exec timeout --signal=TERM --kill-after=1s {float(timeout_seconds)}s sh -c {shlex.quote(watch)} _ {shell_flag} "$1" ;; '
        f'*) exec python3 -c {shlex.quote(supervisor)} "$1" {float(timeout_seconds)} ;; esac'
    )


def _wrap_command_with_timeout(command: str, timeout_seconds: int | float) -> str:
    """Wrap a remote command so the server terminates it after the deadline.

    Paramiko channel timeouts only limit the client-side wait. For long-running
    commands like journalctl, we also need a server-side timeout so the remote
    process is not left running after the client disconnects.
    """
    if timeout_seconds <= 0:
        return command

    quoted_command = shlex.quote(command)
    # We use a trap to forward the TERM signal to the child command process.
    # Without this, `timeout` kills only the shell, leaving long-running
    # descendants (like docker events) orphaned holding resources.
    return (
        'command_shell="${SHELL:-/bin/sh}"; '
        "if command -v timeout >/dev/null 2>&1; then "
        f'timeout --signal=TERM --kill-after=5s {int(timeout_seconds)}s "$command_shell" -lc \'eval "$1" & child=$!; trap "kill -TERM $child 2>/dev/null" TERM INT EXIT; wait $child\' _ {quoted_command}; '
        f'else "$command_shell" -lc {quoted_command}; fi'
    )


def build_powershell_working_directory_command(working_directory: str, command: str) -> str:
    """Prepend a literal PowerShell location change for a browser-style path.

    This selects an execution location only; it does not sandbox the command.
    ``Set-Location`` fails before the command runs when the path is missing.
    """
    path = (working_directory or "").strip()
    if "\x00" in path:
        raise ValueError("Windows working directory contains a null byte")
    if path.startswith("//"):
        unc_parts = path[2:].split("/")
        if len(unc_parts) < 2 or not unc_parts[0] or not unc_parts[1]:
            raise ValueError("Windows UNC working directory must include server and share")
        native_path = "\\\\" + path[2:].replace("/", "\\")
    else:
        if not re.fullmatch(r"/[A-Za-z]:(?:/[^\\:*?\"<>|]*)*/*", path):
            raise ValueError("Windows working directory must use /C:/... or //server/share notation")
        native_path = path[1:].replace("/", "\\")
        if re.fullmatch(r"[A-Za-z]:", native_path):
            native_path += "\\"
    escaped_path = re.sub(r"['\u2018\u2019\u201a\u201b]", lambda match: match.group(0) * 2, native_path)
    return f"$ErrorActionPreference = 'Stop'; Set-Location -LiteralPath '{escaped_path}'; {command}"


def _encode_powershell_payload(command: str) -> str:
    """Encode the user payload separately so the SSH command stays short."""
    payload = f"""[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$ErrorActionPreference = 'Continue'
$global:LASTEXITCODE = $null
$__ragtimeErrorCount = $Error.Count
$__ragtimePayloadState = [pscustomobject]@{{ Completed = $false; Success = $true; ExitCode = $null }}
try {{
    & {{
{command}
        $__ragtimePayloadState.Success = $?
        $__ragtimePayloadState.ExitCode = $LASTEXITCODE
        $__ragtimePayloadState.Completed = $true
    }}
}} catch {{
    [Console]::Error.WriteLine($_)
    exit 1
}}
if ($Error.Count -gt $__ragtimeErrorCount) {{ exit 1 }}
if ($__ragtimePayloadState.Completed -and -not $__ragtimePayloadState.Success) {{
    if ($null -ne $__ragtimePayloadState.ExitCode) {{ exit $__ragtimePayloadState.ExitCode }}
    exit 1
}}
if (-not $__ragtimePayloadState.Completed -and $null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}
exit 0
"""
    return base64.b64encode(payload.encode("utf-16le")).decode("ascii")


def _wrap_powershell_command(timeout_seconds: int | float, *, supervise_disconnect: bool = False) -> str:
    """Run an encoded PowerShell payload beneath a deadline-owning supervisor.

    The outer process relays stdin/stdout/stderr, kills the child process tree
    on Windows, and emits an explicit timeout sentinel. A native exit code of
    124 is therefore never mistaken for a timeout.
    """
    timeout_value = max(0.0, float(timeout_seconds))
    timeout_literal = str(int(timeout_value)) if timeout_value.is_integer() else str(timeout_value)
    # Windows PowerShell's async ConsoleStream reader can stall on OpenSSH pipes
    # once stdin exceeds the pipe buffer. Keep the synchronous reader in its own
    # runspace so the supervisor can still enforce the deadline.
    # Read the child's payload without buffering past its newline: native commands
    # must receive the remaining stdin, and payloads must not hit CreateProcess's
    # command-line length limit.
    child_bootstrap = (
        "$s = [Console]::OpenStandardInput(); $b = [Text.StringBuilder]::new(); "
        "while (($c = $s.ReadByte()) -ge 0 -and $c -ne 10) { [void]$b.Append([char]$c) }; "
        "& ([scriptblock]::Create([Text.Encoding]::Unicode.GetString([Convert]::FromBase64String($b.ToString()))))"
    )
    # With no forwarded input the payload ends at the newline. Reserve the
    # remaining open pipe for disconnect detection while the child runs.
    read_method = "ReadLine" if supervise_disconnect else "ReadToEnd"
    prepare_input = """$parts = $text -split "`n", 2
$payload = $parts[0].TrimEnd([char]13)
$stdinPayload = if ($parts.Length -gt 1) { $parts[1] } else { '' }"""
    if supervise_disconnect:
        prepare_input = """$payload = $text
$stdinPayload = ''
$watch = [PowerShell]::Create().AddScript('[Console]::In.ReadToEnd()')
$closed = $watch.BeginInvoke()"""
    stop_condition = "$deadline -and [DateTime]::UtcNow -ge $deadline"
    if supervise_disconnect:
        stop_condition = f"$closed.IsCompleted -or ({stop_condition})"
    script = f"""$ErrorActionPreference = 'Stop'
$utf8NoBom = [Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $utf8NoBom
[Console]::OutputEncoding = $utf8NoBom
$OutputEncoding = $utf8NoBom
$deadlineSeconds = {timeout_literal}
$deadline = if ($deadlineSeconds -gt 0) {{ [DateTime]::UtcNow.AddSeconds($deadlineSeconds) }} else {{ $null }}
$reader = [PowerShell]::Create().AddScript('[Console]::In.{read_method}()')
$read = $reader.BeginInvoke()
while (-not $read.IsCompleted) {{
    if ($deadline -and [DateTime]::UtcNow -ge $deadline) {{ [Console]::Error.WriteLine('{POWERSHELL_TIMEOUT_SENTINEL}'); [Environment]::Exit(1) }}
    [Threading.Thread]::Sleep(25)
}}
$text = [string]$reader.EndInvoke($read)[0]
$reader.Dispose()
{prepare_input}
if ([string]::IsNullOrWhiteSpace($payload)) {{ [Console]::Error.WriteLine('Missing PowerShell payload'); exit 1 }}
$info = [System.Diagnostics.ProcessStartInfo]::new()
$info.FileName = 'powershell.exe'
$info.Arguments = '-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "{child_bootstrap}"'
$info.UseShellExecute = $false
$info.RedirectStandardInput = $true
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
$info.StandardOutputEncoding = $utf8NoBom
$info.StandardErrorEncoding = $utf8NoBom
if ($deadline -and [DateTime]::UtcNow -ge $deadline) {{ [Console]::Error.WriteLine('{POWERSHELL_TIMEOUT_SENTINEL}'); exit 1 }}
$child = [System.Diagnostics.Process]::new()
$child.StartInfo = $info
[void]$child.Start()
$stdoutTask = $child.StandardOutput.ReadToEndAsync()
$stderrTask = $child.StandardError.ReadToEndAsync()
$stdinPayload = $payload + "`n" + $stdinPayload
$stdinBytes = $utf8NoBom.GetBytes($stdinPayload)
$stdinStream = $child.StandardInput.BaseStream
$stdinStream.Write($stdinBytes, 0, $stdinBytes.Length)
$stdinStream.Flush()
$child.StandardInput.Close()
$timedOut = $false
while (-not $child.HasExited) {{
    if ({stop_condition}) {{
        $timedOut = $true
        break
    }}
    Start-Sleep -Milliseconds 25
}}
if ($timedOut) {{
    if ($env:OS -eq 'Windows_NT') {{
        & "$env:SystemRoot\\System32\\taskkill.exe" /PID $child.Id /T /F 2>$null
    }} elseif (-not $child.HasExited) {{
        try {{ $child.Kill($true) }} catch {{ $child.Kill() }}
    }}
    $child.WaitForExit()
}}
[System.Threading.Tasks.Task]::WaitAll(@($stdoutTask, $stderrTask))
[Console]::Out.Write($stdoutTask.Result)
[Console]::Error.Write($stderrTask.Result)
if ($timedOut) {{
    [Console]::Error.WriteLine('{POWERSHELL_TIMEOUT_SENTINEL}')
    exit 1
}}
{"[Environment]::Exit($child.ExitCode)" if supervise_disconnect else "exit $child.ExitCode"}
"""
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    return f"powershell.exe -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand {encoded}"


def execute_ssh_command(
    config: SSHConfig,
    command: str,
    input_data: Optional[str] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
    on_client_created: Optional[Callable[[paramiko.SSHClient], None]] = None,
    supervise_disconnect: bool = False,
) -> SSHResult:
    """
    Execute a command over SSH.

    Args:
        config: SSH connection configuration
        command: Command to execute on remote host
        input_data: Optional data to send to command's stdin

    Returns:
        SSHResult with stdout, stderr, exit_code, and success flag
    """
    config.validate()
    client = None
    command_deadline_timer = None
    total_timeout = config.total_timeout or (config.timeout if supervise_disconnect else None)
    deadline = time.monotonic() + total_timeout if total_timeout and total_timeout > 0 else None

    def remaining_timeout() -> float:
        if deadline is None:
            return float(config.timeout)
        return deadline - time.monotonic()

    def check_deadline() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TimeoutError("SSH command cancelled")
        if deadline is not None and time.monotonic() >= deadline:
            raise socket.timeout("SSH total deadline expired")

    def bounded_timeout() -> float:
        check_deadline()
        if deadline is None:
            return float(config.timeout)
        remaining = remaining_timeout()
        return min(float(config.timeout), remaining) if config.timeout > 0 else remaining

    try:
        check_deadline()
        connection_config = replace(config, timeout=bounded_timeout(), total_timeout=remaining_timeout()) if deadline is not None else config
        create_kwargs: dict[str, Any] = {}
        if cancel_event is not None:
            create_kwargs["cancel_event"] = cancel_event
        if on_client_created is not None:
            create_kwargs["on_client_created"] = on_client_created
        client = _create_ssh_client(connection_config, **create_kwargs)
        check_deadline()

        command_config = replace(config, timeout=bounded_timeout()) if deadline is not None else config
        if deadline is not None:
            command_deadline_timer = threading.Timer(remaining_timeout(), client.close)
            command_deadline_timer.daemon = True
            command_deadline_timer.start()

        powershell_payload = _encode_powershell_payload(command) if command_config.shell == "powershell" else None
        keep_stdin_open = supervise_disconnect and input_data is None
        if powershell_payload:
            wrapped_command = _wrap_powershell_command(command_config.timeout, supervise_disconnect=keep_stdin_open)
        elif keep_stdin_open:
            wrapped_command = _wrap_posix_disconnect_supervisor(command, command_config.timeout)
        else:
            wrapped_command = _wrap_command_with_timeout(command, command_config.timeout)

        # Execute command
        exec_timeout = bounded_timeout()
        stdin, stdout, stderr = client.exec_command(wrapped_command, timeout=exec_timeout if exec_timeout > 0 else None)
        check_deadline()

        # The regular supervisor forwards EOF to the child. A supervised HTTP
        # call keeps this channel open and gives the child its own immediate EOF.
        if powershell_payload:
            check_deadline()
            if deadline is not None:
                stdin.channel.settimeout(remaining_timeout())
            stdin.write(f"{powershell_payload}\n")
        if input_data:
            check_deadline()
            if deadline is not None:
                stdin.channel.settimeout(remaining_timeout())
            stdin.write(input_data)
        check_deadline()
        if not keep_stdin_open:
            stdin.channel.shutdown_write()

        # Read output with total timeout
        channel = stdout.channel
        start_time = time.monotonic() if deadline is not None else time.time()
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        timed_out = False

        while True:
            if cancel_event is not None and cancel_event.is_set():
                channel.close()
                return _error_result("SSH command cancelled")
            # check timeout
            timeout_reached = deadline is not None and time.monotonic() >= deadline
            timeout_reached = bool(timeout_reached or (deadline is None and command_config.timeout and time.time() - start_time > command_config.timeout))
            if timeout_reached:
                logger.warning(f"SSH command execution timed out after {command_config.timeout}s")
                timed_out = True
                channel.close()
                break

            if channel.exit_status_ready():
                break

            # Check for data; the cap is enforced after every receive
            if channel.recv_ready():
                stdout_chunks.append(channel.recv(4096))
                if _output_limit_exceeded(config.max_output_bytes, stdout_chunks, stderr_chunks):
                    return _close_on_output_limit(channel, config.max_output_bytes)

            if channel.recv_stderr_ready():
                stderr_chunks.append(channel.recv_stderr(4096))
                if _output_limit_exceeded(config.max_output_bytes, stdout_chunks, stderr_chunks):
                    return _close_on_output_limit(channel, config.max_output_bytes)

            # Small sleep to yield CPU and prevent tight loop
            time.sleep(min(0.1, max(0.0, remaining_timeout())) if deadline is not None else 0.1)

        # Drain any remaining buffered data
        if _drain_channel(channel, stdout_chunks, stderr_chunks, config.max_output_bytes):
            return _close_on_output_limit(channel, config.max_output_bytes)

        stdout_data = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        stderr_data = b"".join(stderr_chunks).decode("utf-8", errors="replace")

        # Filter out harmless stderr noise (e.g., tput warnings) at the source
        stderr_data = _filter_stderr_noise(stderr_data)

        exit_code = -1 if timed_out else channel.recv_exit_status()

        remote_timeout = command_config.shell == "posix" and exit_code in {124, 137}
        powershell_timeout = command_config.shell == "powershell" and POWERSHELL_TIMEOUT_SENTINEL in stderr_data
        if powershell_timeout:
            stderr_data = stderr_data.replace(POWERSHELL_TIMEOUT_SENTINEL, "").strip()
            exit_code = -1
        if timed_out or remote_timeout or powershell_timeout:
            timeout_msg = f"[Command execution timed out after {command_config.timeout} seconds]"
            if timeout_msg not in stderr_data:
                stderr_data = f"{stderr_data}\n{timeout_msg}" if stderr_data else timeout_msg

        return SSHResult(
            stdout=stdout_data,
            stderr=stderr_data,
            exit_code=exit_code,
            success=(exit_code == 0) and not timed_out and not remote_timeout and not powershell_timeout,
        )

    except paramiko.AuthenticationException as e:
        logger.error(f"SSH authentication failed: {e}")
        return _error_result(f"SSH authentication failed: {e}")
    except socket.timeout:
        if cancel_event is not None and cancel_event.is_set():
            return _error_result("SSH command cancelled")
        logger.error(f"SSH connection timed out after {config.timeout}s")
        return _error_result(f"SSH connection timed out after {config.timeout}s")
    except socket.error as e:
        logger.error(f"SSH connection error: {e}")
        return _error_result(f"SSH connection error: {e}")
    except Exception as e:
        logger.error(f"SSH error: {e}")
        return _error_result(f"SSH error: {e}")
    finally:
        if command_deadline_timer is not None:
            command_deadline_timer.cancel()
        if client:
            client.close()


def test_ssh_connection(
    config: SSHConfig,
    *,
    cancel_event: Optional[threading.Event] = None,
    on_client_created: Optional[Callable[[paramiko.SSHClient], None]] = None,
) -> SSHResult:
    """
    Test SSH connection with a simple command.

    Returns SSHResult with connection test output.
    """
    exec_kwargs: dict[str, Any] = {}
    if cancel_event is not None:
        exec_kwargs["cancel_event"] = cancel_event
    if on_client_created is not None:
        exec_kwargs["on_client_created"] = on_client_created
    return execute_ssh_command(config, "echo 'SSH connection successful'", **exec_kwargs)


def expand_env_vars_via_ssh(
    config: SSHConfig,
    command: str,
    *,
    cancel_event: Optional[threading.Event] = None,
    on_client_created: Optional[Callable[[paramiko.SSHClient], None]] = None,
    supervise_disconnect: bool = False,
) -> tuple[str, str | None]:
    """
    Expand environment variables in a command via SSH.

    Uses printf with the command to expand variables on the remote host,
    then returns the expanded command for validation.

    Args:
        config: SSH connection configuration
        command: Command containing env vars like $HOME, ${PATH}, etc.

    Returns:
        Tuple of (expanded_command, error_message). Error is None on success.
    """
    # Use printf %s to expand variables without executing the command
    # We wrap in single quotes and escape existing single quotes
    escaped_command = command.replace("'", "'\"'\"'")
    expand_cmd = f"printf '%s' '{escaped_command}'"

    kwargs: dict[str, Any] = {}
    if cancel_event is not None:
        kwargs["cancel_event"] = cancel_event
    if on_client_created is not None:
        kwargs["on_client_created"] = on_client_created
    if supervise_disconnect:
        kwargs["supervise_disconnect"] = True
    result = execute_ssh_command(config, expand_cmd, **kwargs)
    if not result.success:
        return command, f"Failed to expand environment variables: {result.stderr}"

    return result.stdout, None


def ssh_config_from_dict(config_dict: dict) -> SSHConfig:
    """
    Create SSHConfig from a connection config dictionary.

    Maps common field names from tool configs to SSHConfig fields.
    Handles both 'ssh_' prefixed and non-prefixed field names.
    """

    def get_field(name: str, default: object = None) -> object:
        """Get field with or without ssh_ prefix."""
        return config_dict.get(f"ssh_{name}") or config_dict.get(name, default)

    host = str(get_field("host", "") or "")
    user = str(get_field("user", "") or "")
    port_raw: Any = get_field("port", 22) or 22
    timeout_raw: Any = get_field("timeout", 30) or 30
    port = int(port_raw)
    timeout = int(timeout_raw)

    return SSHConfig(
        host=host,
        user=user,
        port=port,
        password=str(password) if (password := get_field("password")) else None,
        key_path=str(key_path) if (key_path := get_field("key_path")) else None,
        key_content=str(key_content) if (key_content := get_field("key_content")) else None,
        key_passphrase=str(key_passphrase) if (key_passphrase := get_field("key_passphrase")) else None,
        timeout=timeout,
        shell=str(get_field("shell", "posix") or "posix"),  # type: ignore[arg-type]
        host_keys=list(host_keys) if isinstance((host_keys := get_field("host_keys")), list) else None,
        pairing_id=str(pairing_id) if (pairing_id := get_field("pairing_id")) else None,
        transport=str(get_field("transport")) if get_field("transport") else None,  # type: ignore[arg-type]
    )


# =============================================================================
# SSH Tunnel Support
# =============================================================================


@dataclass
class SSHTunnelConfig:
    """Configuration for SSH tunnel to a database.

    The tunnel forwards a local port to a remote host:port as seen from the SSH server.
    This allows connecting to databases that are only accessible from the SSH server
    (e.g., localhost:3306 on a remote server).
    """

    # SSH connection settings
    ssh_host: str
    ssh_user: str
    ssh_port: int = 22
    ssh_password: Optional[str] = None
    ssh_key_path: Optional[str] = None
    ssh_key_content: Optional[str] = None
    ssh_key_passphrase: Optional[str] = None

    # Remote endpoint (as seen from SSH server)
    remote_host: str = "127.0.0.1"  # Usually localhost on the remote server
    remote_port: int = 3306  # Default MySQL port

    # Local binding
    local_port: int = 0  # 0 = auto-assign

    timeout: int = 30
    total_timeout: Optional[float] = None

    def to_ssh_config(self) -> SSHConfig:
        """Convert to SSHConfig for connection."""
        return SSHConfig(
            host=self.ssh_host,
            user=self.ssh_user,
            port=self.ssh_port,
            password=self.ssh_password,
            key_path=self.ssh_key_path,
            key_content=self.ssh_key_content,
            key_passphrase=self.ssh_key_passphrase,
            timeout=self.timeout,
            total_timeout=self.total_timeout,
        )

    def validate(self) -> None:
        """Validate tunnel configuration."""
        if not self.ssh_host:
            raise ValueError("SSH host is required for tunnel")
        if not self.ssh_user:
            raise ValueError("SSH user is required for tunnel")
        if not any([self.ssh_password, self.ssh_key_path, self.ssh_key_content]):
            raise ValueError("SSH authentication required: provide password, key_path, or key_content")


class SSHTunnel:
    """
    SSH tunnel manager for database connections.

    Usage:
        tunnel = SSHTunnel(config)
        with tunnel:
            # Connect to database at ('127.0.0.1', tunnel.local_port)
            conn = pymysql.connect(host='127.0.0.1', port=tunnel.local_port, ...)

    Or for async:
        tunnel = SSHTunnel(config)
        tunnel.start()
        try:
            # Use tunnel.local_port
        finally:
            tunnel.stop()
    """

    def __init__(self, config: SSHTunnelConfig):
        self.config = config
        self._client: Optional[paramiko.SSHClient] = None
        self._transport: Optional[paramiko.Transport] = None
        self._local_port: int = 0
        self._server_socket: Optional[socket.socket] = None
        self._forward_thread: Optional[threading.Thread] = None
        self._running = False
        self._connections: list = []

    @property
    def local_port(self) -> int:
        """Get the local port the tunnel is bound to."""
        return self._local_port

    @property
    def local_bind_address(self) -> tuple[str, int]:
        """Get the local bind address tuple."""
        return ("127.0.0.1", self._local_port)

    def start(
        self,
        *,
        cancel_event: Optional[threading.Event] = None,
        on_client_created: Optional[Callable[[paramiko.SSHClient], None]] = None,
    ) -> int:
        """
        Start the SSH tunnel.

        Returns:
            The local port number to connect to.
        """
        try:
            self.config.validate()
            if cancel_event is not None and cancel_event.is_set():
                raise TimeoutError("SSH tunnel startup cancelled")

            def _handle_client_created(client: paramiko.SSHClient) -> None:
                self._client = client
                if on_client_created is not None:
                    on_client_created(client)

            ssh_config = self.config.to_ssh_config()
            self._client = _create_ssh_client(ssh_config, on_client_created=_handle_client_created, cancel_event=cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                raise TimeoutError("SSH tunnel startup cancelled")
            self._transport = self._client.get_transport()
            if self._transport is None:
                raise RuntimeError("SSH transport is not available")

            # Create local server socket
            self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server_socket.bind(("127.0.0.1", self.config.local_port))
            self._server_socket.listen(5)
            self._server_socket.settimeout(1.0)  # For clean shutdown

            self._local_port = self._server_socket.getsockname()[1]
            self._running = True

            # Start forwarding thread
            self._forward_thread = threading.Thread(target=self._forward_loop, daemon=True)
            self._forward_thread.start()

            logger.info(f"SSH tunnel started: localhost:{self._local_port} -> {self.config.remote_host}:{self.config.remote_port} via {self.config.ssh_host}")

            return self._local_port
        except Exception:
            self.stop()
            raise

    def _forward_loop(self) -> None:
        """Accept connections and forward them through SSH."""
        while self._running:
            server_socket = self._server_socket
            transport = self._transport
            if server_socket is None or transport is None:
                return
            try:
                client_socket, addr = server_socket.accept()
                logger.debug(f"SSH tunnel connection from {addr}")

                # Open channel to remote host
                try:
                    channel = transport.open_channel(
                        "direct-tcpip",
                        (self.config.remote_host, self.config.remote_port),
                        addr,
                    )
                except Exception as e:
                    logger.error(f"Failed to open SSH channel: {e}")
                    client_socket.close()
                    continue

                if channel is None:
                    logger.error("SSH channel open returned None")
                    client_socket.close()
                    continue

                # Start bidirectional forwarding threads
                self._connections.append((client_socket, channel))

                t1 = threading.Thread(
                    target=self._forward_data,
                    args=(client_socket, channel, "local->remote"),
                    daemon=True,
                )
                t2 = threading.Thread(
                    target=self._forward_data,
                    args=(channel, client_socket, "remote->local"),
                    daemon=True,
                )
                t1.start()
                t2.start()

            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    logger.error(f"SSH tunnel accept error: {e}")
                break

    def _forward_data(self, src, dst, direction: str) -> None:
        """Forward data between sockets."""
        try:
            while self._running:
                try:
                    data = src.recv(4096)
                    if not data:
                        break
                    dst.sendall(data)
                except Exception:
                    break
        except Exception:
            pass
        finally:
            try:
                src.close()
            except Exception:
                pass
            try:
                dst.close()
            except Exception:
                pass

    def stop(self) -> None:
        """Stop the SSH tunnel."""
        self._running = False

        # Close all forwarded connections
        for client_socket, channel in self._connections:
            try:
                client_socket.close()
            except Exception:
                pass
            try:
                channel.close()
            except Exception:
                pass
        self._connections.clear()

        # Close server socket
        if self._server_socket:
            try:
                self._server_socket.close()
            except Exception:
                pass
            self._server_socket = None

        # Close SSH connection
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
            self._transport = None

        logger.debug("SSH tunnel stopped")

    def __enter__(self) -> "SSHTunnel":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.stop()


def start_bounded_ssh_tunnel(
    tunnel_cfg: SSHTunnelConfig,
    *,
    deadline: float,
    abort_controller: WorkerAbortController,
) -> tuple[SSHTunnel, int]:
    """Start an SSH tunnel within a shared deadline and abort controller."""
    if abort_controller.cancel_event.is_set():
        raise TimeoutError("SSH tunnel startup cancelled")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("SSH tunnel startup timed out")
    bounded_timeout = max(0.1, remaining)
    tunnel_cfg.timeout = max(1, min(tunnel_cfg.timeout, math.ceil(bounded_timeout)))
    tunnel_cfg.total_timeout = bounded_timeout
    tunnel = SSHTunnel(tunnel_cfg)
    local_port = tunnel.start(
        cancel_event=abort_controller.cancel_event,
        on_client_created=lambda client: abort_controller.register(client.close),
    )
    return tunnel, int(local_port)


def prepare_bounded_tunnel_endpoint(
    host: str,
    port: int,
    *,
    timeout: int,
    deadline: float,
    abort_controller: WorkerAbortController,
    ssh_tunnel_config: Optional[dict[str, Any]],
    default_remote_port: int,
) -> tuple[Optional[SSHTunnel], str, int, int]:
    """Start an optional bounded SSH tunnel and compute remaining DB connect timeout."""
    tunnel: Optional[SSHTunnel] = None
    actual_host = host
    actual_port = port
    try:
        if ssh_tunnel_config:
            tunnel_dict = dict(ssh_tunnel_config)
            tunnel_dict.setdefault("host", host)
            tunnel_dict.setdefault("port", port)
            tunnel_cfg = ssh_tunnel_config_from_dict(tunnel_dict, default_remote_port=default_remote_port)
            if tunnel_cfg:
                tunnel, local_port = start_bounded_ssh_tunnel(
                    tunnel_cfg,
                    deadline=deadline,
                    abort_controller=abort_controller,
                )
                actual_host = "127.0.0.1"
                actual_port = local_port
                logger.debug(f"SSH tunnel established: localhost:{local_port} -> {tunnel_cfg.remote_host}:{tunnel_cfg.remote_port}")
        if abort_controller.cancel_event.is_set():
            raise TimeoutError("Connection test cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Connection test timed out")
        db_timeout = max(1, min(timeout, math.ceil(remaining)))
        return tunnel, actual_host, actual_port, db_timeout
    except BaseException:
        if tunnel is not None:
            with contextlib.suppress(Exception):
                tunnel.stop()
        raise


# =============================================================================
# SSH File Sync (best-effort live sync for userspace mounts)
# =============================================================================


@dataclass
class SSHSyncResult:
    """Result of an SSH directory sync operation."""

    files_synced: int
    errors: list[str]
    success: bool
    backend_used: str = "rsync"
    notice: str | None = None


@dataclass
class SSHSyncPreviewResult:
    """Dry-run preview of a pending SSH directory sync."""

    sync_mode: SSHSyncMode
    delete_from_source_count: int
    delete_from_target_count: int
    delete_from_source_paths: list[str]
    delete_from_target_paths: list[str]
    state_fingerprint: str
    errors: list[str]
    success: bool
    backend_used: str = "paramiko"
    notice: str | None = None
    sample_limit: int = SSH_SYNC_PREVIEW_SAMPLE_LIMIT


def _normalize_sync_mode(sync_mode: str | None) -> SSHSyncMode:
    if sync_mode == "source_authoritative":
        return "source_authoritative"
    if sync_mode == "target_authoritative":
        return "target_authoritative"
    return "merge"


def _leaf_delete_directories(
    directories: set[str],
    files: set[str],
) -> list[str]:
    """Return only top-level directory deletions to avoid noisy nested lists."""
    if not directories:
        return []

    leaf_dirs: list[str] = []
    for directory in sorted(path for path in directories if path):
        directory_prefix = f"{directory}/"
        has_nested_dir = any(other != directory and other.startswith(directory_prefix) for other in directories)
        has_nested_file = any(path.startswith(directory_prefix) for path in files)
        if not has_nested_dir and not has_nested_file:
            leaf_dirs.append(f"{directory}/")
    return leaf_dirs


def _collect_delete_paths(
    files: set[str],
    directories: set[str],
) -> list[str]:
    delete_paths = sorted(files)
    delete_paths.extend(_leaf_delete_directories(directories, files))
    return delete_paths


def _preview_ssh_sync_from_metadata(
    remote_files: dict[str, tuple[int, int]],
    remote_dirs: set[str],
    local_files: dict[str, tuple[int, int]],
    local_dirs: set[str],
    *,
    sync_mode: SSHSyncMode,
    sample_limit: int,
    errors: list[str],
) -> SSHSyncPreviewResult:
    delete_from_source_paths: list[str] = []
    delete_from_target_paths: list[str] = []

    if sync_mode == "source_authoritative":
        delete_from_target_paths = _collect_delete_paths(
            set(local_files) - set(remote_files),
            local_dirs - remote_dirs,
        )
    elif sync_mode == "target_authoritative":
        delete_from_source_paths = _collect_delete_paths(
            set(remote_files) - set(local_files),
            remote_dirs - local_dirs,
        )

    fingerprint = build_tree_state_fingerprint(
        remote_files,
        remote_dirs,
        local_files,
        local_dirs,
    )
    return SSHSyncPreviewResult(
        sync_mode=sync_mode,
        delete_from_source_count=len(delete_from_source_paths),
        delete_from_target_count=len(delete_from_target_paths),
        delete_from_source_paths=delete_from_source_paths[:sample_limit],
        delete_from_target_paths=delete_from_target_paths[:sample_limit],
        state_fingerprint=fingerprint,
        errors=errors,
        success=len(errors) == 0,
        backend_used="paramiko",
        sample_limit=sample_limit,
    )


def _remote_join(root: str, relative_path: str) -> str:
    normalized_root = root.rstrip("/") or "/"
    if not relative_path:
        return normalized_root
    relative = relative_path.strip("/")
    return f"{normalized_root}/{relative}" if normalized_root != "/" else f"/{relative}"


def _scan_remote_tree(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    *,
    max_files: int,
    max_file_size_bytes: int,
) -> tuple[dict[str, tuple[int, int]], set[str], list[str]]:
    """Collect remote file metadata relative to *remote_root*."""
    errors: list[str] = []
    files: dict[str, tuple[int, int]] = {}
    directories: set[str] = {""}
    queue: deque[tuple[str, str]] = deque([(_remote_join(remote_root, ""), "")])

    while queue and len(files) < max_files:
        current_remote_dir, current_relative_dir = queue.popleft()
        try:
            entries = sftp.listdir_attr(current_remote_dir)
        except Exception as exc:
            errors.append(f"listdir {current_remote_dir}: {exc}")
            continue

        for entry in entries:
            if entry.filename in (".", ".."):
                continue
            child_relative = entry.filename if not current_relative_dir else f"{current_relative_dir}/{entry.filename}"
            child_remote = _remote_join(remote_root, child_relative)
            mode = entry.st_mode or 0
            if stat.S_ISDIR(mode):
                directories.add(child_relative)
                queue.append((child_remote, child_relative))
                continue
            if not stat.S_ISREG(mode):
                continue
            if (entry.st_size or 0) > max_file_size_bytes:
                continue
            files[child_relative] = (int(entry.st_size or 0), int(entry.st_mtime or 0))
            if len(files) >= max_files:
                break

    return files, directories, errors


def _scan_local_tree(
    local_root: _Path,
    *,
    max_files: int,
    max_file_size_bytes: int,
) -> tuple[dict[str, tuple[int, int]], set[str], list[str]]:
    """Collect local file metadata relative to *local_root*."""
    errors: list[str] = []
    files: dict[str, tuple[int, int]] = {}
    directories: set[str] = {""}

    if not local_root.exists():
        return files, directories, errors

    for root, _dirnames, filenames in _os.walk(str(local_root)):
        root_path = _Path(root)
        relative_dir = root_path.relative_to(local_root)
        relative_dir_str = "" if str(relative_dir) == "." else relative_dir.as_posix()
        directories.add(relative_dir_str)
        for filename in filenames:
            if len(files) >= max_files:
                return files, directories, errors
            local_file = root_path / filename
            relative_file = filename if not relative_dir_str else f"{relative_dir_str}/{filename}"
            try:
                stat_result = local_file.stat()
            except Exception as exc:
                errors.append(f"stat {local_file}: {exc}")
                continue
            if stat_result.st_size > max_file_size_bytes:
                continue
            files[relative_file] = (
                int(stat_result.st_size),
                int(stat_result.st_mtime),
            )

    return files, directories, errors


def _ensure_remote_directory(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    relative_dir: str,
    created_dirs: set[str],
) -> None:
    """Create *relative_dir* and its parents on the remote server if missing."""
    normalized_relative = relative_dir.strip("/")
    if normalized_relative in created_dirs:
        return
    current = ""
    for part in PurePosixPath(normalized_relative).parts:
        current = part if not current else f"{current}/{part}"
        if current in created_dirs:
            continue
        remote_dir = _remote_join(remote_root, current)
        try:
            sftp.stat(remote_dir)
        except IOError:
            sftp.mkdir(remote_dir)
        created_dirs.add(current)


def _set_local_mtime(path: _Path, mtime_seconds: int) -> None:
    timestamp = float(max(0, mtime_seconds))
    _os.utime(path, (timestamp, timestamp))


def _set_remote_mtime(
    sftp: paramiko.SFTPClient,
    remote_path: str,
    mtime_seconds: int,
) -> None:
    timestamp = int(max(0, mtime_seconds))
    sftp.utime(remote_path, (timestamp, timestamp))


def _download_sftp_file(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    local_root: _Path,
    relative_path: str,
    remote_mtime: int,
) -> None:
    remote_file = _remote_join(remote_root, relative_path)
    local_file = local_root / PurePosixPath(relative_path)
    local_file.parent.mkdir(parents=True, exist_ok=True)
    sftp.get(remote_file, str(local_file))
    _set_local_mtime(local_file, remote_mtime)


def _upload_sftp_file(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    local_root: _Path,
    relative_path: str,
    created_remote_dirs: set[str],
) -> None:
    local_file = local_root / PurePosixPath(relative_path)
    remote_file = _remote_join(remote_root, relative_path)
    remote_parent = PurePosixPath(relative_path).parent
    remote_parent_str = "" if str(remote_parent) == "." else remote_parent.as_posix()
    if remote_parent_str:
        _ensure_remote_directory(sftp, remote_root, remote_parent_str, created_remote_dirs)
    sftp.put(str(local_file), remote_file)
    _set_remote_mtime(sftp, remote_file, int(local_file.stat().st_mtime))


def _delete_remote_file(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    relative_path: str,
) -> None:
    sftp.remove(_remote_join(remote_root, relative_path))


def _delete_remote_directory(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    relative_dir: str,
) -> None:
    if not relative_dir:
        return
    sftp.rmdir(_remote_join(remote_root, relative_dir))


def _sync_ssh_directory_merge(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    local_root: _Path,
    *,
    max_files: int,
    max_file_size_bytes: int,
    progress_callback: SSHSyncProgressCallback | None = None,
) -> SSHSyncResult:
    """Bidirectional merge where newest mtime wins and nothing is deleted."""
    errors: list[str] = []
    files_synced = 0
    remote_files, remote_dirs, remote_errors = _scan_remote_tree(
        sftp,
        remote_root,
        max_files=max_files,
        max_file_size_bytes=max_file_size_bytes,
    )
    local_files, local_dirs, local_errors = _scan_local_tree(
        local_root,
        max_files=max_files,
        max_file_size_bytes=max_file_size_bytes,
    )
    errors.extend(remote_errors)
    errors.extend(local_errors)
    files_total = 0
    for relative_path in sorted(set(remote_files) | set(local_files)):
        remote_meta = remote_files.get(relative_path)
        local_meta = local_files.get(relative_path)
        if remote_meta is None or local_meta is None:
            files_total += 1
            continue
        remote_size, remote_mtime = remote_meta
        local_size, local_mtime = local_meta
        if remote_mtime != local_mtime or remote_size != local_size:
            files_total += 1
    if progress_callback:
        progress_callback(0, files_total, "Syncing SSH files")

    local_root.mkdir(parents=True, exist_ok=True)
    created_remote_dirs = set(remote_dirs)
    for relative_dir in sorted(remote_dirs - local_dirs):
        if relative_dir:
            (local_root / PurePosixPath(relative_dir)).mkdir(parents=True, exist_ok=True)
    for relative_dir in sorted(local_dirs - remote_dirs):
        if relative_dir:
            try:
                _ensure_remote_directory(sftp, remote_root, relative_dir, created_remote_dirs)
            except Exception as exc:
                errors.append(f"mkdir {relative_dir}: {exc}")

    for relative_path in sorted(set(remote_files) | set(local_files)):
        remote_meta = remote_files.get(relative_path)
        local_meta = local_files.get(relative_path)
        try:
            if remote_meta is None and local_meta is not None:
                _upload_sftp_file(
                    sftp,
                    remote_root,
                    local_root,
                    relative_path,
                    created_remote_dirs,
                )
                files_synced += 1
                if progress_callback:
                    progress_callback(files_synced, files_total, f"Uploaded {relative_path}")
                continue

            if local_meta is None and remote_meta is not None:
                _download_sftp_file(
                    sftp,
                    remote_root,
                    local_root,
                    relative_path,
                    remote_meta[1],
                )
                files_synced += 1
                if progress_callback:
                    progress_callback(files_synced, files_total, f"Downloaded {relative_path}")
                continue

            if remote_meta is None or local_meta is None:
                continue

            remote_size, remote_mtime = remote_meta
            local_size, local_mtime = local_meta
            if remote_mtime > local_mtime:
                _download_sftp_file(
                    sftp,
                    remote_root,
                    local_root,
                    relative_path,
                    remote_mtime,
                )
                files_synced += 1
            elif local_mtime > remote_mtime:
                _upload_sftp_file(
                    sftp,
                    remote_root,
                    local_root,
                    relative_path,
                    created_remote_dirs,
                )
                files_synced += 1
            elif remote_size != local_size:
                _download_sftp_file(
                    sftp,
                    remote_root,
                    local_root,
                    relative_path,
                    remote_mtime,
                )
                files_synced += 1
            if progress_callback:
                progress_callback(files_synced, files_total, f"Synced {relative_path}")
        except Exception as exc:
            errors.append(f"sync {relative_path}: {exc}")

    return SSHSyncResult(
        files_synced=files_synced,
        errors=errors,
        success=len(errors) == 0,
        backend_used="paramiko",
    )


def _sync_ssh_directory_delete(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    local_root: _Path,
    *,
    max_files: int,
    max_file_size_bytes: int,
    progress_callback: SSHSyncProgressCallback | None = None,
) -> SSHSyncResult:
    """Remote-wins sync that deletes local files absent on the remote."""
    local_root.parent.mkdir(parents=True, exist_ok=True)
    temp_root = local_root.parent / (f".{local_root.name}.sync-{_os.getpid()}-{threading.get_ident()}-{int(time.time() * 1000)}")
    if temp_root.exists():
        shutil.rmtree(temp_root, ignore_errors=True)
    temp_root.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    files_synced = 0
    try:
        remote_files, remote_dirs, remote_errors = _scan_remote_tree(
            sftp,
            remote_root,
            max_files=max_files,
            max_file_size_bytes=max_file_size_bytes,
        )
        errors.extend(remote_errors)
        files_total = len(remote_files)
        if progress_callback:
            progress_callback(0, files_total, "Downloading SSH files")

        for relative_dir in sorted(remote_dirs):
            if relative_dir:
                (temp_root / PurePosixPath(relative_dir)).mkdir(parents=True, exist_ok=True)

        for relative_path, (_size, remote_mtime) in sorted(remote_files.items()):
            try:
                _download_sftp_file(
                    sftp,
                    remote_root,
                    temp_root,
                    relative_path,
                    remote_mtime,
                )
                files_synced += 1
                if progress_callback:
                    progress_callback(files_synced, files_total, f"Downloaded {relative_path}")
            except Exception as exc:
                errors.append(f"get {_remote_join(remote_root, relative_path)}: {exc}")

        if local_root.is_symlink() or local_root.is_file():
            local_root.unlink(missing_ok=True)
        elif local_root.exists():
            shutil.rmtree(local_root)
        temp_root.replace(local_root)
    except Exception as exc:
        errors.append(f"SSH sync error: {exc}")
    finally:
        if temp_root.exists():
            shutil.rmtree(temp_root, ignore_errors=True)

    return SSHSyncResult(
        files_synced=files_synced,
        errors=errors,
        success=len(errors) == 0,
        backend_used="paramiko",
    )


def _sync_ssh_directory_target_authoritative(
    sftp: paramiko.SFTPClient,
    remote_root: str,
    local_root: _Path,
    *,
    max_files: int,
    max_file_size_bytes: int,
    progress_callback: SSHSyncProgressCallback | None = None,
) -> SSHSyncResult:
    """Target-wins sync that deletes remote files absent on the local target."""
    errors: list[str] = []
    files_synced = 0
    remote_files, remote_dirs, remote_errors = _scan_remote_tree(
        sftp,
        remote_root,
        max_files=max_files,
        max_file_size_bytes=max_file_size_bytes,
    )
    local_files, local_dirs, local_errors = _scan_local_tree(
        local_root,
        max_files=max_files,
        max_file_size_bytes=max_file_size_bytes,
    )
    errors.extend(remote_errors)
    errors.extend(local_errors)
    files_total = (
        sum(1 for relative_path in local_files if remote_files.get(relative_path) != local_files[relative_path])
        + len(set(remote_files) - set(local_files))
        + len([path for path in remote_dirs - local_dirs if path])
    )
    if progress_callback:
        progress_callback(0, files_total, "Uploading SSH files")

    local_root.mkdir(parents=True, exist_ok=True)
    created_remote_dirs = set(remote_dirs)

    for relative_dir in sorted(local_dirs - remote_dirs):
        if not relative_dir:
            continue
        try:
            _ensure_remote_directory(
                sftp,
                remote_root,
                relative_dir,
                created_remote_dirs,
            )
        except Exception as exc:
            errors.append(f"mkdir {relative_dir}: {exc}")

    for relative_path in sorted(local_files):
        local_meta = local_files.get(relative_path)
        remote_meta = remote_files.get(relative_path)
        if local_meta is None:
            continue
        try:
            if remote_meta is None or remote_meta != local_meta:
                _upload_sftp_file(
                    sftp,
                    remote_root,
                    local_root,
                    relative_path,
                    created_remote_dirs,
                )
                files_synced += 1
                if progress_callback:
                    progress_callback(files_synced, files_total, f"Uploaded {relative_path}")
        except Exception as exc:
            errors.append(f"sync {relative_path}: {exc}")

    for relative_path in sorted(set(remote_files) - set(local_files)):
        try:
            _delete_remote_file(sftp, remote_root, relative_path)
            files_synced += 1
            if progress_callback:
                progress_callback(files_synced, files_total, f"Deleted {relative_path}")
        except Exception as exc:
            errors.append(f"delete {relative_path}: {exc}")

    remote_only_dirs = sorted(
        (path for path in remote_dirs - local_dirs if path),
        key=lambda path: (path.count("/"), path),
        reverse=True,
    )
    for relative_dir in remote_only_dirs:
        try:
            _delete_remote_directory(sftp, remote_root, relative_dir)
            files_synced += 1
            if progress_callback:
                progress_callback(files_synced, files_total, f"Deleted {relative_dir}")
        except Exception as exc:
            errors.append(f"rmdir {relative_dir}: {exc}")

    return SSHSyncResult(
        files_synced=files_synced,
        errors=errors,
        success=len(errors) == 0,
        backend_used="paramiko",
    )


def preview_ssh_directory_sync(
    config: SSHConfig,
    remote_path: str,
    local_path: str,
    *,
    sync_mode: SSHSyncMode = "merge",
    sample_limit: int = SSH_SYNC_PREVIEW_SAMPLE_LIMIT,
    max_files: int = 5000,
    max_file_size_bytes: int = 50 * 1024 * 1024,
) -> SSHSyncPreviewResult:
    """Preview destructive changes for an SSH directory sync using shared metadata scans."""
    config.validate()
    local_root = _Path(local_path)
    client: Optional[paramiko.SSHClient] = None
    sftp: Optional[paramiko.SFTPClient] = None
    normalized_mode = _normalize_sync_mode(sync_mode)

    try:
        client = _create_ssh_client(config)
        sftp = client.open_sftp()
        remote_files, remote_dirs, remote_errors = _scan_remote_tree(
            sftp,
            remote_path,
            max_files=max_files,
            max_file_size_bytes=max_file_size_bytes,
        )
        local_files, local_dirs, local_errors = _scan_local_tree(
            local_root,
            max_files=max_files,
            max_file_size_bytes=max_file_size_bytes,
        )
        return _preview_ssh_sync_from_metadata(
            remote_files,
            remote_dirs,
            local_files,
            local_dirs,
            sync_mode=normalized_mode,
            sample_limit=max(1, sample_limit),
            errors=[*remote_errors, *local_errors],
        )
    except paramiko.AuthenticationException as exc:
        return SSHSyncPreviewResult(
            sync_mode=normalized_mode,
            delete_from_source_count=0,
            delete_from_target_count=0,
            delete_from_source_paths=[],
            delete_from_target_paths=[],
            state_fingerprint="",
            errors=[f"SSH auth failed: {exc}"],
            success=False,
        )
    except Exception as exc:
        return SSHSyncPreviewResult(
            sync_mode=normalized_mode,
            delete_from_source_count=0,
            delete_from_target_count=0,
            delete_from_source_paths=[],
            delete_from_target_paths=[],
            state_fingerprint="",
            errors=[f"SSH sync preview error: {exc}"],
            success=False,
        )
    finally:
        if sftp:
            sftp.close()
        if client:
            client.close()


def is_rsync_missing_error(output: str | None) -> bool:
    """Return True when stderr/stdout clearly shows remote rsync is unavailable."""
    normalized = (output or "").lower()
    if not normalized:
        return False
    patterns = (
        "rsync: command not found",
        "rsync: not found",
        "bash: rsync: command not found",
        "sh: 1: rsync: not found",
        "remote command not found",
    )
    return any(pattern in normalized for pattern in patterns)


def check_remote_rsync_available(config: SSHConfig) -> tuple[bool | None, str | None]:
    """Check whether the remote SSH endpoint has an rsync binary available.

    Returns ``(True, None)`` when rsync is available, ``(False, message)`` when
    the remote explicitly lacks rsync, and ``(None, message)`` when the probe
    could not be completed because the SSH command itself failed.
    """
    config.validate()
    temp_key_file: str | None = None
    temp_dir: str | None = None
    askpass_path: str | None = None
    ssh_wrapper_path: str | None = None

    try:
        temp_dir = tempfile.mkdtemp(prefix="ragtime_rsync_probe_")

        if config.key_content:
            temp_key_file = _os.path.join(temp_dir, "id_rsa")
            with open(temp_key_file, "w", encoding="utf-8") as fh:
                fh.write(config.key_content)
                if not config.key_content.endswith("\n"):
                    fh.write("\n")
            _os.chmod(temp_key_file, 0o600)

        ssh_args = _build_rsync_ssh_cmd(config, temp_key_path=temp_key_file)
        if config.password or config.key_passphrase:
            askpass_path = _write_rsync_askpass_script(temp_dir)
        ssh_wrapper_path = _write_rsync_ssh_wrapper(
            ssh_args,
            askpass_path=askpass_path,
            temp_dir=temp_dir,
        )

        env = _os.environ.copy()
        if config.password:
            env["RAGTIME_SSH_PASSWORD"] = config.password
        if config.key_passphrase:
            env["RAGTIME_SSH_KEY_PASSPHRASE"] = config.key_passphrase

        remote_command = (
            'env PATH="$PATH:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" '
            "sh -lc 'if command -v rsync >/dev/null 2>&1 "
            "|| [ -x /usr/local/bin/rsync ] "
            "|| [ -x /usr/bin/rsync ] "
            "|| [ -x /bin/rsync ]; "
            "then printf __RAGTIME_RSYNC_AVAILABLE__; "
            "else printf __RAGTIME_RSYNC_MISSING__; fi'"
        )
        proc = subprocess.run(
            [ssh_wrapper_path, f"{config.user}@{config.host}", remote_command],
            capture_output=True,
            text=True,
            timeout=config.timeout,
            env=env,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        stdout_data = (proc.stdout or "").strip()
        stderr_data = _filter_stderr_noise(proc.stderr or "").strip()

        if proc.returncode != 0:
            error_msg = stderr_data or stdout_data or "Failed to check remote rsync availability"
            return None, error_msg

        if "__RAGTIME_RSYNC_AVAILABLE__" in stdout_data:
            return True, None
        if "__RAGTIME_RSYNC_MISSING__" in stdout_data:
            return False, "Remote server does not have rsync installed"
        return None, stdout_data or stderr_data or "Unexpected response while checking remote rsync availability"
    except subprocess.TimeoutExpired:
        return None, f"Timed out checking remote rsync availability after {config.timeout}s"
    except Exception as exc:
        return None, f"Failed to check remote rsync availability: {exc}"
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


def sync_ssh_directory(
    config: SSHConfig,
    remote_path: str,
    local_path: str,
    *,
    max_files: int = 5000,
    max_file_size_bytes: int = 50 * 1024 * 1024,
    sync_mode: SSHSyncMode = "merge",
    progress_callback: SSHSyncProgressCallback | None = None,
) -> SSHSyncResult:
    """Sync a remote directory to a local path via Paramiko/SFTP.

    This is the built-in fallback for SSH mounts when the remote server does
    not have ``rsync`` installed. It mirrors the userspace rsync semantics:
    - ``merge``: two-way merge where newest mtime wins
    - ``source_authoritative``: remote wins and local-only files are deleted
    - ``target_authoritative``: local cache wins and remote-only files are deleted
    """
    config.validate()
    local_root = _Path(local_path)
    client: Optional[paramiko.SSHClient] = None
    sftp: Optional[paramiko.SFTPClient] = None
    normalized_mode = _normalize_sync_mode(sync_mode)

    try:
        client = _create_ssh_client(config)
        sftp = client.open_sftp()
        if normalized_mode == "source_authoritative":
            result = _sync_ssh_directory_delete(
                sftp,
                remote_path,
                local_root,
                max_files=max_files,
                max_file_size_bytes=max_file_size_bytes,
                progress_callback=progress_callback,
            )
        elif normalized_mode == "target_authoritative":
            result = _sync_ssh_directory_target_authoritative(
                sftp,
                remote_path,
                local_root,
                max_files=max_files,
                max_file_size_bytes=max_file_size_bytes,
                progress_callback=progress_callback,
            )
        else:
            result = _sync_ssh_directory_merge(
                sftp,
                remote_path,
                local_root,
                max_files=max_files,
                max_file_size_bytes=max_file_size_bytes,
                progress_callback=progress_callback,
            )
        return result
    except paramiko.AuthenticationException as exc:
        return SSHSyncResult(
            files_synced=0,
            errors=[f"SSH auth failed: {exc}"],
            success=False,
            backend_used="paramiko",
        )
    except Exception as exc:
        return SSHSyncResult(
            files_synced=0,
            errors=[f"SSH sync error: {exc}"],
            success=False,
            backend_used="paramiko",
        )
    finally:
        if sftp:
            sftp.close()
        if client:
            client.close()


# =============================================================================
# Rsync-based SSH file sync
# =============================================================================


def _build_rsync_ssh_cmd(
    config: SSHConfig,
    *,
    temp_key_path: str | None = None,
) -> list[str]:
    """Build SSH command arguments for rsync transport.

    This mirrors Ragtime's Paramiko behavior as closely as OpenSSH allows:
    - password-only auth
    - key file or key content auth
    - encrypted keys via key passphrase
    - key plus password fallback / second factor
    """
    parts = [
        "ssh",
        "-F",
        "/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
    ]
    if config.port and config.port != 22:
        parts.extend(["-p", str(config.port)])
    key = temp_key_path or config.key_path
    if key:
        parts.extend(["-i", key])
        parts.extend(["-o", "IdentitiesOnly=yes"])
    if config.timeout:
        parts.extend(["-o", f"ConnectTimeout={max(1, int(config.timeout))}"])

    if key and config.password:
        parts.extend(
            [
                "-o",
                "PreferredAuthentications=publickey,keyboard-interactive,password",
                "-o",
                "PasswordAuthentication=yes",
                "-o",
                "KbdInteractiveAuthentication=yes",
                "-o",
                "NumberOfPasswordPrompts=3",
            ]
        )
    elif key:
        parts.extend(
            [
                "-o",
                "PreferredAuthentications=publickey",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "KbdInteractiveAuthentication=no",
            ]
        )
    else:
        parts.extend(
            [
                "-o",
                "PreferredAuthentications=keyboard-interactive,password",
                "-o",
                "PubkeyAuthentication=no",
                "-o",
                "PasswordAuthentication=yes",
                "-o",
                "KbdInteractiveAuthentication=yes",
                "-o",
                "NumberOfPasswordPrompts=3",
            ]
        )

    return parts


def _write_rsync_askpass_script(temp_dir: str) -> str:
    """Create an askpass helper that serves key passphrases and passwords."""
    script_path = _os.path.join(temp_dir, "ssh-askpass.py")
    script = """#!/usr/bin/env python3
import os
import sys

prompt = " ".join(sys.argv[1:]).lower()
password = os.environ.get("RAGTIME_SSH_PASSWORD", "")
passphrase = os.environ.get("RAGTIME_SSH_KEY_PASSPHRASE", "")

if "passphrase" in prompt:
    value = passphrase
elif "password" in prompt or "verification code" in prompt:
    value = password or passphrase
else:
    value = passphrase or password

sys.stdout.write(value)
sys.stdout.write("\\n")
"""
    with open(script_path, "w", encoding="utf-8") as handle:
        handle.write(script)
    _os.chmod(script_path, 0o700)
    return script_path


def _write_rsync_ssh_wrapper(
    ssh_args: list[str],
    *,
    askpass_path: str | None,
    temp_dir: str,
) -> str:
    """Create a wrapper script for rsync's ``-e`` transport command."""
    wrapper_path = _os.path.join(temp_dir, "ssh-wrapper.sh")
    quoted_ssh = " ".join(shlex.quote(part) for part in ssh_args)
    script_lines = ["#!/bin/sh", "set -eu"]
    if askpass_path:
        script_lines.extend(
            [
                'export DISPLAY="${DISPLAY:-:0}"',
                f"export SSH_ASKPASS={shlex.quote(askpass_path)}",
                'export SSH_ASKPASS_REQUIRE="force"',
            ]
        )
    # Keep stdin attached so rsync can stream its protocol over the SSH transport.
    script_lines.append(f'exec {quoted_ssh} "$@"')
    with open(wrapper_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(script_lines) + "\n")
    _os.chmod(wrapper_path, 0o700)
    return wrapper_path


def rsync_ssh_directory(
    config: SSHConfig,
    remote_path: str,
    local_path: str,
    *,
    sync_mode: SSHSyncMode = "merge",
    timeout_seconds: int = 300,
    progress_callback: SSHSyncProgressCallback | None = None,
) -> SSHSyncResult:
    """Sync a remote directory to a local path using the ``rsync`` binary over SSH.

    Supported modes:
    - ``merge``: bidirectional newest-mtime-wins merge via pull + update push
    - ``source_authoritative``: remote -> local with ``--delete``
    - ``target_authoritative``: local -> remote with ``--delete``

    Returns:
        SSHSyncResult with a best-effort ``files_synced`` count.
    """
    config.validate()
    local_root = _Path(local_path)
    local_root.mkdir(parents=True, exist_ok=True)
    normalized_mode = _normalize_sync_mode(sync_mode)

    normalized_remote = remote_path.rstrip("/") + "/"
    remote_spec = f"{config.user}@{config.host}:{normalized_remote}"

    errors: list[str] = []
    files_synced = 0
    if progress_callback:
        progress_callback(0, None, "Starting rsync")
    temp_key_file: str | None = None
    temp_dir: str | None = None
    askpass_path: str | None = None
    ssh_wrapper_path: str | None = None

    try:
        temp_dir = tempfile.mkdtemp(prefix="ragtime_rsync_")

        # If auth is key_content, write it to a secure temp file.
        if config.key_content:
            temp_key_file = _os.path.join(temp_dir, "id_rsa")
            with open(temp_key_file, "w", encoding="utf-8") as fh:
                fh.write(config.key_content)
                if not config.key_content.endswith("\n"):
                    fh.write("\n")
            _os.chmod(temp_key_file, 0o600)

        ssh_args = _build_rsync_ssh_cmd(config, temp_key_path=temp_key_file)
        if config.password or config.key_passphrase:
            askpass_path = _write_rsync_askpass_script(temp_dir)
        ssh_wrapper_path = _write_rsync_ssh_wrapper(
            ssh_args,
            askpass_path=askpass_path,
            temp_dir=temp_dir,
        )

        # Base rsync flags: archive mode, compress, partial (resume),
        # itemize changes (for counting transferred files).
        base_flags = [
            "-az",
            "--partial",
            "--itemize-changes",
            "--timeout=60",
        ]

        def _run_rsync(args: list[str]) -> tuple[int, str, str]:
            """Execute rsync with the generated SSH wrapper."""
            cmd: list[str] = []
            env = _os.environ.copy()
            if config.password:
                env["RAGTIME_SSH_PASSWORD"] = config.password
            if config.key_passphrase:
                env["RAGTIME_SSH_KEY_PASSPHRASE"] = config.key_passphrase
            cmd.append("rsync")
            cmd.extend(args)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=env,
                check=False,
            )
            return proc.returncode, proc.stdout, proc.stderr

        def _count_transferred(stdout: str) -> int:
            """Count file transfers from rsync itemize-changes output."""
            count = 0
            for line in stdout.splitlines():
                # Itemized lines start with a change indicator like ">f" (receiving file)
                # or "<f" (sending file). Directories are "cd" or ".d".
                stripped = line.strip()
                if stripped and len(stripped) > 2 and stripped[0] in "><c." and "f" in stripped[:3]:
                    count += 1
            return count

        if normalized_mode == "source_authoritative":
            pull_args = list(base_flags) + ["-e", ssh_wrapper_path or "ssh", "--delete"]
            pull_args.extend([remote_spec, str(local_root) + "/"])
            rc, stdout, stderr = _run_rsync(pull_args)
            files_synced += _count_transferred(stdout)
            if progress_callback:
                progress_callback(files_synced, None, "Downloaded SSH changes")
            if rc != 0:
                if rc in (23, 24):
                    errors.append(f"rsync pull partial error (exit {rc}): {stderr.strip()[:300]}")
                else:
                    errors.append(f"rsync pull failed (exit {rc}): {stderr.strip()[:300]}")
                    return SSHSyncResult(files_synced=files_synced, errors=errors, success=False)
        elif normalized_mode == "target_authoritative":
            push_args = list(base_flags) + ["-e", ssh_wrapper_path or "ssh", "--delete"]
            push_args.extend([str(local_root) + "/", remote_spec])
            rc, stdout, stderr = _run_rsync(push_args)
            files_synced += _count_transferred(stdout)
            if progress_callback:
                progress_callback(files_synced, None, "Uploaded SSH changes")
            if rc != 0:
                if rc in (23, 24):
                    errors.append(f"rsync push partial error (exit {rc}): {stderr.strip()[:300]}")
                else:
                    errors.append(f"rsync push failed (exit {rc}): {stderr.strip()[:300]}")
                    return SSHSyncResult(files_synced=files_synced, errors=errors, success=False)
        else:
            # --- Pass 1: remote -> local ---
            pull_args = list(base_flags) + ["-e", ssh_wrapper_path or "ssh"]
            pull_args.extend([remote_spec, str(local_root) + "/"])

            rc, stdout, stderr = _run_rsync(pull_args)
            files_synced += _count_transferred(stdout)
            if progress_callback:
                progress_callback(files_synced, None, "Downloaded SSH changes")
            if rc != 0:
                # rsync exit code 23 = partial transfer (some files couldn't be read)
                # rsync exit code 24 = partial transfer (source files vanished)
                if rc in (23, 24):
                    errors.append(f"rsync pull partial error (exit {rc}): {stderr.strip()[:300]}")
                else:
                    errors.append(f"rsync pull failed (exit {rc}): {stderr.strip()[:300]}")
                    return SSHSyncResult(files_synced=files_synced, errors=errors, success=False)

            # --- Pass 2: local -> remote (bidirectional merge) ---
            push_args = list(base_flags) + ["-e", ssh_wrapper_path or "ssh", "--update"]
            push_args.extend([str(local_root) + "/", remote_spec])
            rc2, stdout2, stderr2 = _run_rsync(push_args)
            files_synced += _count_transferred(stdout2)
            if progress_callback:
                progress_callback(files_synced, None, "Uploaded SSH changes")
            if rc2 != 0 and rc2 not in (23, 24):
                errors.append(f"rsync push failed (exit {rc2}): {stderr2.strip()[:300]}")

    except subprocess.TimeoutExpired:
        errors.append(f"rsync timed out after {timeout_seconds}s")
    except FileNotFoundError:
        errors.append("rsync binary not found — ensure rsync is installed in the container")
    except Exception as exc:
        errors.append(f"rsync error: {exc}")
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    return SSHSyncResult(
        files_synced=files_synced,
        errors=errors,
        success=len(errors) == 0,
    )


def ssh_tunnel_config_from_dict(config_dict: dict, default_remote_port: int = 3306) -> SSHTunnelConfig:
    """
    Create SSHTunnelConfig from a connection config dictionary.

    Expects fields prefixed with 'ssh_tunnel_' for tunnel settings.
    The remote host/port for the tunnel are taken from the main 'host'/'port'
    fields in the config (these represent the remote endpoint from the SSH
    server's perspective when tunneling).
    """

    # Remote endpoint is the main host/port - this is where the database is
    # from the SSH server's perspective (usually 127.0.0.1 / localhost)
    remote_host = config_dict.get("host", "127.0.0.1") or "127.0.0.1"
    remote_port = coerce_int_metadata(config_dict.get("port", default_remote_port), default=default_remote_port)

    return SSHTunnelConfig(
        ssh_host=config_dict.get("ssh_tunnel_host", ""),
        ssh_user=config_dict.get("ssh_tunnel_user", ""),
        ssh_port=coerce_int_metadata(config_dict.get("ssh_tunnel_port", 22), default=22),
        ssh_password=config_dict.get("ssh_tunnel_password"),
        ssh_key_path=config_dict.get("ssh_tunnel_key_path"),
        ssh_key_content=config_dict.get("ssh_tunnel_key_content"),
        ssh_key_passphrase=config_dict.get("ssh_tunnel_key_passphrase"),
        remote_host=remote_host,
        remote_port=remote_port,
        timeout=coerce_int_metadata(config_dict.get("ssh_tunnel_timeout", 30), default=30),
    )


def test_ssh_tunnel(config: SSHTunnelConfig) -> tuple[bool, str]:
    """
    Test SSH tunnel connectivity.

    Verifies that the SSH connection can be established and a channel
    to the remote endpoint can be opened.

    Returns:
        Tuple of (success, message)
    """
    try:
        config.validate()
    except ValueError as e:
        return False, str(e)

    client = None
    try:
        client = _create_ssh_client(config.to_ssh_config())
        transport = client.get_transport()
        if transport is None:
            return False, "SSH tunnel test failed: transport is not available"

        # Try to open a channel to verify the remote endpoint is reachable
        try:
            channel = transport.open_channel(
                "direct-tcpip",
                (config.remote_host, config.remote_port),
                ("127.0.0.1", 0),
                timeout=10,
            )
            if channel:
                channel.close()
                return (
                    True,
                    f"SSH tunnel test successful: {config.ssh_host} -> {config.remote_host}:{config.remote_port}",
                )
            else:
                return (
                    False,
                    f"Could not open channel to {config.remote_host}:{config.remote_port}",
                )
        except Exception as e:
            return (
                False,
                f"SSH connected but cannot reach {config.remote_host}:{config.remote_port}: {e}",
            )

    except paramiko.AuthenticationException as e:
        return False, f"SSH authentication failed: {e}"
    except socket.timeout:
        return False, f"SSH connection timed out"
    except socket.error as e:
        return False, f"SSH connection error: {e}"
    except Exception as e:
        return False, f"SSH tunnel test failed: {e}"
    finally:
        if client:
            client.close()


def build_ssh_tunnel_config(config: dict, host: str, port: int) -> dict | None:
    """
    Build a normalized SSH tunnel config dict from a tool connection config.

    This extracts ssh_tunnel_* prefixed fields from the config and builds
    a dict suitable for passing to ssh_tunnel_config_from_dict().

    Args:
        config: Tool connection config dict with ssh_tunnel_* fields
        host: Remote host (database host from SSH server's perspective)
        port: Remote port (database port from SSH server's perspective)

    Returns:
        Dict for ssh_tunnel_config_from_dict(), or None if SSH tunnel not enabled
    """
    if not config.get("ssh_tunnel_enabled"):
        return None

    return {
        "host": host or "127.0.0.1",
        "port": port,
        "ssh_tunnel_host": config.get("ssh_tunnel_host"),
        "ssh_tunnel_port": config.get("ssh_tunnel_port"),
        "ssh_tunnel_user": config.get("ssh_tunnel_user"),
        "ssh_tunnel_password": config.get("ssh_tunnel_password"),
        "ssh_tunnel_key_path": config.get("ssh_tunnel_key_path"),
        "ssh_tunnel_key_content": config.get("ssh_tunnel_key_content"),
        "ssh_tunnel_key_passphrase": config.get("ssh_tunnel_key_passphrase"),
    }
