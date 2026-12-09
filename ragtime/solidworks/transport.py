"""SSH transport for the SolidWorks host."""

import asyncio
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol

import paramiko

from ragtime.core.ssh import RAGTIME_OUTPUT_LIMIT_MARKER, SSHConfig, SSHResult, _create_ssh_client, execute_ssh_command
from ragtime.solidworks.host_activity import run_blocking
from ragtime.solidworks.protocol import SolidworksProtocolError, encode_request, parse_response

TransportErrorKind = Literal["ssh_unreachable", "ssh_auth_failed", "timeout", "no_response"]
SOLIDWORKS_MAX_OUTPUT_BYTES = 1024 * 1024
OUTPUT_LIMIT_MESSAGE = "The SolidWorks agent returned too much output."


class SolidworksTransportError(Exception):
    """Transport failure with a safe, stable classification."""

    def __init__(self, kind: TransportErrorKind, message: str, *, output_limit: bool = False):
        super().__init__(message)
        self.kind = kind
        self.output_limit = output_limit


class ArtifactDownloadInterrupted(Exception):
    """A download was interrupted by a transient connection loss."""


@contextmanager
def _remote_file(sftp, remote_path):
    manager = sftp.open(remote_path, "rb")
    source = manager.__enter__()
    try:
        yield source
    except BaseException:
        try:
            manager.__exit__(*sys.exc_info())
        except Exception:
            pass
        raise
    else:
        manager.__exit__(None, None, None)


def _close_preserving_error(close):
    if sys.exc_info()[0] is None:
        close()
    else:
        try:
            close()
        except Exception:
            pass


class SolidworksTransport(Protocol):
    async def call(self, request: dict, *, timeout_seconds: float, via_stdin: bool = False) -> dict: ...

    async def run_powershell(self, script: str, *, timeout_seconds: float, input_data: str | None = None) -> SSHResult: ...

    async def upload_file(self, local_path: Path, remote_path: str, *, timeout_seconds: float) -> None: ...

    async def download_file(self, remote_path: str, local_path: Path, *, max_bytes: int, timeout_seconds: float) -> int: ...

    async def remove_file(self, remote_path: str, *, timeout_seconds: float) -> None: ...


def build_ssh_config(connection_config: dict, *, timeout: float) -> SSHConfig:
    """Map the Windows shell connection fields to a PowerShell SSH config with a total deadline."""
    if not timeout > 0:
        raise ValueError("SolidWorks SSH timeout must be a positive number of seconds")
    return SSHConfig(
        host=connection_config.get("host", ""),
        port=connection_config.get("port", 22),
        user=connection_config.get("user", ""),
        password=connection_config.get("password") or None,
        key_path=connection_config.get("key_path") or None,
        key_content=connection_config.get("key_content") or None,
        key_passphrase=connection_config.get("key_passphrase") or None,
        timeout=timeout,
        total_timeout=timeout,
        shell="powershell",
        host_keys=connection_config.get("host_keys"),
        pairing_id=connection_config.get("pairing_id"),
        transport=connection_config.get("transport"),
        max_output_bytes=SOLIDWORKS_MAX_OUTPUT_BYTES,
    )


def _classify_failure(result: SSHResult) -> SolidworksTransportError:
    if RAGTIME_OUTPUT_LIMIT_MARKER in result.stderr:
        return SolidworksTransportError("no_response", OUTPUT_LIMIT_MESSAGE, output_limit=True)
    stderr = result.stderr.lower()
    if "timed out" in stderr or "timeout" in stderr:
        return SolidworksTransportError("timeout", "The SolidWorks agent request timed out.")
    if "ssh authentication failed" in stderr or "authenticationexception" in stderr:
        return SolidworksTransportError("ssh_auth_failed", "SSH authentication failed; check the configured credentials.")
    if result.exit_code == -1 and (stderr.startswith("ssh ") or not stderr):
        return SolidworksTransportError("ssh_unreachable", "SSH connection failed; check the SSH host and connection.")
    return SolidworksTransportError("no_response", "The SolidWorks agent did not return a valid response.")


class SshSolidworksTransport:
    """Transport constructed from a full tool configuration dictionary."""

    def __init__(self, config: dict):
        self.connection_config = config.get("connection_config") or {}

    async def run_powershell(self, script: str, *, timeout_seconds: float, input_data: str | None = None) -> SSHResult:
        config = build_ssh_config(self.connection_config, timeout=timeout_seconds)
        if input_data is None:
            return await run_blocking(execute_ssh_command, config, script)
        return await run_blocking(execute_ssh_command, config, script, input_data)

    async def call(self, request: dict, *, timeout_seconds: float, via_stdin: bool = False) -> dict:
        command = "& (Join-Path $env:LOCALAPPDATA 'RagtimeSolidWorks\\host\\ragtime-solidworks-host.exe') call"
        input_data = None
        if via_stdin:
            input_data = json.dumps(request, ensure_ascii=True, separators=(",", ":")) + "\n"
            if len(input_data) > 65536:
                raise SolidworksProtocolError("Request is too large")
        else:
            command += f" --request-b64 '{encode_request(request)}'"
        try:
            if input_data is None:
                result = await self.run_powershell(command, timeout_seconds=timeout_seconds)
            else:
                result = await self.run_powershell(command, timeout_seconds=timeout_seconds, input_data=input_data)
        except paramiko.AuthenticationException:
            raise SolidworksTransportError("ssh_auth_failed", "SSH authentication failed; check the configured credentials.") from None
        except TimeoutError:
            raise SolidworksTransportError("timeout", "The SolidWorks agent request timed out.") from None
        except (OSError, ValueError, paramiko.SSHException):
            raise SolidworksTransportError("ssh_unreachable", "SSH connection failed; check the SSH host and connection.") from None
        try:
            return parse_response(result.stdout)
        except SolidworksProtocolError:
            raise _classify_failure(result) from None

    async def upload_file(self, local_path: Path, remote_path: str, *, timeout_seconds: float) -> None:
        if "\\" in remote_path:
            raise ValueError("SFTP destination must use forward slashes")
        await self._sftp(lambda sftp: sftp.put(str(local_path), remote_path), timeout_seconds)

    async def download_file(self, remote_path: str, local_path: Path, *, max_bytes: int, timeout_seconds: float) -> int:
        from ragtime.solidworks.artifacts import ArtifactTooLarge

        def download(sftp):
            if sftp.stat(remote_path).st_size > max_bytes:
                raise ArtifactTooLarge()
            total = 0
            with _remote_file(sftp, remote_path) as source, local_path.open("wb") as destination:
                while chunk := source.read(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ArtifactTooLarge()
                    destination.write(chunk)
            return total

        try:
            return await self._sftp(download, timeout_seconds, preserve_primary=True)
        except (ConnectionResetError, EOFError):
            raise ArtifactDownloadInterrupted() from None
        except paramiko.SSHException as exc:
            if type(exc) is paramiko.SSHException and str(exc).startswith("Server connection dropped: ") and isinstance(exc.__context__, EOFError):
                raise ArtifactDownloadInterrupted() from None
            raise

    async def remove_file(self, remote_path: str, *, timeout_seconds: float) -> None:
        await self._sftp(lambda sftp: sftp.remove(remote_path), timeout_seconds)

    async def _sftp(self, action, timeout_seconds, *, preserve_primary=False):
        config = build_ssh_config(self.connection_config, timeout=timeout_seconds)

        def run():
            started = time.monotonic()
            client = _create_ssh_client(config)
            timer = None
            try:
                if timeout_seconds > 0:
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError("SFTP operation timed out")
                    timer = threading.Timer(remaining, client.close)
                    timer.daemon = True
                    timer.start()
                sftp = client.open_sftp()
                try:
                    if timeout_seconds > 0:
                        remaining = timeout_seconds - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError("SFTP operation timed out")
                        channel = sftp.get_channel()
                        if channel is None:
                            raise OSError("SFTP channel is not open")
                        channel.settimeout(remaining)
                    return action(sftp)
                finally:
                    if preserve_primary:
                        _close_preserving_error(sftp.close)
                    else:
                        sftp.close()
            finally:
                if timer is not None:
                    timer.cancel()
                if preserve_primary:
                    _close_preserving_error(client.close)
                else:
                    client.close()

        work = run_blocking(run)
        if timeout_seconds > 0:
            return await asyncio.wait_for(work, timeout_seconds)
        else:
            return await work
