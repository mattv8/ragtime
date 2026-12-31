"""Private desktop agent children; only an explicit PDM connection survives a call."""

import asyncio
import ctypes
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path

from ragtime.solidworks.protocol import PROTOCOL_VERSION, build_request

TIMEOUT_SECONDS = 120
_CAD_EXIT_GRACE_SECONDS = 15
_CREATE_NO_WINDOW = 0x08000000
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
CAD_OPERATIONS = frozenset({"documents.list", "model.summary", "model.preview", "model.export"})
PDM_OPERATIONS = frozenset({"pdm.search", "pdm.lookup", "pdm.references"})
OPERATIONS = CAD_OPERATIONS | PDM_OPERATIONS | {"describe", "status", "pdm.status"}
_MAX_LINE = 64 * 1024
_DESKTOP_VERSION = 1
_SYSTEM_ENV = ("SystemRoot", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "ProgramFiles", "ProgramData")
_ERRORS = {
    "unsupported_platform": "SolidWorks and PDM require Windows.",
    "host_unavailable": "The bundled SolidWorks agent is unavailable.",
    "protocol_error": "The SolidWorks agent returned an incompatible response.",
    "operation_timeout": "The SolidWorks agent timed out.",
    "operation_not_allowed": "This operation is unavailable on desktop.",
    "invalid_arguments": "Check the operation arguments.",
    "selection_required": "Select a local part or signed-in vault first.",
    "selection_changed": "The selected part is no longer available. Choose it again.",
    "solidworks_busy": "SolidWorks is in use. Close the other session and try again.",
    "cad_isolation_failed": "Windows could not isolate this CAD session safely.",
    "cad_reference_options": (
        "In SolidWorks System Options > External References, set Load referenced documents to None and updates for out-of-date linked design tables to Prompt."
    ),
    "solidworks_not_installed": "Install or repair SOLIDWORKS and its API redistributables to inspect parts.",
    "solidworks_error": "SolidWorks could not inspect the selected standalone part.",
    "preview_unavailable": "SolidWorks could not render this preview.",
    "export_failed": "SolidWorks could not export this part.",
    "result_too_large": "The result exceeds the desktop size limit.",
    "client_missing": "Install the PDM client to use vault tools.",
    "pdm_signed_out": "Sign in through the PDM client and select the vault again.",
    "pdm_identity_changed": "The PDM account or vault changed. Select the vault again.",
    "pdm_access_denied": "Read access to the requested item could not be verified.",
    "pdm_error": "PDM could not verify the current session or complete the request.",
    "host_busy": "Another request is already running for this tool.",
}


class AgentError(Exception):
    def __init__(self, code: object) -> None:
        self.code = code if isinstance(code, str) and code in _ERRORS else "protocol_error"
        super().__init__(_ERRORS[self.code])

    def response(self) -> dict:
        return {"ok": False, "error": {"code": self.code, "message": str(self)}}


def _account() -> str:
    """Read the process token SID, independent of mutable environment variables."""
    if sys.platform != "win32":
        raise AgentError("unsupported_platform")
    dll = getattr(ctypes, "WinDLL")
    security = dll("advapi32")
    kernel = dll("kernel32")
    token_user = ctypes.create_string_buffer(512)
    size = ctypes.c_ulong()
    # Windows 11 GetCurrentProcessToken() pseudo handle and TOKEN_INFORMATION_CLASS.TokenUser.
    if not security.GetTokenInformation(ctypes.c_void_p(-4), 1, token_user, len(token_user), ctypes.byref(size)):
        raise AgentError("host_unavailable")
    sid = ctypes.c_void_p.from_buffer(token_user)
    text = ctypes.c_wchar_p()
    if not security.ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise AgentError("host_unavailable")
    try:
        if not text.value:
            raise AgentError("host_unavailable")
        return text.value
    finally:
        kernel.LocalFree(text)


def _command(payload: Path) -> list[str]:
    agent = payload / "solidworks" / "ragtime-solidworks-host.exe"
    if not agent.is_absolute() or not agent.is_file() or agent.resolve(strict=True) != agent:
        raise AgentError("host_unavailable")
    return [str(agent), "desktop"]


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise AgentError("protocol_error")
    return result


def _invalid_number(_: str) -> None:
    raise AgentError("protocol_error")


async def _read_frame(reader: asyncio.StreamReader) -> dict:
    line = await reader.readline()
    if not line.endswith(b"\n") or len(line) > _MAX_LINE:
        raise AgentError("protocol_error")
    frame = json.loads(line.decode("utf-8"), object_pairs_hook=_object, parse_constant=_invalid_number)
    if not isinstance(frame, dict) or type(frame.get("protocol")) is not int or frame["protocol"] != PROTOCOL_VERSION:
        raise AgentError("protocol_error")
    return frame


def _handshake(hello: dict, operation: str, account: str) -> str:
    version = hello.get("host_version")
    capabilities = hello.get("capabilities")
    if (
        type(hello.get("desktop")) is not int
        or hello["desktop"] != _DESKTOP_VERSION
        or hello.get("account") != account
        or not isinstance(version, str)
        or not re.fullmatch(r"[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}", version)
        or not isinstance(capabilities, list)
        or len(capabilities) != len(OPERATIONS)
        or not all(isinstance(value, str) for value in capabilities)
        or set(capabilities) != OPERATIONS
        or operation not in capabilities
    ):
        raise AgentError("protocol_error")
    return version


async def _read_file(reader: asyncio.StreamReader, result: dict, expected: str) -> bytes:
    size = result.get("size_bytes")
    if (
        set(result) != {"identity", "format", "size_bytes", "sha256"}
        or result.get("format") != expected
        or type(size) is not int
        or not 0 < size <= MAX_ARTIFACT_BYTES
    ):
        raise AgentError("protocol_error")
    content = await reader.readexactly(size)
    if hashlib.sha256(content).hexdigest() != result["sha256"]:
        raise AgentError("protocol_error")
    if expected == "png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AgentError("protocol_error")
    return content


async def _exchange(process: asyncio.subprocess.Process, hello: dict, request: dict) -> tuple[dict, bytes]:
    reader, writer = process.stdout, process.stdin
    if reader is None or writer is None:
        raise AgentError("host_unavailable")
    operation = request["operation"]
    version = _handshake(hello, operation, request["context"]["account"])
    payload = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > 8192:
        raise AgentError("invalid_arguments")
    writer.write(payload + b"\n")
    await writer.drain()
    reply = await _read_frame(reader)
    if (
        reply.get("id") != request["id"]
        or reply.get("operation") != operation
        or not isinstance(reply.get("host"), dict)
        or reply["host"].get("host_version") != version
        or not isinstance(reply.get("ok"), bool)
    ):
        raise AgentError("protocol_error")
    if not reply["ok"]:
        error = reply.get("error")
        raise AgentError(error.get("code") if isinstance(error, dict) else "protocol_error")
    result = reply.get("result")
    if not isinstance(result, dict) or "error" in reply:
        raise AgentError("protocol_error")
    data = b""
    if operation in ("model.preview", "model.export"):
        data = await _read_file(reader, result, request["arguments"].get("format", "png"))
    if "vault" not in request["context"] and (await reader.read(1) or await process.wait() != 0):
        raise AgentError("protocol_error")
    return result, data


async def _drain(process: asyncio.subprocess.Process) -> None:
    # A rejected oversized frame can leave stdout paused, preventing wait() from completing.
    if process.stdout:
        while await process.stdout.read(_MAX_LINE):
            pass
    await process.wait()


async def _reap(process: asyncio.subprocess.Process, operation: str) -> None:
    if process.stdin:
        process.stdin.close()
    try:
        if operation in CAD_OPERATIONS and process.returncode is None:
            # EOF requests STA cleanup. Only the agent itself may be reaped if COM stops answering.
            with suppress(TimeoutError):
                await asyncio.wait_for(_drain(process), _CAD_EXIT_GRACE_SECONDS)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await _drain(process)


class DesktopTransport:
    def __init__(self, payload_root: Path, profile_root: Path) -> None:
        self.payload_root = payload_root
        self.profile_root = profile_root
        self._session: tuple[asyncio.subprocess.Process, dict] | None = None
        self._resources = AsyncExitStack()
        self._closing: set[asyncio.Task[None]] = set()

    def disconnect(self) -> None:
        if self._session:
            self._session = None
            closing = asyncio.create_task(self._resources.pop_all().aclose())
            self._closing.add(closing)
            closing.add_done_callback(self._closing.discard)

    async def close(self) -> None:
        self.disconnect()
        await asyncio.gather(*self._closing, return_exceptions=True)

    async def call(self, operation: str, arguments: dict, grant: dict) -> tuple[dict, bytes]:
        try:
            account = _account()
            request = build_request(operation, arguments, {"desktop": _DESKTOP_VERSION, "account": account, **grant})
            async with asyncio.timeout(TIMEOUT_SECONDS):
                if grant.get("connect"):
                    self._session = await self._resources.enter_async_context(self._open(operation))
                if "vault" in grant:
                    if self._session is None:
                        raise AgentError("pdm_signed_out")
                    return await _exchange(*self._session, request)
                async with self._open(operation) as peer:
                    return await _exchange(*peer, request)
        except TimeoutError as exc:
            raise AgentError("operation_timeout") from exc
        except (ValueError, asyncio.IncompleteReadError, RecursionError) as exc:
            raise AgentError("protocol_error") from exc
        except OSError as exc:
            raise AgentError("host_unavailable") from exc

    @asynccontextmanager
    async def _open(self, operation: str) -> AsyncIterator[tuple[asyncio.subprocess.Process, dict]]:
        with tempfile.TemporaryDirectory(dir=self.profile_root, prefix="cad-") as work:
            process = await self._start(work, operation)
            try:
                if not process.stdout:
                    raise AgentError("host_unavailable")
                yield process, await _read_frame(process.stdout)
            finally:
                await _reap(process, operation)

    async def _start(self, work: str, operation: str) -> asyncio.subprocess.Process:
        environment = {key: os.environ[key] for key in _SYSTEM_ENV if key in os.environ}
        environment.update(TEMP=work, TMP=work)
        flags = _CREATE_NO_WINDOW
        if operation in CAD_OPERATIONS:
            flags |= _CREATE_BREAKAWAY_FROM_JOB
        return await asyncio.create_subprocess_exec(
            *_command(self.payload_root),
            cwd=work,
            env=environment,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=flags if sys.platform == "win32" else 0,
            limit=_MAX_LINE,
        )
