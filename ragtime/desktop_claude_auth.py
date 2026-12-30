"""Desktop Claude Code sign-in routes for one profile launch.

The service reuses the core Claude Code status, login, and completion helpers. Every
CLI-derived string passes an allowlist before it reaches a response, and raw CLI or
exception text never does.

Admission and drain rules:
- `_stop_all()` closes the admission gate, bumps the generation, and detaches every
  waiting session synchronously, before its first await. Starts and completions check
  the gate before they take a session or spawn a process, so nothing new is admitted.
- Every admitted start, completion, and CLI process is tracked until it settles.
  Retirement and executable changes return only after all of them are terminated and
  their tasks have finished.
- A result produced under an older generation is discarded and never reported as
  connected. A cancel that arrives after a sign-in has ended reports that neutrally.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import re
import secrets
import time
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.core.claude_code import (
    CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE,
    ClaudeCodeLoginSession,
    ClaudeCodeStatus,
    complete_claude_code_login,
    get_claude_code_status,
    remove_profile_credentials_file,
    resolve_claude_code_command,
    start_claude_code_login,
)
from ragtime.desktop_claude_executable import (
    _CHANGED_MESSAGE,
    _CORRUPT_MESSAGE,
    _INVALID_MESSAGE,
    _SETUP_REQUIRED_MESSAGE,
    approve,
    profile_claude_config_dir,
    register_desktop_resolution,
)

_MAX_SESSIONS = 4
_MAX_COMMAND_CHARACTERS = 4096
_STOP_TIMEOUT_SECONDS = 5.0
_CLI_VERSION_MESSAGE = "Claude Code CLI 2.1.290 or later is required for chat. Upgrade Claude Code and try again."
_SAFE_STATUS_ERRORS = frozenset(
    {
        _SETUP_REQUIRED_MESSAGE,
        _INVALID_MESSAGE,
        _CHANGED_MESSAGE,
        _CORRUPT_MESSAGE,
        CLAUDE_CODE_LOGIN_EXPIRED_MESSAGE,
        _CLI_VERSION_MESSAGE,
        "claude --version timed out.",
        "claude auth status timed out.",
    }
)
_GENERIC_STATUS_ERROR = "Claude Code could not be verified. Try again, or choose the executable in Settings."
_START_FAILED_MESSAGE = "Claude Code sign-in could not start. Check the Claude Code executable and try again."
_SETUP_UNAVAILABLE_MESSAGE = "Claude Code sign-in is no longer available in this session. Reopen Settings to continue."
_CHANGING_MESSAGE = "Claude Code is changing its executable. Try again when Settings finishes updating."
_SELECTION_CHANGED_MESSAGE = "The Claude Code executable changed during sign-in. Start authorization again."
_SIGN_IN_FAILED_MESSAGE = "Claude Code sign-in failed. Start authorization again."
_EXPIRED_SESSION_MESSAGE = "Claude Code authorization session expired. Start authorization again."
_CANCELLED_MESSAGE = "Claude Code authorization cancelled."
_ENDED_MESSAGE = "Claude Code authorization already ended. Nothing was cancelled."
_TIMED_OUT_MESSAGE = "Claude Code authorization timed out. Start authorization again."
_INTERRUPTED_MESSAGE = "Claude Code sign-in was interrupted. Start authorization again."
_VERIFY_FAILED_MESSAGE = "Claude Code login completed, but Ragtime could not verify the CLI auth status."
_PASTE_CODE_MESSAGE = "Paste the Claude callback URL or authorization code."
_VERSION_RE = re.compile(r"^\d+(?:\.\d+){1,3}(?: \([A-Za-z ]{1,40}\))?$")
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+-]{0,39}$")


class DesktopClaudeAuthError(Exception):
    """A safe, user-facing failure with the HTTP status to return."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class ClaudeCodeAuthStatus(BaseModel):
    """Non-sensitive Claude Code readiness. Matches the web status shape."""

    connected: bool
    installed: bool
    command: str | None = None
    version: str | None = None
    has_oauth_token: bool = False
    has_cli_auth: bool = False
    auth_method: str | None = None
    subscription_type: str | None = None
    error: str | None = None


class ClaudeCodeAuthStartResponse(BaseModel):
    success: bool
    request_id: str
    authorization_url: str
    state: str | None = None
    expires_in: int
    message: str


class ClaudeCodeAuthCompleteRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    code: str = Field(min_length=1, max_length=4096)


class ClaudeCodeAuthCancelRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)


class ClaudeCodeAuthResult(BaseModel):
    """Outcome of completing or cancelling sign-in. Matches the web shape."""

    success: bool
    status: str
    message: str


class ClaudeCodeExecutableRequest(BaseModel):
    path: str = Field(max_length=4096)


def _safe_pattern(value: str | None, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str) and pattern.fullmatch(value):
        return value
    return None


def _safe_error(error: str | None) -> str | None:
    if not error:
        return None
    return error if error in _SAFE_STATUS_ERRORS else _GENERIC_STATUS_ERROR


def _safe_status(status: ClaudeCodeStatus) -> ClaudeCodeAuthStatus:
    command = status.command if status.installed and isinstance(status.command, str) else None
    if command is not None and not 0 < len(command) <= _MAX_COMMAND_CHARACTERS:
        command = None
    return ClaudeCodeAuthStatus(
        connected=status.available,
        installed=status.installed,
        command=command,
        version=_safe_pattern(status.version, _VERSION_RE),
        has_oauth_token=status.has_oauth_token,
        has_cli_auth=status.has_cli_auth,
        auth_method=_safe_pattern(status.auth_method, _LABEL_RE),
        subscription_type=_safe_pattern(status.subscription_type, _LABEL_RE),
        error=_safe_error(status.error),
    )


async def _stop_session(session: ClaudeCodeLoginSession) -> None:
    """Kill a CLI login process and wait until it is reaped."""
    process = session.process
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(process.wait(), timeout=_STOP_TIMEOUT_SECONDS)


def _remove_profile_credentials(profile_root: Path) -> None:
    """Delete this profile's CLI credentials file through a checked config-directory handle."""
    remove_profile_credentials_file(profile_claude_config_dir(profile_root))


def _retrieve_outcome(task: asyncio.Task[Any]) -> None:
    """Mark a background task's exception as retrieved so it is never reported as lost."""
    if not task.cancelled():
        task.exception()


class DesktopClaudeAuth:
    """Claude Code sign-in and executable choice for one desktop profile launch.

    Construction registers this profile's approved executable as the only resolver
    for core status, login, refresh, and chat, so none of them can fall back to PATH.
    Call `close()` when the launch is retired.
    """

    def __init__(self, profile_root: Path) -> None:
        self._profile_root = Path(profile_root)
        self._sessions: dict[str, ClaudeCodeLoginSession] = {}
        self._completing: dict[str, tuple[ClaudeCodeLoginSession, asyncio.Task[ClaudeCodeAuthResult]]] = {}
        self._starts: set[asyncio.Task[ClaudeCodeAuthStartResponse]] = set()
        self._stops: set[asyncio.Task[None]] = set()
        self._drains: set[asyncio.Task[None]] = set()
        self._detached: dict[str, asyncio.Task[None]] = {}
        self._generation = 0
        self._holds = 0
        self._closed = False
        register_desktop_resolution(self._profile_root)

    @property
    def _admitting(self) -> bool:
        return not self._closed and self._holds == 0

    def _refusal_message(self) -> str:
        return _SETUP_UNAVAILABLE_MESSAGE if self._closed else _CHANGING_MESSAGE

    def _is_stale(self, generation: int) -> bool:
        return self._closed or generation != self._generation

    def _stale_message(self, generation: int) -> str:
        """The message for work that was admitted before a retirement or executable change."""
        changed = not self._closed and generation != self._generation
        return _SELECTION_CHANGED_MESSAGE if changed else _INTERRUPTED_MESSAGE

    async def status(self) -> ClaudeCodeAuthStatus:
        return _safe_status(await get_claude_code_status())

    async def start(self) -> ClaudeCodeAuthStartResponse:
        if self._closed:
            raise DesktopClaudeAuthError(409, _SETUP_UNAVAILABLE_MESSAGE)
        lookup = resolve_claude_code_command()
        if not lookup.command:
            raise DesktopClaudeAuthError(409, lookup.error or _SETUP_REQUIRED_MESSAGE)
        await self._stop_expired()
        # From the admission check to the task creation there is no await, so the
        # gate and the generation seen here are the ones the launch will be judged by.
        if not self._admitting:
            raise DesktopClaudeAuthError(409, self._refusal_message())
        while len(self._sessions) >= _MAX_SESSIONS:
            oldest = self._sessions.pop(next(iter(self._sessions)))
            self._track(_stop_session(oldest), self._stops)
        task = asyncio.ensure_future(self._launch(self._generation))
        self._starts.add(task)
        task.add_done_callback(self._starts.discard)
        task.add_done_callback(_retrieve_outcome)
        try:
            return await asyncio.shield(task)
        except (RuntimeError, OSError) as exc:
            # Core errors can echo CLI output, so only the fixed message leaves here.
            raise DesktopClaudeAuthError(409, _START_FAILED_MESSAGE) from exc

    async def _launch(self, generation: int) -> ClaudeCodeAuthStartResponse:
        if self._is_stale(generation):
            raise DesktopClaudeAuthError(409, self._stale_message(generation))
        login, session = await start_claude_code_login()
        if self._is_stale(generation):
            await _stop_session(session)
            raise DesktopClaudeAuthError(409, self._stale_message(generation))
        request_id = secrets.token_urlsafe(24)
        self._sessions[request_id] = session
        return ClaudeCodeAuthStartResponse(
            success=True,
            request_id=request_id,
            authorization_url=login.authorization_url,
            state=login.state,
            expires_in=login.expires_in,
            message="Claude Code authorization started. Complete sign-in in the browser, then paste the final callback URL or code.",
        )

    async def complete(self, request_id: str, code: str) -> ClaudeCodeAuthResult:
        await self._stop_expired()
        # Gate before taking the session: a retiring launch never sends a code.
        if not self._admitting:
            return ClaudeCodeAuthResult(success=False, status="failed", message=self._refusal_message())
        session = self._sessions.pop(request_id, None)
        if session is None:
            return ClaudeCodeAuthResult(success=False, status="expired", message=_EXPIRED_SESSION_MESSAGE)
        task = asyncio.ensure_future(self._finish(request_id, session, code, self._generation))
        self._completing[request_id] = (session, task)
        task.add_done_callback(functools.partial(self._forget_completion, request_id))
        return await asyncio.shield(task)

    async def _finish(self, request_id: str, session: ClaudeCodeLoginSession, code: str, generation: int) -> ClaudeCodeAuthResult:
        if self._is_stale(generation):
            await _stop_session(session)
            return ClaudeCodeAuthResult(success=False, status="failed", message=self._stale_message(generation))
        try:
            await complete_claude_code_login(session, code)
        except ValueError:
            if self._is_stale(generation) or session.process.returncode is not None:
                await _stop_session(session)
                return ClaudeCodeAuthResult(success=False, status="failed", message=self._stale_message(generation))
            self._sessions[request_id] = session
            return ClaudeCodeAuthResult(success=False, status="pending", message=_PASTE_CODE_MESSAGE)
        except TimeoutError:
            await _stop_session(session)
            return ClaudeCodeAuthResult(success=False, status="failed", message=_TIMED_OUT_MESSAGE)
        except (RuntimeError, OSError):
            # Core messages can carry CLI output, and a broken stdin pipe is an OSError.
            await _stop_session(session)
            return ClaudeCodeAuthResult(success=False, status="failed", message=_SIGN_IN_FAILED_MESSAGE)
        if self._is_stale(generation):
            return ClaudeCodeAuthResult(success=False, status="failed", message=self._stale_message(generation))
        status = await self.status()
        if self._is_stale(generation):
            return ClaudeCodeAuthResult(success=False, status="failed", message=self._stale_message(generation))
        if not status.connected:
            return ClaudeCodeAuthResult(success=False, status="failed", message=status.error or _VERIFY_FAILED_MESSAGE)
        await self.invalidate_runtime()
        return ClaudeCodeAuthResult(success=True, status="connected", message="Claude Code connected successfully.")

    async def cancel(self, request_id: str) -> ClaudeCodeAuthResult:
        entry = self._completing.get(request_id)
        if entry is not None:
            session, task = entry
            # Kill the child, then wait for the completion to settle. If the CLI
            # finished the login first, report that outcome instead of cancellation.
            await _stop_session(session)
            result = await asyncio.shield(task)
            self._sessions.pop(request_id, None)
            if result.status == "connected":
                return result
            return ClaudeCodeAuthResult(success=False, status="failed", message=_CANCELLED_MESSAGE)
        drain = self._detached.get(request_id)
        if drain is not None:
            # Shutdown already owns this child. Answer only once it has been reaped.
            await asyncio.shield(drain)
            return ClaudeCodeAuthResult(success=False, status="expired", message=_ENDED_MESSAGE)
        session = self._sessions.pop(request_id, None)
        if session is not None:
            await _stop_session(session)
            return ClaudeCodeAuthResult(success=True, status="failed", message=_CANCELLED_MESSAGE)
        # Unknown, already connected, already failed, or already cancelled: nothing to cancel.
        return ClaudeCodeAuthResult(success=False, status="expired", message=_ENDED_MESSAGE)

    async def choose_executable(self, path: str) -> ClaudeCodeAuthStatus:
        """Approve a new executable. Pending work from the old one is drained first."""
        if self._closed:
            raise DesktopClaudeAuthError(409, _SETUP_UNAVAILABLE_MESSAGE)
        try:
            approve(self._profile_root, path)
        except ValueError as exc:
            raise DesktopClaudeAuthError(400, str(exc)) from exc
        # approve() and the synchronous part of _stop_all() run without an await in
        # between, so no start or completion can interleave with the change.
        await self._stop_all()
        await self.invalidate_runtime()
        return await self.status()

    async def close(self) -> None:
        """Retire the launch: refuse new work, and return only once every process is settled."""
        self._closed = True
        await self._stop_all()

    async def disconnect(self) -> None:
        """Stop pending sign-in, remove the profile's CLI credentials file, and drop cached settings."""
        async with self.hold_for_disconnect():
            self.remove_credentials()
            await self.invalidate_runtime()

    @contextlib.asynccontextmanager
    async def hold_for_disconnect(self) -> AsyncIterator[None]:
        self._holds += 1
        try:
            await self._stop_all()
            yield
        finally:
            self._holds -= 1

    def remove_credentials(self) -> None:
        _remove_profile_credentials(self._profile_root)

    async def invalidate_runtime(self) -> None:
        from ragtime import desktop_models  # inline-import: keep
        from ragtime.rag import rag  # inline-import: keep

        async with desktop_models.selection_lock:
            if isinstance(rag._app_settings, dict):
                settings = dict(rag._app_settings)
                models = dict(settings.get("_desktop_verified_models") or {})
                settings["_desktop_verified_models"] = {key: value for key, value in models.items() if not key.startswith("claude_code::")}
                identities = dict(settings.get("_desktop_verified_identities") or {})
                identities.pop("claude_code", None)
                settings["_desktop_verified_identities"] = identities
                rag._app_settings = settings
                if settings.get("llm_provider") == "claude_code":
                    rag.llm = None
                    rag.desktop_context = None
                    rag.agent_executor = rag.agent_executor_ui = None
                    rag._request_prompt_cache.clear()
                    if rag.desktop_tools is not None:
                        rag.desktop_tools.clear()
            invalidate_settings_cache()

    async def _stop_all(self) -> None:
        """Close admission and detach waiting sessions synchronously, then drain.

        Everything before the first await runs in the caller's step, so no new start or
        completion can take a session once this has been entered.
        """
        self._holds += 1
        self._generation += 1
        detached = dict(self._sessions)
        self._sessions.clear()
        drain = asyncio.ensure_future(
            self._drain(
                list(detached.values()),
                list(self._completing.values()),
                list(self._starts),
                list(self._stops),
            )
        )
        self._drains.add(drain)
        drain.add_done_callback(self._drains.discard)
        drain.add_done_callback(_retrieve_outcome)
        for request_id in detached:
            self._detached[request_id] = drain
        drain.add_done_callback(functools.partial(self._forget_detached, list(detached)))
        await asyncio.shield(drain)

    async def _drain(
        self,
        detached: list[ClaudeCodeLoginSession],
        completions: list[tuple[ClaudeCodeLoginSession, asyncio.Task[ClaudeCodeAuthResult]]],
        starts: list[asyncio.Task[ClaudeCodeAuthStartResponse]],
        stops: list[asyncio.Task[None]],
    ) -> None:
        try:
            await asyncio.gather(
                *(_stop_session(session) for session in detached),
                *(_stop_session(session) for session, _task in completions),
            )
            await asyncio.gather(*(task for _session, task in completions), *starts, *stops, return_exceptions=True)
        finally:
            self._holds -= 1

    def _forget_detached(self, request_ids: list[str], drain: asyncio.Task[None]) -> None:
        for request_id in request_ids:
            if self._detached.get(request_id) is drain:
                del self._detached[request_id]

    def _track(self, coro: Any, bucket: set[asyncio.Task[Any]]) -> None:
        task = asyncio.ensure_future(coro)
        bucket.add(task)
        task.add_done_callback(bucket.discard)
        task.add_done_callback(_retrieve_outcome)

    def _forget_completion(self, request_id: str, task: asyncio.Task[ClaudeCodeAuthResult]) -> None:
        entry = self._completing.get(request_id)
        if entry is not None and entry[1] is task:
            del self._completing[request_id]
        _retrieve_outcome(task)

    async def _stop_expired(self) -> None:
        now = time.monotonic()
        for request_id in [rid for rid, session in self._sessions.items() if session.expires_at <= now]:
            session = self._sessions.pop(request_id, None)
            if session is not None:
                await _stop_session(session)


router = APIRouter(prefix="/desktop/provider-auth/claude_code", tags=["Desktop"])


def _service(request: Request) -> DesktopClaudeAuth:
    return request.app.state.claude_code_auth


@router.get("/status", response_model=ClaudeCodeAuthStatus)
async def get_claude_code_auth_status(request: Request) -> ClaudeCodeAuthStatus:
    return await _service(request).status()


@router.post("/start", response_model=ClaudeCodeAuthStartResponse)
async def start_claude_code_auth(request: Request) -> ClaudeCodeAuthStartResponse:
    try:
        return await _service(request).start()
    except DesktopClaudeAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/complete", response_model=ClaudeCodeAuthResult)
async def complete_claude_code_auth(body: ClaudeCodeAuthCompleteRequest, request: Request) -> ClaudeCodeAuthResult:
    return await _service(request).complete(body.request_id, body.code)


@router.post("/cancel", response_model=ClaudeCodeAuthResult)
async def cancel_claude_code_auth(body: ClaudeCodeAuthCancelRequest, request: Request) -> ClaudeCodeAuthResult:
    return await _service(request).cancel(body.request_id)


@router.put("/executable", response_model=ClaudeCodeAuthStatus)
async def choose_claude_code_executable(body: ClaudeCodeExecutableRequest, request: Request) -> ClaudeCodeAuthStatus:
    try:
        return await _service(request).choose_executable(body.path)
    except DesktopClaudeAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
