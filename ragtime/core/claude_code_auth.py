"""Keep the Claude Code CLI's OAuth access token fresh by letting the CLI refresh it.

Ragtime never calls the OAuth token endpoint or handles the refresh token. When the
saved access token enters the window in which the CLI renews it, Ragtime runs one
minimal CLI request so the CLI refreshes and saves the login under its own lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import signal
import subprocess
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass, field
from enum import Enum

from ragtime.core.claude_code import (
    _PROCESS_TERMINATE_GRACE_SECONDS,
    ClaudeCodeExecutableLookup,
    StoredClaudeCodeLogin,
    _environment_oauth_token,
    _is_supported_claude_code_version,
    _run_claude_command,
    build_claude_code_subscription_env,
    read_stored_claude_code_login,
    resolve_claude_code_command,
    revalidate_claude_code_command,
)
from ragtime.core.logging import get_logger

logger = get_logger(__name__)

# The CLI renews a saved access token only when it is this close to expiring.
CLAUDE_CODE_REFRESH_WINDOW_SECONDS = 300
REQUEST_PATH_WAIT_SECONDS = 25.0
_REFRESH_TIMEOUT_SECONDS = 120.0
_PROCESS_POLL_INTERVAL_SECONDS = 0.1
_refresh_tasks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Task[ClaudeCodeTokenState]] = weakref.WeakKeyDictionary()
_supported_command: str | None = None
_supported_identity: tuple[int, ...] | None = None
# Bumped on every forget; a version probe that started before a bump may not publish its verdict.
_supported_generation = 0
_failures = 0
_cooldown_until = 0.0
_ended_logged = False
_refresh_child_lock = threading.Lock()
_refresh_child: _RefreshChild | None = None


@dataclass
class _RefreshChild:
    finished: threading.Event = field(default_factory=threading.Event)
    exit_code: int | None = None
    timed_out: bool = False


class ClaudeCodeTokenState(str, Enum):
    OK = "ok"
    TRANSIENT = "transient"
    EXPIRED = "expired"
    NOT_APPLICABLE = "not_applicable"


def _login_state(login: StoredClaudeCodeLogin | None) -> ClaudeCodeTokenState | None:
    if login is None:
        return ClaudeCodeTokenState.NOT_APPLICABLE
    if login.has_ended():
        return ClaudeCodeTokenState.EXPIRED
    seconds = login.seconds_until_expiry()
    if seconds is None or not login.refresh_token:
        return ClaudeCodeTokenState.NOT_APPLICABLE
    if login.access_token and seconds > CLAUDE_CODE_REFRESH_WINDOW_SECONDS:
        return ClaudeCodeTokenState.OK
    return None


def _record_state(state: ClaudeCodeTokenState, login: StoredClaudeCodeLogin | None) -> None:
    global _failures, _cooldown_until, _ended_logged
    if state == ClaudeCodeTokenState.OK:
        _failures = 0
        _cooldown_until = 0.0
        _ended_logged = False
    elif state == ClaudeCodeTokenState.EXPIRED:
        if not _ended_logged:
            logger.error("Claude Code login has expired. Reconnect Claude Code in Settings.")
            _ended_logged = True
    elif state == ClaudeCodeTokenState.TRANSIENT:
        _failures += 1
        seconds = login.seconds_until_expiry() if login else None
        cap = 900 if seconds is not None and seconds <= 0 else 60
        delay = min(cap, 15 * 2 ** min(_failures - 1, 6))
        _cooldown_until = time.monotonic() + delay * random.uniform(0.5, 1.0)


def forget_supported_cli() -> None:
    """Drop the cached CLI version check and invalidate in-flight probes started before now."""
    global _supported_command, _supported_identity, _supported_generation
    _supported_command = None
    _supported_identity = None
    _supported_generation += 1


async def _supported_cli() -> str | None:
    global _supported_command, _supported_identity
    lookup = resolve_claude_code_command()
    command = lookup.command
    if not command:
        return None
    if _supported_command == command and _supported_identity == lookup.identity:
        return command
    generation = _supported_generation
    result = await _run_claude_command(command, "--version", timeout=5.0)
    if result.timed_out or result.error or result.returncode != 0 or not _is_supported_claude_code_version(result.output):
        return None
    # Publish only if the same executable is still approved and no re-approval happened mid-probe.
    checked = revalidate_claude_code_command(lookup)
    if checked.command is None or generation != _supported_generation:
        return None
    _supported_command = command
    _supported_identity = lookup.identity
    return command


async def _wait_for_refresh(child: _RefreshChild, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not child.finished.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(_PROCESS_POLL_INTERVAL_SECONDS, remaining))
    return True


def _finish_refresh_child(child: _RefreshChild, exit_code: int) -> None:
    global _refresh_child
    with _refresh_child_lock:
        child.exit_code = exit_code
        child.finished.set()
        if _refresh_child is child:
            _refresh_child = None


def _supervise_refresh_process(process: subprocess.Popen[bytes], child: _RefreshChild) -> None:
    try:
        _finish_refresh_child(child, process.wait(timeout=_REFRESH_TIMEOUT_SECONDS))
        return
    except subprocess.TimeoutExpired:
        child.timed_out = True
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)
    else:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
    try:
        _finish_refresh_child(child, process.wait(timeout=_PROCESS_TERMINATE_GRACE_SECONDS))
        return
    except subprocess.TimeoutExpired:
        pass
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    try:
        exit_code = process.wait(timeout=_PROCESS_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning("Claude Code refresh child did not exit after termination")
        while True:
            try:
                exit_code = process.wait(timeout=_REFRESH_TIMEOUT_SECONDS)
                break
            except subprocess.TimeoutExpired:
                continue
    _finish_refresh_child(child, exit_code)


def _stop_unsupervised_refresh(process: subprocess.Popen[bytes]) -> None:
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)
    else:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
    try:
        process.wait(timeout=_PROCESS_TERMINATE_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=_PROCESS_TERMINATE_GRACE_SECONDS)


def _spawn_refresh(command: str, prior: ClaudeCodeExecutableLookup | None = None) -> _RefreshChild | None:
    global _refresh_child
    if prior is not None and prior.identity is not None:
        # Host-approved executables only: re-check immediately before Popen: the support probe awaited, so the file may have changed.
        checked = revalidate_claude_code_command(prior)
        if checked.command is None:
            return None
        command = checked.command
    environment = build_claude_code_subscription_env()
    environment.update({"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32", "CLAUDE_CODE_MAX_RETRIES": "1"})
    with _refresh_child_lock:
        if _refresh_child is not None and not _refresh_child.finished.is_set():
            return None
        process = subprocess.Popen(
            [
                command,
                "--print",
                "--model",
                "haiku",
                "--output-format",
                "json",
                "--safe-mode",
                "--setting-sources",
                "",
                "--tools",
                "",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
                "--no-chrome",
                "--disable-slash-commands",
                "--no-session-persistence",
                ".",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=tempfile.gettempdir(),
            env=environment,
            start_new_session=os.name != "nt",
        )
        child = _RefreshChild()
        _refresh_child = child
        try:
            threading.Thread(target=_supervise_refresh_process, args=(process, child), daemon=True).start()
        except Exception:
            try:
                with contextlib.suppress(Exception):
                    _stop_unsupervised_refresh(process)
            finally:
                _refresh_child = None
            raise
        return child


async def _refresh(command: str, prior: ClaudeCodeExecutableLookup | None = None) -> ClaudeCodeTokenState:
    before = read_stored_claude_code_login()
    state = _login_state(before)
    if state is not None:
        return state
    assert before is not None
    logger.info("Claude Code access token needs refresh")
    child = _spawn_refresh(command, prior)
    if child is None:
        return ClaudeCodeTokenState.TRANSIENT
    if not await _wait_for_refresh(child, _REFRESH_TIMEOUT_SECONDS + 2 * _PROCESS_TERMINATE_GRACE_SECONDS + 1.0):
        return ClaudeCodeTokenState.TRANSIENT

    after = read_stored_claude_code_login()
    if after and after.access_token and after.access_token != before.access_token and _login_state(after) == ClaudeCodeTokenState.OK:
        state = ClaudeCodeTokenState.OK
        logger.info("Claude Code access token refreshed")
    elif after and before.refresh_token and not after.refresh_token:
        state = ClaudeCodeTokenState.EXPIRED
    else:
        state = ClaudeCodeTokenState.TRANSIENT
        logger.warning(
            "Claude Code token refresh failed (exit=%s, timed_out=%s, seconds_until_expiry=%s)",
            child.exit_code,
            child.timed_out,
            after.seconds_until_expiry() if after else None,
        )
    return state


async def _refresh_single_flight() -> ClaudeCodeTokenState:
    login = None
    try:
        prior = resolve_claude_code_command()
        command = await _supported_cli()
        if command:
            login = read_stored_claude_code_login()
            state = await _refresh(command, prior)
            login = read_stored_claude_code_login()
        elif prior.identity is not None and prior.command is not None:
            # A host-approved executable that stopped verifying (changed mid-probe) is retryable, not absent.
            state = ClaudeCodeTokenState.TRANSIENT
        else:
            state = ClaudeCodeTokenState.NOT_APPLICABLE
    except Exception:
        logger.warning("Claude Code token refresh encountered an unexpected error")
        state = ClaudeCodeTokenState.TRANSIENT
    _record_state(state, login)
    return state


def _start_refresh() -> asyncio.Task[ClaudeCodeTokenState]:
    loop = asyncio.get_running_loop()
    task = _refresh_tasks.get(loop)
    if task is None or task.done():
        task = loop.create_task(_refresh_single_flight())
        _refresh_tasks[loop] = task

        def consume(done: asyncio.Task[ClaudeCodeTokenState]) -> None:
            if _refresh_tasks.get(loop) is done:
                _refresh_tasks.pop(loop, None)
            if not done.cancelled():
                with contextlib.suppress(Exception):
                    done.exception()

        task.add_done_callback(consume)
    return task


async def ensure_claude_code_token_fresh(wait_timeout: float | None = None) -> ClaudeCodeTokenState:
    """Make sure the saved access token is outside the CLI's refresh window.

    ``wait_timeout`` bounds how long the caller waits for an in-flight refresh; the
    refresh itself keeps running. ``None`` waits until it finishes.
    """
    try:
        if _environment_oauth_token():
            return ClaudeCodeTokenState.NOT_APPLICABLE
        login = read_stored_claude_code_login()
        state = _login_state(login)
        if state is not None:
            _record_state(state, login)
            return state
        if time.monotonic() < _cooldown_until:
            return ClaudeCodeTokenState.TRANSIENT
        task = _start_refresh()
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=wait_timeout)
        except TimeoutError:
            return ClaudeCodeTokenState.TRANSIENT
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("Claude Code token refresh encountered an unexpected error")
        return ClaudeCodeTokenState.TRANSIENT


async def run_claude_code_token_keeper() -> None:
    """Refresh the saved access token shortly before it expires, until cancelled."""
    while True:
        try:
            state = await ensure_claude_code_token_fresh()
            login = read_stored_claude_code_login()
            if state in (ClaudeCodeTokenState.NOT_APPLICABLE, ClaudeCodeTokenState.EXPIRED):
                delay = 900.0
            elif state == ClaudeCodeTokenState.TRANSIENT:
                delay = max(15.0, min(900.0, _cooldown_until - time.monotonic()))
            else:
                seconds = login.seconds_until_expiry() if login else None
                delay = max(15.0, min(900.0, (seconds or 0) - CLAUDE_CODE_REFRESH_WINDOW_SECONDS))
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Claude Code token keeper encountered an unexpected error")
            await asyncio.sleep(900)
