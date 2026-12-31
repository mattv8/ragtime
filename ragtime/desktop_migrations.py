"""Applies Prisma migrations through the bundled schema engine's JSON-RPC mode."""

import asyncio
import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any

APPLY_TIMEOUT_SECONDS = 180
STOP_GRACE_SECONDS = 1
MAX_MESSAGE_BYTES = 1024 * 1024
REQUEST_ID = 1
PRINT_METHOD = "print"
OS_ENVIRONMENT_NAMES = (
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
)

PATHS_NOT_ABSOLUTE = "Migration paths must be absolute."
START_FAILED = "Schema engine could not start."
ENGINE_REJECTED = "Schema engine rejected the migration run."
INVALID_PROTOCOL = "Schema engine returned an invalid protocol response."
STOPPED_EARLY = "Schema engine stopped before finishing migrations."
TIMED_OUT = "Migration timed out."


class DesktopMigrationError(RuntimeError):
    """Migration failed. The message is safe to show and never carries engine output."""


async def apply_desktop_migrations(engine: Path, schema: Path, database_url: str) -> tuple[str, ...]:
    if not engine.is_absolute() or not schema.is_absolute():
        raise DesktopMigrationError(PATHS_NOT_ABSOLUTE)
    try:
        return await asyncio.wait_for(_apply(engine, schema, database_url), APPLY_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        raise DesktopMigrationError(TIMED_OUT) from None


async def _apply(engine: Path, schema: Path, database_url: str) -> tuple[str, ...]:
    process = await _spawn(engine, schema, database_url)
    try:
        return await _exchange(process, schema.parent / "migrations")
    finally:
        await _stop(process)


async def _spawn(engine: Path, schema: Path, database_url: str) -> asyncio.subprocess.Process:
    try:
        return await asyncio.create_subprocess_exec(
            str(engine),
            "-d",
            str(schema),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=_engine_environment(database_url),
            limit=MAX_MESSAGE_BYTES,
        )
    except OSError:
        raise DesktopMigrationError(START_FAILED) from None


def _engine_environment(database_url: str) -> dict[str, str]:
    environment = {name: os.environ[name] for name in OS_ENVIRONMENT_NAMES if name in os.environ}
    environment["DATABASE_URL"] = database_url
    return environment


async def _exchange(process: asyncio.subprocess.Process, migrations: Path) -> tuple[str, ...]:
    await _send(
        process,
        {
            "jsonrpc": "2.0",
            "id": REQUEST_ID,
            "method": "applyMigrations",
            "params": {"migrationsDirectoryPath": str(migrations)},
        },
    )
    while True:
        message = await _receive(process)
        if "method" not in message:
            return _applied_names(message)
        if message["method"] != PRINT_METHOD or "id" not in message:
            raise DesktopMigrationError(INVALID_PROTOCOL)
        await _send(process, {"jsonrpc": "2.0", "id": message["id"], "result": {}})


async def _send(process: asyncio.subprocess.Process, message: dict[str, Any]) -> None:
    line = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
    if process.stdin is None:
        raise DesktopMigrationError(STOPPED_EARLY)
    try:
        process.stdin.write(line)
        await process.stdin.drain()
    except OSError:
        raise DesktopMigrationError(STOPPED_EARLY) from None


async def _receive(process: asyncio.subprocess.Process) -> dict[str, Any]:
    if process.stdout is None:
        raise DesktopMigrationError(STOPPED_EARLY)
    try:
        line = await process.stdout.readline()
    except ValueError:
        raise DesktopMigrationError(INVALID_PROTOCOL) from None
    if not line:
        raise DesktopMigrationError(STOPPED_EARLY)
    if not line.endswith(b"\n"):
        raise DesktopMigrationError(INVALID_PROTOCOL)
    try:
        message = json.loads(line)
    except ValueError:
        raise DesktopMigrationError(INVALID_PROTOCOL) from None
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        raise DesktopMigrationError(INVALID_PROTOCOL)
    return message


def _applied_names(message: dict[str, Any]) -> tuple[str, ...]:
    if message.get("id") != REQUEST_ID:
        raise DesktopMigrationError(INVALID_PROTOCOL)
    if "error" in message:
        raise DesktopMigrationError(ENGINE_REJECTED)
    result = message.get("result")
    names = result.get("appliedMigrationNames") if isinstance(result, dict) else None
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise DesktopMigrationError(INVALID_PROTOCOL)
    return tuple(names)


async def _stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if process.stdin is not None:
        process.stdin.close()
    try:
        await asyncio.wait_for(process.wait(), STOP_GRACE_SECONDS)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
