"""Bounded reads from owner-configured desktop connectors."""

import asyncio
import base64
import hashlib
import ipaddress
import json
import re
import shlex
import socket
import time
from contextlib import closing, suppress

import httpx
import paramiko

from ragtime.core.security import validate_odoo_code, validate_ssh_command

_TIMEOUT = 20
_HTTP_LIMIT = 1024 * 1024
_SSH_LIMIT = 65536
_COMMANDS = {name: name for name in ("hostname", "uptime", "df -h")}
_IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
_MARKER = "RAGTIME_JSON:"
_ORM_READ = """records = env[data["model"]].with_user(data["user_id"])
    rows = records.search_read([("display_name", "ilike", data["query"])], fields=data["fields"], limit=data["limit"])"""


def _destination(config: dict) -> tuple[str, int]:
    host, port = config["host"], config["port"]
    if type(port) is not int or not 1 <= port <= 65535 or not isinstance(host, str):
        raise ValueError
    if ":" in host:
        if "%" in host:
            raise ValueError
        return str(ipaddress.IPv6Address(host)), port
    if len(host) > 253 or not all(re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label) for label in host.split(".")):
        raise ValueError
    return host, port


async def _get(config: dict) -> dict:
    host, port = _destination(config)
    path = config["path"]
    if config["kind"] != "http" or "headers" in config or "custom_headers" in config:
        raise ValueError
    if not path.startswith("/") or re.search(r"//|[#\\\s\x00-\x1f\x7f]|%0[ad]", path, re.I):
        raise ValueError
    authority = f"[{host}]" if ":" in host else host
    url = httpx.URL(f"https://{authority}:{port}{path}")
    if url.raw_path != path.encode("ascii") or url.userinfo or url.host.lower() != host.lower():
        raise ValueError
    headers = {"Accept-Encoding": "identity"}
    if token := config.get("password"):
        if not re.fullmatch(r"[!-~]+", token):
            raise ValueError
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(verify=True, trust_env=False, follow_redirects=False, timeout=_TIMEOUT) as client:
        async with client.stream("GET", url, headers=headers) as response:
            content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            if not response.is_success or response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError
            if content_type not in ("text/plain", "application/json") and not content_type.endswith("+json"):
                raise ValueError
            body = bytearray()
            async for chunk in response.aiter_raw():
                if len(body) + len(chunk) > _HTTP_LIMIT:
                    raise ValueError
                body.extend(chunk)
            text = body.decode("utf-8")
            return {"content_type": content_type, "content": text if content_type == "text/plain" else json.loads(text)}


async def http_read(config: dict) -> dict:
    try:
        return await asyncio.wait_for(_get(config), _TIMEOUT)
    except Exception:
        raise ValueError("HTTPS read failed") from None


def _odoo_recipe(config: dict, arguments: dict) -> tuple[str, bytes]:
    if set(arguments) != {"model", "fields", "query", "limit"}:
        raise ValueError
    model, fields = arguments["model"], arguments["fields"]
    query, limit = arguments["query"], arguments["limit"]
    if not all(_IDENTIFIER.fullmatch(part) for part in model.split(".")):
        raise ValueError
    if not isinstance(fields, list) or not 1 <= len(fields) <= 10 or not all(_IDENTIFIER.fullmatch(field) for field in fields):
        raise ValueError
    if not isinstance(query, str) or len(query) > 128 or type(limit) is not int or not 1 <= limit <= 25:
        raise ValueError
    path, database, user_id = config["path"], config["database"], config["odoo_user_id"]
    if type(user_id) is not int or user_id <= 1 or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", database):
        raise ValueError
    if not re.fullmatch(r"(/[a-zA-Z0-9_.-]+)+", path) or any(part in (".", "..") for part in path.split("/")):
        raise ValueError
    if not validate_odoo_code(_ORM_READ)[0]:
        raise ValueError
    command = f"{shlex.quote(path)} shell -d {shlex.quote(database)} --no-http"
    payload = base64.b64encode(json.dumps({**arguments, "user_id": user_id}).encode()).decode("ascii")
    script = f"""import base64, json
data = json.loads(base64.b64decode("{payload}"))
env.cr.rollback()
try:
    env.cr.execute("SET TRANSACTION READ ONLY")
    {_ORM_READ}
    result = json.dumps(rows, default=str)
finally:
    env.cr.rollback()
print("{_MARKER}" + result)
"""
    return command, script.encode()


def _recipe(config: dict, arguments: dict) -> tuple[str, bytes]:
    if config["kind"] == "ssh" and set(arguments) == {"command"}:
        command, stdin = _COMMANDS[arguments["command"]], b""
    elif config["kind"] == "odoo":
        command, stdin = _odoo_recipe(config, arguments)
    else:
        raise ValueError
    if not validate_ssh_command(command)[0]:
        raise ValueError
    return command, stdin


def _output(channel: paramiko.Channel) -> str:
    output = bytearray()
    while chunk := channel.recv(_SSH_LIMIT + 1 - len(output)):
        output.extend(chunk)
        if len(output) > _SSH_LIMIT:
            raise ValueError
    if channel.recv_exit_status() != 0:
        raise ValueError
    return output.decode("utf-8")


async def ssh_read(config: dict, arguments: dict) -> dict:
    deadline = time.monotonic() + _TIMEOUT
    connection: socket.socket | None = None
    stopped = False

    def remaining() -> float:
        seconds = deadline - time.monotonic()
        if stopped or seconds <= 0:
            raise TimeoutError
        return seconds

    def run() -> dict:
        nonlocal connection
        command, stdin = _recipe(config, arguments)
        address = _destination(config)
        with closing(socket.create_connection(address, timeout=remaining())) as sock:
            connection = sock
            remaining()
            with closing(paramiko.Transport(sock)) as transport:
                transport.start_client(timeout=remaining())
                key = transport.get_remote_server_key().asbytes()
                fingerprint = base64.b64encode(hashlib.sha256(key).digest()).decode().rstrip("=")
                if config["host_key"] != f"SHA256:{fingerprint}":
                    raise ValueError
                transport.auth_timeout = remaining()
                if transport.auth_password(config["username"], config["password"], fallback=False) or not transport.is_authenticated():
                    raise ValueError
                with closing(transport.open_session(timeout=remaining())) as channel:
                    channel.settimeout(remaining())
                    channel.exec_command(command)
                    if stdin:
                        remaining()
                        channel.sendall(stdin)
                    channel.shutdown_write()
                    text = _output(channel)
        if not stdin:
            return {"content": text}
        (result,) = [line.removeprefix(_MARKER) for line in text.splitlines() if line.startswith(_MARKER)]
        rows = json.loads(result)
        if not isinstance(rows, list) or len(rows) > arguments["limit"]:
            raise ValueError
        return {"content": rows}

    try:
        return await asyncio.wait_for(asyncio.to_thread(run), _TIMEOUT)
    except Exception:
        raise ValueError("SSH read failed") from None
    finally:
        # Paramiko's exec request and exit-status wait have no channel timeout.
        stopped = True
        if connection is not None and connection.fileno() != -1:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
