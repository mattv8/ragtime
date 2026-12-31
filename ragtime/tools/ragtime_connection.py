"""Outbound-only user authorization and read calls to a curated Ragtime MCP route."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import secrets
import tempfile
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx

_MCP_VERSION = "2025-06-18"
_MAX_REPLY = 2 * 1024 * 1024
# Plain HTTP is accepted only for names that mean this computer. Keep in sync with desktop/src-tauri/src/company.rs.
_LOOPBACK_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "app.lvh.me"})


class PairingError(Exception):
    def __init__(self, code: str, message: str, *, canonical_origin: str | None = None) -> None:
        self.code = code
        self.message = message
        self.canonical_origin = canonical_origin
        super().__init__(message)

    def to_detail(self) -> dict[str, Any]:
        detail: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.canonical_origin:
            detail["canonical_origin"] = self.canonical_origin
        return detail


def normalize_server_origin(raw: str) -> str:
    """Normalize an HTTPS or permitted loopback HTTP server address to its origin."""
    try:
        url = urlsplit(raw)
        port = url.port
        if (
            (url.scheme != "https" and not (url.scheme == "http" and url.hostname in _LOOPBACK_HTTP_HOSTS))
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.path not in ("", "/", "/mcp")
            or url.query
            or url.fragment
            or "?" in raw
            or "#" in raw
            or port == 0
            or any(c.isspace() or c == "\\" or not c.isprintable() for c in raw)
        ):
            raise ValueError
        host = "127.0.0.1" if url.scheme == "http" else url.hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        default_port = 443 if url.scheme == "https" else 80
        return f"{url.scheme}://{host}{f':{port}' if port and port != default_port else ''}"
    except (ValueError, TypeError):
        raise PairingError("invalid_url", "Enter a valid HTTPS server address, or an http://localhost address for a server on this computer.") from None


def _origin(resource: str) -> str:
    url = urlsplit(resource)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not re.fullmatch(r"/mcp/[A-Za-z0-9_-]{1,96}", url.path)
        or any(c.isspace() or c == "\\" or not c.isprintable() for c in resource)
        or url.port == 0
    ):
        raise ValueError("Enter a custom HTTPS Ragtime route")
    return f"https://{url.netloc}"


def _public_read(tool: dict) -> bool:
    name = tool.get("name")
    hints = tool.get("annotations") or {}
    return (
        isinstance(name, str)
        and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,96}", name))
        and not name.lower().startswith(("workspace", "desktop_", "ragtime_", "ssh_", "propose_skill"))
        and hints.get("readOnlyHint") is True
        and hints.get("destructiveHint") is not True
    )


class CompanyConnection:
    def __init__(self, client: httpx.AsyncClient, profile_root: Path | None = None) -> None:
        self._http = client
        self._generation = 0
        self._state = ""
        self._verifier = ""
        self._code_expiry = 0.0
        self._expires = 0.0
        self._access = ""
        self._refresh = ""
        self._catalog: dict[str, dict] = {}
        self._client_id = ""
        self._origin = ""
        self._redirect = ""
        self._resource = ""
        self._grant_id: str | None = None
        self._verified = False
        self._lock = asyncio.Lock()
        self._file = profile_root / "company.json" if profile_root is not None else None
        if self._file and self._file.is_file():
            from ragtime.core.encryption import decrypt_secret

            envelope = self._file.read_text(encoding="ascii")
            if not envelope.startswith("enc::"):
                raise ValueError("Invalid local authorization record")
            grant = json.loads(decrypt_secret(envelope))
            self._resource = grant["resource"]
            self._origin = _origin(self._resource)
            self._client_id = grant["client_id"]
            self._refresh = grant["refresh"]
            self._grant_id = grant["identity"]

    @property
    def identity(self) -> str | None:
        if not self._verified or not self._access or self._expires <= time.monotonic():
            return None
        return self._grant_id

    def _persist(self) -> None:
        if self._file is None or not self._refresh:
            return
        from ragtime.core.encryption import encrypt_secret

        raw = json.dumps({"resource": self._resource, "client_id": self._client_id, "refresh": self._refresh, "identity": self._grant_id})
        with tempfile.NamedTemporaryFile(dir=self._file.parent, delete=False) as temporary:
            temporary.write(encrypt_secret(raw).encode("ascii"))
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, self._file)

    def choices(self) -> dict[str, str]:
        if not self.identity:
            return {}
        return {f"company:{name}": f"Company: {name}" for name in self._catalog}

    @property
    def resource(self) -> str | None:
        return self._resource if self._access or self._refresh else None

    def description(self, name: str) -> str:
        definition = self._catalog[name]
        return f"{definition.get('description', '')[:700]} Arguments: {json.dumps(definition.get('inputSchema', {}))[:1500]}"

    async def begin(self, resource: str, redirect: str) -> str:
        base = _origin(resource)
        callback = urlsplit(redirect)
        if not callback.port or redirect != f"http://127.0.0.1:{callback.port}/callback":
            raise ValueError("Invalid desktop callback")
        if self.resource:
            raise ValueError("Disconnect the current company route first")
        self._grant_id = None
        self._verified = False
        self._generation += 1
        generation = self._generation
        resource_path = urlsplit(resource).path
        discovery = await self._http.get(base + "/.well-known/oauth-protected-resource" + resource_path, follow_redirects=False)
        metadata = discovery.raise_for_status().json()
        if metadata.get("resource") != resource or metadata.get("authorization_servers") != [base]:
            raise ValueError("Route discovery mismatch")
        response = await self._http.get(base + "/.well-known/oauth-authorization-server", follow_redirects=False)
        server = response.raise_for_status().json()
        # Ragtime's root metadata describes the default /mcp route. A machine
        # default can coexist with an interactive, resource-bound custom route.
        if server.get("issuer") == base + "/mcp" and server.get("grant_types_supported") == ["client_credentials"]:
            response = await self._http.get(resource + "/.well-known/oauth-authorization-server", follow_redirects=False)
            server = response.raise_for_status().json()
        expected = {
            "issuer": base,
            "registration_endpoint": base + "/register",
            "authorization_endpoint": base + "/authorize",
            "token_endpoint": base + "/token",
            "revocation_endpoint": base + "/revoke",
        }
        if (
            not expected.items() <= server.items()
            or "S256" not in server.get("code_challenge_methods_supported", [])
            or "authorization_code" not in server.get("grant_types_supported", ["authorization_code"])
            or "none" not in server.get("token_endpoint_auth_methods_supported", ["none"])
        ):
            raise ValueError("Expected a user-authorized Ragtime route")
        registration = await self._http.post(
            base + "/register",
            json={
                "client_name": "Ragtime Desktop",
                "redirect_uris": [redirect],
                "grant_types": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_method": "none",
            },
            follow_redirects=False,
        )
        client = registration.raise_for_status().json()
        if generation != self._generation or not client.get("client_id") or client.get("token_endpoint_auth_method") != "none":
            raise ValueError("Public client registration failed")
        self._client_id = client["client_id"]
        self._resource = resource
        self._origin = base
        self._redirect = redirect
        self._state = secrets.token_urlsafe(32)
        self._verifier = secrets.token_urlsafe(48)
        self._code_expiry = time.monotonic() + 180
        challenge = base64.urlsafe_b64encode(hashlib.sha256(self._verifier.encode()).digest()).decode().rstrip("=")
        return (
            base
            + "/authorize?"
            + urlencode(
                {
                    "client_id": self._client_id,
                    "response_type": "code",
                    "redirect_uri": redirect,
                    "resource": resource,
                    "state": self._state,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                }
            )
        )

    async def _exchange(self, fields: dict) -> None:
        generation = self._generation
        response = await self._http.post(
            self._origin + "/token", data={"client_id": self._client_id, "resource": self._resource, **fields}, follow_redirects=False
        )
        if generation != self._generation:
            raise ValueError("Company authorization changed")
        if response.status_code in (400, 401, 403):
            self._forget()
            raise ValueError("The company grant has been revoked")
        tokens = response.raise_for_status().json()
        if generation != self._generation or tokens.get("token_type", "").lower() != "bearer" or not tokens.get("access_token"):
            raise ValueError("Invalid company grant")
        lifetime = int(tokens.get("expires_in", 300)) - 30
        if lifetime <= 0:
            raise ValueError("Company authorization expired")
        refreshing = fields["grant_type"] == "refresh_token"
        self._verified = False
        self._access = tokens["access_token"]
        self._refresh = tokens.get("refresh_token") or (self._refresh if refreshing else "")
        self._expires = time.monotonic() + lifetime
        if not refreshing:
            self._grant_id = secrets.token_hex(24)
        self._persist()

    async def finish(self, code: str, state: str) -> None:
        if not state or not code or not secrets.compare_digest(state, self._state) or self._code_expiry < time.monotonic():
            raise ValueError("Invalid or expired sign-in")
        self._state = ""
        verifier, self._verifier = self._verifier, ""
        await self._exchange({"grant_type": "authorization_code", "code": code, "code_verifier": verifier, "redirect_uri": self._redirect})
        await self.catalog()

    async def _rpc(self, method: str, params: dict, session: str = "") -> tuple[dict, str]:
        generation = self._generation
        request_id = secrets.token_hex(12)
        headers = {
            "Authorization": f"Bearer {self._access}",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": _MCP_VERSION,
        }
        if session:
            headers["Mcp-Session-Id"] = session
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if method != "notifications/initialized":
            body["id"] = request_id
        async with self._http.stream("POST", self._resource, headers=headers, json=body, follow_redirects=False) as response:
            if generation != self._generation:
                raise ValueError("Company authorization changed")
            if response.status_code in (401, 403):
                self._forget()
                raise ValueError("Company sign-in has expired")
            response.raise_for_status()
            if "id" not in body:
                return {}, session
            raw = bytearray()
            async for chunk in response.aiter_bytes():
                raw.extend(chunk)
                if len(raw) > _MAX_REPLY:
                    raise ValueError("Company response exceeds the desktop limit")
            data = raw.decode()
            if "text/event-stream" in response.headers.get("content-type", ""):
                messages = (json.loads(line[5:]) for line in data.splitlines() if line.startswith("data:"))
                reply: dict = next((message for message in messages if message.get("id") == request_id), {})
            else:
                reply = json.loads(data)
            if generation != self._generation or reply.get("id") != request_id or "error" in reply or not isinstance(reply.get("result"), dict):
                raise ValueError("Invalid company response")
            return reply["result"], response.headers.get("mcp-session-id", session)

    async def _open_session(self) -> str:
        if not self._access and not self._refresh:
            raise ValueError("Connect a company route first")
        if self._expires <= time.monotonic():
            if not self._refresh:
                raise ValueError("Company authorization expired")
            await self._exchange({"grant_type": "refresh_token", "refresh_token": self._refresh})
        result, session = await self._rpc(
            "initialize", {"protocolVersion": _MCP_VERSION, "capabilities": {}, "clientInfo": {"name": "ragtime-desktop", "version": "0.1.0"}}
        )
        if result.get("protocolVersion") != _MCP_VERSION or "tools" not in result.get("capabilities", {}):
            raise ValueError("Incompatible company tools service")
        await self._rpc("notifications/initialized", {}, session)
        listing, _ = await self._rpc("tools/list", {}, session)
        self._catalog = {tool["name"]: tool for tool in listing["tools"] if _public_read(tool)}
        self._verified = True
        return session

    async def catalog(self) -> dict[str, str]:
        async with self._lock:
            try:
                await self._open_session()
            except BaseException:
                self._verified = False
                self._catalog.clear()
                raise
            return self.choices()

    async def read(self, name: str, arguments: dict) -> dict:
        async with self._lock:
            if name not in self._catalog:
                raise ValueError("Unknown company tool")
            session = await self._open_session()
            if name not in self._catalog:
                raise ValueError("Company tool access changed")
            result, _ = await self._rpc("tools/call", {"name": name, "arguments": arguments}, session)
            if result.get("isError"):
                raise ValueError("Company read was denied")
            return {"content": [entry["text"] for entry in result.get("content", []) if entry.get("type") == "text"]}

    def _forget(self) -> None:
        self._generation += 1
        self._catalog.clear()
        self._grant_id = None
        self._verified = False
        self._access = self._refresh = self._state = self._verifier = ""
        if self._file:
            self._file.unlink(missing_ok=True)

    async def disconnect(self) -> None:
        token = self._refresh or self._access
        self._forget()
        if token:
            response = await self._http.post(self._origin + "/revoke", data={"client_id": self._client_id, "token": token}, follow_redirects=False)
            response.raise_for_status()


_PAIRED_SERVERS_FILE = "paired_servers.json"
_LEGACY_COMPANY_FILE = "company.json"
_STORE_VERSION = 1
_CATALOG_PATH = "/desktop-pairing/v1/catalog"
_CALL_PATH = "/desktop-pairing/v1/call"
_SKILL_READ_PATH = "/desktop-pairing/v1/skills/read"
_EVENTS_PATH = "/desktop-pairing/v1/events"
_ENDPOINT_PATHS = {
    "registration_endpoint": "/register",
    "authorization_endpoint": "/authorize",
    "token_endpoint": "/token",
    "revocation_endpoint": "/revoke",
}
_PAIRING_TTL_SECONDS = 180
_TOKEN_EXPIRY_MARGIN_SECONDS = 30
_DEFAULT_TOKEN_LIFETIME_SECONDS = 300
_SSE_BACKOFF_MIN_SECONDS = 1.0
_SSE_BACKOFF_MAX_SECONDS = 30.0
_SSE_KEEPALIVE_SECONDS = 15.0
_SUBSCRIBER_QUEUE_LIMIT = 64
_UNAUTHORIZED_STATUSES = (401, 403)
_TOKEN_REJECTED_STATUSES = (400, 401, 403)
_MAX_PORT = 65535
_LOOPBACK_CALLBACK = re.compile(r"http://127\.0\.0\.1:(\d{1,5})/callback")
_ITEM_SEGMENTS = {"tool_config": "tool", "document_index": "index"}
_UNREACHABLE_MESSAGE = "Could not reach this server."
_NOT_RAGTIME_MESSAGE = "This address is not a Ragtime server with MCP enabled."
_OAUTH_DISABLED_MESSAGE = "Interactive user sign-in is not enabled on this server."
_SIGN_IN_EXPIRED_MESSAGE = "Sign-in expired."
_VERIFICATION_FAILED_MESSAGE = "Sign-in could not be verified."
_PARTIAL_UNPAIR_MESSAGE = "Unpaired on this computer. The server couldn't be reached to end the sign-in. Revoke it from your account there."


@dataclass(frozen=True)
class _Revocation:
    origin: str
    client_id: str
    token: str


@dataclass(frozen=True)
class _TokenSet:
    access: str
    refresh: str
    expires_at: float


@dataclass(frozen=True)
class PendingPairingOp:
    origin: str
    redirect: str
    client_id: str
    verifier: str
    state: str
    expires_at: float
    server_id: str | None


@dataclass
class PairedServerRecord:
    id: str
    origin: str
    client_id: str
    refresh: str = ""
    access: str = ""
    expires: float = 0.0
    user_id: str = ""
    account_label: str = ""
    last_checked_at: str | None = None
    last_catalog: dict[str, list[Any]] = field(default_factory=lambda: {"groups": [], "items": []})
    state: str = "checking"
    generation: int = 0
    refresh_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    sse_task: asyncio.Task[None] | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_object(response: httpx.Response) -> dict[str, Any] | None:
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _event_payload(data: str) -> dict[str, Any]:
    if not data:
        return {}
    try:
        payload = json.loads(data)
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _bearer(access: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {access}"}


def _is_loopback_callback(redirect: str) -> bool:
    match = _LOOPBACK_CALLBACK.fullmatch(redirect)
    return match is not None and 0 < int(match.group(1)) <= _MAX_PORT


def _pkce_challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")


def _access_lifetime(value: Any) -> float:
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        seconds = _DEFAULT_TOKEN_LIFETIME_SECONDS
    return float(max(1, seconds - _TOKEN_EXPIRY_MARGIN_SECONDS))


def _token_set(payload: dict[str, Any] | None, *, fallback_refresh: str = "") -> _TokenSet | None:
    if payload is None or str(payload.get("token_type", "")).lower() != "bearer":
        return None
    access = payload.get("access_token")
    if not isinstance(access, str) or not access:
        return None
    refresh = payload.get("refresh_token") or fallback_refresh
    return _TokenSet(
        access=access,
        refresh=str(refresh),
        expires_at=time.monotonic() + _access_lifetime(payload.get("expires_in", _DEFAULT_TOKEN_LIFETIME_SECONDS)),
    )


def _check_issuer(origin: str, server_meta: dict[str, Any]) -> None:
    issuer = server_meta.get("issuer")
    if urlsplit(origin).scheme == "http" and issuer == f"{origin}/mcp":
        return
    if urlsplit(origin).scheme == "https" and (not isinstance(issuer, str) or urlsplit(issuer).scheme != "https"):
        return
    try:
        if not isinstance(issuer, str):
            raise ValueError
        canonical = normalize_server_origin(issuer)
    except (PairingError, ValueError):
        raise PairingError("not_ragtime_server", _NOT_RAGTIME_MESSAGE) from None
    if canonical != origin:
        raise PairingError("origin_mismatch", f"This server identifies itself as {canonical}.", canonical_origin=canonical)
    if urlsplit(origin).scheme == "http" and issuer != origin:
        raise PairingError("origin_mismatch", f"This server identifies itself as {issuer}. For local HTTP pairing, it must advertise {origin}.")


def _check_oauth_enabled(origin: str, resource_meta: dict[str, Any], server_meta: dict[str, Any]) -> None:
    mcp_resource = f"{origin}/mcp"
    if (
        server_meta.get("issuer") == mcp_resource
        or "authorization_code" not in server_meta.get("grant_types_supported", ["authorization_code"])
        or "S256" not in server_meta.get("code_challenge_methods_supported", [])
        or "none" not in server_meta.get("token_endpoint_auth_methods_supported", ["none"])
        or resource_meta.get("resource") != mcp_resource
        or resource_meta.get("authorization_servers") != [origin]
    ):
        raise PairingError("oauth_not_enabled", _OAUTH_DISABLED_MESSAGE)


def _check_endpoints(origin: str, server_meta: dict[str, Any]) -> None:
    if any(server_meta.get(key) != f"{origin}{path}" for key, path in _ENDPOINT_PATHS.items()):
        raise PairingError("not_ragtime_server", _NOT_RAGTIME_MESSAGE)


def _empty_catalog() -> dict[str, list[Any]]:
    return {"groups": [], "items": []}


def _catalog_from_store(stored: Any) -> dict[str, list[Any]]:
    if not isinstance(stored, dict):
        return _empty_catalog()
    return {"groups": list(stored.get("groups") or []), "items": list(stored.get("items") or [])}


def _server_from_store(stored: dict[str, Any]) -> PairedServerRecord:
    refresh = str(stored.get("refresh") or "")
    return PairedServerRecord(
        id=str(stored["id"]),
        origin=str(stored["origin"]),
        client_id=str(stored.get("client_id") or ""),
        refresh=refresh,
        user_id=str(stored.get("user_id") or ""),
        account_label=str(stored.get("account_label") or ""),
        last_checked_at=stored.get("last_checked_at"),
        last_catalog=_catalog_from_store(stored.get("last_catalog")),
        state="checking" if refresh else "auth_expired",
    )


def _server_to_store(server: PairedServerRecord) -> dict[str, Any]:
    return {
        "id": server.id,
        "origin": server.origin,
        "resource": f"{server.origin}/mcp",
        "client_id": server.client_id,
        "refresh": server.refresh,
        "user_id": server.user_id,
        "account_label": server.account_label,
        "last_checked_at": server.last_checked_at,
        "last_catalog": server.last_catalog,
    }


def _catalog_ids(server_id: str, items: list[Any]) -> tuple[frozenset[str], frozenset[str]]:
    valid: set[str] = set()
    writable: set[str] = set()
    for item in items:
        segment = _ITEM_SEGMENTS.get(item.get("kind"))
        item_id = item.get("item_id")
        if segment is None or not isinstance(item_id, str):
            continue
        local_id = f"hosted:{server_id}:{segment}:{item_id}"
        valid.add(local_id)
        if item.get("effective_allow_write") is True:
            writable.add(local_id)
    return frozenset(valid), frozenset(writable)


class PairedServersManager:
    """Pairs multiple Ragtime servers, keeps their catalogs fresh, and proxies item calls."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        profile_root: Path | None = None,
        *,
        on_server_changed: Callable[[str], None] | None = None,
        on_catalog_reconciled: Callable[[str, frozenset[str], frozenset[str]], None] | None = None,
        on_server_writes_revoked: Callable[[str], None] | None = None,
    ) -> None:
        self._http = client
        self._file = profile_root / _PAIRED_SERVERS_FILE if profile_root is not None else None
        self._on_server_changed = on_server_changed
        self._on_catalog_reconciled = on_catalog_reconciled
        self._on_server_writes_revoked = on_server_writes_revoked
        self._servers: dict[str, PairedServerRecord] = {}
        self._pending: dict[str, PendingPairingOp] = {}
        self._pending_revocations: list[_Revocation] = []
        self._subscribers: set[asyncio.Queue[str]] = set()
        self._persist_lock = asyncio.Lock()
        self._revocation_lock = asyncio.Lock()
        self._sync_running = False
        self._revocation_task: asyncio.Task[None] | None = None
        self._finishing: set[str] = set()
        self._reserved_ops: set[str] = set()
        self._cancelled_operations: set[str] = set()
        self._revocation_tasks: set[asyncio.Task[None]] = set()
        self._load()

    def list_views(self) -> list[dict[str, Any]]:
        return [self._view(server) for server in self._servers.values()]

    def get_view(self, server_id: str) -> dict[str, Any]:
        return self._view(self._servers[server_id])

    def _view(self, server: PairedServerRecord) -> dict[str, Any]:
        items = server.last_catalog["items"]
        available = sum(1 for item in items if item.get("available", True)) if server.state == "online" else 0
        return {
            "id": server.id,
            "origin": server.origin,
            "host": urlsplit(server.origin).netloc,
            "state": server.state,
            "account_label": server.account_label,
            "user_id": server.user_id,
            "last_checked_at": server.last_checked_at,
            "available_count": available,
            "total_count": len(items),
            "groups": server.last_catalog["groups"],
            "items": items,
        }

    async def begin(self, resource: str, redirect: str, *, operation_id: str, server_id: str | None = None) -> dict[str, str]:
        if not operation_id or not _is_loopback_callback(redirect):
            raise PairingError("invalid_url", "Sign-in could not start.")
        origin = normalize_server_origin(resource)
        self._check_pairing_target(origin, server_id)
        self._reserved_ops.add(operation_id)
        try:
            return await self._start_pairing(origin, redirect, operation_id=operation_id, server_id=server_id)
        finally:
            self._reserved_ops.discard(operation_id)
            self._cancelled_operations.discard(operation_id)

    async def _start_pairing(self, origin: str, redirect: str, *, operation_id: str, server_id: str | None) -> dict[str, str]:
        resource_meta, server_meta = await self._fetch_discovery(origin)
        _check_issuer(origin, server_meta)
        _check_oauth_enabled(origin, resource_meta, server_meta)
        _check_endpoints(origin, server_meta)
        self._ensure_not_cancelled(operation_id)
        client_id = await self._register_client(origin, redirect)
        self._ensure_not_cancelled(operation_id)
        verifier = secrets.token_urlsafe(48)
        state = secrets.token_urlsafe(32)
        query = urlencode(
            {
                "client_id": client_id,
                "response_type": "code",
                "redirect_uri": redirect,
                "resource": f"{origin}/mcp",
                "state": state,
                "code_challenge": _pkce_challenge(verifier),
                "code_challenge_method": "S256",
            }
        )
        self._prune_pending()
        self._pending[operation_id] = PendingPairingOp(
            origin=origin,
            redirect=redirect,
            client_id=client_id,
            verifier=verifier,
            state=state,
            expires_at=time.monotonic() + _PAIRING_TTL_SECONDS,
            server_id=server_id,
        )
        return {"authorization": f"{origin}/authorize?{query}", "server_origin": origin}

    def cancel(self, operation_id: str) -> None:
        self._pending.pop(operation_id, None)
        if operation_id in self._reserved_ops:
            self._reserved_ops.discard(operation_id)
            self._cancelled_operations.add(operation_id)

    def _ensure_not_cancelled(self, operation_id: str) -> None:
        if operation_id in self._cancelled_operations:
            raise PairingError("cancelled", "Sign-in cancelled.")

    async def finish(self, *, operation_id: str, code: str, state: str) -> dict[str, Any]:
        pending = self._pending.get(operation_id)
        if pending is None:
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE)
        if pending.expires_at < time.monotonic():
            del self._pending[operation_id]
            raise PairingError("timed_out", "Sign-in timed out after 3 minutes.")
        if not code or not state or not secrets.compare_digest(state.encode(), pending.state.encode()):
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE)
        if operation_id in self._finishing:
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE)
        self._finishing.add(operation_id)
        try:
            tokens = await self._exchange_code(pending, code)
            if self._pending.get(operation_id) is pending:
                try:
                    catalog = await self._fetch_pairing_catalog(pending.origin, tokens.access)
                except PairingError:
                    if self._pending.get(operation_id) is pending:
                        raise
            if self._pending.get(operation_id) is not pending:
                self._pending_revocations.append(_Revocation(pending.origin, pending.client_id, tokens.refresh or tokens.access))
                await self._persist()
                await self._flush_revocations()
                raise PairingError("cancelled", "Sign-in cancelled.")
            return await self._commit_pairing(pending, tokens, catalog)
        finally:
            if self._pending.get(operation_id) is pending:
                self._pending.pop(operation_id, None)
            self._finishing.discard(operation_id)

    async def refresh_server(self, server_id: str) -> dict[str, Any]:
        server = self._servers[server_id]
        generation = server.generation
        try:
            access = await self._ensure_access_token(server)
            response = await self._http.get(f"{server.origin}{_CATALOG_PATH}", headers=_bearer(access), follow_redirects=False)
        except PairingError:
            return self.get_view(server_id)
        except httpx.HTTPError:
            if self._is_current(server, generation):
                self._mark_offline(server)
            return self.get_view(server_id)
        if not self._is_current(server, generation):
            return self.get_view(server_id)
        if response.status_code in _UNAUTHORIZED_STATUSES:
            await self._expire_sign_in(server)
            return self.get_view(server_id)
        catalog = _json_object(response)
        if catalog is None:
            self._mark_offline(server)
            return self.get_view(server_id)
        self._apply_catalog(server, catalog)
        await self._persist()
        self._publish_catalog(server)
        return self.get_view(server_id)

    async def disconnect(self, server_id: str) -> dict[str, Any]:
        server = self._servers[server_id]
        server.generation += 1
        if server.sse_task is not None:
            server.sse_task.cancel()
        async with server.refresh_lock:
            self._servers.pop(server_id)
            tombstone = self._queue_revocation(server)
            await self._persist()
        self._notify_server_changed(server_id)
        if tombstone is None:
            return {"removed": True, "partial_unpair": False, "message": None}
        await self._flush_revocations()
        if tombstone not in self._pending_revocations:
            return {"removed": True, "partial_unpair": False, "message": None}
        return {"removed": True, "partial_unpair": True, "message": _PARTIAL_UNPAIR_MESSAGE}

    async def call_item(
        self, server_id: str, *, kind: str, item_id: str, arguments: dict[str, Any], allow_write: bool, call_id: str, admitted: Callable[[], bool] | None = None
    ) -> str:
        server = self._servers[server_id]
        generation = server.generation
        payload = await self._post_authorized(
            server,
            _CALL_PATH,
            {"call_id": call_id, "kind": kind, "item_id": item_id, "arguments": arguments, "allow_write": allow_write},
            admitted=lambda: self._servers.get(server_id) is server and server.generation == generation and (admitted is None or admitted()),
        )
        return str(payload["content"])

    async def read_skill(self, server_id: str, *, tool_id: str, skill_id: str) -> dict[str, Any]:
        server = self._servers[server_id]
        return await self._post_authorized(server, _SKILL_READ_PATH, {"tool_id": tool_id, "skill_id": skill_id})

    async def start_background_sync(self) -> None:
        self._sync_running = True
        if self._revocation_task is None or self._revocation_task.done():
            self._revocation_task = asyncio.create_task(self._revocation_flush_loop())
        for server in self._servers.values():
            self._ensure_sse_task(server)

    async def close(self) -> None:
        self._sync_running = False
        tasks = [server.sse_task for server in self._servers.values() if server.sse_task is not None]
        tasks.extend(self._revocation_tasks)
        if self._revocation_task is not None:
            tasks.append(self._revocation_task)
            self._revocation_task = None
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for server in self._servers.values():
            server.sse_task = None

    async def _revocation_flush_loop(self) -> None:
        while self._sync_running:
            if self._pending_revocations:
                try:
                    await self._flush_revocations()
                except Exception:
                    pass
            await asyncio.sleep(30)

    async def subscribe_local_events(self) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_LIMIT)
        self._subscribers.add(queue)
        try:
            while True:
                try:
                    server_id = await asyncio.wait_for(queue.get(), timeout=_SSE_KEEPALIVE_SECONDS)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield f"event: servers_changed\ndata: {json.dumps({'server_id': server_id})}\n\n"
        finally:
            self._subscribers.discard(queue)

    def _load(self) -> None:
        if self._file is None:
            return
        legacy = self._file.with_name(_LEGACY_COMPANY_FILE)
        if legacy.is_file() and not self._file.is_file():
            self._write_store()
        legacy.unlink(missing_ok=True)
        if not self._file.is_file():
            return
        from ragtime.core.encryption import decrypt_secret

        envelope = self._file.read_text(encoding="ascii")
        if not envelope.startswith("enc::"):
            raise ValueError("Invalid paired server record")
        stored = json.loads(decrypt_secret(envelope))
        self._servers = {server.id: server for server in (_server_from_store(entry) for entry in stored.get("servers", []))}
        self._pending_revocations = [
            _Revocation(origin=entry["origin"], client_id=entry["client_id"], token=entry["token"]) for entry in stored.get("pending_revocations", [])
        ]

    def _write_store(self, staged_refresh: tuple[str, str] | None = None) -> None:
        if self._file is None:
            return
        from ragtime.core.encryption import encrypt_secret

        payload = {
            "version": _STORE_VERSION,
            "servers": [
                _server_to_store(server) | ({"refresh": staged_refresh[1]} if staged_refresh and server.id == staged_refresh[0] else {})
                for server in self._servers.values()
            ],
            "pending_revocations": [asdict(entry) for entry in self._pending_revocations],
        }
        envelope = encrypt_secret(json.dumps(payload))
        self._file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self._file.parent, delete=False) as temporary:
            temporary.write(envelope.encode("ascii"))
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, self._file)

    async def _persist(self, staged_refresh: tuple[str, str] | None = None, *, expected_generation: int | None = None) -> None:
        async with self._persist_lock:
            if staged_refresh is not None:
                server = self._servers.get(staged_refresh[0])
                if server is None or server.generation != expected_generation:
                    raise PairingError("access_revoked", "Tool consent changed before execution.")
            self._write_store(staged_refresh)

    def _check_pairing_target(self, origin: str, server_id: str | None) -> None:
        if server_id is None:
            if self._origin_paired(origin):
                raise PairingError("already_paired", f"{urlsplit(origin).netloc} is already paired.")
            return
        server = self._servers.get(server_id)
        if server is None or server.origin != origin:
            raise PairingError("invalid_url", "Server address does not match the paired server.")

    async def _fetch_discovery(self, origin: str) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            resource_response = await self._http.get(f"{origin}/.well-known/oauth-protected-resource/mcp", follow_redirects=False)
            server_response = await self._http.get(f"{origin}/.well-known/oauth-authorization-server", follow_redirects=False)
        except httpx.HTTPError:
            raise PairingError("unreachable", _UNREACHABLE_MESSAGE) from None
        resource_meta = _json_object(resource_response)
        server_meta = _json_object(server_response)
        if resource_meta is None or server_meta is None:
            raise PairingError("not_ragtime_server", _NOT_RAGTIME_MESSAGE)
        return resource_meta, server_meta

    async def _register_client(self, origin: str, redirect: str) -> str:
        try:
            response = await self._http.post(
                f"{origin}/register",
                json={
                    "client_name": "Ragtime Desktop",
                    "redirect_uris": [redirect],
                    "grant_types": ["authorization_code", "refresh_token"],
                    "token_endpoint_auth_method": "none",
                },
                follow_redirects=False,
            )
        except httpx.HTTPError:
            raise PairingError("unreachable", _UNREACHABLE_MESSAGE) from None
        client = _json_object(response)
        if client is None or not client.get("client_id") or client.get("token_endpoint_auth_method") != "none":
            raise PairingError("oauth_not_enabled", _OAUTH_DISABLED_MESSAGE)
        return str(client["client_id"])

    def _prune_pending(self) -> None:
        now = time.monotonic()
        for operation_id in [key for key, pending in self._pending.items() if pending.expires_at < now]:
            del self._pending[operation_id]

    async def _exchange_code(self, pending: PendingPairingOp, code: str) -> _TokenSet:
        try:
            response = await self._http.post(
                f"{pending.origin}/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": pending.client_id,
                    "code": code,
                    "code_verifier": pending.verifier,
                    "redirect_uri": pending.redirect,
                    "resource": f"{pending.origin}/mcp",
                },
                follow_redirects=False,
            )
        except httpx.HTTPError:
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE) from None
        token_set = _token_set(_json_object(response))
        if token_set is None:
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE)
        return token_set

    async def _fetch_pairing_catalog(self, origin: str, access: str) -> dict[str, Any]:
        try:
            response = await self._http.get(f"{origin}{_CATALOG_PATH}", headers=_bearer(access), follow_redirects=False)
        except httpx.HTTPError:
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE) from None
        if response.status_code == 403:
            raise PairingError("access_denied", "This account can't use server tools on this server.")
        catalog = _json_object(response)
        if catalog is None:
            raise PairingError("verification_failed", _VERIFICATION_FAILED_MESSAGE)
        return catalog

    async def _commit_pairing(self, pending: PendingPairingOp, tokens: _TokenSet, catalog: dict[str, Any]) -> dict[str, Any]:
        server_id = pending.server_id or secrets.token_hex(8)
        server = self._servers.get(server_id)
        if server is None:
            if self._origin_paired(pending.origin):
                raise PairingError("already_paired", f"{urlsplit(pending.origin).netloc} is already paired.")
            server = PairedServerRecord(id=server_id, origin=pending.origin, client_id=pending.client_id)
            self._servers[server_id] = server
        else:
            server.generation += 1
            if self._on_server_writes_revoked is not None:
                self._on_server_writes_revoked(server_id)
            self._queue_revocation(server)
        server.client_id = pending.client_id
        server.refresh = tokens.refresh
        server.access = tokens.access
        server.expires = tokens.expires_at
        self._apply_catalog(server, catalog)
        await self._persist()
        self._schedule_revocation_flush()
        self._publish_catalog(server)
        self._restart_sse_task(server)
        return self.get_view(server_id)

    def _origin_paired(self, origin: str) -> bool:
        return any(server.origin == origin for server in self._servers.values())

    def _is_current(self, server: PairedServerRecord, generation: int) -> bool:
        return self._servers.get(server.id) is server and server.generation == generation

    def _queue_revocation(self, server: PairedServerRecord) -> _Revocation | None:
        token = server.refresh or server.access
        if not token:
            return None
        entry = _Revocation(origin=server.origin, client_id=server.client_id, token=token)
        self._pending_revocations.append(entry)
        return entry

    async def _revoke_remote(self, entry: _Revocation) -> bool:
        try:
            response = await self._http.post(
                f"{entry.origin}/revoke",
                data={"client_id": entry.client_id, "token": entry.token},
                follow_redirects=False,
            )
        except httpx.HTTPError:
            return False
        return 200 <= response.status_code < 300

    async def _flush_revocations(self) -> None:
        async with self._revocation_lock:
            changed = False
            for entry in list(self._pending_revocations):
                if await self._revoke_remote(entry):
                    self._pending_revocations.remove(entry)
                    changed = True
            if changed:
                await self._persist()

    def _schedule_revocation_flush(self) -> None:
        if not self._pending_revocations:
            return
        task = asyncio.create_task(self._flush_pending_revocations())
        self._revocation_tasks.add(task)
        task.add_done_callback(self._revocation_tasks.discard)

    async def _flush_pending_revocations(self) -> None:
        try:
            await self._flush_revocations()
        except Exception:
            pass

    def _apply_catalog(self, server: PairedServerRecord, catalog: dict[str, Any]) -> None:
        server.last_catalog = {"groups": list(catalog.get("groups") or []), "items": list(catalog.get("items") or [])}
        server.user_id = str(catalog.get("user_id") or server.user_id)
        server.account_label = str(catalog.get("display_name") or catalog.get("username") or server.account_label)
        server.last_checked_at = str(catalog.get("checked_at") or _utc_now())
        server.state = "online"

    def _publish_catalog(self, server: PairedServerRecord) -> None:
        if self._on_catalog_reconciled is not None:
            valid_ids, writable_ids = _catalog_ids(server.id, server.last_catalog["items"])
            self._on_catalog_reconciled(server.id, valid_ids, writable_ids)
        self._notify_server_changed(server.id)

    def _notify_server_changed(self, server_id: str) -> None:
        if self._on_server_changed is not None:
            self._on_server_changed(server_id)
        for queue in self._subscribers:
            try:
                queue.put_nowait(server_id)
            except asyncio.QueueFull:
                continue

    def _mark_offline(self, server: PairedServerRecord) -> None:
        server.state = "offline"
        self._notify_server_changed(server.id)

    async def _expire_sign_in(self, server: PairedServerRecord) -> None:
        server.access = ""
        server.refresh = ""
        server.expires = 0.0
        server.state = "auth_expired"
        await self._persist()
        self._notify_server_changed(server.id)

    async def _ensure_access_token(self, server: PairedServerRecord, expected_generation: int | None = None) -> str:
        async with server.refresh_lock:
            if expected_generation is not None and server.generation != expected_generation:
                raise PairingError("access_revoked", "Tool consent changed before execution.")
            generation = server.generation
            if server.access and server.expires > time.monotonic():
                return server.access
            if not server.refresh:
                await self._expire_sign_in(server)
                raise PairingError("auth_expired", _SIGN_IN_EXPIRED_MESSAGE)
            client_id = server.client_id
            try:
                response = await self._http.post(
                    f"{server.origin}/token",
                    data={
                        "grant_type": "refresh_token",
                        "client_id": server.client_id,
                        "resource": f"{server.origin}/mcp",
                        "refresh_token": server.refresh,
                    },
                    follow_redirects=False,
                )
            except httpx.HTTPError:
                if self._is_current(server, generation):
                    self._mark_offline(server)
                raise PairingError("unreachable", _UNREACHABLE_MESSAGE) from None
            if server.generation != generation or self._servers.get(server.id) is not server:
                token_set = _token_set(_json_object(response))
                if token_set is not None:
                    self._pending_revocations.append(_Revocation(server.origin, client_id, token_set.refresh or token_set.access))
                    await self._persist()
                raise PairingError("access_revoked", "Tool consent changed before execution.")
            if response.status_code in _TOKEN_REJECTED_STATUSES:
                await self._expire_sign_in(server)
                raise PairingError("auth_expired", _SIGN_IN_EXPIRED_MESSAGE)
            token_set = _token_set(_json_object(response), fallback_refresh=server.refresh)
            if token_set is None:
                self._mark_offline(server)
                raise PairingError("unreachable", _UNREACHABLE_MESSAGE)
            try:
                await self._persist((server.id, token_set.refresh), expected_generation=generation)
            except PairingError:
                self._pending_revocations.append(_Revocation(server.origin, client_id, token_set.refresh or token_set.access))
                await self._persist()
                raise
            if server.generation != generation or self._servers.get(server.id) is not server:
                raise PairingError("access_revoked", "Tool consent changed before execution.")
            server.access = token_set.access
            server.refresh = token_set.refresh
            server.expires = token_set.expires_at
            return server.access

    async def _post_authorized(
        self, server: PairedServerRecord, path: str, body: dict[str, Any], *, admitted: Callable[[], bool] | None = None
    ) -> dict[str, Any]:
        access = await self._ensure_access_token(server)
        if admitted is not None and not admitted():
            raise PairingError("access_revoked", "Tool consent changed before execution.")
        try:
            response = await self._http.post(f"{server.origin}{path}", json=body, headers=_bearer(access), follow_redirects=False)
        except httpx.HTTPError:
            self._mark_offline(server)
            raise PairingError("unreachable", _UNREACHABLE_MESSAGE) from None
        detail: dict[str, Any] = {}
        if response.status_code == 403:
            try:
                body = response.json()
                raw_detail = body.get("detail") if isinstance(body, dict) else None
                detail = raw_detail if isinstance(raw_detail, dict) else {}
            except ValueError:
                pass
        if response.status_code == 401 or (response.status_code == 403 and detail.get("code") == "pairing_admission_denied"):
            await self._expire_sign_in(server)
            raise PairingError("auth_expired", _SIGN_IN_EXPIRED_MESSAGE)
        if response.status_code == 403:
            raise PairingError("access_denied", "Access to this operation was denied.")
        payload = _json_object(response)
        if payload is None:
            raise PairingError("call_failed", "The server could not complete this request.")
        return payload

    def _ensure_sse_task(self, server: PairedServerRecord) -> None:
        if not self._sync_running:
            return
        if server.sse_task is None or server.sse_task.done():
            server.sse_task = asyncio.create_task(self._run_server_sync(server, server.generation))

    def _restart_sse_task(self, server: PairedServerRecord) -> None:
        """Retire the stream of the previous grant and start one bound to the current generation."""
        if server.sse_task is not None:
            server.sse_task.cancel()
            server.sse_task = None
        self._ensure_sse_task(server)

    async def _run_server_sync(self, server: PairedServerRecord, generation: int) -> None:
        backoff = _SSE_BACKOFF_MIN_SECONDS
        while self._is_current(server, generation):
            connected = await self._sync_once(server, generation)
            if not self._is_current(server, generation) or server.state == "auth_expired":
                return
            backoff = _SSE_BACKOFF_MIN_SECONDS if connected else min(backoff * 2, _SSE_BACKOFF_MAX_SECONDS)
            await asyncio.sleep(backoff * random.uniform(0.8, 1.2))

    async def _sync_once(self, server: PairedServerRecord, generation: int) -> bool:
        if not self._is_current(server, generation):
            return False
        try:
            await self.refresh_server(server.id)
            return await self._consume_events(server, generation)
        except httpx.HTTPError:
            if self._is_current(server, generation):
                self._mark_offline(server)
        except (PairingError, KeyError):
            pass
        return False

    async def _consume_events(self, server: PairedServerRecord, generation: int) -> bool:
        if not self._is_current(server, generation):
            return False
        access = await self._ensure_access_token(server, expected_generation=generation)
        headers = {**_bearer(access), "Accept": "text/event-stream"}
        async with self._http.stream("GET", f"{server.origin}{_EVENTS_PATH}", headers=headers, follow_redirects=False) as response:
            if not self._is_current(server, generation):
                return False
            if response.status_code in _UNAUTHORIZED_STATUSES:
                await self._expire_sign_in(server)
                return False
            if response.status_code != 200:
                self._mark_offline(server)
                return False
            await self._read_events(server, response, generation)
        return True

    async def _read_events(self, server: PairedServerRecord, response: httpx.Response, generation: int) -> None:
        event_name = ""
        data_lines: list[str] = []
        async for line in response.aiter_lines():
            if line == "":
                keep_reading = await self._handle_event(server, event_name, "\n".join(data_lines), generation)
                event_name, data_lines = "", []
                if not keep_reading:
                    return
            elif line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip(" "))

    async def _handle_event(self, server: PairedServerRecord, name: str, data: str, generation: int) -> bool:
        if not self._is_current(server, generation):
            return False
        if name == "heartbeat":
            self._apply_heartbeat(server, _event_payload(data))
        elif name == "catalog_changed":
            await self.refresh_server(server.id)
        elif name == "access_revoked":
            await self._expire_sign_in(server)
            return False
        elif name == "token_expired":
            server.expires = 0.0
            await self._ensure_access_token(server, expected_generation=generation)
        return True

    def _apply_heartbeat(self, server: PairedServerRecord, payload: dict[str, Any]) -> None:
        item_id = payload.get("item_id")
        for item in server.last_catalog["items"]:
            if item.get("item_id") == item_id:
                item["available"] = payload.get("available") is True
                item["unavailable_code"] = payload.get("unavailable_code")
                self._notify_server_changed(server.id)
                return
