"""Outbound-only user authorization and read calls to a curated Ragtime MCP route."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import httpx

_MCP_VERSION = "2025-06-18"
_MAX_REPLY = 2 * 1024 * 1024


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
