import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from ragtime.tools.ragtime_connection import PairedServersManager, PairingError


class ServerOriginTests(unittest.TestCase):
    def test_normalizes_supported_server_origins(self) -> None:
        from ragtime.tools.ragtime_connection import normalize_server_origin

        for value in ("https://EXAMPLE.com", "https://example.com/", "https://example.com/mcp"):
            with self.subTest(value=value):
                self.assertEqual(normalize_server_origin(value), "https://example.com")
        self.assertEqual(normalize_server_origin("https://example.com:8443/mcp"), "https://example.com:8443")
        self.assertEqual(normalize_server_origin("http://APP.lvh.me:8000/"), "http://127.0.0.1:8000")
        self.assertEqual(normalize_server_origin("http://localhost:80/mcp"), "http://127.0.0.1")
        self.assertEqual(normalize_server_origin("http://127.0.0.1:8000"), "http://127.0.0.1:8000")

    def test_rejects_invalid_server_origins(self) -> None:
        from ragtime.tools.ragtime_connection import PairingError, normalize_server_origin

        for value in (
            "http://example.com",
            "http://192.168.1.5:8000",
            "http://app.lvh.me.example.com",
            "http://user@app.lvh.me:8000",
            "https://example.com/mcp/custom",
            "https://u@example.com",
            "https://example.com?x=1",
            "https://example.com:bad",
        ):
            with self.subTest(value=value), self.assertRaises(PairingError) as error:
                normalize_server_origin(value)
            self.assertEqual(error.exception.code, "invalid_url")


class CompanyConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_custom_interactive_metadata_takes_precedence_over_machine_default(self) -> None:
        from ragtime.mcp.oauth import (
            build_authorization_server_metadata,
            build_interactive_authorization_server_metadata,
            build_interactive_protected_resource_metadata,
        )
        from ragtime.tools.ragtime_connection import CompanyConnection

        origin = "https://company.example"
        resource = origin + "/mcp/catalog"
        route_metadata = build_interactive_authorization_server_metadata(origin)
        registrations = []

        def server(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/.well-known/oauth-protected-resource/mcp/catalog":
                return httpx.Response(200, json=build_interactive_protected_resource_metadata(origin, "catalog"))
            if path == "/.well-known/oauth-authorization-server":
                return httpx.Response(200, json=build_authorization_server_metadata(origin, None))
            if path == "/mcp/catalog/.well-known/oauth-authorization-server":
                return httpx.Response(200, json=route_metadata)
            if path == "/register":
                registrations.append(path)
                return httpx.Response(200, json={"client_id": "desktop-fixture", "token_endpoint_auth_method": "none"})
            self.fail(f"Unexpected request to {path}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            callback = "http://127.0.0.1:47823/callback"
            url = await CompanyConnection(client).begin(resource, callback)
            self.assertEqual(parse_qs(urlsplit(url).query)["resource"], [resource])
            for invalid in (
                {"issuer": "https://other.example"},
                {"code_challenge_methods_supported": ["plain"]},
                {"grant_types_supported": ["client_credentials"]},
            ):
                route_metadata = build_interactive_authorization_server_metadata(origin) | invalid
                with self.assertRaises(ValueError):
                    await CompanyConnection(client).begin(resource, callback)
            self.assertEqual(registrations, ["/register"])

    async def test_resource_bound_grant_refresh_and_revoke_with_no_tool_replay(self) -> None:
        from ragtime.tools.ragtime_connection import CompanyConnection

        origin = "https://company.example"
        resource = origin + "/mcp/catalog"
        calls = []
        authorized = True

        def server(request: httpx.Request) -> httpx.Response:
            import json

            nonlocal authorized
            path = request.url.path
            self.assertEqual(request.url.host, "company.example")
            if path == "/.well-known/oauth-protected-resource/mcp/catalog":
                return httpx.Response(200, json={"resource": resource, "authorization_servers": [origin]})
            if path == "/.well-known/oauth-authorization-server":
                return httpx.Response(
                    200,
                    json={
                        "issuer": origin,
                        "authorization_endpoint": origin + "/authorize",
                        "token_endpoint": origin + "/token",
                        "registration_endpoint": origin + "/register",
                        "revocation_endpoint": origin + "/revoke",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            if path == "/register":
                return httpx.Response(200, json={"client_id": "desktop-fixture", "token_endpoint_auth_method": "none"})
            if path == "/token":
                form = parse_qs(request.content.decode())
                self.assertEqual(form["resource"], [resource])
                self.assertNotIn("client_secret", form)
                return httpx.Response(
                    200, json={"access_token": "synthetic-access", "token_type": "Bearer", "refresh_token": "synthetic-refresh", "expires_in": 3600}
                )
            if path == "/revoke":
                authorized = False
                return httpx.Response(200)
            self.assertEqual(path, "/mcp/catalog")
            self.assertEqual(request.headers["authorization"], "Bearer synthetic-access")
            msg = json.loads(request.content)
            if not authorized:
                return httpx.Response(401)
            if "id" not in msg:
                return httpx.Response(202)
            if msg["method"] == "initialize":
                result: dict = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
            elif msg["method"] == "tools/list":
                result = {
                    "tools": [
                        {"name": "find_parts", "description": "Find matching parts", "annotations": {"readOnlyHint": True}},
                        {"name": "workspace_development", "annotations": {"readOnlyHint": True}},
                        {"name": "edit_parts", "annotations": {"readOnlyHint": False}},
                    ]
                }
            else:
                calls.append(msg["params"])
                result = {"content": [{"type": "text", "text": "fixture match"}]}
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": result})

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            company = CompanyConnection(client)
            url = await company.begin(resource, "http://127.0.0.1:47823/callback")
            parameters = parse_qs(urlsplit(url).query)
            self.assertEqual(parameters["resource"], [resource])
            self.assertEqual(parameters["code_challenge_method"], ["S256"])
            self.assertNotIn("code_verifier", parameters)
            with self.assertRaises(ValueError):
                await company.finish("synthetic-code", "wrong-state")
            await company.finish("synthetic-code", parameters["state"][0])
            first_grant = company.identity
            self.assertTrue(first_grant)
            self.assertEqual(list(company.choices()), ["company:find_parts"])
            self.assertIn("fixture match", str(await company.read("find_parts", {"query": "fixture"})))
            company._expires = 0
            self.assertIsNone(company.identity)
            self.assertEqual(company.choices(), {})
            await company.catalog()
            self.assertEqual(first_grant, company.identity)
            await company.disconnect()
            self.assertFalse(authorized)
            self.assertEqual(company.choices(), {})
            with self.assertRaises(ValueError):
                await company.read("find_parts", {})
            self.assertEqual(len(calls), 1)
            authorized = True
            again = await company.begin(resource, "http://127.0.0.1:47823/callback")
            await company.finish("new-code", parse_qs(urlsplit(again).query)["state"][0])
            self.assertNotEqual(first_grant, company.identity)
            await company.disconnect()

    async def test_only_a_custom_https_route_and_ephemeral_loopback_callback_are_accepted(self) -> None:
        from ragtime.tools.ragtime_connection import CompanyConnection

        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: self.fail("Unexpected request"))) as client:
            company = CompanyConnection(client)
            for url in ("http://company.example/mcp/r", "https://company.example/mcp", "https://u@company.example/mcp/r", "https://company.example/mcp/r?q=x"):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    await company.begin(url, "http://127.0.0.1:47823/callback")
            with self.assertRaises(ValueError):
                await company.begin("https://company.example/mcp/r", "https://browser.example/callback")


class _GatedEventStream(httpx.AsyncByteStream):
    """An SSE body that stays open until its gate opens, like a live event stream."""

    def __init__(self, gate: asyncio.Event, body: bytes) -> None:
        self._gate = gate
        self._body = body

    async def __aiter__(self):
        await self._gate.wait()
        yield self._body


ORIGIN_A = "https://ragtime-a.example"
ORIGIN_B = "https://ragtime-b.example"
CALLBACK = "http://127.0.0.1:47823/callback"
ITEM_ID = "11111111-1111-4111-8111-111111111111"
GROUP_ID = "22222222-2222-4222-8222-222222222222"


def _item(*, allow_write: bool = True) -> dict:
    return {
        "kind": "tool_config",
        "item_id": ITEM_ID,
        "slug": "sales",
        "name": "Sales",
        "tool_type": "postgres",
        "description": "",
        "read_description": "",
        "write_description": "",
        "group_id": GROUP_ID,
        "group_name": "Databases",
        "effective_allow_write": allow_write,
        "available": True,
        "unavailable_code": None,
        "read_input_schema": {},
        "write_input_schema": {},
        "skill_count": 1,
        "skills": [{"skill_id": "builtin", "name": "Guide", "description": ""}],
        "companions": [],
    }


class FakeRagtime:
    """One Ragtime origin speaking the pairing, catalog, call, skill and event endpoints."""

    def __init__(self, host: str) -> None:
        self.origin = f"https://{host}"
        self.issuer: object = self.origin
        self.code_methods = ["S256"]
        self.user_id = "user-1"
        self.down = False
        self.catalog_status = 200
        self.call_status = 200
        self.revoke_fails = False
        self.sse_body = ""
        self.items = [_item()]
        self.access = ""
        self.token_count = 0
        self.revoked: list[str] = []
        self.calls: list[dict] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("server is down", request=request)
        path = request.url.path
        if path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={"resource": f"{self.origin}/mcp", "authorization_servers": [self.origin]})
        if path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json=self._server_metadata())
        if path == "/register":
            return httpx.Response(200, json={"client_id": f"client-{request.url.host}", "token_endpoint_auth_method": "none"})
        if path == "/token":
            return self._token()
        if path == "/revoke":
            if self.revoke_fails:
                raise httpx.ConnectError("revoke unreachable", request=request)
            self.revoked.append(parse_qs(request.content.decode())["token"][0])
            return httpx.Response(200)
        if path == "/desktop-pairing/v1/catalog":
            return self._catalog(request)
        if path == "/desktop-pairing/v1/call":
            return self._call(request)
        if path == "/desktop-pairing/v1/skills/read":
            return self._skill(request)
        if path == "/desktop-pairing/v1/events":
            return self._events(request)
        return httpx.Response(404)

    def _server_metadata(self) -> dict:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.origin}/authorize",
            "token_endpoint": f"{self.origin}/token",
            "registration_endpoint": f"{self.origin}/register",
            "revocation_endpoint": f"{self.origin}/revoke",
            "code_challenge_methods_supported": self.code_methods,
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": ["none"],
        }

    def _authorized(self, request: httpx.Request) -> bool:
        return request.headers.get("authorization") == f"Bearer {self.access}"

    def _token(self) -> httpx.Response:
        self.token_count += 1
        self.access = f"access-{self.token_count}"
        return httpx.Response(
            200,
            json={
                "access_token": self.access,
                "token_type": "Bearer",
                "refresh_token": f"refresh-{self.token_count}",
                "expires_in": 3600,
            },
        )

    def _catalog(self, request: httpx.Request) -> httpx.Response:
        if not self._authorized(request):
            return httpx.Response(401)
        if self.catalog_status != 200:
            return httpx.Response(self.catalog_status)
        return httpx.Response(
            200,
            json={
                "server_origin": self.origin,
                "user_id": self.user_id,
                "username": "alex",
                "display_name": "Alex",
                "checked_at": "2026-12-31T16:55:00Z",
                "catalog_hash": "hash",
                "groups": [{"id": GROUP_ID, "name": "Databases", "description": "", "sort_order": 0}],
                "items": self.items,
            },
        )

    def _call(self, request: httpx.Request) -> httpx.Response:
        if not self._authorized(request):
            return httpx.Response(401)
        body = json.loads(request.content)
        self.calls.append(body)
        if self.call_status != 200:
            return httpx.Response(self.call_status)
        return httpx.Response(200, json={"call_id": body["call_id"], "content": "fixture result"})

    def _skill(self, request: httpx.Request) -> httpx.Response:
        if not self._authorized(request):
            return httpx.Response(401)
        body = json.loads(request.content)
        return httpx.Response(200, json={"tool_id": body["tool_id"], "skill_id": body["skill_id"], "name": "Guide", "content": "# Guide"})

    def _events(self, request: httpx.Request) -> httpx.Response:
        if not self._authorized(request):
            return httpx.Response(401)
        return httpx.Response(200, text=self.sse_body, headers={"content-type": "text/event-stream"})


class FakeInternet:
    def __init__(self, *hosts: str) -> None:
        self.servers = {host: FakeRagtime(host) for host in hosts}

    def handle(self, request: httpx.Request) -> httpx.Response:
        server = self.servers.get(request.url.host)
        if server is None:
            raise httpx.ConnectError("unknown host", request=request)
        return server.handle(request)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handle), follow_redirects=False)


def _idle_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500)))


async def _pair(manager: PairedServersManager, origin: str, operation_id: str, *, server_id: str | None = None) -> dict:
    begun = await manager.begin(origin, CALLBACK, operation_id=operation_id, server_id=server_id)
    state = parse_qs(urlsplit(begun["authorization"]).query)["state"][0]
    return await manager.finish(operation_id=operation_id, code="synthetic-code", state=state)


class PairedServersManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_pairs_loopback_http_server(self) -> None:
        for host in ("app.lvh.me", "localhost", "127.0.0.1"):
            with self.subTest(host=host):
                internet = FakeInternet("127.0.0.1")
                server = internet.servers["127.0.0.1"]
                server.origin = server.issuer = "http://127.0.0.1:8000"
                async with internet.client() as client:
                    manager = PairedServersManager(client)
                    started = await manager.begin(f"http://{host}:8000", CALLBACK, operation_id="op")
                    authorization = urlsplit(started["authorization"])
                    self.assertEqual(started["server_origin"], server.origin)
                    self.assertEqual(f"{authorization.scheme}://{authorization.netloc}{authorization.path}", f"{server.origin}/authorize")
                    query = parse_qs(authorization.query)
                    self.assertEqual(query["resource"], [f"{server.origin}/mcp"])
                    paired = await manager.finish(operation_id="op", code="synthetic-code", state=query["state"][0])
                    self.assertEqual(paired["origin"], server.origin)
                    await manager.close()

    async def test_background_retries_tombstones_without_paired_servers(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op"))["id"]
            server.revoke_fails = True
            await manager.disconnect(server_id)
            server.revoke_fails = False
            await manager.start_background_sync()
            for _ in range(10):
                if not manager._pending_revocations:
                    break
                await asyncio.sleep(0)
            await manager.close()
            self.assertEqual(manager._pending_revocations, [])
            self.assertIn("refresh-1", server.revoked)

    async def test_disconnect_during_refresh_revokes_rotated_token_without_dispatch(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        entered, resume = asyncio.Event(), asyncio.Event()
        pause = False

        async def handle(request):
            if pause and request.url.path == "/token":
                entered.set()
                await resume.wait()
            return internet.handle(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op"))["id"]
            manager._servers[server_id].access = ""
            pause = True
            call = asyncio.create_task(manager.call_item(server_id, kind="tool_config", item_id=ITEM_ID, arguments={}, allow_write=True, call_id="blocked"))
            await entered.wait()
            unpair = asyncio.create_task(manager.disconnect(server_id))
            await asyncio.sleep(0)
            resume.set()
            with self.assertRaises(PairingError) as error:
                await call
            self.assertEqual(error.exception.code, "access_revoked")
            await unpair
            self.assertEqual(manager.list_views(), [])
            self.assertEqual(internet.servers["ragtime-a.example"].calls, [])
            self.assertIn("refresh-2", internet.servers["ragtime-a.example"].revoked)

    async def test_failed_refresh_persistence_does_not_expose_new_credentials(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op"))["id"]
            record = manager._servers[server_id]
            record.access = ""
            original = (record.access, record.refresh, record.expires)

            async def fail_persist(*args, **kwargs):
                raise OSError("disk full")

            setattr(manager, "_persist", fail_persist)
            with self.assertRaises(OSError):
                await manager._ensure_access_token(record)
            self.assertEqual((record.access, record.refresh, record.expires), original)

    async def test_operation_denial_keeps_credentials_for_other_calls(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op"))["id"]
            record = manager._servers[server_id]
            credentials = (record.access, record.refresh)
            server.call_status = 403
            with self.assertRaises(PairingError) as error:
                await manager.call_item(server_id, kind="tool_config", item_id=ITEM_ID, arguments={}, allow_write=False, call_id="denied")
            self.assertEqual(error.exception.code, "access_denied")
            self.assertEqual((record.access, record.refresh, record.state), (*credentials, "online"))
            server.call_status = 200
            self.assertEqual(
                await manager.call_item(server_id, kind="tool_config", item_id="other", arguments={}, allow_write=False, call_id="allowed"), "fixture result"
            )

    async def test_revoked_consent_prevents_dispatch(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op"))["id"]
            with self.assertRaises(PairingError) as error:
                await manager.call_item(
                    server_id, kind="tool_config", item_id=ITEM_ID, arguments={}, allow_write=True, call_id="blocked", admitted=lambda: False
                )
            self.assertEqual(error.exception.code, "access_revoked")
            self.assertEqual(server.calls, [])

    async def test_cancel_during_token_exchange_revokes_new_grant(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        entered, resume = asyncio.Event(), asyncio.Event()

        async def handle(request):
            if request.url.path == "/token":
                entered.set()
                await resume.wait()
            return internet.handle(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            manager = PairedServersManager(client)
            begun = await manager.begin(ORIGIN_A, CALLBACK, operation_id="op")
            state = parse_qs(urlsplit(begun["authorization"]).query)["state"][0]
            task = asyncio.create_task(manager.finish(operation_id="op", code="code", state=state))
            await entered.wait()
            manager.cancel("op")
            resume.set()
            with self.assertRaises(PairingError) as error:
                await task
            self.assertEqual(error.exception.code, "cancelled")
            self.assertEqual(manager.list_views(), [])
            self.assertEqual(internet.servers["ragtime-a.example"].revoked, ["refresh-1"])

    async def test_pairs_multiple_servers_and_rejects_duplicate_origin(self) -> None:
        internet = FakeInternet("ragtime-a.example", "ragtime-b.example")
        async with internet.client() as client:
            manager = PairedServersManager(client)
            first = await _pair(manager, ORIGIN_A, "op-a")
            second = await _pair(manager, ORIGIN_B, "op-b")
            self.assertNotEqual(first["id"], second["id"])
            self.assertEqual({view["host"] for view in manager.list_views()}, {"ragtime-a.example", "ragtime-b.example"})
            self.assertEqual((first["state"], first["available_count"], first["total_count"]), ("online", 1, 1))
            with self.assertRaises(PairingError) as error:
                await manager.begin(ORIGIN_A, CALLBACK, operation_id="op-c")
        self.assertEqual(error.exception.code, "already_paired")

    async def test_origin_mismatch_names_the_canonical_origin(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        internet.servers["ragtime-a.example"].issuer = "https://other.example"
        async with internet.client() as client:
            manager = PairedServersManager(client)
            with self.assertRaises(PairingError) as error:
                await manager.begin(ORIGIN_A, CALLBACK, operation_id="op-a")
        self.assertEqual(error.exception.code, "origin_mismatch")
        self.assertEqual(error.exception.canonical_origin, "https://other.example")

    async def test_http_issuer_must_match_origin(self) -> None:
        internet = FakeInternet("app.lvh.me")
        server = internet.servers["app.lvh.me"]
        server.origin = "http://127.0.0.1:8000"
        server.issuer = "http://app.lvh.me:8000"
        internet.servers["127.0.0.1"] = server
        async with internet.client() as client:
            manager = PairedServersManager(client)
            with self.assertRaises(PairingError) as error:
                await manager.begin(server.origin, CALLBACK, operation_id="op")
        self.assertEqual(error.exception.code, "origin_mismatch")
        self.assertIsNone(error.exception.canonical_origin)
        self.assertIn(server.origin, error.exception.message)

        server.issuer = "https://other.example"
        async with internet.client() as client:
            manager = PairedServersManager(client)
            with self.assertRaises(PairingError) as error:
                await manager.begin(server.origin, CALLBACK, operation_id="op")
        self.assertEqual(error.exception.code, "origin_mismatch")
        self.assertEqual(error.exception.canonical_origin, "https://other.example")

    async def test_malformed_http_issuer_returns_structured_error(self) -> None:
        internet = FakeInternet("127.0.0.1")
        server = internet.servers["127.0.0.1"]
        server.origin = "http://127.0.0.1:8000"
        for issuer in (None, 123, "http://[broken"):
            with self.subTest(issuer=issuer):
                server.issuer = issuer
                async with internet.client() as client:
                    with self.assertRaises(PairingError) as error:
                        await PairedServersManager(client).begin(server.origin, CALLBACK, operation_id="op")
                self.assertEqual(error.exception.code, "not_ragtime_server")

    async def test_https_origin_accepts_proxy_http_issuer(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        internet.servers["ragtime-a.example"].issuer = "http://internal.example"
        async with internet.client() as client:
            manager = PairedServersManager(client)
            self.assertEqual((await _pair(manager, ORIGIN_A, "op"))["origin"], ORIGIN_A)
            await manager.close()

    async def test_oauth_disabled_metadata_is_rejected(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        internet.servers["ragtime-a.example"].code_methods = ["plain"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            with self.assertRaises(PairingError) as error:
                await manager.begin(ORIGIN_A, CALLBACK, operation_id="op-a")
        self.assertEqual(error.exception.code, "oauth_not_enabled")

    async def test_loopback_client_credentials_metadata_reports_oauth_disabled(self) -> None:
        from ragtime.mcp.oauth import build_authorization_server_metadata

        internet = FakeInternet("127.0.0.1")
        origin = "http://127.0.0.1:8000"
        internet.servers["127.0.0.1"].origin = origin

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/.well-known/oauth-authorization-server":
                return httpx.Response(200, json=build_authorization_server_metadata(origin, None))
            return internet.handle(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with self.assertRaises(PairingError) as error:
                await PairedServersManager(client).begin(origin, CALLBACK, operation_id="op")
        self.assertEqual(error.exception.code, "oauth_not_enabled")

    async def test_wrong_state_fails_verification_without_consuming_a_token(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            await manager.begin(ORIGIN_A, CALLBACK, operation_id="op-a")
            with self.assertRaises(PairingError) as error:
                await manager.finish(operation_id="op-a", code="synthetic-code", state="wrong-state")
        self.assertEqual(error.exception.code, "verification_failed")
        self.assertEqual(server.token_count, 0)

    async def test_concurrent_access_refresh_rotates_the_token_once(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-a"))["id"]
            record = manager._servers[server_id]
            record.access = ""
            record.expires = 0.0
            issued_before = server.token_count
            tokens = await asyncio.gather(*(manager._ensure_access_token(record) for _ in range(5)))
        self.assertEqual(len(set(tokens)), 1)
        self.assertEqual(server.token_count - issued_before, 1)

    async def test_offline_and_expired_servers_keep_the_last_catalog(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-a"))["id"]
            server.down = True
            offline = await manager.refresh_server(server_id)
            server.down = False
            server.catalog_status = 401
            expired = await manager.refresh_server(server_id)
        self.assertEqual((offline["state"], offline["total_count"], offline["available_count"]), ("offline", 1, 0))
        self.assertEqual((expired["state"], expired["total_count"]), ("auth_expired", 1))
        self.assertEqual(manager._servers[server_id].refresh, "")

    async def test_reauth_as_another_user_revokes_writes_and_the_old_grant(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        writes_revoked: list[str] = []
        async with internet.client() as client:
            manager = PairedServersManager(client, on_server_writes_revoked=writes_revoked.append)
            server_id = (await _pair(manager, ORIGIN_A, "op-1"))["id"]
            old_refresh = manager._servers[server_id].refresh
            server.user_id = "user-2"
            view = await _pair(manager, ORIGIN_A, "op-2", server_id=server_id)
            await asyncio.gather(*list(manager._revocation_tasks))
        self.assertEqual(view["id"], server_id)
        self.assertEqual(view["user_id"], "user-2")
        self.assertEqual(writes_revoked, [server_id])
        self.assertEqual(server.revoked, [old_refresh])
        self.assertEqual(manager._pending_revocations, [])

    async def test_reauth_same_user_revokes_writes_before_replacement(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        observed = []
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-1"))["id"]
            record = manager._servers[server_id]
            old_refresh = record.refresh
            manager._on_server_writes_revoked = lambda sid: observed.append((sid, record.refresh, record.generation))
            await _pair(manager, ORIGIN_A, "op-2", server_id=server_id)
        self.assertEqual(observed, [(server_id, old_refresh, 1)])

    async def test_offline_unpair_keeps_tombstone_until_revocation_flushes(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-a"))["id"]
            server.revoke_fails = True
            result = await manager.disconnect(server_id)
            self.assertEqual(manager.list_views(), [])
            self.assertEqual(len(manager._pending_revocations), 1)
            server.revoke_fails = False
            await manager._flush_revocations()
            self.assertEqual(manager._pending_revocations, [])
        self.assertTrue(result["removed"])
        self.assertTrue(result["partial_unpair"])
        self.assertIn("Revoke it from your account", result["message"])
        self.assertEqual(server.revoked, ["refresh-1"])

    async def test_persists_encrypted_store_and_reloads_servers_as_checking(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        with tempfile.TemporaryDirectory() as root:
            profile = Path(root)
            async with internet.client() as client:
                manager = PairedServersManager(client, profile)
                server_id = (await _pair(manager, ORIGIN_A, "op-a"))["id"]
                refresh = manager._servers[server_id].refresh
                stored = (profile / "paired_servers.json").read_text(encoding="ascii")
                reloaded = PairedServersManager(client, profile)
        self.assertTrue(stored.startswith("enc::"))
        self.assertNotIn(refresh, stored)
        view = reloaded.list_views()[0]
        self.assertEqual((view["id"], view["state"], view["total_count"]), (server_id, "checking", 1))
        self.assertEqual(reloaded._servers[server_id].refresh, refresh)

    async def test_legacy_company_file_is_removed_without_resurrecting_a_grant(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            profile = Path(root)
            (profile / "company.json").write_text("enc::legacy", encoding="ascii")
            async with _idle_client() as client:
                manager = PairedServersManager(client, profile)
            self.assertFalse((profile / "company.json").exists())
            self.assertTrue((profile / "paired_servers.json").is_file())
        self.assertEqual(manager.list_views(), [])

    async def test_call_item_and_read_skill_use_bearer_and_never_retry_writes(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-a"))["id"]
            content = await manager.call_item(server_id, kind="tool_config", item_id=ITEM_ID, arguments={"query": "x"}, allow_write=True, call_id="call-1")
            skill = await manager.read_skill(server_id, tool_id=ITEM_ID, skill_id="builtin")
            server.call_status = 500
            with self.assertRaises(PairingError) as failure:
                await manager.call_item(server_id, kind="tool_config", item_id=ITEM_ID, arguments={}, allow_write=True, call_id="call-2")
            server.call_status = 401
            with self.assertRaises(PairingError) as expired:
                await manager.call_item(server_id, kind="tool_config", item_id=ITEM_ID, arguments={}, allow_write=False, call_id="call-3")
            expired_state = manager.get_view(server_id)["state"]
        self.assertEqual(content, "fixture result")
        self.assertEqual(
            server.calls[0],
            {"call_id": "call-1", "kind": "tool_config", "item_id": ITEM_ID, "arguments": {"query": "x"}, "allow_write": True},
        )
        self.assertEqual(skill["content"], "# Guide")
        self.assertEqual(failure.exception.code, "call_failed")
        self.assertEqual(expired.exception.code, "auth_expired")
        self.assertEqual(expired_state, "auth_expired")
        self.assertEqual([call["call_id"] for call in server.calls], ["call-1", "call-2", "call-3"])

    async def test_sse_catalog_changed_and_heartbeat_update_items(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        async with internet.client() as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-a"))["id"]
            record = manager._servers[server_id]
            server.sse_body = (
                'event: catalog_changed\ndata: {"catalog_hash": "hash-2"}\n\n'
                f'event: heartbeat\ndata: {{"item_id": "{ITEM_ID}", "available": false, "unavailable_code": "heartbeat_failed"}}\n\n'
            )
            connected = await manager._consume_events(record, record.generation)
            view = manager.get_view(server_id)
            server.sse_body = 'event: access_revoked\ndata: {"reason": "grant removed"}\n\n'
            await manager._consume_events(record, record.generation)
            revoked_state = manager.get_view(server_id)["state"]
        self.assertTrue(connected)
        self.assertFalse(view["items"][0]["available"])
        self.assertEqual(view["items"][0]["unavailable_code"], "heartbeat_failed")
        self.assertEqual(view["available_count"], 0)
        self.assertEqual(revoked_state, "auth_expired")

    async def test_local_events_announce_server_changes(self) -> None:
        async with _idle_client() as client:
            manager = PairedServersManager(client)
            events = manager.subscribe_local_events()
            next_frame = asyncio.ensure_future(events.__anext__())
            await asyncio.sleep(0)
            manager._notify_server_changed("a1b2c3d4e5f60718")
            frame = await asyncio.wait_for(next_frame, timeout=1)
            await events.aclose()
        self.assertEqual(frame, 'event: servers_changed\ndata: {"server_id": "a1b2c3d4e5f60718"}\n\n')

    async def test_stale_refresh_401_does_not_expire_a_replacement_account(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        entered, resume = asyncio.Event(), asyncio.Event()
        armed = False

        async def handle(request):
            nonlocal armed
            if armed and request.url.path == "/desktop-pairing/v1/catalog":
                armed = False
                entered.set()
                await resume.wait()
                return httpx.Response(401)
            return internet.handle(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-1"))["id"]
            armed = True
            stale_refresh = asyncio.create_task(manager.refresh_server(server_id))
            await entered.wait()
            server.user_id = "user-2"
            replacement = await _pair(manager, ORIGIN_A, "op-2", server_id=server_id)
            resume.set()
            result = await stale_refresh
            record = manager._servers[server_id]
            await asyncio.gather(*list(manager._revocation_tasks))
        self.assertEqual(replacement["user_id"], "user-2")
        self.assertEqual((result["state"], result["user_id"]), ("online", "user-2"))
        self.assertEqual((record.state, record.user_id, record.access, record.refresh), ("online", "user-2", "access-2", "refresh-2"))
        self.assertEqual(result["total_count"], 1)

    async def test_cancel_during_begin_discovery_leaves_no_pending_sign_in(self) -> None:
        await self._cancel_during_begin("/.well-known/oauth-protected-resource/mcp")

    async def test_cancel_during_begin_registration_leaves_no_pending_sign_in(self) -> None:
        await self._cancel_during_begin("/register")

    async def _cancel_during_begin(self, path: str) -> None:
        internet = FakeInternet("ragtime-a.example")
        entered, resume = asyncio.Event(), asyncio.Event()

        async def handle(request):
            if request.url.path == path:
                entered.set()
                await resume.wait()
            return internet.handle(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            manager = PairedServersManager(client)
            task = asyncio.create_task(manager.begin(ORIGIN_A, CALLBACK, operation_id="op"))
            await entered.wait()
            manager.cancel("op")
            resume.set()
            with self.assertRaises(PairingError) as error:
                await task
        self.assertEqual(error.exception.code, "cancelled")
        self.assertEqual(manager._pending, {})
        self.assertEqual(manager._reserved_ops, set())
        self.assertEqual(manager._cancelled_operations, set())

    async def test_retired_sse_stream_revocation_leaves_replacement_account_intact(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        server = internet.servers["ragtime-a.example"]
        old_stream_open, old_stream_gate, replacement_gate = asyncio.Event(), asyncio.Event(), asyncio.Event()
        revoke = b'event: access_revoked\ndata: {"reason": "old grant"}\n\n'

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path != "/desktop-pairing/v1/events":
                return internet.handle(request)
            if request.headers["authorization"] == "Bearer access-1":
                old_stream_open.set()
                return httpx.Response(200, stream=_GatedEventStream(old_stream_gate, revoke), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, stream=_GatedEventStream(replacement_gate, b""), headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-1"))["id"]
            record = manager._servers[server_id]
            await manager.start_background_sync()
            await asyncio.wait_for(old_stream_open.wait(), 5)
            server.user_id = "user-2"
            replacement = await _pair(manager, ORIGIN_A, "op-2", server_id=server_id)
            old_stream_gate.set()
            for _ in range(5):
                await asyncio.sleep(0)
            await asyncio.gather(*list(manager._revocation_tasks))
            outcome = (record.state, record.user_id, record.access, record.refresh)
            await manager.close()
        self.assertEqual(replacement["user_id"], "user-2")
        self.assertEqual(outcome, ("online", "user-2", "access-2", "refresh-2"))

    async def test_retired_generation_events_are_discarded_before_any_mutation(self) -> None:
        internet = FakeInternet("ragtime-a.example")
        requested: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requested.append(request.url.path)
            return internet.handle(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            manager = PairedServersManager(client)
            server_id = (await _pair(manager, ORIGIN_A, "op-1"))["id"]
            record = manager._servers[server_id]
            retired = record.generation
            await _pair(manager, ORIGIN_A, "op-2", server_id=server_id)
            await asyncio.gather(*list(manager._revocation_tasks))
            before = (record.state, record.user_id, record.access, record.refresh, record.expires)
            requested.clear()
            self.assertFalse(await manager._handle_event(record, "access_revoked", "{}", retired))
            self.assertFalse(await manager._handle_event(record, "token_expired", "{}", retired))
            self.assertFalse(await manager._consume_events(record, retired))
            after = (record.state, record.user_id, record.access, record.refresh, record.expires)
        self.assertEqual(before, after)
        self.assertEqual(after[:4], ("online", "user-1", "access-2", "refresh-2"))
        self.assertEqual(requested, [])
