import unittest
from urllib.parse import parse_qs, urlsplit

import httpx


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
