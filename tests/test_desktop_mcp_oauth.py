import asyncio
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from mcp.client.auth.exceptions import OAuthFlowError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyUrl

from ragtime.desktop_mcp_oauth import McpOAuthFlow


def test_token_storage_and_callback():
    async def run():
        updates = []
        flow = McpOAuthFlow("https://example.test/mcp", {}, on_update=updates.append)
        await flow.start()
        try:
            token = OAuthToken(access_token="secret", token_type="Bearer")
            await flow.set_tokens(token)
            stored_token = await flow.get_tokens()
            assert stored_token is not None
            assert stored_token.access_token == "secret"
            assert updates[-1]["tokens"]["access_token"] == "secret"
            await flow.redirect_handler("https://auth.example.test/authorize?state=abc")
            uri = urlsplit(flow.redirect_uri)
            reader, writer = await asyncio.open_connection("127.0.0.1", uri.port)
            writer.write(f"GET /callback?code=code123&state=abc HTTP/1.1\r\nHost: 127.0.0.1:{uri.port}\r\n\r\n".encode())
            await writer.drain()
            response = await reader.read()
            head, body = response.split(b"\r\n\r\n", 1)
            assert b"200 OK" in head
            assert b"Content-Type: text/html; charset=utf-8" in head
            assert f"Content-Length: {len(body)}".encode() in head
            assert b"script-src 'none'" in head
            assert b'data-tone="success"' in body
            assert b"<script" not in body
            writer.close()
            await writer.wait_closed()
            assert await flow.callback_handler() == ("code123", "abc")
        finally:
            await flow.close()

    asyncio.run(run())


def test_sdk_discovery_rejects_insecure_metadata_url():
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        auth = await flow.start()
        try:
            request = httpx.Request("GET", flow.server_url)
            exchange = auth.async_auth_flow(request)
            assert await anext(exchange) is request
            response = httpx.Response(
                401,
                headers={"www-authenticate": 'Bearer resource_metadata="http://127.0.0.1/private"'},
                request=request,
            )
            with pytest.raises(ValueError):
                await exchange.asend(response)
        finally:
            await flow.close()

    asyncio.run(run())


def test_storage_preserves_registration_and_cancellation_closes_listener():
    async def run():
        updates = []
        flow = McpOAuthFlow("https://example.test/mcp", {}, on_update=updates.append)
        await flow.start()
        port = urlsplit(flow.redirect_uri).port
        assert flow.redirect_uri is not None
        registration = OAuthClientInformationFull(client_id="client", client_secret="secret", redirect_uris=[AnyUrl(flow.redirect_uri)])
        await flow.set_client_info(registration)
        client_info = await flow.get_client_info()
        assert client_info is not None
        assert client_info.client_secret == "secret"
        assert updates[-1]["client_info"]["client_id"] == "client"
        await flow.close()
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", port)
        with pytest.raises(asyncio.CancelledError):
            await flow.callback_handler()

    asyncio.run(run())


def test_sdk_discovery_does_not_follow_redirects():
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        auth = await flow.start()
        try:
            request = httpx.Request("GET", flow.server_url)
            exchange = auth.async_auth_flow(request)
            await anext(exchange)
            outgoing = await exchange.asend(httpx.Response(401, request=request))
            with pytest.raises(ValueError):
                await exchange.asend(httpx.Response(302, headers={"location": "https://other.test/"}, request=outgoing))
        finally:
            await flow.close()

    asyncio.run(run())


def test_rejects_bad_host_state_and_http_authorization():
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        await flow.start()
        try:
            with pytest.raises(ValueError):
                await flow.redirect_handler("http://example.test/?state=abc")
            await flow.redirect_handler("https://example.test/?state=abc")
            port = urlsplit(flow.redirect_uri).port
            for host, state in [("evil.test", "abc"), (f"127.0.0.1:{port}", "wrong")]:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(f"GET /callback?code=x&state={state} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
                await writer.drain()
                response = await reader.read()
                assert b"400 Bad Request" in response
                assert b"This sign-in link is not valid" in response
                writer.close()
                await writer.wait_closed()
            assert flow._result is not None
            assert not flow._result.done()
        finally:
            await flow.close()

    asyncio.run(run())


@pytest.mark.parametrize(("provider_error", "heading"), [("access_denied", b"Sign-in was cancelled"), ("server_error", b"Sign-in could not be completed")])
def test_valid_denial_finishes_without_exposing_details(provider_error, heading):
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        await flow.start()
        await flow.redirect_handler("https://example.test/?state=abc")
        port = urlsplit(flow.redirect_uri).port
        waiter = asyncio.create_task(flow.callback_handler())
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(f"GET /callback?error={provider_error}&error_description=private&state=abc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
        await writer.drain()
        response = await reader.read()
        assert heading in response
        assert b"private" not in response
        writer.close()
        await writer.wait_closed()
        with pytest.raises(ValueError, match="OAuth authorization denied") as error:
            await asyncio.wait_for(waiter, 1)
        assert "private" not in str(error.value)

    asyncio.run(run())


def test_close_completes_with_open_connection():
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        await flow.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", urlsplit(flow.redirect_uri).port)
        await asyncio.sleep(0)
        waiter = asyncio.create_task(flow.callback_handler())
        await asyncio.wait_for(flow.close(), 1)
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert await asyncio.wait_for(reader.read(), 1) == b""
        writer.close()
        await writer.wait_closed()

    asyncio.run(run())


def test_saved_token_expiry_is_not_reset():
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        await flow.start()
        await flow.set_tokens(OAuthToken(access_token="token", token_type="Bearer", expires_in=60))
        expires_at = flow.record["token_expires_at"]
        await flow.close()
        restored = McpOAuthFlow(flow.server_url, flow.record)
        restored_auth = await restored.start()
        await restored_auth._initialize()
        assert abs(restored_auth.context.token_expiry_time - expires_at) < 0.01
        assert expires_at <= time.time() + 60
        await restored.close()

    asyncio.run(run())


def test_sdk_refresh_and_new_callback_registration_without_real_services():
    async def run():
        registrations = []
        refreshes = []
        client_number = 0
        fail_refresh = False

        async def handler(request):
            nonlocal client_number
            path = request.url.path
            if path.startswith("/.well-known/oauth-protected-resource"):
                return httpx.Response(404, request=request)
            if path.startswith("/.well-known/oauth-authorization-server"):
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "issuer": "https://example.test",
                        "authorization_endpoint": "https://example.test/authorize",
                        "token_endpoint": "https://example.test/token",
                        "registration_endpoint": "https://example.test/register",
                        "response_types_supported": ["code"],
                    },
                )
            if path == "/register":
                client_number += 1
                metadata = json.loads(request.content)
                registrations.append(metadata["redirect_uris"][0])
                return httpx.Response(201, request=request, json={**metadata, "client_id": f"client-{client_number}"})
            if path == "/token":
                data = parse_qs(request.content.decode())
                if data["grant_type"] == ["refresh_token"]:
                    refreshes.append(data["refresh_token"][0])
                    if fail_refresh:
                        return httpx.Response(400, request=request)
                else:
                    client_index = int(data["client_id"][0].split("-")[1]) - 1
                    assert data["redirect_uri"] == [registrations[client_index]]
                response = {
                    "access_token": f"access-{client_number}",
                    "token_type": "Bearer",
                    "expires_in": 60,
                }
                if data["grant_type"] != ["refresh_token"]:
                    response["refresh_token"] = f"refresh-{client_number}"
                return httpx.Response(200, request=request, json=response)
            if path == "/mcp":
                if request.headers.get("authorization") == f"Bearer access-{client_number}" and client_number:
                    return httpx.Response(200, request=request)
                return httpx.Response(401, request=request)
            raise AssertionError(path)

        async def authorize(flow):
            for _ in range(100):
                if flow.authorization_url:
                    params = parse_qs(urlsplit(flow.authorization_url).query)
                    client_index = int(params["client_id"][0].split("-")[1]) - 1
                    assert params["redirect_uri"] == [registrations[client_index]]
                    state = params["state"][0]
                    uri = urlsplit(flow.redirect_uri)
                    reader, writer = await asyncio.open_connection("127.0.0.1", uri.port)
                    writer.write(f"GET /callback?code=synthetic&state={state} HTTP/1.1\r\nHost: 127.0.0.1:{uri.port}\r\n\r\n".encode())
                    await writer.drain()
                    await reader.read()
                    writer.close()
                    await writer.wait_closed()
                    return
                await asyncio.sleep(0.001)
            raise AssertionError("authorization not requested")

        async def execute(flow, *, browser):
            auth = await flow.start()
            helper = asyncio.create_task(authorize(flow)) if browser else None
            try:
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler), auth=auth, follow_redirects=False) as client:
                    response = await client.get(flow.server_url)
                assert response.status_code == 200
                if helper:
                    await helper
            finally:
                if helper and not helper.done():
                    helper.cancel()
                    await asyncio.gather(helper, return_exceptions=True)
                await flow.close()

        first = McpOAuthFlow("https://example.test/mcp", {})
        await execute(first, browser=True)
        record = first.record
        record["token_expires_at"] = time.time() - 1
        silent = McpOAuthFlow(first.server_url, record)
        await execute(silent, browser=False)
        assert refreshes == ["refresh-1"]
        assert silent.record["tokens"]["refresh_token"] == "refresh-1"
        assert len(registrations) == 1
        # Force a new browser grant against an existing but incompatible callback.
        record = silent.record
        record["tokens"]["access_token"] = "rejected"
        reauth = McpOAuthFlow(first.server_url, record)
        await execute(reauth, browser=True)
        assert len(registrations) == 2
        assert registrations[0] != registrations[1]
        assert reauth.record["tokens"]["refresh_token"] == "refresh-2"
        expired = reauth.record
        expired["token_expires_at"] = time.time() - 1
        fail_refresh = True
        recovered = McpOAuthFlow(first.server_url, expired)
        await execute(recovered, browser=True)
        assert refreshes == ["refresh-1", "refresh-2"]
        assert len(registrations) == 3
        assert recovered.record["tokens"]["refresh_token"] == "refresh-3"

    asyncio.run(run())


@pytest.mark.parametrize(
    "issuer,token_origin,allow_register",
    [
        ("https://issuer.test", "https://issuer.test", False),
        ("https://resource.test", "https://issuer.test", False),
        ("https://resource.test", "https://resource.test", True),
    ],
)
def test_registration_fallback_rejects_separate_issuer(issuer, token_origin, allow_register):
    async def run():
        updates = []
        paths = []
        flow = McpOAuthFlow("https://resource.test/mcp", {}, on_update=updates.append)
        auth = await flow.start()

        async def handler(request):
            paths.append((request.url.host, request.url.path))
            if request.url.path == "/mcp":
                return httpx.Response(401, request=request)
            if request.url.path.startswith("/.well-known/oauth-protected-resource"):
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "resource": "https://resource.test/mcp",
                        "authorization_servers": [issuer],
                    },
                )
            if request.url.path.startswith("/.well-known/oauth-authorization-server"):
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "issuer": issuer,
                        "authorization_endpoint": f"{issuer}/authorize",
                        "token_endpoint": f"{token_origin}/token",
                        "response_types_supported": ["code"],
                    },
                )
            if request.url.path == "/register":
                return httpx.Response(400, request=request)
            raise AssertionError(request.url.path)

        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler), auth=auth, follow_redirects=False) as client:
                with pytest.raises(ValueError, match="OAuth authentication failed"):
                    await client.get(flow.server_url)
            assert (("resource.test", "/register") in paths) is allow_register
            assert not updates
            assert flow.authorization_url is None
        finally:
            await flow.close()

    asyncio.run(run())


def test_late_callback_handler_closes_without_reading_headers():
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        accepted = asyncio.Event()
        release = asyncio.Event()
        handle = flow._handle_callback

        async def delayed_handler(reader, writer):
            accepted.set()
            await release.wait()
            await handle(reader, writer)

        flow._handle_callback = delayed_handler
        await flow.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", urlsplit(flow.redirect_uri).port)
        await asyncio.wait_for(accepted.wait(), 1)
        closing = asyncio.create_task(flow.close())
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(closing, 1)
        assert await asyncio.wait_for(reader.read(), 1) == b""
        writer.close()
        await writer.wait_closed()

    asyncio.run(run())


def test_saved_credentials_are_not_loaded_for_other_resource():
    async def run():
        original = McpOAuthFlow("https://example.test/mcp", {})
        await original.start()
        await original.set_tokens(OAuthToken(access_token="secret", token_type="Bearer", expires_in=60))
        await original.close()
        other = McpOAuthFlow("https://example.test/different", original.record)
        auth = await other.start()
        await auth._initialize()
        assert auth.context.current_tokens is None
        assert auth.context.client_info is None
        await other.close()

    asyncio.run(run())


def test_saved_metadata_issuer_mismatch_fails_closed():
    async def run():
        original = McpOAuthFlow("https://example.test/mcp", {})
        await original.start()
        await original.set_tokens(OAuthToken(access_token="secret", token_type="Bearer", expires_in=60))
        await original.close()
        original.record["binding"]["oauth_metadata"] = {
            "issuer": "https://other.test",
            "authorization_endpoint": "https://other.test/authorize",
            "token_endpoint": "https://other.test/token",
            "response_types_supported": ["code"],
        }
        restored = McpOAuthFlow(original.server_url, original.record)
        auth = await restored.start()
        with pytest.raises(OAuthFlowError):
            await auth._initialize()
        assert auth.context.current_tokens is None
        await restored.close()

    asyncio.run(run())


def test_sdk_oauth_errors_are_not_logged(caplog):
    async def run():
        flow = McpOAuthFlow("https://example.test/mcp", {})
        auth = await flow.start()

        async def fail():
            raise ValueError("sensitive-provider-detail")

        auth._perform_authorization = fail

        async def handler(request):
            if request.url.path == "/register":
                return httpx.Response(
                    201,
                    request=request,
                    json={
                        "client_id": "test",
                        "redirect_uris": [flow.redirect_uri],
                    },
                )
            return httpx.Response(401 if request.url.path == "/mcp" else 404, request=request)

        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler), auth=auth, follow_redirects=False) as client:
                with pytest.raises(ValueError, match="OAuth authentication failed"):
                    await client.get(flow.server_url)
        finally:
            await flow.close()

    asyncio.run(run())
    assert "sensitive-provider-detail" not in caplog.text
