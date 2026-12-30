from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest
from fastapi.responses import FileResponse

import ragtime.main as main
from tests.test_share_link_analytics_routes import _build_request


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("route", ["token", "slug"])
async def test_shared_conversation_uses_vite_shell_after_authorization(monkeypatch, route):
    monkeypatch.setenv("RAGTIME_DEV_VITE_PORT", "8123")
    monkeypatch.setattr(main.settings, "enable_https", False)
    requests = []
    token_authorize = mock.AsyncMock()
    slug_authorize = mock.AsyncMock()

    def respond(request):
        (token_authorize if route == "token" else slug_authorize).assert_awaited_once()
        requests.append(request)
        return httpx.Response(200, text="<html>vite shell</html>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    share = SimpleNamespace(id="share-1", conversationId="conversation-1")
    with (
        mock.patch("httpx.AsyncClient", return_value=client),
        mock.patch.object(main, "_share_current_user_from_request", mock.AsyncMock(return_value=None)),
        mock.patch.object(main, "share_auth_token_from_request", return_value=None),
        mock.patch.object(main.userspace_service, "_resolve_public_share_record_by_token", mock.AsyncMock(return_value=("conversation", share))),
        mock.patch.object(main.userspace_service, "_resolve_public_share_record_by_slug", mock.AsyncMock(return_value=("conversation", share))),
        mock.patch.object(main.userspace_service, "authorize_shared_conversation_access", token_authorize),
        mock.patch.object(main.userspace_service, "authorize_shared_conversation_access_by_slug", slug_authorize),
        mock.patch.object(main.userspace_service, "record_public_share_hit", mock.AsyncMock()),
    ):
        request = _build_request("/shared/token" if route == "token" else "/alice/chat")
        response = await (
            main._shared_launch_redirect_by_token("token", request, "")
            if route == "token"
            else main._shared_launch_redirect_by_slug("alice", "chat", request, "")
        )
        await asyncio.sleep(0)

    assert response.status_code == 200
    assert response.body == b"<html>vite shell</html>"
    assert str(requests[0].url) == "http://127.0.0.1:8123/index.html"
    assert "text/html" not in requests[0].headers["accept"]


@pytest.mark.anyio
async def test_vite_redirect_falls_back_to_dist(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGTIME_DEV_VITE_PORT", "8123")
    monkeypatch.setattr(main.settings, "enable_https", False)
    monkeypatch.setattr(main, "DIST_DIR", tmp_path)
    (tmp_path / "index.html").write_text("built shell")
    requests = []

    def redirect(request):
        requests.append(request)
        return httpx.Response(307, headers={"location": "http://example.com/"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(redirect))
    with mock.patch("httpx.AsyncClient", return_value=client):
        response = await main._shared_chat_shell_response()

    assert isinstance(response, FileResponse)
    assert response.path == tmp_path / "index.html"
    assert len(requests) == 1


@pytest.mark.anyio
async def test_https_vite_uses_loopback_and_local_certificate_mode(monkeypatch):
    monkeypatch.setenv("RAGTIME_DEV_VITE_PORT", "8123")
    monkeypatch.setattr(main.settings, "enable_https", True)
    monkeypatch.setattr(main.settings, "ssl_cert_file", "")
    monkeypatch.setattr(main.settings, "ssl_key_file", "")
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, text="secure vite")

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with mock.patch("httpx.AsyncClient", return_value=client) as client_factory:
        response = await main._shared_chat_shell_response()

    assert response.body == b"secure vite"
    assert str(requests[0].url) == "https://127.0.0.1:8123/index.html"
    assert client_factory.call_args.kwargs["verify"] is False
    assert client_factory.call_args.kwargs["trust_env"] is False
    assert client_factory.call_args.kwargs["follow_redirects"] is False


@pytest.mark.anyio
async def test_stalled_vite_request_uses_dist_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGTIME_DEV_VITE_PORT", "8123")
    monkeypatch.setattr(main.settings, "enable_https", False)
    monkeypatch.setattr(main, "DIST_DIR", tmp_path)
    (tmp_path / "index.html").write_text("built shell")

    async def stall(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("The stalled request must be cancelled")

    client = httpx.AsyncClient(transport=httpx.MockTransport(stall))
    real_timeout = asyncio.timeout
    with (
        mock.patch("httpx.AsyncClient", return_value=client),
        mock.patch.object(main.asyncio, "timeout", side_effect=lambda _: real_timeout(0.001)),
    ):
        async with real_timeout(0.1):
            response = await main._shared_chat_shell_response()

    assert isinstance(response, FileResponse)
    assert response.path == tmp_path / "index.html"


@pytest.mark.anyio
@pytest.mark.parametrize("port", [None, "bad", "8123"])
async def test_unavailable_vite_keeps_existing_fallback(monkeypatch, tmp_path, port):
    if port is None:
        monkeypatch.delenv("RAGTIME_DEV_VITE_PORT", raising=False)
    else:
        monkeypatch.setenv("RAGTIME_DEV_VITE_PORT", port)
    monkeypatch.setattr(main.settings, "enable_https", False)
    monkeypatch.setattr(main, "DIST_DIR", tmp_path)

    def unavailable(request):
        raise httpx.ConnectError("unavailable", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(unavailable))
    with mock.patch("httpx.AsyncClient", return_value=client) as client_factory:
        response = await main._shared_chat_shell_response()

    assert response.status_code == 503
    if port != "8123":
        client_factory.assert_not_called()
        await client.aclose()
