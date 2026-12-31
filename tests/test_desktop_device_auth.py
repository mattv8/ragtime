"""Desktop device sign-in router tests: synthetic HTTP and stub tokens only."""

import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
from fastapi import FastAPI

import ragtime.core.provider_device_flow as provider_device_flow
import ragtime.desktop_device_auth as desktop_device_auth
from ragtime.core.openai_codex_auth import OPENAI_CODEX_ISSUER
from ragtime.desktop_device_auth import GITHUB_COPILOT, OPENAI_CODEX, DesktopDeviceAuth, desktop_device_auth_lifetime, router
from ragtime.indexer.repository import IndexerRepository

STUB_TOKENS = ("STUB-OAUTH-TOKEN", "STUB-COPILOT-BEARER", "STUB-CODEX-ACCESS", "STUB-CODEX-REFRESH", "STUB-ACCOUNT-A-REFRESH")
SECRET_TEXT = "gho_SECRET_LEAK_VALUE"
COPILOT_START = "/desktop/provider-auth/github_copilot/start"
COPILOT_POLL = "/desktop/provider-auth/github_copilot/poll"
COPILOT_CANCEL = "/desktop/provider-auth/github_copilot/cancel"
COPILOT_CLEAR = "/desktop/provider-auth/github_copilot/clear"
COPILOT_STATUS = "/desktop/provider-auth/github_copilot/status"


class FakeRepository:
    """Settings stand-in; writes can be paused or made to fail at the boundary."""

    def __init__(self) -> None:
        self.values = SimpleNamespace(
            github_copilot_access_token="",
            github_copilot_refresh_token="",
            github_copilot_oauth_refresh_token="",
            github_copilot_token_expires_at=None,
            github_copilot_enterprise_url="",
            github_copilot_base_url="",
            openai_codex_access_token="",
            openai_codex_refresh_token="",
            openai_codex_token_expires_at=None,
            openai_codex_account_id="",
            openai_codex_base_url="",
        )
        self.updates: list[dict] = []
        self.gate: asyncio.Event | None = None
        self.entered: asyncio.Event | None = None
        self.fail_writes = False
        self.fail_post_write_read = False

    async def get_settings(self):
        return self.values

    async def _write(self, values: dict) -> None:
        if self.entered is not None:
            self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.fail_writes:
            raise RuntimeError("stub write failure")
        self.updates.append(dict(values))
        vars(self.values).update(values)

    async def write_settings(self, values: dict) -> None:
        """Write-only seam: returns once the write has committed, with no read-back."""
        await self._write(values)

    async def update_settings(self, values: dict):
        """Web contract: write, then read back. A read failure happens after the commit."""
        await self._write(values)
        if self.fail_post_write_read:
            raise RuntimeError("stub post-write read failure")
        return self.values


def install_http(monkeypatch, handler) -> None:
    """Route the device-flow module's HTTP client to a synthetic handler."""
    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    shim = SimpleNamespace(AsyncClient=factory, HTTPStatusError=httpx.HTTPStatusError)
    monkeypatch.setattr(provider_device_flow, "httpx", shim)


def copilot_handler(poll_responses=None):
    pending = list(poll_responses or [{"access_token": "STUB-OAUTH-TOKEN", "refresh_token": "ghr_stub", "expires_in": 3600}])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/login/device/code":
            return httpx.Response(
                200,
                json={
                    "device_code": "stub-device",
                    "user_code": "UC-1",
                    "verification_uri": "https://github.com/login/device",
                    "interval": 1,
                    "expires_in": 600,
                },
            )
        if request.url.path == "/login/oauth/access_token":
            return httpx.Response(200, json=pending.pop(0))
        raise AssertionError(request.url)

    return handler


class _CodexHandler:
    def __init__(self) -> None:
        self.ready = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/accounts/deviceauth/usercode":
            return httpx.Response(200, json={"device_auth_id": "stub-auth", "user_code": "CODEX-1", "interval": 1, "expires_in": 600})
        if request.url.path == "/api/accounts/deviceauth/token":
            if not self.ready:
                self.ready = True
                return httpx.Response(403, json={})
            return httpx.Response(200, json={"authorization_code": "stub-code", "code_verifier": "stub-verifier"})
        if request.url.path == "/oauth/token":
            return httpx.Response(200, json={"access_token": "STUB-CODEX-ACCESS", "refresh_token": "STUB-CODEX-REFRESH", "expires_in": 3600})
        raise AssertionError(request.url)


codex_handler = _CodexHandler()


def test_codex_poll_persists_nested_account_claim(monkeypatch):
    payload = base64.urlsafe_b64encode(json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": "nested-account"}}).encode()).decode().rstrip("=")
    handler = _CodexHandler()
    handler.ready = True

    def respond(request):
        if request.url.path == "/oauth/token":
            return httpx.Response(
                200, json={"access_token": "stub", "refresh_token": "stub-refresh", "id_token": f"header.{payload}.signature", "expires_in": 3600}
            )
        return handler(request)

    install_http(monkeypatch, respond)
    repo = FakeRepository()
    app = make_app(DesktopDeviceAuth(repository=repo))

    async def scenario():
        started = await call(app, "POST", "/desktop/provider-auth/openai_codex/start")
        response = await call(app, "POST", "/desktop/provider-auth/openai_codex/poll", json={"request_id": started.json()["request_id"]})
        assert response.json()["status"] == "connected"

    asyncio.run(scenario())
    assert repo.updates[0]["openai_codex_account_id"] == "nested-account"


def test_write_settings_clears_codex_expiry(monkeypatch):
    repo = IndexerRepository()
    updates = []

    class Appsettings:
        async def update(self, where, data):
            updates.append(data)

    async def get_db():
        return SimpleNamespace(appsettings=Appsettings())

    async def get_settings():
        return None

    monkeypatch.setattr(repo, "_get_db", get_db)
    monkeypatch.setattr(repo, "get_settings", get_settings)
    asyncio.run(repo.write_settings({"openai_codex_token_expires_at": None}))
    assert updates == [{"openaiCodexTokenExpiresAt": None}]


def use_copilot_exchange(monkeypatch, exchange=None) -> None:
    async def default_exchange(_token):
        return "STUB-COPILOT-BEARER", None

    monkeypatch.setattr(desktop_device_auth, "exchange_github_token_for_copilot_token", exchange or default_exchange)


def make_app(auth: DesktopDeviceAuth) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.desktop_device_auth = auth
    return app


async def call(app: FastAPI, method: str, path: str, json=None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, path, json=json)


async def start_copilot(app: FastAPI) -> str:
    started = await call(app, "POST", COPILOT_START, json={})
    assert started.status_code == 200
    return started.json()["request_id"]


def assert_no_stub_tokens(response: httpx.Response) -> None:
    for token in STUB_TOKENS:
        assert token not in response.text


def test_copilot_flow_connects_and_responses_hide_tokens(monkeypatch):
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)

    async def scenario():
        status = await call(app, "GET", COPILOT_STATUS)
        assert status.status_code == 200 and status.json()["connected"] is False
        assert status.json()["deployment_type"] == "github.com"
        assert_no_stub_tokens(status)

        started = await call(app, "POST", COPILOT_START, json={"deployment_type": "github.com"})
        assert started.status_code == 200
        body = started.json()
        assert body["user_code"] == "UC-1" and body["deployment_type"] == "github.com" and body["enterprise_url"] is None
        assert_no_stub_tokens(started)

        polled = await call(app, "POST", COPILOT_POLL, json={"request_id": body["request_id"]})
        assert polled.status_code == 200 and polled.json()["status"] == "connected"
        assert_no_stub_tokens(polled)

        status = await call(app, "GET", COPILOT_STATUS)
        assert status.json()["connected"] is True
        assert_no_stub_tokens(status)

    asyncio.run(scenario())
    assert repo.updates[0]["github_copilot_access_token"] == "STUB-COPILOT-BEARER"
    assert repo.updates[0]["github_copilot_refresh_token"] == "STUB-OAUTH-TOKEN"


def test_new_copilot_sign_in_without_oauth_refresh_clears_previous_account(monkeypatch):
    """Cross-account regression: account B must not inherit account A's OAuth refresh token."""
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler(poll_responses=[{"access_token": "STUB-OAUTH-TOKEN", "expires_in": 3600}]))
    repo = FakeRepository()
    repo.values.github_copilot_oauth_refresh_token = "STUB-ACCOUNT-A-REFRESH"
    app = make_app(DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client"))

    async def scenario():
        request_id = await start_copilot(app)
        polled = await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})
        assert polled.json()["status"] == "connected"
        assert_no_stub_tokens(polled)

    asyncio.run(scenario())
    assert repo.values.github_copilot_oauth_refresh_token == ""
    assert "STUB-ACCOUNT-A-REFRESH" not in str(repo.updates)


def test_codex_flow_connects_through_retry_without_leaking_tokens(monkeypatch):
    codex_handler.ready = False
    install_http(monkeypatch, codex_handler)
    repo = FakeRepository()
    app = make_app(DesktopDeviceAuth(repository=repo))

    async def scenario():
        started = await call(app, "POST", "/desktop/provider-auth/openai_codex/start")
        assert started.status_code == 200
        request_id = started.json()["request_id"]
        assert started.json()["verification_uri"] == f"{OPENAI_CODEX_ISSUER}/codex/device"

        first = await call(app, "POST", "/desktop/provider-auth/openai_codex/poll", json={"request_id": request_id})
        assert first.json()["status"] == "pending" and first.json()["retry_after_seconds"] is not None

        second = await call(app, "POST", "/desktop/provider-auth/openai_codex/poll", json={"request_id": request_id})
        assert second.json()["status"] == "connected"
        assert_no_stub_tokens(second)

        status = await call(app, "GET", "/desktop/provider-auth/openai_codex/status")
        assert status.json()["connected"] is True
        assert_no_stub_tokens(status)

    asyncio.run(scenario())
    assert repo.updates[0]["openai_codex_access_token"] == "STUB-CODEX-ACCESS"


def test_only_public_deployments_and_canonical_providers_are_routed(monkeypatch):
    install_http(monkeypatch, copilot_handler())
    app = make_app(DesktopDeviceAuth(repository=FakeRepository()))

    async def scenario():
        enterprise = await call(app, "POST", COPILOT_START, json={"deployment_type": "enterprise", "enterprise_url": None})
        assert enterprise.status_code == 400
        other_host = await call(app, "POST", COPILOT_START, json={"enterprise_url": "ghe.example.test"})
        assert other_host.status_code == 422
        unknown = await call(app, "GET", "/desktop/provider-auth/claude_code/status")
        assert unknown.status_code == 404
        unknown_start = await call(app, "POST", "/desktop/provider-auth/other/start")
        assert unknown_start.status_code == 404

    asyncio.run(scenario())


def test_verification_origin_accepts_only_https_expected_host():
    host = "github.com"
    assert desktop_device_auth._trusted_https_url("https://github.com/login/device", host)
    assert desktop_device_auth._trusted_https_url("https://GitHub.com:443/login/device", host)
    for refused in (
        "http://github.com/login/device",
        "https://github.com.evil.test/login/device",
        "https://user:pass@github.com/login/device",
        "https://github.com:8443/login/device",
        "https://evil.test/?next=github.com",
        "javascript:alert(1)",
        "https://github.com:notaport/x",
    ):
        assert not desktop_device_auth._trusted_https_url(refused, host), refused


def test_unexpected_verification_origin_is_refused_and_not_kept_pending(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "device_code": "stub-device",
                "user_code": "UC-2",
                "verification_uri": "https://github.com.evil.test/login/device",
                "interval": 1,
                "expires_in": 600,
            },
        )

    install_http(monkeypatch, handler)
    auth = DesktopDeviceAuth(repository=FakeRepository())
    app = make_app(auth)

    async def scenario():
        response = await call(app, "POST", COPILOT_START, json={})
        assert response.status_code == 502
        assert "evil" not in response.text
        assert auth._copilot_pending == {}

    asyncio.run(scenario())


def test_codex_verification_must_match_issuer_host(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"device_auth_id": "stub", "user_code": "CODEX-2", "interval": 1, "expires_in": 600})

    install_http(monkeypatch, handler)
    monkeypatch.setitem(desktop_device_auth.VERIFICATION_HOSTS, "openai_codex", "evil.test")
    auth = DesktopDeviceAuth(repository=FakeRepository())
    app = make_app(auth)

    async def scenario():
        response = await call(app, "POST", "/desktop/provider-auth/openai_codex/start")
        assert response.status_code == 502
        assert auth._codex_pending == {}

    asyncio.run(scenario())


def test_start_and_poll_failures_are_sanitized(monkeypatch):
    def failing_start(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"refused {SECRET_TEXT}")

    install_http(monkeypatch, failing_start)
    app = make_app(DesktopDeviceAuth(repository=FakeRepository()))

    async def scenario():
        response = await call(app, "POST", COPILOT_START, json={})
        assert response.status_code == 502
        assert SECRET_TEXT not in response.text and "refused" not in response.text

    asyncio.run(scenario())

    def start_then_failing_poll(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/login/device/code":
            return httpx.Response(200, json={"device_code": "d", "user_code": "U", "interval": 1, "expires_in": 600})
        raise httpx.ConnectError(f"reset {SECRET_TEXT}")

    install_http(monkeypatch, start_then_failing_poll)
    app = make_app(DesktopDeviceAuth(repository=FakeRepository()))

    async def poll_scenario():
        request_id = await start_copilot(app)
        polled = await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})
        assert polled.json()["status"] == "failed"
        assert SECRET_TEXT not in polled.text
        assert polled.json()["message"] == "GitHub Copilot sign-in failed. Start again."

    asyncio.run(poll_scenario())


def test_cancel_before_admission_wins_and_blocks_the_save(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    request_ids: list[str] = []

    async def exchange(_token):
        # Cancel lands while the poll is in its exchange, before admission.
        cancelled = await call(app, "POST", COPILOT_CANCEL, json={"request_id": request_ids[0]})
        assert cancelled.json()["outcome"] == "won"
        assert cancelled.json()["status"] == "cancelled"
        return "STUB-COPILOT-BEARER", None

    use_copilot_exchange(monkeypatch, exchange)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        request_ids.append(await start_copilot(app))
        polled = await call(app, "POST", COPILOT_POLL, json={"request_id": request_ids[0]})
        assert polled.json()["status"] == "failed"
        assert polled.json()["message"] == "GitHub Copilot sign-in was cancelled. Start again."
        assert auth._copilot_pending == {}

    asyncio.run(scenario())
    assert repo.updates == []


def test_cancel_during_admitted_commit_waits_and_reports_too_late(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        repo.gate = asyncio.Event()
        repo.entered = asyncio.Event()
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(repo.entered.wait(), 2)

        cancel_task = asyncio.ensure_future(call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id}))
        await asyncio.sleep(0.05)
        assert not cancel_task.done(), "cancel must drain the admitted write before reporting"

        repo.gate.set()
        cancelled = await asyncio.wait_for(cancel_task, 2)
        polled = await asyncio.wait_for(poll_task, 2)
        assert cancelled.json()["outcome"] == "too_late"
        assert cancelled.json()["status"] == "connected"
        assert polled.json()["status"] == "connected"
        assert_no_stub_tokens(cancelled)

    asyncio.run(scenario())
    assert repo.values.github_copilot_access_token == "STUB-COPILOT-BEARER"


def test_cancel_after_admitted_write_failure_reports_already_ended(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        repo.gate = asyncio.Event()
        repo.entered = asyncio.Event()
        repo.fail_writes = True
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(repo.entered.wait(), 2)
        cancel_task = asyncio.ensure_future(call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id}))
        await asyncio.sleep(0.05)
        assert not cancel_task.done()
        repo.gate.set()
        cancelled = await asyncio.wait_for(cancel_task, 2)
        polled = await asyncio.wait_for(poll_task, 2)
        assert cancelled.json()["outcome"] == "already_ended"
        assert cancelled.json()["status"] == "cancelled"
        assert polled.json()["status"] == "failed"
        assert_no_stub_tokens(polled)

    asyncio.run(scenario())
    assert repo.values.github_copilot_access_token == ""


def test_cancel_after_settled_sign_in_and_unknown_requests_report_accurately(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        request_id = await start_copilot(app)
        polled = await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})
        assert polled.json()["status"] == "connected"
        late = await call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id})
        assert late.json()["outcome"] == "too_late" and late.json()["status"] == "connected"
        unknown = await call(app, "POST", COPILOT_CANCEL, json={"request_id": "never-issued"})
        assert unknown.json()["outcome"] == "already_ended" and unknown.json()["status"] == "cancelled"

    asyncio.run(scenario())


def test_clear_waits_for_admitted_commit_and_is_the_last_write(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        repo.gate = asyncio.Event()
        repo.entered = asyncio.Event()
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(repo.entered.wait(), 2)
        clear_task = asyncio.ensure_future(call(app, "POST", COPILOT_CLEAR))
        await asyncio.sleep(0.05)
        assert not clear_task.done()
        repo.gate.set()
        cleared = await asyncio.wait_for(clear_task, 2)
        polled = await asyncio.wait_for(poll_task, 2)
        assert cleared.json()["success"] is True
        assert polled.json()["status"] == "connected"

        status = await call(app, "GET", COPILOT_STATUS)
        assert status.json()["connected"] is False

    asyncio.run(scenario())
    assert [bool(update.get("github_copilot_access_token")) for update in repo.updates] == [True, False]


def test_clear_does_not_wait_for_network_and_blocks_the_pending_poll_save(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    in_exchange = asyncio.Event()
    release = asyncio.Event()

    async def exchange(_token):
        in_exchange.set()
        await release.wait()
        return "STUB-COPILOT-BEARER", None

    use_copilot_exchange(monkeypatch, exchange)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(in_exchange.wait(), 2)
        cleared = await asyncio.wait_for(call(app, "POST", COPILOT_CLEAR), 2)
        assert cleared.json()["success"] is True
        release.set()
        polled = await asyncio.wait_for(poll_task, 2)
        assert polled.json()["status"] == "failed"
        assert_no_stub_tokens(polled)

    asyncio.run(scenario())
    assert len(repo.updates) == 1
    assert repo.updates[0]["github_copilot_access_token"] == ""


def test_clear_empties_only_the_chosen_provider(monkeypatch):
    repo = FakeRepository()
    repo.values.openai_codex_access_token = "STUB-CODEX-ACCESS"
    app = make_app(DesktopDeviceAuth(repository=repo))

    async def scenario():
        response = await call(app, "POST", COPILOT_CLEAR)
        assert response.status_code == 200 and "cleared" in response.json()["message"]

    asyncio.run(scenario())
    assert set(repo.updates[0]) == set(desktop_device_auth._CLEAR_FIELDS["github_copilot"])
    assert repo.values.openai_codex_access_token == "STUB-CODEX-ACCESS"


def test_close_waits_for_admitted_commit_and_then_blocks_new_work(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        repo.gate = asyncio.Event()
        repo.entered = asyncio.Event()
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(repo.entered.wait(), 2)
        close_task = asyncio.ensure_future(auth.close())
        await asyncio.sleep(0.05)
        assert not close_task.done(), "close must wait for the admitted write"
        repo.gate.set()
        await asyncio.wait_for(close_task, 2)
        polled = await asyncio.wait_for(poll_task, 2)
        assert polled.json()["status"] == "connected"

        assert (await call(app, "POST", COPILOT_START, json={})).status_code == 503
        assert (await call(app, "GET", COPILOT_STATUS)).status_code == 503
        assert (await call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id})).status_code == 503

    asyncio.run(scenario())


def test_close_does_not_wait_for_network_and_blocks_the_pending_poll(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    in_exchange = asyncio.Event()
    release = asyncio.Event()

    async def exchange(_token):
        in_exchange.set()
        await release.wait()
        return "STUB-COPILOT-BEARER", None

    use_copilot_exchange(monkeypatch, exchange)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(in_exchange.wait(), 2)
        await asyncio.wait_for(auth.close(), 2)
        release.set()
        polled = await asyncio.wait_for(poll_task, 2)
        assert polled.json()["status"] == "failed"
        assert_no_stub_tokens(polled)

    asyncio.run(scenario())
    assert repo.updates == []


def test_lifecycle_cleanup_and_pending_cancel_outcome(monkeypatch):
    install_http(monkeypatch, copilot_handler())
    app = FastAPI()
    app.include_router(router)

    async def scenario():
        async with desktop_device_auth_lifetime(app):
            auth = app.state.desktop_device_auth
            assert isinstance(auth, DesktopDeviceAuth)
            missing = await call(app, "POST", COPILOT_POLL, json={"request_id": "nope"})
            assert missing.status_code == 404
            started = await call(app, "POST", COPILOT_START, json={})
            request_id = started.json()["request_id"]
            won = await call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id})
            assert won.json()["outcome"] == "won"
            gone = await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})
            assert gone.status_code == 404

            pending = await call(app, "POST", COPILOT_START, json={})
            assert pending.json()["request_id"] in auth._copilot_pending
        assert auth.closed
        assert auth._copilot_pending == {}
        after_close = await call(app, "GET", COPILOT_STATUS)
        assert after_close.status_code == 503

    asyncio.run(scenario())


def test_post_write_read_failure_keeps_the_committed_outcome(monkeypatch):
    """A read-back failure after a committed write must not report the sign-in as failed."""
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())
    repo = FakeRepository()
    repo.fail_post_write_read = True
    app = make_app(DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client"))

    async def scenario():
        request_id = await start_copilot(app)
        polled = await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})
        assert polled.json()["status"] == "connected"
        cancelled = await call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id})
        assert cancelled.json()["outcome"] == "too_late"
        assert cancelled.json()["status"] == "connected"

    asyncio.run(scenario())
    assert repo.values.github_copilot_access_token == "STUB-COPILOT-BEARER"


def test_caller_cancellation_after_admission_still_settles_the_commit(monkeypatch):
    """The poll caller disconnects while the write is admitted; the write still finishes and is reported."""
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())
    repo = FakeRepository()
    app = make_app(DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client"))

    async def scenario():
        repo.gate = asyncio.Event()
        repo.entered = asyncio.Event()
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(repo.entered.wait(), 2)
        poll_task.cancel()
        await asyncio.sleep(0.01)
        repo.gate.set()
        await asyncio.sleep(0.05)
        assert repo.values.github_copilot_access_token == "STUB-COPILOT-BEARER"

        cancelled = await call(app, "POST", COPILOT_CANCEL, json={"request_id": request_id})
        assert cancelled.json()["outcome"] == "too_late"
        assert cancelled.json()["status"] == "connected"

    asyncio.run(scenario())


def test_write_settings_has_no_read_back_and_update_settings_keeps_its_contract(monkeypatch):
    """The write-only seam returns after the commit; the web update_settings still reads back."""
    repo = IndexerRepository()
    events: list[str] = []
    settings_value = object()

    class Appsettings:
        async def update(self, where, data):
            events.append("update")

    async def get_db():
        return SimpleNamespace(appsettings=Appsettings())

    async def get_settings():
        events.append("read")
        if "update" in events and not allow_read_back:
            raise RuntimeError("read after committed write")
        return settings_value

    allow_read_back = False
    monkeypatch.setattr(repo, "_get_db", get_db)
    monkeypatch.setattr(repo, "get_settings", get_settings)

    asyncio.run(repo.write_settings({"llm_model": "stub-model"}))
    assert events == ["read", "update"]

    events.clear()
    allow_read_back = True
    assert asyncio.run(repo.update_settings({"llm_model": "stub-model"})) is settings_value
    assert events == ["read", "update", "read"]


def test_hold_for_disconnect_drains_admitted_commit_and_blocks_new_commits(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        repo.gate = asyncio.Event()
        repo.entered = asyncio.Event()
        request_id = await start_copilot(app)
        poll_task = asyncio.ensure_future(call(app, "POST", COPILOT_POLL, json={"request_id": request_id}))
        await asyncio.wait_for(repo.entered.wait(), 2)

        events: list[str] = []

        async def hold() -> None:
            async with auth.hold_for_disconnect(GITHUB_COPILOT):
                events.append("held")
                # The request was invalidated, so a poll cannot start a new commit while held.
                repo.gate = None
                await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})

        hold_task = asyncio.ensure_future(hold())
        await asyncio.sleep(0.05)
        assert events == [], "hold must wait for the admitted commit before yielding"

        repo.gate.set()
        await asyncio.wait_for(hold_task, 2)
        polled = await asyncio.wait_for(poll_task, 2)

        assert events == ["held"]
        assert polled.json()["status"] == "connected"
        assert [bool(update.get("github_copilot_access_token")) for update in repo.updates] == [True]
        assert auth._pending[GITHUB_COPILOT] == {}

    asyncio.run(scenario())


def test_hold_for_disconnect_invalidates_pending_requests(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    use_copilot_exchange(monkeypatch)
    install_http(monkeypatch, copilot_handler())

    async def scenario():
        request_id = await start_copilot(app)
        assert request_id in auth._pending[GITHUB_COPILOT]
        async with auth.hold_for_disconnect(GITHUB_COPILOT):
            assert auth._pending[GITHUB_COPILOT] == {}
            polled = await call(app, "POST", COPILOT_POLL, json={"request_id": request_id})
            assert '"connected"' not in polled.text
        assert repo.updates == []

    asyncio.run(scenario())


def test_clear_purges_active_runtime_snapshot_and_verified_models(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    tool_clears: list[str] = []
    fake_rag = SimpleNamespace(
        _app_settings={
            "llm_provider": GITHUB_COPILOT,
            "github_copilot_access_token": "OLD-COPILOT",
            "openai_codex_access_token": "KEEP-CODEX",
            "_desktop_verified_models": {"github_copilot::gpt-a": 1000, "openai_codex::gpt-b": 2000},
        },
        llm=object(),
        desktop_context=object(),
        agent_executor=object(),
        agent_executor_ui=object(),
        _request_prompt_cache={("key",): "prompt"},
        desktop_tools=SimpleNamespace(clear=lambda: tool_clears.append("cleared")),
    )
    monkeypatch.setattr(desktop_device_auth, "rag", fake_rag)

    response = asyncio.run(call(app, "POST", COPILOT_CLEAR))

    assert response.status_code == 200
    settings = fake_rag._app_settings
    assert settings["github_copilot_access_token"] == ""
    assert settings["openai_codex_access_token"] == "KEEP-CODEX"
    assert settings["_desktop_verified_models"] == {"openai_codex::gpt-b": 2000}
    assert fake_rag.llm is None
    assert fake_rag.desktop_context is None
    assert fake_rag.agent_executor is None
    assert fake_rag.agent_executor_ui is None
    assert fake_rag._request_prompt_cache == {}
    assert tool_clears == ["cleared"]


def test_clear_keeps_active_llm_when_another_provider_is_selected(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    llm = object()
    fake_rag = SimpleNamespace(
        _app_settings={"llm_provider": OPENAI_CODEX, "github_copilot_access_token": "OLD"},
        llm=llm,
        desktop_context=None,
        agent_executor=None,
        agent_executor_ui=None,
        _request_prompt_cache={},
        desktop_tools=None,
    )
    monkeypatch.setattr(desktop_device_auth, "rag", fake_rag)

    response = asyncio.run(call(app, "POST", COPILOT_CLEAR))

    assert response.status_code == 200
    assert fake_rag.llm is llm
    assert fake_rag._app_settings["github_copilot_access_token"] == ""


def test_clear_without_runtime_settings_is_a_safe_no_op(monkeypatch):
    repo = FakeRepository()
    auth = DesktopDeviceAuth(repository=repo, copilot_client_id="stub-client")
    app = make_app(auth)
    monkeypatch.setattr(desktop_device_auth, "rag", SimpleNamespace(_app_settings=None))

    response = asyncio.run(call(app, "POST", COPILOT_CLEAR))

    assert response.status_code == 200
    assert repo.updates == [desktop_device_auth._CLEAR_FIELDS[GITHUB_COPILOT]]


def test_reauthentication_replaces_snapshot_and_invalidates_verified_account(monkeypatch):
    for provider in (GITHUB_COPILOT, OPENAI_CODEX):
        repo = FakeRepository()
        auth = DesktopDeviceAuth(repository=repo)
        token_field = f"{provider}_access_token"
        old = {
            "llm_provider": provider,
            token_field: "account-a",
            "_desktop_verified_models": {f"{provider}::model": 1000, "other::model": 2000},
            "_desktop_verified_identities": {provider: "account-a", "other": "keep"},
        }
        fake_rag = SimpleNamespace(
            _app_settings=old,
            llm=object(),
            desktop_context=object(),
            agent_executor=object(),
            agent_executor_ui=object(),
            _request_prompt_cache={"key": "value"},
            desktop_tools=None,
        )
        monkeypatch.setattr(desktop_device_auth, "rag", fake_rag)
        auth._pending[provider]["request"] = {}
        result = asyncio.run(auth._commit(provider, {token_field: "account-b"}, "request", 0))
        assert result.decision == "committed"
        assert fake_rag._app_settings[token_field] == "account-b"
        assert fake_rag._app_settings["_desktop_verified_models"] == {"other::model": 2000}
        assert fake_rag._app_settings["_desktop_verified_identities"] == {"other": "keep"}
        assert fake_rag.llm is None
        assert old[token_field] == "account-a"
        assert old["_desktop_verified_identities"][provider] == "account-a"
