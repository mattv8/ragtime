import asyncio
import hashlib
import json
import logging
import re
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from ragtime.config.settings import settings
from ragtime.userspace import development_transfer
from ragtime.userspace import development_transfer_routes as routes
from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_transfer import (
    UPLOAD_CONTENT_TYPE,
    TransferRejected,
    TransferService,
    get_transfer_service,
)
from ragtime.userspace.development_transfer_identity import DevelopmentTransferIdentityError
from ragtime.userspace.development_transfer_routes import GRANT_HEADER, TransferCORSMiddleware, _public_failure, router
from ragtime.userspace.development_transfer_store import TransferError, TransferStore

SURFACE = "development"
ROUTE = "/mcp"
WORKSPACE = "ws-1"
UPLOAD_BODY = json.dumps({"files": [{"path": "notes.txt", "content": "hello"}]}).encode("utf-8")
EXPORT_BODY = json.dumps({"workspace_id": WORKSPACE, "files": [], "complete": True}).encode("utf-8")
ROLE_RANK = {"viewer": 1, "editor": 2, "owner": 3}


class DenyError(Exception):
    def public_detail(self) -> dict[str, str]:
        return {"code": "content_denied", "message": "Denied."}


def credential_principal(**overrides):
    base = dict(
        user_id="user-1",
        is_admin=False,
        credential_id="cred-1",
        workspace_id=WORKSPACE,
        scopes=frozenset({"read", "write"}),
        auth_source="workspace_credential",
        credential_selector="sel-1",
    )
    return DevelopmentPrincipal(**{**base, **overrides})


def oauth_principal(**overrides):
    base = dict(user_id="user-1", is_admin=False, auth_source="user", oauth_grant_id="grant-1", general_tools_allowed=True)
    return DevelopmentPrincipal(**{**base, **overrides})


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(coro):
    return asyncio.run(coro)


async def chunked(data: bytes, size: int):
    for start in range(0, len(data), size):
        yield data[start : start + size]


class LiveState:
    """Stands in for the live identity and role stores; tests mutate it to model revocation."""

    def __init__(self):
        self.identities: dict[str, DevelopmentPrincipal] = {}
        self.roles: dict[tuple[str, str], str] = {(WORKSPACE, "user-1"): "editor"}

    async def resolve(self, auth_kind, auth_ref):
        principal = self.identities.get(auth_ref)
        if principal is None:
            raise DevelopmentTransferIdentityError("transfer identity is not authorized")
        return principal

    async def enforce_workspace_role(self, workspace_id, user_id, required_role, is_admin=False, *, sync_runtime_bootstrap=True):
        assert not sync_runtime_bootstrap
        if is_admin:
            return None
        role = self.roles.get((workspace_id, user_id))
        if role is None or ROLE_RANK[role] < ROLE_RANK[required_role]:
            raise HTTPException(status_code=403, detail="forbidden")
        return None


@pytest.fixture
def env(tmp_path, monkeypatch):
    live = LiveState()
    live.identities = {"sel-1": credential_principal(), "grant-1": oauth_principal()}
    authorize = mock.AsyncMock(return_value=None)
    monkeypatch.setattr(development_transfer, "resolve_transfer_principal", live.resolve)
    monkeypatch.setattr(development_transfer, "userspace_service", SimpleNamespace(enforce_workspace_role=live.enforce_workspace_role))
    monkeypatch.setattr(development_transfer, "authorize_external_content", authorize)
    store = TransferStore(tmp_path / "data")
    service = TransferService(store)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_transfer_service] = lambda: service
    return SimpleNamespace(store=store, service=service, live=live, authorize=authorize, client=TestClient(app))


def staged_args():
    return dict(workspace_id=WORKSPACE, surface=SURFACE, route=ROUTE)


def issue_upload(env, principal=None, body=UPLOAD_BODY):
    principal = principal or credential_principal()
    return run(env.service.issue_upload(principal, workspace_id=WORKSPACE, sha256=digest(body), size=len(body), surface=SURFACE, route=ROUTE))


def issue_export(env, principal=None, body=EXPORT_BODY):
    principal = principal or credential_principal()
    return run(env.service.issue_export(principal, workspace_id=WORKSPACE, payload=body, surface=SURFACE, route=ROUTE))


def put_upload(client, grant, body=UPLOAD_BODY, content_type=UPLOAD_CONTENT_TYPE, extra=None):
    headers = {"content-type": content_type, GRANT_HEADER: grant.bearer, **(extra or {})}
    return client.put(grant.path, content=body, headers=headers)


def get_export(client, grant, headers=None):
    return client.get(grant.path, headers={GRANT_HEADER: grant.bearer, **(headers or {})})


def test_upload_rejects_post_and_cross_origin(env):
    grant = issue_upload(env)
    headers = {GRANT_HEADER: grant.bearer, "content-type": UPLOAD_CONTENT_TYPE}
    assert env.client.post(grant.path, content=UPLOAD_BODY, headers=headers).status_code == 405
    assert env.client.put(grant.path, content=UPLOAD_BODY, headers={**headers, "origin": "https://evil.example"}).status_code == 403
    assert env.client.put(grant.path, content=UPLOAD_BODY, headers={**headers, "origin": "http://testserver"}).status_code == 200


@pytest.mark.parametrize("setting", ["enable_https", "session_cookie_secure"])
def test_https_policy_refuses_and_revokes_grant(env, monkeypatch, setting):
    monkeypatch.setattr(settings, setting, True)
    grant = issue_upload(env)
    response = put_upload(env.client, grant)
    assert response.status_code == 403
    assert response.json()["detail"] == {"code": "https_required"}
    assert put_upload(env.client, grant, extra={"x-forwarded-proto": "https, http"}).status_code == 404
    replacement = issue_upload(env)
    assert put_upload(env.client, replacement, extra={"x-forwarded-proto": "https, http", "origin": "https://testserver"}).status_code == 200


def test_export_https_refusal_revokes_grant_and_direct_https_succeeds(env, monkeypatch):
    monkeypatch.setattr(settings, "enable_https", True)
    grant = issue_export(env)
    assert get_export(env.client, grant).json()["detail"] == {"code": "https_required"}
    with TestClient(env.client.app, base_url="https://testserver") as client:
        assert get_export(client, grant).status_code == 404
        assert get_export(client, issue_export(env)).content == EXPORT_BODY


def test_insecure_request_revokes_bearer_independently_of_path(env, monkeypatch):
    monkeypatch.setattr(settings, "session_cookie_secure", True)
    grant = issue_export(env)
    response = env.client.get("/indexes/userspace/development/transfers/" + "0" * 32, headers={GRANT_HEADER: grant.bearer})
    assert response.status_code == 403
    assert get_export(env.client, grant, headers={"x-forwarded-proto": "https"}).status_code == 404


def test_forwarded_https_origin_must_match_effective_scheme(env, monkeypatch):
    monkeypatch.setattr(settings, "enable_https", True)
    grant = issue_upload(env)
    assert put_upload(env.client, grant, extra={"x-forwarded-proto": "https", "origin": "http://testserver"}).status_code == 403
    assert put_upload(env.client, grant, extra={"x-forwarded-proto": "https", "origin": "https://testserver"}).status_code == 200


def test_insecure_multiple_grant_headers_revoke_each(env, monkeypatch):
    monkeypatch.setattr(settings, "enable_https", True)
    first, second = issue_export(env), issue_export(env)
    response = env.client.get(first.path, headers=[(GRANT_HEADER, first.bearer), (GRANT_HEADER, second.bearer)])
    assert response.status_code == 403
    for grant in (first, second):
        assert get_export(env.client, grant, headers={"x-forwarded-proto": "https"}).status_code == 404


def test_revocation_failure_does_not_log_bearer(env, monkeypatch, caplog):
    monkeypatch.setattr(settings, "enable_https", True)
    grant = issue_export(env)
    monkeypatch.setattr(env.store, "_write_state", mock.Mock(side_effect=RuntimeError(grant.bearer)))
    with caplog.at_level(logging.ERROR):
        response = get_export(env.client, grant)
    assert response.status_code == 403
    assert EXPORT_BODY not in response.content
    assert "category=revocation" in caplog.text
    assert grant.bearer not in caplog.text
    assert TransferStore(env.store._base).lookup(grant.resource_id, grant.bearer).resource_id == grant.resource_id


@pytest.mark.parametrize("failure", ["state", "payload"])
def test_storage_integrity_failure_has_safe_diagnostic(env, caplog, failure):
    grant = issue_export(env)
    root = env.store._base / "development-transfers"
    if failure == "state":
        (root / "state.json").write_text("[]")
    else:
        (root / f"{grant.resource_id}.payload").write_bytes(b"secret-tampered-payload")
    with caplog.at_level(logging.ERROR):
        response = get_export(env.client, grant)
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "transfer_unavailable"
    assert re.search(r"transfer_failure category=storage correlation_id=[0-9a-f]{32}", caplog.text)
    assert grant.bearer not in caplog.text
    assert "secret-tampered-payload" not in caplog.text


def test_download_admission_released_if_redemption_cancelled(env, monkeypatch):
    grant = issue_export(env)

    async def exercise():
        pending = asyncio.Event()

        async def blocked(*args):
            pending.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(env.service, "redeem_download", blocked)
        request = httpx.AsyncClient(transport=httpx.ASGITransport(app=env.client.app), base_url="http://testserver")
        async with request:
            task = asyncio.create_task(request.get(grant.path, headers={GRANT_HEADER: grant.bearer}))
            await asyncio.wait_for(pending.wait(), 5)
            assert routes._active_requests == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert routes._active_requests == 0

    run(exercise())


@pytest.mark.parametrize("outcome", ["complete", "disconnect", "cancel", "error", "legacy_disconnect"])
def test_download_admission_lasts_through_asgi_send(env, outcome):
    grant = issue_export(env)

    async def exercise():
        pending = asyncio.Event()
        proceed = asyncio.Event()
        disconnect = asyncio.Event()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.0" if outcome == "legacy_disconnect" else "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": grant.path,
            "raw_path": grant.path.encode(),
            "query_string": b"",
            "headers": [(GRANT_HEADER.lower().encode(), grant.bearer.encode()), (b"host", b"testserver")],
            "server": ("testserver", 80),
            "client": ("testclient", 1),
        }

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                pending.set()
                await proceed.wait()
                if outcome == "disconnect":
                    raise OSError("disconnected")
                if outcome == "error":
                    raise ValueError("send failed")

        task = asyncio.create_task(env.client.app(scope, receive, send))
        await asyncio.wait_for(pending.wait(), 5)
        assert routes._active_requests == 1
        if outcome == "cancel":
            task.cancel()
        elif outcome == "legacy_disconnect":
            disconnect.set()
        else:
            proceed.set()
        if outcome in ("complete", "legacy_disconnect"):
            await task
        else:
            error = {"cancel": asyncio.CancelledError, "disconnect": ClientDisconnect, "error": ValueError}[outcome]
            with pytest.raises(error):
                await task
        assert routes._active_requests == 0

    run(exercise())


@pytest.mark.parametrize("failure", ["storage", "identity", "role"])
def test_unexpected_failures_log_only_category_and_random_id(env, monkeypatch, caplog, failure):
    grant = issue_export(env)
    secret = f"secret-body-header-{grant.bearer}"
    if failure == "storage":
        monkeypatch.setattr(env.store, "lookup", mock.Mock(side_effect=RuntimeError(secret)))
    elif failure == "identity":
        monkeypatch.setattr(development_transfer, "resolve_transfer_principal", mock.AsyncMock(side_effect=RuntimeError(secret)))
    else:
        monkeypatch.setattr(development_transfer.userspace_service, "enforce_workspace_role", mock.AsyncMock(side_effect=RuntimeError(secret)))
    with caplog.at_level(logging.ERROR):
        response = get_export(env.client, grant, headers={"x-private-test": secret})
    assert response.status_code in (404, 503)
    records = [record.getMessage() for record in caplog.records if "transfer_failure" in record.getMessage()]
    assert len(records) == 1
    assert re.fullmatch(r"transfer_failure category=(transfer|identity|role) correlation_id=[0-9a-f]{32}", records[0])
    assert secret not in caplog.text
    assert grant.bearer not in caplog.text


def test_expected_identity_denial_is_not_logged(env, monkeypatch, caplog):
    grant = issue_export(env)
    monkeypatch.setattr(development_transfer, "resolve_transfer_principal", mock.AsyncMock(side_effect=DevelopmentTransferIdentityError("denied")))
    with caplog.at_level(logging.ERROR):
        assert get_export(env.client, grant).status_code == 404
    assert not [record for record in caplog.records if "transfer_failure" in record.getMessage()]


def test_transfer_admission_refuses_without_service_work(env, monkeypatch):
    grant = issue_upload(env)
    monkeypatch.setattr(routes, "_active_requests", routes.MAX_CONCURRENT_REQUESTS)
    lookup = mock.AsyncMock()
    monkeypatch.setattr(env.service, "redeem_upload", lookup)
    assert put_upload(env.client, grant).status_code == 503
    lookup.assert_not_awaited()


def test_transfer_admission_refuses_concurrent_request(env, monkeypatch):
    grant = issue_upload(env)
    monkeypatch.setattr(routes, "MAX_CONCURRENT_REQUESTS", 1)

    async def exercise():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def redeem(*args, **kwargs):
            entered.set()
            await release.wait()

        monkeypatch.setattr(env.service, "redeem_upload", redeem)
        transport = httpx.ASGITransport(app=env.client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            headers = {GRANT_HEADER: grant.bearer, "content-type": UPLOAD_CONTENT_TYPE}
            first = asyncio.create_task(client.put(grant.path, content=UPLOAD_BODY, headers=headers))
            await entered.wait()
            try:
                second = await client.put(grant.path, content=UPLOAD_BODY, headers=headers)
                assert second.status_code == 503
            finally:
                release.set()
                assert (await first).status_code == 200

    run(exercise())


def test_transfer_cors_is_excluded_for_preflight_and_errors():
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(TransferCORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    client = TestClient(app)
    path = "/indexes/userspace/development/transfers/" + "a" * 32
    preflight = client.options(path, headers={"origin": "https://evil.example", "access-control-request-method": "PUT"})
    assert "access-control-allow-origin" not in preflight.headers
    assert "no-store" in preflight.headers["cache-control"]
    error = client.get(path, headers={"origin": "https://evil.example"})
    assert "access-control-allow-origin" not in error.headers
    assert "no-store" in error.headers["cache-control"]
    normal = client.options("/other", headers={"origin": "https://evil.example", "access-control-request-method": "PUT"})
    assert normal.headers["access-control-allow-origin"] == "*"


def test_transfer_cors_is_excluded_when_mounted():
    child = FastAPI()
    child.include_router(router)
    child.add_middleware(TransferCORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    parent = FastAPI()
    parent.mount("/mount", child)
    response = TestClient(parent).options(
        "/mount/indexes/userspace/development/transfers/" + "a" * 32,
        headers={"origin": "https://evil.example", "access-control-request-method": "PUT"},
    )
    assert "access-control-allow-origin" not in response.headers
    assert "no-store" in response.headers["cache-control"]


def test_upload_body_receive_has_deadline(monkeypatch):
    async def stalled_stream():
        await asyncio.sleep(1)
        yield b""

    async def consume():
        return [chunk async for chunk in routes._timed_chunks(cast(Any, SimpleNamespace(stream=stalled_stream)))]

    monkeypatch.setattr(routes, "UPLOAD_TIMEOUT_SECONDS", 0.001)
    with pytest.raises(TransferRejected) as exc:
        run(consume())
    assert exc.value.status_code == 408


@pytest.mark.parametrize("code,status", [("content_denied", 403), ("content_unclassifiable", 422), ("policy_changed", 409), ("provider_unavailable", 503)])
def test_transfer_protection_error_statuses(code, status):
    class ProtectionFailure(Exception):
        def public_detail(self):
            return {"code": code, "message": "Unavailable."}

    assert _public_failure(ProtectionFailure()).status_code == status


def take_staged(env, principal=None):
    principal = principal or credential_principal()
    return run(env.service.take_staged(env.staged_resource, principal, **staged_args()))


@pytest.fixture
def staged(env):
    """A completed upload; the staged resource id is attached to the environment."""
    grant = issue_upload(env)
    assert put_upload(env.client, grant).status_code == 200
    env.staged_resource = grant.resource_id
    return grant


def test_credential_upload_stages_bytes_and_take_consumes_once(env):
    grant = issue_upload(env)
    assert grant.direction == "upload" and grant.bytes == len(UPLOAD_BODY)

    response = put_upload(env.client, grant)

    assert response.status_code == 200
    assert grant.bearer not in response.text
    env.staged_resource = grant.resource_id
    assert not hasattr(env.service, "read_staged")
    assert take_staged(env) == UPLOAD_BODY
    with pytest.raises(TransferError):
        take_staged(env)


def test_content_authorization_uses_stored_surface_route_workspace_and_fixed_tool(env):
    grant = issue_upload(env)
    put_upload(env.client, grant)

    call = env.authorize.await_args_list[-1]
    assert call.args[0] == json.loads(UPLOAD_BODY)
    assert call.kwargs["direction"] == "inbound"
    assert call.kwargs["surface"] == SURFACE
    assert call.kwargs["mcp_route"] == ROUTE
    assert call.kwargs["resource_id"] == WORKSPACE
    assert call.kwargs["tool_id"] == "transfer_stage_create"
    assert call.kwargs["operation"] == "transfer_upload"


def test_oauth_account_principal_without_workspace_uploads_and_exports(env):
    account = oauth_principal()
    assert account.workspace_id is None

    grant = issue_upload(env, principal=account)
    assert put_upload(env.client, grant).status_code == 200
    env.staged_resource = grant.resource_id
    assert take_staged(env, principal=account) == UPLOAD_BODY

    export = issue_export(env, principal=account)
    response = get_export(env.client, export)
    assert response.status_code == 200
    assert response.content == EXPORT_BODY
    kwargs = env.authorize.await_args.kwargs
    assert kwargs["tool_id"] == "files_export" and kwargs["direction"] == "outbound"


def test_oauth_grant_revocation_blocks_redemption_until_grant_is_live_again(env):
    export = issue_export(env, principal=oauth_principal())
    env.live.identities.pop("grant-1")

    assert get_export(env.client, export).status_code == 404
    env.live.identities["grant-1"] = oauth_principal()
    assert get_export(env.client, export).status_code == 200


def test_credential_rotation_invalidates_grant_until_identity_resolves_again(env):
    grant = issue_upload(env)
    env.live.identities.pop("sel-1")
    env.live.identities["sel-2"] = credential_principal()

    assert put_upload(env.client, grant).status_code == 404
    env.live.identities.pop("sel-2")
    env.live.identities["sel-1"] = credential_principal()
    assert put_upload(env.client, grant).status_code == 200


def test_role_removal_after_mint_blocks_upload_but_not_viewer_export(env):
    grant = issue_upload(env)
    export = issue_export(env)
    env.live.roles[(WORKSPACE, "user-1")] = "viewer"

    assert put_upload(env.client, grant).status_code == 404
    assert get_export(env.client, export).status_code == 200


def test_role_removal_refuses_issuance_and_staged_take(env, staged):
    env.live.roles[(WORKSPACE, "user-1")] = "viewer"

    with pytest.raises(TransferError):
        issue_upload(env)
    with pytest.raises(TransferError):
        take_staged(env)
    env.live.roles[(WORKSPACE, "user-1")] = "editor"
    assert take_staged(env) == UPLOAD_BODY


def test_workspace_bound_principal_cannot_issue_for_other_workspace(env):
    with pytest.raises(TransferError):
        run(env.service.issue_export(credential_principal(), workspace_id="ws-other", payload=EXPORT_BODY, surface=SURFACE, route=ROUTE))


def test_live_workspace_mismatch_is_refused_but_account_null_workspace_is_not(env):
    grant = issue_upload(env)
    env.live.identities["sel-1"] = credential_principal(workspace_id="ws-other")
    assert put_upload(env.client, grant).status_code == 404

    env.live.identities["sel-1"] = credential_principal(workspace_id=None)
    assert put_upload(env.client, grant).status_code == 200


def test_live_scope_removal_refuses_write_and_read_scope_is_separate(env):
    grant = issue_upload(env)
    env.live.identities["sel-1"] = credential_principal(scopes=frozenset({"read"}))

    assert put_upload(env.client, grant).status_code == 404
    env.live.identities["sel-1"] = credential_principal()
    assert put_upload(env.client, grant).status_code == 200


def test_live_user_switch_is_refused(env):
    grant = issue_upload(env)
    env.live.identities["sel-1"] = credential_principal(user_id="user-2")

    assert put_upload(env.client, grant).status_code == 404


def test_identity_failure_detail_is_not_echoed(env):
    grant = issue_upload(env)
    env.live.identities.pop("sel-1")

    response = put_upload(env.client, grant)

    assert response.status_code == 404
    assert "sel-1" not in response.text and "transfer identity" not in response.text


def test_issued_path_is_relative_nonsecret_and_matches_route(env):
    grant = issue_upload(env)
    export = issue_export(env)

    assert grant.path == f"/indexes/userspace/development/transfers/{grant.resource_id}"
    assert grant.method == "PUT" and export.method == "GET"
    for issued in (grant, export):
        assert issued.path.startswith("/")
        assert "://" not in issued.path and "?" not in issued.path and issued.bearer not in issued.path
    assert put_upload(env.client, grant).status_code == 200


def test_wrong_content_type_is_rejected_without_consuming_grant(env):
    grant = issue_upload(env)

    rejected = put_upload(env.client, grant, content_type="text/plain")
    assert rejected.status_code == 415
    assert rejected.json()["detail"]["code"] == "unsupported_media_type"
    assert put_upload(env.client, grant).status_code == 200


def test_content_encoding_is_rejected_without_consuming_grant(env):
    grant = issue_upload(env)

    rejected = put_upload(env.client, grant, extra={"content-encoding": "gzip"})
    assert rejected.status_code == 415
    assert rejected.json()["detail"]["code"] == "unsupported_encoding"
    assert put_upload(env.client, grant).status_code == 200


def test_digest_mismatch_fails_and_consumes_grant(env):
    grant = issue_upload(env)

    response = put_upload(env.client, grant, body=UPLOAD_BODY.replace(b"hello", b"HELLO"))

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "digest_mismatch"
    assert put_upload(env.client, grant).status_code == 404


def test_invalid_json_with_matching_digest_is_rejected(env):
    body = b"{not json"
    grant = run(env.service.issue_upload(credential_principal(), workspace_id=WORKSPACE, sha256=digest(body), size=len(body), surface=SURFACE, route=ROUTE))

    response = put_upload(env.client, grant, body=body)

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_json"
    assert env.authorize.await_count == 0


def test_denied_inbound_content_is_fixed_error_and_never_staged(env):
    grant = issue_upload(env)
    env.authorize.side_effect = DenyError()

    response = put_upload(env.client, grant)

    assert response.status_code == 403
    assert response.json()["detail"] == {"code": "content_denied", "message": "Denied."}
    env.staged_resource = grant.resource_id
    with pytest.raises(TransferError):
        take_staged(env)


def test_denied_staged_take_leaves_payload_unconsumed(env, staged):
    env.authorize.side_effect = DenyError()

    with pytest.raises(DenyError):
        take_staged(env)

    env.authorize.side_effect = None
    assert take_staged(env) == UPLOAD_BODY


def test_overflowing_stream_is_rejected_and_consumes_grant(env):
    grant = issue_upload(env)

    with pytest.raises(TransferRejected) as caught:
        run(
            env.service.redeem_upload(
                grant.resource_id,
                grant.bearer,
                content_type=UPLOAD_CONTENT_TYPE,
                content_encoding=None,
                content_length=None,
                chunks=chunked(UPLOAD_BODY + b" " * 10, 7),
            )
        )
    assert caught.value.code == "too_large"
    assert put_upload(env.client, grant).status_code == 404


def test_short_stream_reports_size_mismatch(env):
    grant = issue_upload(env)

    with pytest.raises(TransferRejected) as caught:
        run(
            env.service.redeem_upload(
                grant.resource_id,
                grant.bearer,
                content_type=UPLOAD_CONTENT_TYPE,
                content_encoding=None,
                content_length=None,
                chunks=chunked(UPLOAD_BODY[:-1], 1024),
            )
        )
    assert caught.value.code == "size_mismatch"


def test_wrong_direction_grant_cannot_use_upload_bytes(env):
    export = issue_export(env)

    assert put_upload(env.client, export).status_code == 404


def test_missing_or_query_grant_is_refused(env):
    grant = issue_upload(env)

    missing = env.client.put(grant.path, content=UPLOAD_BODY, headers={"content-type": UPLOAD_CONTENT_TYPE})
    assert missing.status_code == 401
    query = env.client.put(f"{grant.path}?grant={grant.bearer}", content=UPLOAD_BODY, headers={"content-type": UPLOAD_CONTENT_TYPE})
    assert query.status_code == 400
    assert put_upload(env.client, grant).status_code == 200


def test_cookie_and_authorization_headers_do_not_authenticate(env):
    grant = issue_upload(env)

    response = env.client.put(
        grant.path,
        content=UPLOAD_BODY,
        headers={"content-type": UPLOAD_CONTENT_TYPE, "authorization": f"Bearer {grant.bearer}", "cookie": f"ragtime_session={grant.bearer}"},
    )

    assert response.status_code == 401
    assert put_upload(env.client, grant).status_code == 200


def test_export_download_returns_exact_bytes_once_with_no_store(env):
    grant = issue_export(env)

    response = get_export(env.client, grant)

    assert response.status_code == 200
    assert response.content == EXPORT_BODY
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["content-length"] == str(len(EXPORT_BODY))
    assert grant.bearer not in response.text
    assert get_export(env.client, grant).status_code == 404


def test_download_requires_header_and_rejects_query_bearer(env):
    grant = issue_export(env)

    assert env.client.get(grant.path).status_code == 401
    assert env.client.get(f"{grant.path}?grant={grant.bearer}").status_code == 400
    assert get_export(env.client, grant).status_code == 200


def test_denied_outbound_export_is_withheld_after_single_use(env):
    grant = issue_export(env)
    env.authorize.side_effect = DenyError()

    response = get_export(env.client, grant)

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "content_denied"
    assert EXPORT_BODY not in response.content
    env.authorize.side_effect = None
    assert get_export(env.client, grant).status_code == 404


def test_export_is_revalidated_with_stored_origin_on_download(env):
    grant = issue_export(env)
    env.authorize.reset_mock()

    assert get_export(env.client, grant).status_code == 200

    kwargs = env.authorize.await_args.kwargs
    assert kwargs["direction"] == "outbound"
    assert kwargs["surface"] == SURFACE
    assert kwargs["mcp_route"] == ROUTE
    assert kwargs["resource_id"] == WORKSPACE
    assert kwargs["tool_id"] == "files_export"


def test_export_issuance_requires_read_scope_and_role(env):
    with pytest.raises(TransferError):
        issue_export(env, principal=credential_principal(scopes=frozenset({"write"})))
    del env.live.roles[(WORKSPACE, "user-1")]
    with pytest.raises(TransferError):
        issue_export(env)


def test_export_issuance_denial_writes_no_state(env):
    env.authorize.side_effect = DenyError()

    with pytest.raises(DenyError):
        issue_export(env)

    assert not (env.store._root / "state.json").exists()


def test_export_payload_must_be_json(env):
    with pytest.raises(TransferRejected) as caught:
        issue_export(env, body=b"{broken")
    assert caught.value.code == "invalid_json"


def test_non_numeric_content_length_is_refused_without_consuming_grant(env):
    grant = issue_upload(env)

    response = env.client.put(
        grant.path,
        content=UPLOAD_BODY,
        headers={"content-type": UPLOAD_CONTENT_TYPE, GRANT_HEADER: grant.bearer, "content-length": "not-a-number"},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "size_mismatch"
    assert put_upload(env.client, grant).status_code == 200


def test_malformed_grant_and_resource_never_reach_store(env, monkeypatch):
    lookup = mock.Mock(side_effect=AssertionError("unexpected lookup"))
    monkeypatch.setattr(env.store, "lookup", lookup)
    for path, grant in [
        ("/indexes/userspace/development/transfers/not-an-id", "a" * 43),
        ("/indexes/userspace/development/transfers/" + "a" * 32, "invalid!"),
    ]:
        response = env.client.get(path, headers={GRANT_HEADER: grant})
        assert response.status_code in (400, 401, 404)
    lookup.assert_not_called()


def test_grant_repr_does_not_expose_bearer(env):
    grant = issue_upload(env)
    assert grant.bearer not in repr(grant)


def test_oversized_content_length_is_rejected_without_lookup(env, monkeypatch):
    grant = issue_upload(env)
    lookup = mock.Mock(side_effect=AssertionError("unexpected lookup"))
    monkeypatch.setattr(env.store, "lookup", lookup)
    response = env.client.put(
        grant.path,
        content=b"",
        headers={GRANT_HEADER: grant.bearer, "content-type": UPLOAD_CONTENT_TYPE, "content-length": "9" * 5000},
    )
    assert response.status_code == 400
    lookup.assert_not_called()
