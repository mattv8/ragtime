import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from ragtime import desktop_claude_executable, desktop_provider_catalog
from ragtime import desktop_subscription_models as discovery
from ragtime.core import claude_code
from ragtime.indexer import routes


def codex_jwt(account):
    payload = base64.urlsafe_b64encode(json.dumps({"chatgpt_account_id": account}).encode()).decode().rstrip("=")
    return f"header.{payload}.signature"


@pytest.mark.anyio
async def test_codex_discovery_recovers_account_from_snapshot(monkeypatch):
    requests = []
    client = httpx.AsyncClient
    monkeypatch.setattr(
        discovery.httpx,
        "AsyncClient",
        lambda **kwargs: client(
            transport=httpx.MockTransport(
                lambda request: (requests.append(request), httpx.Response(200, json={"models": [{"slug": "codex", "context_window": 1234}]}))[1]
            ),
            **kwargs,
        ),
    )
    monkeypatch.setattr(discovery, "connection_identity", lambda provider, endpoint, credential: credential)
    token = codex_jwt("recovered")
    snapshot = settings("openai_codex") | {"openai_codex_access_token": token, "openai_codex_account_id": ""}
    result = await discovery.discover("openai_codex", snapshot)
    assert result.identity == discovery.identity_for_snapshot("openai_codex", snapshot) == json.dumps([token, "recovered"], separators=(",", ":"))
    assert requests[0].headers["chatgpt-account-id"] == "recovered"


@pytest.mark.parametrize("stored,claim", [("bad\r\nid", "valid"), ("   ", "valid"), ("", "bad\nid"), ("", "Valid_Id\r\n")])
def test_codex_discovery_rejects_invalid_accounts(stored, claim):
    snapshot = settings("openai_codex") | {"openai_codex_access_token": codex_jwt(claim), "openai_codex_account_id": stored}
    with pytest.raises(ValueError):
        discovery._connection("openai_codex", snapshot)


@pytest.mark.anyio
async def test_copilot_uses_snapshot_token_and_returns_bound_identity(monkeypatch):
    fetch = AsyncMock(return_value=SimpleNamespace(success=True, models=[SimpleNamespace(id="model", name="Model", context_limit=1024, max_output_tokens=100)]))
    monkeypatch.setattr(discovery, "_copilot_fetch", fetch)
    monkeypatch.setattr(discovery, "connection_identity", lambda provider, endpoint, credential: "bound:" + credential)
    result = await discovery.discover(
        "github_copilot",
        {
            "github_copilot_access_token": "secret",
            "github_copilot_token_expires_at": datetime.now(timezone.utc) + timedelta(hours=1),
        },
    )
    assert result.identity == "bound:secret"
    assert result.models.models[0].context_limit == 1024
    fetch.assert_awaited_once_with("secret", discovery.COPILOT_DEFAULT_BASE_URL)


def settings(provider):
    return {
        f"{provider}_access_token": "secret",
        f"{provider}_token_expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        "openai_codex_account_id": "account_1",
    }


@pytest.mark.anyio
@pytest.mark.parametrize("provider", ["github_copilot", "openai_codex"])
@pytest.mark.parametrize(
    "change",
    [
        {"token_expires_at": "2000-01-01T00:00:00Z"},
        {"token_expires_at": "invalid"},
        {"token_expires_at": "2099-01-01T00:00:00"},
        {"access_token": ""},
        {"base_url": "https://evil.example"},
    ],
)
async def test_invalid_connection_never_fetches(monkeypatch, provider, change):
    snapshot = settings(provider)
    snapshot.update({f"{provider}_{key}": value for key, value in change.items()})
    fetch = AsyncMock(side_effect=AssertionError("unexpected fetch"))
    monkeypatch.setattr(discovery, "_copilot_fetch", fetch)
    monkeypatch.setattr(discovery, "_codex_fetch", fetch)
    with pytest.raises(ValueError):
        await discovery.discover(provider, snapshot)
    fetch.assert_not_awaited()


@pytest.mark.anyio
async def test_codex_live_fetch_and_account_bound_identity(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"models": [{"slug": "codex", "context_window": 1234}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(discovery.httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    monkeypatch.setattr(discovery, "connection_identity", lambda provider, endpoint, credential: credential)
    result = await discovery.discover("openai_codex", settings("openai_codex"))
    assert result.models.models[0].context_limit == 1234
    assert result.identity == '["secret","account_1"]'
    assert requests[0].headers["chatgpt-account-id"] == "account_1"
    assert str(requests[0].url).startswith(discovery.OPENAI_CODEX_MODELS_ENDPOINT)


@pytest.mark.anyio
async def test_rejects_enterprise_and_missing_codex_account(monkeypatch):
    copilot = settings("github_copilot") | {"github_copilot_enterprise_url": "https://github.example"}
    codex = settings("openai_codex") | {"openai_codex_account_id": ""}
    for provider, snapshot in [("github_copilot", copilot), ("openai_codex", codex)]:
        with pytest.raises(ValueError):
            await discovery.discover(provider, snapshot)


@pytest.fixture
def claude_profile(tmp_path, monkeypatch):
    executable = tmp_path / "approved"
    executable.write_text("fixture")
    executable.chmod(0o700)
    desktop_claude_executable.approve(tmp_path, str(executable))
    desktop_claude_executable.register_desktop_resolution(tmp_path)
    launch = SimpleNamespace(profile_root=tmp_path, encryption_key="profile-key")
    monkeypatch.setattr(discovery, "desktop_launch", lambda: launch, raising=False)
    monkeypatch.setattr(desktop_provider_catalog, "desktop_launch", lambda: launch)
    credential = tmp_path / desktop_claude_executable.CLAUDE_CONFIG_DIR_NAME / ".credentials.json"
    credential.write_text(json.dumps({"claudeAiOauth": {"accessToken": "STUB-token", "expiresAt": 4102444800000}}))
    yield executable, credential
    claude_code.set_claude_code_host_profile(None)


@pytest.mark.anyio
async def test_claude_profile_token_is_bound_to_approved_executable(claude_profile, monkeypatch):
    fetch = AsyncMock(return_value=[discovery.ProviderModel(id="claude-model", name="claude-model", context_limit=1024)])
    monkeypatch.setattr(discovery, "_claude_fetch", fetch, raising=False)
    result = await discovery.discover("claude_code", {})
    assert result.identity == discovery.identity_for_snapshot("claude_code", {})
    assert "STUB-token" not in repr(result)
    fetch.assert_awaited_once_with("STUB-token")
    claude_profile[0].write_text("changed")
    with pytest.raises(ValueError):
        discovery.identity_for_snapshot("claude_code", {})


@pytest.mark.anyio
async def test_claude_requires_launch_binding_and_file_without_ambient_fallback(claude_profile, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "ambient-secret")
    monkeypatch.setattr(claude_code.shutil, "which", lambda *_: pytest.fail("PATH accessed"))
    monkeypatch.setattr(claude_code.asyncio, "create_subprocess_exec", AsyncMock(side_effect=AssertionError("spawn")))
    fetch = AsyncMock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(discovery, "_claude_fetch", fetch)
    claude_profile[1].unlink()
    with pytest.raises(ValueError):
        await discovery.discover("claude_code", {})
    monkeypatch.setattr(discovery, "desktop_launch", lambda: None)
    with pytest.raises(ValueError):
        await discovery.discover("claude_code", {})
    fetch.assert_not_awaited()


@pytest.mark.anyio
async def test_claude_rejects_binding_of_another_profile(claude_profile, tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "desktop_launch", lambda: SimpleNamespace(profile_root=tmp_path / "other"))
    with pytest.raises(ValueError, match="binding"):
        await discovery.discover("claude_code", {})


@pytest.mark.anyio
async def test_claude_fixed_http_and_no_untrusted_title(claude_profile, monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "claude-model", "display_name": "STUB-token private title"}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(discovery.httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    builder = AsyncMock(return_value=[SimpleNamespace(id="claude-model", context_limit=1000, max_output_tokens=100)])
    monkeypatch.setattr(routes, "_build_anthropic_models_from_payload", builder)
    result = await discovery.discover("claude_code", {})
    assert requests[0].url == discovery.CLAUDE_MODELS_ENDPOINT
    assert requests[0].headers["authorization"] == "Bearer STUB-token"
    assert result.models.models[0].name == "Claude Model"
    assert "STUB-token" not in repr(result)
    assert builder.await_args is not None
    assert builder.await_args.args[0]["data"][0]["display_name"] == "claude-model"


@pytest.mark.anyio
async def test_codex_fetch_resolves_friendly_name_and_blocks_token_leak(monkeypatch):
    def respond(request):
        return httpx.Response(
            200,
            json={
                "models": [
                    {"slug": "gpt-6.2-sol", "display_name": "Arbitrary Untrusted Title", "context_window": 272000},
                    {"slug": "gpt-5.3-codex", "display_name": "secret-token title", "context_window": 272000},
                    {"slug": "bad/slug", "context_window": 272000},
                ]
            },
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(discovery.httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    models = await discovery._codex_fetch("secret-token", "account_1")
    assert [(model.id, model.name) for model in models] == [
        ("gpt-6.2-sol", "GPT 6.2 Sol"),
        ("gpt-5.3-codex", "GPT 5.3 Codex"),
    ]
    assert "secret-token" not in repr(models)
    assert "Arbitrary Untrusted Title" not in repr(models)


@pytest.mark.anyio
async def test_claude_rotated_credential_invalidates_inflight_discovery(claude_profile, monkeypatch):
    async def fetch(token):
        claude_profile[1].write_text('{"claudeAiOauth":{"accessToken":"replacement","expiresAt":4102444800000}}')
        return [discovery.ProviderModel(id="claude-model", name="claude-model")]

    monkeypatch.setattr(discovery, "_claude_fetch", fetch)
    with pytest.raises(discovery.SubscriptionIdentityChangedError, match="Subscription identity changed during discovery"):
        await discovery.discover("claude_code", {})


@pytest.mark.anyio
@pytest.mark.parametrize(
    "oauth",
    [
        {"accessToken": "STUB-token"},
        {"accessToken": "STUB-token", "expiresAt": "soon"},
        {"accessToken": "STUB-token", "expiresAt": 1_700_000_060_000},
    ],
    ids=["missing-expiry", "malformed-expiry", "sixty-seconds"],
)
async def test_claude_discovery_rejects_unknown_malformed_or_skew_boundary_expiry(claude_profile, monkeypatch, oauth):
    monkeypatch.setattr(claude_code, "time", SimpleNamespace(time=lambda: 1_700_000_000.0))
    claude_profile[1].write_text(json.dumps({"claudeAiOauth": oauth}))
    fetch = AsyncMock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(discovery, "_claude_fetch", fetch)
    with pytest.raises(ValueError):
        await discovery.discover("claude_code", {})
    fetch.assert_not_awaited()


@pytest.mark.anyio
async def test_claude_discovery_accepts_expiry_just_past_the_skew_window(claude_profile, monkeypatch):
    monkeypatch.setattr(claude_code, "time", SimpleNamespace(time=lambda: 1_700_000_000.0))
    claude_profile[1].write_text(json.dumps({"claudeAiOauth": {"accessToken": "STUB-token", "expiresAt": 1_700_000_061_000}}))
    fetch = AsyncMock(return_value=[discovery.ProviderModel(id="claude-model", name="claude-model")])
    monkeypatch.setattr(discovery, "_claude_fetch", fetch)
    result = await discovery.discover("claude_code", {})
    assert result.models.models[0].id == "claude-model"
    fetch.assert_awaited_once_with("STUB-token")


@pytest.mark.anyio
async def test_identity_uses_captured_snapshot_and_changes_with_account(monkeypatch):
    monkeypatch.setattr(desktop_provider_catalog, "desktop_launch", lambda: SimpleNamespace(encryption_key="profile-key"))
    snapshot = settings("openai_codex")

    async def fetch(token, account):
        snapshot["openai_codex_access_token"] = "new-token"
        return [discovery.ProviderModel(id="model", name="Model", context_limit=42)]

    monkeypatch.setattr(discovery, "_codex_fetch", fetch)
    original_identity = discovery.identity_for_snapshot("openai_codex", snapshot)
    result = await discovery.discover("openai_codex", snapshot)
    assert result.identity == original_identity
    assert "secret" not in result.identity
    assert discovery.identity_for_snapshot("openai_codex", snapshot) != result.identity
    snapshot["openai_codex_access_token"] = "secret"
    snapshot["openai_codex_account_id"] = "different"
    assert discovery.identity_for_snapshot("openai_codex", snapshot) != result.identity


@pytest.mark.anyio
async def test_provider_failure_does_not_expose_secrets(monkeypatch):
    monkeypatch.setattr(discovery, "connection_identity", lambda *args: "identity")
    monkeypatch.setattr(discovery, "_copilot_fetch", AsyncMock(side_effect=RuntimeError("secret")))
    with pytest.raises(ValueError, match="discovery failed") as exc:
        await discovery.discover("github_copilot", settings("github_copilot"))
    assert "secret" not in str(exc.value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(302, headers={"location": "https://evil.example"}),
        httpx.Response(200, json={"models": []}),
        httpx.Response(200, json={"other": []}),
    ],
)
async def test_codex_rejects_redirect_or_missing_live_models(monkeypatch, response):
    requests = []

    def respond(request):
        requests.append(request)
        return response

    client = httpx.AsyncClient
    monkeypatch.setattr(discovery.httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    monkeypatch.setattr(discovery, "connection_identity", lambda *args: "identity")
    with pytest.raises(ValueError, match="discovery failed"):
        await discovery.discover("openai_codex", settings("openai_codex"))
    assert len(requests) == 1


_ACCOUNT_B_CREDENTIAL = '{"claudeAiOauth":{"accessToken":"replacement","expiresAt":4102444800000}}'


@pytest.mark.anyio
async def test_claude_fetch_failure_after_rotation_reports_identity_change(claude_profile, monkeypatch):
    tokens = []

    async def failing_fetch(token):
        tokens.append(token)
        claude_profile[1].write_text(_ACCOUNT_B_CREDENTIAL)
        raise RuntimeError("upstream rejected the request")

    monkeypatch.setattr(discovery, "_claude_fetch", failing_fetch)
    with pytest.raises(discovery.SubscriptionIdentityChangedError) as exc:
        await discovery.discover("claude_code", {})
    assert type(exc.value) is discovery.SubscriptionIdentityChangedError
    assert tokens == ["STUB-token"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "replacement",
    [
        None,
        '{"claudeAiOauth":{"accessToken":"expired","expiresAt":1}}',
        '{"claudeAiOauth":{"accessToken":"malformed","expiresAt":"soon"}}',
    ],
    ids=["deleted", "expired", "malformed-expiry"],
)
async def test_claude_successful_fetch_with_unusable_rotation_reports_identity_change(claude_profile, monkeypatch, replacement):
    async def fetch(token):
        if replacement is None:
            claude_profile[1].unlink()
        else:
            claude_profile[1].write_text(replacement)
        return [discovery.ProviderModel(id="claude-model", name="claude-model")]

    monkeypatch.setattr(discovery, "_claude_fetch", fetch)
    with pytest.raises(discovery.SubscriptionIdentityChangedError) as exc:
        await discovery.discover("claude_code", {})
    assert type(exc.value) is discovery.SubscriptionIdentityChangedError


@pytest.mark.anyio
async def test_claude_fetch_failure_with_unchanged_credential_stays_generic(claude_profile, monkeypatch):
    fetch = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "rejected",
            request=httpx.Request("GET", discovery.CLAUDE_MODELS_ENDPOINT),
            response=httpx.Response(500),
        )
    )
    monkeypatch.setattr(discovery, "_claude_fetch", fetch)
    with pytest.raises(ValueError, match="discovery failed") as exc:
        await discovery.discover("claude_code", {})
    assert type(exc.value) is ValueError
    fetch.assert_awaited_once_with("STUB-token")
