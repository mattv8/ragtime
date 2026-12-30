import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ragtime import desktop_provider_catalog, desktop_providers
from ragtime.rag import components


class Settings(SimpleNamespace):
    def model_dump(self):
        return vars(self).copy()


class Transaction:
    def __init__(self, settings, catalog):
        self.settings = settings
        self.catalog = catalog
        self.queries = []
        self.active = False

    async def query_raw(self, query, *args):
        assert self.active
        self.queries.append(query)
        if "desktop_verified_models" in query:
            return [] if self.catalog is None else [{"catalog": self.catalog}]
        return [{"id": "default"}]


class Database:
    def __init__(self, tx):
        self.transaction = tx

    @asynccontextmanager
    async def tx(self):
        self.transaction.active = True
        try:
            yield self.transaction
        finally:
            self.transaction.active = False


class TransactionSettings:
    def __init__(self, tx):
        self.tx = tx

    async def get_settings(self):
        assert self.tx.active
        assert any("app_settings" in query and "FOR SHARE" in query for query in self.tx.queries)
        return self.tx.settings


@pytest.fixture
def runtime(monkeypatch):
    launch = SimpleNamespace(encryption_key="synthetic-profile-key")
    monkeypatch.setattr(components, "desktop_launch", lambda: launch)
    monkeypatch.setattr(desktop_provider_catalog, "desktop_launch", lambda: launch)
    monkeypatch.setattr(desktop_providers, "_SettingsTransaction", TransactionSettings)
    monkeypatch.setattr(components, "get_app_settings", AsyncMock(return_value={"openrouter_api_key": "stale-cache"}))
    monkeypatch.setattr(components, "get_tool_configs", AsyncMock(return_value=[]))
    rag = components.RAGComponents()
    monkeypatch.setattr(rag, "_refresh_system_prompts", lambda: None)
    monkeypatch.setattr(rag, "_create_agent", AsyncMock())
    build = AsyncMock(return_value=object())
    monkeypatch.setattr(rag, "_build_llm", build)
    return rag, build


def saved(provider="openrouter", model="model"):
    scoped = f"{provider}::{model}"
    return Settings(
        llm_provider=provider,
        llm_model=model,
        default_chat_model=scoped,
        allowed_chat_models=[scoped],
        llm_max_tokens=1024,
        openrouter_api_key="locked-key",
    )


def catalog(key="locked-key"):
    identity = desktop_provider_catalog.connection_identity("openrouter", "", key)
    return {"version": 1, "providers": {"openrouter": {"identity": identity, "models": {"openrouter::model": 32000}}}}


@pytest.mark.asyncio
async def test_restart_hydrates_verified_model_with_locked_decrypted_settings(runtime, monkeypatch):
    rag, build = runtime
    tx = Transaction(saved(), catalog())
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(tx)))
    await rag._do_initialize()
    assert rag._core_ready
    assert rag._app_settings["_desktop_verified_models"] == {"openrouter::model": 32000}
    assert rag._app_settings["openrouter_api_key"] == "locked-key"
    assert rag.llm is build.return_value
    build.assert_awaited_once_with("openrouter", "model", 1024)
    assert any("desktop_verified_models" in query and "FOR SHARE" in query for query in tx.queries)


@pytest.mark.asyncio
async def test_restart_publishes_verified_identities(runtime, monkeypatch):
    rag, _ = runtime
    tx = Transaction(saved(), catalog())
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(tx)))
    monkeypatch.setattr(
        desktop_providers,
        "read_verified_state",
        AsyncMock(return_value=({"openrouter::model": 32000}, {"claude_code": "identity"})),
        raising=False,
    )
    await rag._do_initialize()
    assert rag._app_settings["_desktop_verified_identities"] == {"claude_code": "identity"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_catalog", ["stale", "empty", "missing", "corrupt"])
async def test_stale_or_unverified_new_provider_starts_without_a_client(runtime, monkeypatch, stale_catalog):
    rag, build = runtime
    data = {
        "stale": lambda: catalog("old-key"),
        "empty": lambda: {"version": 1, "providers": {}},
        "missing": lambda: None,
        "corrupt": lambda: {"bad": "catalog"},
    }[stale_catalog]()
    tx = Transaction(saved(), data)
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(tx)))
    await rag._do_initialize()
    assert rag._core_ready
    assert rag.llm is None
    build.assert_not_awaited()
    if stale_catalog != "missing":
        assert rag._app_settings["_desktop_verified_models"] == {}
    resolution = await rag._get_request_scoped_llm(None)
    assert resolution.llm is None
    assert "reconnect" in resolution.error_message.lower()


@pytest.mark.asyncio
async def test_legacy_no_catalog_still_admits_original_default(runtime, monkeypatch):
    rag, build = runtime
    tx = Transaction(saved("ollama"), None)
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(tx)))
    await rag._do_initialize()
    assert "_desktop_verified_models" not in rag._app_settings
    assert rag.llm is build.return_value
    build.assert_awaited_once_with("ollama", "model", 1024)


@pytest.mark.asyncio
async def test_restart_does_not_build_when_default_disagrees_with_provider(runtime, monkeypatch):
    rag, build = runtime
    locked = saved()
    locked.default_chat_model = "openai::other"
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(Transaction(locked, catalog()))))
    await rag._do_initialize()
    assert rag._core_ready
    assert rag.llm is None
    build.assert_not_awaited()


@pytest.mark.asyncio
async def test_restart_with_expired_subscription_starts_without_client(runtime, monkeypatch):
    rag, _ = runtime
    rag.__dict__.pop("_build_llm")
    locked = saved("openai_codex")
    locked.openai_codex_access_token = "synthetic-expired"
    locked.openai_codex_account_id = "synthetic-account"
    locked.openai_codex_token_expires_at = "2000-01-01T00:00:00Z"
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(Transaction(locked, {}))))
    monkeypatch.setattr(desktop_providers, "read_verified_models", AsyncMock(return_value={"openai_codex::model": 32000}))
    monkeypatch.setattr(components, "ensure_openai_codex_token_fresh", AsyncMock(side_effect=AssertionError("global refresh")))
    await rag._do_initialize()
    assert rag._core_ready
    assert rag.llm is None
    resolution = await rag._get_request_scoped_llm(None)
    assert resolution.llm is None
    assert "reconnect" in resolution.error_message.lower()


@pytest.mark.asyncio
async def test_overlapping_save_wins_while_restart_build_is_pending(runtime, monkeypatch):
    rag, build = runtime
    tx = Transaction(saved(), catalog())
    monkeypatch.setattr(components, "get_db", AsyncMock(return_value=Database(tx)))
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused_build(*args):
        entered.set()
        await release.wait()
        return object()

    build.side_effect = paused_build
    previous = {"llm_provider": "openai", "llm_model": "old"}
    rag._app_settings = previous
    new = {"llm_provider": "openai", "llm_model": "new"}
    selected_client = object()
    startup = asyncio.create_task(rag._do_initialize())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        async with asyncio.timeout(1):
            view = await components.desktop_models.snapshot(rag)
            assert view._app_settings is previous
            async with components.desktop_models.selection_lock:
                rag._app_settings, rag.llm = new, selected_client
    finally:
        release.set()
        await startup
    assert rag._app_settings is new
    assert rag.llm is selected_client
