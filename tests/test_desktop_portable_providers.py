import json
import re
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast

import pytest

from ragtime import desktop_data
from ragtime.indexer.models import AppSettings

LOCAL_FIELDS = tuple(f"llm_{name}_{part}" for name in ("llama_cpp", "lmstudio", "omlx") for part in ("protocol", "host", "port", "base_url"))
SOURCE_KEY = "source-key-" * 4
DESTINATION_KEY = "destination-key-" * 3


def portable_settings(provider="openai"):
    settings = AppSettings().model_dump()
    fields = (*desktop_data._SETTINGS, *LOCAL_FIELDS)
    result = {field: settings[field] for field in fields}
    result.update(
        llm_provider=provider,
        llm_model="example",
        default_chat_model=f"{provider}::example",
        allowed_chat_models=[f"{provider}::example"],
    )
    return result


def restore(tmp_path, monkeypatch, settings):
    (tmp_path / "provider.json").write_text(json.dumps(settings))
    updates = []

    class Database:
        def execute(self, query, values=None):
            updates.append((query, values))
            return SimpleNamespace(rowcount=1, fetchone=lambda: None)

    @contextmanager
    def history_import(*args, **kwargs):
        yield Database(), 2

    monkeypatch.setattr(desktop_data, "history_import", history_import)
    service = desktop_data.BackupService(tmp_path, tmp_path, DESTINATION_KEY)
    assert service._restore_portable_data("", tmp_path, SOURCE_KEY, cast(Any, None)) == 2
    query, values = updates[0]
    fields = re.findall(r'"([^"]+)"=%s', query.as_string())
    return dict(zip(fields, values))


@pytest.mark.parametrize("provider", ["openai_codex", "github_copilot", "claude_code", "openrouter"])
def test_new_provider_is_restored_without_trusted_selection(tmp_path, monkeypatch, provider):
    saved = restore(tmp_path, monkeypatch, portable_settings(provider))
    assert saved["llm_provider"] == provider
    assert saved["llm_model"] == "example"
    assert saved["default_chat_model"] is None
    assert saved["allowed_chat_models"] == []


def test_multi_model_selection_requires_reverification(tmp_path, monkeypatch):
    settings = portable_settings()
    settings["allowed_chat_models"].append("anthropic::another")
    saved = restore(tmp_path, monkeypatch, settings)
    assert saved["llm_provider"] == "openai"
    assert saved["default_chat_model"] is None
    assert saved["allowed_chat_models"] == []


def test_multi_model_canonical_openai_alias_is_rejected_before_restore(tmp_path, monkeypatch):
    settings = portable_settings("openai_compatible")
    settings["openai_compatible_base_url"] = "https://api.openai.com/v1"
    settings["openai_compatible_api_key"] = desktop_data.wrap("k" * 32, "synthetic-key")
    settings["allowed_chat_models"].append("anthropic::another")
    (tmp_path / "provider.json").write_text(json.dumps(settings))

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid archive must not import history or reconcile providers")

    monkeypatch.setattr(desktop_data, "history_import", unexpected)
    monkeypatch.setattr(desktop_data, "_recover_openai", unexpected)
    service = desktop_data.BackupService(tmp_path, tmp_path, "k" * 32)
    with pytest.raises(ValueError, match="Invalid saved selection"):
        service._restore_portable_data("", tmp_path, "k" * 32, cast(Any, None))


@pytest.mark.parametrize("version", ["legacy", "previous", "extended"])
def test_single_model_openai_alias_still_reconciles(tmp_path, monkeypatch, version):
    settings = portable_settings("openai_compatible")
    settings["openai_compatible_base_url"] = "https://api.openai.com/v1"
    settings["openai_compatible_api_key"] = desktop_data.wrap(SOURCE_KEY, "synthetic-key")
    fields = {
        "legacy": desktop_data._LEGACY_SETTINGS,
        "previous": desktop_data._SETTINGS,
        "extended": (*desktop_data._SETTINGS, *LOCAL_FIELDS),
    }[version]
    (tmp_path / "provider.json").write_text(json.dumps({field: settings[field] for field in fields}))
    statements = []

    class Database:
        def execute(self, query, values=None):
            statements.append((query, values))
            return SimpleNamespace(
                rowcount=1,
                fetchone=lambda: {"llm_model": "example", "openai_compatible_base_url": "https://api.openai.com/v1"},
            )

    @contextmanager
    def history_import(*args, **kwargs):
        yield Database(), 2

    monkeypatch.setattr(desktop_data, "history_import", history_import)
    service = desktop_data.BackupService(tmp_path, tmp_path, DESTINATION_KEY)
    assert service._restore_portable_data("", tmp_path, SOURCE_KEY, cast(Any, None)) == 2
    assert any("UPDATE conversations" in str(query) and values == ("openai::example", "openai_compatible::example") for query, values in statements)


@pytest.mark.parametrize("provider", ["llama_cpp", "lmstudio", "omlx"])
def test_selected_default_placeholder_is_not_a_valid_endpoint(tmp_path, monkeypatch, provider):
    with pytest.raises(ValueError):
        restore(tmp_path, monkeypatch, portable_settings(provider))


@pytest.mark.parametrize(
    "field,value",
    [
        ("default_chat_model", "openai::other"),
        ("allowed_chat_models", ["openai::example", "openai::example"]),
        ("allowed_chat_models", ["openai::example", "codex::model"]),
        ("allowed_chat_models", ["openai::example", "openai:: bad"]),
        ("llm_lmstudio_host", "other"),
        ("llm_omlx_base_url", "http://evil.example:8000"),
        ("github_copilot_token", "synthetic-secret"),
    ],
)
def test_tampered_metadata_is_rejected(tmp_path, monkeypatch, field, value):
    settings = portable_settings()
    settings[field] = value
    with pytest.raises(ValueError):
        restore(tmp_path, monkeypatch, settings)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "ollama", "openai_compatible"])
def test_old_four_extended_selection_requires_reverification(tmp_path, monkeypatch, provider):
    settings = portable_settings(provider)
    if provider == "openai_compatible":
        settings["openai_compatible_base_url"] = "https://compatible.example/v1"

    def unexpected(*args, **kwargs):
        pytest.fail("Extended selection must not be reconciled")

    monkeypatch.setattr(desktop_data, "_recover_openai", unexpected)
    saved = restore(tmp_path, monkeypatch, settings)
    assert saved["llm_provider"] == provider
    assert saved["llm_model"] == "example"
    assert saved["default_chat_model"] is None
    assert saved["allowed_chat_models"] == []
    assert saved["openai_compatible_base_url"] == settings["openai_compatible_base_url"]
    assert saved["llm_ollama_base_url"] == settings["llm_ollama_base_url"]
    assert saved["llm_lmstudio_base_url"] == "http://host.docker.internal:1234"


@pytest.mark.parametrize("provider,port", [("llama_cpp", 8080), ("lmstudio", 1234), ("omlx", 8000)])
def test_selected_local_endpoint_is_preserved_for_reverification(tmp_path, monkeypatch, provider, port):
    settings = portable_settings(provider)
    settings[f"llm_{provider}_host"] = "localhost"
    settings[f"llm_{provider}_base_url"] = f"http://localhost:{port}"
    saved = restore(tmp_path, monkeypatch, settings)
    assert saved["llm_provider"] == provider
    assert saved[f"llm_{provider}_base_url"] == f"http://localhost:{port}"
    assert saved["default_chat_model"] is None
    assert saved["allowed_chat_models"] == []


@pytest.mark.parametrize("legacy", [True, False])
def test_previous_field_sets_restore_without_new_endpoint_fields(tmp_path, monkeypatch, legacy):
    settings = portable_settings()
    fields = desktop_data._LEGACY_SETTINGS if legacy else desktop_data._SETTINGS
    saved = restore(tmp_path, monkeypatch, {field: settings[field] for field in fields})
    assert saved["default_chat_model"] == "openai::example"
    assert saved["allowed_chat_models"] == ["openai::example"]
    assert "llm_llama_cpp_base_url" not in saved


def test_export_uses_only_curated_fields_and_omits_secret_stores(tmp_path, monkeypatch):
    data = tmp_path / "output"
    data.mkdir()
    (tmp_path / "mcp.json").write_text("synthetic-mcp-token")
    source = portable_settings("openai_codex")
    source.update(github_copilot_token="synthetic-token", claude_code_executable="/private/cli")

    class Database:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query):
            fields = query.removeprefix("SELECT ").split(" FROM ")[0].split(", ")
            return SimpleNamespace(fetchone=lambda: {field: source[field] for field in fields})

    monkeypatch.setattr(desktop_data.psycopg.Connection, "connect", lambda *args, **kwargs: Database())
    monkeypatch.setattr(desktop_data, "export_history", lambda url, profile, path: path.write_text("{}"))
    desktop_data.BackupService(tmp_path, tmp_path, "k" * 32)._write_portable_data("", data)
    exported = json.loads((data / "provider.json").read_text())
    assert set(exported) == set(portable_settings())
    assert "synthetic-token" not in json.dumps(exported)
    assert "claude_code_executable" not in exported
    assert {path.name for path in data.iterdir()} == {"provider.json", "history.json"}


def test_existing_api_keys_are_rewrapped(tmp_path, monkeypatch):
    settings = portable_settings("github_copilot")
    for field in ("openai_api_key", "anthropic_api_key", "openai_compatible_api_key"):
        settings[field] = desktop_data.wrap(SOURCE_KEY, "synthetic-key")
    saved = restore(tmp_path, monkeypatch, settings)
    for field in ("openai_api_key", "anthropic_api_key", "openai_compatible_api_key"):
        assert desktop_data.unwrap(DESTINATION_KEY, saved[field]) == "synthetic-key"
        assert saved[field] != settings[field]
