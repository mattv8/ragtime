import asyncio
import json
import os
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage

from ragtime import desktop_claude_executable, desktop_provider_catalog, desktop_subscription_models
from ragtime.core import claude_code, claude_code_chat
from ragtime.rag import components


def settings():
    scoped = "claude_code::model"
    try:
        identity = desktop_subscription_models.identity_for_snapshot("claude_code", {})
    except ValueError:
        identity = ""
    return {
        "llm_provider": "claude_code",
        "llm_model": "model",
        "default_chat_model": scoped,
        "allowed_chat_models": [scoped],
        "_desktop_verified_models": {scoped: 32000},
        "_desktop_verified_identities": {"claude_code": identity},
        "llm_max_tokens": 100000,
    }


@pytest.fixture
def approved_profile(tmp_path, monkeypatch):
    executable = tmp_path / "approved-claude"
    executable.write_text("fixture")
    executable.chmod(0o700)
    desktop_claude_executable.approve(tmp_path, str(executable))
    desktop_claude_executable.register_desktop_resolution(tmp_path)
    credentials = tmp_path / "claude-code-config" / ".credentials.json"
    credentials.write_text(json.dumps({"claudeAiOauth": {"accessToken": "fixture", "expiresAt": (time.time() + 3600) * 1000}}))
    monkeypatch.setattr(components, "desktop_launch", lambda: SimpleNamespace(profile_root=tmp_path))
    monkeypatch.setattr(desktop_subscription_models, "desktop_launch", lambda: SimpleNamespace(profile_root=tmp_path))
    monkeypatch.setattr(desktop_provider_catalog, "desktop_launch", lambda: SimpleNamespace(encryption_key="test-key"))
    monkeypatch.setattr(components, "get_claude_code_status", AsyncMock(side_effect=AssertionError("status probe")))
    monkeypatch.setattr(claude_code_chat, "ensure_claude_code_token_fresh", AsyncMock())
    monkeypatch.setattr(claude_code_chat.tempfile, "tempdir", str(tmp_path))
    yield executable
    claude_code.set_claude_code_host_profile(None)


@pytest.mark.anyio
async def test_changed_credentials_refuse_spawn_and_refresh(approved_profile, monkeypatch):
    rag = components.RAGComponents()
    rag._app_settings = settings()
    model = await rag._build_llm("claude_code", "model", 1000)
    assert model is not None
    credentials = approved_profile.parent / "claude-code-config" / ".credentials.json"
    credentials.write_text(json.dumps({"claudeAiOauth": {"accessToken": "other", "expiresAt": (time.time() + 3600) * 1000}}))
    spawn = AsyncMock()
    monkeypatch.setattr(claude_code_chat.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(components.desktop_models.ProviderFailure):
        await model._invoke_cli(b"", "")
    spawn.assert_not_awaited()
    claude_code_chat.ensure_claude_code_token_fresh.assert_not_awaited()


@pytest.mark.anyio
async def test_child_reads_checked_login_even_when_shared_profile_rotates_before_it_reads(approved_profile, monkeypatch):
    shared_credentials = approved_profile.parent / "claude-code-config" / ".credentials.json"
    spawned = asyncio.Event()
    release = asyncio.Event()
    child: dict[str, Any] = {}

    class PausedChild:
        returncode = 0

        async def communicate(self, payload: bytes) -> tuple[bytes, bytes]:
            # Startup barrier: the shared profile is rotated while the child is paused.
            await release.wait()
            config_dir = str(child["env"]["CLAUDE_CONFIG_DIR"])
            with open(os.path.join(config_dir, ".credentials.json"), encoding="utf-8") as credentials_file:
                child["read"] = json.load(credentials_file)
            result = {"type": "result", "is_error": False, "subtype": "success", "terminal_reason": "completed"}
            return json.dumps(result).encode() + b"\n", b""

    async def spawn(*_args: object, **kwargs: object) -> PausedChild:
        child["env"] = kwargs["env"]
        child["cwd"] = kwargs["cwd"]
        spawned.set()
        return PausedChild()

    monkeypatch.setattr(claude_code_chat.asyncio, "create_subprocess_exec", spawn)
    rag = components.RAGComponents()
    rag._app_settings = settings()
    model = await rag._build_llm("claude_code", "model", 1000)
    assert model is not None
    invocation = asyncio.ensure_future(model._invoke_cli(b"", ""))
    await asyncio.wait_for(spawned.wait(), timeout=5)
    shared_credentials.write_text(json.dumps({"claudeAiOauth": {"accessToken": "account-b", "expiresAt": (time.time() + 3600) * 1000}}))
    release.set()
    await invocation

    env = child["env"]
    config_dir = env["CLAUDE_CONFIG_DIR"]
    assert env["CLAUDE_SECURESTORAGE_CONFIG_DIR"] == config_dir
    assert config_dir != str(shared_credentials.parent)
    assert os.path.dirname(config_dir) == child["cwd"]
    assert child["read"]["claudeAiOauth"]["accessToken"] == "fixture"
    assert not os.path.exists(config_dir)
    assert not os.path.exists(child["cwd"])


@pytest.mark.parametrize("expires_at,accepted", [(None, False), ("soon", False), (60, False), (61, True)])
def test_desktop_login_expiry_requires_known_expiry_past_skew(approved_profile, expires_at, accepted):
    credentials = approved_profile.parent / "claude-code-config" / ".credentials.json"
    oauth: dict[str, object] = {"accessToken": "fixture"}
    if isinstance(expires_at, int):
        oauth["expiresAt"] = (time.time() + expires_at) * 1000
    elif expires_at is not None:
        oauth["expiresAt"] = expires_at
    credentials.write_text(json.dumps({"claudeAiOauth": oauth}))
    expected = "fixture" if accepted else None
    assert claude_code._read_credentials_file_token() == expected
    assert components._desktop_claude_runtime_ready() is accepted


@pytest.mark.anyio
async def test_linked_credentials_rejected_by_status_discovery_and_runtime(approved_profile, monkeypatch):
    credentials = approved_profile.parent / "claude-code-config" / ".credentials.json"
    target = approved_profile.parent / "other-credentials.json"
    credentials.rename(target)
    credentials.symlink_to(target)
    results = [
        claude_code._ClaudeCommandResult(returncode=0, output="2.1.290 (Claude Code)"),
        claude_code._ClaudeCommandResult(returncode=0, output='{"loggedIn":true,"authMethod":"claude.ai"}'),
    ]
    monkeypatch.setattr(claude_code, "_run_claude_command", AsyncMock(side_effect=results))
    assert claude_code.read_stored_claude_code_login() is None
    status = await claude_code.get_claude_code_status()
    assert not status.available and not status.has_cli_auth
    assert not components._desktop_claude_runtime_ready()
    with pytest.raises(ValueError):
        await desktop_subscription_models.discover("claude_code", {})


@pytest.mark.anyio
async def test_verified_claude_constructs_only_with_approved_profile(approved_profile, monkeypatch):
    monkeypatch.setattr(components, "get_output_limit", AsyncMock(side_effect=AssertionError("global metadata")))
    rag = components.RAGComponents()
    rag._app_settings = settings()
    model = await rag._build_llm("claude_code", "model", 1000)
    assert model is not None
    assert model.command == str(approved_profile)
    assert model.max_tokens == 1000
    assert await rag._resolve_chat_request_max_tokens("claude_code", "model") == 32000


@pytest.mark.anyio
async def test_unverified_claude_never_resolves_or_spawns(approved_profile, monkeypatch):
    resolve = AsyncMock(side_effect=AssertionError("status probe"))
    monkeypatch.setattr(components, "get_claude_code_status", resolve)
    rag = components.RAGComponents()
    rag._app_settings = {**settings(), "allowed_chat_models": []}
    assert await rag._build_llm("claude_code", "model", 1000) is None
    resolve.assert_not_awaited()


@pytest.mark.anyio
async def test_profile_is_fail_closed_without_compiled_readiness(approved_profile, monkeypatch):
    monkeypatch.setattr(components, "_desktop_claude_runtime_ready", lambda: False, raising=False)
    rag = components.RAGComponents()
    rag._app_settings = settings()
    assert await rag._build_llm("claude_code", "model", 1000) is None


def test_desktop_chooser_never_uses_path_search(tmp_path, monkeypatch):
    monkeypatch.setattr(components, "desktop_launch", lambda: SimpleNamespace(profile_root=tmp_path))
    monkeypatch.setattr(components.shutil, "which", lambda *_: (_ for _ in ()).throw(AssertionError("PATH lookup")))
    rag = components.RAGComponents()
    rag._app_settings = {}
    assert "claude_code" not in rag._configured_llm_providers()


def test_desktop_chooser_uses_approved_selection(approved_profile):
    rag = components.RAGComponents()
    rag._app_settings = {}
    assert "claude_code" in rag._configured_llm_providers()


def test_profile_readiness_requires_matching_binding_and_credentials(approved_profile, monkeypatch):
    root = approved_profile.parent
    credentials = root / "claude-code-config" / ".credentials.json"
    assert components._desktop_claude_runtime_ready() is True
    monkeypatch.setattr(components, "desktop_launch", lambda: None)
    assert components._desktop_claude_runtime_ready() is False
    monkeypatch.setattr(components, "desktop_launch", lambda: SimpleNamespace(profile_root=root / "other"))
    assert components._desktop_claude_runtime_ready() is False
    monkeypatch.setattr(components, "desktop_launch", lambda: SimpleNamespace(profile_root=root))
    for token, expiry in [("", 3600), ("fixture", -1), ("fixture", 60), ("fixture", None)]:
        oauth = {"accessToken": token}
        if expiry is not None:
            oauth["expiresAt"] = (time.time() + expiry) * 1000
        credentials.write_text(json.dumps({"claudeAiOauth": oauth}))
        assert components._desktop_claude_runtime_ready() is False
    credentials.unlink()
    assert components._desktop_claude_runtime_ready() is False


@pytest.mark.anyio
async def test_missing_or_changed_approval_never_builds(approved_profile):
    rag = components.RAGComponents()
    rag._app_settings = settings()
    approved_profile.write_text("changed fixture contents")
    assert await rag._build_llm("claude_code", "model", 1000) is None
    approved_profile.unlink()
    assert await rag._build_llm("claude_code", "model", 1000) is None


@pytest.mark.anyio
async def test_missing_core_profile_binding_never_builds(approved_profile, monkeypatch):
    claude_code.set_claude_code_host_profile(None)
    monkeypatch.setattr(claude_code.shutil, "which", lambda *_: (_ for _ in ()).throw(AssertionError("PATH lookup")))
    rag = components.RAGComponents()
    rag._app_settings = settings()
    assert await rag._build_llm("claude_code", "model", 1000) is None


@pytest.mark.anyio
async def test_changed_approval_after_construction_never_spawns(approved_profile, monkeypatch):
    spawn = AsyncMock(side_effect=AssertionError("spawn"))
    monkeypatch.setattr(claude_code_chat.asyncio, "create_subprocess_exec", spawn)
    rag = components.RAGComponents()
    rag._app_settings = settings()
    model = await rag._build_llm("claude_code", "model", 1000)
    assert model is not None
    approved_profile.write_text("changed fixture contents")
    with pytest.raises(components.desktop_models.ProviderFailure):
        await model._agenerate([HumanMessage(content="hello")])
    spawn.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("terminal,allowed", [("completed", True), ("failed", False)])
async def test_claude_tool_calls_require_confirmed_terminal(approved_profile, monkeypatch, terminal, allowed):
    response = {
        "type": "result",
        "is_error": False,
        "subtype": "success",
        "terminal_reason": terminal,
        "structured_output": {"content": "", "tool_calls": [{"name": "lookup", "arguments": {"query": "x"}}]},
    }
    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (json.dumps(response).encode() + b"\n", b"")
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(claude_code_chat.asyncio, "create_subprocess_exec", spawn)
    rag = components.RAGComponents()
    rag._app_settings = settings()
    model = await rag._build_llm("claude_code", "model", 1000)
    assert model is not None
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    model = model.bind_tools([tool])
    if allowed:
        message = (await model._agenerate([HumanMessage(content="hello")])).generations[0].message
        assert message.additional_kwargs.get("desktop_complete") is True
        assert message.tool_calls[0]["name"] == "lookup"
    else:
        with pytest.raises(RuntimeError):
            await model._agenerate([HumanMessage(content="hello")])
    args = spawn.call_args.args
    assert args[0] == str(approved_profile)
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--setting-sources") + 1] == ""


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["max_tokens", "refusal", "ungranted", "nonjson"])
async def test_claude_refuses_incomplete_or_ungranted_tool_output(approved_profile, monkeypatch, failure):
    arguments = {"query": float("nan")} if failure == "nonjson" else {"query": "x"}
    response = {
        "type": "result",
        "is_error": False,
        "subtype": "success",
        "terminal_reason": "completed",
        "structured_output": {"content": "", "tool_calls": [{"name": "other" if failure == "ungranted" else "lookup", "arguments": arguments}]},
    }
    if failure in {"max_tokens", "refusal"}:
        response["stop_reason"] = failure
    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (json.dumps(response).encode() + b"\n", b"")
    monkeypatch.setattr(claude_code_chat.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    rag = components.RAGComponents()
    rag._app_settings = settings()
    model = await rag._build_llm("claude_code", "model", 1000)
    assert model is not None
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    with pytest.raises((RuntimeError, components.desktop_models.ProviderFailure)):
        await model.bind_tools([tool])._agenerate([HumanMessage(content="hello")])
