import asyncio
import base64
import hashlib
import io
import re
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import paramiko
import pytest

from ragtime import desktop_db_models as models
from ragtime.core import app_settings, postgres_probe, tool_access
from ragtime.core.ssh_keygen import compute_openssh_sha256_fingerprint, generate_ed25519_keypair
from ragtime.core.tool_access import validate_desktop_tool_config
from ragtime.desktop_db import DesktopQueries
from ragtime.desktop_db_repository import _OPERATIONS, Repository
from ragtime.skills import routes

INDEX_ACL_MIGRATION = Path(__file__).resolve().parents[1] / "prisma" / "migrations" / "20261231120000_add_mcp_and_index_acls"


def test_desktop_queries_expose_index_access_policy():
    repository = DesktopQueries(MagicMock()).indexaccesspolicy
    assert isinstance(repository, Repository)
    assert repository._model is models.IndexAccessPolicy
    assert repository._table == "index_access_policies"


def test_tool_access_policy_mirror_defaults_mcp_access_to_deny():
    policy = models.ToolAccessPolicy(
        id="policy-1",
        toolConfigId="tool-1",
        defaultChatAccess=models.ToolAccessLevel.read,
        defaultWorkspaceAccess=models.ToolAccessLevel.deny,
        createdAt=datetime(2026, 1, 1, tzinfo=UTC),
        updatedAt=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert policy.defaultMcpAccess == models.ToolAccessLevel.deny


def test_index_acl_down_migration_has_no_transaction_or_do_blocks():
    sql = (INDEX_ACL_MIGRATION / "down.sql").read_text()
    assert not re.search(r"\b(BEGIN|COMMIT|ROLLBACK|DO)\b", sql, re.IGNORECASE)


def test_desktop_tool_validation():
    validate_desktop_tool_config("postgres", {})
    with pytest.raises(ValueError):
        validate_desktop_tool_config("filesystem_indexer", {})
    with pytest.raises(ValueError):
        validate_desktop_tool_config("postgres", {"container": "x"})
    with pytest.raises(ValueError, match="Browser redirect"):
        validate_desktop_tool_config("http_api", {"auth_mode": "oauth2", "oauth_flow": "authorization_code"})
    for config in (None, {}, {"mode": "docker", "ssh_host": "host"}):
        with pytest.raises(ValueError):
            validate_desktop_tool_config("odoo_shell", config)
    validate_desktop_tool_config("odoo_shell", {"mode": "ssh"})
    for config in ([], {"auth_mode": []}, {"auth_mode": "oauth2", "oauth_flow": []}):
        with pytest.raises(ValueError):
            validate_desktop_tool_config("http_api", cast(Any, config))


@pytest.mark.parametrize("flow", ["authorization_code", "authorization_code_pkce"])
def test_desktop_rejects_redirect_oauth_flows(flow):
    with pytest.raises(ValueError, match="Browser redirect"):
        validate_desktop_tool_config("http_api", {"auth_mode": "oauth2", "oauth_flow": flow})


@pytest.mark.parametrize("passphrase", [None, "secret"])
def test_keypair_loads(passphrase):
    private, public = generate_ed25519_keypair("hello\nworld", passphrase)
    key = paramiko.Ed25519Key.from_private_key(io.StringIO(private), password=passphrase)
    assert public.startswith(f"ssh-ed25519 {key.get_base64()} ")
    assert public.count("\n") == 1
    expected = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
    assert compute_openssh_sha256_fingerprint(public) == f"SHA256:{expected}"


def test_postgres_query_options(monkeypatch):
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchmany = AsyncMock(return_value=[("one",)])
    cursor.description = [("name",)]
    conn = MagicMock()
    conn.__aenter__.return_value = conn
    conn.cursor.return_value.__aenter__.return_value = cursor
    conn.set_read_only = AsyncMock()
    conn.rollback = AsyncMock()
    connect = AsyncMock(return_value=conn)
    monkeypatch.setattr(postgres_probe.psycopg.AsyncConnection, "connect", connect)
    result = asyncio.run(postgres_probe.execute_postgres_query_psycopg("host", 5432, "user", "secret", "db", "select 1"))
    assert "one" in result
    assert "default_transaction_read_only=on" in connect.call_args.kwargs["options"]
    assert "statement_timeout=30000" in connect.call_args.kwargs["options"]
    conn.set_read_only.assert_awaited_once_with(True)
    conn.rollback.assert_awaited_once()
    for query in ("", "select 1; select 2", "select 1; commit"):
        with pytest.raises(ValueError, match="single SQL statement"):
            asyncio.run(postgres_probe.execute_postgres_query_psycopg("h", 5432, "u", "p", "db", query))


def test_postgres_discovery_and_version(monkeypatch):
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchall = AsyncMock(return_value=[("db", True)])
    cursor.fetchone = AsyncMock(return_value=("PostgreSQL 16",))
    conn = MagicMock()
    conn.__aenter__.return_value = conn
    conn.cursor.return_value.__aenter__.return_value = cursor
    monkeypatch.setattr(postgres_probe.psycopg.AsyncConnection, "connect", AsyncMock(return_value=conn))
    assert asyncio.run(postgres_probe.discover_postgres_databases_psycopg("h", 5432, "u", "p")) == [("db", True)]
    assert asyncio.run(postgres_probe.test_postgres_connection_psycopg("h", 5432, "u", "p", "db")) == "PostgreSQL 16"
    with pytest.raises(ValueError):
        asyncio.run(postgres_probe.discover_postgres_databases_psycopg("h", 5432, "u", "p", float("nan")))


def test_postgres_connect_cancellation(monkeypatch):
    cancelled = asyncio.Event()

    async def connect(**kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(postgres_probe.psycopg.AsyncConnection, "connect", connect)

    async def run():
        with pytest.raises(TimeoutError):
            await postgres_probe.discover_postgres_databases_psycopg("h", 5432, "u", "p", 0.01)
        assert cancelled.is_set()

    asyncio.run(run())


def test_postgres_query_cancellation_closes_connection(monkeypatch):
    async def run():
        started = asyncio.Event()
        cursor = MagicMock()

        async def execute(query):
            started.set()
            await asyncio.Event().wait()

        cursor.execute = execute
        conn = MagicMock()
        conn.__aenter__.return_value = conn
        conn.cursor.return_value.__aenter__.return_value = cursor
        conn.set_read_only = AsyncMock()
        monkeypatch.setattr(postgres_probe.psycopg.AsyncConnection, "connect", AsyncMock(return_value=conn))
        task = asyncio.create_task(postgres_probe.execute_postgres_query_psycopg("h", 5432, "u", "p", "db", "select 1"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        conn.__aexit__.assert_awaited_once()

    asyncio.run(run())


def test_instruction_skill_create_many(monkeypatch):
    assert {"create_many", "update", "delete"} <= _OPERATIONS[models.InstructionSkill]
    db = MagicMock()
    db.execute = AsyncMock(return_value=([], 1))
    repo = Repository(db, models.InstructionSkill, "instruction_skills")

    @asynccontextmanager
    async def operation(name):
        assert name == "create_many"
        yield db

    monkeypatch.setattr(repo, "_operation", operation)
    assert asyncio.run(repo.create_many(data=[{"name": "one"}, {"name": "two"}])) == 2
    sql, values = db.execute.call_args_list[0].args
    assert '"name"' in sql and '"id"' in sql and "$1" in sql and "one" in values


def test_desktop_settings_and_access(monkeypatch):
    monkeypatch.setattr(app_settings, "desktop_launch", lambda: object())
    monkeypatch.setattr(tool_access, "desktop_launch", lambda: object())
    db = MagicMock()
    db.toolconfig.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr(app_settings, "get_db", AsyncMock(return_value=db))
    cache = app_settings.SettingsCache()
    assert asyncio.run(cache.get_enabled_tool_configs()) == []
    db.toolconfig.find_many.assert_awaited_once()
    cache._enabled_tool_configs = [{"id": "tool"}]
    assert asyncio.run(cache.get_tool_configs()) == [{"id": "tool"}]
    assert asyncio.run(tool_access.resolve_tool_access(user_id="u", is_admin=False, surface="chat", tool_config_ids=["a"])) == {"a": "read_write"}


def test_skill_routes_desktop_refresh(monkeypatch):
    monkeypatch.setattr(routes, "desktop_launch", lambda: object())
    monkeypatch.setattr(routes.rag, "refresh_desktop_tool_configs", AsyncMock(), raising=False)
    monkeypatch.setattr(routes, "invalidate_settings_cache", lambda: None)
    asyncio.run(routes._refresh("tool"))
    cast(AsyncMock, routes.rag.refresh_desktop_tool_configs).assert_awaited_once()
    monkeypatch.setattr(routes.repository, "instruction_skill_summary", AsyncMock(return_value={"tools": 1}))
    monkeypatch.setattr(routes.proposal_repository, "pending_counts", AsyncMock(side_effect=AssertionError))
    assert asyncio.run(routes.get_instruction_skill_summary()) == {"tools": 1, "proposals": {}}


def test_skill_routes_import_without_server_dependencies(tmp_path):
    script = """
import sys
from pathlib import Path
from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url
root = Path(sys.argv[1])
select_desktop_profile(LaunchContext(1, root, root, 'a' * 32, 'b' * 32, 'c' * 32, root / 'cert', root / 'key'))
set_desktop_database_url('postgresql://localhost/desktop')
import ragtime.skills.routes
assert 'prisma' not in sys.modules
assert 'ragtime.mcp.server' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
