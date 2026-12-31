import copy
import inspect
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from ragtime import desktop_data, desktop_history
from ragtime.desktop_storage import _Cluster
from ragtime.skills.contract import ALWAYS_INCLUDE_BUDGET_CHARS

SOURCE = "s" * 32
DESTINATION = "d" * 32


def test_rewrap_nested_tree_without_mutation():
    original = {"secret": desktop_data.wrap(SOURCE, "value"), "nested": [1, {"secret": desktop_data.wrap(SOURCE, "other")}]}
    snapshot = copy.deepcopy(original)
    result = desktop_data.rewrap_encrypted_tree(original, SOURCE, DESTINATION)
    assert original == snapshot
    assert desktop_data.unwrap(DESTINATION, result["secret"]) == "value"
    assert desktop_data.unwrap(DESTINATION, result["nested"][1]["secret"]) == "other"


def test_rewrap_rejects_corrupt_tokens():
    with pytest.raises(ValueError):
        desktop_data.rewrap_encrypted_tree(["enc::bad"], SOURCE, DESTINATION)


@pytest.mark.parametrize(
    "key,token,valid",
    [
        (SOURCE, desktop_data.wrap(SOURCE, "value"), True),
        (DESTINATION, desktop_data.wrap(SOURCE, "value"), False),
        (SOURCE, "enc::bad", False),
    ],
)
def test_verify_tool_credentials(key, token, valid):
    db = SimpleNamespace(
        execute=lambda query: SimpleNamespace(fetchall=lambda: [{"id": "tool", "tool_type": "postgres", "connection_config": {"nested": [token]}}])
    )
    if valid:
        desktop_data.verify_tool_configs_decryptable(cast(Any, db), key)
    else:
        with pytest.raises(ValueError, match="Cannot verify saved tool credentials"):
            desktop_data.verify_tool_configs_decryptable(cast(Any, db), key)


def tool_archive():
    tool: dict[str, Any] = dict.fromkeys(desktop_data._TOOL_COLUMNS)
    tool.update(
        id="tool",
        name="example",
        tool_type="http_api",
        connection_config={},
        group_id=None,
        enabled=True,
        description="",
        max_results=100,
        timeout_max_seconds=300,
        allow_write=False,
        sort_order=0,
    )
    return {"version": 1, "groups": [], "tools": [tool], "skills": []}


def load_archive(tmp_path, body):
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(body))
    body = desktop_data._load_tools(path, SOURCE, DESTINATION)
    assert body is not None
    return body


@pytest.mark.parametrize("tool_type", ["postgres", "mysql", "mssql", "http_api", "ssh_shell", "windows_shell", "odoo_shell"])
def test_allowed_tool_types(tmp_path, tool_type):
    body = tool_archive()
    body["tools"][0]["tool_type"] = tool_type
    if tool_type == "odoo_shell":
        body["tools"][0]["connection_config"] = {"mode": "ssh"}
    assert load_archive(tmp_path, body)["tools"][0]["tool_type"] == tool_type


def test_odoo_without_mode_is_rejected(tmp_path):
    body = tool_archive()
    body["tools"][0]["tool_type"] = "odoo_shell"
    with pytest.raises(ValueError, match="Only SSH mode"):
        load_archive(tmp_path, body)


@pytest.mark.parametrize("tool_type", ["filesystem_indexer", "solidworks", "influxdb", "solidworks_pdm"])
def test_disallowed_tool_types(tmp_path, tool_type):
    body = tool_archive()
    body["tools"][0]["tool_type"] = tool_type
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


@pytest.mark.parametrize("field", ["container", "docker_network", "docker_ssh_enabled", "pairing_id", "schema_index_enabled", "allow_userspace_mount"])
def test_disallowed_configuration(tmp_path, field):
    body = tool_archive()
    body["tools"][0]["connection_config"][field] = "enabled"
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


@pytest.mark.parametrize("flow", ["authorization_code", "authorization_code_pkce"])
def test_redirect_oauth_rejected(tmp_path, flow):
    body = tool_archive()
    body["tools"][0]["connection_config"].update(auth_mode="oauth2", oauth_flow=flow)
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


def test_oauth_state_removed_and_other_secrets_rewrapped(tmp_path):
    body = tool_archive()
    body["tools"][0]["connection_config"] = {
        "oauth_session_id": "session",
        "oauth_access_token": desktop_data.wrap(SOURCE, "transient"),
        "oauth_refresh_token": "refresh",
        "request_headers": [{"name": "X-Test", "value": desktop_data.wrap(SOURCE, "retained")}],
    }
    config = load_archive(tmp_path, body)["tools"][0]["connection_config"]
    assert set(config) == {"request_headers"}
    assert desktop_data.unwrap(DESTINATION, config["request_headers"][0]["value"]) == "retained"


def test_missing_tools_file_is_legacy_archive(tmp_path):
    assert desktop_data._load_tools(tmp_path / "tools.json", SOURCE, DESTINATION) is None


def test_tools_symlink_rejected(tmp_path):
    target = tmp_path / "target"
    target.write_text("{}")
    link = tmp_path / "tools.json"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        desktop_data._load_tools(link, SOURCE, DESTINATION)


def test_invalid_version_rejected(tmp_path):
    body = tool_archive()
    body["version"] = 2
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


@pytest.mark.parametrize("mode,valid", [("always", True), ("on_demand", True), ("other", False)])
def test_skill_modes(tmp_path, mode, valid):
    body = tool_archive()
    skill: dict[str, Any] = dict.fromkeys(desktop_data._SKILL_COLUMNS)
    skill.update(id="skill", tool_config_id="tool", name="skill", description="description", content="text", mode=mode, enabled=True, sort_order=0)
    body["skills"] = [skill]
    if valid:
        assert load_archive(tmp_path, body)["skills"][0]["mode"] == mode
    else:
        with pytest.raises(ValueError):
            load_archive(tmp_path, body)


@pytest.mark.parametrize("table", ["tool_configs", "tool_groups"])
def test_history_import_rejects_nonempty_tools(tmp_path, monkeypatch, table):
    class Database:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query):
            return SimpleNamespace(fetchone=lambda: (1,) if query == f"SELECT 1 FROM {table} LIMIT 1" else None)

    monkeypatch.setattr(desktop_history, "_load", lambda path: {"chats": [], "branches": [], "attachments": []})
    monkeypatch.setattr(desktop_history.psycopg.Connection, "connect", lambda *args, **kwargs: Database())
    with pytest.raises(ValueError, match="Restore into a new profile only"):
        with desktop_history.history_import("", cast(Any, None), tmp_path, require_empty=True):
            pytest.fail("Must reject nonempty tools")


class PortableDatabase:
    """Simulated Database for the portable export: settings use fetchone, tool tables use fetchall."""

    def __init__(self, settings, tables=None):
        self.settings = settings
        self.tables = tables

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=None):
        if "FROM app_settings" in query:
            return SimpleNamespace(fetchone=lambda: self.settings)
        if self.tables is None:
            return SimpleNamespace(fetchone=lambda: None)
        # instruction_skills also references tool_configs in a subquery, so match it first.
        for table in ("instruction_skills", "tool_configs", "tool_groups"):
            if f"FROM {table}" in query:
                rows = self.tables[table]
                return SimpleNamespace(fetchall=lambda: [dict(row) for row in rows])
        raise AssertionError(query)


def export_portable(tmp_path, monkeypatch, database):
    profile = tmp_path / "profile"
    profile.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(desktop_data, "export_history", lambda url, profile, path: None)
    monkeypatch.setattr(desktop_data.psycopg.Connection, "connect", lambda *args, **kwargs: database)
    desktop_data.BackupService(profile, tmp_path / "payload", SOURCE)._write_portable_data("postgresql://fake", data)
    return data


def test_empty_store_omits_tools_archive(tmp_path, monkeypatch):
    settings = dict.fromkeys(desktop_data._PORTABLE_SETTINGS, "value")
    data = export_portable(tmp_path, monkeypatch, PortableDatabase(settings))
    assert (data / "provider.json").is_file()
    assert not (data / "tools.json").exists()


def test_nonempty_tools_export_restores_roundtrip(tmp_path, monkeypatch):
    settings = dict.fromkeys(desktop_data._PORTABLE_SETTINGS, "value")
    group: dict[str, Any] = dict.fromkeys(desktop_data._GROUP_COLUMNS, None)
    group.update(id="group", name="Group", description="", sort_order=0)
    tool: dict[str, Any] = dict.fromkeys(desktop_data._TOOL_COLUMNS, None)
    tool.update(
        id="tool",
        name="example",
        tool_type="http_api",
        enabled=True,
        description="",
        max_results=100,
        timeout_max_seconds=300,
        allow_write=False,
        sort_order=0,
        connection_config={"base_url": "https://example.test", "oauth_access_token": "transient"},
        group_id="group",
    )
    skill: dict[str, Any] = dict.fromkeys(desktop_data._SKILL_COLUMNS, None)
    skill.update(id="skill", tool_config_id="tool", name="skill", description="description", content="text", mode="always", enabled=True, sort_order=0)
    tables = {"tool_groups": [group], "tool_configs": [tool], "instruction_skills": [skill]}

    data = export_portable(tmp_path, monkeypatch, PortableDatabase(settings, tables))
    assert (data / "tools.json").is_file()

    body = desktop_data._load_tools(data / "tools.json", SOURCE, DESTINATION)
    assert body is not None
    assert [row["id"] for row in body["groups"]] == ["group"]
    assert body["tools"][0]["connection_config"] == {"base_url": "https://example.test"}
    assert [row["id"] for row in body["skills"]] == ["skill"]

    statements = []
    restore_db = SimpleNamespace(execute=lambda query, values=None: statements.append(values))
    desktop_data._insert_tools(cast(Any, restore_db), body)
    # One group, one tool and its default access policy, one skill.
    assert len(statements) == 4


@pytest.mark.parametrize("value", ["plaintext", 123, {"bad": 1}])
def test_reject_unprotected_flat_credentials(tmp_path, value):
    body = tool_archive()
    body["tools"][0].update(tool_type="postgres", connection_config={"password": value})
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


@pytest.mark.parametrize("field", ["request_headers", "token_request_headers", "token_request_fields", "request_body_fields"])
def test_reject_unprotected_nested_credentials(tmp_path, field):
    body = tool_archive()
    body["tools"][0]["connection_config"][field] = [{"name": "key", "value": "plaintext"}]
    with pytest.raises(ValueError, match="unprotected credential"):
        load_archive(tmp_path, body)


def test_verify_rejects_plaintext_credentials():
    db = SimpleNamespace(
        execute=lambda query: SimpleNamespace(fetchall=lambda: [{"id": "tool", "tool_type": "postgres", "connection_config": {"password": "plaintext"}}])
    )
    with pytest.raises(ValueError, match="Cannot verify"):
        desktop_data.verify_tool_configs_decryptable(cast(Any, db), SOURCE)


def test_reject_invalid_tool_limits(tmp_path):
    body = tool_archive()
    body["tools"][0]["max_results"] = 0
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


@pytest.mark.parametrize("duplicate", [True, False])
def test_reject_invalid_skill_collection(tmp_path, duplicate):
    body = tool_archive()
    skill: dict[str, Any] = dict.fromkeys(desktop_data._SKILL_COLUMNS)
    skill.update(
        id="skill",
        tool_config_id="tool",
        name="skill",
        description="description",
        content="x" * (1 if duplicate else ALWAYS_INCLUDE_BUDGET_CHARS // 2 + 1),
        mode="always",
        enabled=True,
        sort_order=0,
    )
    other = dict(skill, id="other", name="skill" if duplicate else "other")
    body["skills"] = [skill, other]
    with pytest.raises(ValueError):
        load_archive(tmp_path, body)


def test_non_oauth_stale_flow_exports_and_restores(tmp_path, monkeypatch):
    tool = tool_archive()["tools"][0]
    tool["connection_config"] = {"auth_mode": "none", "oauth_flow": "authorization_code_pkce"}
    tables = {"tool_groups": [], "tool_configs": [tool], "instruction_skills": []}
    data = export_portable(tmp_path, monkeypatch, PortableDatabase(dict.fromkeys(desktop_data._PORTABLE_SETTINGS, "value"), tables))
    body = desktop_data._load_tools(data / "tools.json", SOURCE, DESTINATION)
    assert body is not None
    assert "oauth_flow" not in body["tools"][0]["connection_config"]


def test_runtime_grants_include_tool_crud_and_search_scope():
    source = inspect.getsource(_Cluster)
    crud = source.split("GRANT SELECT, INSERT, UPDATE, DELETE ON", 1)[1].split("TO ragtime_app", 1)[0]
    for table in ("tool_configs", "tool_groups", "tool_access_policies", "instruction_skills"):
        assert table in crud
    read = source.split("GRANT SELECT ON content_protection_config", 1)[1].split("TO ragtime_app", 1)[0]
    assert "native_search_scopes" in read


@pytest.mark.parametrize("failure", ["insert", "verify"])
def test_tool_failure_rolls_back_history_transaction(tmp_path, monkeypatch, failure):
    class Database:
        def __init__(self):
            self.pending = []
            self.committed = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, *_args):
            if exc_type is None:
                self.committed.extend(self.pending)
            self.pending.clear()
            return False

        def execute(self, query, values=None):
            self.pending.append(str(query))
            return SimpleNamespace(fetchone=lambda: None)

    db = Database()
    monkeypatch.setattr(desktop_history, "_load", lambda path: {"chats": [], "branches": [], "attachments": []})
    monkeypatch.setattr(desktop_history, "_owner", lambda db: "owner")
    monkeypatch.setattr(desktop_history.psycopg.Connection, "connect", lambda *args, **kwargs: db)
    body = tool_archive()
    if failure == "insert":

        def fail_after_insert(query, values=None):
            db.pending.append(str(query))
            raise ValueError("insert failed")

        monkeypatch.setattr(db, "execute", fail_after_insert)
    else:
        monkeypatch.setattr(desktop_data, "verify_tool_configs_decryptable", lambda *args: (_ for _ in ()).throw(ValueError("verify failed")))
    with pytest.raises(ValueError):
        with desktop_history.history_import("", cast(Any, None), tmp_path) as (transaction, _):
            desktop_data._insert_tools(transaction, body)
            desktop_data.verify_tool_configs_decryptable(transaction, DESTINATION)
    assert not db.pending
    assert not db.committed
