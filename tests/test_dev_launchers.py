import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ragtime.config.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("configured,expected", [("", 15434), ("16434", 16434)])
def test_dev_database_port_matches_compose_default_and_preserves_explicit_url(monkeypatch, configured, expected):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("ENCRYPTION_KEY", "test-encryption-key")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("RAGTIME_DEV_DB_PORT", configured)
    assert Settings().database_url.endswith(f"@127.0.0.1:{expected}/ragtime")
    url = "postgresql://user@ragtime-db:5432/ragtime"
    assert Settings(DATABASE_URL=url).database_url == url


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout with spaces"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    for name in ("dev-stack.sh", "switch-dev-worktree.sh", "bootstrap-dev-python.sh"):
        source = ROOT / "scripts" / name
        if source.exists():
            shutil.copy(source, scripts / name)
    return root


def run_launcher(checkout, tmp_path, *args, exit_code=0):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    capture = tmp_path / "arguments"
    python = bin_dir / "python3"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE"\nexit "${EXIT_CODE:-0}"\n')
    python.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CAPTURE=str(capture), EXIT_CODE=str(exit_code))
    result = subprocess.run(
        ["bash", str(checkout / "scripts/dev-stack.sh"), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, capture


@pytest.mark.parametrize("action", ["start", "stop", "restart", "rebuild", "down"])
def test_launcher_passes_action_and_checkout(checkout, tmp_path, action):
    result, capture = run_launcher(checkout, tmp_path, action)
    assert result.returncode == 0
    assert capture.read_text().splitlines() == [
        str(checkout / "scripts/switch_dev_worktree.py"),
        "--action",
        action,
        str(checkout),
    ]


@pytest.mark.parametrize("args", [(), ("invalid",), ("start", "extra")])
def test_launcher_rejects_invalid_arguments(checkout, tmp_path, args):
    result, capture = run_launcher(checkout, tmp_path, *args)
    assert result.returncode != 0
    assert not capture.exists()


def test_launcher_propagates_failure(checkout, tmp_path):
    result, _ = run_launcher(checkout, tmp_path, "start", exit_code=23)
    assert result.returncode == 23


def test_bootstrap_stops_after_failed_install(checkout, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3.12").symlink_to("/bin/true")
    venv_bin = checkout / ".venv/bin"
    venv_bin.mkdir(parents=True)
    python = venv_bin / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CAPTURE"\nif [ "$1 $2 $3" = "-m pip install" ]; then exit 19; fi\n')
    python.chmod(0o755)
    capture = tmp_path / "bootstrap-log"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CAPTURE=str(capture))
    result = subprocess.run(
        ["bash", str(checkout / "scripts/bootstrap-dev-python.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 19
    commands = capture.read_text().splitlines()
    assert "-m ensurepip --upgrade" in commands
    assert not any("prisma generate" in command for command in commands)


def test_bootstrap_installs_into_selected_checkout(checkout, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3.12").symlink_to("/bin/true")
    venv_bin = checkout / ".venv/bin"
    venv_bin.mkdir(parents=True)
    python = venv_bin / "python"
    python.write_text('#!/bin/bash\nprintf "<%s>" "$@" >> "$CAPTURE"\nprintf "\\n" >> "$CAPTURE"\n')
    python.chmod(0o755)
    capture = tmp_path / "bootstrap-log"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CAPTURE=str(capture))
    result = subprocess.run(
        ["bash", str(checkout / "scripts/bootstrap-dev-python.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    commands = capture.read_text()
    assert f"<-m><pip><install><-e><{checkout}[app,runtime,test]>" in commands
    assert "<-m><prisma><generate>" in commands


def test_editor_actions_use_shared_launchers():
    actions = json.loads((ROOT / ".openchamber/project.json").read_text())["projectActions"]
    by_id = {action["id"]: action for action in actions}
    assert len(by_id) == len(actions)
    for action in ("start", "stop", "restart", "rebuild", "down"):
        entry = by_id[f"ragtime-dev-{action}"]
        assert entry["command"] == f"bash scripts/dev-stack.sh {action}"
        assert entry.get("runIn") != "parent"
    assert by_id["switch-to-worktree"].get("runIn") != "parent"
    assert by_id["ragtime-bootstrap-python"]["command"] == "bash scripts/bootstrap-dev-python.sh"
    tasks = json.loads((ROOT / ".vscode/tasks.json").read_text())["tasks"]
    by_label = {task["label"]: task for task in tasks}
    for action in ("start", "stop", "restart", "rebuild"):
        task = by_label[f"{action.title()} Development Stack"]
        assert task["command"] == f'bash "${{workspaceFolder}}/scripts/dev-stack.sh" {action}'
        assert "dependsOn" not in task
    assert "scripts/bootstrap-dev-python.sh" in by_label["Bootstrap Python Dev Environment"]["command"]
