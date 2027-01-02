"""Behavioral checks for development container startup."""

import os
import signal
import socket
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def startup(tmp_path):
    with socket.socket() as api, socket.socket() as ui:
        api.bind(("0.0.0.0", 0))
        ui.bind(("0.0.0.0", 0))
        backend_port = str(api.getsockname()[1])
        frontend_port = str(ui.getsockname()[1])
    app = tmp_path / "app"
    frontend = app / "ragtime" / "frontend"
    frontend.mkdir(parents=True)
    (frontend / "package-lock.json").write_text("{}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls"
    for name, body in {
        "python": 'if [ "$1" = "-m" ]; then echo "$*" >> "$CALLS"; [ "$3" != "$FAIL_PRISMA" ]; else exec python3 "$@"; fi',
        "uvicorn": 'echo uvicorn $$ >> "$CALLS"; [ "$BACKEND_EXIT" != "1" ] || exit 1; [ "$UVICORN_IMMEDIATE" != "1" ] || exit 0; exec sleep 60 >/dev/null 2>&1',
        "curl": 'echo curl "$@" >> "$CALLS"; exit "${CURL_STATUS:-1}"',
        "npm": 'echo npm "$*" >> "$CALLS"; exit 0',
        "sleep": 'if [ "$1" = "60" ]; then exec /bin/sleep 60; fi; exit 0',
    }.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    script = tmp_path / "entrypoint.sh"
    source = (ROOT / "docker/entrypoint.sh").read_text()
    source = source.replace("/ragtime/ragtime", str(app / "ragtime")).replace("cd /ragtime", f"cd {app}")
    source = source.replace("/docker-scripts", str(tmp_path / "docker-scripts"))
    script.write_text(source)
    env = os.environ | {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHON_BIN": str(bin_dir / "python"),
        "CALLS": str(log),
        "DEBUG_MODE": "true",
        "DATABASE_URL": "postgresql://example",
        "PORT": backend_port,
        "API_PORT": frontend_port,
        "RAGTIME_DEV_VITE_PORT": frontend_port,
        "RAGTIME_DEV_PUBLIC_PORT": backend_port,
        "ENABLE_HTTPS": "false",
        "RAGTIME_CPUINFO_PATH": str(tmp_path / "missing"),
    }
    return script, env, log


def run_startup(startup, **overrides):
    script, env, log = startup
    result = subprocess.run(["bash", str(script)], cwd=ROOT, env=env | overrides, capture_output=True, text=True, timeout=10)
    return result, log.read_text() if log.exists() else ""


@pytest.mark.parametrize("stage", ["generate", "migrate"])
def test_prisma_failure_prevents_service_start(startup, stage):
    result, calls = run_startup(startup, FAIL_PRISMA=stage)
    assert result.returncode != 0
    assert stage in calls
    assert "uvicorn" not in calls
    assert "npm" not in calls


def test_backend_not_ready_prevents_frontend_and_cleans_up(startup):
    result, calls = run_startup(startup)
    assert result.returncode != 0
    assert "uvicorn" in calls
    assert "npm run" not in calls
    assert "UI Bind" not in result.stdout
    pid = int(next(line.split()[1] for line in calls.splitlines() if line.startswith("uvicorn ")))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_ready_https_backend_starts_frontend_and_is_cleaned_up(startup, tmp_path):
    cert = tmp_path / "cert"
    cert.touch()
    result, calls = run_startup(startup, ENABLE_HTTPS="true", SSL_CERT_FILE=str(cert), SSL_KEY_FILE=str(cert), CURL_STATUS="0")
    assert result.returncode == 0
    assert "npm run dev" in calls
    assert f"https://localhost:{startup[1]['PORT']}/health" in calls
    pid = int(next(line.split()[1] for line in calls.splitlines() if line.startswith("uvicorn ")))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_exited_backend_is_not_ready_even_if_health_succeeds(startup):
    # Simulate a late success response only once the supervisor has exited.
    # An immediate fake response can win the race with launching Uvicorn.
    curl = Path(startup[1]["PYTHON_BIN"]).parent / "curl"
    curl.write_text(
        "#!/bin/bash\n"
        "for attempt in {1..100}; do\n"
        "    pid=$(awk '/^uvicorn / {print $2}' \"$CALLS\")\n"
        '    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then exit 0; fi\n'
        "    /bin/sleep 0.01\n"
        "done\n"
        "exit 28\n"
    )
    result, calls = run_startup(startup, BACKEND_EXIT="1", CURL_STATUS="0")
    assert result.returncode != 0
    assert "npm run" not in calls


@pytest.mark.parametrize("backend_status", [0, 7])
def test_backend_exit_after_frontend_start_stops_frontend(startup, backend_status):
    script, env, log = startup
    bin_dir = Path(env["PYTHON_BIN"]).parent
    (bin_dir / "uvicorn").write_text('#!/bin/bash\nwhile [ ! -f "$FRONTEND_PID" ]; do /bin/sleep 0.02; done\nexit "$BACKEND_STATUS"\n')
    (bin_dir / "npm").write_text('#!/bin/bash\nif [ "$1" = "run" ]; then echo $$ > "$FRONTEND_PID"; exec /bin/sleep 60; fi\n')
    pid_file = log.parent / "frontend.pid"
    process = subprocess.Popen(
        ["bash", str(script)],
        cwd=ROOT,
        env=env | {"CURL_STATUS": "0", "FRONTEND_PID": str(pid_file), "BACKEND_STATUS": str(backend_status)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        try:
            status = process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            pytest.fail("entrypoint did not exit after the backend stopped")
        assert status == (backend_status or 1)
        assert pid_file.exists()
        frontend_pid = int(pid_file.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(frontend_pid, 0)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def test_frontend_failure_preserves_status_and_stops_backend(startup):
    _, env, _ = startup
    npm = Path(env["PYTHON_BIN"]).parent / "npm"
    npm.write_text('#!/bin/bash\n[ "$1" != "run" ] || exit 9\n')
    result, calls = run_startup(startup, CURL_STATUS="0")
    assert result.returncode == 9
    pid = int(next(line.split()[1] for line in calls.splitlines() if line.startswith("uvicorn ")))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("port", ["abc", "0", "65536"])
def test_app_rejects_invalid_listener_port(startup, port):
    result, calls = run_startup(startup, PORT=port)
    assert result.returncode != 0
    assert "uvicorn" not in calls


def test_app_rejects_duplicate_listener_ports(startup):
    result, calls = run_startup(startup, API_PORT=startup[1]["PORT"], RAGTIME_DEV_VITE_PORT=startup[1]["PORT"])
    assert result.returncode != 0
    assert "uvicorn" not in calls


@pytest.mark.parametrize("name", ["API_PORT", "RAGTIME_DEV_VITE_PORT", "RAGTIME_DEV_PUBLIC_PORT"])
def test_app_rejects_invalid_configured_dev_port(startup, name):
    result, calls = run_startup(startup, **{name: "invalid"})
    assert result.returncode != 0
    assert "uvicorn" not in calls


def test_app_rejects_vite_health_port_mismatch(startup):
    result, calls = run_startup(startup, RAGTIME_DEV_VITE_PORT=startup[1]["PORT"])
    assert result.returncode != 0
    assert "uvicorn" not in calls


@pytest.mark.parametrize("script", ["entrypoint.sh", "entrypoint.runtime.sh"])
def test_dev_rejects_occupied_listener(startup, script):
    with socket.socket() as listener:
        listener.bind(("0.0.0.0", 0))
        listener.listen()
        _, env, log = startup
        path = startup[0] if script == "entrypoint.sh" else ROOT / "docker" / script
        result = subprocess.run(
            ["bash", str(path)],
            cwd=ROOT,
            env=env | {"PORT": str(listener.getsockname()[1]), "UVICORN_IMMEDIATE": "1"},
            capture_output=True,
            text=True,
            timeout=10,
        )
    assert result.returncode != 0
    assert not log.exists() or "uvicorn" not in log.read_text()


@pytest.mark.parametrize("port", ["abc", "0", "65536"])
def test_runtime_rejects_invalid_listener(startup, port):
    _, env, log = startup
    result = subprocess.run(
        ["bash", str(ROOT / "docker/entrypoint.runtime.sh")],
        env=env | {"PORT": port, "UVICORN_IMMEDIATE": "1"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert not log.exists() or "uvicorn" not in log.read_text()
