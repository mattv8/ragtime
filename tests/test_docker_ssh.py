import asyncio
import socket
import subprocess
import threading
import time
from typing import Any, cast
from unittest.mock import Mock

import psycopg2
import pytest

from ragtime.core.docker_ssh import docker_ssh_config_from_dict, execute_docker_command_on_remote_host
from ragtime.core.ssh import SSHConfig, SSHResult
from ragtime.indexer.routes import (
    _POSTGRES_HEARTBEAT_TUNNEL_TIMEOUT_SECONDS,
    DockerDiscoverRequest,
    ToolTestResponse,
    _discover_remote_docker_resources,
    _heartbeat_mysql,
    _heartbeat_odoo,
    _heartbeat_postgres,
    _heartbeat_postgres_direct_sync,
    _heartbeat_ssh,
    _test_odoo_docker_connection,
    _test_postgres_connection,
)
from ragtime.indexer.tool_health import get_heartbeat_timeout_seconds
from ragtime.tools.odoo_shell import ODOO_OUTPUT_BEGIN_MARKER, ODOO_OUTPUT_END_MARKER, filter_odoo_output


def test_docker_ssh_config_from_dict_respects_disabled_toggle() -> None:
    config = docker_ssh_config_from_dict(
        {
            "docker_ssh_enabled": False,
            "docker_ssh_host": "example.com",
            "docker_ssh_user": "ubuntu",
            "docker_ssh_password": "secret",
        }
    )

    assert config is None


def test_docker_ssh_config_from_dict_maps_prefixed_fields() -> None:
    config = docker_ssh_config_from_dict(
        {
            "docker_ssh_enabled": True,
            "docker_ssh_host": "example.com",
            "docker_ssh_port": 2222,
            "docker_ssh_user": "ubuntu",
            "docker_ssh_key_content": "PRIVATE KEY",
            "docker_ssh_key_passphrase": "passphrase",
        },
        timeout=45,
    )

    assert config is not None
    assert config.host == "example.com"
    assert config.port == 2222
    assert config.user == "ubuntu"
    assert config.key_content == "PRIVATE KEY"
    assert config.key_passphrase == "passphrase"
    assert config.timeout == 45


def test_execute_docker_command_on_remote_host_quotes_command_and_embeds_input_heredoc(monkeypatch) -> None:
    captured: dict[str, str | None] = {}

    def fake_execute_ssh_command(config: SSHConfig, command: str, input_data: str | None = None) -> SSHResult:
        captured["command"] = command
        captured["input_data"] = input_data
        return SSHResult(stdout="ok", stderr="", exit_code=0, success=True)

    monkeypatch.setattr("ragtime.core.docker_ssh.execute_ssh_command", fake_execute_ssh_command)

    ssh_config = SSHConfig(host="example.com", user="ubuntu", password="secret")
    result = execute_docker_command_on_remote_host(
        ssh_config,
        ["docker", "exec", "-i", "odoo-prod", "bash", "-c", "echo '$POSTGRES_DB'"],
        input_data="print('hello')\n",
    )

    assert result.success is True
    heredoc_block = "docker exec -i odoo-prod bash -c 'echo '\"'\"'$POSTGRES_DB'\"'\"'' <<'RAGTIME_DOCKER_STDIN'\nprint('hello')\n\nRAGTIME_DOCKER_STDIN"
    assert captured["command"] is not None
    assert heredoc_block in captured["command"]
    assert captured["command"].startswith("printf '%s\\n' __RAGTIME_DOCKER_OUTPUT_BEGIN__\n")
    assert "docker exec -i odoo-prod bash -c" in captured["command"]
    assert "<<'RAGTIME_DOCKER_STDIN'\nprint('hello')\n\nRAGTIME_DOCKER_STDIN\nstatus=$?" in captured["command"]
    assert captured["command"].endswith("printf '\\n%s\\n' __RAGTIME_DOCKER_OUTPUT_END__\nexit $status")
    assert captured["input_data"] is None


def test_execute_docker_command_on_remote_host_strips_shell_banner_from_stdout(monkeypatch) -> None:
    def fake_execute_ssh_command(config: SSHConfig, command: str, input_data: str | None = None) -> SSHResult:
        assert "docker ps --format" in command
        assert input_data is None
        return SSHResult(
            stdout=(
                'Docker LXC Container\nProvided by community-scripts\n__RAGTIME_DOCKER_OUTPUT_BEGIN__\n{"Names":"odoo-web"}\n\n__RAGTIME_DOCKER_OUTPUT_END__\n'
            ),
            stderr="",
            exit_code=0,
            success=True,
        )

    monkeypatch.setattr("ragtime.core.docker_ssh.execute_ssh_command", fake_execute_ssh_command)

    ssh_config = SSHConfig(host="example.com", user="ubuntu", password="secret")
    result = execute_docker_command_on_remote_host(ssh_config, ["docker", "ps", "--format", "{{json .}}"])

    assert result.success is True
    assert result.stdout == '{"Names":"odoo-web"}\n'


def test_execute_docker_command_on_remote_host_passes_stdout_through_when_markers_missing(monkeypatch) -> None:
    def fake_execute_ssh_command(config: SSHConfig, command: str, input_data: str | None = None) -> SSHResult:
        return SSHResult(stdout="plain output without markers\n", stderr="", exit_code=0, success=True)

    monkeypatch.setattr("ragtime.core.docker_ssh.execute_ssh_command", fake_execute_ssh_command)

    ssh_config = SSHConfig(host="example.com", user="ubuntu", password="secret")
    result = execute_docker_command_on_remote_host(ssh_config, ["docker", "ps"])

    assert result.success is True
    assert result.stdout == "plain output without markers\n"


def test_execute_docker_command_on_remote_host_keeps_output_after_begin_when_end_marker_missing(monkeypatch) -> None:
    def fake_execute_ssh_command(config: SSHConfig, command: str, input_data: str | None = None) -> SSHResult:
        return SSHResult(
            stdout=('login banner\n__RAGTIME_DOCKER_OUTPUT_BEGIN__\n{"Names":"odoo-web"}\n'),
            stderr="",
            exit_code=0,
            success=True,
        )

    monkeypatch.setattr("ragtime.core.docker_ssh.execute_ssh_command", fake_execute_ssh_command)

    ssh_config = SSHConfig(host="example.com", user="ubuntu", password="secret")
    result = execute_docker_command_on_remote_host(ssh_config, ["docker", "ps", "--format", "{{json .}}"])

    assert result.success is True
    assert result.stdout == '{"Names":"odoo-web"}\n'


def test_execute_docker_command_on_remote_host_handles_crlf_line_endings(monkeypatch) -> None:
    def fake_execute_ssh_command(config: SSHConfig, command: str, input_data: str | None = None) -> SSHResult:
        return SSHResult(
            stdout=('banner\r\n__RAGTIME_DOCKER_OUTPUT_BEGIN__\r\n{"Names":"odoo-web"}\r\n\r\n__RAGTIME_DOCKER_OUTPUT_END__\r\n'),
            stderr="",
            exit_code=0,
            success=True,
        )

    monkeypatch.setattr("ragtime.core.docker_ssh.execute_ssh_command", fake_execute_ssh_command)

    ssh_config = SSHConfig(host="example.com", user="ubuntu", password="secret")
    result = execute_docker_command_on_remote_host(ssh_config, ["docker", "ps", "--format", "{{json .}}"])

    assert result.success is True
    assert result.stdout == '{"Names":"odoo-web"}\r\n'


def test_execute_docker_command_on_remote_host_preserves_failure_status_and_stderr(monkeypatch) -> None:
    def fake_execute_ssh_command(config: SSHConfig, command: str, input_data: str | None = None) -> SSHResult:
        return SSHResult(
            stdout=("Docker LXC Container\n__RAGTIME_DOCKER_OUTPUT_BEGIN__\npartial output\n\n__RAGTIME_DOCKER_OUTPUT_END__\n"),
            stderr="docker: command failed",
            exit_code=1,
            success=False,
        )

    monkeypatch.setattr("ragtime.core.docker_ssh.execute_ssh_command", fake_execute_ssh_command)

    ssh_config = SSHConfig(host="example.com", user="ubuntu", password="secret")
    result = execute_docker_command_on_remote_host(ssh_config, ["docker", "ps"])

    assert result.success is False
    assert result.exit_code == 1
    assert result.stderr == "docker: command failed"
    assert result.stdout == "partial output\n"


def test_remote_docker_heartbeat_uses_longer_timeout() -> None:
    assert get_heartbeat_timeout_seconds({"docker_ssh_enabled": True}) == 15.0
    assert get_heartbeat_timeout_seconds({}, "ssh_shell") == 15.0


@pytest.mark.anyio
async def test_ssh_heartbeat_uses_deep_credential_check(monkeypatch) -> None:
    async def fake_deep_check(config: dict) -> ToolTestResponse:
        return ToolTestResponse(success=True, message="OK")

    monkeypatch.setattr("ragtime.indexer.routes._deep_ssh_credential_check", fake_deep_check)

    result = await _heartbeat_ssh({"host": "example.com", "user": "root", "port": 22})

    assert result.success is True
    assert result.message == "OK"


@pytest.mark.anyio
async def test_remote_odoo_docker_heartbeat_only_checks_container_running(monkeypatch) -> None:
    captured_commands: list[list[str]] = []

    async def fake_run_remote_docker_command(ssh_config, command, timeout=10.0, input_data=None):
        captured_commands.append(command)
        assert input_data is None
        assert timeout == 10.0
        return SSHResult(stdout="true\n", stderr="", exit_code=0, success=True)

    monkeypatch.setattr("ragtime.indexer.routes._run_remote_docker_command", fake_run_remote_docker_command)

    result = await _heartbeat_odoo(
        {
            "mode": "docker",
            "container": "doploy-dc56c846",
            "docker_ssh_enabled": True,
            "docker_ssh_host": "example.com",
            "docker_ssh_user": "root",
            "docker_ssh_password": "secret",
        }
    )

    assert result.success is True
    assert result.message == "OK"
    assert captured_commands == [["docker", "inspect", "-f", "{{.State.Running}}", "doploy-dc56c846"]]


@pytest.mark.anyio
async def test_remote_postgres_docker_heartbeat_uses_remote_docker(monkeypatch) -> None:
    captured_commands: list[list[str]] = []

    async def fake_run_remote_docker_command(ssh_config, command, timeout=10.0, input_data=None):
        captured_commands.append(command)
        assert input_data is None
        assert timeout == 10.0
        return SSHResult(stdout=" ?column?\n----------\n        1\n(1 row)\n", stderr="", exit_code=0, success=True)

    monkeypatch.setattr("ragtime.indexer.routes._run_remote_docker_command", fake_run_remote_docker_command)

    result = await _heartbeat_postgres(
        {
            "container": "doploy-dc56c846-db",
            "docker_ssh_enabled": True,
            "docker_ssh_host": "example.com",
            "docker_ssh_user": "root",
            "docker_ssh_password": "secret",
            "ssh_tunnel_enabled": True,
        }
    )

    assert result.success is True
    assert result.message == "OK"
    assert captured_commands == [
        [
            "docker",
            "exec",
            "-i",
            "doploy-dc56c846-db",
            "bash",
            "-c",
            'PGPASSWORD="${POSTGRES_PASSWORD}" psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" -c "SELECT 1;"',
        ]
    ]


@pytest.mark.anyio
async def test_postgres_heartbeat_uses_psycopg2_without_subprocess(monkeypatch) -> None:
    connection = Mock()
    connection.poll.return_value = psycopg2.extensions.POLL_OK
    cursor = connection.cursor.return_value
    connect = Mock(return_value=connection)
    subprocess = Mock()
    monkeypatch.setattr(psycopg2, "connect", connect)
    monkeypatch.setattr(
        "ragtime.indexer.routes._resolve_host_addresses_cancellable",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("10.20.30.40", 5433))],
    )
    monkeypatch.setattr("ragtime.indexer.routes.asyncio.create_subprocess_exec", subprocess)

    result = await _heartbeat_postgres({"host": "db.example", "port": 5433, "user": "alice", "password": "secret", "database": "app"})

    assert result == ToolTestResponse(success=True, message="OK")
    connect.assert_called_once_with(
        host="db.example", hostaddr="10.20.30.40", port=5433, user="alice", password="secret", dbname="app", connect_timeout=5, async_=1
    )
    subprocess.assert_not_called()
    cursor.execute.assert_called_once_with("SELECT 1")
    cursor.fetchone.assert_called_once()
    cursor.close.assert_called_once()
    connection.close.assert_called_once()


@pytest.mark.anyio
@pytest.mark.parametrize("host", [None, ""])
@pytest.mark.parametrize("connection_fails", [False, True])
async def test_postgres_heartbeat_tunnel_runs_in_worker_and_stops(monkeypatch, host, connection_fails) -> None:
    tunnel = Mock()
    connection = Mock()
    connection.poll.return_value = psycopg2.extensions.POLL_OK
    main_thread = threading.get_ident()
    config = {"ssh_tunnel_enabled": True}
    if host is not None:
        config["host"] = host

    def start_tunnel(received_config, received_host, received_port, **_kwargs):
        assert threading.get_ident() != main_thread
        assert received_config == config
        assert (received_host, received_port) == ("127.0.0.1", 5432)
        return tunnel, "127.0.0.1", 12345

    connect = Mock(side_effect=RuntimeError("connection failed") if connection_fails else None, return_value=connection)
    monkeypatch.setattr("ragtime.indexer.routes._start_ssh_tunnel_if_enabled", start_tunnel)
    monkeypatch.setattr(psycopg2, "connect", connect)

    result = await _heartbeat_postgres(config)

    assert result.success is not connection_fails
    connect.assert_called_once_with(host="127.0.0.1", hostaddr="127.0.0.1", port=12345, connect_timeout=10, async_=1)
    tunnel.stop.assert_called_once()
    if not connection_fails:
        connection.cursor.return_value.execute.assert_called_once_with("SELECT 1")
        connection.close.assert_called_once()


@pytest.mark.anyio
async def test_postgres_heartbeat_query_error_is_truncated_and_closes_resources(monkeypatch) -> None:
    tunnel = Mock()
    connection = Mock()
    connection.poll.return_value = psycopg2.extensions.POLL_OK
    cursor = connection.cursor.return_value
    cursor.execute.side_effect = RuntimeError("x" * 150)
    monkeypatch.setattr("ragtime.indexer.routes._start_ssh_tunnel_if_enabled", lambda *args, **_kwargs: (tunnel, "localhost", 5432))
    monkeypatch.setattr(
        "ragtime.indexer.routes._resolve_host_addresses_cancellable",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 5432))],
    )
    monkeypatch.setattr(psycopg2, "connect", Mock(return_value=connection))

    result = await _heartbeat_postgres({"host": "localhost"})

    assert result == ToolTestResponse(success=False, message="x" * 100)
    cursor.close.assert_called_once()
    connection.close.assert_called_once()
    tunnel.stop.assert_called_once()


def test_postgres_heartbeat_query_timeout_closes_resources(monkeypatch) -> None:
    tunnel = Mock()
    connection = Mock()
    cursor = connection.cursor.return_value
    connection.poll.side_effect = [psycopg2.extensions.POLL_OK] + [psycopg2.extensions.POLL_READ] * 100
    monkeypatch.setattr("ragtime.indexer.routes._start_ssh_tunnel_if_enabled", lambda *args, **_kwargs: (tunnel, "localhost", 5432))
    monkeypatch.setattr(psycopg2, "connect", Mock(return_value=connection))
    reader, writer = socket.socketpair()
    with reader, writer:
        connection.fileno.return_value = reader.fileno()
        result = _heartbeat_postgres_direct_sync({}, "localhost", 5432, "", "", "", timeout_seconds=0.15)
    assert not result.success
    assert "timed out" in result.message
    cursor.execute.assert_called_once_with("SELECT 1")
    cursor.close.assert_called_once()
    connection.close.assert_called_once()
    tunnel.stop.assert_called_once()


@pytest.mark.anyio
async def test_postgres_caller_timeout_cancels_worker_and_closes_resources(monkeypatch) -> None:
    tunnel = Mock()
    connection = Mock()
    worker_exited = threading.Event()
    connection.poll.return_value = psycopg2.extensions.POLL_READ
    tunnel.stop.side_effect = worker_exited.set
    monkeypatch.setattr("ragtime.indexer.routes._start_ssh_tunnel_if_enabled", lambda *args, **_kwargs: (tunnel, "localhost", 5432))
    monkeypatch.setattr(psycopg2, "connect", Mock(return_value=connection))
    reader, writer = socket.socketpair()
    with reader, writer:
        connection.fileno.return_value = reader.fileno()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_heartbeat_postgres({"host": "localhost"}), timeout=0.15)
        assert worker_exited.is_set()
    connection.close.assert_called_once()
    tunnel.stop.assert_called_once()


@pytest.mark.anyio
async def test_postgres_repeated_cancellation_drains_worker(monkeypatch) -> None:
    from ragtime.core.ssh import WorkerAbortController

    worker_entered = threading.Event()
    release_worker = threading.Event()
    worker_exited = threading.Event()
    cancel_calls = 0
    original_cancel = WorkerAbortController.cancel

    def cancel(controller: WorkerAbortController) -> None:
        nonlocal cancel_calls
        cancel_calls += 1
        original_cancel(controller)

    def connect(**_kwargs):
        worker_entered.set()
        try:
            release_worker.wait(5.0)
            raise RuntimeError("worker released")
        finally:
            worker_exited.set()

    monkeypatch.setattr(WorkerAbortController, "cancel", cancel)
    monkeypatch.setattr(psycopg2, "connect", connect)
    task = asyncio.create_task(_heartbeat_postgres({"host": "localhost"}))
    try:
        assert await asyncio.to_thread(worker_entered.wait, 2.0)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert cancel_calls == 1
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        assert not worker_exited.is_set()
    finally:
        release_worker.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)
    assert worker_exited.is_set()


def test_postgres_blackhole_connection_times_out() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        release = threading.Event()

        def blackhole() -> None:
            conn, _ = listener.accept()
            with conn:
                release.wait(2.0)

        server = threading.Thread(target=blackhole)
        server.start()
        start = time.monotonic()
        try:
            result = _heartbeat_postgres_direct_sync({}, "127.0.0.1", listener.getsockname()[1], "", "", "", timeout_seconds=0.2)
            elapsed = time.monotonic() - start
        finally:
            release.set()
            server.join(timeout=2.0)
    assert not result.success
    assert elapsed < 1.5


@pytest.mark.anyio
async def test_postgres_tunnel_startup_timeout_aborts_and_drains_worker(monkeypatch) -> None:
    aborted = threading.Event()
    worker_exited = threading.Event()
    client = Mock()
    client.close.side_effect = aborted.set
    timeouts: list[float] = []

    def start_tunnel(_config, _host, _port, *, total_timeout, cancel_event, on_client_created):
        timeouts.append(total_timeout)
        on_client_created(client)
        try:
            assert aborted.wait(timeout=2.0)
            assert cancel_event.is_set()
            raise TimeoutError("cancelled")
        finally:
            worker_exited.set()

    monkeypatch.setattr("ragtime.indexer.routes._start_ssh_tunnel_if_enabled", start_tunnel)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(_heartbeat_postgres({"ssh_tunnel_enabled": True}), timeout=0.15)
    assert 0 < timeouts[0] <= _POSTGRES_HEARTBEAT_TUNNEL_TIMEOUT_SECONDS
    client.close.assert_called_once()
    assert worker_exited.is_set()


def test_postgres_waits_for_readiness_before_polling_again() -> None:
    from ragtime.indexer.routes import _wait_psycopg2_async

    reader, writer = socket.socketpair()
    with reader, writer:
        conn = Mock()
        conn.fileno.return_value = reader.fileno()
        made_readable = threading.Event()
        polls = 0

        def poll():
            nonlocal polls
            polls += 1
            if polls == 1:
                return psycopg2.extensions.POLL_READ
            assert made_readable.is_set()
            return psycopg2.extensions.POLL_OK

        def make_readable():
            made_readable.set()
            writer.send(b"x")

        conn.poll.side_effect = poll
        timer = threading.Timer(0.18, make_readable)
        timer.start()
        try:
            _wait_psycopg2_async(conn, time.monotonic() + 2)
        finally:
            timer.join()
        assert conn.poll.call_count == 2


@pytest.mark.parametrize("host", ["/var/run/postgresql", "@postgres"])
def test_postgres_unix_socket_skips_dns(monkeypatch, host) -> None:
    resolve = Mock()
    connection = Mock()
    connection.poll.return_value = psycopg2.extensions.POLL_OK
    connect = Mock(return_value=connection)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(psycopg2, "connect", connect)
    result = _heartbeat_postgres_direct_sync({}, host, 5432, "", "", "")
    assert result.success
    resolve.assert_not_called()
    assert connect.call_args.kwargs["host"] == host
    assert "hostaddr" not in connect.call_args.kwargs


def test_postgres_failover_after_dns_failure(monkeypatch) -> None:
    def resolve(host, port, *_args, **_kwargs):
        if host == "primary.db.test":
            raise socket.gaierror("DNS failed")
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.42", port))]

    connection = Mock()
    connection.poll.return_value = psycopg2.extensions.POLL_OK
    connect = Mock(return_value=connection)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(psycopg2, "connect", connect)
    result = _heartbeat_postgres_direct_sync({}, "primary.db.test,standby.db.test", 5432, "", "", "")
    assert result.success
    assert connect.call_args.kwargs["host"] == "standby.db.test"
    assert connect.call_args.kwargs["hostaddr"] == "192.0.2.42"


def test_postgres_healthy_primary_skips_backup_dns_lookup(monkeypatch) -> None:
    resolved_hosts: list[str] = []

    def resolve(host, port, *_args, **_kwargs):
        resolved_hosts.append(host)
        if host == "stalled-backup.db.test":
            raise AssertionError("backup DNS lookup should not be called")
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.10", port))]

    connection = Mock()
    connection.poll.return_value = psycopg2.extensions.POLL_OK
    connect = Mock(return_value=connection)
    monkeypatch.setattr("ragtime.indexer.routes._resolve_host_addresses_cancellable", resolve)
    monkeypatch.setattr(psycopg2, "connect", connect)
    result = _heartbeat_postgres_direct_sync({}, "primary.db.test,stalled-backup.db.test", 5432, "", "", "")
    assert result.success
    assert resolved_hosts == ["primary.db.test"]
    assert connect.call_args.kwargs["host"] == "primary.db.test"
    assert connect.call_args.kwargs["hostaddr"] == "192.0.2.10"


def test_postgres_rejects_poll_ok_after_deadline() -> None:
    from ragtime.indexer.routes import _wait_psycopg2_async

    def slow_poll() -> int:
        time.sleep(0.02)
        return psycopg2.extensions.POLL_OK

    conn = Mock()
    conn.poll.side_effect = slow_poll
    with pytest.raises(TimeoutError):
        _wait_psycopg2_async(conn, time.monotonic() + 0.01)


@pytest.mark.anyio
async def test_postgres_stalled_dns_does_not_block_event_loop(monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()
    connect = Mock()

    def resolve(*args, **kwargs):
        entered.set()
        release.wait(2)
        return []

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(psycopg2, "connect", connect)
    monkeypatch.setattr("ragtime.indexer.routes._POSTGRES_HEARTBEAT_TIMEOUT_SECONDS", 0.12)
    task = asyncio.create_task(_heartbeat_postgres({"host": "db.internal.test"}))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        await asyncio.wait_for(asyncio.sleep(0.01), 0.1)
        result = await asyncio.wait_for(task, 0.5)
        assert not result.success
        assert "timed out" in result.message
        connect.assert_not_called()
    finally:
        release.set()


@pytest.mark.anyio
async def test_pdm_tunnel_cancellation_drains_worker(monkeypatch) -> None:
    from ragtime.indexer.routes import _heartbeat_pdm

    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    client = Mock()

    def start_tunnel(_config, _host, _port, *, total_timeout, cancel_event, on_client_created):
        on_client_created(client)
        entered.set()
        release.wait(2)
        exited.set()
        raise TimeoutError("cancelled")

    monkeypatch.setattr("ragtime.indexer.routes._start_ssh_tunnel_if_enabled", start_tunnel)
    task = asyncio.create_task(_heartbeat_pdm({"host": "db", "user": "u", "password": "p", "database": "d", "ssh_tunnel_enabled": True}))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        await asyncio.wait_for(asyncio.sleep(0.01), 0.2)
        task.cancel()
        await asyncio.sleep(0.02)
        client.close.assert_called_once()
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert exited.is_set()


@pytest.mark.anyio
async def test_remote_docker_timeout_cancels_and_drains(monkeypatch) -> None:
    from ragtime.indexer.routes import _run_remote_docker_command

    entered = threading.Event()
    release = threading.Event()
    client = Mock()
    observed: dict[str, Any] = {}

    def run(config, command, *, input_data, cancel_event, on_client_created):
        observed.update(config=config, cancel_event=cancel_event, command=command)
        on_client_created(client)
        entered.set()
        release.wait(2)
        return SSHResult(stdout="", stderr="", exit_code=0, success=True)

    monkeypatch.setattr("ragtime.indexer.routes.execute_docker_command_on_remote_host", run)
    task = asyncio.create_task(_run_remote_docker_command(SSHConfig(host="host", user="user", total_timeout=5), ["docker"], timeout=0.05))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        await asyncio.sleep(0.1)
        assert observed["config"].total_timeout == 0.05
        assert observed["cancel_event"].is_set()
        client.close.assert_called_once()
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(TimeoutError):
        await task


@pytest.mark.anyio
async def test_monitor_holds_ssh_slots_until_workers_drain(monkeypatch) -> None:
    from ragtime.indexer.tool_health import ToolHealthMonitor

    release = threading.Event()
    three_entered = threading.Event()
    lock = threading.Lock()
    entered = 0
    active = 0
    maximum = 0

    def check(_config, *, cancel_event, on_client_created):
        nonlocal entered, active, maximum
        with lock:
            entered += 1
            active += 1
            maximum = max(maximum, active)
            if entered == 3:
                three_entered.set()
        release.wait(2)
        with lock:
            active -= 1
        return SSHResult(stdout="", stderr="", exit_code=0, success=True)

    async def persist(_statuses):
        pass

    monkeypatch.setattr("ragtime.indexer.routes.test_ssh_connection", check)
    monkeypatch.setattr("ragtime.indexer.tool_health.get_heartbeat_timeout_seconds", lambda *_args: 0.06)
    monitor = ToolHealthMonitor()
    monkeypatch.setattr(monitor, "_persist_statuses", persist)
    tools = [{"id": str(i), "tool_type": "ssh_shell", "connection_config": {"host": f"worker-{i}", "user": "u"}} for i in range(4)]
    task = asyncio.create_task(monitor.check_once(tools))
    try:
        assert await asyncio.to_thread(three_entered.wait, 1)
        await asyncio.sleep(0.15)
        with lock:
            assert entered == 3
            assert maximum == 3
    finally:
        release.set()
    await asyncio.wait_for(task, 2)
    assert entered == 4
    assert maximum == 3


@pytest.mark.anyio
async def test_monitor_holds_tunneled_mssql_slots_until_workers_drain(monkeypatch) -> None:
    from ragtime.indexer.tool_health import ToolHealthMonitor

    release = threading.Event()
    three_entered = threading.Event()
    lock = threading.Lock()
    entered = 0
    active = 0
    maximum = 0

    class BlockingTunnel:
        def __init__(self, config):
            self.local_port = 1433

        def start(self, *, cancel_event=None, on_client_created=None):
            nonlocal entered, active, maximum
            with lock:
                entered += 1
                active += 1
                maximum = max(maximum, active)
                if entered == 3:
                    three_entered.set()
            try:
                release.wait(3)
            finally:
                with lock:
                    active -= 1
            return self.local_port

        def stop(self):
            pass

    async def persist(_statuses):
        pass

    monkeypatch.setattr("ragtime.core.ssh.SSHTunnel", BlockingTunnel)
    monkeypatch.setattr("ragtime.tools.mssql._mssql_connect", Mock(side_effect=RuntimeError("connection refused")))
    monkeypatch.setattr("ragtime.indexer.tool_health.get_heartbeat_timeout_seconds", lambda *_args: 0.06)
    monitor = ToolHealthMonitor()
    monkeypatch.setattr(monitor, "_persist_statuses", persist)
    config = {
        "host": "db.internal",
        "user": "sa",
        "database": "app",
        "ssh_tunnel_enabled": True,
        "ssh_tunnel_host": "bastion",
        "ssh_tunnel_user": "root",
        "ssh_tunnel_password": "pw",
    }
    tools = [{"id": str(i), "tool_type": "mssql", "connection_config": config} for i in range(4)]
    task = asyncio.create_task(monitor.check_once(tools))
    try:
        assert await asyncio.to_thread(three_entered.wait, 1)
        await asyncio.sleep(0.15)
        with lock:
            assert entered == 3
            assert active == 3
            assert maximum == 3
    finally:
        release.set()
    await asyncio.wait_for(task, 2)
    assert maximum == 3


@pytest.mark.parametrize("cancel", [True, False])
@pytest.mark.anyio
async def test_mysql_container_stops_launching_commands_after_cancel_or_deadline(monkeypatch, cancel: bool) -> None:
    from ragtime.tools.mysql import test_mysql_connection

    started = threading.Event()
    killed = threading.Event()
    launched: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **_kwargs: object) -> None:
            launched.append(list(cmd))
            self.cmd = list(cmd)
            self.returncode: int | None = None
            started.set()

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9
            killed.set()

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if killed.is_set():
                return "", ""
            if cancel:
                killed.wait(timeout if timeout is not None else 2.0)
                if killed.is_set():
                    return "", ""
                raise subprocess.TimeoutExpired(self.cmd, timeout or 0.0)
            if not killed.wait(timeout if timeout is not None else 0.05):
                raise subprocess.TimeoutExpired(self.cmd, timeout or 0.0)
            return "", ""

    monkeypatch.setattr("ragtime.tools.mysql.subprocess.Popen", FakePopen)
    if cancel:
        task = asyncio.create_task(test_mysql_connection(container="mysql-prod", timeout=10))
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    else:
        success, message, details = await asyncio.wait_for(
            test_mysql_connection(container="mysql-prod", timeout=cast(int, 0.08)),
            1,
        )
        assert not success
        assert "timed out" in message.lower()
        assert details is None
    assert killed.is_set()
    assert len(launched) == 1


@pytest.mark.anyio
async def test_remote_mysql_docker_heartbeat_prefers_container_over_ssh_tunnel(monkeypatch) -> None:
    captured_commands: list[list[str]] = []

    async def fake_run_remote_docker_command(ssh_config, command, timeout=10.0, input_data=None):
        captured_commands.append(command)
        assert input_data is None
        assert timeout == 10.0
        command_text = " ".join(command)
        if command_text == "docker exec mysql-prod printenv MYSQL_USER":
            return SSHResult(stdout="mysql_user\n", stderr="", exit_code=0, success=True)
        if command_text == "docker exec mysql-prod printenv MYSQL_ROOT_PASSWORD":
            return SSHResult(stdout="root-secret\n", stderr="", exit_code=0, success=True)
        if command_text == "docker exec mysql-prod printenv MYSQL_PASSWORD":
            return SSHResult(stdout="user-secret\n", stderr="", exit_code=0, success=True)
        if command_text == "docker exec mysql-prod printenv MYSQL_DATABASE":
            return SSHResult(stdout="app_db\n", stderr="", exit_code=0, success=True)
        if command_text == "docker exec mysql-prod mysql -umysql_user -puser-secret -N -e SELECT 1 app_db":
            return SSHResult(stdout="1\n", stderr="", exit_code=0, success=True)
        raise AssertionError(f"Unexpected command: {command_text}")

    monkeypatch.setattr("ragtime.indexer.routes._run_remote_docker_command", fake_run_remote_docker_command)

    result = await _heartbeat_mysql(
        {
            "container": "mysql-prod",
            "docker_ssh_enabled": True,
            "docker_ssh_host": "example.com",
            "docker_ssh_user": "root",
            "docker_ssh_password": "secret",
            "ssh_tunnel_enabled": True,
        }
    )

    assert result.success is True
    assert result.message == "OK"
    assert captured_commands == [
        ["docker", "exec", "mysql-prod", "printenv", "MYSQL_USER"],
        ["docker", "exec", "mysql-prod", "printenv", "MYSQL_ROOT_PASSWORD"],
        ["docker", "exec", "mysql-prod", "printenv", "MYSQL_PASSWORD"],
        ["docker", "exec", "mysql-prod", "printenv", "MYSQL_DATABASE"],
        ["docker", "exec", "mysql-prod", "mysql", "-umysql_user", "-puser-secret", "-N", "-e", "SELECT 1", "app_db"],
    ]


@pytest.mark.anyio
async def test_remote_docker_discovery_falls_back_to_network_inspect(monkeypatch) -> None:
    async def fake_run_remote_docker_command(ssh_config, command, timeout=10.0, input_data=None):
        command_text = " ".join(command)
        if command_text == "docker version --format {{.Server.Version}}":
            return SSHResult(stdout="27.0.0", stderr="", exit_code=0, success=True)
        if command_text == "docker network ls --format {{json .}}":
            return SSHResult(
                stdout='{"Name":"doploy-dc56c846-network","Driver":"bridge","Scope":"local"}\n',
                stderr="",
                exit_code=0,
                success=True,
            )
        if command_text == "docker ps --format {{json .}}":
            return SSHResult(stdout="", stderr="", exit_code=0, success=True)
        if command_text == "docker network inspect doploy-dc56c846-network --format {{json .Containers}}":
            return SSHResult(
                stdout='{"abc":{"Name":"odoo-web"}}',
                stderr="",
                exit_code=0,
                success=True,
            )
        if command_text.startswith("docker inspect -f") and command[-1] == "odoo-web":
            return SSHResult(
                stdout="/odoo-web|odoo:17|running|doploy-dc56c846-network \n",
                stderr="",
                exit_code=0,
                success=True,
            )
        raise AssertionError(f"Unexpected command: {command_text}")

    monkeypatch.setattr("ragtime.indexer.routes._run_remote_docker_command", fake_run_remote_docker_command)

    result = await _discover_remote_docker_resources(
        DockerDiscoverRequest(
            docker_ssh_host="example.com",
            docker_ssh_user="ubuntu",
            docker_ssh_password="secret",
        )
    )

    assert result.success is True
    assert [container.name for container in result.containers] == ["odoo-web"]
    assert result.containers[0].has_odoo is True
    assert result.networks[0].containers == ["odoo-web"]


@pytest.mark.anyio
async def test_remote_odoo_docker_connection_does_not_initialize_shell(monkeypatch) -> None:
    captured_commands: list[list[str]] = []

    async def fake_run_remote_docker_command(ssh_config, command, timeout=10.0, input_data=None):
        captured_commands.append(command)
        assert input_data is None
        command_text = " ".join(command)
        if command_text == "docker inspect -f {{.State.Running}} doploy-dc56c846":
            return SSHResult(stdout="true\n", stderr="", exit_code=0, success=True)
        if command_text == "docker exec -i doploy-dc56c846 odoo --version":
            return SSHResult(stdout="Odoo Server 17.0\n", stderr="", exit_code=0, success=True)
        raise AssertionError(f"Unexpected command: {command_text}")

    monkeypatch.setattr("ragtime.indexer.routes._run_remote_docker_command", fake_run_remote_docker_command)

    result = await _test_odoo_docker_connection(
        {
            "container": "doploy-dc56c846",
            "database": "hammerton_production",
            "docker_ssh_enabled": True,
            "docker_ssh_host": "example.com",
            "docker_ssh_user": "root",
            "docker_ssh_password": "secret",
        }
    )

    assert result.success is True
    assert result.message.startswith("Odoo command accessible on remote Docker host")
    assert captured_commands == [
        ["docker", "inspect", "-f", "{{.State.Running}}", "doploy-dc56c846"],
        ["docker", "exec", "-i", "doploy-dc56c846", "odoo", "--version"],
    ]


@pytest.mark.anyio
async def test_remote_postgres_docker_connection_prefers_container_over_ssh_tunnel(monkeypatch) -> None:
    captured_commands: list[list[str]] = []

    async def fake_run_remote_docker_command(ssh_config, command, timeout=10.0, input_data=None):
        captured_commands.append(command)
        assert input_data is None
        assert timeout == 35.0
        return SSHResult(stdout=" ?column?\n----------\n        1\n(1 row)\n", stderr="", exit_code=0, success=True)

    monkeypatch.setattr("ragtime.indexer.routes._run_remote_docker_command", fake_run_remote_docker_command)

    result = await _test_postgres_connection(
        {
            "container": "doploy-dc56c846-db",
            "docker_ssh_enabled": True,
            "docker_ssh_host": "example.com",
            "docker_ssh_user": "root",
            "docker_ssh_password": "secret",
            "ssh_tunnel_enabled": True,
            "ssh_tunnel_host": "example.com",
        }
    )

    assert result.success is True
    assert result.message == "PostgreSQL connection successful (remote Docker)"
    assert result.details and result.details["mode"] == "docker_ssh"
    assert captured_commands == [
        [
            "docker",
            "exec",
            "-i",
            "doploy-dc56c846-db",
            "bash",
            "-c",
            'PGPASSWORD="${POSTGRES_PASSWORD}" psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" -c "SELECT 1;"',
        ]
    ]


def test_filter_odoo_output_prefers_marker_delimited_payload() -> None:
    output = (
        "2026-06-08 21:23:43,176 INFO hammerton_production odoo.modules.loading: Modules loaded.\n"
        f"{ODOO_OUTPUT_BEGIN_MARKER}\n"
        "real user output\n"
        f"{ODOO_OUTPUT_END_MARKER}\n"
        "2026-06-08 21:23:43,195 INFO hammerton_production odoo.modules.registry: Registry loaded in 4.225s\n"
    )

    assert filter_odoo_output(output) == "real user output"
