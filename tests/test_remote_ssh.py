import asyncio
import errno
import io
import os
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

import paramiko
import pytest

import ragtime.core.ssh as ssh_mod
from ragtime.core.docker_ssh import execute_docker_command_on_remote_host
from ragtime.core.ssh import (
    _DNS_RESOLVER_MAX_WORKERS,
    SSHConfig,
    SSHResult,
    SSHTunnel,
    SSHTunnelConfig,
    WorkerAbortController,
    _clear_private_key_cache,
    _create_ssh_client,
    _load_private_key,
    _resolve_host_addresses_cancellable,
    execute_ssh_command,
    run_abortable_worker,
)
from ragtime.core.ssh import test_ssh_connection as check_ssh_connection


def test_dns_timeouts_coalesce_active_lookup():
    release = threading.Event()
    finished = threading.Event()

    def resolve(*args):
        try:
            release.wait()
            return []
        finally:
            finished.set()

    with patch("ragtime.core.ssh.socket.getaddrinfo", side_effect=resolve) as lookup:
        try:
            for _ in range(5):
                with pytest.raises(TimeoutError):
                    _resolve_host_addresses_cancellable("stalled.example.test", 5432, deadline=time.monotonic() + 0.05, cancel_event=None)
            assert lookup.call_count == 1
        finally:
            release.set()
            assert finished.wait(2)
            with ssh_mod._dns_resolver_cond:
                assert ssh_mod._dns_resolver_cond.wait_for(
                    lambda: ssh_mod._dns_resolver_active == 0 and not ssh_mod._dns_resolver_in_flight,
                    timeout=2,
                )


def test_dns_resolver_bounds_admission_uses_daemon_threads_and_drops_timed_out_lookups():
    release = threading.Event()
    lock = threading.Lock()
    active = 0
    max_active = 0
    total_calls = 0
    daemon_flags: list[bool] = []
    all_saturated = threading.Event()
    finished = threading.Condition(lock)

    def resolve(*args):
        nonlocal active, max_active, total_calls
        with lock:
            active += 1
            total_calls += 1
            max_active = max(max_active, active)
            daemon_flags.append(threading.current_thread().daemon)
            if active == _DNS_RESOLVER_MAX_WORKERS:
                all_saturated.set()
        try:
            release.wait()
            return []
        finally:
            with finished:
                active -= 1
                finished.notify_all()

    def run_blocked(index: int) -> None:
        with pytest.raises(TimeoutError):
            _resolve_host_addresses_cancellable(f"blocked-{index}.test", 5432, deadline=time.monotonic() + 5.0, cancel_event=cancel_event)

    cancel_event = threading.Event()
    threads: list[threading.Thread] = []
    with patch("ragtime.core.ssh.socket.getaddrinfo", side_effect=resolve):
        try:
            for i in range(_DNS_RESOLVER_MAX_WORKERS):
                thread = threading.Thread(target=run_blocked, args=(i,))
                thread.start()
                threads.append(thread)
            assert all_saturated.wait(2)
            for i in range(20):
                with pytest.raises(TimeoutError):
                    _resolve_host_addresses_cancellable(f"queued-{i}.test", 5432, deadline=time.monotonic() + 0.03, cancel_event=None)
            assert max_active == _DNS_RESOLVER_MAX_WORKERS
            assert total_calls == _DNS_RESOLVER_MAX_WORKERS
            with ssh_mod._dns_resolver_cond:
                assert ssh_mod._dns_resolver_active == _DNS_RESOLVER_MAX_WORKERS
                assert len(ssh_mod._dns_resolver_in_flight) == _DNS_RESOLVER_MAX_WORKERS
            cancel_event.set()
            for thread in threads:
                thread.join(timeout=2)
                assert not thread.is_alive()
        finally:
            release.set()
            for thread in threads:
                thread.join(timeout=2)
            with finished:
                assert finished.wait_for(lambda: active == 0, timeout=2)
            with ssh_mod._dns_resolver_cond:
                assert ssh_mod._dns_resolver_cond.wait_for(
                    lambda: ssh_mod._dns_resolver_active == 0 and not ssh_mod._dns_resolver_in_flight,
                    timeout=2,
                )
            assert all(daemon_flags)
            assert total_calls == _DNS_RESOLVER_MAX_WORKERS


def test_abortable_worker_drains_after_repeated_cancellation():
    asyncio.run(_assert_abortable_worker_drains_after_repeated_cancellation())


async def _assert_abortable_worker_drains_after_repeated_cancellation():
    controller = WorkerAbortController()
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    controller.register(closed.set)

    def worker():
        started.set()
        release.wait()

    task = asyncio.create_task(run_abortable_worker(worker, controller))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert closed.is_set()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_command_cancelled_before_client_creation():
    event = threading.Event()
    event.set()
    config = SSHConfig(host="example.com", user="user", password="secret")
    with patch("ragtime.core.ssh._create_ssh_client") as create:
        result = execute_ssh_command(config, "true", cancel_event=event)
    assert not result.success
    assert "cancelled" in result.stderr
    create.assert_not_called()


def test_command_forwards_cancellation_and_hook_during_connect():
    event = threading.Event()
    hook = Mock()
    config = SSHConfig(host="example.com", user="user", password="secret")
    client = Mock()

    def create_client(*args, **kwargs):
        event.set()
        return client

    with patch("ragtime.core.ssh._create_ssh_client", side_effect=create_client) as create:
        result = execute_ssh_command(config, "true", cancel_event=event, on_client_created=hook)
    create.assert_called_once_with(config, cancel_event=event, on_client_created=hook)
    assert not result.success
    assert "cancelled" in result.stderr
    client.close.assert_called_once()
    client.exec_command.assert_not_called()


def test_command_cancelled_while_reading_output():
    event = threading.Event()
    config = SSHConfig(host="example.com", user="user", password="secret")
    client = Mock()
    channel = Mock()
    stdin = Mock()
    stdout = Mock()
    stdout.channel = channel
    client.exec_command.return_value = (stdin, stdout, Mock())

    def cancel_during_read():
        event.set()
        return False

    channel.exit_status_ready.side_effect = cancel_during_read
    channel.recv_ready.return_value = False
    channel.recv_stderr_ready.return_value = False
    with patch("ragtime.core.ssh._create_ssh_client", return_value=client), patch("ragtime.core.ssh.time.sleep"):
        result = execute_ssh_command(config, "true", cancel_event=event)
    assert not result.success
    assert "cancelled" in result.stderr
    channel.close.assert_called_once()


@pytest.mark.parametrize("forward", [True, False])
def test_remote_docker_forwards_optional_cancellation(forward):
    event = threading.Event()
    hook = Mock()
    config = SSHConfig(host="example.com", user="user", password="secret")
    kwargs = {"cancel_event": event, "on_client_created": hook} if forward else {}
    with patch("ragtime.core.docker_ssh.execute_ssh_command", return_value=SSHResult(stdout="", stderr="", exit_code=0, success=True)) as execute:
        execute_docker_command_on_remote_host(config, ["docker", "ps"], **kwargs)
    assert execute.call_args.kwargs == kwargs


@pytest.mark.parametrize("forward", [True, False])
def test_connection_check_forwards_optional_cancellation(forward):
    event = threading.Event()
    hook = Mock()
    config = SSHConfig(host="example.com", user="user", password="secret")
    kwargs = {"cancel_event": event, "on_client_created": hook} if forward else {}
    with patch("ragtime.core.ssh.execute_ssh_command") as execute:
        check_ssh_connection(config, **kwargs)
    execute.assert_called_once_with(config, "echo 'SSH connection successful'", **kwargs)


@pytest.fixture
def clean_private_key_cache():
    _clear_private_key_cache()
    try:
        yield
    finally:
        _clear_private_key_cache()


def _private_key_content(password: str | None = None) -> str:
    buffer = io.StringIO()
    paramiko.RSAKey.generate(1024).write_private_key(buffer, password=password)
    return buffer.getvalue()


def test_private_key_content_cache_hit(clean_private_key_cache):
    content = _private_key_content()
    with patch.object(paramiko.RSAKey, "from_private_key", wraps=paramiko.RSAKey.from_private_key) as parse:
        first = _load_private_key(key_content=content)
        assert _load_private_key(key_content=content) is first
        assert parse.call_count == 1


def test_private_key_wrong_passphrase_does_not_poison_cache(clean_private_key_cache):
    content = _private_key_content("correct")
    with pytest.raises(ValueError, match="Failed to load private key"):
        _load_private_key(key_content=content, passphrase="wrong")
    first = _load_private_key(key_content=content, passphrase="correct")
    assert _load_private_key(key_content=content, passphrase="correct") is first


def test_private_key_file_cache_invalidates_on_change(clean_private_key_cache, tmp_path: Path):
    key_path = tmp_path / "id_rsa"
    key_path.write_text(_private_key_content())
    with patch.object(paramiko.RSAKey, "from_private_key", wraps=paramiko.RSAKey.from_private_key) as parse:
        first = _load_private_key(key_path=str(key_path))
        assert _load_private_key(key_path=str(key_path)) is first
        assert parse.call_count == 1
        previous_mtime = key_path.stat().st_mtime_ns
        key_path.write_text(_private_key_content())
        os.utime(key_path, ns=(previous_mtime + 1_000_000_000, previous_mtime + 1_000_000_000))
        second = _load_private_key(key_path=str(key_path))
        assert second is not first
        assert second.get_base64() != first.get_base64()
        assert parse.call_count == 2


def test_private_key_file_cache_invalidates_same_size_and_mtime(clean_private_key_cache, tmp_path: Path):
    key_a = _private_key_content()
    key_b = _private_key_content()
    while len(key_b) != len(key_a) or key_b == key_a:
        key_b = _private_key_content()
    key_path = tmp_path / "id_rsa"
    key_path.write_text(key_a)
    original_stat = key_path.stat()

    with patch.object(paramiko.RSAKey, "from_private_key", wraps=paramiko.RSAKey.from_private_key) as parse:
        first = _load_private_key(key_path=str(key_path))
        assert _load_private_key(key_path=str(key_path)) is first
        assert parse.call_count == 1
        key_path.write_text(key_b)
        os.utime(key_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        assert key_path.stat().st_size == original_stat.st_size
        assert key_path.stat().st_mtime_ns == original_stat.st_mtime_ns
        second = _load_private_key(key_path=str(key_path))
        assert second is not first
        assert second.get_base64() != first.get_base64()
        assert parse.call_count == 2


def test_tunnel_start_closes_client_and_socket_on_bind_failure():
    tunnel = SSHTunnel(SSHTunnelConfig(ssh_host="host", ssh_user="user", ssh_password="secret"))
    with patch("ragtime.core.ssh._create_ssh_client") as create_client, patch("ragtime.core.ssh.socket.socket") as socket:
        client = create_client.return_value
        server_socket = socket.return_value
        server_socket.bind.side_effect = OSError("bind failed")
        with pytest.raises(OSError, match="bind failed"):
            tunnel.start()
        client.close.assert_called_once()
        server_socket.close.assert_called_once()
        assert tunnel._server_socket is None


def test_tunnel_config_propagates_total_timeout():
    config = SSHTunnelConfig(ssh_host="host", ssh_user="user", total_timeout=4.5)
    assert config.to_ssh_config().total_timeout == 4.5


def test_tunnel_start_cancelled_before_client_creation():
    tunnel = SSHTunnel(SSHTunnelConfig(ssh_host="host", ssh_user="user", ssh_password="secret"))
    cancel_event = threading.Event()
    cancel_event.set()
    with patch("ragtime.core.ssh._create_ssh_client") as create_client:
        with pytest.raises(TimeoutError, match="SSH tunnel startup cancelled"):
            tunnel.start(cancel_event=cancel_event)
        create_client.assert_not_called()


def test_tunnel_start_cancelled_during_client_creation():
    tunnel = SSHTunnel(SSHTunnelConfig(ssh_host="host", ssh_user="user", ssh_password="secret"))
    cancel_event = threading.Event()
    client = Mock(spec=paramiko.SSHClient)
    on_client_created = Mock()

    def create_client(_config, *, on_client_created, cancel_event):
        on_client_created(client)
        assert tunnel._client is client
        assert callback.call_args.args == (client,)
        cancel_event.set()
        return client

    callback = on_client_created
    with patch("ragtime.core.ssh._create_ssh_client", side_effect=create_client):
        with pytest.raises(TimeoutError, match="SSH tunnel startup cancelled"):
            tunnel.start(cancel_event=cancel_event, on_client_created=on_client_created)
    client.close.assert_called_once()
    assert tunnel._client is None


@pytest.mark.parametrize("cancel", [True, False])
def test_dns_resolution_aborts_before_ssh_connect(cancel):
    release = threading.Event()
    cancel_event = threading.Event() if cancel else None
    timer = threading.Timer(0.05, cancel_event.set) if cancel_event is not None else None
    config = SSHConfig(host="blocked.example", user="user", password="secret", total_timeout=None if cancel else 0.15)

    def blocking_resolve(*_args):
        release.wait()
        return []

    try:
        with patch("ragtime.core.ssh.socket.getaddrinfo", side_effect=blocking_resolve), patch("ragtime.core.ssh.paramiko.SSHClient") as client:
            if timer is not None:
                timer.start()
            started = time.monotonic()
            with pytest.raises(TimeoutError if cancel else socket.timeout):
                _create_ssh_client(config, cancel_event=cancel_event)
            assert time.monotonic() - started < 0.6
            client.return_value.connect.assert_not_called()
    finally:
        release.set()
        if timer is not None:
            timer.cancel()


@pytest.mark.parametrize("cancel", [True, False])
def test_tcp_connection_aborts_before_ssh_connect(cancel):
    left, right = socket.socketpair()
    left.setblocking(False)
    try:
        while True:
            left.send(b"x" * 65536)
    except BlockingIOError:
        pass
    fake = Mock()
    fake.fileno.return_value = left.fileno()
    fake.connect_ex.return_value = errno.EINPROGRESS
    cancel_event = threading.Event() if cancel else None
    timer = threading.Timer(0.05, cancel_event.set) if cancel_event is not None else None
    config = SSHConfig(host="blocked.example", user="user", password="secret", total_timeout=None if cancel else 0.15)
    addresses = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 22))]
    try:
        with (
            patch("ragtime.core.ssh.socket.getaddrinfo", return_value=addresses),
            patch("ragtime.core.ssh.socket.socket", return_value=fake),
            patch("ragtime.core.ssh.paramiko.SSHClient") as client,
        ):
            if timer is not None:
                timer.start()
            started = time.monotonic()
            with pytest.raises(TimeoutError if cancel else socket.timeout):
                _create_ssh_client(config, cancel_event=cancel_event)
            assert time.monotonic() - started < 0.6
            fake.close.assert_called()
            client.return_value.connect.assert_not_called()
    finally:
        if timer is not None:
            timer.cancel()
        left.close()
        right.close()


def test_private_key_cache_evicts_least_recently_used(clean_private_key_cache):
    contents = [_private_key_content() for _ in range(3)]
    with patch("ragtime.core.ssh._PRIVATE_KEY_CACHE_MAX_ENTRIES", 2):
        first = _load_private_key(key_content=contents[0])
        second = _load_private_key(key_content=contents[1])
        assert _load_private_key(key_content=contents[0]) is first
        _load_private_key(key_content=contents[2])
        assert _load_private_key(key_content=contents[0]) is first
        assert _load_private_key(key_content=contents[1]) is not second


def test_pinned_host_key_mismatch_rejects_before_authentication():
    key = paramiko.RSAKey.generate(1024)
    enrolled = f"{key.get_name()} {key.get_base64()}"

    class Client:
        def __init__(self):
            self.policy: paramiko.MissingHostKeyPolicy | None = None
            self._host_keys = paramiko.HostKeys()

        def get_host_keys(self):
            return self._host_keys

        def set_missing_host_key_policy(self, policy):
            self.policy = policy

        def _log(self, *_args):
            pass

        def connect(self, **kwargs):
            assert "password" in kwargs
            assert self.policy is not None
            self.policy.missing_host_key(cast(paramiko.SSHClient, self), kwargs["hostname"], paramiko.RSAKey.generate(1024))

        def close(self):
            pass

    with patch("ragtime.core.ssh.paramiko.SSHClient", Client):
        try:
            _create_ssh_client(SSHConfig(host="host", user="user", password="secret", host_keys=[enrolled]))
        except paramiko.SSHException:
            pass
        else:
            raise AssertionError("host key mismatch was accepted")


def test_offline_relay_does_not_fall_back_to_stale_endpoint():
    relay_module = types.ModuleType("ragtime.remote_client.relay")
    setattr(relay_module, "relay_manager", types.SimpleNamespace(endpoint_for=lambda _pairing_id: None))
    package = types.ModuleType("ragtime.remote_client")
    with patch.dict(sys.modules, {"ragtime.remote_client": package, "ragtime.remote_client.relay": relay_module}):
        result = execute_ssh_command(
            SSHConfig(
                host="stale-host",
                user="user",
                password="secret",
                pairing_id="pairing",
                host_keys=["ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAAAgQDc"],
                transport="tunnel",
            ),
            "echo ok",
        )
    assert not result.success
    assert "offline" in result.stderr.lower()
