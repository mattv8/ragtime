import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Any
from unittest import mock

import anyio

from ragtime.core import ssh
from ragtime.core.ssh import WorkerAbortController, run_abortable_worker
from ragtime.core.tool_timeouts import http_tool_call
from ragtime.rag.components import RAGComponents


class PosixDisconnectTests(unittest.TestCase):
    def test_supervisor_escalates_when_only_grandchild_ignores_term(self) -> None:
        for disconnect in (True, False):
            with self.subTest(disconnect=disconnect), tempfile.TemporaryDirectory() as path:
                marker = os.path.join(path, "survived")
                command = f"""sh -c 'trap "" TERM; echo ready; sleep 2; touch "{marker}"' & wait"""
                with subprocess.Popen(
                    ["/bin/sh", "-c", ssh._wrap_posix_disconnect_supervisor(command, 0 if disconnect else 0.4)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                ) as process:
                    assert process.stdout and process.stdin
                    self.assertEqual(process.stdout.readline(), b"ready\n")
                    if disconnect:
                        process.stdin.close()
                        process.stdin = None
                    process.wait(timeout=4)
                    process.communicate(timeout=4)
                self.assertFalse(os.path.exists(marker))

    @unittest.skipUnless(shutil.which("timeout"), "requires GNU timeout")
    def test_disconnect_stops_child_on_hosts_without_python(self) -> None:
        with tempfile.TemporaryDirectory() as path:
            for binary in ("timeout", "sh", "sleep"):
                executable = shutil.which(binary)
                assert executable is not None
                os.symlink(executable, os.path.join(path, binary))
            command = "trap '' TERM; printf 'ready\\n'; sleep 10"
            with subprocess.Popen(
                ["/bin/sh", "-c", ssh._wrap_posix_disconnect_supervisor(command)],
                env={"PATH": path, "SHELL": "/bin/sh"},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ) as process:
                assert process.stdout and process.stdin
                try:
                    self.assertEqual(process.stdout.readline(), b"ready\n")
                    process.stdin.close()
                    process.stdin = None
                    process.communicate(timeout=3)
                finally:
                    if process.poll() is None:
                        process.kill()

    def test_ssh_keeps_liveness_stdin_open_only_without_input(self) -> None:
        config = ssh.SSHConfig(host="example.invalid", user="alice", password="test", timeout=0)
        for input_data in (None, "payload"):
            with self.subTest(input_data=input_data):
                client = mock.MagicMock()
                stdin = mock.MagicMock()
                channel = mock.MagicMock()
                channel.exit_status_ready.return_value = True
                channel.recv_ready.return_value = False
                channel.recv_stderr_ready.return_value = False
                channel.recv_exit_status.return_value = 0
                stream = mock.MagicMock(channel=channel)
                client.exec_command.return_value = (stdin, stream, stream)
                with mock.patch("ragtime.core.ssh._create_ssh_client", return_value=client):
                    result = ssh.execute_ssh_command(config, "cat", input_data=input_data, supervise_disconnect=True)
                self.assertTrue(result.success)
                if input_data is None:
                    stdin.channel.shutdown_write.assert_not_called()
                    self.assertIn("python3 -c", client.exec_command.call_args.args[0])
                else:
                    stdin.write.assert_called_once_with(input_data)
                    stdin.channel.shutdown_write.assert_called_once()
                    self.assertEqual(client.exec_command.call_args.args[0], "cat")

    def test_supervisor_preserves_eof_output_and_exit_status(self) -> None:
        command = "cat >/dev/null; printf 'out\\n'; printf 'err\\n' >&2; exit 7"
        process = subprocess.Popen(
            ["/bin/sh", "-c", ssh._wrap_posix_disconnect_supervisor(command)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.assertEqual(process.wait(timeout=3), 7)
            assert process.stdout is not None
            assert process.stderr is not None
            self.assertEqual(process.stdout.read(), b"out\n")
            self.assertEqual(process.stderr.read(), b"err\n")
        finally:
            process.communicate()

    def test_timeout_stops_process_group(self) -> None:
        process = subprocess.Popen(
            ["/bin/sh", "-c", ssh._wrap_posix_disconnect_supervisor("sleep 30", 0.2)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.assertIn(process.wait(timeout=3), (124, 137, -signal.SIGKILL))
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate()

    def test_disconnect_stops_command_process_group(self) -> None:
        unrelated = subprocess.Popen(["sleep", "30"], start_new_session=True)
        process = subprocess.Popen(
            ["/bin/sh", "-c", ssh._wrap_posix_disconnect_supervisor("trap '' TERM; printf 'ready\\n'; sleep 30")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            assert process.stdout is not None
            assert process.stdin is not None
            self.assertEqual(process.stdout.readline(), b"ready\n")
            process.stdin.close()
            process.stdin = None
            process.communicate(timeout=3)
            self.assertIsNone(unrelated.poll())
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
            unrelated.terminate()
            unrelated.wait()


class WorkerCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_sql_cancellation_stops_local_subprocess(self) -> None:
        for kind in ("postgres", "mysql"):
            with self.subTest(kind=kind):
                config = {"connection_config": {"container": "db", "database": "example"}, "timeout_max_seconds": 0}
                factory = getattr(RAGComponents(), f"_create_{kind}_tool")
                tool = await factory(config, "test", "id")
                create = asyncio.create_subprocess_exec
                started = asyncio.Event()
                children: list[asyncio.subprocess.Process] = []

                async def spawn(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
                    if "printenv" in args:
                        return await create(sys.executable, "-c", "print('example')", **kwargs)
                    child = await create(sys.executable, "-c", "import time; time.sleep(20)", **kwargs)
                    children.append(child)
                    started.set()
                    return child

                token = http_tool_call.set(True)
                try:
                    with mock.patch("ragtime.rag.components.asyncio.create_subprocess_exec", side_effect=spawn):
                        task = asyncio.create_task(tool.coroutine(query="SELECT 1 LIMIT 1"))
                        await asyncio.wait_for(started.wait(), 3)
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                        self.assertIsNotNone(children[0].returncode)
                finally:
                    http_tool_call.reset(token)
                    for child in children:
                        if child.returncode is None:
                            child.kill()
                            await child.wait()

    async def test_http_remote_docker_zero_and_disconnect_reach_ssh_worker(self) -> None:
        for kind in ("postgres", "mysql", "odoo"):
            with self.subTest(kind=kind):
                config = {
                    "connection_config": {"container": "db", "database": "example", "docker_ssh_host": "host", "docker_ssh_user": "user"},
                    "timeout_max_seconds": 0,
                }
                factory = getattr(RAGComponents(), f"_create_{kind}_tool")
                tool = await factory(config, "test", "id")
                started = threading.Event()
                finished = threading.Event()
                observed = []

                def run(config: ssh.SSHConfig, cmd: list[str], **kwargs: Any) -> ssh.SSHResult:
                    if "printenv" in cmd:
                        return ssh.SSHResult("example", "", 0, True)
                    observed.append(config.timeout)
                    started.set()
                    if kwargs.get("cancel_event") and kwargs["cancel_event"].wait(3):
                        finished.set()
                    return ssh.SSHResult("", "", 0, True)

                token = http_tool_call.set(True)
                try:
                    with mock.patch("ragtime.rag.components.execute_docker_command_on_remote_host", side_effect=run):
                        args = {"code": "env['res.partner'].search_read([], ['name'])"} if kind == "odoo" else {"query": "SELECT 1 LIMIT 1"}
                        task = asyncio.create_task(tool.coroutine(**args))
                        self.assertTrue(await asyncio.to_thread(started.wait, 3))
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                        self.assertEqual(observed, [0])
                        self.assertTrue(finished.is_set())
                finally:
                    http_tool_call.reset(token)

    async def test_http_ssh_cancel_waits_for_blocking_worker(self) -> None:
        started = threading.Event()
        finished = threading.Event()
        release = threading.Event()
        client = mock.Mock()

        def execute(_config: object, _command: str, **kwargs: object) -> ssh.SSHResult:
            self.assertTrue(kwargs.get("supervise_disconnect"))
            kwargs["on_client_created"](client)  # type: ignore[operator]
            started.set()
            cancel = kwargs.get("cancel_event", release)
            assert isinstance(cancel, threading.Event)
            cancel.wait(3)
            finished.set()
            return ssh.SSHResult("", "", 0, True)

        config = {"connection_config": {"host": "example.invalid", "user": "alice"}, "timeout_max_seconds": 0}
        tool = await RAGComponents()._create_ssh_tool(config, "test", "tool")
        assert tool.coroutine is not None
        token = http_tool_call.set(True)
        try:
            with mock.patch("ragtime.rag.components.execute_ssh_command", side_effect=execute):
                task = asyncio.ensure_future(tool.coroutine(command="echo ready", timeout=0))
                self.assertTrue(await anyio.to_thread.run_sync(started.wait, 3))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(finished.is_set())
                client.close.assert_called_once()
        finally:
            release.set()
            http_tool_call.reset(token)

    async def test_http_odoo_ssh_cancel_drains_worker(self) -> None:
        started = threading.Event()
        finished = threading.Event()

        def execute(_config: object, _command: str, **kwargs: object) -> ssh.SSHResult:
            started.set()
            cancel = kwargs["cancel_event"]
            assert isinstance(cancel, threading.Event)
            cancel.wait(3)
            finished.set()
            return ssh.SSHResult("", "", 0, True)

        config = {"connection_config": {"mode": "ssh", "ssh_host": "example.invalid"}, "timeout_max_seconds": 0}
        tool = await RAGComponents()._create_odoo_tool(config, "test", "tool")
        assert tool.coroutine is not None
        token = http_tool_call.set(True)
        try:
            with mock.patch("ragtime.rag.components.execute_ssh_command", side_effect=execute):
                task = asyncio.ensure_future(tool.coroutine(code="env['res.partner'].search_read([], ['name'])", timeout=0))
                self.assertTrue(await anyio.to_thread.run_sync(started.wait, 3))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(finished.is_set())
        finally:
            http_tool_call.reset(token)

    async def test_http_odoo_local_process_is_killed_and_drained(self) -> None:
        process_started = asyncio.Event()
        processes: list[asyncio.subprocess.Process] = []
        create_process = asyncio.create_subprocess_exec

        async def spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            process = await create_process(*args, **kwargs)
            processes.append(process)
            process_started.set()
            return process

        config = {"connection_config": {"mode": "docker", "container": "test"}, "timeout_max_seconds": 0}
        tool = await RAGComponents()._create_odoo_tool(config, "test", "tool")
        assert tool.coroutine is not None
        token = http_tool_call.set(True)
        try:
            with (
                mock.patch("ragtime.rag.components.build_docker_shell_command", return_value=[sys.executable, "-c", "import time; time.sleep(30)"]),
                mock.patch("ragtime.rag.components.asyncio.create_subprocess_exec", side_effect=spawn),
            ):
                task = asyncio.ensure_future(tool.coroutine(code="env['res.partner'].search_read([], ['name'])", timeout=0))
                await asyncio.wait_for(process_started.wait(), timeout=3)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertIsNotNone(processes[0].returncode)
        finally:
            http_tool_call.reset(token)
            for process in processes:
                if process.returncode is None:
                    process.kill()
                    await process.wait()

    async def test_anyio_cancellation_drains_worker(self) -> None:
        controller = WorkerAbortController()
        started = threading.Event()
        finished = threading.Event()

        def worker() -> None:
            started.set()
            controller.cancel_event.wait()
            finished.set()

        async def run_worker() -> None:
            await run_abortable_worker(worker, controller)

        async with anyio.create_task_group() as group:
            group.start_soon(run_worker)
            await anyio.to_thread.run_sync(started.wait)
            group.cancel_scope.cancel()

        self.assertTrue(finished.is_set())
