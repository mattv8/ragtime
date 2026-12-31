import asyncio
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import BinaryIO
from unittest.mock import Mock, call, patch

import uvicorn
from fastapi import FastAPI
from pytest import MonkeyPatch

from ragtime import desktop
from ragtime import desktop_storage as storage
from ragtime.core.profiles import LaunchContext
from ragtime.desktop_migrations import DesktopMigrationError

_NEEDS_ORDINARY_USER = unittest.skipIf(os.name == "posix" and os.geteuid() == 0, "Desktop storage refuses root")


class StartupTests(unittest.IsolatedAsyncioTestCase):
    def test_quit_budget_fits_sixty_seconds(self) -> None:
        supervisor = Path(__file__).resolve().parents[1] / "desktop/src-tauri/src/supervisor.rs"
        match = re.search(r"const STOP_TIMEOUT: Duration = Duration::from_secs\((\d+)\);", supervisor.read_text(encoding="utf-8"))
        assert match
        shell_allowance = int(match[1])
        phases = (storage.REQUEST_DRAIN, storage.WEB_TEARDOWN, storage._FAST_STOP, storage._IMMEDIATE_STOP, storage._REAP_TIMEOUT)
        self.assertEqual(phases, (5, 10, 35, 7, 2))
        self.assertLessEqual(sum(phases) + storage._EXIT_MARGIN, 60)
        self.assertEqual((storage._EXIT_MARGIN, storage._FAILURE_MARGIN), (1, 5))
        self.assertEqual(shell_allowance - 60, 5)

    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cluster = storage._Cluster(root, root, "x" * 32)
        self.marker = root / "postmaster.pid"
        self.child = Mock(pid=123, returncode=None)
        self.child.poll.side_effect = lambda: self.child.returncode
        self.child.send_signal.side_effect = lambda sig: setattr(self.child, "returncode", 0)
        self.child.kill.side_effect = lambda: setattr(self.child, "returncode", -9)
        self.enterContext(patch.object(storage, "_certificate"))
        self.spawn = self.enterContext(patch.object(subprocess, "Popen", return_value=self.child))
        self.enterContext(patch("psutil.Process")).return_value.children.return_value = []
        self.enterContext(patch("psutil.process_iter", return_value=[]))
        self.enterContext(patch.object(storage.sys, "platform", "darwin"))

    async def test_cancel_during_spawn_then_twice_during_stop_reaps_before_propagating(self) -> None:
        stopping = asyncio.Event()

        def spawn(*args: object, **kwargs: object) -> Mock:
            task = asyncio.current_task()
            assert task
            task.cancel("original")
            return self.child

        self.spawn.side_effect = spawn
        self.child.send_signal.side_effect = lambda sig: stopping.set()
        task = asyncio.create_task(self.cluster.start())
        try:
            await asyncio.wait_for(stopping.wait(), 1)
            for _ in range(2):
                task.cancel("cleanup")
                await asyncio.sleep(0)
                self.assertFalse(task.done())
        finally:
            self.child.returncode = 0
            with self.assertRaisesRegex(asyncio.CancelledError, "original"):
                await task
        self.child.send_signal.assert_called_once_with(signal.SIGINT)
        self.child.kill.assert_not_called()

    async def test_clean_checkpoint_can_finish_after_thirty_seconds(self) -> None:
        clock = Mock(monotonic=Mock(return_value=0))
        self.child.send_signal.side_effect = None

        async def advance(delay: float) -> None:
            clock.monotonic.return_value += 1
            if clock.monotonic.return_value == 32:
                self.child.returncode = 0

        with patch.object(storage, "time", clock), patch.object(asyncio, "sleep", advance):
            await self.cluster.stop(self.child)
        self.assertEqual(self.child.returncode, 0)
        self.child.send_signal.assert_called_once_with(signal.SIGINT)
        self.child.kill.assert_not_called()

    async def test_cancel_during_spawn_cannot_return_an_already_ready_child(self) -> None:
        def spawn(*args: object, **kwargs: object) -> Mock:
            task = asyncio.current_task()
            assert task
            task.cancel()
            self.marker.write_bytes(b"123\ncluster\n0\n5432\n\n\n\nready\n")
            return self.child

        self.spawn.side_effect = spawn
        with patch.object(storage, "_free_port", return_value=5432), self.assertRaises(asyncio.CancelledError):
            await asyncio.create_task(self.cluster.start())
        self.assertEqual(self.child.returncode, 0)
        self.child.kill.assert_not_called()

    async def test_stop_on_last_port_exit_is_not_a_start_failure(self) -> None:
        stop = asyncio.Event()
        self.child.returncode = 1

        def spawn(*args: object, **kwargs: object) -> Mock:
            if self.spawn.call_count == 3:
                stop.set()
            return self.child

        self.spawn.side_effect = spawn
        with self.assertRaises(storage.ParentStopped):
            await self.cluster.start(stop)
        self.assertEqual(self.spawn.call_count, 3)
        self.child.send_signal.assert_not_called()

    @_NEEDS_ORDINARY_USER
    async def test_late_copy_still_launches_and_stop_during_bootstrap_skips_following_phases(self) -> None:
        root = self.cluster.directory
        clock = Mock(monotonic=Mock(return_value=0))
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        def copy(*args: object) -> tuple[Path, str, str]:
            clock.monotonic.return_value = 56 * 60
            return root, "ordinary", "schema"

        self.marker.write_bytes(b"123\ncluster\n0\n5432\n\n\n\nready\n")
        with (
            patch.object(storage, "time", clock),
            patch.object(storage, "_boot_target", copy),
            patch.object(storage, "_free_port", return_value=5432),
            patch.object(storage._Cluster, "bootstrap", side_effect=lambda port: loop.call_soon_threadsafe(stop.set)) as bootstrap,
            patch.object(storage._Cluster, "migrate") as migrate,
            patch.object(storage._Cluster, "verify") as verify,
            patch.object(storage, "recover_transfer") as recover,
            self.assertRaises(storage.ParentStopped),
        ):
            async with storage.open_desktop_session(root, root, self.cluster.secret, stop=stop):
                self.fail("yielded after stop")
        self.spawn.assert_called_once()
        bootstrap.assert_called_once()
        migrate.assert_not_called()
        verify.assert_not_called()
        recover.assert_not_called()
        self.assertEqual(self.child.returncode, 0)

    @_NEEDS_ORDINARY_USER
    async def test_stop_during_copy_skips_transfer_and_launch(self) -> None:
        root = self.cluster.directory
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        def copy(*args: object) -> tuple[Path, str, str]:
            loop.call_soon_threadsafe(stop.set)
            return root, "upgrade", "schema"

        with (
            patch.object(storage, "_boot_target", copy),
            patch.object(storage, "pending_source", return_value=(root, False)),
            patch.object(storage, "carry_interrupted_transfer") as transfer,
            patch.object(storage, "finish_unactivated") as finish,
            self.assertRaises(storage.ParentStopped),
        ):
            async with storage.open_desktop_session(root, root, self.cluster.secret, stop=stop):
                self.fail("yielded after stop")
        transfer.assert_not_called()
        finish.assert_called_once()
        self.spawn.assert_not_called()

    async def test_recovery_can_take_longer_than_fifteen_seconds(self) -> None:
        elapsed = 0.0

        async def advance(delay: float) -> None:
            nonlocal elapsed
            elapsed += delay
            if elapsed > 20:
                self.marker.write_bytes(b"123\ncluster\n0\n5432\n\n\n\nready\n")

        clock = Mock(monotonic=lambda: elapsed)
        with patch.object(storage, "time", clock), patch.object(storage, "_free_port", return_value=5432), patch.object(asyncio, "sleep", advance):
            self.assertEqual(await self.cluster.start(), (self.child, 5432))

    async def test_early_exit_retries_ports_without_waiting(self) -> None:
        self.child.returncode = 1
        with patch.object(asyncio, "sleep") as sleep, self.assertRaisesRegex(DesktopMigrationError, "Could not start"):
            await self.cluster.start()
        sleep.assert_not_called()
        self.assertEqual(self.spawn.call_count, 3)

    async def test_deadline_stops_live_child_without_retry(self) -> None:
        with patch.object(storage, "_START_TIMEOUT", 0.01), self.assertRaisesRegex(DesktopMigrationError, "did not become ready"):
            await asyncio.wait_for(self.cluster.start(), 1)
        self.assertEqual(self.child.poll(), 0)
        self.assertEqual(self.spawn.call_count, 1)

    async def test_windows_requests_fast_shutdown_by_child_pid(self) -> None:
        self.marker.write_bytes(b"123\n")
        helper = Mock()

        def delivered() -> int:
            self.child.returncode = 0
            return 0

        helper.poll.side_effect = delivered
        self.spawn.return_value = helper
        with patch.object(storage.sys, "platform", "win32"):
            await self.cluster.stop(self.child)
        self.assertEqual(list(self.spawn.call_args.args[0][1:]), ["kill", "INT", "123"])
        self.child.kill.assert_not_called()
        self.assertEqual(self.child.poll(), 0)

    async def test_windows_does_not_trust_linked_marker(self) -> None:
        outside = self.marker.with_name("outside")
        outside.write_bytes(b"123\n")
        self.marker.hardlink_to(outside)
        with patch.object(storage.sys, "platform", "win32"), self.assertRaises(DesktopMigrationError):
            await self.cluster.stop(self.child)
        self.spawn.assert_not_called()
        self.child.kill.assert_called_once()
        self.assertEqual(self.child.poll(), -9)

    async def test_windows_escalates_to_quit_before_kill(self) -> None:
        self.marker.write_bytes(b"123\n")
        self.spawn.return_value = Mock(poll=Mock(return_value=0))
        with (
            patch.object(storage.sys, "platform", "win32"),
            patch.object(storage, "_FAST_STOP", 0),
            patch.object(storage, "_IMMEDIATE_STOP", 0),
            self.assertRaises(DesktopMigrationError),
        ):
            await self.cluster.stop(self.child)
        self.assertEqual([args.args[0][1:] for args in self.spawn.call_args_list], [["kill", "INT", "123"], ["kill", "QUIT", "123"]])
        self.child.kill.assert_called_once()

    async def test_windows_helper_timeout_waits_for_checkpoint_or_immediate_stop(self) -> None:
        self.marker.write_bytes(b"123\n")
        for phase in ("INT", "QUIT"):
            with self.subTest(phase=phase):
                self.child.returncode = None
                self.spawn.reset_mock()
                helper = Mock(returncode=None)
                helper.poll.side_effect = lambda: helper.returncode
                helper.kill.side_effect = lambda: setattr(helper, "returncode", -9)
                self.spawn.side_effect = [helper, Mock(poll=Mock(return_value=1))] if phase == "INT" else [Mock(poll=Mock(return_value=1)), helper]
                finished = asyncio.get_running_loop().call_later(0.1, setattr, self.child, "returncode", 0)
                try:
                    with (
                        patch.object(storage.sys, "platform", "win32"),
                        patch.object(storage, "_HELPER_TIMEOUT", 0.02),
                        patch.object(storage, "_POLL", 0.005),
                        patch.object(storage, "_FAST_STOP", 0.5),
                        patch.object(storage, "_IMMEDIATE_STOP", 0.5),
                    ):
                        if phase == "INT":
                            await self.cluster.stop(self.child)
                        else:
                            with self.assertRaises(DesktopMigrationError):
                                await self.cluster.stop(self.child)
                    self.assertEqual(self.spawn.call_args.args[0][2], phase)
                    helper.kill.assert_called_once()
                    self.child.kill.assert_not_called()
                finally:
                    finished.cancel()

    @unittest.skipUnless(os.name == "posix", "Requires POSIX SIGQUIT")
    async def test_unresponsive_child_is_killed_and_reaped(self) -> None:
        self.child.send_signal.side_effect = None
        with (
            patch.object(storage, "_FAST_STOP", 0),
            patch.object(storage, "_IMMEDIATE_STOP", 0),
            self.assertRaises(DesktopMigrationError),
        ):
            await self.cluster.stop(self.child)
        self.assertEqual(self.child.send_signal.call_args_list, [call(signal.SIGINT), call(signal.SIGQUIT)])
        self.child.kill.assert_called_once()
        self.assertEqual(self.child.poll(), -9)

    async def test_missing_or_foreign_marker_only_stops_our_child(self) -> None:
        for platform in ("win32", "darwin"):
            for marker in (None, "456\n"):
                with self.subTest(platform=platform, marker=marker), patch.object(storage.sys, "platform", platform):
                    self.child.reset_mock()
                    self.child.returncode = None
                    self.marker.unlink(missing_ok=True)
                    if marker:
                        self.marker.write_text(marker)
                    if platform == "darwin":
                        await self.cluster.stop(self.child)
                        self.child.send_signal.assert_called_once_with(signal.SIGINT)
                    else:
                        with self.assertRaises(DesktopMigrationError):
                            await self.cluster.stop(self.child)
                        self.child.kill.assert_called_once()
                    self.spawn.assert_not_called()
                    self.assertIsNotNone(self.child.poll())

    @_NEEDS_ORDINARY_USER
    async def test_parent_loss_while_waiting_reaps_child(self) -> None:
        root = self.cluster.directory
        context = LaunchContext(1, root, root, "", "", self.cluster.secret, root, root)
        read, write = os.pipe()
        with (
            os.fdopen(read, "rb") as reader,
            os.fdopen(write, "wb") as writer,
            patch.object(desktop, "_emit"),
            patch.object(storage, "_boot_target", return_value=(root, "ordinary", "schema")),
        ):

            def close_parent(*args: object, **kwargs: object) -> Mock:
                writer.close()
                return self.child

            self.spawn.side_effect = close_parent
            await asyncio.wait_for(desktop._run(context, reader), 2)
        self.assertEqual(self.child.poll(), 0)
        self.assertEqual(self.spawn.call_count, 1)

    async def test_stop_failure_does_not_replace_startup_error(self) -> None:
        with (
            patch.object(asyncio, "sleep", side_effect=ValueError("original")),
            patch.object(storage._Cluster, "stop", side_effect=OSError("cleanup")),
            self.assertRaisesRegex(ValueError, "original"),
        ):
            await self.cluster.start()


class StartupRecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.logs = self.base / "logs"
        self.record = self.logs / "last-service-failure.json"
        self.timer = self.enterContext(patch.object(desktop, "_arm_exit_timer"))

    @_NEEDS_ORDINARY_USER
    def test_missing_journal_reports_current_copy_unknown_and_full_record(self) -> None:
        root = self.base / "stable"
        (root / "generations").mkdir(parents=True)
        with patch.object(storage, "_migration_checksums", return_value={}), patch.object(storage._Cluster, "start") as start:
            code, emit = self.launch()
        start.assert_not_called()
        self.assertEqual(code, 1)
        emit.assert_called_with("error", code="current_copy_unknown")
        self.assertEqual(list(root.iterdir()), [root / "generations"])
        record = json.loads(self.record.read_bytes())
        self.assertEqual(record["phase"], "storage")
        self.assertEqual(
            record["error"],
            "Ragtime found your saved data but can't tell which copy is current. Nothing was deleted. "
            "Put the missing upgrade.json file back and select Try again, or restore a Ragtime backup into an empty profile.",
        )

    @_NEEDS_ORDINARY_USER
    def test_unconfirmed_session_stop_does_not_arm_or_abandon_upgrade(self) -> None:
        self._check_unconfirmed_stop(during_start=False)

    @_NEEDS_ORDINARY_USER
    def test_unconfirmed_stop_hidden_by_start_does_not_arm_or_abandon_upgrade(self) -> None:
        self._check_unconfirmed_stop(during_start=True)

    def _check_unconfirmed_stop(self, *, during_start: bool) -> None:
        root = self.base / "stable"
        with subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(30)"]) as child:

            def spawn(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
                if not during_start:
                    (root / "postmaster.pid").write_bytes(f"{child.pid}\ncluster\n0\n5432\n\n\n\nready\n".encode())
                return child

            try:
                with (
                    patch.object(storage, "_boot_target", return_value=(root, "upgrade", "schema")),
                    patch.object(storage, "pending_source", return_value=(root, False)),
                    patch.object(storage, "carry_interrupted_transfer"),
                    patch.object(storage, "_certificate"),
                    patch.object(storage, "_free_port", return_value=5432),
                    patch.object(storage, "_MIN_READY", 0.5),
                    patch.object(storage, "_START_TIMEOUT", 0.5),
                    patch.object(storage._Cluster, "bootstrap", side_effect=ValueError("before stop")),
                    patch.object(storage, "finish_unactivated") as finish,
                    patch.object(subprocess, "Popen", side_effect=spawn),
                    patch.object(child, "send_signal"),
                    patch.object(child, "kill") as kill,
                    patch.object(storage, "_FAST_STOP", 0.02),
                    patch.object(storage, "_IMMEDIATE_STOP", 0.02),
                    patch.object(storage, "_REAP_TIMEOUT", 0.02),
                    patch.object(storage.psutil, "process_iter", return_value=[]),
                ):
                    code, emit = self.launch()
                self.assertEqual(code, 1)
                emit.assert_called_with("error", code="storage")
                kill.assert_called_once()
                self.assertIsNone(child.poll())
                self.timer.assert_not_called()
                finish.assert_not_called()
            finally:
                child.kill()
                child.wait(timeout=5)

    @_NEEDS_ORDINARY_USER
    def test_failure_report_precedes_upgrade_reconciliation(self) -> None:
        events: list[str] = []
        root = self.base / "stable"

        def finish(*args: object) -> None:
            events.append("finish")
            if self.record.exists():
                events.append("record exists")

        def event(name: str, **kwargs: object) -> None:
            events.append(name)

        with (
            patch.object(self, "on_event", event),
            patch.object(storage, "_boot_target", return_value=(root, "upgrade", "schema")),
            patch.object(storage, "pending_source", return_value=(root, False)),
            patch.object(storage, "carry_interrupted_transfer", side_effect=ValueError("original")),
            patch.object(storage, "finish_unactivated", finish),
        ):
            code, emit = self.launch(self.base)
        self.assertEqual(code, 1)
        emit.assert_any_call("error", code="storage")
        self.assertEqual(events, ["progress", "error", "finish", "record exists"])

    def test_confirmed_unclean_stop_arms_before_reporting(self) -> None:
        events: list[str] = []
        self.timer.side_effect = lambda *args: events.append("armed")
        with (
            patch.object(storage, "_boot_target", return_value=(self.base, "ordinary", "schema")),
            patch.object(storage._Cluster, "start", return_value=(Mock(returncode=-9, poll=Mock(return_value=-9)), 5432)),
            patch.object(storage._Cluster, "bootstrap", side_effect=ValueError("failure")),
            patch.object(storage.psutil, "process_iter", return_value=[]),
            patch.object(desktop, "_record_failure", side_effect=lambda *args: events.append("record")),
        ):
            code, emit = self.launch()
        self.assertEqual(code, 1)
        emit.assert_called_with("error", code="storage")
        self.assertEqual(events, ["armed", "record"])

    @_NEEDS_ORDINARY_USER
    def test_mount_failure_before_eof_keeps_frame_without_record(self) -> None:
        from ragtime.desktop_generations import MountedDataError

        with patch.object(storage, "check_data_mount", side_effect=MountedDataError("mounted")):
            self._early_failure_before_eof()
        self.assertFalse(self.logs.exists())

    @_NEEDS_ORDINARY_USER
    def test_closing_failure_before_eof_keeps_frame_and_record(self) -> None:
        with patch.object(storage._Cluster, "wait_leftovers", side_effect=DesktopMigrationError(storage._CLOSING)):
            self._early_failure_before_eof()
        self.assertEqual(json.loads(self.record.read_bytes())["error"], storage._CLOSING)

    def _early_failure_before_eof(self) -> None:
        run = desktop._run
        watch = desktop._watch_parent
        observed = threading.Event()

        def watching(stream: BinaryIO, stop: Callable[[], None]) -> None:
            watch(stream, stop)
            observed.set()

        async def delayed(context: LaunchContext, control: BinaryIO, startup: desktop._Startup) -> None:
            try:
                await run(context, control, startup)
            except DesktopMigrationError:
                self.parent.close()
                self.assertTrue(observed.wait(2))
                raise

        with patch.object(desktop, "_watch_parent", watching), patch.object(desktop, "_run", delayed):
            code, emit = self.launch()
        self.assertTrue(observed.is_set())
        self.assertEqual(code, 1)
        emit.assert_called_with("error", code="storage")

    @_NEEDS_ORDINARY_USER
    def test_worker_failure_before_eof_wins_before_loop_delivery(self) -> None:
        self._worker_order(eof_first=False)

    @_NEEDS_ORDINARY_USER
    def test_eof_before_worker_failure_skips_record(self) -> None:
        self._worker_order(eof_first=True)

    def _worker_order(self, *, eof_first: bool) -> None:
        watch = desktop._watch_parent
        observed = threading.Event()
        to_thread = asyncio.to_thread

        def watching(stream: BinaryIO, stop: Callable[[], None]) -> None:
            watch(stream, stop)
            observed.set()

        def close_parent() -> None:
            self.parent.close()
            self.assertTrue(observed.wait(2))

        def fail(*args: object) -> None:
            if eof_first:
                close_parent()
            raise ValueError("worker failed")

        async def delay_delivery(func, *args, **kwargs):
            def work():
                try:
                    return func(*args, **kwargs)
                except ValueError:
                    if not eof_first:
                        close_parent()
                    raise

            return await to_thread(work)

        with (
            patch.object(desktop, "_watch_parent", watching),
            patch.object(storage, "_boot_target", fail),
            patch.object(asyncio, "to_thread", delay_delivery),
        ):
            code, emit = self.launch()
        self.assertTrue(observed.is_set())
        self.assertEqual(code, 1)
        if eof_first:
            emit.assert_called_once_with("progress", step="storage")
            self.assertFalse(self.record.exists())
        else:
            emit.assert_called_with("error", code="storage")
            self.assertEqual(json.loads(self.record.read_bytes())["error"], "ValueError")

    @_NEEDS_ORDINARY_USER
    def test_eof_observed_before_sync_failure_skips_record_before_loop_delivery(self) -> None:
        observed = threading.Event()
        watch = desktop._watch_parent

        def watched(stream: BinaryIO, stop: Callable[[], None]) -> None:
            def notify() -> None:
                stop()
                observed.set()

            watch(stream, notify)

        def fail(*args: object, **kwargs: object) -> None:
            self.parent.close()
            self.assertTrue(observed.wait(2))
            raise ValueError("after EOF")

        with (
            patch.object(desktop, "_watch_parent", watched),
            patch.object(storage, "_boot_target", return_value=(self.base, "ordinary", "schema")),
            patch.object(storage._Cluster, "start", return_value=(Mock(), 5432)),
            patch.object(storage._Cluster, "bootstrap"),
            patch.object(storage._Cluster, "migrate"),
            patch.object(storage._Cluster, "verify"),
            patch.object(storage, "recover_transfer"),
            patch.object(storage._Cluster, "stop"),
            patch.dict(sys.modules, {"ragtime.application": Mock(create_desktop_app=fail)}),
        ):
            code, emit = self.launch()
        self.assertEqual(code, 1)
        self.assertTrue(observed.is_set())
        self.assertNotIn(call("error", code="service"), emit.call_args_list)
        self.assertFalse(self.record.exists())

    def test_serving_task_failure_before_eof_keeps_record_and_frame(self) -> None:
        async def fail(*args: object, **kwargs: object) -> None:
            asyncio.get_running_loop().call_soon(self.parent.close)
            raise OSError("before EOF")

        app = FastAPI()
        with (
            patch.object(storage, "open_desktop_session") as opened,
            patch.dict(sys.modules, {"ragtime.application": Mock(create_desktop_app=Mock(return_value=app))}),
            patch.object(uvicorn.Server, "serve", fail),
        ):
            opened.return_value.__aenter__.return_value = Mock(mode="ordinary", profile_root=self.base, url="unused")
            code, emit = self.launch()
        self.assertEqual(code, 1)
        emit.assert_called_with("error", code="service")
        self.assertEqual(json.loads(self.record.read_bytes())["error"], "OSError")

    def test_only_the_parent_watcher_can_reach_the_control_pipe(self) -> None:
        code = """
import os
from unittest.mock import MagicMock, patch
from ragtime import desktop

async def run(context, control, startup):
    assert (os.read(0, 9), control.readline()) == (b"", b"shutdown\\n")

with patch.object(desktop, "read_launch_context", return_value=MagicMock()), patch.object(desktop, "_run", run):
    raise SystemExit(desktop.main())
"""
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, input=b"shutdown\n", capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def launch(self, payload: Path | None = None) -> tuple[int, Mock]:
        root = self.base / "stable"
        context = LaunchContext(1, root, payload or self.base, "", "", "x" * 32, root, root)
        read, write = os.pipe()
        with (
            os.fdopen(read, "rb") as reader,
            os.fdopen(write, "wb", buffering=0) as parent,
            patch.object(desktop.sys, "stdin", reader),
            patch.object(desktop, "read_launch_context", return_value=context),
            patch.object(desktop, "_emit") as emit,
            patch.object(desktop.os, "umask"),
            patch.object(desktop, "select_desktop_profile"),
            patch.object(desktop, "set_desktop_database_url"),
        ):
            self.parent = parent
            if payload:
                emit.side_effect = self.on_event
            return desktop.main(), emit

    def on_event(self, event: str, **kwargs: object) -> None:
        if event == "ready":
            self.quit_at = time.monotonic()
            self.parent.close()

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "POSIX mount check")
    @_NEEDS_ORDINARY_USER
    def test_mount_refusal_reports_storage_without_creating_profile_or_logs(self) -> None:
        profile = self.base / "stable"
        lstat = Path.lstat
        for boundary in (self.base, profile):
            if boundary == profile:
                profile.mkdir(exist_ok=True)
                (profile / "upgrade.json").write_bytes(b"broken")
            before = {path: (path.lstat().st_mode, path.read_bytes() if path.is_file() else None) for path in self.base.rglob("*")}

            def mounted(path: Path) -> os.stat_result:
                info = lstat(path)
                if path != boundary:
                    return info
                fields = list(info)
                fields[stat.ST_DEV] += 1
                return os.stat_result(fields)

            with self.subTest(boundary=boundary.name), patch.object(Path, "lstat", mounted), patch.object(storage, "_boot_target") as boot:
                boot.side_effect = AssertionError("read a mounted profile")
                code, emit = self.launch()
                self.assertEqual(code, 1)
                emit.assert_called_with("error", code="storage")
                boot.assert_not_called()
            after = {path: (path.lstat().st_mode, path.read_bytes() if path.is_file() else None) for path in self.base.rglob("*")}
            self.assertEqual(before, after)
            self.assertFalse(self.logs.exists())

    @_NEEDS_ORDINARY_USER
    def test_parent_eof_while_waiting_before_boot_has_no_error_frame_or_record(self) -> None:
        cluster = self.base / "stable/postgres"
        cluster.mkdir(parents=True)
        binary = Path(storage._Cluster(cluster, self.base, "").binary("postgres"))
        binary.parent.mkdir(parents=True)
        binary.touch()
        backend = Mock(info={"name": binary.name})
        backend.username.return_value = storage.psutil.Process().username()
        backend.exe.return_value = str(binary)
        backend.cwd.return_value = str(cluster)

        def still_live() -> bool:
            self.parent.close()
            return True

        backend.is_running.side_effect = still_live
        with (
            patch.object(storage.psutil, "process_iter", return_value=[backend]),
            patch.object(storage, "_LEFTOVER_TIMEOUT", 1),
            patch.object(storage, "_boot_target", side_effect=AssertionError("booted before the wait")) as boot,
        ):
            code, emit = self.launch()
        self.assertEqual(code, 0)
        backend.is_running.assert_called()
        boot.assert_not_called()
        emit.assert_called_once_with("progress", step="storage")
        self.assertFalse(self.record.exists())

    @unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires disposable PostgreSQL")
    def test_hung_lifespan_does_not_delay_clean_database_stop_or_process_exit(self) -> None:
        self.teardown_started = False
        self.db_start = self.db_end = 0.0
        self.db_exit: int | None = None
        self.teardown_cancelled = False

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            yield
            self.teardown_started = True
            try:
                await asyncio.sleep(2)
            except asyncio.CancelledError:
                self.teardown_cancelled = True

        config = uvicorn.Config
        app = FastAPI(lifespan=lifespan)
        app.state.pending_activation = False
        module = Mock(create_desktop_app=Mock(return_value=app))
        stop = storage._Cluster.stop

        async def measured_stop(cluster: storage._Cluster, child: subprocess.Popen[bytes]) -> None:
            self.db_start = time.monotonic() - self.quit_at
            await stop(cluster, child)
            self.db_end = time.monotonic() - self.quit_at
            self.db_exit = child.returncode

        with (
            MonkeyPatch.context() as modules,
            patch.object(
                uvicorn,
                "Config",
                side_effect=lambda app, **kw: config(app, lifespan="on", log_config=None, timeout_graceful_shutdown=kw["timeout_graceful_shutdown"]),
            ),
            patch.object(storage, "REQUEST_DRAIN", 0.1),
            patch.object(storage, "WEB_TEARDOWN", 0.4),
            patch.object(storage._Cluster, "stop", measured_stop),
        ):
            # Restore only the application, not psycopg modules loaded during startup.
            modules.setitem(sys.modules, "ragtime.application", module)
            code, emit = self.launch(Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve())
        elapsed = time.monotonic() - self.quit_at
        print(f"Web timeout: DB stop started at {self.db_start:.3f}s, ended at {self.db_end:.3f}s, main returned at {elapsed:.3f}s, DB exit {self.db_exit}")
        self.assertTrue(self.teardown_started)
        self.assertTrue(self.teardown_cancelled)
        self.assertEqual((code, self.db_exit), (1, 0))
        self.assertLess(self.db_start, 0.8)
        # The database's own final save takes seconds on a busy disk; only the time around it is ours.
        self.assertLess(elapsed - self.db_end, 0.7)
        self.assertFalse(self.record.exists())
        self.assertNotIn(call("error", code="service"), emit.call_args_list)

    @_NEEDS_ORDINARY_USER
    def test_eof_during_cleanup_does_not_hide_earlier_failure(self) -> None:
        root = self.base / "stable"

        async def cleanup(*args: object) -> None:
            self.parent.close()
            await asyncio.sleep(0.1)

        with (
            patch.object(storage, "_boot_target", return_value=(root, "ordinary", "schema")),
            patch.object(storage._Cluster, "start", return_value=(Mock(), 5432)),
            patch.object(storage._Cluster, "bootstrap", side_effect=ValueError("original")),
            patch.object(storage._Cluster, "stop", cleanup),
        ):
            code, emit = self.launch()
        self.assertEqual(code, 1)
        emit.assert_called_with("error", code="storage")
        self.assertEqual(json.loads(self.record.read_bytes())["error"], "ValueError")

    @_NEEDS_ORDINARY_USER
    def test_eof_alone_exits_without_failure_record(self) -> None:
        def boot(*args: object) -> tuple[Path, str, str]:
            self.parent.close()
            return self.base, "ordinary", "schema"

        with (
            patch.object(storage, "_boot_target", boot),
            patch.object(storage, "_certificate"),
            patch.object(subprocess, "Popen", return_value=Mock(poll=Mock(return_value=1))),
        ):
            code, emit = self.launch()
        self.assertEqual(code, 0)
        emit.assert_called_once_with("progress", step="storage")
        self.assertFalse(self.record.exists())

    @_NEEDS_ORDINARY_USER
    def test_requested_stop_with_abnormal_child_exit_is_nonzero_without_record(self) -> None:
        root = self.base / "stable"
        child = Mock(returncode=-9)
        child.poll.return_value = -9

        async def start(cluster: storage._Cluster, stop: asyncio.Event, deadline: float) -> tuple[Mock, int]:
            stop.set()
            return child, 5432

        with (
            patch.object(storage, "_boot_target", return_value=(root, "ordinary", "schema")),
            patch.object(storage._Cluster, "start", start),
            patch.object(storage._Cluster, "bootstrap"),
            patch.object(storage._Cluster, "migrate"),
            patch.object(storage._Cluster, "verify"),
            patch.object(storage, "recover_transfer"),
        ):
            code, emit = self.launch()
        self.assertEqual(code, 1)
        self.assertFalse(self.record.exists())
        self.assertNotIn(call("error", code="storage"), emit.call_args_list)

    def test_import_and_lifespan_failures_report_service_and_original_class(self) -> None:
        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            raise ValueError("private startup details")
            yield

        config = uvicorn.Config

        session = Mock(mode="ordinary", profile_root=self.base / "stable", url="unused")
        module = Mock(create_desktop_app=Mock(return_value=FastAPI(lifespan=lifespan)))
        for application, error in ((None, "ModuleNotFoundError"), (module, "ValueError")):
            with (
                self.subTest(error=error),
                patch.dict(sys.modules, {"ragtime.application": application}),
                patch.object(uvicorn, "Config", side_effect=lambda app, **kw: config(app, lifespan="on", log_config=None)),
                patch.object(storage, "open_desktop_session") as opened,
            ):
                opened.return_value.__aenter__.return_value = session
                code, emit = self.launch()
                self.assertEqual(code, 1)
                self.assertEqual(emit.call_args_list[-2:], [call("progress", step="service"), call("error", code="service")])
                record = json.loads(self.record.read_bytes())
                self.assertEqual((record["phase"], record["error"]), ("service", error))

    def fail_launch(self, error: Exception) -> None:
        context = LaunchContext(1, self.base / "stable", self.base, "", "", "", self.base, self.base)
        with (
            open(os.devnull, "rb") as control,
            patch.object(desktop.sys, "stdin", control),
            patch.object(desktop, "read_launch_context", return_value=context),
            patch.object(desktop, "_run", side_effect=error),
            patch.object(desktop, "_emit") as emit,
            patch.object(desktop.os, "umask"),
            patch.dict(desktop.sys.modules),
        ):
            desktop.sys.modules.pop("ragtime.application", None)
            self.assertEqual(desktop.main(), 1)
            emit.assert_called_once_with("error", code="storage")

    def test_record_is_private_bounded_and_replaced(self) -> None:
        self.fail_launch(DesktopMigrationError("The database did not become ready"))
        self.assertEqual(json.loads(self.record.read_bytes())["error"], "The database did not become ready")
        previous = self.record.stat()
        self.fail_launch(ValueError("postgresql://user:secret SELECT /private " * 1000))
        self.assertLessEqual(self.record.stat().st_size, 1024)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.record.stat().st_mode), 0o600)
            self.assertFalse(os.path.samestat(previous, self.record.stat()))
        record = json.loads(self.record.read_bytes())
        self.assertIsNotNone(datetime.fromisoformat(record.pop("time")).tzinfo)
        self.assertEqual(record, {"phase": "storage", "error": "ValueError"})
        self.assertEqual(list(self.logs.iterdir()), [self.record])

    def test_service_record_only_discloses_exception_class(self) -> None:
        desktop._record_failure(self.base / "stable", "service", DesktopMigrationError("Desktop storage session is closed"))
        self.assertEqual(json.loads(self.record.read_bytes())["error"], "DesktopMigrationError")

    def test_linked_log_directory_and_file_are_refused(self) -> None:
        other = self.base / "outside"
        other.mkdir()
        try:
            self.logs.symlink_to(other, target_is_directory=True)
        except OSError:
            self.skipTest("Cannot create directory symlinks")
        self.fail_launch(RuntimeError())
        self.assertFalse(list(other.iterdir()))
        self.logs.unlink()
        self.logs.mkdir()
        self.record.symlink_to(other / "target")
        self.fail_launch(RuntimeError())
        self.assertTrue(self.record.is_symlink())
        self.assertFalse(list(other.iterdir()))

    def test_write_failure_preserves_protocol_error(self) -> None:
        with patch.object(os, "replace", side_effect=OSError("disk full")):
            self.fail_launch(ValueError())
        self.assertFalse(list(self.logs.iterdir()))


class ServiceExitTests(unittest.TestCase):
    def test_blocked_record_does_not_hide_error_frame_or_prevent_exit(self) -> None:
        self._check_reporting("record", "frame")

    def test_blocked_frame_does_not_prevent_exit(self) -> None:
        self._check_reporting("frame", "sending")

    def _check_reporting(self, scenario: str, marker: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-B", str(Path(__file__).resolve()), directory, scenario]
            result = subprocess.run(command, capture_output=True, text=True, timeout=4)
            self.assertEqual(result.returncode, 1)
            self.assertIn(marker, result.stdout)

    def test_healthy_quit_exits_zero(self) -> None:
        self._check_exit("healthy", 0)

    def test_blocked_worker_cannot_hold_interpreter_open(self) -> None:
        self._check_exit("worker", 1)

    def test_cancellation_resistant_task_cannot_hold_runner_open(self) -> None:
        self._check_exit("task", 1)

    def test_swallowed_teardown_failure_exits_nonzero(self) -> None:
        self._check_exit("teardown", 1)

    def _check_exit(self, scenario: str, expected: int) -> None:
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-B", str(Path(__file__).resolve()), directory, scenario]
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
                try:
                    assert child.stdout
                    self.assertEqual(child.stdout.readline().strip(), "database stopped")
                    started = time.monotonic()
                    self.assertEqual(child.wait(timeout=1.5), expected)
                    self.assertLess(time.monotonic() - started, 1.5)
                    self.assertFalse((Path(directory) / "logs/last-service-failure.json").exists())
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=5)


def _exercise_exit(root: Path, scenario: str) -> int:
    def emit(event: str, **kwargs: object) -> None:
        if event == "ready":
            parent.close()
        if event == "error":
            print("sending", file=sys.__stdout__, flush=True)
            if scenario == "frame":
                time.sleep(30)
            print("frame", file=sys.__stdout__, flush=True)

    async def pending() -> None:
        while True:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                continue

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if scenario == "worker":
            threading.Thread(target=time.sleep, args=(30,), daemon=False).start()
        if scenario == "task":
            app.state.pending = asyncio.create_task(pending())
        yield
        if scenario == "teardown":
            raise ValueError("teardown failed")

    @asynccontextmanager
    async def session(*args: object, **kwargs: object) -> AsyncIterator[Mock]:
        try:
            yield Mock(mode="ordinary", profile_root=root, url="unused")
        finally:
            # Longer than the shortened exit allowance: premature timers lose this marker.
            await asyncio.sleep(0.4)
            print("database stopped", file=sys.__stdout__, flush=True)

    app = FastAPI(lifespan=lifespan)
    app.state.pending_activation = False
    config = uvicorn.Config
    context = LaunchContext(1, root / "stable", root, "", "", "x" * 32, root, root)
    read, write = os.pipe()
    with (
        os.fdopen(read, "rb") as reader,
        os.fdopen(write, "wb") as parent,
        patch.object(sys, "stdin", reader),
        patch.object(desktop, "read_launch_context", return_value=context),
        patch.object(desktop, "select_desktop_profile"),
        patch.object(desktop, "set_desktop_database_url"),
        patch.object(desktop, "_emit", emit),
        patch.object(storage, "open_desktop_session", session),
        patch.object(storage, "_EXIT_MARGIN", 0.25),
        patch.dict(sys.modules, {"ragtime.application": Mock(create_desktop_app=Mock(return_value=app))}),
        patch.object(uvicorn, "Config", side_effect=lambda app, **kw: config(app, lifespan="on", log_config=None)),
    ):
        if scenario in ("frame", "record"):
            with (
                patch.object(storage, "_FAILURE_MARGIN", 0.25, create=True),
                patch.object(desktop, "_run", side_effect=ValueError("startup failed")),
                patch.object(desktop, "_record_failure", side_effect=lambda *args: time.sleep(30)),
            ):
                return desktop.main()
        return desktop.main()


if __name__ == "__main__":
    raise SystemExit(_exercise_exit(Path(sys.argv[1]), sys.argv[2]))
