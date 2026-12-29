"""A process or blank window is not evidence of a working embedded renderer."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import desktop_ci_window


class WindowReadinessTests(unittest.TestCase):
    def test_opening_and_error_are_not_a_ready_workbench(self) -> None:
        process = Mock()
        process.poll.return_value = None
        controls = Mock(side_effect=[{"Ragtime"}, {"No model", "Chat"}, {"No model", "Chat", "Settings", "Connect a model"}])
        desktop_ci_window.wait_for_workbench(process, controls)
        self.assertEqual(controls.call_count, 3)
        with self.assertRaisesRegex(RuntimeError, "startup"):
            desktop_ci_window.wait_for_workbench(process, lambda: {"Try again", "No model", "Chat", "Settings"})

    def test_a_quick_or_abnormal_exit_is_a_failure_even_if_a_window_was_seen(self) -> None:
        for returncode in (0, 1, -6):
            with self.subTest(returncode=returncode), self.assertRaisesRegex(RuntimeError, "exited"):
                process = Mock()
                process.poll.return_value = returncode
                desktop_ci_window.wait_for_workbench(process, lambda: {"No model", "Chat", "Settings", "Connect a model"})

    def test_mac_accessibility_is_checked_before_starting_the_app(self) -> None:
        preflight: subprocess.CompletedProcess[str] = subprocess.CompletedProcess([], 77)
        with (
            patch.object(desktop_ci_window.sys, "platform", "darwin"),
            patch.object(os, "getuid", return_value=123, create=True),
            patch.object(subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 0), preflight]),
            patch.object(subprocess, "Popen", side_effect=AssertionError("must not open an unobservable window")),
            self.assertRaisesRegex(RuntimeError, "Accessibility"),
        ):
            desktop_ci_window.native_window("macos-arm64", Path("not-launched"))

    def test_disconnected_display_cannot_strand_a_live_child(self) -> None:
        def disconnected() -> None:
            raise RuntimeError("X connection lost")

        with subprocess.Popen([sys.executable, "-I", "-c", "import sys; sys.stdin.buffer.read()"], stdin=subprocess.PIPE) as process:
            desktop_ci_window.cleanup(process, disconnected)
            self.assertIsNotNone(process.returncode, "the child must be reaped before cleanup returns")

    def test_timeout_reaps_the_owned_process_even_if_normal_close_and_termination_fail(self) -> None:
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 10), subprocess.TimeoutExpired("fixture", 5), -9]
        close = Mock()
        desktop_ci_window.cleanup(process, close)
        close.assert_called_once()
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual(process.wait.call_count, 3)

    def test_windows_leftovers_are_checked_in_the_actual_standard_user_profile(self) -> None:
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"LOCALAPPDATA": root}):
            profile = Path(root) / "com.ragtime.desktop"
            (profile / "stable/postgres").mkdir(parents=True)
            (profile / "stable/postgres/postmaster.pid").touch()
            with self.assertRaisesRegex(RuntimeError, "PostgreSQL"):
                desktop_ci_window.check_profile_closed("windows-x64", Path(root) / "unrelated")
