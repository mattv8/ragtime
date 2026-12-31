"""A process or blank window is not evidence of a working embedded renderer."""

import json
import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from ragtime import desktop_storage
from scripts import desktop_ci_window


class MacRunnerProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.home = root / "runner"
        self.base = self.home / "Library/Application Support/com.ragtime.desktop"
        self.base.parent.mkdir(parents=True)
        self.env = {
            "GITHUB_ACTIONS": "true",
            "RUNNER_ENVIRONMENT": "github-hosted",
            "RUNNER_OS": "macOS",
            "RUNNER_ARCH": "ARM64",
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_JOB": "native",
            "HOME": str(self.home),
            "USER": "runner",
        }
        self.enterContext(patch.dict(os.environ, self.env, clear=True))
        self.enterContext(patch.object(sys, "platform", "darwin"))
        self.enterContext(patch.object(os, "getuid", return_value=501))
        self.enterContext(patch.object(os, "geteuid", return_value=501))
        self.user = Mock(pw_dir=str(self.home), pw_name="runner", pw_uid=501)
        self.enterContext(patch.dict(sys.modules, {"pwd": Mock(getpwuid=Mock(return_value=self.user))}))
        # Model the runner's protected home hierarchy even when the test itself is a root-owned /tmp fixture.
        self.info = self.enterContext(patch.object(desktop_ci_window, "_mac_directory_info", return_value=(501, 0o700)))

    def test_mac_launch_keeps_login_home_and_rejects_reuse(self) -> None:
        output = self.home / "output"
        output.mkdir()
        (output / "manifest.json").write_text('{"payload":[]}')
        ci = Mock()
        ci.unpack.side_effect = lambda *_: nullcontext((output, output))
        observed = []
        with (
            patch.dict(sys.modules, {"desktop_ci": ci}),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(desktop_ci_window, "run_window", side_effect=lambda *_: observed.append(os.environ["HOME"])),
        ):
            desktop_ci_window.main("macos-arm64", output, "test")
            self.assertEqual(observed, [str(self.home)])
            self.base.mkdir()
            with self.assertRaises(RuntimeError):
                desktop_ci_window.main("macos-arm64", output, "test")
            self.assertEqual(len(observed), 1)

    def test_only_disposable_mac_jobs_with_a_matching_login_are_admitted(self) -> None:
        desktop_ci_window.check_mac_profile(fresh=True)
        self.assertFalse(self.base.exists())
        for key in self.env:
            with self.subTest(key=key), patch.dict(os.environ, {key: "wrong"}), self.assertRaises(RuntimeError):
                desktop_ci_window.check_mac_profile(fresh=True)
        for key in ("GITHUB_ACTIONS", "RUNNER_ENVIRONMENT", "RUNNER_OS", "RUNNER_ARCH", "GITHUB_EVENT_NAME", "GITHUB_JOB", "HOME"):
            with self.subTest(missing=key), patch.dict(os.environ), self.assertRaises(RuntimeError):
                del os.environ[key]
                desktop_ci_window.check_mac_profile(fresh=True)
        for real, effective in ((0, 0), (501, 0), (502, 501), (502, 502)):
            with (
                self.subTest(real=real, effective=effective),
                patch.object(os, "getuid", return_value=real),
                patch.object(os, "geteuid", return_value=effective),
            ):
                with self.assertRaises(RuntimeError):
                    desktop_ci_window.check_mac_profile(fresh=True)

    def test_existing_or_redirected_application_root_is_never_used(self) -> None:
        self.base.mkdir()
        with self.assertRaises(RuntimeError):
            desktop_ci_window.check_mac_profile(fresh=True)
        self.base.rmdir()
        for target in (self.home, self.home / "missing"):
            self.base.symlink_to(target, target_is_directory=True)
            try:
                for fresh in (True, False):
                    with self.subTest(fresh=fresh), self.assertRaises(RuntimeError):
                        desktop_ci_window.check_mac_profile(fresh=fresh)
            finally:
                self.base.unlink()

    def test_unsafe_or_inaccessible_ancestors_fail_closed(self) -> None:
        for uid, mode in ((502, 0o700), (501, 0o775), (501, 0o707)):
            self.info.return_value = (uid, mode)
            with self.subTest(uid=uid, mode=mode), self.assertRaises(RuntimeError):
                desktop_ci_window.check_mac_profile(fresh=True)
        self.info.return_value = (501, 0o700)
        with patch.object(os, "stat", side_effect=PermissionError("private data")), self.assertRaises(RuntimeError) as failure:
            desktop_ci_window.check_mac_profile(fresh=True)
        self.assertNotIn("private data", str(failure.exception))
        moved = self.base.parent.rename(self.home / "moved")
        self.base.parent.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(RuntimeError):
            desktop_ci_window.check_mac_profile(fresh=True)

    def test_shutdown_checks_only_the_real_app_tree(self) -> None:
        (self.home / "postmaster.pid").touch()
        marker = self.base / "stable/generations/fixture/postgres/postmaster.pid"
        marker.parent.mkdir(parents=True)
        desktop_ci_window.check_profile_closed("macos-arm64", self.home / "unrelated")
        marker.touch()
        with self.assertRaisesRegex(RuntimeError, "PostgreSQL"):
            desktop_ci_window.check_profile_closed("macos-arm64", self.home / "unrelated")
        marker.unlink()
        with patch.object(os, "fwalk", side_effect=PermissionError("private data")), self.assertRaises(RuntimeError):
            desktop_ci_window.check_profile_closed("macos-arm64", self.home / "unrelated")


class WindowReadinessTests(unittest.TestCase):
    def test_failure_reports_only_a_fixed_category_and_never_accepts_retry(self) -> None:
        for label, expected in (
            ("The local service is unavailable", "unavailable"),
            ("Ragtime can’t access Keychain. Unlock it and allow access, then select Try again.", "keychain"),
            ("Ragtime can’t access Credential Manager. Start or unlock it, then select Try again.", "keychain"),
            ("Could not open local storage.", "storage"),
            ("The local service is unavailable: private text", "unknown"),
        ):
            names = {"Try again", "Chat", "Settings", "No model", "Connect a model", "private text", label}
            with self.subTest(label=label):
                with self.assertRaises(RuntimeError) as failure:
                    desktop_ci_window.wait_for_workbench(Mock(poll=Mock(return_value=None)), lambda: names)
                self.assertEqual(str(failure.exception), f"Desktop displayed a startup error ({expected})")

    def test_recorded_failure_prints_only_known_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(desktop_ci_window.recorded_failure(folder), "none")
            (folder / "logs").mkdir()
            postgres = "Could not start the private PostgreSQL service - no_stderr, exit 1"
            for phase, error, expected in (
                ("storage", "Could not initialize desktop storage", "storage: Could not initialize desktop storage"),
                ("storage", postgres, f"storage: {postgres}"),
                ("service", "PermissionError", "service: PermissionError"),
                ("storage", "synthetic_private_token", "unknown"),
                ("storage", f"{postgres} synthetic_private_token", "unknown"),
                ("storage", postgres.replace("no_stderr", "synthetic_private_token"), "unknown"),
                ("synthetic_private_token", "OSError", "unknown"),
                ("storage", ["OSError"], "unknown"),
                ("storage", "x" * 2000, "none"),
            ):
                (folder / "logs/last-service-failure.json").write_text(json.dumps({"phase": phase, "error": error}), encoding="utf-8")
                with self.subTest(phase=phase, error=error):
                    self.assertEqual(desktop_ci_window.recorded_failure(folder), expected)
            (folder / "logs/last-service-failure.json").write_text('["storage"]', encoding="utf-8")
            self.assertEqual(desktop_ci_window.recorded_failure(folder), "none")

    def test_postgres_failure_names_match_the_service(self) -> None:
        names = {name for name, _ in desktop_storage._POSTGRES_FAILURE_PATTERNS} | {"no_stderr", "unclassified_stderr"}
        self.assertEqual(set(desktop_ci_window.POSTGRES_FAILURES), names)

    def test_timeout_names_only_the_missing_fixed_labels(self) -> None:
        with patch.object(desktop_ci_window.time, "monotonic", side_effect=[0, 1, 200]), patch.object(desktop_ci_window.time, "sleep"):
            with self.assertRaises(TimeoutError) as failure:
                desktop_ci_window.wait_for_workbench(Mock(poll=Mock(return_value=None)), lambda: {"Chat", "Settings", "private text"})
        self.assertEqual(str(failure.exception), "No usable desktop workbench appeared (missing: Connect a model, No model)")

    def test_mac_launch_uses_the_physical_mount_without_resolving_bundle_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            mount = root / "physical/volume"
            contents = mount / "Ragtime.app/Contents"
            (contents / "MacOS").mkdir(parents=True)
            (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": "fixture"}))
            binary = contents / "MacOS/fixture"
            binary.touch()
            alias = root / "alias"
            alias.symlink_to(mount.parent, target_is_directory=True)
            with patch.object(desktop_ci_window, "native_window") as launch:
                desktop_ci_window.run_window("macos-arm64", alias / "volume")
                launch.assert_called_once_with("macos-arm64", binary)
                self.assertTrue(launch.call_args.args[1].samefile(alias / "volume/Ragtime.app/Contents/MacOS/fixture"))
                for part in (mount / "Ragtime.app", contents / "MacOS", binary):
                    with self.subTest(part=part.name):
                        moved = part.rename(part.with_name(part.name + "-original"))
                        part.symlink_to(moved, target_is_directory=moved.is_dir())
                        try:
                            launch.reset_mock()
                            desktop_ci_window.run_window("macos-arm64", alias / "volume")
                            launch.assert_called_once_with("macos-arm64", binary)
                            self.assertTrue(part.is_symlink())
                        finally:
                            part.unlink()
                            moved.rename(part)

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
