"""Unit tests for scripts/dev_desktop.py: host mapping, worktree selection, guards, caches, staging, and launch."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

from desktop.packaging import build, host_paths, inputs, python_runtime, runtime_selection
from scripts import dev_desktop
from scripts.switch_dev_worktree import SwitchRefusal, Worktree

REPO_ROOT = Path(__file__).resolve().parents[3]
DESKTOP_MARKER_FILES = ("desktop/src-tauri/tauri.conf.json", "desktop/packaging/build.py", "scripts/dev_desktop.py")
PACKAGING_MODULES = (
    "desktop.packaging",
    "desktop.packaging.build",
    "desktop.packaging.host_paths",
    "desktop.packaging.inputs",
    "desktop.packaging.macos_sign",
    "desktop.packaging.python_runtime",
    "desktop.packaging.runtime_selection",
)
COMPLETE_MARKER = dev_desktop.COMPLETE_MARKER
DEV_PROFILE_NAME = dev_desktop.DEV_IDENTIFIER
WIN32_DETACHED_FLAGS = 0x00000008 | 0x00000200


class StopAfterReset(RuntimeError):
    """Raised by a mocked reset so build_dev_app stops before any packaging work."""


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # Resolve first: on macOS the temp directory sits behind the /var symlink, which the link guard refuses.
        self.root = Path(directory.name).resolve()


def write_file(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def worktree_at(path: Path, branch: str = "feature") -> Worktree:
    return Worktree(path=path, head="0123456789abcdef", branch=branch, dirty=False, active=False)


def make_executable(directory: Path, name: str) -> None:
    path = write_file(directory / name, "#!/bin/sh\nexit 0\n")
    path.chmod(0o755)


class LazyImportTests(unittest.TestCase):
    def test_module_imports_without_packaging_modules(self) -> None:
        # Mirrors the Docker python-test image, which copies scripts/ without most of desktop/packaging.
        block = "".join(f"sys.modules[{name!r}] = None\n" for name in PACKAGING_MODULES)
        probe = f"import sys\n{block}import scripts.dev_desktop\n"
        completed = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)


class HostTargetTests(unittest.TestCase):
    def test_maps_supported_hosts(self) -> None:
        cases = {("Darwin", "arm64"): "macos-arm64", ("Linux", "x86_64"): "linux-x64", ("Windows", "AMD64"): "windows-x64"}
        for (system, machine), target in cases.items():
            with self.subTest(system=system, machine=machine):
                self.assertEqual(dev_desktop.detect_host_target(system, machine), target)

    def test_reads_platform_when_no_host_is_given(self) -> None:
        with patch.object(dev_desktop.platform, "system", return_value="Linux"), patch.object(dev_desktop.platform, "machine", return_value="x86_64"):
            self.assertEqual(dev_desktop.detect_host_target(), "linux-x64")

    def test_unsupported_host_is_refused(self) -> None:
        with self.assertRaisesRegex(SwitchRefusal, "unsupported host"):
            dev_desktop.detect_host_target("Linux", "aarch64")

    def test_cuda_is_refused_on_macos(self) -> None:
        with self.assertRaisesRegex(SwitchRefusal, "CUDA"):
            dev_desktop.runtime_for("macos-arm64", True)

    def test_cuda_runtime_is_allowed_on_linux_and_windows(self) -> None:
        self.assertEqual(dev_desktop.runtime_for("linux-x64", True), "cuda")
        self.assertEqual(dev_desktop.runtime_for("windows-x64", True), "cuda")

    def test_default_runtime_is_cpu(self) -> None:
        self.assertEqual(dev_desktop.runtime_for("macos-arm64", False), "cpu")


class WorktreeEligibilityTests(TempDirTestCase):
    def test_checkout_with_all_markers_is_eligible(self) -> None:
        for relative in DESKTOP_MARKER_FILES:
            write_file(self.root / relative)
        self.assertTrue(dev_desktop.is_desktop_worktree(self.root))

    def test_missing_marker_makes_checkout_ineligible(self) -> None:
        for missing in DESKTOP_MARKER_FILES:
            with self.subTest(missing=missing):
                for relative in DESKTOP_MARKER_FILES:
                    if relative != missing:
                        write_file(self.root / relative)
                self.assertFalse(dev_desktop.is_desktop_worktree(self.root))
                for relative in DESKTOP_MARKER_FILES:
                    (self.root / relative).unlink(missing_ok=True)


class SelectionTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.current = self.root / "current"
        self.other = self.root / "other"
        self.outside = self.root / "outside"
        self.candidates = [worktree_at(self.current, "main"), worktree_at(self.other, "feature")]

    def resolve(self, argv: list[str], current: Path) -> Worktree | None:
        return dev_desktop.resolve_target_worktree(dev_desktop.parse_args(argv), self.candidates, current, None)

    def test_eligible_current_checkout_is_selected_without_picker(self) -> None:
        with patch.object(dev_desktop, "choose") as choose:
            selected = self.resolve([], self.current)
        self.assertEqual(selected, self.candidates[0])
        choose.assert_not_called()

    def test_ineligible_checkout_opens_picker_on_tty(self) -> None:
        with patch.object(sys, "stdin", Mock(isatty=Mock(return_value=True))), patch.object(dev_desktop, "choose", return_value=self.candidates[1]) as choose:
            selected = self.resolve([], self.outside)
        self.assertEqual(selected, self.candidates[1])
        choose.assert_called_once()

    def test_ineligible_checkout_refuses_without_tty_and_lists_candidates(self) -> None:
        with patch.object(sys, "stdin", Mock(isatty=Mock(return_value=False))), patch.object(dev_desktop, "choose") as choose:
            with self.assertRaises(SwitchRefusal) as context:
                self.resolve([], self.outside)
        message = str(context.exception)
        self.assertIn(f"main {self.current}", message)
        self.assertIn(f"feature {self.other}", message)
        choose.assert_not_called()

    def test_pick_forces_picker_even_when_current_is_eligible(self) -> None:
        with patch.object(sys, "stdin", Mock(isatty=Mock(return_value=True))), patch.object(dev_desktop, "choose", return_value=self.candidates[1]) as choose:
            selected = self.resolve(["--pick"], self.current)
        self.assertEqual(selected, self.candidates[1])
        choose.assert_called_once()

    def test_current_flag_refuses_ineligible_checkout(self) -> None:
        with self.assertRaisesRegex(SwitchRefusal, "not desktop-eligible"):
            self.resolve(["--current"], self.outside)


class ReexecTests(TempDirTestCase):
    def test_other_worktree_runs_its_own_runner_with_build_flags(self) -> None:
        other = worktree_at(self.root / "other")
        forwarded = dev_desktop.forwarded_arguments(dev_desktop.parse_args(["--pick", "--cuda", "--reset-dev-profile"]))
        self.assertEqual(forwarded, ["--cuda", "--reset-dev-profile"])
        with patch.dict(os.environ), patch.object(dev_desktop.subprocess, "run", return_value=Mock(returncode=0)) as run:
            os.environ.pop(dev_desktop.REEXEC_ENV, None)
            code = dev_desktop.reexec_into_worktree(other, forwarded)
        self.assertEqual(code, 0)
        command = run.call_args.args[0]
        self.assertEqual(
            command,
            [
                sys.executable,
                str(other.path / "scripts" / "dev_desktop.py"),
                "--selected-worktree",
                str(other.path),
                "--cuda",
                "--reset-dev-profile",
            ],
        )
        self.assertEqual(run.call_args.kwargs["env"][dev_desktop.REEXEC_ENV], "1")
        self.assertEqual(run.call_args.kwargs["cwd"], other.path)

    def test_current_checkout_is_not_reexecuted(self) -> None:
        with patch.object(dev_desktop.subprocess, "run") as run:
            self.assertIsNone(dev_desktop.reexec_into_worktree(worktree_at(dev_desktop.ROOT), []))
        run.assert_not_called()

    def test_recursive_reexec_is_refused(self) -> None:
        other = worktree_at(self.root / "other")
        with patch.dict(os.environ, {dev_desktop.REEXEC_ENV: "1"}), patch.object(dev_desktop.subprocess, "run") as run:
            with self.assertRaisesRegex(SwitchRefusal, "mismatch"):
                dev_desktop.reexec_into_worktree(other, [])
        run.assert_not_called()


class LinkGuardTests(TempDirTestCase):
    def test_symlinked_ancestor_of_state_root_is_refused(self) -> None:
        real = self.root / "real"
        real.mkdir()
        link = self.root / "link"
        try:
            link.symlink_to(real, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Symlinks unavailable: {error}")
        with self.assertRaisesRegex(SwitchRefusal, "linked path"):
            dev_desktop.check_no_link_ancestors(link / "state")

    def test_plain_directories_pass_the_guard(self) -> None:
        dev_desktop.check_no_link_ancestors(self.root / "state" / "desktop-dev")


class PreflightTests(TempDirTestCase):
    def make_tools(self, names: list[str]) -> dict[str, str]:
        bin_dir = self.root / "bin"
        for name in names:
            make_executable(bin_dir, name)
        return {"PATH": str(bin_dir)}

    def test_missing_tools_are_aggregated_into_one_refusal(self) -> None:
        env = self.make_tools(["cargo"])
        with patch.object(dev_desktop, "_cargo_tauri_ready", return_value=False):
            with self.assertRaises(SwitchRefusal) as context:
                dev_desktop.preflight_tools("linux-x64", env)
        message = str(context.exception)
        for expected in (
            "git: install Git",
            "node: install Node.js",
            "npm: install Node.js",
            "uv: python -m pip install uv==0.14.0",
            f"cargo tauri: {dev_desktop.TAURI_CLI_HINT}",
            "make: ",
            "cc or gcc: ",
            "webkit2gtk-4.1 (pkg-config): ",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, message)
        self.assertNotIn("cargo: install Rust", message)

    def test_complete_toolchain_passes(self) -> None:
        env = self.make_tools(["git", "node", "npm", "uv", "cargo", "make", "cc", "pkg-config"])
        with patch.object(dev_desktop, "_cargo_tauri_ready", return_value=True), patch.object(dev_desktop, "_pkg_config_has_webkit", return_value=True):
            dev_desktop.preflight_tools("linux-x64", env)


class MigrationGateTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.worktree = self.root / "worktree"
        self.state = self.root / "state.json"
        self.profile = self.root / DEV_PROFILE_NAME

    def write_migrations(self, names: list[str]) -> None:
        for name in names:
            write_file(self.worktree / "prisma" / "migrations" / name / "migration.sql", "-- sql")

    def write_state(self, names: list[str]) -> None:
        self.state.write_text(json.dumps({"migrations": names}), encoding="utf-8")

    def check(self, *, allow_drift: bool = False) -> list[str]:
        return dev_desktop.check_migration_compatibility(self.worktree, self.state, self.profile, allow_drift=allow_drift)

    def test_identical_migrations_pass(self) -> None:
        self.write_migrations(["001_a", "002_b"])
        self.write_state(["001_a", "002_b"])
        self.profile.mkdir()
        self.assertEqual(self.check(), ["001_a", "002_b"])

    def test_superset_migrations_pass(self) -> None:
        self.write_migrations(["001_a", "002_b", "003_c"])
        self.write_state(["001_a", "002_b"])
        self.profile.mkdir()
        self.assertEqual(self.check(), ["001_a", "002_b", "003_c"])

    def test_missing_applied_migration_is_refused_when_profile_exists(self) -> None:
        self.write_migrations(["001_a"])
        self.write_state(["001_a", "002_b"])
        self.profile.mkdir()
        with self.assertRaisesRegex(SwitchRefusal, "002_b"):
            self.check()

    def test_allow_drift_overrides_the_refusal(self) -> None:
        self.write_migrations(["001_a"])
        self.write_state(["001_a", "002_b"])
        self.profile.mkdir()
        self.assertEqual(self.check(allow_drift=True), ["001_a"])

    def test_missing_migration_is_allowed_without_a_profile_directory(self) -> None:
        self.write_migrations(["001_a"])
        self.write_state(["001_a", "002_b"])
        self.assertEqual(self.check(), ["001_a"])

    def test_reset_archives_existing_profile(self) -> None:
        self.profile.mkdir()
        write_file(self.profile / "data.txt", "profile")
        dev_desktop.reset_dev_profile(self.profile)
        self.assertFalse(self.profile.exists())
        archived = list(self.root.glob(f"{DEV_PROFILE_NAME}.reset-*"))
        self.assertEqual(len(archived), 1)
        self.assertEqual((archived[0] / "data.txt").read_text(encoding="utf-8"), "profile")

    def test_reset_waits_for_the_stopped_app_check(self) -> None:
        args = dev_desktop.parse_args(["--reset-dev-profile"])
        state_root = self.root / ".data" / "desktop-dev"
        order: list[str] = []

        def record_stopped_check(*_: object) -> None:
            order.append("stopped")

        def record_reset(_profile: Path) -> None:
            order.append("reset")
            raise StopAfterReset()

        refused = Mock(side_effect=SwitchRefusal("running"))
        reset = Mock(side_effect=record_reset)
        with patch.multiple(
            dev_desktop,
            prepare_build_environment=Mock(return_value={}),
            preflight_tools=Mock(),
            dev_profile_base=Mock(return_value=self.profile),
            ensure_dev_app_stopped=refused,
            reset_dev_profile=reset,
        ):
            with self.assertRaises(SwitchRefusal):
                dev_desktop.build_dev_app(args, state_root, "linux-x64")
            reset.assert_not_called()

            refused.side_effect = record_stopped_check
            with self.assertRaises(StopAfterReset):
                dev_desktop.build_dev_app(args, state_root, "linux-x64")
        self.assertEqual(order, ["stopped", "reset"])


class ProfileAndRunningGateTests(TempDirTestCase):
    def test_linux_profile_honours_xdg_data_home(self) -> None:
        self.assertEqual(dev_desktop.dev_profile_base("linux-x64", {"XDG_DATA_HOME": str(self.root)}), self.root / DEV_PROFILE_NAME)

    def test_linux_profile_falls_back_to_local_share(self) -> None:
        with patch.object(dev_desktop.Path, "home", return_value=self.root):
            self.assertEqual(dev_desktop.dev_profile_base("linux-x64", {}), self.root / ".local" / "share" / DEV_PROFILE_NAME)

    def test_windows_profile_uses_local_appdata(self) -> None:
        self.assertEqual(dev_desktop.dev_profile_base("windows-x64", {"LOCALAPPDATA": str(self.root)}), self.root / DEV_PROFILE_NAME)

    def test_macos_profile_is_under_application_support(self) -> None:
        with patch.object(dev_desktop.Path, "home", return_value=self.root):
            profile = dev_desktop.dev_profile_base("macos-arm64", {})
        self.assertEqual(profile, self.root / "Library" / "Application Support" / DEV_PROFILE_NAME)

    def test_live_postmaster_refuses_on_linux_and_names_the_file(self) -> None:
        profile = self.root / DEV_PROFILE_NAME
        postmaster = write_file(profile / "Ragtime" / "data" / "postmaster.pid", str(os.getpid()))
        with patch.object(dev_desktop, "_linux_app_running", return_value=False):
            with self.assertRaisesRegex(SwitchRefusal, "currently running") as context:
                dev_desktop.ensure_dev_app_stopped("linux-x64", self.root / "app" / "linux-x64", profile)
        self.assertIn(str(postmaster), str(context.exception))

    def test_stopped_linux_app_without_postmaster_passes(self) -> None:
        with patch.object(dev_desktop, "_linux_app_running", return_value=False):
            dev_desktop.ensure_dev_app_stopped("linux-x64", self.root / "app" / "linux-x64", self.root / DEV_PROFILE_NAME)

    def test_live_postmaster_refuses_on_macos_after_quit(self) -> None:
        profile = self.root / DEV_PROFILE_NAME
        write_file(profile / "data" / "postmaster.pid", str(os.getpid()))
        with patch.object(dev_desktop, "_macos_app_running", return_value=False), patch.object(dev_desktop.subprocess, "run") as run:
            with self.assertRaisesRegex(SwitchRefusal, "currently running"):
                dev_desktop.ensure_dev_app_stopped("macos-arm64", self.root / "app", profile)
        run.assert_not_called()


class BuildLockTests(TempDirTestCase):
    def test_live_owner_blocks_a_second_lock(self) -> None:
        lock_dir = self.root / "build.lock"
        with dev_desktop.BuildLock(lock_dir):
            with self.assertRaisesRegex(SwitchRefusal, "another dev build owns"):
                with dev_desktop.BuildLock(lock_dir):
                    pass
        self.assertFalse(lock_dir.exists())

    def test_dead_owner_lock_is_reclaimed(self) -> None:
        lock_dir = self.root / "build.lock"
        write_file(lock_dir / "pid", "999999999")
        with patch.object(dev_desktop, "_pid_alive", return_value=False):
            with dev_desktop.BuildLock(lock_dir):
                self.assertEqual((lock_dir / "pid").read_text(encoding="ascii").strip(), str(os.getpid()))
        self.assertFalse(lock_dir.exists())

    def test_lock_without_a_readable_owner_pid_is_not_reclaimed(self) -> None:
        # A creator may have made the directory but not yet written its pid: that lock is live.
        for name, pid_text in (("missing", None), ("empty", "")):
            with self.subTest(pid=name):
                lock_dir = self.root / f"build-{name}.lock"
                lock_dir.mkdir()
                if pid_text is not None:
                    write_file(lock_dir / "pid", pid_text)
                with patch.object(dev_desktop.BuildLock, "_reclaim") as reclaim:
                    with self.assertRaisesRegex(SwitchRefusal, "another dev build owns"):
                        with dev_desktop.BuildLock(lock_dir):
                            pass
                reclaim.assert_not_called()
                self.assertTrue(lock_dir.is_dir())


class PostmasterDetectionTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.profile = self.root / DEV_PROFILE_NAME

    def test_live_postmaster_is_found_at_linux_depth(self) -> None:
        postmaster = write_file(self.profile / "Ragtime" / "data" / "postmaster.pid", str(os.getpid()))
        self.assertEqual(dev_desktop.live_postmaster(self.profile), postmaster)

    def test_live_postmaster_is_found_at_macos_depth(self) -> None:
        postmaster = write_file(self.profile / "data" / "postmaster.pid", str(os.getpid()))
        self.assertEqual(dev_desktop.live_postmaster(self.profile), postmaster)

    def test_missing_profile_has_no_postmaster(self) -> None:
        self.assertIsNone(dev_desktop.live_postmaster(self.profile))

    @unittest.skipIf(os.name == "nt", "POSIX liveness check")
    def test_postmaster_with_a_dead_pid_is_ignored(self) -> None:
        write_file(self.profile / "data" / "postmaster.pid", "999999999\n/var/lib/data\n")
        self.assertIsNone(dev_desktop.live_postmaster(self.profile))
        with patch.object(dev_desktop, "_linux_app_running", return_value=False):
            dev_desktop.ensure_dev_app_stopped("linux-x64", self.root / "app" / "linux-x64", self.profile)

    def test_unparseable_postmaster_counts_as_live(self) -> None:
        postmaster = write_file(self.profile / "data" / "postmaster.pid", "not-a-pid")
        self.assertEqual(dev_desktop.live_postmaster(self.profile), postmaster)


class MergedEnvironmentTests(TempDirTestCase):
    def test_with_environ_exposes_then_restores_os_environ(self) -> None:
        with patch.dict(os.environ, {"PATH": "/original"}, clear=False):
            os.environ.pop("RAGTIME_TEST_ONLY", None)
            with dev_desktop._with_environ({"PATH": "/vs/bin", "RAGTIME_TEST_ONLY": "1"}):
                self.assertEqual(os.environ["PATH"], "/vs/bin")
                self.assertEqual(os.environ["RAGTIME_TEST_ONLY"], "1")
            self.assertEqual(os.environ["PATH"], "/original")
            self.assertNotIn("RAGTIME_TEST_ONLY", os.environ)

    def test_postgres_and_pip_steps_see_the_merged_path(self) -> None:
        merged = {"PATH": "/vs/bin:/usr/bin"}
        observed: dict[str, str] = {}

        def record(name: str) -> Callable[..., None]:
            def capture(*_args: object, **_kwargs: object) -> None:
                observed[name] = os.environ["PATH"]

            return capture

        standalone = write_file(self.root / "standalone" / "bin" / "python")
        with patch.dict(os.environ, {"PATH": "/original"}, clear=False), ExitStack() as stack:
            stack.enter_context(patch.object(inputs, "acquire_inputs", return_value={"python": self.root / "python.tar"}))
            stack.enter_context(patch.object(python_runtime, "select_runtime"))
            stack.enter_context(patch.object(build, "prepare_postgres_runtime", side_effect=record("postgres")))
            stack.enter_context(patch.object(build, "prepare_schema_engine"))
            stack.enter_context(patch.object(build, "stage_models"))
            stack.enter_context(patch.object(build, "extract_root", return_value=standalone.parent.parent))
            stack.enter_context(patch.object(host_paths, "wheel_lock"))
            stack.enter_context(patch.object(python_runtime, "install_python_packages", side_effect=record("pip")))
            stack.enter_context(patch.object(runtime_selection, "trim_python"))
            dev_desktop._populate_base_runtime(self.root / "base", self.root / "work", self.root / "inputs", "linux-x64", "cpu", merged)
            self.assertEqual(os.environ["PATH"], "/original")
        self.assertEqual(observed, {"postgres": "/vs/bin:/usr/bin", "pip": "/vs/bin:/usr/bin"})

    def test_windows_host_preparation_sees_the_merged_path(self) -> None:
        worktree = self.root / "worktree"
        write_file(worktree / "desktop" / "packaging" / "sources.json", "{}")
        write_file(worktree / "LICENSE", "license")
        base_cache = self.root / "base"
        write_file(base_cache / "python" / "marker.txt", "runtime")
        observed: dict[str, str] = {}

        def record_path(*_args: object, **_kwargs: object) -> None:
            observed["prepare_windows_host"] = os.environ["PATH"]

        merged = {"PATH": "/vs/bin"}
        with patch.dict(os.environ, {"PATH": "/original"}, clear=False), ExitStack() as stack:
            stack.enter_context(patch.object(python_runtime, "install_ragtime_source"))
            stack.enter_context(patch.object(build, "stage_prisma_sources"))
            stack.enter_context(patch.object(build, "prepare_windows_host", side_effect=record_path))
            stack.enter_context(patch.object(build, "seal", return_value=("digest", [])))
            stack.enter_context(patch.object(dev_desktop, "_has_command", return_value=True))
            dev_desktop.assemble_dev_payload(worktree, self.root / "state", base_cache, "windows-x64", merged)
            self.assertEqual(os.environ["PATH"], "/original")
        self.assertEqual(observed, {"prepare_windows_host": "/vs/bin"})


class RuntimeCacheTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.worktree = self.root / "worktree"
        self.packaging = self.worktree / "desktop" / "packaging"
        self.write_packaging()

    def write_packaging(self) -> None:
        write_file(self.packaging / "sources.json", json.dumps({"common": {"index": "a"}, "linux-x64": {"url": "x"}}))
        write_file(self.packaging / "locks" / "linux-x64.txt", "pkg==1.0\n")
        write_file(self.packaging / "locks" / "cuda" / "linux-x64.txt", "torch==2.0\n")
        for name in dev_desktop.PACKAGING_SOURCES:
            write_file(self.packaging / name, f"# {name}\n")

    def key(self, runtime: str = "cpu") -> str:
        with patch.object(dev_desktop, "_command_output", return_value=b"uv 0.14.0"):
            return dev_desktop.runtime_cache_key(self.worktree, "linux-x64", runtime, {})

    def test_key_is_stable_for_identical_inputs(self) -> None:
        self.assertEqual(self.key(), self.key())

    def test_key_changes_when_sources_change(self) -> None:
        before = self.key()
        write_file(self.packaging / "sources.json", json.dumps({"common": {"index": "b"}, "linux-x64": {"url": "x"}}))
        self.assertNotEqual(self.key(), before)

    def test_key_changes_when_lockfile_changes(self) -> None:
        before = self.key()
        write_file(self.packaging / "locks" / "linux-x64.txt", "pkg==2.0\n")
        self.assertNotEqual(self.key(), before)

    def test_cuda_key_follows_the_cuda_lock_only(self) -> None:
        cpu_before, cuda_before = self.key("cpu"), self.key("cuda")
        self.assertNotEqual(cpu_before, cuda_before)
        write_file(self.packaging / "locks" / "cuda" / "linux-x64.txt", "torch==3.0\n")
        self.assertEqual(self.key("cpu"), cpu_before)
        self.assertNotEqual(self.key("cuda"), cuda_before)

    def test_matching_complete_runtime_is_reused(self) -> None:
        state_root = self.root / "state"
        final = state_root / "cache" / f"runtime-linux-x64-cpu-{'f' * 16}"
        write_file(final / COMPLETE_MARKER, "f" * 64)
        with patch.object(dev_desktop, "runtime_cache_key", return_value="f" * 64), patch.object(dev_desktop, "_populate_base_runtime") as populate:
            result = dev_desktop.ensure_base_runtime(self.worktree, state_root, "linux-x64", "cpu", {})
        self.assertEqual(result, final)
        populate.assert_not_called()

    def test_cache_hit_refreshes_recency_and_sweeps_stale_temporaries(self) -> None:
        state_root = self.root / "state"
        cache = state_root / "cache"
        final = cache / f"runtime-linux-x64-cpu-{'f' * 16}"
        marker = write_file(final / COMPLETE_MARKER, "f" * 64)
        os.utime(marker, (1_000_000_000, 1_000_000_000))
        write_file(cache / ".tmp-runtime-linux-x64-cpu-0000000000000000-123" / "partial.bin", "x")
        write_file(cache / ".tmp-work-runtime-linux-x64-cpu-0000000000000000-123" / "partial.bin", "x")
        with patch.object(dev_desktop, "runtime_cache_key", return_value="f" * 64), patch.object(dev_desktop, "_populate_base_runtime") as populate:
            result = dev_desktop.ensure_base_runtime(self.worktree, state_root, "linux-x64", "cpu", {})
        self.assertEqual(result, final)
        populate.assert_not_called()
        self.assertGreater(marker.stat().st_mtime, 1_000_000_000)
        self.assertEqual(sorted(path.name for path in cache.iterdir()), [final.name])

    def test_pruning_keeps_the_two_newest_complete_runtimes(self) -> None:
        cache = self.root / "cache"
        base_time = 1_700_000_000
        for index in range(4):
            marker = write_file(cache / f"runtime-linux-x64-cpu-{index:016x}" / COMPLETE_MARKER, str(index))
            os.utime(marker, (base_time + index, base_time + index))
        incomplete_name = "runtime-linux-x64-cpu-incomplete"
        (cache / incomplete_name).mkdir()
        cuda_name = f"runtime-linux-x64-cuda-{'0' * 16}"
        write_file(cache / cuda_name / COMPLETE_MARKER, "cuda")

        dev_desktop.prune_runtime_caches(cache, "linux-x64", "cpu")

        expected = sorted([f"runtime-linux-x64-cpu-{index:016x}" for index in (2, 3)] + [incomplete_name, cuda_name])
        self.assertEqual(sorted(path.name for path in cache.iterdir()), expected)


class OverlayAndEnvironmentTests(TempDirTestCase):
    def test_windows_and_linux_overlays_rename_only_the_product(self) -> None:
        for target in ("windows-x64", "linux-x64"):
            with self.subTest(target=target):
                overlay = dev_desktop.write_tauri_overlay(self.root / f"overlay-{target}.json", target, self.root / "payload", {})
                data = json.loads(overlay.read_text(encoding="utf-8"))
                self.assertEqual(data, {"productName": "Ragtime_dev", "identifier": "com.ragtime.desktop.dev"})
                self.assertNotIn("bundle", data)

    def test_identical_overlay_is_not_rewritten(self) -> None:
        overlay = dev_desktop.write_tauri_overlay(self.root / "overlay.json", "linux-x64", self.root / "payload", {})
        os.utime(overlay, (1_000_000_000, 1_000_000_000))
        before = overlay.stat().st_mtime_ns
        dev_desktop.write_tauri_overlay(self.root / "overlay.json", "linux-x64", self.root / "payload", {})
        self.assertEqual(overlay.stat().st_mtime_ns, before)

    def test_macos_overlay_carries_resources_and_signing_identity(self) -> None:
        payload = self.root / "payload"
        overlay = dev_desktop.write_tauri_overlay(self.root / "macos.json", "macos-arm64", payload, {})
        bundle = json.loads(overlay.read_text(encoding="utf-8"))["bundle"]
        self.assertEqual(bundle["resources"], {f"{payload}/": "payload/"})
        self.assertEqual(bundle["macOS"]["signingIdentity"], "-")

        identity = "Developer ID Application: Example (TEAM)"
        signed = dev_desktop.write_tauri_overlay(self.root / "signed.json", "macos-arm64", payload, {"RAGTIME_DEV_MACOS_SIGNING_IDENTITY": identity})
        signed_bundle = json.loads(signed.read_text(encoding="utf-8"))["bundle"]
        self.assertEqual(signed_bundle["macOS"]["signingIdentity"], identity)

    def test_linux_build_environment_scrubs_updater_and_sets_build_keys(self) -> None:
        state_root = self.root / "state"
        env = {"PATH": "/usr/bin", "RAGTIME_UPDATE_PUBLIC_KEY": "key", "RAGTIME_UPDATE_FEED": "feed"}
        result = dev_desktop.tauri_build_environment(state_root, "linux-x64", "abc", env)
        self.assertNotIn("RAGTIME_UPDATE_PUBLIC_KEY", result)
        self.assertNotIn("RAGTIME_UPDATE_FEED", result)
        self.assertEqual(result["CARGO_TARGET_DIR"], str(state_root / "cargo-target" / "linux-x64"))
        self.assertEqual(result["RAGTIME_PAYLOAD_SHA256"], "abc")
        self.assertEqual(result["CI"], "true")
        self.assertNotIn("MACOSX_DEPLOYMENT_TARGET", result)

    def test_macos_build_environment_scrubs_apple_and_pins_deployment_target(self) -> None:
        env = {
            "PATH": "/usr/bin",
            "APPLE_ID": "person@example.com",
            "APPLE_TEAM_ID": "TEAM",
            "TAURI_BUNDLER_DMG_IGNORE_CI": "true",
            "RAGTIME_UPDATE_FEED": "feed",
        }
        result = dev_desktop.tauri_build_environment(self.root / "state", "macos-arm64", "abc", env)
        self.assertFalse([key for key in result if key.startswith("APPLE_")])
        self.assertNotIn("TAURI_BUNDLER_DMG_IGNORE_CI", result)
        self.assertNotIn("RAGTIME_UPDATE_FEED", result)
        self.assertEqual(result["MACOSX_DEPLOYMENT_TARGET"], "15.0")
        self.assertEqual(result["CI"], "true")
        self.assertIn("APPLE_ID", env, "the caller's environment must not be mutated")


class StagingTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.state_root = self.root / "state"
        self.payload = self.root / "payload"
        write_file(self.payload / "resources.json", '{"sealed": true}')

    def release_dir(self, target: str) -> Path:
        return dev_desktop.cargo_target_dir(self.state_root, target) / "release"

    def test_macos_app_moves_out_of_cargo_output_and_verifies_seal(self) -> None:
        bundle = self.release_dir("macos-arm64") / "bundle" / "macos" / "Ragtime_dev.app"
        write_file(bundle / "Contents" / "Resources" / "payload" / "resources.json", '{"sealed": true}')
        with patch.object(dev_desktop.subprocess, "run") as run:
            next_app = dev_desktop.stage_built_app(self.state_root, "macos-arm64", self.payload)
        staged = next_app / "Ragtime_dev.app"
        self.assertTrue((staged / "Contents" / "Resources" / "payload" / "resources.json").is_file())
        self.assertFalse(bundle.exists(), "the bundle must not be duplicated in Cargo output")
        run.assert_called_once_with(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(staged)], check=True)

    def test_macos_app_with_a_different_seal_is_refused(self) -> None:
        write_file(self.release_dir("macos-arm64") / "bundle" / "macos" / "Ragtime_dev.app" / "Contents" / "Resources" / "payload" / "resources.json", "{}")
        with patch.object(dev_desktop.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "sealed payload"):
                dev_desktop.stage_built_app(self.state_root, "macos-arm64", self.payload)
        run.assert_not_called()

    def test_windows_app_stages_executable_and_payload(self) -> None:
        write_file(self.release_dir("windows-x64") / "ragtime-desktop.exe", "exe")
        next_app = dev_desktop.stage_built_app(self.state_root, "windows-x64", self.payload)
        self.assertEqual((next_app / "Ragtime_dev.exe").read_text(encoding="utf-8"), "exe")
        self.assertTrue((next_app / "payload" / "resources.json").is_file())
        self.assertFalse(self.payload.exists())

    def test_linux_app_stages_launcher_and_resolvable_payload(self) -> None:
        write_file(self.release_dir("linux-x64") / "ragtime-desktop", "elf")
        next_app = dev_desktop.stage_built_app(self.state_root, "linux-x64", self.payload)
        launcher = next_app / "bin" / "Ragtime_dev"
        self.assertTrue(os.access(launcher, os.X_OK))
        self.assertTrue((launcher.parent / "../lib/Ragtime_dev/payload/resources.json").resolve().is_file())


class SwapTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.app_dir = self.root / "state" / "app" / "linux-x64"
        self.next_app = self.root / "state" / "staging" / "linux-x64" / "app-next"
        write_file(self.app_dir / "old.txt", "old")
        write_file(self.next_app / "new.txt", "new")

    def test_swap_replaces_the_existing_app(self) -> None:
        dev_desktop.swap_app_directory(self.next_app, self.app_dir)
        self.assertEqual((self.app_dir / "new.txt").read_text(encoding="utf-8"), "new")
        self.assertFalse((self.app_dir / "old.txt").exists())
        self.assertFalse((self.app_dir.parent / ".old-linux-x64").exists())
        self.assertFalse(self.next_app.exists())

    def test_failed_rename_in_rolls_the_previous_app_back(self) -> None:
        real_rename = dev_desktop._rename_with_retry
        calls: list[Path] = []

        def fail_rename_in(source: Path, destination: Path) -> None:
            calls.append(destination)
            if len(calls) == 2:
                raise OSError("rename-in failed")
            real_rename(source, destination)

        with patch.object(dev_desktop, "_rename_with_retry", side_effect=fail_rename_in):
            with self.assertRaisesRegex(OSError, "rename-in failed"):
                dev_desktop.swap_app_directory(self.next_app, self.app_dir)
        self.assertEqual((self.app_dir / "old.txt").read_text(encoding="utf-8"), "old")
        self.assertTrue((self.next_app / "new.txt").is_file())


class DetachedLaunchTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.app_dir = self.root / "app" / "target"

    def test_macos_launch_uses_open(self) -> None:
        with patch.object(dev_desktop.subprocess, "run") as run:
            dev_desktop.launch_dev_app("macos-arm64", self.app_dir, {})
        run.assert_called_once_with(["open", str((self.app_dir / "Ragtime_dev.app").resolve())], check=True)

    def test_windows_launch_is_detached(self) -> None:
        with patch.object(dev_desktop.subprocess, "Popen") as popen:
            dev_desktop.launch_dev_app("windows-x64", self.app_dir, {"PATH": "x"})
        args, kwargs = popen.call_args
        self.assertEqual(args[0], [str(self.app_dir / "Ragtime_dev.exe")])
        self.assertEqual(kwargs["creationflags"], WIN32_DETACHED_FLAGS)

    def test_linux_launch_with_x_display_starts_a_new_session(self) -> None:
        with patch.object(dev_desktop.subprocess, "Popen") as popen:
            dev_desktop.launch_dev_app("linux-x64", self.app_dir, {"DISPLAY": ":0"})
        args, kwargs = popen.call_args
        self.assertEqual(args[0], [str(self.app_dir / "bin" / "Ragtime_dev")])
        self.assertTrue(kwargs["start_new_session"])

    def test_linux_launch_detaches_stdio_from_the_launching_terminal(self) -> None:
        with patch.object(dev_desktop.subprocess, "Popen") as popen:
            dev_desktop.launch_dev_app("linux-x64", self.app_dir, {"DISPLAY": ":0"})
        kwargs = popen.call_args.kwargs
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        self.assertTrue(kwargs["close_fds"])
        self.assertTrue(kwargs["start_new_session"])

    def test_linux_launch_with_wayland_display_starts_a_new_session(self) -> None:
        with patch.object(dev_desktop.subprocess, "Popen") as popen:
            dev_desktop.launch_dev_app("linux-x64", self.app_dir, {"WAYLAND_DISPLAY": "wayland-0"})
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_linux_launch_without_display_is_skipped(self) -> None:
        with patch.object(dev_desktop.subprocess, "Popen") as popen:
            dev_desktop.launch_dev_app("linux-x64", self.app_dir, {})
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
