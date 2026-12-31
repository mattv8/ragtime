import asyncio
import importlib.util
import os
import secrets
import tempfile
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

from ragtime import desktop_migrations
from ragtime import desktop_storage as storage


def _load_safe_recorded_error() -> Callable[[object], str]:
    spec = importlib.util.spec_from_file_location("_desktop_ci_startup", Path(__file__).with_name("test_desktop_ci_startup.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load test_desktop_ci_startup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(Callable[[object], str], module._safe_recorded_error)


_safe_recorded_error = _load_safe_recorded_error()

_NEEDS_ORDINARY_USER = unittest.skipIf(os.name == "posix" and os.geteuid() == 0, "Desktop storage refuses root")


class LedgerTests(unittest.TestCase):
    def test_ledger_must_be_an_intact_prefix_of_the_packaged_migrations(self) -> None:
        from ragtime.desktop_storage import verify_ledger

        known = {"first": "a", "next": "b"}
        self.assertEqual(verify_ledger(known, []), ("first", "next"))
        self.assertEqual(verify_ledger(known, [("first", "a", True)]), ("next",))
        for existing in ([("other", "x", True)], [("next", "b", True)], [("first", "a", False)], [("first", "edited", True)]):
            with self.subTest(existing=existing), self.assertRaises(desktop_migrations.DesktopMigrationError):
                verify_ledger(known, existing)


class ShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def test_root_is_refused_before_any_change(self) -> None:
        from unittest.mock import patch

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "stable"
            with (
                patch.object(os, "name", "posix"),
                patch.object(os, "geteuid", return_value=0, create=True),
                self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "^Desktop storage cannot run as root$"),
            ):
                async with storage.open_desktop_session(profile, profile.parent, "x" * 32):
                    self.fail("opened storage as root")
            self.assertEqual(list(Path(directory).iterdir()), [])

    @_NEEDS_ORDINARY_USER
    async def test_unlistable_generations_does_not_publish_a_new_copy(self) -> None:
        from unittest.mock import patch

        from ragtime import desktop_generations as generations
        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "postgres").mkdir()
            (root / "postgres/PG_VERSION").write_text("18")
            candidate = generations.prepare_upgrade(root, "2")
            generations.activate_upgrade(root, candidate)
            before = (root / "upgrade.json").read_bytes()
            listing = Path.iterdir

            def unlistable(path: Path):
                if path == root / "generations":
                    raise PermissionError
                return listing(path)

            with (
                patch.object(Path, "iterdir", unlistable),
                patch.object(storage, "_migration_checksums", return_value={}),
                patch.object(storage, "prepare_upgrade", side_effect=AssertionError("copy reached")),
                self.assertRaisesRegex(storage.DesktopMigrationError, "still closing"),
            ):
                async with storage.open_desktop_session(root, root, "x" * 32):
                    self.fail()
            self.assertEqual((root / "upgrade.json").read_bytes(), before)

    @_NEEDS_ORDINARY_USER
    async def test_discovery_is_interruptible_and_bounded(self) -> None:
        import asyncio
        import time
        from unittest.mock import patch

        from ragtime import desktop_storage as storage

        def slow(profile: Path) -> set[tuple[int, int]]:
            time.sleep(0.5)
            return set()

        with tempfile.TemporaryDirectory() as directory, patch.object(storage, "_profile_clusters", slow), patch.object(storage, "_LEFTOVER_TIMEOUT", 0.25):
            root = Path(directory)
            stop = asyncio.Event()
            asyncio.get_running_loop().call_later(0.01, stop.set)
            started = time.monotonic()
            with self.assertRaises(storage.ParentStopped):
                async with storage.open_desktop_session(root, root, "x" * 32, stop=stop):
                    self.fail()
            self.assertLess(time.monotonic() - started, 0.3)

    @_NEEDS_ORDINARY_USER
    async def test_incomplete_discovery_cannot_admit_copy(self) -> None:
        from unittest.mock import patch

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "postgres").mkdir()
            (root / "postgres/PG_VERSION").write_text("18")
            for result in (PermissionError(), set[tuple[int, int]]()):
                with (
                    self.subTest(result=result),
                    patch.object(storage, "_profile_clusters", side_effect=[result]),
                    patch.object(storage, "_migration_checksums", return_value={}),
                    patch.object(storage, "prepare_upgrade", side_effect=AssertionError("copy reached")),
                    self.assertRaisesRegex(storage.DesktopMigrationError, "still closing"),
                ):
                    async with storage.open_desktop_session(root, root, "x" * 32):
                        self.fail()
                self.assertFalse((root / "upgrade.json").exists())

    @_NEEDS_ORDINARY_USER
    async def test_foreign_workspace_blocks_launch_and_upgrade(self) -> None:
        import hashlib
        from unittest.mock import patch

        from ragtime import desktop_generations as generations
        from ragtime import desktop_recovery as recovery
        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "postgres").mkdir()
            (root / "postgres/PG_VERSION").write_text("18")
            generations.record_first_install(root, "1", hashlib.sha256().hexdigest())
            transfer = recovery.Publication(root)
            transfer.work.rename(root / "displaced")
            transfer.work.mkdir(mode=0o700)
            before = (root / "upgrade.json").read_bytes()
            for version in ("1", "2"):
                with (
                    self.subTest(version=version),
                    patch.dict(os.environ, RAGTIME_DESKTOP_VERSION=version),
                    patch.object(storage, "_migration_checksums", return_value={}),
                    patch.object(storage, "prepare_upgrade", side_effect=AssertionError("copy reached")),
                    patch.object(storage._Cluster, "start", side_effect=AssertionError("launch reached")),
                    self.assertRaisesRegex(storage.DesktopMigrationError, "interrupted desktop transfer"),
                ):
                    async with storage.open_desktop_session(root, root, "x" * 32):
                        self.fail()
                self.assertEqual((root / "upgrade.json").read_bytes(), before)
            with self.assertRaisesRegex(storage.DesktopMigrationError, "interrupted desktop transfer"):
                generations.prepare_upgrade(root, "2")

    def test_matching_staged_upgrade_survives_inconclusive_scan(self) -> None:
        from dataclasses import asdict, replace
        from unittest.mock import patch

        from ragtime import desktop_generations as generations
        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "postgres").mkdir()
            (root / "postgres/PG_VERSION").write_text("18")
            candidate = generations.prepare_upgrade(root, "2")
            record = generations._pending(root, candidate)
            generations._publish(root / "upgrade.json", asdict(replace(record, state="staged")))
            with patch.object(storage, "_migration_checksums", return_value={}), patch.object(storage, "prepare_upgrade") as copy:
                self.assertEqual(storage._boot_target(root, root, "2", set())[:2], (candidate, "upgrade"))
                copy.assert_not_called()

    def test_blocked_scan_cannot_hold_service_process_open(self) -> None:
        import subprocess
        import sys

        for stage in ("start", "stop", "children"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), directory, stage], capture_output=True, text=True, timeout=4)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("scan bounded", result.stdout)

    async def test_denied_process_iterator_defers_to_postgres_but_never_confirms_shutdown(self) -> None:
        from unittest.mock import Mock, patch

        import psutil

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster = storage._Cluster(root, root, "x" * 32)
            child = Mock(pid=123, returncode=None, poll=Mock(return_value=None))
            (root / "postmaster.pid").write_bytes(b"123\ncluster\n0\n5432\n\n\n\nready\n")
            with (
                patch.object(psutil, "process_iter", side_effect=psutil.AccessDenied()),
                patch.object(storage, "_certificate"),
                patch.object(storage, "_free_port", return_value=5432),
                patch.object(storage.subprocess, "Popen", return_value=child),
            ):
                self.assertEqual(await cluster.start(), (child, 5432))
                child.returncode = child.poll.return_value = -9
                with self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "processes did not exit"):
                    await cluster.stop(child)

    async def test_port_retry_rechecks_the_previous_attempt_for_leftovers(self) -> None:
        from unittest.mock import Mock, patch

        import psutil

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster = storage._Cluster(root, root, "x" * 32)
            binary = Path(cluster.binary("postgres"))
            binary.parent.mkdir(parents=True)
            binary.touch()
            backend = Mock(info={"name": binary.name}, is_running=Mock(return_value=True))
            backend.username.return_value = psutil.Process().username()
            backend.exe.return_value = str(binary)
            backend.cwd.return_value = str(root)
            with (
                patch.object(psutil, "process_iter", side_effect=[[], [backend]]),
                patch.object(storage, "_certificate"),
                patch.object(storage, "_LEFTOVER_TIMEOUT", 1),
                patch.object(storage.subprocess, "Popen", return_value=Mock(poll=Mock(return_value=1))) as launch,
                self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "still closing"),
            ):
                await cluster.start()
            launch.assert_called_once()
            backend.kill.assert_not_called()

    @_NEEDS_ORDINARY_USER
    async def test_profile_wait_covers_bootstrap_and_abandoned_generation_without_following_links(self) -> None:
        from unittest.mock import Mock, patch

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / "stable"
            binary = Path(storage._Cluster(root, base, "").binary("postgres"))
            binary.parent.mkdir(parents=True)
            binary.touch()
            backend = Mock(info={"name": binary.name}, is_running=Mock(return_value=True))
            backend.username.return_value = storage.psutil.Process().username()
            backend.exe.return_value = str(binary)
            candidate = root / "generations" / ("a" * 32) / "postgres"
            bootstrap = root / ".bootstrap-fixture"
            candidate.mkdir(parents=True)
            bootstrap.mkdir()
            with (
                patch.object(storage.psutil, "process_iter", return_value=[backend]) as scan,
                patch.object(storage, "_LEFTOVER_TIMEOUT", 1),
                patch.object(storage, "_boot_target", side_effect=ValueError("reached boot")) as boot,
            ):
                for path in (candidate, bootstrap):
                    backend.cwd.return_value = str(path)
                    with self.subTest(path=path), self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "still closing"):
                        async with storage.open_desktop_session(root, base, "x" * 32):
                            self.fail("opened a profile with a live backend")
                boot.assert_not_called()
                self.assertEqual(scan.call_count, 2)
                if os.name == "posix":
                    foreign = base / "foreign"
                    foreign.mkdir()
                    (root / "postgres").symlink_to(foreign)
                    (root / ".bootstrap-link").symlink_to(foreign)
                    (root / "generations/linked").symlink_to(base)
                    (base / "postgres").symlink_to(foreign)
                    backend.cwd.return_value = str(foreign)
                    with self.assertRaisesRegex(ValueError, "reached boot"):
                        async with storage.open_desktop_session(root, base, "x" * 32):
                            self.fail("unexpected session")
            backend.send_signal.assert_not_called()
            backend.kill.assert_not_called()

    async def test_unreaped_windows_helper_prevents_clean_success(self) -> None:
        import asyncio
        from unittest.mock import Mock, patch

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster = storage._Cluster(root, root, "x" * 32)
            (root / "postmaster.pid").write_bytes(b"123\n")
            child = Mock(pid=123, returncode=None)
            child.poll.side_effect = lambda: child.returncode
            helper = Mock(poll=Mock(return_value=None))
            helper.kill.side_effect = OSError()
            asyncio.get_running_loop().call_later(0.04, setattr, child, "returncode", 0)
            with (
                patch.object(storage.sys, "platform", "win32"),
                patch.object(storage, "_POLL", 0.005),
                patch.object(storage, "_HELPER_TIMEOUT", 0.01),
                patch.object(storage, "_FAST_STOP", 0.1),
                patch.object(storage.subprocess, "Popen", return_value=helper),
                self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "processes did not exit"),
            ):
                await cluster.stop(child)
            self.assertEqual(child.poll(), 0)
            helper.kill.assert_called_once()
            child.kill.assert_not_called()

    async def test_windows_initdb_receives_canonical_comspec_and_private_temp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            cluster = storage._Cluster(base / "postgres", base, "x" * 32)
            fake_process = Mock(returncode=0, wait=AsyncMock(return_value=0))

            with (
                patch.object(storage.sys, "platform", "win32"),
                patch.dict(os.environ, {"SystemRoot": r"C:\Windows", "RAGTIME_DESKTOP_VERSION": "0.1.0"}, clear=True),
                patch.object(storage.asyncio, "create_subprocess_exec", AsyncMock(return_value=fake_process)) as spawn,
            ):
                await cluster.initialize()
            assert spawn.await_args is not None
            args, kwargs = spawn.await_args
            self.assertTrue(args[0].endswith("initdb.exe"))
            env = kwargs["env"]
            self.assertEqual(env["COMSPEC"], r"C:\Windows\System32\cmd.exe")
            self.assertEqual(env["TEMP"], env["TMP"])
            self.assertEqual(Path(env["TEMP"]).parent, base)

            with (
                patch.object(storage.sys, "platform", "win32"),
                patch.dict(
                    os.environ,
                    {"SYSTEMROOT": "C:\\Windows\\", "ComSpec": r"C:\Other\cmd.exe;", "TEMP": r"D:\work\tmp", "TMP": r"D:\work\tmp"},
                    clear=True,
                ),
                patch.object(storage.asyncio, "create_subprocess_exec", AsyncMock(return_value=fake_process)) as spawn,
            ):
                await cluster.initialize()
            assert spawn.await_args is not None
            env = spawn.await_args.kwargs["env"]
            self.assertNotIn("ComSpec", env)
            self.assertEqual(env["COMSPEC"], r"C:\Windows\System32\cmd.exe")
            self.assertEqual(env["TEMP"], r"D:\work\tmp")
            self.assertEqual(env["TMP"], r"D:\work\tmp")

            with (
                patch.object(storage.sys, "platform", "linux"),
                patch.object(storage.asyncio, "create_subprocess_exec", AsyncMock(return_value=fake_process)) as spawn,
            ):
                await cluster.initialize()
            assert spawn.await_args is not None
            self.assertIsNone(spawn.await_args.kwargs["env"])

    async def test_windows_postmaster_and_pg_ctl_receive_canonical_comspec_and_private_temp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            data = base / "postgres"
            data.mkdir()
            cluster = storage._Cluster(data, base, "x" * 32)
            child = Mock(pid=123, returncode=None, poll=Mock(return_value=None))
            helper = Mock(returncode=0, poll=Mock(return_value=0))
            (data / "postmaster.pid").write_bytes(b"123\ncluster\n0\n5432\n\n\n\nready\n")

            with (
                patch.object(storage.sys, "platform", "win32"),
                patch.dict(os.environ, {"SystemRoot": r"C:\Windows", "RAGTIME_DESKTOP_VERSION": "0.1.0"}, clear=True),
                patch.object(storage.psutil, "process_iter", return_value=[]),
                patch.object(storage, "_certificate"),
                patch.object(storage, "_free_port", return_value=5432),
                patch.object(storage.subprocess, "Popen", return_value=child) as spawn,
            ):
                self.assertEqual(await cluster.start(), (child, 5432))
            assert spawn.call_args is not None
            args, kwargs = spawn.call_args
            self.assertTrue(args[0][0].endswith("postgres.exe"))
            self.assertEqual(kwargs["stderr"], asyncio.subprocess.DEVNULL)
            env = kwargs["env"]
            self.assertEqual(env["COMSPEC"], r"C:\Windows\System32\cmd.exe")
            self.assertEqual(env["TEMP"], str(base))
            self.assertEqual(env["TMP"], str(base))

            with (
                patch.object(storage.sys, "platform", "win32"),
                patch.dict(os.environ, {"SystemRoot": r"C:\Windows", "RAGTIME_DESKTOP_VERSION": "0.1.0"}, clear=True),
                patch.object(storage.subprocess, "Popen", return_value=helper) as spawn,
            ):
                self.assertTrue(await cluster._signal(child, "INT", time.monotonic() + 5))
            assert spawn.call_args is not None
            args, kwargs = spawn.call_args
            self.assertTrue(args[0][0].endswith("pg_ctl.exe"))
            env = kwargs["env"]
            self.assertEqual(env["COMSPEC"], r"C:\Windows\System32\cmd.exe")
            self.assertEqual(env["TEMP"], str(base))
            self.assertEqual(env["TMP"], str(base))

            with (
                patch.object(storage.sys, "platform", "linux"),
                patch.object(storage.psutil, "process_iter", return_value=[]),
                patch.object(storage, "_certificate"),
                patch.object(storage, "_free_port", return_value=5432),
                patch.object(storage.subprocess, "Popen", return_value=child) as spawn,
            ):
                self.assertEqual(await cluster.start(), (child, 5432))
                self.assertIsNone(storage._postgres_environment(base))
            assert spawn.call_args is not None
            self.assertIsNone(spawn.call_args.kwargs["env"])

    async def test_start_failure_classifies_final_attempt_stderr_without_leaking_paths_or_secrets(self) -> None:
        secret = secrets.token_urlsafe(32)
        seen_stderr: list[int] = []

        def fake_popen(args: list[str], **kwargs: object) -> Mock:
            stderr = kwargs["stderr"]
            assert isinstance(stderr, int)
            seen_stderr.append(stderr)
            if len(seen_stderr) == 3:
                payload = f'FATAL:  "D:\\rtci_secret\\pg\\bin\\postgres.exe": could not locate matching postgres executable\r\nsecret={secret}\r\n'
                os.write(stderr, payload.encode("utf-8"))
            return Mock(pid=123 + len(seen_stderr), returncode=1, poll=Mock(return_value=1))

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            data = base / "postgres"
            data.mkdir()
            cluster = storage._Cluster(data, base, "x" * 32)
            with (
                patch.object(storage.psutil, "process_iter", return_value=[]),
                patch.object(storage, "_certificate"),
                patch.object(storage, "_free_port", return_value=5432),
                patch.object(storage.subprocess, "Popen", side_effect=fake_popen),
                self.assertRaises(desktop_migrations.DesktopMigrationError) as caught,
            ):
                await cluster.start()

        self.assertEqual(len(seen_stderr), 3)
        self.assertEqual(seen_stderr[:2], [asyncio.subprocess.DEVNULL, asyncio.subprocess.DEVNULL])
        self.assertGreaterEqual(seen_stderr[2], 0)
        message = str(caught.exception)
        self.assertEqual(message, "Could not start the private PostgreSQL service - exec_lookup, exit 1")
        self.assertNotIn("rtci_secret", message)
        self.assertNotIn("D:\\", message)
        self.assertNotIn(secret, message)
        self.assertEqual(_safe_recorded_error(message), message)

        samples: list[tuple[bytes, int | None, str]] = [
            (b"FATAL: could not load private key file", 1, "tls, exit 1"),
            (b"FATAL: could not create any TCP/IP sockets", 1, "listen_socket, exit 1"),
            (b"FATAL: could not create shared memory segment", 1, "shared_memory, exit 1"),
            (b'FATAL: could not open file "pg_hba.conf"', 1, "hba, exit 1"),
            (b'FATAL: lock file "postmaster.pid" already exists', 1, "lock_file, exit 1"),
            (b'FATAL: data directory "D:\\secret" does not exist', 1, "data_dir, exit 1"),
            (b'FATAL: invalid value for parameter "TimeZone"', 1, "timezone, exit 1"),
            (b"FATAL: invalid locale settings", 1, "locale, exit 1"),
            (b'FATAL: unrecognized configuration parameter "foo"', 1, "config, exit 1"),
            (b"FATAL: execution of PostgreSQL by a user with administrative permissions is not permitted", 1, "admin_refused, exit 1"),
            (b"FATAL: could not find share directory", 1, "pkglib_missing, exit 1"),
            (b"some other unexpected failure D:\\secret", 3221225781, "unclassified_stderr, exit 3221225781"),
            (b"", None, "no_stderr, exit unknown"),
        ]
        for raw, code, expected in samples:
            with self.subTest(expected=expected):
                detail = storage._classify_postgres_failure(raw, code)
                self.assertEqual(detail, expected)
                rendered = f"Could not start the private PostgreSQL service - {detail}"
                self.assertEqual(_safe_recorded_error(rendered), rendered)

    async def test_unreadable_live_backend_is_waited_for_only_at_stop(self) -> None:
        import time
        from unittest.mock import Mock, patch

        from ragtime import desktop_storage as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster = storage._Cluster(root, root, "x" * 32)
            exe = Path(cluster.binary("postgres"))
            exe.parent.mkdir(parents=True)
            exe.touch()
            candidate = Mock(info={"name": exe.name}, is_running=Mock(return_value=True))
            candidate.username.return_value = storage.psutil.Process().username()
            candidate.exe.return_value = str(exe)
            candidate.cwd.side_effect = FileNotFoundError
            child = Mock(pid=123, returncode=None, poll=Mock(return_value=None))
            (root / "postmaster.pid").write_bytes(b"123\ncluster\n0\n5432\n\n\n\nready\n")
            with (
                patch.object(storage.psutil, "process_iter", return_value=[candidate]),
                patch.object(storage, "_certificate"),
                patch.object(storage, "_free_port", return_value=5432),
                patch.object(storage.subprocess, "Popen", return_value=child),
                patch.object(storage, "_REAP_TIMEOUT", 0.05),
            ):
                self.assertEqual(await cluster.start(), (child, 5432))
                child.returncode = child.poll.return_value = -9
                started = time.monotonic()
                with self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "processes did not exit"):
                    await cluster.stop(child)
                self.assertGreaterEqual(time.monotonic() - started, storage._REAP_TIMEOUT)
            candidate.kill.assert_not_called()
            candidate.send_signal.assert_not_called()


async def _blocked_scan(root: Path, stage: str) -> None:
    def block(*args: object, **kwargs: object) -> None:
        time.sleep(30)

    cluster = storage._Cluster(root, root, "x" * 32)
    child = Mock(pid=123, returncode=-9, poll=Mock(return_value=-9))
    with (
        patch.object(storage.psutil, "process_iter", side_effect=block if stage != "children" else lambda *args: []),
        patch.object(storage.psutil.Process, "children", block),
        patch.object(storage, "_certificate"),
        patch.object(storage, "_LEFTOVER_TIMEOUT", 0.05),
        patch.object(storage, "_REAP_TIMEOUT", 0.05),
        patch.object(storage, "_FAST_STOP", 0.01),
        patch.object(storage, "_IMMEDIATE_STOP", 0.1),
        patch.object(storage.subprocess, "Popen", return_value=child) as launch,
    ):
        if stage == "children":
            child.pid = os.getpid()
            child.returncode = None
            child.poll.side_effect = lambda: child.returncode
            child.kill.side_effect = lambda: setattr(child, "returncode", -9)
        started = time.monotonic()
        try:
            if stage == "start":
                await cluster.start()
            else:
                await cluster.stop(child)
        except desktop_migrations.DesktopMigrationError as error:
            if stage == "start":
                assert launch.call_count == 3
            else:
                assert "processes did not exit" in str(error)
        else:
            raise AssertionError("missing failure")
        assert time.monotonic() - started < 1.5
        print("scan bounded")


if __name__ == "__main__":
    import asyncio
    import sys

    asyncio.run(_blocked_scan(Path(sys.argv[1]), sys.argv[2]))


def _admin_url(root: Path, payload: Path, secret: str, session_url: str) -> str:
    cluster = storage._Cluster(root, payload, secret)
    cluster.directory = root / "postgres"
    return cluster.url(urlsplit(session_url).port or 0, storage._ADMIN)


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires a disposable local desktop payload")
class DesktopStorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_verify_probes_verified_models_locking_read_privilege(self) -> None:
        import psycopg

        from ragtime import desktop_storage as storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory).resolve() / "stable"
            async with storage.open_desktop_session(profile, payload, secret) as session:
                cluster = storage._Cluster(profile, payload, secret)
                cluster.directory = profile / "postgres"
                port = urlsplit(session.url).port
                self.assertIsNotNone(port)
                assert port is not None
                with psycopg.connect(cluster.url(port, storage._OWNER), autocommit=True) as db:
                    db.execute("REVOKE UPDATE ON desktop_verified_models FROM ragtime_app")
                with self.assertRaises(psycopg.errors.InsufficientPrivilege):
                    cluster.verify(port)

    async def test_inconclusive_scan_refuses_upgrade_without_journal_changes(self) -> None:
        from unittest.mock import Mock, patch

        import psutil

        from ragtime import desktop_storage as storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with storage.open_desktop_storage(root, payload, secret):
                    pass
            journal = (root / "upgrade.json").read_bytes()
            binary = Path(storage._Cluster(root, payload, secret).binary("postgres"))
            backend = Mock(info={"name": binary.name}, is_running=Mock(return_value=True))
            backend.username.return_value = psutil.Process().username()
            backend.exe.return_value = str(binary)
            backend.cwd.side_effect = psutil.AccessDenied()
            for scan in (Mock(side_effect=psutil.AccessDenied()), Mock(return_value=[backend])):
                with (
                    self.subTest(scan=scan),
                    patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"),
                    patch.object(psutil, "process_iter", scan),
                    patch.object(storage, "prepare_upgrade", wraps=storage.prepare_upgrade) as copy,
                    self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "still closing"),
                ):
                    async with storage.open_desktop_session(root, payload, secret):
                        self.fail("unverified upgrade")
                copy.assert_not_called()
                self.assertFalse((root / "generations").exists())
                self.assertEqual((root / "upgrade.json").read_bytes(), journal)

    @unittest.skipUnless(os.name == "posix", "Requires a suspended PostgreSQL backend")
    async def test_upgrade_waits_for_old_backend_before_copy(self) -> None:
        await self._upgrade_with_leftover(abandoned=False)

    @unittest.skipUnless(os.name == "posix", "Requires a suspended PostgreSQL backend")
    async def test_upgrade_waits_for_abandoned_generation_backend(self) -> None:
        await self._upgrade_with_leftover(abandoned=True)

    async def _upgrade_with_leftover(self, *, abandoned: bool) -> None:
        import asyncio
        import hashlib
        from unittest.mock import patch

        import psutil
        import psycopg

        from ragtime import desktop_generations as generations
        from ragtime import desktop_storage as storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "missing-data/stable"
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with storage.open_desktop_session(root, payload, secret) as first:
                    self.assertEqual(first.mode, "first")
                    await first.confirm_owner_ready()
            source = root / "postgres"
            if abandoned:
                source = generations.prepare_upgrade(root, "2.0.0")
                generations.abandon_upgrade(root, source)

            def snapshot() -> dict[Path, tuple[int, bytes | None]]:
                return {
                    path.relative_to(root): (path.lstat().st_mode, hashlib.sha256(path.read_bytes()).digest() if path.is_file() else None)
                    for path in (root, *root.rglob("*"))
                }

            cluster = storage._Cluster(source, payload, secret)
            child, port = await cluster.start()
            try:
                with psycopg.connect(cluster.url(port, "ragtime_app"), autocommit=True) as connection:
                    backend = psutil.Process(connection.info.backend_pid)
                    self.assertEqual(backend.ppid(), child.pid)
                    others = [process for process in psutil.Process(child.pid).children() if process.pid != backend.pid]
                    backend.suspend()
                    try:
                        child.kill()
                        child.wait(timeout=5)
                        _, alive = psutil.wait_procs(others, timeout=5)
                        self.assertFalse(alive)
                        before = snapshot()
                        with (
                            patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"),
                            patch.object(storage, "_LEFTOVER_TIMEOUT", 1),
                            patch.object(storage, "_boot_target", wraps=storage._boot_target) as boot,
                            self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "database is still closing"),
                        ):
                            async with storage.open_desktop_session(root, payload, secret):
                                self.fail("Upgraded while a backend was still alive")
                        boot.assert_not_called()
                        self.assertEqual(backend.status(), psutil.STATUS_STOPPED)
                        self.assertEqual(snapshot(), before)
                        with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                            release = asyncio.get_running_loop().call_later(0.3, backend.resume)
                            try:
                                async with storage.open_desktop_session(root, payload, secret) as upgraded:
                                    self.assertFalse(backend.is_running())
                                    self.assertEqual(upgraded.mode, "upgrade")
                                    await upgraded.activate()
                            finally:
                                release.cancel()
                    finally:
                        if backend.is_running():
                            backend.kill()
                            backend.wait(timeout=5)
            finally:
                if child.poll() is None:
                    await cluster.stop(child)

    @unittest.skipUnless(os.name == "posix", "Requires a suspended PostgreSQL backend")
    async def test_quit_reaps_suspended_backend_and_reopens(self) -> None:
        await self._suspended_backend(external=False)

    @unittest.skipUnless(os.name == "posix", "Requires a suspended PostgreSQL backend")
    async def test_orphan_is_detected_after_external_kill(self) -> None:
        await self._suspended_backend(external=True)

    @unittest.skipUnless(os.name == "posix", "Requires a suspended PostgreSQL backend")
    async def test_renamed_cluster_still_detects_orphan_and_retries(self) -> None:
        await self._suspended_backend(external=True, rename=True)

    async def _suspended_backend(self, *, external: bool, rename: bool = False) -> None:
        import asyncio
        import signal
        import time
        from unittest.mock import patch

        import psutil
        import psycopg

        from ragtime import desktop_storage as storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            async with storage.open_desktop_session(root, payload, secret) as initial:
                await initial.confirm_owner_ready()
            cluster = storage._Cluster(root / "postgres", payload, secret)
            child, port = await cluster.start()
            try:
                with psycopg.connect(cluster.url(port, "ragtime_app"), autocommit=True) as connection:
                    backend = psutil.Process(connection.info.backend_pid)
                    self.assertEqual(backend.ppid(), child.pid)
                    self.assertTrue(Path(backend.exe()).samefile(cluster.binary("postgres")))
                    self.assertTrue(Path(backend.cwd()).samefile(cluster.directory))
                    backend.suspend()
                    try:
                        if external:
                            child.kill()
                            child.wait(timeout=5)
                            if rename:
                                cluster.directory.rename(root / "moved")
                                cluster.directory.mkdir()
                        started = time.monotonic()
                        with patch.object(storage, "_FAST_STOP", 0.1), self.assertRaises(desktop_migrations.DesktopMigrationError) as error:
                            await cluster.stop(child)
                        elapsed = time.monotonic() - started
                        print(f"external={external}, exit={child.returncode}, stop={elapsed:.3f}s, backend={backend.is_running()}, error={error.exception}")
                        if external:
                            self.assertIn("processes did not exit", str(error.exception))
                            self.assertTrue(backend.is_running())
                            self.assertGreaterEqual(elapsed, storage._REAP_TIMEOUT)
                            if rename:
                                cluster.directory.rmdir()
                                (root / "moved").rename(cluster.directory)
                            with patch.object(storage, "_LEFTOVER_TIMEOUT", 1), patch.object(storage.subprocess, "Popen") as launch:
                                launch.side_effect = AssertionError("Launched before the prior backend exited")
                                with self.assertRaises(desktop_migrations.DesktopMigrationError) as blocked:
                                    async with storage.open_desktop_session(root, payload, secret):
                                        self.fail("Opened while the previous backend was still frozen")
                                self.assertEqual(str(blocked.exception), "Ragtime's database is still closing. Wait a moment, then select Try again.")
                                stop = asyncio.Event()
                                asyncio.get_running_loop().call_later(0.05, stop.set)
                                with self.assertRaises(storage.ParentStopped):
                                    await cluster.start(stop)
                                launch.assert_not_called()
                            self.assertTrue(backend.is_running())
                            release = asyncio.get_running_loop().call_later(0.3, backend.resume)
                            try:
                                async with storage.open_desktop_session(root, payload, secret) as retry:
                                    self.assertEqual(retry.mode, "ordinary")
                                    self.assertFalse(backend.is_running())
                            finally:
                                release.cancel()
                        else:
                            self.assertNotEqual(child.returncode, -signal.SIGKILL)
                            self.assertFalse(backend.is_running())
                    finally:
                        if backend.is_running():
                            backend.kill()
                            backend.wait(timeout=5)
            finally:
                if child.poll() is None:
                    await cluster.stop(child)
            async with storage.open_desktop_session(root, payload, secret) as reopened:
                self.assertEqual(reopened.mode, "ordinary")

    async def test_another_running_profile_is_not_a_leftover(self) -> None:
        from unittest.mock import patch

        from ragtime import desktop_storage as storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            async with storage.open_desktop_session(root / "one", payload, secrets.token_urlsafe(32)) as first:
                with patch.object(storage, "_LEFTOVER_TIMEOUT", 1):
                    async with storage.open_desktop_session(root / "two", payload, secrets.token_urlsafe(32)) as second:
                        self.assertNotEqual(first._process.pid, second._process.pid)
                self.assertIsNone(first._process.poll())

    @unittest.skipUnless(os.name == "posix", "Requires suspend/resume of a disposable backend")
    async def test_forced_shutdown_waits_for_owned_backend_before_reopen(self) -> None:
        import asyncio
        from unittest.mock import patch

        import psutil
        import psycopg

        from ragtime import desktop_storage as storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            async with storage.open_desktop_session(root, payload, secret) as initial:
                await initial.confirm_owner_ready()
            cluster = storage._Cluster(root / "postgres", payload, secret)
            process, port = await cluster.start()
            try:
                with psycopg.connect(cluster.url(port, "ragtime_app"), autocommit=True) as connection:
                    backend = psutil.Process(connection.info.backend_pid)
                    self.assertEqual(backend.ppid(), process.pid)
                    backend.suspend()
                    with patch.object(storage, "_FAST_STOP", 0.05), patch.object(storage, "_IMMEDIATE_STOP", 0.5):
                        stopping = asyncio.create_task(cluster.stop(process))
                        try:
                            async with asyncio.timeout(4):
                                while process.returncode is None:
                                    await asyncio.sleep(0.02)
                            self.assertEqual(process.returncode, -9)
                            self.assertFalse(stopping.done())
                        finally:
                            backend.resume()
                            with self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "shut down cleanly"):
                                await stopping
                    self.assertFalse(backend.is_running())
            finally:
                if process.poll() is None:
                    await cluster.stop(process)
            async with storage.open_desktop_session(root, payload, secret) as reopened:
                self.assertEqual(reopened.mode, "ordinary")

    async def test_killed_postmaster_recovers_committed_data_and_reopens(self) -> None:
        import psycopg

        from ragtime.desktop_storage import open_desktop_session

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "shut down cleanly"):
                async with open_desktop_session(root, payload, secret) as first:
                    with psycopg.connect(first.url) as db:
                        db.execute("INSERT INTO app_settings(id) VALUES ('durable')")
                    await first.confirm_owner_ready()
                    first._process.kill()
                    self.assertNotEqual(first._process.wait(timeout=5), 0)
            for _ in range(2):
                async with open_desktop_session(root, payload, secret) as reopened:
                    self.assertEqual(reopened.mode, "ordinary")
                    with psycopg.connect(reopened.url) as db:
                        self.assertEqual(db.execute("SELECT id,pg_is_in_recovery() FROM app_settings").fetchall(), [("durable", False)])
                self.assertFalse(list(root.rglob("postmaster.pid")))

    async def test_interrupted_initial_migration_and_owner_setup_resume_only_matching_intent(self) -> None:
        from unittest.mock import patch

        import psycopg

        from ragtime import desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.object(desktop_storage, "record_first_install", side_effect=OSError("record failed")), self.assertRaisesRegex(OSError, "record failed"):
                async with desktop_storage.open_desktop_session(root, payload, secret) as first:
                    await first.confirm_owner_ready()
            self.assertTrue((root / "upgrade.json").is_file())
            async with desktop_storage.open_desktop_session(root, payload, secret) as retry:
                self.assertEqual(retry.mode, "first")
                with psycopg.connect(retry.url) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM users").fetchall(), [(0,)])
                    db.execute("INSERT INTO users(id,username,auth_provider) VALUES ('owner','local:desktop-owner','local')")
                    db.execute("INSERT INTO app_settings(id) VALUES ('default')")
            async with desktop_storage.open_desktop_session(root, payload, secret) as retry:
                self.assertEqual(retry.mode, "first")
                await retry.confirm_owner_ready()
                await retry.confirm_owner_ready()
            async with desktop_storage.open_desktop_session(root, payload, secret) as ordinary:
                self.assertEqual(ordinary.mode, "ordinary")
                with psycopg.connect(ordinary.url) as db:
                    self.assertEqual(db.execute("SELECT id FROM users").fetchall(), [("owner",)])

    async def test_first_setup_cut_off_inside_a_migration_starts_over_and_keeps_the_rest(self) -> None:
        import psycopg

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        migrate = storage.apply_desktop_migrations

        async def cut_off(engine: Path, schema: Path, url: str) -> tuple[str, ...]:
            await migrate(engine, schema, url)
            clusters[-1].leave_last_migration_unfinished()
            raise desktop_migrations.DesktopMigrationError(desktop_migrations.TIMED_OUT)

        first_tries: set[int] = set()

        class _CutOffCluster(storage._Cluster):
            async def migrate(self, port: int, mode: storage._Mode) -> None:
                self.port = port
                clusters.append(self)
                await super().migrate(port, mode)

            def leave_last_migration_unfinished(self) -> None:
                with psycopg.connect(self.url(self.port, storage._OWNER)) as db:
                    db.execute("UPDATE _prisma_migrations SET finished_at = NULL WHERE migration_name = (SELECT max(migration_name) FROM _prisma_migrations)")
                    db.execute("CREATE TABLE kept_from_first_try (id integer)")
                    row = db.execute("SELECT oid FROM pg_database WHERE datname = current_database()").fetchone()
                    first_tries.add(row[0] if row else 0)

        clusters: list[_CutOffCluster] = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "stable"
            with patch.object(storage, "_Cluster", _CutOffCluster), patch.object(storage, "apply_desktop_migrations", cut_off):
                for _ in range(2):
                    with self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "timed out"):
                        async with storage.open_desktop_session(root, payload, secret):
                            self.fail("opened a half-built database")
            async with storage.open_desktop_session(root, payload, secret) as session:
                self.assertEqual(session.mode, "first")
                await session.confirm_owner_ready()
            async with storage.open_desktop_session(root, payload, secret) as session:
                self.assertEqual(session.mode, "ordinary")
                admin = _admin_url(root, payload, secret, session.url)
                with psycopg.connect(admin) as db:
                    kept = {oid for (oid,) in db.execute("SELECT oid FROM pg_database WHERE datname LIKE 'ragtime\\_unfinished\\_%'").fetchall()}
                    self.assertEqual(db.execute("SELECT to_regclass('public.kept_from_first_try')").fetchone(), (None,))
                self.assertEqual(kept, first_tries)

    async def test_a_confirmed_profile_is_never_set_aside(self) -> None:
        import psycopg

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "stable"
            async with storage.open_desktop_session(root, payload, secret) as session:
                await session.confirm_owner_ready()
                with psycopg.connect(_admin_url(root, payload, secret, session.url)) as db:
                    db.execute("UPDATE _prisma_migrations SET finished_at = NULL WHERE migration_name = (SELECT max(migration_name) FROM _prisma_migrations)")
            with (
                patch.object(storage._Cluster, "set_unfinished_setup_aside") as set_aside,
                self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "ledger is incomplete"),
            ):
                async with storage.open_desktop_session(root, payload, secret):
                    self.fail("opened a damaged profile")
            set_aside.assert_not_called()

    async def test_known_dead_postmaster_replays_wal_only_on_the_upgrade_copy(self) -> None:
        await self._replay_after_immediate_stop(legacy=False)

    async def test_unjournaled_legacy_profile_recovers_stopped_pg_without_touching_prior_files(self) -> None:
        await self._replay_after_immediate_stop(legacy=True)

    async def test_legacy_layout_requires_proven_existing_owner_and_settings_before_admission(self) -> None:
        from ragtime.desktop_storage import open_desktop_session, open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            async with open_desktop_storage(root, payload, secret):
                pass
            (root / "upgrade.json").unlink()
            with self.assertRaisesRegex(desktop_migrations.DesktopMigrationError, "owner or settings"):
                async with open_desktop_session(root, payload, secret):
                    self.fail("An unjournaled, unprovisioned database cannot be treated as a fresh install")
            self.assertTrue((root / "postgres/PG_VERSION").is_file())
            self.assertFalse(list(root.rglob("postmaster.pid")))

    async def test_old_active_layout_takes_database_from_generation_but_settings_and_files_from_root(self) -> None:
        import json
        from unittest.mock import patch

        import psycopg

        from ragtime.desktop_generations import activate_upgrade, prepare_upgrade
        from ragtime.desktop_storage import open_desktop_session, open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            async with open_desktop_storage(root, payload, secret) as url:
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO users(id,username,auth_provider,role) VALUES ('local','local:desktop-owner','local','user')")
                    db.execute("INSERT INTO app_settings(id) VALUES ('default')")
            (root / "data").mkdir()
            (root / "data/file").write_bytes(b"stale")
            staged = prepare_upgrade(root, "1.0.0")
            activate_upgrade(root, staged)
            journal = root / "upgrade.json"
            fields = {"state", "profile_id", "candidate", "candidate_id", "version", "old", "old_id"}
            journal.write_text(json.dumps({k: v for k, v in json.loads(journal.read_bytes()).items() if k in fields}))
            (root / "data/file").write_bytes(b"current")
            (root / "connections.json").write_bytes(b"{}")
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                async with open_desktop_session(root, payload, secret) as candidate:
                    self.assertEqual(candidate.mode, "upgrade")
                    self.assertEqual((candidate.profile_root / "data/file").read_bytes(), b"current")
                    self.assertEqual((candidate.profile_root / "connections.json").read_bytes(), b"{}")
                    self.assertEqual((staged.parent / "data/file").read_bytes(), b"stale")
                    await candidate.activate()

    async def _replay_after_immediate_stop(self, *, legacy: bool) -> None:
        import asyncio
        import hashlib
        from unittest.mock import patch

        import psycopg

        from ragtime.desktop_storage import open_desktop_session

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            cluster = root / "postgres"
            marker = cluster / "postmaster.pid"
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with open_desktop_session(root, payload, secret) as first:
                    with psycopg.connect(first.url) as db:
                        db.execute("INSERT INTO app_settings(id) VALUES ('durable')")
                        db.execute("INSERT INTO app_settings(id) VALUES ('default')")
                        db.execute("INSERT INTO users(id,username,auth_provider,role) VALUES ('local','local:desktop-owner','local','user')")
                    await first.confirm_owner_ready()
                    prior_pid = marker.read_bytes()
                    program = payload / "pg/bin" / ("pg_ctl.exe" if os.name == "nt" else "pg_ctl")
                    stop = await asyncio.create_subprocess_exec(str(program), "-D", str(cluster), "-m", "immediate", "-w", "stop")
                    self.assertEqual(await stop.wait(), 0)
                    first._process.wait(timeout=5)
            if not marker.exists():
                marker.write_bytes(prior_pid)
            if legacy:
                # Mac 5's first install kept a root cluster and no generation journal.
                (root / "upgrade.json").unlink()
                (root / "profile.lock").touch()
                (root / ".secrets-ready").touch(mode=0o600)
            (root / "data").mkdir()
            (root / "data/file").write_bytes(b"prior content")
            (root / "connections.json").write_bytes(b"{}")

            def inventory() -> dict[Path, bytes | None]:
                return {
                    path.relative_to(root): hashlib.sha256(path.read_bytes()).digest() if path.is_file() else None
                    for path in root.rglob("*")
                    if path.relative_to(root).parts[0] not in ("generations", "upgrade.json")
                }

            original = inventory()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                async with open_desktop_session(root, payload, secret) as session:
                    self.assertEqual(session.mode, "upgrade")
                    self.assertNotEqual(session.profile_root, root)
                    self.assertEqual((session.profile_root / "data/file").read_bytes(), b"prior content")
                    with psycopg.connect(session.url) as db:
                        self.assertEqual(db.execute("SELECT id,pg_is_in_recovery() FROM app_settings WHERE id='durable'").fetchall(), [("durable", False)])
                        self.assertEqual(db.execute("SELECT id FROM users").fetchall(), [("local",)])
                    await session.activate()
            self.assertEqual(inventory(), original)

    async def test_activation_guard_decides_before_publication_and_never_rolls_back_afterward(self) -> None:
        from contextlib import contextmanager
        from unittest.mock import patch

        from ragtime.desktop_generations import current_cluster
        from ragtime.desktop_storage import open_desktop_session, open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with open_desktop_storage(root, payload, secret):
                    pass
            events: list[str] = []

            @contextmanager
            def guard():
                if not events:
                    events.append("closed")
                    raise RuntimeError("stop won")
                events.append("open")
                yield
                events.append("published")

            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                with self.assertRaisesRegex(RuntimeError, "stop won"):
                    async with open_desktop_session(root, payload, secret) as cancelled:
                        cancelled.activation_guard = guard
                        await cancelled.activate()
                self.assertEqual(current_cluster(root), root / "postgres")
                with self.assertRaisesRegex(RuntimeError, "later failure"):
                    async with open_desktop_session(root, payload, secret) as accepted:
                        accepted.activation_guard = guard
                        await accepted.activate()
                        await accepted.activate()
                        raise RuntimeError("later failure")
                self.assertEqual(events, ["closed", "open", "published"])
                self.assertEqual(current_cluster(root), accepted.profile_root / "postgres")

    async def test_missing_database_key_and_failed_upgrade_preserve_last_good_database(self) -> None:
        from unittest.mock import patch

        import psycopg

        from ragtime.desktop_generations import can_reinstall_previous, current_cluster
        from ragtime.desktop_storage import open_desktop_session

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with open_desktop_session(root, payload, secret) as initial:
                    with psycopg.connect(initial.url) as db:
                        db.execute("INSERT INTO app_settings(id) VALUES ('old')")
                    await initial.confirm_owner_ready()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                with self.assertRaises(desktop_migrations.DesktopMigrationError):
                    async with open_desktop_session(root, payload, ""):
                        self.fail("Accepted empty key")
                with self.assertRaises(psycopg.OperationalError):
                    async with open_desktop_session(root, payload, secrets.token_urlsafe(32)):
                        self.fail("Accepted replacement key")
                self.assertTrue(can_reinstall_previous(root, "2.0.0"))
                self.assertEqual(current_cluster(root), root / "postgres")
                self.assertFalse(list(root.rglob("postmaster.pid")))
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with open_desktop_session(root, payload, secret) as prior:
                    self.assertEqual(prior.mode, "ordinary")
                    with psycopg.connect(prior.url) as db:
                        self.assertEqual(db.execute("SELECT id FROM app_settings").fetchall(), [("old",)])
            self.assertFalse(can_reinstall_previous(root, "2.0.0"))

    async def test_upgrade_awaits_ui_ack_and_keeps_active_files_on_restart(self) -> None:
        import hashlib
        from unittest.mock import patch

        import psycopg

        from ragtime.desktop_generations import can_reinstall_previous, current_cluster, previous_cluster
        from ragtime.desktop_storage import open_desktop_session

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with open_desktop_session(root, payload, secret) as initial:
                    self.assertEqual((initial.mode, initial.profile_root), ("first", root))
                    with psycopg.connect(initial.url) as db:
                        db.execute("INSERT INTO app_settings (id) VALUES ('original')")
                    (root / "data").mkdir()
                    (root / "data/attachment").write_bytes(b"first")
                    (root / "connections.json").write_bytes(b"{}")
                    await initial.confirm_owner_ready()

            def old_files() -> dict[str, str]:
                return {
                    str(file.relative_to(root)): hashlib.sha256(file.read_bytes()).hexdigest()
                    for file in [*(root / "postgres").rglob("*"), root / "data/attachment", root / "connections.json"]
                    if file.is_file()
                }

            original = old_files()
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                with self.assertRaisesRegex(RuntimeError, "UI failed"):
                    async with open_desktop_session(root, payload, secret) as failed:
                        self.assertEqual(failed.mode, "upgrade")
                        self.assertNotEqual(failed.profile_root, root)
                        self.assertEqual(current_cluster(root), root / "postgres")
                        self.assertFalse(can_reinstall_previous(root, "2.0.0"))
                        (failed.profile_root / "data/attachment").write_bytes(b"never accepted")
                        raise RuntimeError("UI failed")
                self.assertTrue(can_reinstall_previous(root, "2.0.0"))
                self.assertFalse(can_reinstall_previous(root, "9.0.0"))
                self.assertEqual(old_files(), original)
                async with open_desktop_session(root, payload, secret) as candidate:
                    self.assertEqual(candidate.mode, "upgrade")
                    self.assertNotEqual(candidate.profile_root, failed.profile_root)
                    self.assertEqual((candidate.profile_root / "data/attachment").read_bytes(), b"first")
                    await candidate.activate()
                    await candidate.activate()
                    (candidate.profile_root / "connections.json").write_bytes(b'{"updated":true}')
                    with psycopg.connect(candidate.url) as db:
                        db.execute("INSERT INTO app_settings (id) VALUES ('later')")
                self.assertFalse(can_reinstall_previous(root, "2.0.0"))
                self.assertEqual(previous_cluster(root), root / "postgres")
                async with open_desktop_session(root, payload, secret) as reopened:
                    self.assertEqual((reopened.mode, reopened.profile_root), ("ordinary", candidate.profile_root))
                    self.assertEqual((reopened.profile_root / "connections.json").read_bytes(), b'{"updated":true}')
                    with psycopg.connect(reopened.url) as db:
                        self.assertEqual(db.execute("SELECT id FROM app_settings ORDER BY id").fetchall(), [("later",), ("original",)])
                self.assertEqual(old_files(), original)

    async def test_verified_staged_update_is_activated_only_by_the_matching_build(self) -> None:
        import subprocess
        import sys
        from unittest.mock import patch

        import psycopg

        from ragtime.desktop_generations import current_cluster, previous_cluster
        from ragtime.desktop_storage import open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory).resolve()
            async with open_desktop_storage(profile, payload, secret) as url:
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO app_settings(id) VALUES ('before')")
            subprocess.run([sys.executable, "-B", "-m", "ragtime.desktop_generations", "2.0.0"], cwd=profile, check=True)
            self.assertEqual(current_cluster(profile), profile / "postgres")
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                async with open_desktop_storage(profile, payload, secret) as url:
                    with psycopg.connect(url) as db:
                        self.assertEqual(db.execute("SELECT id FROM app_settings").fetchone(), ("before",))
            self.assertNotEqual(current_cluster(profile), profile / "postgres")
            self.assertEqual(previous_cluster(profile), profile / "postgres")

    async def test_upgrade_migrates_a_verified_copy_and_keeps_the_original_cluster(self) -> None:
        import shutil

        import psycopg

        from ragtime.desktop_generations import current_cluster, previous_cluster
        from ragtime.desktop_storage import open_desktop_storage

        original = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            profile, payload = root / "profile", root / "payload"
            payload.mkdir()
            if os.name == "nt":
                shutil.copytree(original / "pg", payload / "pg")
                shutil.copytree(original / "engine", payload / "engine")
            else:
                (payload / "pg").symlink_to(original / "pg", target_is_directory=True)
                (payload / "engine").symlink_to(original / "engine", target_is_directory=True)
            shutil.copytree(original / "prisma", payload / "prisma")
            secret = secrets.token_urlsafe(32)
            async with open_desktop_storage(profile, payload, secret) as url:
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO app_settings(id) VALUES ('must-survive')")
            migration = payload / "prisma" / "migrations" / "29990101000000_fixture"
            migration.mkdir()
            (migration / "migration.sql").write_text("CREATE TABLE desktop_fixture (id integer);", encoding="ascii")
            async with open_desktop_storage(profile, payload, secret) as url:
                with psycopg.connect(url) as db:
                    self.assertEqual(db.execute("SELECT to_regclass('public.desktop_fixture') IS NOT NULL").fetchone(), (True,))
                    self.assertEqual(db.execute("SELECT id FROM app_settings WHERE id='must-survive'").fetchone(), ("must-survive",))
            self.assertNotEqual(current_cluster(profile), profile / "postgres")
            self.assertEqual(previous_cluster(profile), profile / "postgres")

    async def test_private_postgres_applies_migrations_and_reopens_without_ddl_rights(self) -> None:
        import psycopg

        from ragtime.desktop_storage import open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        with tempfile.TemporaryDirectory(prefix="profile-測試 ") as directory:
            profile = Path(directory).resolve()
            for launch in range(2):
                async with open_desktop_storage(profile, payload, secret) as url:
                    parsed = urlsplit(url)
                    self.assertEqual(parsed.hostname, "127.0.0.1")
                    self.assertEqual(parsed.username, "ragtime_app")
                    query = parse_qs(parsed.query)
                    self.assertEqual(query["sslmode"], ["verify-full"])
                    with psycopg.connect(url, autocommit=True) as db:
                        self.assertEqual(db.execute("SELECT '[1,2,3]'::vector <-> '[4,6,3]'::vector").fetchone(), (5.0,))
                        self.assertEqual(db.execute("SELECT count(*) FROM desktop_folder_chunks").fetchone(), (0,))
                        with self.assertRaises(psycopg.errors.InsufficientPrivilege):
                            db.execute("CREATE TABLE forbidden_table (id text)")
                        with self.assertRaises(psycopg.errors.InsufficientPrivilege):
                            db.execute("SELECT * FROM sessions LIMIT 1")
                        if launch == 0:
                            db.execute("INSERT INTO app_settings(id) VALUES ('fixture')")
                        else:
                            self.assertEqual(db.execute("SELECT id FROM app_settings WHERE id = 'fixture'").fetchone(), ("fixture",))
                self.assertFalse(list(profile.rglob("postmaster.pid")))
