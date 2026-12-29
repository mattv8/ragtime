"""Abrupt interruption of portable restores on either side of the SQL commit."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

_ATTACHMENT_ID = "a" * 32
_ATTACHMENTS = Path("data/_tmp/chat_attachments")


@contextmanager
def _simulated_device() -> Iterator[list[Any]]:
    """Report every entry on the device in the yielded list, as after a disk was renumbered."""
    current: list[Any] = [None]

    def renumber(original: Any) -> Any:
        def changed(*args: Any, **kwargs: Any) -> Any:
            info = original(*args, **kwargs)
            if current[0] is None:
                return info
            fields = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
            return SimpleNamespace(**{**fields, "st_dev": current[0]})

        return changed

    with patch.object(os, "stat", renumber(os.stat)), patch.object(os, "lstat", renumber(os.lstat)), patch.object(os, "fstat", renumber(os.fstat)):
        yield current


class RollbackInterruptionTests(unittest.TestCase):
    def test_second_interruption_resumes_quarantined_rollback(self) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "connections.json"
        staged.write_text("original")
        transfer.add(staged, staged.name, os.rename)
        recovery._write(tmp_path, transfer._journal)
        live = tmp_path / staged.name
        staged.rename(live)
        snapshot = recovery._snapshot

        def interrupt(path: Path, *args: Any) -> Any:
            if path.is_relative_to(transfer.work):
                raise KeyboardInterrupt
            return snapshot(path, *args)

        with patch("psycopg.connect") as connect:
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
            with patch.object(recovery, "_snapshot", interrupt), self.assertRaises(KeyboardInterrupt):
                recovery.recover_transfer(tmp_path, "unused")
            assert not live.exists()
            assert (tmp_path / ".transfer-journal.json").exists()
            assert not recovery.recover_transfer(tmp_path, "unused")
        assert not transfer.work.exists()


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Needs disposable PostgreSQL and schema engine")
class DeviceChangeRecoveryTests(unittest.TestCase):
    database_url: str

    @classmethod
    def setUpClass(cls) -> None:
        from ragtime.desktop_storage import open_desktop_storage

        runner = asyncio.Runner()
        cls.addClassCleanup(runner.close)
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        storage = open_desktop_storage(root, payload, secrets.token_urlsafe(32))
        cls.database_url = runner.run(storage.__aenter__())  # type: ignore[arg-type]
        cls.addClassCleanup(lambda: runner.run(storage.__aexit__(None, None, None)))  # type: ignore[arg-type]

    def setUp(self) -> None:
        self.tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_real_hard_link_recovers_after_device_change_not_committed(self) -> None:
        self._check_hard_link(committed=False, missing_workspace=False)

    def test_real_hard_link_recovers_after_device_change_committed(self) -> None:
        self._check_hard_link(committed=True, missing_workspace=False)

    def test_real_hard_link_recovers_after_device_change_not_committed_without_workspace(self) -> None:
        self._check_hard_link(committed=False, missing_workspace=True)

    def test_real_hard_link_recovers_after_device_change_committed_without_workspace(self) -> None:
        self._check_hard_link(committed=True, missing_workspace=True)

    def _check_hard_link(self, *, committed: bool, missing_workspace: bool) -> None:
        import psycopg

        from ragtime.desktop_data import _publish_connections
        from ragtime.desktop_recovery import Publication, recover_transfer

        device = self.enterContext(_simulated_device())
        profile = self.tmp_path / "profile"
        profile.mkdir()
        device[0] = profile.lstat().st_dev + 10
        transfer = Publication(profile)
        staged = transfer.work / "connections.json"
        staged.write_text("{}")
        transfer.add(staged, "connections.json", _publish_connections)
        with psycopg.connect(self.database_url) as db:
            transfer.publish(db)
            assert staged.stat().st_ino == (profile / "connections.json").stat().st_ino
            assert staged.exists() and (profile / "connections.json").exists()
            if not committed:
                db.rollback()
        if missing_workspace:
            staged.unlink()
            transfer.work.rmdir()
        device[0] += 1
        assert recover_transfer(profile, self.database_url, encryption_key="a" * 32) is committed
        assert (profile / "connections.json").exists() is committed
        assert not staged.exists()
        assert not transfer.work.exists()
        kept = profile / f"retained-transfer-{transfer._journal.token}"
        record = json.loads(next(kept.glob("journal-*.json")).read_bytes())
        assert record["workspace"].partition(":")[0] == transfer._journal.profile.partition(":")[0]

    def test_real_upgrade_copy_recovers_both_interrupted_publications_not_committed(self) -> None:
        self._check_upgrade_copy(committed=False)

    def test_real_upgrade_copy_recovers_both_interrupted_publications_committed(self) -> None:
        self._check_upgrade_copy(committed=True)

    def _check_upgrade_copy(self, *, committed: bool) -> None:
        import psycopg

        from ragtime.desktop_data import _publish_connections
        from ragtime.desktop_generations import prepare_upgrade
        from ragtime.desktop_recovery import Publication, carry_interrupted_transfer, recover_transfer

        device = self.enterContext(_simulated_device())
        profile = self.tmp_path / "profile"
        (profile / "postgres").mkdir(parents=True)
        (profile / "postgres" / "PG_VERSION").write_text("18")
        device[0] = profile.lstat().st_dev + 10
        transfer = Publication(profile)
        staged = transfer.work / "connections.json"
        staged.write_text("{}")
        transfer.add(staged, "connections.json", _publish_connections)
        attachment = transfer.work / "attachment"
        attachment.mkdir()
        (attachment / "source.txt").write_text("content")
        (attachment / "metadata.json").write_text(json.dumps({"attachment_id": _ATTACHMENT_ID, "stored_name": "source.txt", "size_bytes": 7}))
        transfer.add(attachment, _ATTACHMENT_ID, os.rename)
        with psycopg.connect(self.database_url) as db:
            transfer.publish(db)
            if not committed:
                db.rollback()

        def original_tree() -> dict[str, tuple[int, bytes | None]]:
            entries = [profile, *profile.rglob("*")]
            return {
                str(path.relative_to(profile)): (path.lstat().st_mode, path.read_bytes() if path.is_file() else None)
                for path in entries
                if path != profile / "upgrade.json" and "generations" not in path.relative_to(profile).parts
            }

        original = original_tree()
        device[0] += 1
        candidate = prepare_upgrade(profile, "2").parent
        carry_interrupted_transfer(profile, candidate)
        device[0] += 1
        assert recover_transfer(candidate, self.database_url, encryption_key="a" * 32) is committed
        assert (candidate / "connections.json").exists() is committed
        assert (candidate / _ATTACHMENTS / _ATTACHMENT_ID).exists() is committed
        assert original_tree() == original


class PublicationSizeTests(unittest.TestCase):
    def test_oversized_serialization_never_replaces_recoverable_journal_or_publishes_files(self) -> None:
        from ragtime.desktop_migrations import DesktopMigrationError
        from ragtime.desktop_recovery import Publication

        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory)
            operation = Publication(profile)
            journal = profile / ".transfer-journal.json"
            before = journal.read_bytes()
            staged = operation.work / "pending.json"
            staged.write_bytes(b"{}")
            operation.add(staged, "connections.json", os.link)
            # Exercise the actual 16 MiB serialized limit without creating
            # hundreds of thousands of attachment directories on disk.
            operation._journal.items.update({f"{i:032x}": "a" * 64 for i in range(166_000)})
            with self.assertRaises(DesktopMigrationError):
                operation.publish(Mock())
            self.assertEqual(journal.read_bytes(), before)
            self.assertFalse((profile / "connections.json").exists())
            self.assertTrue(staged.is_file())


def _seed(url: str, owner: str) -> None:
    import psycopg  # inline-import: keep

    with psycopg.connect(url) as db:
        db.execute("INSERT INTO users(id, username) VALUES (%s, 'local:desktop-owner')", (owner,))
        db.execute("INSERT INTO app_settings(id) VALUES ('default')")


async def _archive(root: Path, payload: Path, password: str) -> None:
    import psycopg  # inline-import: keep

    from ragtime.desktop_data import BackupService, wrap  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_storage  # inline-import: keep

    source = root / "source"
    key = secrets.token_urlsafe(32)
    async with open_desktop_storage(source, payload, secrets.token_urlsafe(32)) as url:
        _seed(url, "first")
        with psycopg.connect(url) as db:
            db.execute("UPDATE app_settings SET openai_compatible_api_key = %s", (wrap(key, "fixture-key"),))
            db.execute(
                "INSERT INTO conversations(id, title, user_id, messages) VALUES ('chat', 'Original', 'first', %s::jsonb)",
                (json.dumps([{"role": "user", "content": "hello"}]),),
            )
        fields = {"name": "Synthetic", "kind": "http", "host": "fixture.invalid", "port": 443, "path": "/resource", "password": "fixture-token"}
        (source / "connections.json").write_text(json.dumps({"fixture": wrap(key, json.dumps(fields))}))
        folder = source / _ATTACHMENTS / _ATTACHMENT_ID
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps({"conversation_id": "chat", "user_id": "first", "filename": "test.txt", "stored_name": "source.txt"}))
        (folder / "source.txt").write_bytes(b"synthetic attachment")
        await BackupService(source, payload, key).export(url, root / "portable.ragtime", password)


def _interrupt(url: str, target: Path, *, phase: str, password: str, key: str) -> None:
    flags = ["-I"] if sys.flags.isolated else []
    result = subprocess.run(
        [sys.executable, *flags, "-B", str(Path(__file__).resolve())],
        input=json.dumps({"url": url, "profile": str(target), "password": password, "key": key, "phase": phase}),
        text=True,
        capture_output=True,
        timeout=60,
    )
    if result.returncode != (72 if phase in ("committed", "missing") else 71):
        raise AssertionError(f"Restore child failed before {phase}: {result.returncode}")


async def _restore_child() -> None:
    import psycopg  # inline-import: keep

    from ragtime import desktop_data  # inline-import: keep
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep

    fixture = json.load(sys.stdin)
    root = Path(fixture["profile"])
    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    select_desktop_profile(LaunchContext(1, root, payload, secrets.token_urlsafe(32), fixture["key"], secrets.token_urlsafe(32), root / "cert", root / "key"))
    set_desktop_database_url(fixture["url"])
    original_publish = desktop_data._publish_connections
    original_commit = psycopg.Connection.commit
    published = False

    def publish(staged: Path, destination: Path) -> None:
        nonlocal published
        original_publish(staged, destination)
        published = True
        if fixture["phase"] not in ("committed", "missing"):
            os._exit(71)

    def commit(connection: Any) -> None:
        original_commit(connection)
        if published:
            if fixture["phase"] == "missing":
                (root / "connections.json").rename(root / "displaced")
            os._exit(72)

    service = desktop_data.BackupService(root, payload, fixture["key"])
    with patch.object(desktop_data, "_publish_connections", publish), patch.object(psycopg.Connection, "commit", commit):
        await service.restore(fixture["url"], root.parent / "portable.ragtime", fixture["password"])


async def _upgrade_checks() -> None:
    import httpx  # inline-import: keep
    import psycopg  # inline-import: keep

    from ragtime import desktop_data  # inline-import: keep
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_session  # inline-import: keep

    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    key, password, secret = (secrets.token_urlsafe(32) for _ in range(3))
    with tempfile.TemporaryDirectory(prefix="upgrade-transfer-") as directory:
        root = Path(directory).resolve()
        original = root / "profile"
        await _archive(root, payload, password)
        with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
            async with open_desktop_session(original, payload, secret) as first:
                _seed(first.url, "next")
                with psycopg.connect(first.url) as db:
                    db.execute("UPDATE users SET auth_provider = 'local', role = 'user'")
                await first.confirm_owner_ready()
        with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
            async with open_desktop_session(original, payload, secret) as session:
                assert session.mode == "upgrade" and session.profile_root != original
                # This separate empty directory represents installed assets to
                # the API. A failed protection assertion must never touch a real payload.
                assets = root / "assets"
                assets.mkdir()
                context = LaunchContext(1, session.profile_root, assets, secrets.token_urlsafe(32), key, secret, original / "cert", original / "key")
                select_desktop_profile(context)
                set_desktop_database_url(session.url)
                from ragtime.application import create_desktop_app  # inline-import: keep
                from ragtime.desktop import ActivationFence  # inline-import: keep

                fence = ActivationFence()
                fence.arm(180)
                session.activation_guard = fence.commit
                app = create_desktop_app(context, 41234, storage_session=session, original_root=original, activation_fence=fence)
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="https://127.0.0.1:41234",
                        headers={"Authorization": "Bearer " + context.launch_token},
                        trust_env=False,
                    ) as client,
                ):
                    activity = (await client.get("/desktop/activity")).json()
                    assert (await client.post("/desktop/activate", json={"launch_id": activity["launch_id"]})).status_code == 200
                    endpoint = "/desktop/data/transfer"
                    for index, protected in enumerate((original, session.profile_root, assets)):
                        locations = [protected, root / "profile" / ".." / protected.relative_to(root)]
                        if os.name != "nt":
                            alias = root / f"alias-{index}"
                            alias.symlink_to(protected, target_is_directory=True)
                            locations.append(alias)
                        for location in locations:
                            for operation in ("export", "backup", "import", "restore"):
                                target = location / f"blocked-{operation}"
                                for existing in (False, True):
                                    if existing:
                                        target.write_bytes(b"restricted fixture")
                                    result = await client.post(endpoint, json={"operation": operation, "path": str(target), "password": password})
                                    assert result.status_code == 422 and result.json() == {"detail": "Select a separate backup location"}
                                    assert target.exists() == existing
                                    if existing:
                                        assert target.read_bytes() == b"restricted fixture"
                                        target.unlink()
                    outside = root / "readable.json"
                    assert (await client.post(endpoint, json={"operation": "export", "path": str(outside)})).status_code == 200
                    assert outside.is_file()
                    entered, release = threading.Event(), threading.Event()
                    publish = desktop_data._publish_connections

                    def hold(staged: Path, destination: Path) -> None:
                        publish(staged, destination)
                        entered.set()
                        assert release.wait(10)

                    with patch.object(desktop_data, "_publish_connections", hold):
                        job = {"operation": "restore", "path": str(root / "portable.ragtime"), "password": password}
                        task = asyncio.create_task(client.post(endpoint, json=job))
                        try:
                            assert await asyncio.to_thread(entered.wait, 5)
                            for _ in range(2):
                                task.cancel()
                                await asyncio.sleep(0)
                                assert app.state.transfer_lock.locked() and not task.done()
                        finally:
                            release.set()
                        with unittest.TestCase().assertRaises(asyncio.CancelledError):
                            await task
                    assert app.state.restart_required and not app.state.transfer_lock.locked()
                    assert not (original / "connections.json").exists()
                    assert (session.profile_root / "connections.json").is_file()
                    assert (await client.get("/auth/me")).status_code == 409


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Needs disposable PostgreSQL and schema engine")
class RecoveryCrashTests(unittest.IsolatedAsyncioTestCase):
    async def test_upgrade_recovers_interrupted_transfer_on_the_copy_only(self) -> None:
        import psycopg

        from ragtime.desktop_generations import current_cluster
        from ragtime.desktop_storage import open_desktop_session

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret, password, key = (secrets.token_urlsafe(32) for _ in range(3))
        with tempfile.TemporaryDirectory(prefix="transfer-upgrade-") as directory:
            root = Path(directory).resolve()
            await _archive(root, payload, password)
            target = root / "target"
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
                async with open_desktop_session(target, payload, secret) as first:
                    _seed(first.url, "next")
                    await first.confirm_owner_ready()
                    await asyncio.to_thread(_interrupt, first.url, target, phase="uncommitted", password=password, key=key)
            old_store = (target / "connections.json").read_bytes()
            old_file = target / _ATTACHMENTS / _ATTACHMENT_ID / "source.txt"
            with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"):
                async with open_desktop_session(target, payload, secret) as session:
                    self.assertEqual(session.mode, "upgrade")
                    self.assertEqual(current_cluster(target), target / "postgres")
                    self.assertFalse((session.profile_root / "connections.json").exists())
                    self.assertFalse((session.profile_root / _ATTACHMENTS / _ATTACHMENT_ID).exists())
                    with psycopg.connect(session.url) as db:
                        self.assertEqual(db.execute("SELECT count(*) FROM conversations").fetchall(), [(0,)])
                    await session.activate()
                async with open_desktop_session(target, payload, secret) as ordinary:
                    self.assertEqual((ordinary.mode, ordinary.profile_root), ("ordinary", session.profile_root))
                    self.assertFalse((ordinary.profile_root / "connections.json").exists())
            self.assertEqual((target / "connections.json").read_bytes(), old_store)
            self.assertEqual(old_file.read_bytes(), b"synthetic attachment")

    async def test_backup_service_requires_the_profile_key(self) -> None:
        from ragtime.desktop_data import BackupService

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                BackupService(root, root, "")
            self.assertEqual(list(root.iterdir()), [])

    async def test_upgraded_app_protects_all_roots_and_drains_cancelled_publication(self) -> None:
        flags = ["-I"] if sys.flags.isolated else []
        child = await asyncio.create_subprocess_exec(sys.executable, *flags, "-B", str(Path(__file__).resolve()), "upgrade", stderr=asyncio.subprocess.PIPE)
        _, errors = await child.communicate()
        self.assertEqual(child.returncode, 0, errors.decode() if errors else "")

    async def test_process_loss_before_commit_removes_only_its_own_publication(self) -> None:
        await self._exercise("uncommitted")

    async def test_process_loss_recovers_without_exclusive_rename(self) -> None:
        from ragtime import desktop_recovery as recovery

        for phase in ("uncommitted", "committed"):
            with self.subTest(phase=phase), patch.object(recovery, "_move_exclusive", side_effect=OSError(errno.ENOTSUP, "unsupported")):
                await self._exercise(phase)

    async def test_interrupted_rollback_preserves_replaced_files(self) -> None:
        await self._exercise("replaced")

    async def test_lost_commit_reply_preserves_credentials_and_later_writes(self) -> None:
        await self._exercise("committed")

    async def test_committed_transfer_accepts_deliberately_retired_store_only_with_key(self) -> None:
        from ragtime.desktop_migrations import DesktopMigrationError
        from ragtime.desktop_storage import open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret, password, key = (secrets.token_urlsafe(32) for _ in range(3))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            await _archive(root, payload, password)
            target = root / "target"
            saved = target / "connections.json"
            async with open_desktop_storage(target, payload, secret) as url:
                _seed(url, "second")
                await asyncio.to_thread(_interrupt, url, target, phase="committed", password=password, key=key)
                replacement = root / "retired"
                replacement.write_bytes(b"{}")
                os.replace(replacement, saved)
            for missing in (None, "too-short"):
                with self.assertRaises(DesktopMigrationError):
                    async with open_desktop_storage(target, payload, secret, encryption_key=missing):
                        self.fail("Missing target key")
                self.assertTrue((target / ".transfer-journal.json").exists())
            async with open_desktop_storage(target, payload, secret, encryption_key=key):
                self.assertEqual(saved.read_bytes(), b"{}")
                self.assertFalse(list(target.glob(".transfer-*")))

    async def test_committed_missing_file_preserves_receipt_and_journal_until_repaired(self) -> None:
        import psycopg

        from ragtime.desktop_data import wrap
        from ragtime.desktop_migrations import DesktopMigrationError
        from ragtime.desktop_storage import open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret, password, key = (secrets.token_urlsafe(32) for _ in range(3))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            await _archive(root, payload, password)
            target = root / "target"
            saved = target / "connections.json"
            displaced = target / "displaced"
            journal = target / ".transfer-journal.json"
            async with open_desktop_storage(target, payload, secret) as url:
                _seed(url, "second")
                await asyncio.to_thread(_interrupt, url, target, phase="missing", password=password, key=key)
                with psycopg.connect(url) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM desktop_transfer_commits").fetchall(), [(1,)])
                self.assertFalse(saved.exists())
                before = journal.read_bytes()
            with self.assertRaises(DesktopMigrationError):
                async with open_desktop_storage(target, payload, secret, encryption_key=key):
                    self.fail("Accepted a committed restore missing its credential store")
            self.assertFalse(saved.exists())
            self.assertEqual(journal.read_bytes(), before)
            self.assertTrue(list(target.glob(".transfer-*/restore/data/rewrapped.json")))
            self.assertTrue(displaced.is_file())
            later = {"kind": "http", "name": "Later", "host": "fixture.invalid", "port": 443, "path": "/later"}
            valid = json.dumps({"later": wrap(key, json.dumps(later))}).encode()
            cases = (
                ("truncated", b"", key),
                ("malformed", b'{"later":', key),
                ("cleartext", b'{"later":"plaintext"}', key),
                ("duplicate", b'{"later":"enc::one","later":"enc::two"}', key),
                ("bad envelope", b'{"later":"enc::unreadable"}', key),
                ("invalid fields", json.dumps({"later": wrap(key, "{}")}).encode(), key),
                ("missing key", valid, None),
                ("wrong key", valid, secrets.token_urlsafe(32)),
            )
            for reason, replacement, supplied_key in cases:
                with self.subTest(reason=reason):
                    saved.write_bytes(replacement)
                    with self.assertRaises(DesktopMigrationError):
                        async with open_desktop_storage(target, payload, secret, encryption_key=supplied_key):
                            self.fail("Accepted an unverified committed publication")
                    self.assertEqual(saved.read_bytes(), replacement)
                    self.assertEqual(journal.read_bytes(), before)
                    self.assertTrue(list(target.glob(".transfer-*/restore/data/rewrapped.json")))
            async with open_desktop_storage(target, payload, secret, encryption_key=key) as url:
                with psycopg.connect(url) as db:
                    self.assertEqual(db.execute("SELECT title FROM conversations").fetchall(), [("Original",)])
                    self.assertEqual(db.execute("SELECT finalized FROM desktop_transfer_commits").fetchall(), [(True,)])
                self.assertEqual(saved.read_bytes(), valid)
                self.assertFalse(journal.exists())
            saved.unlink()
            journal.write_bytes(before)
            async with open_desktop_storage(target, payload, secret, encryption_key=key):
                self.assertFalse(saved.exists(), "deliberate later removal must not be undone")
                self.assertFalse(journal.exists())

    async def _exercise(self, phase: str) -> None:
        import psycopg

        from ragtime.desktop_data import unwrap
        from ragtime.desktop_storage import open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret, password, key = (secrets.token_urlsafe(32) for _ in range(3))
        with tempfile.TemporaryDirectory(prefix="recovery-") as directory:
            root = Path(directory).resolve()
            await _archive(root, payload, password)
            target = root / "target"
            folder = target / _ATTACHMENTS / _ATTACHMENT_ID
            saved = target / "connections.json"
            unrelated = folder.parent / "unrelated.txt"
            async with open_desktop_storage(target, payload, secret) as url:
                _seed(url, "second")
                unrelated.parent.mkdir(parents=True)
                unrelated.write_bytes(b"must remain")
                await asyncio.to_thread(_interrupt, url, target, phase=phase, password=password, key=key)
                self.assertTrue(saved.is_file())
                self.assertEqual((folder / "source.txt").read_bytes(), b"synthetic attachment")
                journal_path = target / ".transfer-journal.json"
                journal = journal_path.read_bytes()
                if phase == "replaced":
                    replacement = target / "replacement"
                    replacement.write_bytes(b"later unrelated contents")
                    os.replace(replacement, saved)
                    (folder / "source.txt").write_bytes(b"changed after crash")
                if phase == "committed":
                    with psycopg.connect(url) as db:
                        self.assertEqual(db.execute("UPDATE conversations SET title='Later' WHERE id='chat'").rowcount, 1)

            for restart in range(2):
                if restart == 1 and phase == "committed":
                    # A power loss can leave the journal directory entry visible
                    # after the staged files were already retired.
                    journal_path.write_bytes(journal)
                async with open_desktop_storage(target, payload, secret, encryption_key=key) as url:
                    with psycopg.connect(url) as db:
                        rows = db.execute("SELECT title,user_id,active_task_id FROM conversations").fetchall()
                        settings = db.execute("SELECT openai_compatible_api_key FROM app_settings").fetchone()
                        assert settings is not None
                        self.assertEqual(db.execute("SELECT count(*) FROM chat_tasks").fetchall(), [(0,)])
                    self.assertEqual(unrelated.read_bytes(), b"must remain")
                    if phase == "committed":
                        self.assertEqual(rows, [("Later", "second", None)])
                        self.assertEqual(unwrap(key, settings[0]), "fixture-key")
                        self.assertEqual(json.loads(unwrap(key, json.loads(saved.read_bytes())["fixture"]))["password"], "fixture-token")
                        self.assertEqual((folder / "source.txt").read_bytes(), b"synthetic attachment")
                    else:
                        self.assertEqual((rows, settings), ([], ("",)))
                        if phase == "replaced":
                            self.assertEqual(saved.read_bytes(), b"later unrelated contents")
                            self.assertEqual((folder / "source.txt").read_bytes(), b"changed after crash")
                        else:
                            self.assertFalse(saved.exists())
                            self.assertFalse(folder.exists())
                    self.assertFalse(list(target.glob(".transfer-*")))
                    retained = list(target.glob("retained-transfer-*"))
                    self.assertEqual(len(retained), 1)
                    self.assertTrue((retained[0] / "restore/data/rewrapped.json").is_file())
                    self.assertIn("copies of your chats", (retained[0] / "README.txt").read_text())


if __name__ == "__main__":
    asyncio.run(_upgrade_checks() if sys.argv[1:] == ["upgrade"] else _restore_child())
