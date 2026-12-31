import asyncio
import hashlib
import inspect
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import psycopg
from fastapi import FastAPI

from ragtime.desktop_folder_drafts import NETWORK_DRIVE_DETAIL
from ragtime.desktop_folder_store import FileState, FolderInventory
from ragtime.desktop_folders import DesktopFolders
from ragtime.desktop_storage import open_desktop_storage


def _folders(profile: Path, payload: Path, url: str, label: int | None) -> Any:
    if "saved_device" in inspect.signature(DesktopFolders).parameters:
        return DesktopFolders(profile, payload, url, original_root=profile, saved_device=label)
    return DesktopFolders(profile, payload, url)


def _rows(url: str, grant_id: str) -> list:
    with psycopg.connect(url) as db:
        return db.execute(
            "SELECT ctid::text, xmin::text, grant_id, path, ordinal, source_hash, content FROM desktop_folder_chunks WHERE grant_id=%s ORDER BY path, ordinal",
            (grant_id,),
        ).fetchall()


def _require_renewal(folders: DesktopFolders) -> None:
    """Make every saved folder look replaced. Only Windows can recognize a folder again without a new selection."""
    grants = folders.grants
    grants._selected.clear()
    grants._save([replace(grant, identity=grant.identity._replace(ino=grant.identity.ino ^ 1)) for grant in grants._load()])


async def _embed_fixture(texts: list[str], *, query: bool = False) -> list[list[float]]:
    return [[1.0] + [0.0] * 383 for _ in texts]


class FolderStatsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name).resolve()
        self.notes = root / "notes"
        self.notes.mkdir()
        with patch("ragtime.desktop_folders.FolderStore"):
            self.folders = DesktopFolders(root / "profile", root, "unused")
        self.addAsyncCleanup(self.folders.close)
        self.store = cast(Any, self.folders.store)
        self.grant_id = self.folders.grants.grant(self.notes)
        self.stats = {"file_count": 1, "chunk_count": 2, "size_bytes": 25, "last_indexed_at": "today", "embedded_count": 2, "fingerprint": "pack"}

    async def test_cache_fetches_only_missing_keys_and_ignores_invalid_rows(self) -> None:
        self.store.stats.return_value = {self.grant_id: self.stats, "bad": {"file_count": MagicMock()}}
        self.assertEqual(self.folders.cached_stats([self.grant_id, "bad"]), {self.grant_id: self.stats})
        self.store.stats.return_value = MagicMock()
        self.assertEqual(self.folders.cached_stats([self.grant_id, "bad"]), {self.grant_id: self.stats})
        self.store.stats.assert_called_with(["bad"])
        self.store.stats.side_effect = OSError("offline")
        self.assertEqual(self.folders.cached_stats(["unavailable"]), {})

    async def test_listing_merges_stats_only_on_identity_route(self) -> None:
        self.store.stats.return_value = {self.grant_id: self.stats}
        rows = await self.folders.list_folders()
        self.store.stats.assert_not_called()
        self.assertEqual(rows[0]["source_kind"], "folder")
        self.assertEqual(rows[0]["file_patterns"], [])
        self.assertEqual(rows[0]["exclude_patterns"], [])
        with patch.object(self.folders, "_pack_identity", new_callable=AsyncMock, return_value="pack") as pack:
            row = (await self.folders.list_with_identity())[0]
            self.assertEqual((row["file_count"], row["chunk_count"], row["size_bytes"], row["last_indexed_at"]), (1, 2, 25, "today"))
            self.assertTrue(row["semantic_available"])
            pack.assert_awaited_once()
        self.folders._statuses[self.grant_id] = {"state": "ready", "semantic_available": False}
        with patch.object(self.folders, "_pack_identity", new_callable=AsyncMock) as pack:
            self.assertFalse((await self.folders.list_with_identity())[0]["semantic_available"])
            pack.assert_not_awaited()

    async def test_unchanged_scan_touches_index_and_invalidates_stats(self) -> None:
        from ragtime.desktop_folder_store import FolderInventory

        self.store.inventory.return_value = FolderInventory("", {})
        self.folders._stats_cache[self.grant_id] = self.stats
        await self.folders.scan(self.grant_id, search_mode="text")
        await self.folders.wait(self.grant_id)
        self.store.touch_indexed.assert_called_once_with(self.grant_id, "")
        self.store.publish.assert_not_called()
        self.assertNotIn(self.grant_id, self.folders._stats_cache)
        self.assertEqual((await self.folders.list_folders())[0]["state"], "ready")

    async def test_scan_route_forwards_pattern_options(self) -> None:
        from ragtime.desktop_folders import router

        app = FastAPI()
        app.state.folders = self.folders
        app.include_router(router)
        with patch.object(self.folders, "_index", new_callable=AsyncMock):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(f"/desktop/folders/{self.grant_id}/scan", json={"file_patterns": ["*.txt"], "exclude_patterns": ["sub/**"]})
            self.assertEqual(response.status_code, 200)
            options = self.folders.grants.full_options(self.grant_id)
            self.assertEqual(options["file_patterns"], ["*.txt"])
            self.assertEqual(options["exclude_patterns"], ["sub/**"])


class FolderSelectionRaceTests(unittest.IsolatedAsyncioTestCase):
    """Reads and lists that overlap a selection, and folders swapped while they are being selected."""

    async def asyncSetUp(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.notes = self.root / "notes"
        self._write_folder("old text")
        self.folders = DesktopFolders(self.root / "profile", self.root, "unused")
        self.addAsyncCleanup(self.folders.close)

    def _write_folder(self, text: str) -> None:
        self.notes.mkdir()
        (self.notes / "a.txt").write_text(text)

    def _replace_folder(self) -> None:
        self.notes.rename(self.root / "previous")
        self._write_folder("new text")

    @contextmanager
    def _held_save(self) -> Iterator[tuple[threading.Event, threading.Event]]:
        """Hold the store write of a selection until the test releases it."""
        entered, release = threading.Event(), threading.Event()
        real_save = self.folders.grants._save

        def save(grants: list) -> None:
            entered.set()
            assert release.wait(5)
            real_save(grants)

        with patch.object(self.folders.grants, "_save", save):
            try:
                yield entered, release
            finally:
                release.set()

    async def test_new_grant_refuses_folder_replaced_after_first_look(self) -> None:
        from ragtime.desktop_folder_grants import GrantError

        real_select = self.folders.grants.select

        def select(path: Path) -> Any:
            selection = real_select(path)
            self._replace_folder()
            return selection

        with patch.object(self.folders.grants, "select", select), patch.object(self.folders, "scan", AsyncMock()):
            with self.assertRaises(GrantError):
                await self.folders.grant(self.notes)
        self.assertEqual(self.folders.grants.list_grants(), [])

    async def test_new_grant_refuses_a_different_root_with_the_same_identity(self) -> None:
        from ragtime.desktop_folder_grants import GrantError

        selection = self.folders.grants.select(self.notes)
        self.notes.rename(self.root / "moved")
        with self.assertRaises(GrantError):
            self.folders.grants.grant(self.root / "moved", expected=selection)
        self.assertEqual(self.folders.grants.list_grants(), [])

    async def test_preview_started_during_renewal_never_returns_old_text(self) -> None:
        grant_id = self.folders.grants.grant(self.notes)
        self._replace_folder()
        real_read = self.folders.grants.read_text

        def read_old_folder(*args: Any) -> str:
            return real_read(*args) if release.is_set() else "old text"

        with self._held_save() as (entered, release):
            renewal = asyncio.create_task(self.folders.grant(self.notes))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            with patch.object(self.folders.grants, "read_text", read_old_folder):
                preview = asyncio.create_task(self.folders.preview(grant_id, "a.txt"))
                await asyncio.sleep(0.05)
                self.assertFalse(preview.done())
                release.set()
                self.assertEqual(await renewal, grant_id)
                self.assertEqual(await preview, "new text")

    async def test_search_started_during_renewal_waits_for_the_new_selection(self) -> None:
        grant_id = self.folders.grants.grant(self.notes)
        self._replace_folder()
        row = {"grant_id": grant_id, "path": "a.txt", "ordinal": 0, "content": "old text", "score": 1.0, "source_hash": hashlib.sha256(b"old text").hexdigest()}
        with self._held_save() as (entered, release):
            renewal = asyncio.create_task(self.folders.grant(self.notes))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            with (
                patch.object(self.folders, "_embed", _embed_fixture),
                patch.object(self.folders.store, "search", return_value=[row]) as store,
            ):
                search = asyncio.create_task(self.folders.search("text", grant_id))
                await asyncio.sleep(0.05)
                store.assert_not_called()
                release.set()
                await renewal
                self.assertEqual(await search, [])

    async def test_read_admitted_before_publication_is_refused_after_it(self) -> None:
        from ragtime.desktop_folder_grants import GrantError

        grant_id = self.folders.grants.grant(self.notes)
        self._replace_folder()
        entered, release = threading.Event(), threading.Event()

        def read(*_: Any) -> str:
            entered.set()
            assert release.wait(5)
            return "old text"

        with patch.object(self.folders.grants, "read_text", read):
            preview = asyncio.create_task(self.folders.preview(grant_id, "a.txt"))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            await self.folders.grant(self.notes)
            release.set()
            with self.assertRaises(GrantError):
                await preview

    async def test_publication_advances_the_revision_seen_during_the_save(self) -> None:
        grant_id = self.folders.grants.grant(self.notes)
        self._replace_folder()
        with self._held_save() as (entered, release):
            renewal = asyncio.create_task(self.folders.grant(self.notes))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            during = self.folders.revision(grant_id)
            release.set()
            await renewal
        self.assertGreater(self.folders.revision(grant_id), during)

    async def test_failed_or_cancelled_renewal_does_not_leave_the_folder_blocked(self) -> None:
        grant_id = self.folders.grants.grant(self.notes)
        self._replace_folder()
        with patch.object(self.folders.grants, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                await self.folders.grant(self.notes)
        with self._held_save() as (entered, release):
            renewal = asyncio.create_task(self.folders.grant(self.notes))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            renewal.cancel()
            await asyncio.sleep(0)
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await renewal
        self.assertEqual(await asyncio.wait_for(self.folders.preview(grant_id, "a.txt"), 5), "new text")

    async def test_list_taken_before_a_renewal_does_not_ask_to_select_again(self) -> None:
        grant_id = self.folders.grants.grant(self.notes)
        self._replace_folder()
        self.assertEqual((await self.folders.list_with_identity())[0]["state"], "reselect")
        taken, resume = asyncio.Event(), asyncio.Event()
        real_to_thread = asyncio.to_thread

        async def to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
            result = await real_to_thread(func, *args, **kwargs)
            if func == self.folders.grants.list_snapshot:
                taken.set()
                await resume.wait()
            return result

        with patch("ragtime.desktop_folders.asyncio.to_thread", side_effect=to_thread):
            listing = asyncio.create_task(self.folders.list_with_identity())
            await asyncio.wait_for(taken.wait(), 5)
            self.assertEqual(await self.folders.grant(self.notes), grant_id)
            resume.set()
            self.assertEqual((await listing)[0]["state"], "idle")


class FolderRenewalTests(unittest.IsolatedAsyncioTestCase):
    async def test_listing_snapshot_lock_does_not_block_event_loop(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            folders = DesktopFolders(root / "profile", root, "unused")
            acquired, release = threading.Event(), threading.Event()

            def hold_lock() -> None:
                with folders.grants._lock:
                    acquired.set()
                    release.wait(5)

            holder = threading.Thread(target=hold_lock, daemon=True)
            holder.start()
            self.assertTrue(await asyncio.to_thread(acquired.wait, 5))
            watchdog = threading.Timer(1, release.set)
            watchdog.daemon = True
            watchdog.start()
            listing = asyncio.create_task(folders.list_with_identity())
            marker = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(marker.set_result, None)
            try:
                await marker
                blocked_loop = release.is_set()
            finally:
                release.set()
                watchdog.cancel()
                await asyncio.wait_for(listing, 5)
                holder.join(timeout=5)
            self.assertFalse(blocked_loop)

    async def test_cancelled_removal_keeps_lock_until_revoke_and_index_cleanup(self) -> None:
        from ragtime.desktop_folder_grants import GrantError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            with patch("ragtime.desktop_folders.FolderStore"):
                folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            loop = asyncio.get_running_loop()
            entered, finished, admitted = asyncio.Event(), asyncio.Event(), asyncio.Event()
            release = threading.Event()
            revoke, list_folders = folders.grants.revoke, folders.list_folders

            def blocked_revoke(identifier: str) -> bool:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError()
                try:
                    return revoke(identifier)
                finally:
                    loop.call_soon_threadsafe(finished.set)

            async def observed_list() -> list[dict]:
                admitted.set()
                return await list_folders()

            with patch.object(folders.grants, "revoke", blocked_revoke), patch.object(folders, "list_folders", observed_list):
                removal = asyncio.create_task(folders.remove(grant_id))
                await asyncio.wait_for(entered.wait(), 5)
                removal.cancel()
                scan = asyncio.create_task(folders.scan(grant_id))
                marker = loop.create_future()
                loop.call_soon(marker.set_result, None)
                await marker
                was_admitted = admitted.is_set()
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await removal
                await asyncio.wait_for(finished.wait(), 5)
                try:
                    await scan
                except GrantError:
                    pass
                self.assertFalse(was_admitted)
                cast(Any, folders.store).remove.assert_called_once_with(grant_id)

    async def test_cancelled_renewal_keeps_folder_locked_until_save_ends(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            with patch("ragtime.desktop_folders.FolderStore"):
                folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            _require_renewal(folders)
            loop = asyncio.get_running_loop()
            save_started, revoke_started = asyncio.Event(), asyncio.Event()
            release_save = threading.Event()
            save, revoke = folders.grants.grant, folders.grants.revoke

            def hold_save(*args: Any, **kwargs: Any) -> str:
                loop.call_soon_threadsafe(save_started.set)
                if not release_save.wait(5):
                    raise TimeoutError()
                return save(*args, **kwargs)

            def observe_revoke(*args: Any, **kwargs: Any) -> bool:
                loop.call_soon_threadsafe(revoke_started.set)
                return revoke(*args, **kwargs)

            with patch.object(folders.grants, "grant", hold_save), patch.object(folders.grants, "revoke", observe_revoke):
                renewal = asyncio.create_task(folders.grant(source))
                await asyncio.wait_for(save_started.wait(), 5)
                renewal.cancel()
                removal = asyncio.create_task(folders.remove(grant_id))
                try:
                    await asyncio.wait_for(revoke_started.wait(), 0.1)
                    blocked = False
                except TimeoutError:
                    blocked = True
                finally:
                    release_save.set()
                with self.assertRaises(asyncio.CancelledError):
                    await renewal
                await asyncio.wait_for(removal, 5)
                self.assertTrue(blocked)
                self.assertEqual(folders.grants.list_grants(), [])

    async def test_listing_ignores_old_result_after_renewal(self) -> None:
        from ragtime.desktop_folder_grants import GrantIdentityError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            started, release = asyncio.Event(), threading.Event()
            loop = asyncio.get_running_loop()
            original = folders.grants.check_grant
            calls = 0
            lock = threading.Lock()

            def check(grant: Any) -> None:
                nonlocal calls
                with lock:
                    calls += 1
                    first = calls == 1
                if first:
                    loop.call_soon_threadsafe(started.set)
                    if not release.wait(5):
                        raise TimeoutError()
                    raise GrantIdentityError("old check")
                original(grant)

            with patch.object(folders.grants, "check_grant", check):
                listing = asyncio.create_task(folders.list_with_identity())
                try:
                    await asyncio.wait_for(started.wait(), 5)
                    _require_renewal(folders)
                    self.assertEqual(await folders.grant(source), grant_id)
                finally:
                    release.set()
                self.assertEqual((await listing)[0]["state"], "idle")

    async def test_blocked_list_check_does_not_keep_process_alive(self) -> None:
        from ragtime import desktop_folders as module

        script = """
import asyncio, pathlib, sys, tempfile, threading
sys.path.insert(0, sys.argv[1])
from ragtime import desktop_folders as module
module._FOLDER_CHECK_TIMEOUT = 0.05
async def run():
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        folder = root / 'notes'
        folder.mkdir()
        folders = module.DesktopFolders(root / 'profile', root, 'unused')
        folders.grants.grant(folder)
        started = threading.Event()
        blocked = threading.Event()
        def check(_grant):
            started.set()
            blocked.wait()
        folders.grants.check_grant = check
        await folders.list_with_identity()
        assert started.is_set()
        await folders.close()
asyncio.run(run())
print('exited')
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(Path(module.__file__).resolve().parent.parent)],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertIn("exited", result.stdout)

    async def test_list_parallel_checks_do_not_duplicate_blocked_folder(self) -> None:
        from ragtime import desktop_folders as module
        from ragtime.desktop_folder_grants import GrantIdentityError
        from ragtime.desktop_folders import DesktopFolders, router

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            folders = DesktopFolders(root / "profile", root, "unused")
            for index in range(3):
                source = root / f"folder{index}"
                source.mkdir()
                folders.grants.grant(source)
            entries = folders.grants.list_grants()
            blocked_id = entries[0]["id"]
            started, release = threading.Event(), threading.Event()
            calls: list[str] = []
            original = folders.grants.check_grant

            def check(grant: Any) -> None:
                grant_id = grant.id
                calls.append(grant_id)
                if grant_id == blocked_id:
                    started.set()
                    if not release.wait(5):
                        raise TimeoutError()
                else:
                    raise GrantIdentityError("changed")
                original(grant)

            app = FastAPI()
            app.state.folders = folders
            app.include_router(router)
            try:
                with patch.object(module, "_FOLDER_CHECK_TIMEOUT", 0.05, create=True), patch.object(folders.grants, "check_grant", check):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                        first = await client.get("/desktop/folders")
                        second = await client.get("/desktop/folders")
                        self.assertTrue(started.is_set())
                        self.assertEqual(calls.count(blocked_id), 1)
                        self.assertEqual([row["state"] for row in first.json()][1:], ["reselect", "reselect"])
                        self.assertEqual([row["state"] for row in second.json()][1:], ["reselect", "reselect"])
                        await asyncio.wait_for(folders.close(), 1)
                        future = folders._checks[blocked_id][1]
                        release.set()
                        await asyncio.wait_for(asyncio.shield(future), 1)
                        await client.get("/desktop/folders")
                        self.assertEqual(calls.count(blocked_id), 2)
            finally:
                release.set()

    async def test_listing_reads_store_once_and_checks_more_than_eight_folders(self) -> None:
        from ragtime.desktop_folders import DesktopFolders, router

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            folders = DesktopFolders(root / "profile", root, "unused")
            for index in range(10):
                source = root / f"notes-{index}"
                source.mkdir()
                folders.grants.grant(source)
            folders.grants = type(folders.grants)(root / "profile")
            _require_renewal(folders)
            app = FastAPI()
            app.state.folders = folders
            app.include_router(router)
            with patch.object(folders.grants, "_load", wraps=folders.grants._load) as load:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    response = await client.get("/desktop/folders")
                self.assertEqual(load.call_count, 1)
            self.assertEqual(len(response.json()), 10)
            self.assertTrue(all(row["state"] == "reselect" for row in response.json()))

    async def test_cancelled_renewal_drops_older_preview_and_search(self) -> None:
        from ragtime.desktop_folder_grants import GrantError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            (source / "note.txt").write_text("old")
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            read = folders.grants.read_text
            save = folders.grants.grant
            loop = asyncio.get_running_loop()
            reads_entered, save_entered, save_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
            release_reads, release_save = threading.Event(), threading.Event()
            lock = threading.Lock()
            count = 0

            def hold_read(*args: Any) -> str:
                nonlocal count
                text = read(*args)
                with lock:
                    count += 1
                    if count == 2:
                        loop.call_soon_threadsafe(reads_entered.set)
                if not release_reads.wait(5):
                    raise TimeoutError()
                return text

            def hold_save(*args: Any, **kwargs: Any) -> str:
                loop.call_soon_threadsafe(save_entered.set)
                if not release_save.wait(5):
                    raise TimeoutError()
                try:
                    return save(*args, **kwargs)
                finally:
                    loop.call_soon_threadsafe(save_done.set)

            rows = [{"grant_id": grant_id, "path": "note.txt", "ordinal": 0, "content": "old", "score": 1, "source_hash": hashlib.sha256(b"old").hexdigest()}]
            with (
                patch.object(folders.grants, "read_text", hold_read),
                patch.object(folders.grants, "grant", hold_save),
                patch.object(folders.store, "search", return_value=rows),
                patch.object(folders, "_embed", new_callable=AsyncMock, return_value=[[1.0]]),
            ):
                preview = asyncio.create_task(folders.preview(grant_id, "note.txt"))
                search = asyncio.create_task(folders.search("old", grant_id))
                await asyncio.wait_for(reads_entered.wait(), 5)
                _require_renewal(folders)
                renewal = asyncio.create_task(folders.grant(source))
                await asyncio.wait_for(save_entered.wait(), 5)
                renewal.cancel()
                release_save.set()
                with self.assertRaises(asyncio.CancelledError):
                    await renewal
                await asyncio.wait_for(save_done.wait(), 5)
                release_reads.set()
                with self.assertRaises(GrantError):
                    await preview
                self.assertEqual(await search, [])

    async def test_renewal_cancels_running_scan_without_deadlock(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            (source / "note.txt").write_text("original")
            with patch("ragtime.desktop_folders.FolderStore"):
                folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            entered, release, cancelling = asyncio.Event(), asyncio.Event(), asyncio.Event()
            original_cancel = folders.cancel

            async def embedding(texts: list[str], *, query: bool = False) -> list[list[float]]:
                entered.set()
                await release.wait()
                return [[1.0] for _ in texts]

            async def cancel(identifier: str) -> None:
                cancelling.set()
                await original_cancel(identifier)

            from ragtime.desktop_folder_store import FolderInventory

            cast(Any, folders.store).inventory.return_value = FolderInventory("", {})
            with (
                patch("ragtime.search.local.builtin_fingerprint", return_value="fixture"),
                patch.object(folders, "_embed", side_effect=embedding),
                patch.object(folders, "cancel", side_effect=cancel),
            ):
                await folders.scan(grant_id)
                await asyncio.wait_for(entered.wait(), 5)
                _require_renewal(folders)
                renewal = asyncio.create_task(folders.grant(source))
                await asyncio.wait_for(cancelling.wait(), 5)
                release.set()
                self.assertEqual(await asyncio.wait_for(renewal, 5), grant_id)
            self.assertFalse(folders.scanning)
            cast(Any, folders.store).publish.assert_not_called()

    async def test_scan_during_removal_cannot_recreate_rows(self) -> None:
        from ragtime.desktop_folder_grants import GrantError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            entered, release = asyncio.Event(), threading.Event()
            loop = asyncio.get_running_loop()
            rows = ["existing"]

            def remove(_id: str) -> None:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError()
                rows.clear()

            with patch.object(folders.store, "remove", remove):
                removal = asyncio.create_task(folders.remove(grant_id))
                await asyncio.wait_for(entered.wait(), 5)
                scan = asyncio.create_task(folders.scan(grant_id))
                barrier = loop.create_future()
                loop.call_soon(barrier.set_result, None)
                await barrier
                blocked = not scan.done()
                release.set()
                await removal
                with self.assertRaises(GrantError):
                    await scan
                self.assertTrue(blocked)
                self.assertEqual(rows, [])

    async def test_preview_rejects_read_spanning_renewal(self) -> None:
        from ragtime.desktop_folder_grants import GrantError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            (source / "note.txt").write_text("old")
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            read = folders.grants.read_text
            entered, release = asyncio.Event(), threading.Event()
            loop = asyncio.get_running_loop()

            def paused(*args: Any) -> str:
                text = read(*args)
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError()
                return text

            with patch.object(folders.grants, "read_text", paused):
                preview = asyncio.create_task(folders.preview(grant_id, "note.txt"))
                await asyncio.wait_for(entered.wait(), 5)
                _require_renewal(folders)
                await folders.grant(source)
                release.set()
                with self.assertRaises(GrantError):
                    await preview

    async def test_search_discards_result_spanning_renewal(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            (source / "note.txt").write_text("old")
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            entered, release = asyncio.Event(), asyncio.Event()
            original_list = folders.list_folders
            calls = 0

            async def paused_list() -> list[dict]:
                nonlocal calls
                calls += 1
                if calls == 2:
                    entered.set()
                    await release.wait()
                return await original_list()

            rows = [{"grant_id": grant_id, "path": "note.txt", "ordinal": 0, "content": "old", "score": 1, "source_hash": hashlib.sha256(b"old").hexdigest()}]
            with (
                patch.object(folders, "list_folders", paused_list),
                patch.object(folders.store, "search", return_value=rows),
                patch.object(folders, "_embed", new_callable=AsyncMock, return_value=[[1.0]]),
            ):
                search = asyncio.create_task(folders.search("old", grant_id))
                await asyncio.wait_for(entered.wait(), 5)
                _require_renewal(folders)
                await folders.grant(source)
                release.set()
                self.assertEqual(await search, [])

    async def test_preview_drops_read_during_renewal(self) -> None:
        from ragtime.desktop_folder_grants import GrantError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            (source / "note.txt").write_text("old")
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            entered, release = asyncio.Event(), threading.Event()
            loop = asyncio.get_running_loop()
            read = folders.grants.read_text

            def blocked(*args: Any) -> str:
                result = read(*args)
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError()
                return result

            with patch.object(folders.grants, "read_text", blocked):
                preview = asyncio.create_task(folders.preview(grant_id, "note.txt"))
                await asyncio.wait_for(entered.wait(), 5)
                _require_renewal(folders)
                self.assertEqual(await folders.grant(source), grant_id)
                release.set()
                with self.assertRaises(GrantError):
                    await preview

    async def test_search_drops_read_during_renewal(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            (source / "note.txt").write_text("old")
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            rows = [{"grant_id": grant_id, "path": "note.txt", "ordinal": 0, "content": "old", "score": 1.0, "source_hash": hashlib.sha256(b"old").hexdigest()}]
            entered, release = asyncio.Event(), asyncio.Event()
            original_list = folders.list_folders
            calls = 0

            async def blocked_list() -> list[dict]:
                nonlocal calls
                calls += 1
                if calls == 2:
                    entered.set()
                    await release.wait()
                return await original_list()

            with (
                patch.object(folders, "list_folders", blocked_list),
                patch.object(folders.store, "search", return_value=rows),
                patch.object(folders, "_embed", new_callable=AsyncMock, return_value=[[1.0]]),
            ):
                search = asyncio.create_task(folders.search("old", grant_id))
                await asyncio.wait_for(entered.wait(), 5)
                _require_renewal(folders)
                self.assertEqual(await folders.grant(source), grant_id)
                release.set()
                self.assertEqual(await search, [])

    async def test_scan_waits_for_renewal_save(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            folders.grants = type(folders.grants)(root / "profile")
            _require_renewal(folders)
            entered, release, index_entered = asyncio.Event(), threading.Event(), asyncio.Event()
            loop = asyncio.get_running_loop()
            save = folders.grants.grant

            def blocked_save(*args: Any, **kwargs: Any) -> str:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError()
                return save(*args, **kwargs)

            async def blocked_index(_id: str) -> None:
                index_entered.set()

            listed = asyncio.Event()
            original_list = folders.list_folders

            async def observed_list() -> list[dict]:
                listed.set()
                return await original_list()

            with (
                patch.object(folders.grants, "grant", blocked_save),
                patch.object(folders, "_index", blocked_index),
                patch.object(folders, "list_folders", observed_list),
            ):
                renewal = asyncio.create_task(folders.grant(source))
                await asyncio.wait_for(entered.wait(), 5)
                scan = asyncio.create_task(folders.scan(grant_id))
                barrier = loop.create_future()
                loop.call_soon(barrier.set_result, None)
                await barrier
                blocked = not listed.is_set()
                release.set()
                self.assertEqual(await renewal, grant_id)
                await scan
                await asyncio.wait_for(index_entered.wait(), 5)
                self.assertTrue(blocked)

    async def test_renewal_refuses_folder_swapped_during_cancel(self) -> None:
        from ragtime.desktop_folder_grants import GrantError
        from ragtime.desktop_folders import DesktopFolders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            folder = root / "notes"
            folder.mkdir()
            (folder / "note.txt").write_text("original")
            folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(folder)
            folders.grants = type(folders.grants)(root / "profile")
            _require_renewal(folders)

            async def swap(_id: str) -> None:
                folder.rename(root / "old")
                folder.mkdir()
                (folder / "note.txt").write_text("replacement")

            with patch.object(folders, "cancel", side_effect=swap) as cancel:
                with self.assertRaises(GrantError):
                    await folders.grant(folder)
            cancel.assert_awaited_once_with(grant_id)
            with self.assertRaises(GrantError):
                folders.grants.read_text(grant_id, "note.txt")

    async def test_reselect_route_and_renewal_preserve_id_without_scanning(self) -> None:
        from ragtime.desktop_folders import DesktopFolders, router

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            profile = root / "profile"
            profile.mkdir()
            folder = root / "notes"
            folder.mkdir()
            (folder / "note.txt").write_text("old")
            with patch("ragtime.desktop_folders.FolderStore"):
                folders = DesktopFolders(profile, root, "unused")
            grant_id = folders.grants.grant(folder)
            folders.grants = type(folders.grants)(profile)
            _require_renewal(folders)
            store = cast(Any, folders.store)
            store.search.return_value = [
                {"grant_id": grant_id, "path": "note.txt", "ordinal": 0, "content": "old", "score": 1.0, "source_hash": hashlib.sha256(b"old").hexdigest()}
            ]
            app = FastAPI()
            app.state.folders = folders
            app.include_router(router)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.get("/desktop/folders")
            self.assertEqual(response.json()[0]["state"], "reselect")
            self.assertEqual(
                response.json()[0]["error"],
                "Ragtime can't confirm that this is the same folder. Select it again to keep using its index.",
            )
            (folder / "note.txt").write_text("new")
            with patch.object(folders, "cancel", new_callable=AsyncMock) as cancel, patch.object(folders, "scan", new_callable=AsyncMock) as scan:
                self.assertEqual(await folders.grant(folder), grant_id)
                cancel.assert_awaited_once_with(grant_id)
                scan.assert_not_awaited()
            self.assertEqual(folders.grants.read_text(grant_id, "note.txt"), "new")
            with patch.object(folders, "_embed", new_callable=AsyncMock, return_value=[[1.0]]):
                self.assertEqual(await folders.search("old", grant_id), [])
            store.publish.assert_not_called()
            other = root / "other"
            other.mkdir()
            with patch.object(folders, "scan", new_callable=AsyncMock) as scan:
                other_id = await folders.grant(other)
                self.assertNotEqual(other_id, grant_id)
                scan.assert_awaited_once_with(other_id)
            await folders.close()


class FolderSourceSeamTests(unittest.IsolatedAsyncioTestCase):
    """Stats-cache epochs, renewal-only grants, drafts, and the external-source seam."""

    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.notes = self.root / "notes"
        self.notes.mkdir()
        (self.notes / "a.txt").write_text("alpha note")
        with patch("ragtime.desktop_folders.FolderStore"):
            self.folders = DesktopFolders(self.root / "profile", self.root, "unused")
        self.addAsyncCleanup(self.folders.close)
        self.store = cast(Any, self.folders.store)
        self.store.stats.return_value = {}
        self.grant_id = self.folders.grants.grant(self.notes)
        self.stats = {"file_count": 1, "chunk_count": 1, "size_bytes": 10, "last_indexed_at": None, "embedded_count": 0, "fingerprint": ""}

    def _client(self) -> httpx.AsyncClient:
        from ragtime.desktop_folders import router

        app = FastAPI()
        app.state.folders = self.folders
        app.include_router(router)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def test_stats_fetch_overlapping_a_write_is_not_cached(self) -> None:
        def stats_then_write(_keys: list[str]) -> dict:
            self.folders._invalidate_stats(self.grant_id)
            return {self.grant_id: self.stats}

        self.store.stats.side_effect = stats_then_write
        self.assertEqual(self.folders.cached_stats([self.grant_id]), {})
        self.assertNotIn(self.grant_id, self.folders._stats_cache)
        self.store.stats.side_effect = None
        self.store.stats.return_value = {self.grant_id: self.stats}
        self.assertEqual(self.folders.cached_stats([self.grant_id]), {self.grant_id: self.stats})

    async def test_grant_route_refuses_new_folders_and_accepts_renewals_only(self) -> None:
        other = self.root / "other"
        other.mkdir()
        with patch.object(self.folders, "scan", new_callable=AsyncMock) as scan:
            async with self._client() as client:
                refused = await client.post("/desktop/folders/grant", json={"path": str(other)})
                self.assertEqual(refused.status_code, 422)
                self.assertEqual(refused.json()["detail"], "Select the original folder to restore access, or use Add a folder.")
                self.assertEqual(len(self.folders.grants.list_grants()), 1)
                self.notes.rename(self.root / "previous")
                self.notes.mkdir()
                (self.notes / "a.txt").write_text("replacement")
                restored = await client.post("/desktop/folders/grant", json={"path": str(self.notes)})
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.json(), {"id": self.grant_id})
        scan.assert_not_awaited()

    async def test_grant_route_reports_network_drive_refusal(self) -> None:
        from ragtime.desktop_folder_grants import GrantNetworkDriveError

        with patch.object(self.folders.grants, "select", side_effect=GrantNetworkDriveError("network")):
            async with self._client() as client:
                response = await client.post("/desktop/folders/grant", json={"path": str(self.notes)})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": NETWORK_DRIVE_DETAIL, "code": "network_drive_unsupported"})

    async def test_analyze_route_reviews_granted_folder_and_rejects_unknown_ids(self) -> None:
        async with self._client() as client:
            response = await client.post(f"/desktop/folders/{self.grant_id}/analyze", json={"include_code": False})
            missing = await client.post("/desktop/folders/missing/analyze")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "notes")
        self.assertEqual(missing.status_code, 422)

    async def test_external_publish_forwards_before_commit_and_invalidates_stats(self) -> None:
        self.store.inventory.return_value = FolderInventory("", {})
        self.folders._stats_cache["git:src"] = self.stats
        commit = MagicMock()

        async def read(path: str) -> str:
            return f"text of {path}"

        result = await self.folders.index_external_source(
            "git:src",
            mode="text",
            files={"a.md": "sig-a"},
            read_file=read,
            is_cancelled=lambda: False,
            before_commit=commit,
        )
        self.assertEqual(result, {"semantic_available": False, "processed": 1, "skipped": 0})
        args = self.store.publish.call_args
        self.assertEqual(args.args[0], "git:src")
        self.assertIs(args.kwargs["before_commit"], commit)
        self.assertNotIn("git:src", self.folders._stats_cache)

    async def test_unchanged_external_source_only_touches_index_with_before_commit(self) -> None:
        self.store.inventory.return_value = FolderInventory("", {})
        commit = MagicMock()
        await self.folders.index_external_source(
            "git:src",
            mode="text",
            files={},
            read_file=AsyncMock(),
            is_cancelled=lambda: False,
            before_commit=commit,
        )
        self.store.touch_indexed.assert_called_once_with("git:src", "", before_commit=commit)
        self.store.publish.assert_not_called()

    async def test_unreadable_external_file_is_skipped_and_its_old_chunks_removed(self) -> None:
        self.store.inventory.return_value = FolderInventory("", {"a.md": FileState("old", 1, False)})

        async def unreadable(_path: str) -> str:
            raise OSError("gone")

        result = await self.folders.index_external_source(
            "git:src",
            mode="text",
            files={"a.md": "new"},
            read_file=unreadable,
            is_cancelled=lambda: False,
        )
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(self.store.publish.call_args.args[1].removed, {"a.md"})

    async def test_cancelled_external_source_publishes_nothing(self) -> None:
        self.store.inventory.return_value = FolderInventory("", {})
        result = await self.folders.index_external_source(
            "git:src",
            mode="text",
            files={},
            read_file=AsyncMock(),
            is_cancelled=lambda: True,
        )
        self.assertTrue(result["cancelled"])
        self.store.publish.assert_not_called()
        self.store.touch_indexed.assert_not_called()

    async def test_search_store_keys_returns_only_rows_whose_source_still_matches(self) -> None:
        good = "good text"
        self.store.search.return_value = [
            {"grant_id": "git:abc", "path": "a.md", "ordinal": 0, "content": good, "score": 1.0, "source_hash": hashlib.sha256(good.encode()).hexdigest()},
            {"grant_id": "git:abc", "path": "b.md", "ordinal": 0, "content": "stale", "score": 0.9, "source_hash": "x"},
        ]

        async def verify(_key: str, path: str) -> str | None:
            return good if path == "a.md" else "changed"

        hits = await self.folders.search_store_keys("good", ["git:abc"], hybrid_keys=[], code_keys=[], verify_file=verify)
        self.assertEqual([hit["path"] for hit in hits], ["a.md"])

    async def test_prune_and_remove_store_keys_drop_cached_stats(self) -> None:
        self.folders._stats_cache.update({"git:keep": self.stats, "git:drop": self.stats, self.grant_id: self.stats})
        self.folders.prune_external_keys("git:", ["git:keep"])
        self.assertEqual(set(self.folders._stats_cache), {"git:keep", self.grant_id})
        self.store.prune_prefix.assert_called_once_with("git:", ["git:keep"])
        self.store.prune_prefix.side_effect = OSError("offline")
        self.folders.prune_external_keys("git:", [])
        self.folders.remove_store_key(self.grant_id)
        self.store.remove.assert_called_once_with(self.grant_id)
        self.assertNotIn(self.grant_id, self.folders._stats_cache)

    async def test_scanning_reflects_attached_git_sources(self) -> None:
        git = MagicMock()
        git.scanning = True
        self.assertFalse(self.folders.scanning)
        self.folders.attach_git_sources(git)
        self.assertTrue(self.folders.scanning)

    async def test_search_and_preview_routes_dispatch_by_source_id(self) -> None:
        git_row = {"grant_id": "git:abc", "path": "README.md", "ordinal": 0, "content": "readme", "score": 0.9, "source_id": "git:abc", "source_kind": "git"}
        git = MagicMock()
        git.scanning = False
        git.search = AsyncMock(return_value=[git_row])
        git.preview = AsyncMock(return_value="git text")
        self.folders.attach_git_sources(git)
        folder_row = {"grant_id": self.grant_id, "path": "a.txt", "ordinal": 0, "content": "alpha", "score": 0.5}
        with patch.object(self.folders, "search", AsyncMock(return_value=[folder_row])):
            async with self._client() as client:
                git_hits = await client.post("/desktop/folders/search", json={"query": "readme", "source_id": "git:abc"})
                tagged = await client.post("/desktop/folders/search", json={"query": "alpha", "grant_id": self.grant_id})
                merged = await client.post("/desktop/folders/search", json={"query": "alpha"})
                mismatch = await client.post("/desktop/folders/search", json={"query": "alpha", "grant_id": self.grant_id, "source_id": "git:abc"})
                preview_git = await client.post("/desktop/folders/preview", json={"path": "README.md", "source_id": "git:abc"})
                preview_none = await client.post("/desktop/folders/preview", json={"path": "a.txt"})
        git.search.assert_any_await("readme", "abc", local=True)
        self.assertEqual(git_hits.json(), [git_row])
        self.assertEqual(tagged.json()[0]["source_id"], f"folder:{self.grant_id}")
        self.assertEqual(tagged.json()[0]["source_kind"], "folder")
        git.search.assert_any_await("alpha", None, local=True)
        self.assertEqual([row["source_id"] for row in merged.json()], ["git:abc", f"folder:{self.grant_id}"])
        self.assertEqual(mismatch.status_code, 422)
        self.assertEqual(preview_git.json(), {"content": "git text"})
        self.assertEqual(preview_none.status_code, 422)

    async def test_renewal_revoked_before_its_lock_refuses_and_creates_no_grant(self) -> None:
        self.notes.rename(self.root / "previous")
        self.notes.mkdir()
        (self.notes / "a.txt").write_text("replacement")
        real_select = self.folders.grants.select
        calls = 0

        def select_then_revoke(path: Path) -> Any:
            nonlocal calls
            calls += 1
            selection = real_select(path)
            if calls == 2:  # The renewal's first look; the revocation lands before its lock and re-check.
                self.folders.grants.revoke(self.grant_id)
            return selection

        with (
            patch.object(self.folders.grants, "select", select_then_revoke),
            patch.object(self.folders.grants, "grant", new_callable=MagicMock) as grant,
            patch.object(self.folders, "scan", new_callable=AsyncMock) as scan,
        ):
            async with self._client() as client:
                response = await client.post("/desktop/folders/grant", json={"path": str(self.notes)})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.folders.grants.list_grants(), [])
        grant.assert_not_called()
        scan.assert_not_awaited()

    async def test_all_sources_search_keeps_literal_first_folder_order(self) -> None:
        def folder_row(path: str, score: float) -> dict:
            return {"grant_id": self.grant_id, "path": path, "ordinal": 0, "content": path, "score": score}

        literal, later = folder_row("literal.txt", 0.1), folder_row("later.txt", 0.9)
        git = MagicMock()
        git.scanning = False
        git.search = AsyncMock(
            return_value=[
                {"grant_id": "git:abc", "path": "README.md", "ordinal": 0, "content": "readme", "score": 0.5, "source_id": "git:abc", "source_kind": "git"}
            ]
        )
        self.folders.attach_git_sources(git)
        with patch.object(self.folders, "search", AsyncMock(return_value=[literal, later])):
            async with self._client() as client:
                mixed = await client.post("/desktop/folders/search", json={"query": "text"})
                git.search.return_value = []
                folders_only = await client.post("/desktop/folders/search", json={"query": "text"})
        self.assertEqual(len(mixed.json()), 3)
        self.assertEqual([row["path"] for row in mixed.json() if row["source_kind"] == "folder"], ["literal.txt", "later.txt"])
        self.assertEqual([row["path"] for row in folders_only.json()], ["literal.txt", "later.txt"])

    async def test_concurrent_invalidation_never_breaks_cached_stats(self) -> None:
        self.store.stats.return_value = {self.grant_id: self.stats}
        stop = threading.Event()
        failures: list[object] = []

        def churn() -> None:
            while not stop.is_set():
                self.folders._invalidate_stats(self.grant_id)

        worker = threading.Thread(target=churn, daemon=True)
        worker.start()
        try:
            for _ in range(2000):
                try:
                    stats = self.folders.cached_stats([self.grant_id])
                except Exception as exc:
                    failures.append(exc)
                    break
                if stats not in ({}, {self.grant_id: self.stats}):
                    failures.append(stats)
                    break
        finally:
            stop.set()
            worker.join(5)
        self.assertEqual(failures, [])
        self.assertEqual(self.folders.cached_stats([self.grant_id]), {self.grant_id: self.stats})

    async def test_source_revision_is_passed_through_only_when_given(self) -> None:
        self.store.inventory.return_value = FolderInventory("", {})
        await self.folders.index_external_source("git:src", mode="text", files={}, read_file=AsyncMock(), is_cancelled=lambda: False)
        self.assertNotIn("source_revision", self.store.touch_indexed.call_args.kwargs)
        await self.folders.index_external_source(
            "git:src",
            mode="text",
            files={},
            read_file=AsyncMock(),
            is_cancelled=lambda: False,
            source_revision="rev1",
        )
        self.assertEqual(self.store.touch_indexed.call_args.kwargs["source_revision"], "rev1")


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires a local payload including the pinned ONNX model")
class DesktopFoldersTests(unittest.IsolatedAsyncioTestCase):
    async def test_restart_preserves_real_index_rows(self) -> None:
        from ragtime import desktop_folder_grants as grants_module

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            profile, source = root / "profile", root / "Documents"
            source.mkdir()
            (source / "note.txt").write_text("persistent original text")
            async with open_desktop_storage(profile, payload, secrets.token_urlsafe(32)) as url:
                label = profile.stat().st_dev
                folders = _folders(profile, payload, url, label)
                with patch.object(folders, "_embed", side_effect=_embed_fixture):
                    grant_id = await folders.grant(source)
                    await folders.wait(grant_id)
                rows = _rows(url, grant_id)
                self.assertTrue(rows)
                await folders.close()
                inode = source.stat().st_ino
                real_fstat = os.fstat
                for index, device in enumerate((label + 100, label + 200, label)):
                    restarted = _folders(profile, payload, url, label)

                    def fstat(fd: int) -> os.stat_result:
                        result = real_fstat(fd)
                        if result.st_ino != inode:
                            return result
                        parts = list(result)
                        parts[2] = device
                        return os.stat_result(parts)

                    with (
                        patch.object(grants_module.os, "fstat", side_effect=fstat),
                        patch.object(restarted.grants, "_profile_device", return_value=device, create=True),
                        patch.object(restarted, "_embed", side_effect=_embed_fixture),
                    ):
                        self.assertEqual(list(restarted.grants.paths(grant_id)), ["note.txt"])
                        self.assertEqual(restarted.grants.read_text(grant_id, "note.txt"), "persistent original text")
                        self.assertEqual((await restarted.search("persistent", grant_id))[0]["content"], "persistent original text")
                        other = root / f"other-{index}"
                        other.mkdir()
                        (other / "new.txt").write_text("additional index")
                        other_id = await restarted.grant(other)
                        await restarted.wait(other_id)
                        self.assertEqual((await restarted.list_folders())[-1]["state"], "ready")
                        self.assertEqual(_rows(url, grant_id), rows)
                        await restarted.scan(grant_id)
                        await restarted.wait(grant_id)
                        self.assertEqual(next(row for row in await restarted.list_folders() if row["id"] == grant_id)["state"], "ready")
                        self.assertEqual((await restarted.search("persistent", grant_id))[0]["content"], "persistent original text")
                        rows = _rows(url, grant_id)
                        self.assertTrue(rows)
                    await restarted.close()

    async def test_renewal_waits_for_running_scan_and_preserves_real_rows(self) -> None:
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            profile, source = root / "profile", root / "Documents"
            source.mkdir()
            (source / "changed.txt").write_text("old changed content")
            (source / "deleted.txt").write_text("old deleted content")
            async with open_desktop_storage(profile, payload, secrets.token_urlsafe(32)) as url:
                initial = _folders(profile, payload, url, profile.stat().st_dev)
                with patch.object(initial, "_embed", side_effect=_embed_fixture):
                    grant_id = await initial.grant(source)
                    await initial.wait(grant_id)
                rows = _rows(url, grant_id)
                self.assertEqual(len(rows), 2)
                await initial.close()
                folders = _folders(profile, payload, url, None)
                entered, release, cancelling = asyncio.Event(), asyncio.Event(), asyncio.Event()
                original_cancel = folders.cancel

                async def blocked(texts: list[str], *, query: bool = False) -> list[list[float]]:
                    entered.set()
                    await release.wait()
                    return await _embed_fixture(texts, query=query)

                async def observed_cancel(identifier: str) -> None:
                    cancelling.set()
                    await original_cancel(identifier)

                # An external selection is needed to start a scan, then it becomes
                # unproven while the already-running scan is suspended.
                folders.grants.grant(source, renew_id=grant_id)
                (source / "changed.txt").write_text("pending update")
                with patch.object(folders, "_embed", side_effect=blocked), patch.object(folders, "cancel", side_effect=observed_cancel):
                    await folders.scan(grant_id)
                    await asyncio.wait_for(entered.wait(), timeout=10)
                    _require_renewal(folders)
                    (source / "changed.txt").write_text("new content")
                    (source / "deleted.txt").unlink()
                    renewing = asyncio.create_task(folders.grant(source))
                    await asyncio.wait_for(cancelling.wait(), timeout=10)
                    self.assertFalse(renewing.done())
                    release.set()
                    self.assertEqual(await asyncio.wait_for(renewing, timeout=10), grant_id)
                self.assertFalse(folders.scanning)
                self.assertEqual(_rows(url, grant_id), rows)
                with patch.object(folders, "_embed", side_effect=_embed_fixture):
                    self.assertEqual(await folders.search("old", grant_id), [])
                self.assertEqual(_rows(url, grant_id), rows)
                await folders.close()

    async def test_offline_scan_search_refresh_and_revocation(self) -> None:
        from ragtime.desktop_folders import DesktopFolders

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "Documents"
            source.mkdir()
            (source / "SAMPLE-210.md").write_text("A replacement exhaust filter for the engine.", encoding="utf-8")
            (source / "inside.json").write_text('{"api_key":"sample-secret-value"}', encoding="utf-8")
            (source / "lunch.txt").write_text("Sandwiches are on the menu.", encoding="utf-8")
            async with open_desktop_storage(root / "profile", payload, secrets.token_urlsafe(32)) as url:
                folders = DesktopFolders(root / "profile", payload, url)
                try:
                    grant_id = await folders.grant(source)
                    await asyncio.wait_for(folders.wait(grant_id), timeout=45)
                    self.assertEqual((await folders.list_folders())[0]["state"], "ready")
                    self.assertEqual((await folders.search("SAMPLE-210"))[0]["path"], "SAMPLE-210.md")
                    self.assertEqual((await folders.search("automotive pollution control"))[0]["path"], "SAMPLE-210.md")
                    self.assertNotIn("inside.json", {row["path"] for row in await folders.search("api_key")})
                    (source / "SAMPLE-210.md").unlink()
                    self.assertNotIn("SAMPLE-210.md", {row["path"] for row in await folders.search("filter")})
                    await folders.remove(grant_id)
                    self.assertEqual(await folders.search("sandwich"), [])
                    self.assertTrue((source / "lunch.txt").is_file())
                finally:
                    await folders.close()
