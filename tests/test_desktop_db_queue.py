"""Deterministic cancellation boundaries against disposable desktop PostgreSQL."""

from __future__ import annotations

import asyncio
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest import mock


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires the disposable desktop storage payload")
class DesktopQueueTests(unittest.TestCase):
    def _run(self, scenario: str) -> None:
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), scenario], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cancel_before_commit_rolls_back_consumed_head_and_append(self) -> None:
        self._run("rollback")

    def test_cancel_after_commit_settles_fifo_head_before_shutdown_and_reraises(self) -> None:
        self._run("committed")

    def test_cancelled_unknown_commit_surfaces_error_without_replay(self) -> None:
        self._run("unknown")

    def test_lost_ack_reconciles_on_fresh_connection_even_while_only_slot_drains(self) -> None:
        self._run("lost_ack")

    def test_lost_ack_without_cancellation_preserves_running_and_replacement_tasks(self) -> None:
        self._run("replacement")

    def test_unavailable_reconciliation_defers_to_startup_without_replay(self) -> None:
        self._run("unavailable")

    def test_large_queue_and_edit_messages_not_in_prepared_statements(self) -> None:
        self._run("inventory")


async def _enqueue(conversation_id: str, message: str) -> tuple[str, Any]:
    from ragtime.indexer.repository import repository  # inline-import: keep

    return await repository.enqueue_chat_message(conversation_id, user_id="owner", workspace_id=None, message=message, segments=[], request_context={})


async def _seed_queue(conversation_id: str) -> None:
    from ragtime.indexer.repository import repository  # inline-import: keep

    _, (_, first) = await _enqueue(conversation_id, "active")
    assert (await _enqueue(conversation_id, "head"))[0] == "queued"
    assert (await _enqueue(conversation_id, "tail"))[0] == "queued"
    assert await repository.cancel_chat_task(first.id)


async def _rollback(db: Any, conversation_id: str) -> None:
    from ragtime.indexer.repository import repository  # inline-import: keep

    await _seed_queue(conversation_id)
    # This conversion occurs after the task, appended user message and FIFO
    # deletion, but still inside the transaction body.
    with mock.patch.object(repository, "_prisma_task_to_model", side_effect=asyncio.CancelledError):
        with unittest.TestCase().assertRaises(asyncio.CancelledError):
            await repository.claim_queued_chat_message(conversation_id)
    items, active, held = await repository.list_queued_chat_messages(conversation_id)
    assert [item.message for item in items] == ["head", "tail"] and active is None and held
    row = await db.conversation.find_unique(where={"id": conversation_id})
    assert [message["content"] for message in row.messages] == ["active"]
    assert len(await db.chattask.find_many(where={"conversationId": conversation_id})) == 1


async def _committed(db: Any, conversation_id: str) -> None:
    import psycopg  # inline-import: keep

    from ragtime.indexer.repository import repository  # inline-import: keep

    await _seed_queue(conversation_id)
    committed = threading.Event()
    release = threading.Event()
    original = psycopg.Connection.commit

    def pause_after_commit(connection: Any) -> None:
        original(connection)
        if not committed.is_set():
            committed.set()
            assert release.wait(10)

    with mock.patch.object(psycopg.Connection, "commit", pause_after_commit):
        claim = asyncio.create_task(repository.claim_queued_chat_message(conversation_id))
        try:
            assert await asyncio.to_thread(committed.wait, 5)
            async with db.tx(timeout=timedelta(seconds=10)) as lock:
                rows = await lock.query_raw("SELECT id FROM chat_tasks WHERE conversation_id=$1 AND status='pending' FOR UPDATE", conversation_id)
                assert len(rows) == 1
                claim.cancel()
                release.set()
                # Hold the exact pending task until a second cancellation and
                # pool shutdown overlap the real settlement statement.
                async with asyncio.timeout(5):
                    while not claim.done():
                        if await db.query_raw("SELECT pid FROM pg_stat_activity WHERE usename=current_user AND wait_event_type='Lock'"):
                            break
                        await asyncio.sleep(0.01)
                assert not claim.done(), "committed claim escaped without settlement"
                claim.cancel()
                shutdown = asyncio.create_task(db.disconnect())
                await asyncio.sleep(0)
                assert not shutdown.done()
            with unittest.TestCase().assertRaises(asyncio.CancelledError):
                await claim
            await shutdown
        finally:
            release.set()
    await db.connect()
    task = await db.chattask.find_unique(where={"id": rows[0]["id"]})
    assert task.status == "cancelled" and task.completedAt is not None
    row = await db.conversation.find_unique(where={"id": conversation_id})
    assert row.activeTaskId is None and [m["content"] for m in row.messages] == ["active", "head"]
    items, active, held = await repository.list_queued_chat_messages(conversation_id)
    assert [item.message for item in items] == ["tail"] and active is None and held
    assert (await repository.claim_queued_chat_message(conversation_id, expected_item_id="stale"))[0] == "changed"
    status, (item, _, next_task) = await repository.claim_queued_chat_message(conversation_id)
    assert status == "started" and item.message == "tail" and next_task.id != task.id
    assert await repository.cancel_chat_task(task.id) is None
    row = await db.conversation.find_unique(where={"id": conversation_id})
    assert row.activeTaskId == next_task.id and [m["content"] for m in row.messages] == ["active", "head", "tail"]


async def _unknown(db: Any, conversation_id: str) -> None:
    import psycopg  # inline-import: keep

    from ragtime.desktop_db_driver import DesktopDatabaseError  # inline-import: keep

    started = threading.Event()
    release = threading.Event()
    attempts = 0

    def fail_commit(_connection: Any) -> None:
        nonlocal attempts
        attempts += 1
        started.set()
        assert release.wait(10)
        raise psycopg.OperationalError("synthetic lost reply")

    with mock.patch.object(psycopg.Connection, "commit", fail_commit):
        claim = asyncio.create_task(_enqueue(conversation_id, "no replay"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            claim.cancel()
        finally:
            release.set()
        with unittest.TestCase().assertRaises(asyncio.CancelledError) as caught:
            await claim
        assert isinstance(caught.exception.__cause__, DesktopDatabaseError)
        assert "synthetic" not in str(caught.exception.__cause__)
        assert attempts == 1
    assert await db.chattask.find_many(where={"conversationId": conversation_id}) == []
    status, (_, next_task) = await _enqueue(conversation_id, "next")
    assert status == "started" and next_task.user_message == "next"


async def _lost_ack(db: Any, conversation_id: str) -> None:
    import psycopg  # inline-import: keep

    from ragtime.desktop_db_driver import DesktopCommitError  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep

    await _seed_queue(conversation_id)
    original_commit = psycopg.Connection.commit
    original_connect = psycopg.connect
    entered = threading.Event()
    release = threading.Event()
    reconnecting = threading.Event()
    allow_reconnect = threading.Event()
    commits: list[int] = []
    replacements: list[int] = []

    def lost_reply(connection: Any) -> None:
        original_commit(connection)
        commits.append(connection.info.backend_pid)
        entered.set()
        assert release.wait(8)
        raise psycopg.OperationalError("fixture: reply lost after durable commit")

    def reconnect(*args: Any, **kwargs: Any) -> Any:
        reconnecting.set()
        assert allow_reconnect.wait(8)
        connection = original_connect(*args, **kwargs)
        replacements.append(connection.info.backend_pid)
        return connection

    with mock.patch.object(psycopg.Connection, "commit", lost_reply), mock.patch.object(psycopg, "connect", reconnect):
        claim = asyncio.create_task(repository.claim_queued_chat_message(conversation_id))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            claim.cancel()
            release.set()
            assert await asyncio.to_thread(reconnecting.wait, 3), "lost ack was not reconciled"
            shutdown = asyncio.create_task(db.disconnect())
            for _ in range(2):
                claim.cancel()
                await asyncio.sleep(0)
                assert not claim.done() and not shutdown.done()
        finally:
            release.set()
            allow_reconnect.set()
        with unittest.TestCase().assertRaises(asyncio.CancelledError) as caught:
            await claim
        assert isinstance(caught.exception.__cause__, DesktopCommitError)
        await shutdown
    assert len(commits) == len(replacements) == 1 and commits != replacements
    await db.connect()
    tasks = await db.chattask.find_many(where={"conversationId": conversation_id, "userMessage": "head"})
    assert len(tasks) == 1 and tasks[0].status == "cancelled"
    items, active, held = await repository.list_queued_chat_messages(conversation_id)
    assert active is None and held and [i.message for i in items] == ["tail"]
    state, (item, conversation, _) = await repository.claim_queued_chat_message(conversation_id)
    assert state == "started" and item.message == "tail"
    assert [m.content for m in conversation.messages] == ["active", "head", "tail"]


async def _replacement(db: Any, conversation_id: str) -> None:
    import psycopg  # inline-import: keep

    from ragtime.desktop_db_driver import DesktopCommitError  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep

    original = psycopg.Connection.commit
    competing = await db.conversation.create(data={"id": "independent", "userId": "owner"})
    _, (_, independent) = await _enqueue(competing.id, "independent")
    for mutation in ("absent", "cancel", "running", "replacement"):
        entered = threading.Event()
        release = threading.Event()

        def uncertain(connection: Any) -> None:
            if entered.is_set():
                original(connection)
                return
            if mutation != "absent":
                original(connection)
            entered.set()
            assert release.wait(8)
            raise psycopg.OperationalError("synthetic missing acknowledgement")

        with mock.patch.object(psycopg.Connection, "commit", uncertain):
            claim = asyncio.create_task(_enqueue(conversation_id, mutation))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                if mutation == "running":
                    await db.chattask.update_many(where={"conversationId": conversation_id, "status": "pending"}, data={"status": "running"})
                if mutation == "replacement":
                    await db.chattask.create(data={"id": "successor", "conversationId": conversation_id, "userMessage": "new", "status": "pending"})
                    await db.conversation.update(where={"id": conversation_id}, data={"activeTaskId": "successor"})
            finally:
                release.set()
            with unittest.TestCase().assertRaises(DesktopCommitError):
                await claim
        tasks = await db.chattask.find_many(where={"conversationId": conversation_id, "userMessage": mutation})
        row = await db.conversation.find_unique(where={"id": conversation_id})
        if mutation == "absent":
            assert tasks == [] and row.activeTaskId is None and not row.messages
        elif mutation == "running":
            assert len(tasks) == 1 and tasks[0].status == "running" and row.activeTaskId == tasks[0].id
            assert await repository.cancel_chat_task(tasks[0].id)
        else:
            assert len(tasks) == 1 and tasks[0].status == "cancelled"
            assert row.activeTaskId == ("successor" if mutation == "replacement" else None)
    assert (await db.chattask.find_unique(where={"id": independent.id})).status == "pending"
    assert (await db.chattask.find_unique(where={"id": "successor"})).status == "pending"


async def _unavailable(db: Any, conversation_id: str) -> None:
    import psycopg  # inline-import: keep

    from ragtime.desktop_db_driver import DesktopCommitError, DesktopDatabaseError  # inline-import: keep
    from ragtime.indexer.background_tasks import background_task_service  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep

    await _seed_queue(conversation_id)
    original = psycopg.Connection.commit

    def lose_reply(connection: Any) -> None:
        original(connection)
        raise psycopg.OperationalError("lost acknowledgment")

    with (
        mock.patch.object(psycopg.Connection, "commit", lose_reply),
        mock.patch.object(psycopg, "connect", side_effect=psycopg.OperationalError("synthetic endpoint unavailable")),
        unittest.TestCase().assertRaises(DesktopCommitError) as failure,
    ):
        await repository.claim_queued_chat_message(conversation_id)
    assert isinstance(failure.exception.__cause__, DesktopDatabaseError)
    assert "synthetic" not in str(failure.exception.__cause__)
    await db.disconnect()
    await db.connect()
    await background_task_service.start_chat()
    try:
        tasks = await db.chattask.find_many(where={"conversationId": conversation_id, "userMessage": "head"})
        assert len(tasks) == 1 and tasks[0].status == "interrupted"
        items, active, held = await repository.list_queued_chat_messages(conversation_id)
        assert active is None and held and [i.message for i in items] == ["tail"]
        assert not background_task_service.is_task_running(tasks[0].id)
    finally:
        await background_task_service.stop()


async def _inventory(db: Any, conversation_id: str) -> None:
    from ragtime.indexer.repository import repository  # inline-import: keep

    marker = "queue-privacy-synthetic-"
    message = marker + ("a'b $1 % 測試 " * 3000)
    before = await db.query_raw("SELECT pg_backend_pid() AS pid")
    for number in range(3):
        status, (conversation, task) = await _enqueue(conversation_id, message + str(number))
        assert status == "started" and conversation.messages[-1].content == message + str(number)
        assert await repository.cancel_chat_task(task.id)
    _, edited, _, result = await repository.create_branch_and_start_edit_resend(
        conversation_id, 1, message + "edit", branch_kind=None, user_id="owner", parent_branch_id=None, associated_snapshot_id=None
    )
    assert result == "created" and edited and [m.content for m in edited.messages] == [message + "0", message + "edit"]
    # Also cover raw statements outside the queue repository.
    for _ in range(7):
        await db.query_raw("SELECT 'queue-privacy-synthetic-raw' AS example")
    assert await db.query_raw("SELECT pg_backend_pid() AS pid") == before
    inventory = await db.query_raw("SELECT count(*) AS n FROM pg_prepared_statements WHERE position($1::text in statement)>0", marker)
    assert inventory == [{"n": 0}], inventory


async def _main(scenario: str) -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_storage  # inline-import: keep

    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    with tempfile.TemporaryDirectory(prefix="queue-commit-") as directory:
        root = Path(directory).resolve()
        context = LaunchContext(1, root, payload, secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(32), root / "cert", root / "key")
        select_desktop_profile(context)
        async with open_desktop_storage(root, payload, context.database_secret) as url:
            set_desktop_database_url(url)
            from ragtime import desktop_db_driver  # inline-import: keep
            from ragtime.core.database import db_lifespan  # inline-import: keep
            from ragtime.indexer import repository  # noqa: F401  # inline-import: keep

            slots = 1 if scenario in ("lost_ack", "unknown", "unavailable") else desktop_db_driver._POOL_SIZE
            with mock.patch.object(desktop_db_driver, "_POOL_SIZE", slots):
                async with db_lifespan() as db:
                    await db.user.create(data={"id": "owner", "username": "local:fixture"})
                    conversation = await db.conversation.create(data={"id": "queue-test", "userId": "owner"})
                    checks = {
                        "rollback": _rollback,
                        "committed": _committed,
                        "unknown": _unknown,
                        "inventory": _inventory,
                        "lost_ack": _lost_ack,
                        "replacement": _replacement,
                        "unavailable": _unavailable,
                    }
                    await checks[scenario](db, conversation.id)


if __name__ == "__main__":
    asyncio.run(_main(sys.argv[1]))
