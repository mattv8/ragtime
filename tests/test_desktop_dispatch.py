"""Committed FIFO claims must never run after their dispatch was cancelled."""

import asyncio
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires disposable desktop PostgreSQL")
class DesktopDispatchTests(unittest.TestCase):
    def test_post_schedule_cancellation_and_atomic_running_transition(self) -> None:
        flags = ["-I"] if sys.flags.isolated else []
        result = subprocess.run([sys.executable, *flags, "-B", str(Path(__file__).resolve())], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)


async def _cancel_after_schedule(db: Any, conversation_id: str) -> None:
    from ragtime.indexer import background_tasks, routes  # inline-import: keep
    from ragtime.indexer.models import ChatTaskStatus  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep

    async def enqueue(message: str) -> tuple[str, Any]:
        return await repository.enqueue_chat_message(conversation_id, user_id="owner", workspace_id=None, message=message, segments=[], request_context={})

    _, (_, first) = await enqueue("active")
    assert (await enqueue("head"))[0] == "queued"
    assert (await enqueue("tail"))[0] == "queued"
    assert await repository.cancel_chat_task(first.id)
    conversation = await repository.get_conversation(conversation_id)
    assert conversation is not None
    admission = SimpleNamespace(
        desktop_grant="synthetic",
        conversation=conversation,
        resolved_model=conversation.model,
        user=SimpleNamespace(id="owner"),
        request=object(),
        blocked_tool_names=None,
        workspace_context=None,
    )
    service = routes.background_task_service
    read_task, cancel_task = repository.get_chat_task, repository.cancel_chat_task
    reading = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    worker_resume = asyncio.Event()
    scheduled: list[str] = []
    alive_during_cleanup = []

    async def paused_read(task_id: str) -> Any:
        if asyncio.current_task() is handler:
            scheduled.append(task_id)
            reading.set()
            await asyncio.Event().wait()
        return await read_task(task_id)

    async def paused_lookup(*args: Any, **kwargs: Any) -> Any:
        await worker_resume.wait()
        return conversation

    async def settle(task_id: str) -> Any:
        alive_during_cleanup.append(service.is_task_running(task_id))
        cleaning.set()
        await release.wait()
        return await cancel_task(task_id)

    with (
        patch.object(routes, "_prepare_queued_message_dispatch", return_value=admission),
        patch.object(routes, "_apply_validated_conversation_model", return_value=conversation),
        patch.object(routes, "schedule_title_generation") as title,
        patch.object(routes, "_build_current_time_prompt_context", return_value={}),
        patch.object(routes, "_build_ui_theme_prompt_context", return_value={}),
        patch.object(routes, "_build_current_user_prompt_context", return_value={"user_id": "owner"}),
        patch.object(routes, "create_usage_attempt", return_value=None),
        patch.object(routes.rag, "desktop_tools", SimpleNamespace(can_dispatch=lambda *_: True), create=True),
        patch.object(routes.rag, "process_query_stream") as model,
        patch.object(repository, "get_conversation", side_effect=paused_lookup),
        patch.object(repository, "get_chat_task", side_effect=paused_read),
        patch.object(repository, "cancel_chat_task", side_effect=settle) as cancel,
        patch.object(background_tasks, "authorize_inbound", new=AsyncMock()),
        patch.object(background_tasks.task_event_bus, "publish") as publish,
    ):
        handler = asyncio.create_task(routes._dispatch_queue_after_normal_completion(conversation_id))
        try:
            await asyncio.wait_for(reading.wait(), 5)
            (task_id,) = scheduled
            assert service.is_task_running(task_id)
            handler.cancel()
            await asyncio.wait_for(cleaning.wait(), 5)
            handler.cancel()
            await asyncio.sleep(0)
            release.set()
            with unittest.TestCase().assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(handler, 5)
            assert alive_during_cleanup == [False], "dispatch compensated while its worker was alive"
            cancel.assert_awaited_once_with(task_id)
            worker_resume.set()
            await asyncio.sleep(0)
            assert task_id not in service._running_tasks
            title.assert_not_called()
            model.assert_not_called()
            publish.assert_not_awaited()
            task = await read_task(task_id)
            assert task and task.status == ChatTaskStatus.cancelled
            assert await repository.update_chat_task_status(task_id, ChatTaskStatus.running) is None
            items, active, held = await repository.list_queued_chat_messages(conversation_id)
            assert active is None and held and [item.message for item in items] == ["tail"]
            row = await db.conversation.find_unique(where={"id": conversation_id})
            assert [message["content"] for message in row.messages] == ["active", "head"]
        finally:
            release.set()
            await service.stop()


async def _running_fence(db: Any) -> None:
    from ragtime.indexer.models import ChatTaskStatus  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep

    conversation = await db.conversation.create(data={"id": "slot", "userId": "owner"})
    task = await repository.create_chat_task_if_idle(conversation.id, "question")
    assert task is not None
    for pointer in (None, "another-task"):
        await db.execute_raw("UPDATE conversations SET active_task_id=$1 WHERE id=$2", pointer, conversation.id)
        assert await repository.update_chat_task_status(task.id, ChatTaskStatus.running) is None
        row = await repository.get_chat_task(task.id)
        assert row and row.status == ChatTaskStatus.pending
    await db.execute_raw("UPDATE conversations SET active_task_id=$1 WHERE id=$2", task.id, conversation.id)
    running = await repository.update_chat_task_status(task.id, ChatTaskStatus.running)
    assert running and running.status == ChatTaskStatus.running
    assert await repository.update_chat_task_status(task.id, ChatTaskStatus.running) is None


async def _main() -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_storage  # inline-import: keep

    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    with tempfile.TemporaryDirectory(prefix="desktop-dispatch-") as directory:
        root = Path(directory).resolve()
        context = LaunchContext(1, root, payload, secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(32), root / "cert", root / "key")
        select_desktop_profile(context)
        async with open_desktop_storage(root, payload, context.database_secret) as url:
            set_desktop_database_url(url)
            from ragtime.core.database import db_lifespan  # inline-import: keep

            async with db_lifespan() as db:
                await db.user.create(data={"id": "owner", "username": "local:fixture"})
                chat = await db.conversation.create(data={"id": "dispatch", "userId": "owner"})
                await _cancel_after_schedule(db, chat.id)
                await _running_fence(db)


if __name__ == "__main__":
    asyncio.run(_main())
