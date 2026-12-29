"""Run the admitted ASGI and repository paths in a fresh desktop process."""

from __future__ import annotations

import asyncio
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any


class _NoGeneratedClient(MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> ModuleSpec | None:
        if fullname == "prisma" or fullname.startswith("prisma."):
            raise ModuleNotFoundError("Generated client unavailable in desktop")
        return None


@unittest.skipUnless(
    os.getenv("RAGTIME_DESKTOP_TEST_MAINTAINED") and os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires the assembled maintained desktop graph"
)
class DesktopHandlerTests(unittest.TestCase):
    def test_admitted_workflows_without_generated_client(self) -> None:
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Failed to", result.stdout + result.stderr)
        self.assertNotIn("synthetic-provider-secret", result.stdout + result.stderr)


async def _chat_fixture(db: Any, owner: Any, client: Any) -> None:
    from ragtime.core.usage_accounting import bind_usage_attempt_task, create_usage_attempt, finalize_usage_attempt  # inline-import: keep
    from ragtime.indexer.models import ChatTaskStatus  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep
    from ragtime.indexer.routes import _resolve_selected_tool_ids_for_request  # inline-import: keep

    conv = await repository.create_conversation("Fixture", model="offline-fixture", user_id=owner.id)
    _, selection, _ = await _resolve_selected_tool_ids_for_request(conv, owner, None, "viewer")
    assert not selection
    path = f"/indexes/conversations/{conv.id}"
    updated = await client.patch(f"{path}/title", json={"title": "Stored fixture"})
    assert updated.status_code == 200, updated.status_code
    assert updated.json()["title"] == "Stored fixture"
    assert (await client.get(path)).json()["id"] == conv.id
    assert (await client.get("/indexes/conversations/count")).status_code == 200
    assert (await client.get("/indexes/conversations/summaries")).status_code == 200
    assert await repository.add_message(conv.id, "user", "Question")
    assert await repository.add_message(conv.id, "assistant", "Original reply")
    assert await db.conversationmessagesnapshotlink.find_many(where={"conversationId": conv.id}) == []
    branch = await repository.create_conversation_branch(conv.id, 1, user_id=owner.id)
    assert branch and branch.id
    assert await repository.add_message(conv.id, "assistant", "Alternative reply")
    switched = await repository.switch_conversation_branch(conv.id, branch.id)
    assert switched and switched.messages[-1].content == "Original reply"
    assert (await client.get(f"{path}/branches")).status_code == 200
    assert (await client.get(f"{path}/latest-exchange")).status_code == 200
    other = await db.user.create(data={"username": "local:other", "authProvider": "local", "role": "user"})
    private = await repository.create_conversation("Other fixture", model="offline-fixture", user_id=other.id)
    denied = await client.get(f"/indexes/conversations/{private.id}")
    assert denied.status_code in (403, 404), denied.status_code
    assert private.id not in (await client.get("/indexes/conversations")).text

    async def enqueue(message: str) -> tuple[str, Any]:
        return await repository.enqueue_chat_message(conv.id, user_id=owner.id, workspace_id=None, message=message, segments=[], request_context={})

    state, (_, task) = await enqueue("turn one")
    assert state == "started"
    state, queued = await enqueue("turn two")
    assert state == "queued"
    rows, task_id, ready = await repository.list_queued_chat_messages(conv.id)
    assert not ready and task_id == task.id and rows[0].id == queued.id
    assert (await client.get(f"{path}/queue")).status_code == 200
    attempt_id = await create_usage_attempt(user_id=owner.id, request_source="chat", conversation_id=conv.id, input_tokens=3)
    await bind_usage_attempt_task(attempt_id, task.id)
    assert await repository.update_chat_task_status(task.id, ChatTaskStatus.running)
    assert await repository.update_chat_task_streaming_state(task.id, "partial", [], [], current_version=1)
    assert await repository.complete_chat_task(task.id, "final", [], [], current_version=2)
    completed = await repository.get_chat_task(task.id)
    assert completed and completed.status == ChatTaskStatus.completed and completed.response_content == "final"
    await finalize_usage_attempt(attempt_id, status="completed", output_tokens=5)
    attempt = await db.userusageattempt.find_unique(where={"id": attempt_id})
    assert attempt.chatTaskId == task.id and attempt.totalTokens == 8 and attempt.finalizedAt
    state, (_, _, next_task) = await repository.claim_queued_chat_message(conv.id, expected_item_id=queued.id)
    assert state == "started"
    assert await repository.cancel_chat_task(next_task.id)
    assert (await repository.list_queued_chat_messages(conv.id))[0] == []


async def _concurrent_claims(owner_id: str) -> None:
    from ragtime.indexer.repository import repository  # inline-import: keep

    conv = await repository.create_conversation("Concurrent claims", model="offline-fixture", user_id=owner_id)

    async def enqueue(message: str) -> tuple[str, Any]:
        return await repository.enqueue_chat_message(conv.id, user_id=owner_id, workspace_id=None, message=message, segments=[], request_context={})

    results = dict(await asyncio.gather(enqueue("turn one"), enqueue("turn two")))
    assert set(results) == {"started", "queued"}
    rows, task_id, ready = await repository.list_queued_chat_messages(conv.id)
    assert not ready and task_id == results["started"][1].id and [row.id for row in rows] == [results["queued"].id]


async def _application_fixture(context: Any) -> None:
    import httpx  # inline-import: keep

    from ragtime.application import create_desktop_app  # inline-import: keep
    from ragtime.core.database import get_db  # inline-import: keep
    from ragtime.indexer.repository import repository  # inline-import: keep

    app = create_desktop_app(context, 41565)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:41565", trust_env=False) as client,
    ):
        db = await get_db()
        assert (await client.get("/auth/me")).status_code == 401
        client.headers["Authorization"] = f"Bearer {context.launch_token}"
        assert (await client.get("/health")).status_code == 200
        owner = app.state.desktop_owner
        assert owner.role == "user" and not owner.passwordHash and not owner.userspaceGenerationEnabled
        assert (await client.get("/auth/me")).json()["id"] == owner.id
        response = await client.patch("/auth/me", json={"theme_pack": "modern"})
        assert response.status_code == 200 and response.json()["theme_pack"] == "modern"
        await repository.update_settings({"openai_compatible_api_key": "synthetic-provider-secret", "allowed_chat_models": ["offline-fixture"]})
        row = await db.appsettings.find_unique(where={"id": "default"})
        assert row is not None
        assert row.openaiCompatibleApiKey.startswith("enc::")
        assert row.allowedChatModels == ["offline-fixture"]
        assert "synthetic-provider-secret" not in (await client.get("/desktop/profile")).text
        await _chat_fixture(db, owner, client)
        await _concurrent_claims(owner.id)
    assert not db.is_connected()


async def _main() -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_storage  # inline-import: keep

    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    with tempfile.TemporaryDirectory(prefix="desktop-handlers 測試 ") as directory:
        root = Path(directory).resolve()
        context = LaunchContext(1, root, payload, secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(32), root / "cert", root / "key")
        select_desktop_profile(context)
        async with open_desktop_storage(root, payload, context.database_secret) as url:
            set_desktop_database_url(url)
            await _application_fixture(context)


if __name__ == "__main__":
    sys.meta_path.insert(0, _NoGeneratedClient())
    asyncio.run(_main())
