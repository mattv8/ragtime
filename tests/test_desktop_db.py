"""Exercise the maintained desktop service against a newly provisioned profile."""

import asyncio
import logging
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import quote


class PrivateConnectionTests(unittest.TestCase):
    def test_server_exports_keep_generated_client_objects(self) -> None:
        from prisma import Json, Prisma
        from prisma.enums import ChatTaskStatus
        from prisma.models import User

        from ragtime import desktop_db_types

        self.assertIs(desktop_db_types.Prisma, Prisma)
        self.assertIs(desktop_db_types.User, User)
        self.assertIs(desktop_db_types.ChatTaskStatus, ChatTaskStatus)
        self.assertIs(desktop_db_types.Json, Json)

    def test_desktop_model_contract_imports_without_generated_client(self) -> None:
        script = """
import sys
from pathlib import Path
from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url
sys.modules['prisma'] = None
root = Path(sys.argv[1])
select_desktop_profile(LaunchContext(1, root, root, 'a'*32, 'b'*32, 'c'*32, root/'cert', root/'key'))
set_desktop_database_url('postgresql://fixture@127.0.0.1:1/ragtime')
from ragtime.desktop_db_types import ChatTaskStatus, Json, McpAuthMethod, ToolType, User
assert ChatTaskStatus.running.value == 'running'
assert str(McpAuthMethod.password) == 'password'
assert ToolType('http_api') == 'http_api'
assert Json({'a': 1}).data == {'a': 1}
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", "-c", script, directory], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_or_overridden_connection_is_rejected_before_dialling(self) -> None:
        from ragtime.desktop_db import DesktopDatabase, DesktopDatabaseError

        with tempfile.TemporaryDirectory() as directory:
            cert = Path(directory).resolve() / "fixture.crt"
            cert.write_bytes(b"not a certificate")
            url = f"postgresql://ragtime_app:synthetic@127.0.0.1:59999/ragtime?sslmode=verify-full&sslrootcert={quote(str(cert))}&connect_timeout=5"
            for invalid in (
                url.replace("verify-full", "require"),
                url.replace("ragtime_app", "ragtime_schema"),
                url.replace("127.0.0.1", "localhost"),
                url.replace("/ragtime?", "/postgres?"),
                url.replace(quote(str(cert)), "relative.crt"),
                url.replace(":59999", ":wrong"),
                url + "&hostaddr=127.0.0.2",
                url + "&sslmode=disable",
                url + "&service=other",
            ):
                with self.subTest(invalid=invalid), self.assertRaises(DesktopDatabaseError) as failure:
                    DesktopDatabase(invalid)
                self.assertNotIn("synthetic", str(failure.exception))


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires a disposable local desktop payload")
class DesktopDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from ragtime.desktop_db import DesktopDatabase
        from ragtime.desktop_storage import open_desktop_storage

        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="desktop-db 測試 "))
        self.payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        self.profile = Path(directory).resolve()
        self.url = await self.enterAsyncContext(open_desktop_storage(self.profile, self.payload, secrets.token_urlsafe(32)))
        self.db = DesktopDatabase(self.url)
        await self.db.connect()
        self.addAsyncCleanup(self.db.disconnect)

    async def test_verified_model_catalog_locking_read_and_upsert_under_runtime_role(self) -> None:
        from types import SimpleNamespace

        from ragtime import desktop_provider_catalog as catalog
        from ragtime.desktop_db import DesktopDatabaseError

        with mock.patch("ragtime.desktop_provider_catalog.desktop_launch", return_value=SimpleNamespace(encryption_key="synthetic-profile-key")):
            identity = catalog.connection_identity("openai_compatible", "https://example.com/v1", "synthetic-key")
            initial = {"openai_compatible": {"identity": identity, "models": {"openai_compatible::m1": 8192}}}
            updated = {"openai_compatible": {"identity": identity, "models": {"openai_compatible::m1": 16384, "openai_compatible::m2": 32768}}}
            async with self.db.tx() as tx:
                self.assertEqual(await tx.query_raw("SELECT id FROM desktop_verified_models WHERE id = 1 FOR SHARE"), [])
                self.assertEqual(await catalog.load(tx), {})
                await catalog.save(tx, initial)
                self.assertEqual(await catalog.load(tx), initial)
                await catalog.save(tx, updated)
            async with self.db.tx() as tx:
                self.assertEqual(await tx.query_raw("SELECT id FROM desktop_verified_models WHERE id = 1 FOR SHARE"), [{"id": 1}])
                self.assertEqual(await catalog.load(tx), updated)
        with self.assertRaises(DesktopDatabaseError) as failure:
            await self.db.execute_raw("DELETE FROM desktop_verified_models")
        self.assertEqual(failure.exception.sqlstate, "42501")

    async def test_pinned_tls_and_native_dollar_parameters(self) -> None:
        from ragtime.desktop_db import DesktopDatabase, DesktopDatabaseError

        rows = await self.db.query_raw(
            """SELECT current_user AS role, ssl, $2::text AS repeated, $1::text[] AS items,
                      '$9 and 50%' AS literal, $2::text AS original, $3::vector <-> '[4,6,3]'::vector AS distance
               FROM pg_stat_ssl WHERE pid=pg_backend_pid()""",
            ["a", "b"],
            "values '% $2",
            "[1,2,3]",
        )
        self.assertEqual(
            rows,
            [
                {
                    "role": "ragtime_app",
                    "ssl": True,
                    "repeated": "values '% $2",
                    "items": ["a", "b"],
                    "literal": "$9 and 50%",
                    "original": "values '% $2",
                    "distance": 5.0,
                }
            ],
        )
        cert = self.profile / "postgres" / "wrong.crt"
        cert.write_bytes(b"not a certificate")
        wrong = DesktopDatabase(self.url.replace("root.crt", "wrong.crt"))
        with self.assertRaises(DesktopDatabaseError) as failure:
            await wrong.connect()
        self.assertNotIn(self.url, str(failure.exception))
        self.assertFalse(wrong.is_connected())

    async def test_transaction_visibility_rollback_timeout_and_expired_handle(self) -> None:
        from ragtime.desktop_db import DesktopDatabaseError

        insert = "INSERT INTO app_settings(id) VALUES ($1)"
        find = "SELECT id FROM app_settings WHERE id=$1"
        async with self.db.tx() as tx:
            self.assertEqual(await tx.execute_raw(insert, "committed"), 1)
            self.assertEqual(await tx.query_raw(find, "committed"), [{"id": "committed"}])
            self.assertEqual(await self.db.query_raw(find, "committed"), [])
        self.assertEqual(await self.db.query_raw(find, "committed"), [{"id": "committed"}])
        with self.assertRaises(DesktopDatabaseError):
            await tx.query_raw("SELECT 1")
        with self.assertRaises(ValueError):
            async with self.db.tx() as tx:
                await tx.execute_raw(insert, "rolled-back")
                raise ValueError("force rollback")
        self.assertEqual(await self.db.query_raw(find, "rolled-back"), [])
        with self.assertRaises(TimeoutError):
            async with self.db.tx(timeout=timedelta(milliseconds=150)) as tx:
                await tx.execute_raw(insert, "expired")
                await tx.query_raw("SELECT pg_sleep(3)")
        self.assertEqual(await self.db.query_raw(find, "expired"), [])
        with self.assertRaises(DesktopDatabaseError) as failure:
            await self.db.execute_raw(insert, "committed")
        self.assertEqual(failure.exception.sqlstate, "23505")
        self.assertNotIn("committed", str(failure.exception))

    async def test_exhaustion_telemetry_and_rollback_of_caught_database_error(self) -> None:
        from ragtime.desktop_db import DesktopDatabaseError

        async with AsyncExitStack() as stack:
            for _ in range(4):
                await stack.enter_async_context(self.db.tx())
            with self.assertRaises(TimeoutError):
                async with self.db.tx(max_wait=20):
                    self.fail("a fifth lease escaped the bound")
        with (
            mock.patch("ragtime.core.performance.monotonic", side_effect=count(0.0, 2.0).__next__),
            self.assertLogs("ragtime.performance", level=logging.WARNING) as logs,
        ):
            with self.assertRaises(DesktopDatabaseError):
                async with self.db.tx() as tx:
                    await tx.appsettings.create(data={"id": "synthetic-row"})
                    with self.assertRaises(DesktopDatabaseError):
                        await tx.execute_raw("INSERT INTO app_settings(id) VALUES ($1)", "synthetic-row")
            self.assertIsNone(await self.db.appsettings.find_unique(where={"id": "synthetic-row"}))
        rendered = "\n".join(logs.output)
        self.assertIn("db.AppSettings.create", rendered)
        self.assertIn("db.raw.execute_raw", rendered)
        self.assertNotIn("synthetic-row", rendered)
        self.assertNotIn("INSERT", rendered)

    async def test_unadmitted_mutations_do_not_reach_storage(self) -> None:
        from ragtime.desktop_db import DesktopDatabaseError

        with self.assertRaises(DesktopDatabaseError):
            await self.db.authgroupmembership.delete_many(where={"userId": "unrelated"})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.conversationmessagesnapshotlink.delete_many(where={"conversationId": "unrelated"})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.appsettings.delete(where={"id": "default"})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.chattask.update_many(where={"OR": []}, data={"status": "cancelled"})

    async def test_bounded_pool_cancellation_subprocess_and_shutdown(self) -> None:
        from ragtime.desktop_db import DesktopDatabaseError

        async def blocked() -> None:
            async with self.db.tx(timeout=timedelta(seconds=12)) as tx:
                await tx.execute_raw("INSERT INTO app_settings(id) VALUES ('cancel')")
                await tx.query_raw("SELECT pg_sleep(8)")

        task = asyncio.create_task(blocked())
        async with asyncio.timeout(4):
            while not await self.db.query_raw("SELECT pid FROM pg_stat_activity WHERE usename=current_user AND wait_event='PgSleep'"):
                await asyncio.sleep(0.01)
            child = await asyncio.create_subprocess_exec(sys.executable, "-I", "-B", "-c", "pass")
            self.assertEqual(await child.wait(), 0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(await self.db.query_raw("SELECT id FROM app_settings WHERE id='cancel'"), [])
        rows = await asyncio.gather(*(self.db.query_raw("SELECT pg_backend_pid() AS pid, pg_sleep(0.03), $1::int AS n", i) for i in range(12)))
        self.assertEqual([r[0]["n"] for r in rows], list(range(12)))
        self.assertLessEqual(len({r[0]["pid"] for r in rows}), 4)
        await self.db.disconnect()
        self.assertFalse(self.db.is_connected())
        with self.assertRaises(DesktopDatabaseError):
            await self.db.query_raw("SELECT 1")
        await self.db.connect()
        self.assertEqual(await self.db.query_raw("SELECT 1 AS n"), [{"n": 1}])

    @unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_PILOT_PAYLOAD"), "Requires the separate private pilot payload")
    async def test_typed_state_and_raw_results_match_separate_pilot_profile(self) -> None:
        from prisma import Prisma
        from prisma.errors import UniqueViolationError

        from ragtime.desktop_db import DesktopDatabaseError
        from ragtime.desktop_query_engine import DesktopQueryEngine
        from ragtime.desktop_storage import open_desktop_storage

        current = await _fixture(self.db)
        profile = self.profile / "pilot"
        payload = Path(os.environ["RAGTIME_DESKTOP_PILOT_PAYLOAD"]).resolve()
        async with open_desktop_storage(profile, payload, secrets.token_urlsafe(32)) as url:

            class Pilot(Prisma):
                def _create_engine(self, dml_path: Path | None = None) -> DesktopQueryEngine:
                    return DesktopQueryEngine(payload, url)

            pilot = Pilot()
            await pilot.connect()
            try:
                reference = await _fixture(pilot)
                with self.assertRaises(UniqueViolationError):
                    await pilot.appsettings.create(data={"id": "default"})
            finally:
                await pilot.disconnect()
        self.assertEqual(current, reference)
        with self.assertRaises(DesktopDatabaseError) as duplicate:
            await self.db.appsettings.create(data={"id": "default"})
        self.assertEqual(duplicate.exception.sqlstate, "23505")

    async def test_tool_policy_relations_and_rejected_query_shapes(self) -> None:
        from ragtime.desktop_db import DesktopDatabaseError

        group = await self.db.toolgroup.create(data={"name": "Fixture"})
        tool = await self.db.toolconfig.create(
            data={"name": "local", "toolType": "http_api", "connectionConfig": {"host": "fixture.invalid"}, "groupId": group.id},
            include={"group": True},
        )
        assert tool.group is not None
        self.assertEqual(tool.group.name, "Fixture")
        await self.db.instructionskill.create(data={"name": "fixture", "content": "content", "description": "test", "toolConfigId": tool.id})
        tools = await self.db.toolconfig.find_many(
            where={"enabled": True}, order=[{"sortOrder": "asc"}, {"createdAt": "desc"}], include={"instructionSkills": True}
        )
        assert tools[0].instructionSkills is not None
        self.assertEqual(tools[0].instructionSkills[0].content, "content")
        self.assertEqual(tools[0].connectionConfig, {"host": "fixture.invalid"})
        policy = await self.db.toolaccesspolicy.upsert(
            where={"toolConfigId": tool.id},
            data={"create": {"toolConfig": {"connect": {"id": tool.id}}, "defaultChatAccess": "deny", "defaultWorkspaceAccess": "deny"}, "update": {}},
        )
        self.assertEqual(policy.defaultChatAccess, "deny")
        with self.assertRaises(DesktopDatabaseError):
            await self.db.toolconfig.update(where={"enabled": True}, data={"enabled": False})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.toolconfig.find_many(where={"name": {"contains": "not admitted"}})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.toolconfig.find_many(order={"name": "unknown"})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.toolconfig.delete_many(where={})
        with self.assertRaises(DesktopDatabaseError):
            await self.db.toolconfig.create(data={"name": "bad", "toolType": "http_api", "connectionConfig": {}}, include={"unknown": True})
        self.assertEqual([row.name for row in await self.db.toolconfig.find_many()], ["local"])


async def _fixture(db: Any) -> dict:
    from prisma import Json  # inline-import: keep

    created = await db.user.upsert(
        where={"username": "local:fixture"},
        data={"create": {"username": "local:fixture", "authProvider": "local", "displayName": "Fixture", "role": "user"}, "update": {}},
    )
    again = await db.user.upsert(
        where={"username": "local:fixture"},
        data={"create": {"username": "local:fixture", "authProvider": "local", "role": "user"}, "update": {}},
    )
    await db.appsettings.create(data={"id": "default"})
    timestamp = datetime(2025, 8, 1, 0, 0, 1, 560000, tzinfo=UTC)
    settings = await db.appsettings.update(
        where={"id": "default"},
        data={
            "allowedChatModels": ["a", "b"],
            "openaiCompatibleModelLimits": Json({"a": {"max": 40}}),
            "faissSearchConcurrencyMode": "global_mode",
            "githubCopilotTokenExpiresAt": timestamp,
        },
    )
    async with db.tx() as tx:
        conv = await tx.conversation.create(
            data={"id": "one", "title": "Fixture", "model": "test", "userId": created.id, "messages": Json([])}, include={"user": True}
        )
        branch = await tx.conversationbranch.create(
            data={"conversationId": conv.id, "branchPointIndex": 0, "preservedMessages": Json([{"text": "測試"}]), "createdByUserId": created.id},
            include={"createdByUser": True},
        )
        task = await tx.chattask.create(data={"id": "task", "conversation": {"connect": {"id": conv.id}}, "userMessage": "question", "status": "pending"})
        changed = await tx.chattask.update_many(
            where={"id": task.id, "OR": [{"status": "pending"}, {"status": "running"}]},
            data={"status": "completed", "streamingState": Json({"a": 1})},
        )
        await tx.chatqueuedmessage.create(data={"conversationId": conv.id, "message": "first", "segments": Json([]), "requestContext": Json({})})
        await tx.chatqueuedmessage.create(data={"conversationId": conv.id, "message": "second", "segments": Json([]), "requestContext": Json({})})
    queued = await db.chatqueuedmessage.find_first(where={"conversationId": conv.id}, order={"seq": "asc"})
    done = await db.chattask.find_unique(where={"id": "task"})
    stale = await db.chattask.find_many(where={"status": {"in": ["pending", "running"]}, "lastUpdateAt": {"lt": datetime.now(UTC)}})
    raw = await db.query_raw(
        """SELECT '2025-08-01 00:00:01.560'::timestamp ts, '2025-08-01 00:00:01.560Z'::timestamptz tz,
                  '2025-08-01'::date dt, '17:55:03.123'::time tm, '01234567-89ab-4567-89ab-cdef01234567'::uuid u,
                  'ab'::bytea b, '[1,2]'::jsonb arr, '{"x":1}'::jsonb obj, 'true'::jsonb v,
                  2.5::numeric n, 9007199254740992::bigint i, array[1,2]::bigint[] numbers, NULL::text missing,
                  $1::vector <-> '[4,6,3]'::vector AS distance""",
        "[1,2,3]",
    )
    return {
        "settings": (
            settings.allowedChatModels,
            settings.openaiCompatibleModelLimits,
            settings.faissSearchConcurrencyMode,
            settings.githubCopilotTokenExpiresAt,
        ),
        "owner": (created.id == again.id, created.updatedAt == again.updatedAt, conv.user.displayName, created.passwordHash),
        "branch": (branch.preservedMessages, branch.createdByUser.username, branch.parentBranchId, branch.createdAt.utcoffset()),
        "task": (changed, done.status, done.streamingState, stale, queued.message, await db.chatqueuedmessage.count(where={"conversationId": conv.id})),
        "raw": raw,
        "missing": await db.appsettings.update(where={"id": "missing"}, data={"serverName": "hidden"}),
    }
