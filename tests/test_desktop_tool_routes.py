import base64
import contextlib
import hashlib
import json
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

from fastapi import HTTPException

from ragtime.indexer import routes
from ragtime.indexer.models import CreateToolConfigRequest, ToolConfig, ToolType, UpdateToolConfigRequest


class DesktopToolRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_paired_server_returns_404_without_changing_selections(self):
        from ragtime.desktop_company import disconnect_paired_server, refresh_paired_server
        from ragtime.desktop_tools import DesktopTools

        tools = DesktopTools("owner", cast(Any, None), cast(Any, None))
        tools._selected["chat"] = frozenset({"hosted:missing:tool:a"})
        tools.paired_servers = SimpleNamespace(
            disconnect=mock.AsyncMock(side_effect=KeyError("missing")),
            refresh_server=mock.AsyncMock(side_effect=KeyError("missing")),
        )
        request = cast(Any, SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(desktop_tools=tools))))
        for route in (disconnect_paired_server, refresh_paired_server):
            with self.assertRaises(HTTPException) as error:
                await route(request, "missing")
            self.assertEqual(error.exception.status_code, 404)
            self.assertEqual(cast(dict[str, str], error.exception.detail)["code"], "not_found")
        self.assertEqual(tools._selected["chat"], frozenset({"hosted:missing:tool:a"}))

    async def test_disconnect_paired_server_removes_only_its_choices(self):
        from ragtime.desktop_company import disconnect_paired_server
        from ragtime.desktop_tools import DesktopTools

        tools = DesktopTools("owner", cast(Any, None), cast(Any, None))
        tools._selected["chat"] = frozenset({"hosted:one:tool:a", "hosted:two:tool:b"})
        tools._write_selected["chat"] = frozenset({"hosted:one:tool:a"})
        tools.paired_servers = SimpleNamespace(disconnect=mock.AsyncMock(return_value={"removed": True, "partial_unpair": False, "message": None}))
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(desktop_tools=tools)))
        result = await disconnect_paired_server(cast(Any, request), "one")
        self.assertTrue(result["removed"])
        self.assertEqual(tools._selected["chat"], frozenset({"hosted:two:tool:b"}))
        self.assertEqual(tools._write_selected["chat"], frozenset())

    async def test_update_eagerly_revokes_write_and_disabled_choices(self):
        from ragtime.desktop_tools import DesktopTools

        tools = DesktopTools("owner", cast(Any, None), cast(Any, None))
        item = "toolconfig:one"
        tools._selected["chat"] = frozenset({item})
        tools._write_selected["chat"] = frozenset({item})
        current = ToolConfig(id="one", name="one", tool_type=ToolType.POSTGRES, enabled=True, allow_write=True, connection_config={})

        async def update(_id, values):
            nonlocal current
            current = current.model_copy(update=values)
            return current

        repository = SimpleNamespace(get_tool_config=mock.AsyncMock(side_effect=lambda _: current), update_tool_config=mock.AsyncMock(side_effect=update))
        rag = SimpleNamespace(desktop_tools=tools, refresh_desktop_tool_configs=mock.AsyncMock())
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "repository", repository),
            mock.patch.object(routes, "rag", rag),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
        ):
            await routes.update_tool_config("one", UpdateToolConfigRequest(allow_write=False))
            await routes.update_tool_config("one", UpdateToolConfigRequest(allow_write=True))
            self.assertEqual(tools._write_selected["chat"], frozenset())
            await routes.update_tool_config("one", UpdateToolConfigRequest(enabled=False))
        self.assertEqual(tools._selected["chat"], frozenset())

    async def test_disallowed_connections_never_reach_probes(self):
        tool = ToolConfig(id="one", name="one", tool_type=ToolType.SOLIDWORKS, connection_config={})
        repository = SimpleNamespace(get_tool_config=mock.AsyncMock(return_value=tool), update_tool_config=mock.AsyncMock())
        probe = mock.AsyncMock()
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "rag", SimpleNamespace(desktop_tools=None)),
            mock.patch.object(routes, "repository", repository),
            mock.patch.object(routes, "validate_desktop_tool_config", side_effect=ValueError("forbidden")),
            mock.patch.object(routes, "_test_solidworks_connection", probe),
        ):
            for call in (
                routes.test_tool_connection(routes.ToolTestRequest(tool_type=tool.tool_type, connection_config={})),
                routes.test_saved_tool_connection("one"),
                routes.toggle_tool_config("one", True),
            ):
                with self.assertRaises(HTTPException) as error:
                    await call
                self.assertEqual(error.exception.status_code, 422)
        probe.assert_not_awaited()
        repository.update_tool_config.assert_not_awaited()

    async def test_desktop_oauth_rejects_browser_flow(self):
        manager = SimpleNamespace(start=mock.AsyncMock())
        request = routes.HttpApiOAuthStartRequest(connection_config={"oauth_flow": "authorization_code"})
        with mock.patch.object(routes, "desktop_launch", return_value=object()), mock.patch.object(routes, "http_api_oauth_manager", manager):
            with self.assertRaises(HTTPException) as error:
                await routes.start_http_api_oauth(request, cast(Any, None))
        self.assertEqual(error.exception.status_code, 422)
        manager.start.assert_not_awaited()

    async def test_keypair_accepts_body(self):
        with mock.patch.object(routes, "generate_ed25519_keypair", return_value=("private", "ssh-ed25519 cHVibGlj")) as generate:
            result = await routes.generate_ssh_keypair(body={"comment": "body", "passphrase": "secret"})
        generate.assert_called_once_with("body", "secret")
        expected = base64.b64encode(hashlib.sha256(b"public").digest()).decode().rstrip("=")
        self.assertEqual(result.fingerprint, f"SHA256:{expected}")

    async def test_validation_rejects_create_and_effective_update(self):
        existing = ToolConfig(id="one", name="one", tool_type=ToolType.POSTGRES, connection_config={"host": "old"})
        validator = mock.Mock(side_effect=ValueError("invalid desktop tool"))
        repository = SimpleNamespace(get_tool_config=mock.AsyncMock(return_value=existing), create_tool_config=mock.AsyncMock())
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "validate_desktop_tool_config", validator),
            mock.patch.object(routes, "repository", repository),
        ):
            with self.assertRaises(HTTPException) as create_error:
                await routes.create_tool_config(CreateToolConfigRequest(name="new", tool_type=ToolType.POSTGRES, connection_config={}))
            self.assertEqual(create_error.exception.status_code, 422)
            with self.assertRaises(HTTPException) as update_error:
                await routes.update_tool_config("one", UpdateToolConfigRequest(connection_config={"port": 5433}))
            self.assertEqual(update_error.exception.status_code, 422)
            self.assertEqual(validator.call_args.args[1], {"host": "old", "port": 5433})
            repository.create_tool_config.assert_not_awaited()

    async def test_delete_and_toggle_remove_desktop_choices_and_refresh(self):
        tool = ToolConfig(id="one", name="one", tool_type=ToolType.POSTGRES, enabled=False, connection_config={})
        repository = SimpleNamespace(
            get_tool_config=mock.AsyncMock(return_value=tool),
            delete_tool_config=mock.AsyncMock(return_value=True),
            update_tool_config=mock.AsyncMock(return_value=tool),
        )
        desktop_tools = SimpleNamespace(remove_choice=mock.Mock(), mutation_fence=contextlib.nullcontext)
        rag = SimpleNamespace(desktop_tools=desktop_tools, refresh_desktop_tool_configs=mock.AsyncMock())
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "repository", repository),
            mock.patch.object(routes, "rag", rag),
            mock.patch.object(routes, "invalidate_settings_cache"),
            mock.patch.object(routes, "notify_tools_changed"),
        ):
            self.assertEqual(await routes.delete_tool_config("one", cast(Any, None)), {"message": "Tool configuration deleted"})
            await routes.toggle_tool_config("one", False)
        self.assertEqual(desktop_tools.remove_choice.call_count, 2)
        self.assertEqual(rag.refresh_desktop_tool_configs.await_count, 2)

    async def test_import_rejects_invalid_desktop_config_before_write(self):
        payload: dict[str, Any] = {field: "" for field in routes._TOOL_EXPORTABLE_FIELDS}
        payload.update(tool_type=ToolType.POSTGRES.value, connection_config={"container": "db"})
        repository = SimpleNamespace(create_tool_config=mock.AsyncMock())
        request = routes.ToolImportRequest(file_content=json.dumps({"payload": "token", "kdf": {"salt": "salt"}}), password="password")
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "_validate_tool_export_envelope"),
            mock.patch.object(routes, "decrypt_with_password", return_value=json.dumps(payload)),
            mock.patch.object(routes, "validate_desktop_tool_config", side_effect=ValueError("invalid desktop tool")),
            mock.patch.object(routes, "repository", repository),
        ):
            with self.assertRaises(HTTPException) as error:
                await routes.import_tool_config(request)
        self.assertEqual(error.exception.status_code, 422)
        repository.create_tool_config.assert_not_awaited()

    async def test_refresh_uses_server_initialize_outside_desktop(self):
        rag = SimpleNamespace(initialize=mock.AsyncMock(), refresh_desktop_tool_configs=mock.AsyncMock())
        with mock.patch.object(routes, "desktop_launch", return_value=None), mock.patch.object(routes, "rag", rag):
            await routes._refresh_tools_after_mutation()
        rag.initialize.assert_awaited_once()
        rag.refresh_desktop_tool_configs.assert_not_awaited()

    async def test_heartbeat_never_probes_on_desktop(self):
        monitor = SimpleNamespace(get_statuses=mock.Mock(return_value={}), check_once=mock.AsyncMock())
        with mock.patch.object(routes, "desktop_launch", return_value=object()), mock.patch.object(routes, "tool_health_monitor", monitor):
            result = await routes.check_tool_heartbeats(refresh=True)
        self.assertEqual(result.statuses, {})
        monitor.check_once.assert_not_awaited()

    async def test_postgres_discovery_and_test_use_portable_probe(self):
        discover = mock.AsyncMock(return_value=[("allowed", True), ("denied", False)])
        probe = mock.AsyncMock(return_value="PostgreSQL 16, build")
        request = routes.PostgresDiscoverRequest(host="db", port=5432, user="user", password="pass")
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "discover_postgres_databases_psycopg", discover),
            mock.patch.object(routes, "test_postgres_connection_psycopg", probe),
        ):
            result = await routes.discover_postgres_databases(request)
            tested = await routes._test_postgres_connection({"host": "db", "user": "user", "password": "pass", "database": "allowed"})
        self.assertEqual(result.databases, ["allowed"])
        self.assertFalse(result.database_options[1].accessible)
        self.assertEqual(tested.message, "Connected successfully (PostgreSQL 16)")
        probe.assert_awaited_once_with("db", 5432, "user", "pass", "allowed")

    async def test_keypair_uses_python_generator(self):
        generator = mock.Mock(return_value=("private", "ssh-ed25519 cHVibGlj\n"))
        with mock.patch.object(routes, "generate_ed25519_keypair", generator):
            result = await routes.generate_ssh_keypair("my\nkey", "secret")
        generator.assert_called_once_with("my key", "secret")
        self.assertEqual((result.private_key, result.public_key), ("private", "ssh-ed25519 cHVibGlj"))
        self.assertTrue(result.fingerprint.startswith("SHA256:"))

    async def test_portable_probe_closes_tunnel_when_connection_fails(self):
        tunnel = SimpleNamespace(start=mock.Mock(return_value=9876), stop=mock.Mock())
        probe = mock.AsyncMock(side_effect=RuntimeError("probe failed"))
        with (
            mock.patch.object(routes, "desktop_launch", return_value=object()),
            mock.patch.object(routes, "ssh_tunnel_config_from_dict", return_value=object()),
            mock.patch.object(routes, "SSHTunnel", return_value=tunnel),
            mock.patch.object(routes, "test_postgres_connection_psycopg", probe),
        ):
            result = await routes._test_postgres_connection({"host": "db", "ssh_tunnel_enabled": True, "user": "u", "password": "p", "database": "d"})
        self.assertFalse(result.success)
        probe.assert_awaited_once_with("127.0.0.1", 9876, "u", "p", "d")
        tunnel.stop.assert_called_once()

    async def test_conversation_mutations_use_shared_transaction(self):
        conversation = SimpleNamespace(members=[], userId="user", workspaceId=None)
        tx = SimpleNamespace(
            conversationtoolselection=SimpleNamespace(delete_many=mock.AsyncMock(), create=mock.AsyncMock()),
            conversationtoolgroupselection=SimpleNamespace(delete_many=mock.AsyncMock(), create=mock.AsyncMock()),
            conversationtooloption=SimpleNamespace(delete_many=mock.AsyncMock(), create=mock.AsyncMock()),
            conversation=SimpleNamespace(update=mock.AsyncMock()),
        )
        context = mock.MagicMock()
        context.__aenter__ = mock.AsyncMock(return_value=tx)
        context.__aexit__ = mock.AsyncMock(return_value=False)
        db = SimpleNamespace(conversation=SimpleNamespace(find_unique=mock.AsyncMock(return_value=conversation)), tx=mock.Mock(return_value=context))
        with (
            mock.patch.object(routes, "get_db", mock.AsyncMock(return_value=db)),
            mock.patch.object(routes, "_assert_conversation_mutable"),
            mock.patch.object(routes, "_resolve_acl_visible_tool_selection", mock.AsyncMock(return_value=(["one"], [], ["one"]))),
        ):
            result = await routes.update_conversation_tools("chat", {"tool_config_ids": ["one"]}, cast(Any, SimpleNamespace(id="user", role="user")))
        self.assertEqual(result, {"success": True})
        tx.conversationtoolselection.create.assert_awaited_once()
        context.__aexit__.assert_awaited_once()
