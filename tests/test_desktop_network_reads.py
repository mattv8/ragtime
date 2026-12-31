import ast
import asyncio
import base64
import hashlib
import threading
import unittest
from unittest.mock import patch

import httpx

from ragtime import desktop_network_reads as reads

HTTP = dict(kind="http", host="example.invalid", port=8443, path="/status?q=a", password="fixture")
SSH = dict(
    kind="ssh",
    host="example.invalid",
    port=22,
    username="reader",
    password="fixture",
    host_key="SHA256:" + base64.b64encode(hashlib.sha256(b"key").digest()).decode().rstrip("="),
)
ODOO = dict(SSH, kind="odoo", database="demo", path="/opt/odoo-bin", odoo_user_id=7)
SEARCH = dict(model="res.partner", fields=["name"], query="a'\nvalue", limit=5)


class HttpReads(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        sending = patch.object(httpx.AsyncHTTPTransport, "handle_async_request")
        self.send = sending.start()
        self.addCleanup(sending.stop)

    async def test_exact_get_with_bearer(self):
        self.send.return_value = httpx.Response(200, headers={"content-type": "text/plain"}, stream=httpx.ByteStream(b"ready"))
        self.assertEqual(await reads.http_read(HTTP), {"content_type": "text/plain", "content": "ready"})
        request = self.send.call_args.args[0]
        self.assertEqual(request.method, "GET")
        self.assertEqual(str(request.url), "https://example.invalid:8443/status?q=a")
        self.assertEqual(request.headers["authorization"], "Bearer fixture")

    async def test_rejects_redirect_without_second_request(self):
        self.send.return_value = httpx.Response(302, headers={"location": "https://other.invalid/"})
        with self.assertRaises(ValueError):
            await reads.http_read(HTTP)
        self.send.assert_called_once()

    async def test_anonymous_json_get(self):
        self.send.return_value = httpx.Response(200, headers={"content-type": "application/json; charset=utf-8"}, stream=httpx.ByteStream(b'{"ok":true}'))
        result = await reads.http_read(HTTP | {"password": None})
        self.assertEqual(result, {"content_type": "application/json", "content": {"ok": True}})
        self.assertNotIn("authorization", self.send.call_args.args[0].headers)

    async def test_no_ambiguous_destination_or_headers(self):
        for override in (
            dict(host="user:pass@example.invalid"),
            dict(path="//other"),
            dict(path="/a#b"),
            dict(path="/a\r\nb"),
            dict(path="/../other"),
            dict(headers={"X": "value"}),
            dict(password="bad\nheader"),
            dict(host="example.invalid:42"),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                await reads.http_read(HTTP | override)
        self.send.assert_not_called()

    async def test_rejects_oversize_response(self):
        self.send.return_value = httpx.Response(200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(b" " * 1048577))
        with self.assertRaises(ValueError):
            await reads.http_read(HTTP)


class SshReads(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        connecting = patch.object(reads.socket, "create_connection")
        transport = patch.object(reads.paramiko, "Transport")
        self.connect = connecting.start()
        self.addCleanup(connecting.stop)
        self.transport = transport.start().return_value
        self.addCleanup(transport.stop)
        self.transport.get_remote_server_key.return_value.asbytes.return_value = b"key"
        self.transport.auth_password.return_value = []
        self.channel = self.transport.open_session.return_value
        self.channel.recv.side_effect = [b"ready", b""]
        self.channel.recv_exit_status.return_value = 0

    async def test_key_verified_before_password_and_fixed_command(self):
        self.assertEqual(await reads.ssh_read(SSH, {"command": "df -h"}), {"content": "ready"})
        self.assertEqual(
            [call[0] for call in self.transport.mock_calls[:4]],
            ["start_client", "get_remote_server_key", "get_remote_server_key().asbytes", "auth_password"],
        )
        self.transport.auth_password.assert_called_once_with("reader", "fixture", fallback=False)
        self.channel.exec_command.assert_called_once_with("df -h")
        self.channel.close.assert_called_once()
        self.transport.close.assert_called_once()

    async def test_mismatch_never_authenticates(self):
        self.transport.get_remote_server_key.return_value.asbytes.return_value = b"other"
        with self.assertRaises(ValueError):
            await reads.ssh_read(SSH, {"command": "hostname"})
        self.transport.auth_password.assert_not_called()
        self.transport.close.assert_called_once()

    async def test_rejects_extra_keys_and_nonliteral_commands_before_connect(self):
        for args in ({"command": " uptime"}, {"command": "hostname\n"}, {"command": "uptime", "stdin": ""}):
            with self.assertRaises(ValueError):
                await reads.ssh_read(SSH, args)
        self.connect.assert_not_called()

    async def test_stalled_exec_is_interrupted_at_total_deadline(self):
        stopped = threading.Event()
        self.connect.return_value.shutdown.side_effect = lambda *_: stopped.set()
        self.channel.exec_command.side_effect = lambda _: stopped.wait(2)
        with patch.object(reads, "_TIMEOUT", 0.1), self.assertRaises(ValueError):
            await asyncio.wait_for(reads.ssh_read(SSH, {"command": "uptime"}), 1)
        self.assertTrue(stopped.is_set())

    async def test_cancellation_interrupts_pending_exec(self):
        started = asyncio.Event()
        stopped = threading.Event()
        loop = asyncio.get_running_loop()

        def stall(_command):
            loop.call_soon_threadsafe(started.set)
            stopped.wait(2)

        self.channel.exec_command.side_effect = stall
        self.connect.return_value.shutdown.side_effect = lambda *_: stopped.set()
        task = asyncio.create_task(reads.ssh_read(SSH, {"command": "uptime"}))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())

    async def test_output_bound_and_safe_errors(self):
        self.channel.recv.side_effect = [b"x" * 65536, b"x", b""]
        with self.assertRaises(ValueError):
            await reads.ssh_read(SSH, {"command": "hostname"})
        self.transport.start_client.side_effect = RuntimeError("private detail")
        with self.assertRaises(ValueError) as error:
            await reads.ssh_read(SSH, {"command": "hostname"})
        self.assertNotIn("private detail", str(error.exception))

    async def test_odoo_fixed_recipe_and_marker(self):
        self.channel.recv.side_effect = [b'banner\nRAGTIME_JSON:[{"name":"ready"}]\n', b""]
        result = await reads.ssh_read(ODOO, SEARCH)
        self.channel.exec_command.assert_called_once_with("/opt/odoo-bin shell -d demo --no-http")
        script = self.channel.sendall.call_args.args[0].decode()
        ast.parse(script)
        self.assertNotIn(SEARCH["query"], script)
        self.assertIn("SET TRANSACTION READ ONLY", script)
        self.assertIn("with_user(", script)
        self.assertIn("finally:", script)
        self.assertEqual(script.count("env.cr.rollback()"), 2)
        self.assertEqual(result, {"content": [{"name": "ready"}]})

    async def test_odoo_rejects_unsafe_inputs_before_connect(self):
        for override in (
            dict(model="a..b"),
            dict(fields=["é"]),
            dict(fields=[]),
            dict(fields=["a"] * 11),
            dict(query="x" * 129),
            dict(limit=True),
            dict(limit=26),
            dict(script="anything"),
        ):
            with self.assertRaises(ValueError):
                await reads.ssh_read(ODOO, SEARCH | override)
        for override in (dict(database="-x"), dict(path="/opt/../bin"), dict(odoo_user_id=1)):
            with self.assertRaises(ValueError):
                await reads.ssh_read(ODOO | override, SEARCH)
        self.connect.assert_not_called()
