"""Exercise the desktop client over real inherited pipes with a disposable peer."""

import asyncio
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ragtime.solidworks import desktop, desktop_transport

_PEER = r"""
import hashlib, json, os, sys, time
from pathlib import Path

assert sys.argv[1:] == ["desktop"]
assert "RAGTIME_FIXTURE_SECRET" not in os.environ
root = Path.cwd().parent
mode = (root / "mode").read_text()
hello = dict(protocol=1, desktop=1, host_version="0.8.2", account="S-1-5-21-1",
             capabilities=["describe","status","documents.list","model.summary","model.preview",
                           "model.export","pdm.status","pdm.search","pdm.lookup","pdm.references"])
if mode == "wrong_account": hello["account"] = "S-1-5-21-2"
if mode == "wrong_version": hello["desktop"] = 2
if mode == "missing_operation": hello["capabilities"] = ["script.run"]
if mode == "broader_agent": hello["capabilities"].append("script.run")
if mode == "duplicate": hello["capabilities"].append("status")
if mode == "bad_protocol": hello["protocol"] = True
if mode == "oversized": hello["noise"] = "x" * 100000
print(json.dumps(hello), flush=True)
line = sys.stdin.buffer.readline()
if not line: sys.exit()
(root / "received").write_bytes(line)
request = json.loads(line)
context = request["context"]
assert context["desktop"] == 1 and context["account"] == "S-1-5-21-1"
op = request["operation"]
reply = dict(protocol=1, host={"host_version":"0.8.2"}, id=request["id"], operation=op, ok=True)
if mode == "wrong_id": reply["id"] = "other"
if mode == "wrong_operation": reply["operation"] = "script.run"
if mode == "wrong_agent": reply["host"]["host_version"] = "0.7.0"
if mode == "slow": time.sleep(30)
if mode == "wait_for_eof":
    if not sys.stdin.buffer.read(1):
        (root / "released").write_text("parent closed")
    sys.exit()
if mode == "stuck_after_eof":
    sys.stdin.buffer.read(1)
    (root / "blocked").write_text("finishing")
    time.sleep(30)
data = b""
result = {}
if context.get("connect"):
    assert op == "pdm.status"
    vault = context["vault"]
    identity = vault[0].lower()*64
    reply["result"] = {"vault":vault, "user":"Sample", "identity":identity}
    print(json.dumps(reply), flush=True)
    while True:
        line = sys.stdin.buffer.readline()
        if not line: sys.exit()
        request = json.loads(line)
        assert request["context"] == dict(account="S-1-5-21-1",desktop=1,vault=vault,identity=identity)
        assert request["operation"] in ("pdm.search","pdm.lookup","pdm.references")
        mode = (root / "mode").read_text()
        if len(request["arguments"].get("query","").encode("utf-16-le"))>510: sys.exit(2)
        if mode == "lost": sys.exit()
        reply.update(id=request["id"],operation=request["operation"])
        result = dict(vault=vault,identity=identity,incomplete=False,items=[
            {"name":vault+".sldprt","document_id":7,"folder_id":2,"path":"\\Models\\"+vault+".sldprt","version":1}
        ])
        if mode == "swapped": result["identity"] = "c"*64
        if mode == "wrong_vault": result["vault"] = "Gamma"
        if mode == "local_path": result["items"][0]["path"] = "C:\\Local\\Other.sldprt"
        if mode == "wrong_document": result["items"][0]["document_id"] = 8
        if mode in ("pdm_signed_out","pdm_access_denied"):
            print(json.dumps(dict(reply,ok=False,error={"code":mode,"message":"private detail"})),flush=True)
        else:
            print(json.dumps(dict(reply,result=result)),flush=True)
elif op == "pdm.status":
    result["vaults"] = [
        {"vault":"Alpha","user":"Sample","identity":"a"*64},
        {"vault":"Beta","user":"Sample","identity":"b"*64},
    ] if mode != "logout" else []
elif op.startswith("pdm."): sys.exit(2)
elif "document" in context:
    result["identity"] = hashlib.sha256(Path(context["document"]).read_bytes()).hexdigest()
    if op != "status": assert result["identity"] == context["identity"]
    if op in ("model.preview","model.export"):
        fmt = request["arguments"].get("format","png")
        data = b"\x89PNG\r\n\x1a\nfixture" if fmt == "png" else b"fixture-step"
        result.update(format=fmt,size_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        if mode == "bad_hash": result["sha256"] = "0"*64
        if mode == "truncated": data = data[:-1]
        if mode == "large": result["size_bytes"] = 1 << 32
        if mode == "extra": data += b"x"
        if mode == "wrong_format": result["format"] = "exe"
        if mode == "path": result["path"] = "arbitrary"
    else:
        result["type"] = "part"
        if mode == "leak": result["path"] = context["document"]
        if mode == "malformed": result["items"] = None
else: result["installed"] = True
if mode in ("pdm_signed_out","pdm_access_denied","solidworks_busy","solidworks_not_installed"):
    reply.update(ok=False,error={"code":mode,"message":"private detail"})
else: reply["result"] = result
print(json.dumps(reply), flush=True)
sys.stdout.buffer.write(data)
"""


class DesktopSolidworksTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.profile = self.root / "profile"
        self.profile.mkdir()
        self.file = self.root / "fixture part.sldprt"
        self.file.write_bytes(b"selected")
        self.mode = self.profile / "mode"
        self.mode.write_text("ok")
        self.received = self.profile / "received"
        peer = self.root / "peer.py"
        peer.write_text(_PEER)
        self.service = desktop.DesktopSolidworksService(self.root / "payload", self.profile)
        self.addAsyncCleanup(self.service.close)
        self.enterContext(patch.dict(os.environ, {"RAGTIME_FIXTURE_SECRET": "fixture"}))
        # A Python fixture must stay in the test runner's job on Windows, too.
        self.enterContext(patch.object(desktop_transport, "sys", SimpleNamespace(platform="fixture")))
        self.enterContext(patch.object(desktop_transport, "_account", return_value="S-1-5-21-1"))
        self.enterContext(patch.object(desktop_transport, "_command", return_value=[sys.executable, "-I", str(peer), "desktop"]))

    async def test_handshake_refuses_to_send_before_checking_account_and_capabilities(self) -> None:
        for mode in ("wrong_account", "wrong_version", "bad_protocol", "missing_operation", "broader_agent", "duplicate", "oversized"):
            with self.subTest(mode=mode):
                self.mode.write_text(mode)
                result = await self.service.execute("status", {})
                self.assertFalse(result["ok"])
                self.assertFalse(self.received.exists())

    async def test_response_must_match_request_and_agent(self) -> None:
        for mode in ("wrong_id", "wrong_operation", "wrong_agent"):
            self.mode.write_text(mode)
            self.assertEqual((await self.service.execute("status", {}))["error"]["code"], "protocol_error")

    async def test_denies_unsafe_or_unselected_operations_before_launch(self) -> None:
        for operation, arguments in (
            ("script.run", {}),
            ("document.open", {}),
            ("pdm.file.checkout", {}),
            ("pdm.search", {"query": "bracket"}),
            ("pdm.references", {"document_id": 7, "folder_id": 2}),
            ("status", {"allow_write": True}),
            ("model.summary", {}),
            ("model.export", {"path": "out", "format": "step"}),
        ):
            self.assertFalse((await self.service.execute(operation, arguments))["ok"])
        self.assertFalse(self.received.exists())

    async def test_vault_grants_are_explicit_and_isolate_identical_document_ids(self) -> None:
        status = await self.service.execute("pdm.status", {})
        self.assertEqual(len(status["result"]["vaults"]), 2)
        self.assertFalse((await self.service.select_vault("Alpha", "b" * 64))["ok"])
        for vault in ("Alpha", "Beta"):
            self.assertTrue((await self.service.select_vault(vault, vault[0].lower() * 64))["ok"])
            for operation in ("pdm.search", "pdm.lookup", "pdm.references"):
                args = {"query": "part"} if operation == "pdm.search" else {"document_id": 7, "folder_id": 2}
                result = (await self.service.execute(operation, args))["result"]
                self.assertEqual(result["items"][0]["name"], vault + ".sldprt")
                self.assertNotIn("identity", result)
        for invalid in ({"query": "*"}, {"query": "x", "vault": "Alpha"}, {"query": "part", "limit": True}):
            self.assertEqual((await self.service.execute("pdm.search", invalid))["error"]["code"], "invalid_arguments")
        self.service.revoke_vault()
        self.assertFalse((await self.service.execute("pdm.search", {"query": "part"}))["ok"])

    async def test_sign_out_or_changed_identity_locks_vault_and_discards_response(self) -> None:
        for mode in ("swapped", "wrong_vault", "pdm_signed_out", "logout", "lost"):
            self.mode.write_text("ok")
            await self.service.select_vault("Alpha", "a" * 64)
            self.mode.write_text(mode)
            if mode == "logout":
                await self.service.execute("pdm.status", {})
            else:
                result = await self.service.execute("pdm.search", {"query": "part"})
                self.assertNotIn("result", result)
                self.assertNotIn("private detail", str(result))
            self.mode.write_text("ok")
            failure = await self.service.execute("pdm.search", {"query": "part"})
            self.assertEqual(failure["error"]["code"], "selection_required")

    async def test_only_explicit_connection_can_create_a_pdm_session(self) -> None:
        self.assertTrue((await self.service.select_vault("Alpha", "a" * 64))["ok"])
        self.received.unlink()
        self.mode.write_text("pdm_access_denied")
        denied = await self.service.execute("pdm.lookup", {"document_id": 7, "folder_id": 2})
        self.assertEqual(denied["error"]["code"], "pdm_access_denied")
        self.assertNotIn("private detail", str(denied))
        self.mode.write_text("ok")
        self.assertTrue((await self.service.execute("pdm.search", {"query": "part"}))["ok"])
        self.assertFalse(self.received.exists())
        await self.service.close()
        self.assertEqual([p.name for p in self.profile.iterdir()], ["mode"])

    async def test_search_limit_is_255_utf16_units_and_refusal_preserves_connection(self) -> None:
        await self.service.select_vault("Alpha", "a" * 64)
        supplementary = "\U00010400"
        allowed = supplementary * 127 + "x"
        self.assertTrue((await self.service.execute("pdm.search", {"query": allowed}))["ok"])
        for text in (supplementary * 128, "x" * 256, "\ud800"):
            refusal = await self.service.execute("pdm.search", {"query": text})
            self.assertEqual(refusal["error"]["code"], "invalid_arguments")
        self.assertTrue((await self.service.execute("pdm.search", {"query": "fixture"}))["ok"])

    async def test_cancellation_signals_cad_host_to_finish_before_reaping(self) -> None:
        await self.service.select_document(self.file)
        self.mode.write_text("wait_for_eof")
        self.received.unlink()
        async with asyncio.timeout(5):
            task = asyncio.create_task(self.service.execute("model.summary", {}))
            while not self.received.exists():
                await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue((self.profile / "released").exists())

    async def test_second_cancellation_still_reaps_unresponsive_agent(self) -> None:
        await self.service.select_document(self.file)
        self.mode.write_text("stuck_after_eof")
        self.received.unlink()
        children: list[asyncio.subprocess.Process] = []
        launch = asyncio.create_subprocess_exec

        async def track(*args, **kwargs):
            child = await launch(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(asyncio, "create_subprocess_exec", track):
            try:
                async with asyncio.timeout(5):
                    task = asyncio.create_task(self.service.execute("model.summary", {}))
                    while not self.received.exists():
                        await asyncio.sleep(0.01)
                    task.cancel()
                    while not (self.profile / "blocked").exists():
                        await asyncio.sleep(0.01)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertIsNotNone(children[0].returncode)
            finally:
                for child in children:
                    if child.returncode is None:
                        child.kill()
                        await child.wait()

    async def test_only_cad_workers_request_breakaway_and_refused_launch_is_never_retried(self) -> None:
        calls: list[int] = []
        launch = asyncio.create_subprocess_exec

        async def windows_launch(*args, **kwargs):
            flags = kwargs.pop("creationflags")
            calls.append(flags)
            if flags & 0x01000000:
                raise PermissionError
            return await launch(*args, **kwargs)

        with (
            patch.object(desktop_transport, "sys", SimpleNamespace(platform="win32")),
            patch.object(asyncio, "create_subprocess_exec", windows_launch),
        ):
            await self.service.execute("status", {})
            await self.service.execute("pdm.status", {})
            await self.service.select_vault("Alpha", "a" * 64)
            await self.service.select_document(self.file)
            self.assertEqual(calls, [0x08000000] * 4)
            for op, args in (("documents.list", {}), ("model.summary", {}), ("model.preview", {}), ("model.export", {"format": "step"})):
                calls.clear()
                response = await self.service.execute(op, args)
                self.assertEqual(calls, [0x09000000])
                self.assertEqual(response["error"]["code"], "host_unavailable")

    async def test_live_status_during_a_vault_read_only_cancels_it_on_sign_out(self) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        call = desktop_transport.DesktopTransport.call

        async def delayed_read(transport: desktop_transport.DesktopTransport, operation: str, arguments: dict, grant: dict) -> tuple[dict, bytes]:
            if operation == "pdm.search":
                entered.set()
                await release.wait()
            return await call(transport, operation, arguments, grant)

        self.assertTrue((await self.service.select_vault("Alpha", "a" * 64))["ok"])
        with patch.object(desktop_transport.DesktopTransport, "call", delayed_read):
            async with asyncio.timeout(5):
                search = asyncio.create_task(self.service.execute("pdm.search", {"query": "part"}))
                await entered.wait()
                status = await self.service.execute("pdm.status", {})
                release.set()
                self.assertTrue((await search)["ok"])
                self.assertTrue(status["ok"], status)

                release.clear()
                entered.clear()
                search = asyncio.create_task(self.service.execute("pdm.search", {"query": "part"}))
                await entered.wait()
                self.mode.write_text("logout")
                status = await self.service.execute("pdm.status", {})
                self.assertEqual(status["result"]["vaults"], [])
                with self.assertRaises(asyncio.CancelledError):
                    await search

    async def test_rejects_misdirected_lookup_or_machine_paths_even_after_handshake(self) -> None:
        for mode in ("wrong_document", "local_path"):
            self.assertTrue((await self.service.select_vault("Alpha", "a" * 64))["ok"])
            self.mode.write_text(mode)
            result = await self.service.execute("pdm.lookup", {"document_id": 7, "folder_id": 2})
            self.assertEqual(result["error"]["code"], "protocol_error")
        await self.service.select_document(self.file)
        self.mode.write_text("leak")
        self.assertFalse((await self.service.execute("model.summary", {}))["ok"])

    async def test_revoking_document_cancels_inflight_request_and_invalidates_prior_export(self) -> None:
        await self.service.select_document(self.file)
        export = (await self.service.execute("model.export", {"format": "step"}))["result"]
        self.received.unlink()
        self.mode.write_text("wait_for_eof")
        task = asyncio.create_task(self.service.execute("model.summary", {}))
        async with asyncio.timeout(5):
            while not self.received.exists():
                await asyncio.sleep(0.01)
            self.assertEqual((await self.service.execute("model.summary", {}))["error"]["code"], "host_busy")
            self.service.revoke_document()
            with self.assertRaises(asyncio.CancelledError):
                await task
        with self.assertRaises(FileNotFoundError):
            await self.service.read_artifact(export["artifact_id"])

    async def test_malformed_document_list_cannot_escape_as_a_service_exception(self) -> None:
        await self.service.select_document(self.file)
        self.mode.write_text("malformed")
        result = await self.service.execute("documents.list", {})
        self.assertEqual(result["error"]["code"], "protocol_error")

    async def test_artifact_expires_even_while_original_source_is_available(self) -> None:
        await self.service.select_document(self.file)
        export = (await self.service.execute("model.export", {"format": "step"}))["result"]
        with patch.object(desktop, "time") as clock:
            clock.monotonic.return_value = float("inf")
            with self.assertRaises(FileNotFoundError):
                await self.service.read_artifact(export["artifact_id"])

    async def test_saving_an_existing_export_during_inspection_does_not_report_it_missing(self) -> None:
        await self.service.select_document(self.file)
        export = (await self.service.execute("model.export", {"format": "step"}))["result"]
        entered = asyncio.Event()
        release = asyncio.Event()
        call = desktop_transport.DesktopTransport.call

        async def delayed_inspection(transport: desktop_transport.DesktopTransport, operation: str, arguments: dict, grant: dict) -> tuple[dict, bytes]:
            if operation == "model.summary":
                entered.set()
                await release.wait()
            return await call(transport, operation, arguments, grant)

        with patch.object(desktop_transport.DesktopTransport, "call", delayed_inspection):
            async with asyncio.timeout(5):
                inspect = asyncio.create_task(self.service.execute("model.summary", {}))
                await entered.wait()
                save = asyncio.create_task(self.service.read_artifact(export["artifact_id"]))
                release.set()
                self.assertTrue((await inspect)["ok"])
                self.assertEqual(await save, ("model.step", b"fixture-step"))

    async def test_export_is_private_and_requires_current_source_grant_for_reads(self) -> None:
        self.assertTrue((await self.service.select_document(self.file))["ok"])
        self.assertEqual((await self.service.execute("model.summary", {}))["result"]["type"], "part")
        preview = (await self.service.execute("model.preview", {"view": "front"}))["result"]
        self.assertNotIn(str(self.root), str(preview))
        self.assertEqual((await self.service.read_artifact(preview["artifact_id"]))[1], b"\x89PNG\r\n\x1a\nfixture")
        export = (await self.service.execute("model.export", {"format": "step"}))["result"]
        name, data = await self.service.read_artifact(export["artifact_id"])
        self.assertTrue(name.endswith(".step"))
        self.assertEqual(export["sha256"], hashlib.sha256(data).hexdigest())
        self.file.write_bytes(b"replacement")
        with self.assertRaises(FileNotFoundError):
            await self.service.read_artifact(export["artifact_id"])
        self.file.write_bytes(b"selected")
        with self.assertRaises(FileNotFoundError):
            await self.service.read_artifact(preview["artifact_id"])

    async def test_unsafe_selections_and_malformed_binary_transfers_fail_closed(self) -> None:
        for invalid in (Path("relative.sldprt"), self.mode, self.profile / "private.sldprt"):
            self.assertFalse((await self.service.select_document(invalid))["ok"])
        for mode in ("bad_hash", "large", "truncated", "extra", "wrong_format", "path"):
            with self.subTest(mode=mode):
                self.mode.write_text("ok")
                await self.service.select_document(self.file)
                self.mode.write_text(mode)
                result = await self.service.execute("model.preview", {})
                self.assertNotIn("result", result)
        self.assertEqual(sorted(p.name for p in self.profile.iterdir()), ["mode", "received"])

    async def test_busy_error_does_not_reveal_agent_diagnostics(self) -> None:
        await self.service.select_document(self.file)
        self.mode.write_text("solidworks_busy")
        result = await self.service.execute("model.summary", {})
        self.assertEqual(result["error"]["code"], "solidworks_busy")
        self.assertNotIn("private detail", str(result))

    async def test_missing_software_or_api_files_give_one_clear_instruction(self) -> None:
        await self.service.select_document(self.file)
        self.mode.write_text("solidworks_not_installed")
        result = await self.service.execute("model.summary", {})
        self.assertEqual(
            result["error"],
            {"code": "solidworks_not_installed", "message": "Install or repair SOLIDWORKS and its API redistributables to inspect parts."},
        )

    async def test_timeout_and_shutdown_reap_owned_peer_without_replay(self) -> None:
        self.mode.write_text("slow")
        with patch.object(desktop_transport, "TIMEOUT_SECONDS", 0.25):
            result = await self.service.execute("status", {})
        self.assertEqual(result["error"]["code"], "operation_timeout")
        self.received.unlink(missing_ok=True)
        task = asyncio.create_task(self.service.execute("status", {}))
        async with asyncio.timeout(5):
            while not self.received.exists():
                await asyncio.sleep(0.01)
            await self.service.close()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertFalse((await self.service.execute("status", {}))["ok"])
        self.assertEqual(sorted(p.name for p in self.profile.iterdir()), ["mode", "received"])


class DesktopPlatformTests(unittest.IsolatedAsyncioTestCase):
    async def test_unavailable_install_never_uses_path_or_an_installed_server(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            profile = Path(root).resolve()
            service = desktop.DesktopSolidworksService(profile / "absent", profile)
            result = await service.execute("describe", {})
            self.assertEqual(result["error"]["code"], "host_unavailable" if sys.platform == "win32" else "unsupported_platform")
            await service.close()

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("RAGTIME_DESKTOP_CAD_TEST_PAYLOAD"), "Needs a disposable Windows agent payload")
    async def test_packaged_agent_describes_desktop_operations_without_cad_or_vault_access(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            payload = Path(os.environ["RAGTIME_DESKTOP_CAD_TEST_PAYLOAD"]).resolve(strict=True)
            service = desktop.DesktopSolidworksService(payload, Path(root).resolve())
            try:
                reply = await service.execute("describe", {})
                self.assertTrue(reply["ok"], reply)
                self.assertIn("pdm.lookup", reply["result"]["operations"])
                self.assertIn("model.preview", reply["result"]["operations"])
                self.assertNotIn("script.run", reply["result"]["operations"])
            finally:
                await service.close()
