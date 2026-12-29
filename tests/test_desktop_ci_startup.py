"""Drive the packaged service using a disposable profile, without developer Python paths."""

import asyncio
import json
import os
import secrets
import ssl
import tempfile
import unittest
from pathlib import Path

import httpx

from ragtime.desktop_storage import _certificate

SERVICE_STOP_TIMEOUT = 65


class DesktopCertificateTests(unittest.TestCase):
    def test_fresh_storage_certificate_and_key_load_in_tls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            certificate = _certificate(root)
            server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server.load_cert_chain(certificate, root / "server.key")
            client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            client.load_verify_locations(cafile=root / "root.crt")
            self.assertEqual(client.cert_store_stats()["x509_ca"], 1)


@unittest.skipUnless(os.environ.get("RAGTIME_DESKTOP_TEST_PAYLOAD"), "requires a native desktop payload")
class PackagedServiceTests(unittest.IsolatedAsyncioTestCase):
    async def check_folder_search(self, client: httpx.AsyncClient) -> None:
        cases = (
            ("RT-7193", "A stainless fastener secures the outdoor enclosure against salt corrosion.", "Which screw survives sea spray?"),
            ("RT-4821", "An acoustic foam liner dampens noise from the air compressor.", "How can we make the pump sound quieter?"),
            ("RT-6098", "The yellow blanket smothers small grease fires beside the cooker.", "What puts out a burning pan?"),
            ("RT-2086", "A sterile dressing covers a minor laceration until first aid arrives.", "What protects a fresh cut?"),
            ("RT-8447", "The solar charger replenishes portable batteries in direct sunlight.", "Recharge a phone outdoors without mains power."),
            ("RT-3901", "The bilingual glossary translates machining terms from English to Spanish.", "Where do I find shop vocabulary in another language?"),
            ("RT-1642", "A mechanical float prevents the reservoir from overflowing.", "Stop water spilling over the top of the tank."),
            ("RT-9294", "An insulated pouch keeps lunch chilled during the afternoon shift.", "How can food stay cold until break time?"),
            ("RT-5136", "The emergency beacon flashes when a vehicle stalls on an unlit road.", "Warn motorists about a broken down car after dark."),
            ("RT-0572", "A magnetic wand collects tiny metal shavings from the lathe bed.", "Which tool picks up iron filings?"),
        )
        # A desktop profile is protected from indexing. Use a separate directory for the documents.
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="Synthetic Café "))).resolve()
        for code, description, _ in cases:
            (folder / f"{code}.md").write_text(f"# {code}\n\n{description}\n", encoding="utf-8")

        self.assertFalse((await client.get("/desktop/provider")).raise_for_status().json()["configured"])
        grant = (await client.post("/desktop/folders/grant", json={"path": str(folder)})).raise_for_status().json()["id"]
        while True:
            folders = (await client.get("/desktop/folders")).raise_for_status().json()
            status = next(row for row in folders if row["id"] == grant)
            if status["state"] != "scanning":
                break
            await asyncio.sleep(0.2)
        self.assertEqual(status["state"], "ready", status)
        self.assertEqual(status["processed"], 10, status)
        self.assertEqual(status["skipped"], 0, status)

        for group in ("code", "paraphrase"):
            hits = 0
            for code, _, phrase in cases:
                query = code if group == "code" else phrase
                # Keep cancellation from the overall deadline outside unittest's subtest handler.
                response = await client.post("/desktop/folders/search", json={"grant_id": grant, "query": query})
                with self.subTest(group=group, code=code):
                    rows = response.raise_for_status().json()
                    self.assertTrue(rows, "No search results")
                    self.assertTrue(all(row["grant_id"] == grant for row in rows))
                    self.assertEqual(rows[0]["path"], f"{code}.md")
                    hits += 1
            print(f"Folder search {group}: {hits}/10 first hits", flush=True)

    async def test_only_protocol_frames_reach_stdout_through_shutdown(self) -> None:
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve(strict=True)
        python = payload / ("python/python.exe" if os.name == "nt" else "python/bin/python3")
        profile = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="Ragtime test "))).resolve()
        certificate = await asyncio.to_thread(_certificate, profile)
        frame = {
            "version": 1,
            "profile_root": str(profile),
            "payload_root": str(payload),
            "launch_token": secrets.token_urlsafe(),
            "database_secret": secrets.token_urlsafe(),
            "encryption_key": secrets.token_urlsafe(),
            "tls_cert": str(certificate),
            "tls_key": str(certificate.with_suffix(".key")),
        }
        env = {"HOME": str(profile), "TMPDIR": str(profile), "TEMP": str(profile), "TMP": str(profile), "USERPROFILE": str(profile)}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        process = await asyncio.create_subprocess_exec(
            python,
            "-I",
            "-B",
            "-u",
            "-m",
            "ragtime.desktop",
            cwd=profile,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=4096,
        )
        assert process.stdin and process.stdout
        try:
            process.stdin.write(json.dumps(frame).encode() + b"\n")
            await process.stdin.drain()
            async with asyncio.timeout(120):
                for step in ("storage", "service"):
                    self.assertTrue(json.loads(await process.stdout.readline()) == {"event": "progress", "step": step}, f"missing {step} frame")
                ready = json.loads(await process.stdout.readline())
                self.assertTrue(ready.keys() == {"event", "port"} and ready["event"] == "ready")
                self.assertTrue(type(ready["port"]) is int and 0 < ready["port"] < 65536)

            async with (
                asyncio.timeout(100),
                httpx.AsyncClient(
                    base_url=f"https://127.0.0.1:{ready['port']}",
                    headers={"Authorization": f"Bearer {frame['launch_token']}"},
                    verify=ssl.create_default_context(cafile=profile / "root.crt"),
                    trust_env=False,
                    timeout=30,
                ) as client,
            ):
                await self.check_folder_search(client)

            process.stdin.write(b'{"operation":"shutdown"}\n')
            await process.stdin.drain()
            # An early EOF also stops the service; prove the command works on its own.
            await asyncio.wait_for(process.wait(), timeout=SERVICE_STOP_TIMEOUT)
        finally:
            process.stdin.close()
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=SERVICE_STOP_TIMEOUT)
                except TimeoutError:
                    process.kill()
                    await process.wait()
                    raise
        self.assertEqual(process.returncode, 0)
        self.assertFalse(await process.stdout.read(), "unexpected non-protocol output")
        self.assertFalse(list(profile.rglob("postmaster.pid")))
