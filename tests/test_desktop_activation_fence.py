"""Deterministic launch interleavings with real storage and the actual parent pipe."""

import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ragtime.desktop import ActivationFence


class ActivationFenceTests(unittest.TestCase):
    def test_deadline_and_shutdown_are_checked_at_publication_even_after_validation(self) -> None:
        fence = ActivationFence()
        self.assertFalse(fence.allowed())
        with patch("ragtime.desktop.time.monotonic", return_value=10):
            fence.arm(15)
            self.assertTrue(fence.allowed())
        with patch("ragtime.desktop.time.monotonic", return_value=25):
            with self.assertRaises(TimeoutError), fence.commit():
                self.fail("deadline passed")
        fence.close()
        with self.assertRaises(TimeoutError), fence.commit():
            self.fail("owner lost")

    def test_shutdown_waits_for_an_already_committing_pointer_then_refuses_all_later_commits(self) -> None:
        fence = ActivationFence()
        fence.arm(30)
        closing = threading.Event()
        order = []

        def stop() -> None:
            closing.set()
            fence.close()
            order.append("closed")

        with fence.commit():
            thread = threading.Thread(target=stop)
            thread.start()
            self.assertTrue(closing.wait(2))
            order.append("committed")
        thread.join(2)
        self.assertEqual(order, ["committed", "closed"])
        self.assertFalse(fence.allowed())


@unittest.skipUnless(os.environ.get("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires disposable desktop PostgreSQL")
class ActivationRaceTests(unittest.TestCase):
    def test_failed_start_exits_normally_even_when_parent_keeps_control_pipe_open(self) -> None:
        with tempfile.TemporaryDirectory(prefix="desktop-refused-") as directory:
            profile = Path(directory).resolve()
            foreign = profile / "postgres"
            foreign.mkdir()
            (foreign / "PG_VERSION").write_bytes(b"unknown")
            frame = {
                "version": 1,
                "profile_root": str(profile),
                "payload_root": str(Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()),
                "launch_token": secrets.token_urlsafe(32),
                "encryption_key": secrets.token_urlsafe(32),
                "database_secret": secrets.token_urlsafe(32),
                "tls_cert": str(profile / "launch.crt"),
                "tls_key": str(profile / "launch.key"),
            }
            flags = ["-I"] if sys.flags.isolated else []
            with subprocess.Popen(
                [sys.executable, *flags, "-B", "-u", "-m", "ragtime.desktop"],
                cwd=profile,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as child:
                assert child.stdin and child.stdout and child.stderr
                child.stdin.write(json.dumps(frame).encode() + b"\n")
                child.stdin.flush()
                try:
                    code = child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
                frames = [json.loads(line) for line in child.stdout]
                self.assertEqual(frames[-1], {"event": "error", "code": "storage"})
                self.assertNotIn(b"_enter_buffered_busy", child.stderr.read())
                self.assertEqual(code, 1)
            self.assertEqual((foreign / "PG_VERSION").read_bytes(), b"unknown")

    def _run(self, scenario: str) -> None:
        flags = ["-I"] if sys.flags.isolated else []
        result = subprocess.run([sys.executable, *flags, "-B", str(Path(__file__).resolve()), scenario], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_parent_eof_while_receiving_confirmation_preserves_the_original(self) -> None:
        self._run("eof")

    def test_expired_confirmation_while_reading_body_cannot_commit(self) -> None:
        self._run("deadline")

    def test_maintenance_failure_after_commit_keeps_candidate_and_requires_restart(self) -> None:
        self._run("maintenance")


async def _exercise(root: Path, scenario: str) -> None:
    import httpx  # inline-import: keep
    import psycopg  # inline-import: keep
    import uvicorn  # inline-import: keep

    from ragtime import desktop  # inline-import: keep
    from ragtime.core.profiles import LaunchContext  # inline-import: keep
    from ragtime.desktop_generations import can_reinstall_previous, current_cluster  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_session  # inline-import: keep

    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    context = LaunchContext(1, root, payload, secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(32), root / "cert", root / "key")
    with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
        async with open_desktop_session(root, payload, context.database_secret) as first:
            with psycopg.connect(first.url) as db:
                db.execute("INSERT INTO users(id,username,auth_provider) VALUES ('owner','local:desktop-owner','local')")
                db.execute("INSERT INTO app_settings(id) VALUES ('default')")
            await first.confirm_owner_ready()

    ready = asyncio.Event()
    shutting_down = asyncio.Event()
    original_timeout = asyncio.timeout
    deadline = asyncio.timeout(None)
    read_end, write_end = os.pipe()
    committed = scenario == "maintenance"

    def timeout(seconds: float | None) -> asyncio.Timeout:
        if scenario == "deadline" and seconds == desktop._ACTIVATION_TIMEOUT:
            return deadline
        return original_timeout(seconds)

    def event(name: str, **_fields: Any) -> None:
        if name == "ready":
            ready.set()

    class ControlledServer:
        """Control request byte timing without replacing ASGI admission or storage."""

        started = False

        def __init__(self, config: Any) -> None:
            self.app = config.app

        @property
        def should_exit(self) -> bool:
            return shutting_down.is_set()

        @should_exit.setter
        def should_exit(self, value: bool) -> None:
            if value:
                shutting_down.set()

        async def serve(self, sockets: list[socket.socket]) -> None:
            port = sockets[0].getsockname()[1]
            async with (
                self.app.router.lifespan_context(self.app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=self.app),
                    trust_env=False,
                    base_url=f"https://127.0.0.1:{port}",
                    headers={"Authorization": f"Bearer {context.launch_token}"},
                ) as client,
            ):
                self.started = True
                await asyncio.wait_for(ready.wait(), 5)
                info = (await client.get("/desktop/activity")).json()
                assert info["pending"]
                body = json.dumps({"launch_id": info["launch_id"]}).encode()

                async def split() -> AsyncIterator[bytes]:
                    yield body[:1]
                    if scenario == "eof":
                        writer.close()
                    elif scenario == "deadline":
                        deadline.reschedule(asyncio.get_running_loop().time())
                    if not committed:
                        await asyncio.wait_for(shutting_down.wait(), 5)
                    yield body[1:]

                headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
                with patch("ragtime.application._start_maintenance", side_effect=OSError("fixture")) as maintenance:
                    result = await client.post("/desktop/activate", content=split(), headers=headers)
                    assert result.status_code == (503 if committed else 409), result.status_code
                    assert maintenance.await_count == int(committed)
                assert self.app.state.pending_activation is not committed
                assert self.app.state.restart_required is committed
                writer.close()

    with (
        os.fdopen(read_end, "rb") as reader,
        os.fdopen(write_end, "wb") as writer,
        patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="2.0.0"),
        patch.object(uvicorn, "Server", ControlledServer),
        patch.object(desktop, "_emit", event),
        patch.object(asyncio, "timeout", timeout),
    ):
        if scenario == "deadline":
            with unittest.TestCase().assertRaises(TimeoutError):
                await desktop._run(context, reader)
        else:
            await desktop._run(context, reader)
    assert (current_cluster(root) != root / "postgres") is committed
    assert can_reinstall_previous(root, "2.0.0") is not committed


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="desktop-late-") as temporary:
        asyncio.run(_exercise(Path(temporary).resolve(), sys.argv[1]))
