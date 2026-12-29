"""Prove protected ASGI admission across first boot of a candidate."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import ssl
import subprocess
import sys
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch


@unittest.skipUnless(os.environ.get("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Requires disposable desktop PostgreSQL")
class DesktopActivationTests(unittest.TestCase):
    def test_real_service_abandons_unacknowledged_upgrade_then_reopens_activated_copy(self) -> None:
        asyncio.run(_upgrade())

    def test_upgrade_blocks_early_writes_and_maintenance_and_binds_one_paint_to_one_session(self) -> None:
        flags = ["-I"] if sys.flags.isolated else []
        result = subprocess.run([sys.executable, *flags, "-B", str(Path(__file__).resolve())], capture_output=True, text=True, timeout=110)
        self.assertEqual(result.returncode, 0, result.stderr)


@asynccontextmanager
async def _service(profile: Path, version: str, credentials: dict[str, str]) -> AsyncIterator[Any]:
    import httpx  # inline-import: keep

    from ragtime.desktop_storage import _certificate  # inline-import: keep

    certificate = await asyncio.to_thread(_certificate, profile)
    token = secrets.token_urlsafe(32)
    frame = {
        "version": 1,
        "profile_root": str(profile),
        "payload_root": str(Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()),
        "launch_token": token,
        "tls_cert": str(certificate),
        "tls_key": str(certificate.with_suffix(".key")),
        **credentials,
    }
    flags = ["-I"] if sys.flags.isolated else []
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        *flags,
        "-B",
        "-u",
        "-m",
        "ragtime.desktop",
        cwd=profile,
        env=dict(os.environ, RAGTIME_DESKTOP_VERSION=version),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert process.stdin and process.stdout
    try:
        process.stdin.write(json.dumps(frame).encode() + b"\n")
        await process.stdin.drain()
        async with asyncio.timeout(90):
            for expected in ("storage", "service"):
                assert json.loads(await process.stdout.readline()) == {"event": "progress", "step": expected}
            ready = json.loads(await process.stdout.readline())
            assert ready["event"] == "ready", ready.get("code")
        trust = ssl.create_default_context(cafile=str(profile / "root.crt"))
        async with httpx.AsyncClient(
            base_url=f"https://127.0.0.1:{ready['port']}",
            verify=trust,
            trust_env=False,
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        ) as client:
            assert (await client.get("/health")).status_code == 200
            yield client
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 50)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        assert process.returncode == 0


async def _upgrade() -> None:
    from ragtime.desktop_generations import can_reinstall_previous, current_cluster  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_session  # inline-import: keep

    credentials = {"database_secret": secrets.token_urlsafe(32), "encryption_key": secrets.token_urlsafe(32)}
    with tempfile.TemporaryDirectory(prefix="Desktop first boot Å ") as directory:
        root = Path(directory).resolve()
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        # Simulate a stopped first install after migrations, before the
        # application has created an owner or confirmed the OS key.
        with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
            async with open_desktop_session(root, payload, credentials["database_secret"]) as interrupted:
                assert interrupted.mode == "first"
        async with _service(root, "1.0.0", credentials) as client:
            assert (await client.get("/desktop/activity")).json()["mode"] == "first"
            original = (await client.get("/auth/me")).json()
        async with _service(root, "2.0.0", credentials) as client:
            activity = (await client.get("/desktop/activity")).json()
            assert activity["mode"] == "upgrade" and activity["pending"]
            assert (await client.patch("/auth/me", json={"theme_pack": "serif"})).status_code == 409
        assert current_cluster(root) == root / "postgres"
        assert can_reinstall_previous(root, "2.0.0")
        async with _service(root, "2.0.0", credentials) as client:
            assert (await client.get("/auth/me")).json() == original
            current = (await client.get("/desktop/activity")).json()
            assert current["mode"] == "upgrade" and current["pending"]
            assert (await client.post("/desktop/activate", json={"launch_id": activity["launch_id"]})).status_code == 409
            assert (await client.post("/desktop/activate", json={"launch_id": current["launch_id"]})).status_code == 200
            assert (await client.patch("/auth/me", json={"theme_pack": "serif"})).status_code == 200
        assert current_cluster(root) != root / "postgres"
        assert not can_reinstall_previous(root, "2.0.0")
        async with _service(root, "2.0.0", credentials) as client:
            current = (await client.get("/desktop/activity")).json()
            assert current["mode"] == "ordinary" and not current["pending"]
            owner = (await client.get("/auth/me")).json()
            assert owner["id"] == original["id"] and owner["theme_pack"] == "serif"


async def _fixture(root: Path, context: Any, url: str) -> None:
    import httpx  # inline-import: keep
    import psycopg  # inline-import: keep

    from ragtime.application import create_desktop_app  # inline-import: keep
    from ragtime.desktop import ActivationFence  # inline-import: keep
    from ragtime.desktop_storage import DesktopSession  # inline-import: keep
    from ragtime.indexer.background_tasks import background_task_service  # inline-import: keep

    session = Mock(spec=DesktopSession, mode="upgrade", profile_root=context.profile_root)
    with psycopg.connect(url) as db:
        db.execute("INSERT INTO users(id, username, auth_provider) VALUES ('existing','local:desktop-owner','local')")
        db.execute("INSERT INTO app_settings(id) VALUES ('default')")

    def create() -> Any:
        fence = ActivationFence()
        fence.arm(180)
        session.activation_guard = fence.commit
        return create_desktop_app(context, 45129, storage_session=session, original_root=root, activation_fence=fence)

    headers = {"Authorization": f"Bearer {context.launch_token}"}
    app = create()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:45129", headers=headers, trust_env=False) as client,
    ):
        state = (await client.get("/desktop/activity")).json()
        assert state["mode"] == "upgrade" and state["pending"]
        assert root in app.state.protected_roots and context.profile_root in app.state.protected_roots
        assert (await client.get("/auth/me")).json()["id"] == "existing"
        assert (await client.get("/desktop/provider")).status_code == 200
        assert (await client.post("/indexes/conversations", json={"title": "early"})).status_code == 409
        assert (await client.post("/desktop/activate", json={"launch_id": "stale"})).status_code == 409
        assert background_task_service._cleanup_task is None
        session.activate.assert_not_awaited()
        # Cross the transport admission boundary, then lose the native parent
        # while the body is still being received by the ASGI server.
        body = json.dumps({"launch_id": state["launch_id"]}).encode()

        async def interrupted_body() -> AsyncIterator[bytes]:
            yield body[:1]
            app.state.activation_fence.close()
            yield body[1:]

        response = await client.post(
            "/desktop/activate", content=interrupted_body(), headers={"Content-Type": "application/json", "Content-Length": str(len(body))}
        )
        assert response.status_code == 409
        session.activate.assert_not_awaited()
        assert (await client.post("/desktop/quiesce")).status_code == 200
        assert (await client.post("/desktop/activate", json={"launch_id": state["launch_id"]})).status_code == 409
    session.activate.assert_not_awaited()
    app = create()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:45129", headers=headers, trust_env=False) as client,
    ):
        next_launch = (await client.get("/desktop/activity")).json()
        assert (await client.post("/desktop/activate", json={"launch_id": state["launch_id"]})).status_code == 409
        token = {"launch_id": next_launch["launch_id"]}
        assert (await client.post("/desktop/activate", headers={"Authorization": "Bearer other"}, json=token)).status_code == 401
        assert (await client.post("/desktop/activate", json=token)).status_code == 200
        assert (await client.post("/desktop/activate", json=token)).status_code == 200
        session.activate.assert_awaited_once()
        assert not (await client.get("/desktop/activity")).json()["pending"]
        assert (await client.patch("/auth/me", json={"theme_pack": "modern"})).status_code == 200
        assert background_task_service._cleanup_task is not None
    session.activate.reset_mock()
    app = create()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:45129", headers=headers, trust_env=False) as client,
    ):
        token = {"launch_id": app.state.launch_id}

        async def fail_after_commit(*args: Any) -> None:
            assert not app.state.pending_activation
            app.state.activation_fence.close()
            raise OSError("fixture cleanup unavailable")

        with patch("ragtime.application._start_maintenance", side_effect=fail_after_commit):
            assert (await client.post("/desktop/activate", json=token)).status_code == 503
        after = (await client.get("/desktop/activity")).json()
        assert not after["pending"] and after["restart"]
        assert (await client.patch("/auth/me", json={"theme_pack": "modern"})).status_code == 409
        session.activate.assert_awaited_once()
    session.mode = "ordinary"
    with psycopg.connect(url) as db:
        db.execute("UPDATE users SET username='missing-fixture' WHERE id='existing'")
    app = create()
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "owner or settings"):
        async with app.router.lifespan_context(app):
            raise AssertionError("An ordinary startup must not recreate the owner")
    session.mode = "upgrade"
    with psycopg.connect(url) as db:
        db.execute("UPDATE users SET username='local:desktop-owner' WHERE id='existing'")
        db.execute("UPDATE app_settings SET openai_compatible_api_key = 'enc::invalid-fixture' WHERE id = 'default'")
    app = create()
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "key verification"):
        async with app.router.lifespan_context(app):
            raise AssertionError("Unverified candidate admitted")
    session.activate.assert_awaited_once()


async def _main() -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep
    from ragtime.desktop_storage import open_desktop_storage  # inline-import: keep

    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    with tempfile.TemporaryDirectory(prefix="activation-") as directory:
        root = Path(directory).resolve()
        context = LaunchContext(1, root, payload, secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(32), root / "cert", root / "key")
        effective = replace(context, profile_root=root / "candidate")
        async with open_desktop_storage(effective.profile_root, payload, context.database_secret) as url:
            select_desktop_profile(effective)
            set_desktop_database_url(url)
            await _fixture(root, effective, url)


if __name__ == "__main__":
    asyncio.run(_main())
