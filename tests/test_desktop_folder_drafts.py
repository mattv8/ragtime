import asyncio
import errno
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ragtime.desktop_folder_drafts import (
    NETWORK_DRIVE_DETAIL,
    DraftNotFoundError,
    FolderDraftManager,
    draft_router,
    run_analysis_thread,
)
from ragtime.desktop_folder_grants import FolderGrants, GrantError, GrantNetworkDriveError


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "files"
    root.mkdir()
    (root / "document.txt").write_text("content")
    grants = FolderGrants(tmp_path / "profile")
    calls = []

    async def start(*args):
        calls.append(args)
        await asyncio.sleep(0)
        return "grant-id"

    return root, grants, calls, FolderDraftManager(grants, start)


def test_lifecycle_and_concurrent_start(setup):
    root, _, calls, manager = setup

    async def exercise():
        draft = await manager.create_draft(root)
        reviewed = await manager.analyze_draft(draft["draft_id"])
        results = await asyncio.gather(*[
            manager.start_draft(draft["draft_id"], reviewed["review_token"]) for _ in range(2)
        ])
        assert results == [{"id": "grant-id"}, {"id": "grant-id"}]
        assert len(calls) == 1
        manager.discard_draft(draft["draft_id"])
        manager.discard_draft(draft["draft_id"])

    asyncio.run(exercise())


def test_expiry_and_capacity(setup):
    root, grants, _, manager = setup

    async def exercise():
        manager._max_drafts = 1
        first = await manager.create_draft(root)
        second = await manager.create_draft(root)
        with pytest.raises(DraftNotFoundError):
            await manager.analyze_draft(first["draft_id"])
        manager._ttl_seconds = 0
        with pytest.raises(DraftNotFoundError):
            await manager.analyze_draft(second["draft_id"])
        with pytest.raises(GrantError, match="overlaps"):
            await manager.create_draft(grants._profile_root.parent)

    asyncio.run(exercise())


def test_daemon_timeout():
    release = threading.Event()
    daemon = []

    def block():
        daemon.append(threading.current_thread().daemon)
        release.wait(1)
        return {}

    async def exercise():
        with pytest.raises(TimeoutError):
            await run_analysis_thread(block, timeout=0.01)

    try:
        asyncio.run(exercise())
        assert daemon == [True]
    finally:
        release.set()


def test_blocked_analysis_threads_hold_their_slots_until_they_exit():
    release = threading.Event()

    def block() -> dict:
        release.wait(5)
        return {}

    async def exercise() -> dict:
        for _ in range(4):
            with pytest.raises(TimeoutError):
                await run_analysis_thread(block, timeout=0.01)
        with pytest.raises(GrantError, match="Too many folder checks"):
            await run_analysis_thread(lambda: {}, timeout=1)
        release.set()
        for _ in range(500):
            try:
                return await run_analysis_thread(lambda: {"ok": True}, timeout=1)
            except GrantError:
                await asyncio.sleep(0.01)
        raise AssertionError("timed-out analysis threads never released their slots")

    try:
        assert asyncio.run(exercise()) == {"ok": True}
    finally:
        release.set()


def test_os_errors_in_routes_never_echo_local_paths(setup, monkeypatch):
    root, grants, _, manager = setup
    secret = "/Users/secret/path"
    unreadable = {"detail": "This folder cannot be accessed. Choose an ordinary local folder outside application data."}
    app = FastAPI()
    app.include_router(draft_router)
    app.state.folders = type("Folders", (), {"drafts": manager})()

    def leak(*_args, **_kwargs):
        raise OSError(errno.EACCES, "Permission denied", secret)

    async def leak_async(*_args, **_kwargs):
        raise OSError(errno.EACCES, "Permission denied", secret)

    with TestClient(app) as client:
        monkeypatch.setattr(grants, "pin_draft_root", leak)
        created = client.post("/desktop/indexer/drafts", json={"path": str(root)})
        assert created.status_code == 422
        assert created.json() == unreadable
        monkeypatch.undo()

        draft_id = client.post("/desktop/indexer/drafts", json={"path": str(root)}).json()["draft_id"]
        url = f"/desktop/indexer/drafts/{draft_id}"
        token = client.post(url + "/analyze", json={}).json()["review_token"]

        monkeypatch.setattr(grants, "analyze_pinned", leak)
        analyzed = client.post(url + "/analyze", json={})
        assert analyzed.status_code == 422
        assert analyzed.json() == unreadable
        monkeypatch.undo()

        monkeypatch.setattr(manager, "_start_grant", leak_async)
        started = client.post(url + "/start", json={"review_token": token})
        assert started.status_code == 422
        assert started.json() == unreadable
        assert secret not in created.text + analyzed.text + started.text


def test_http_routes(setup, monkeypatch):
    root, grants, _, manager = setup
    app = FastAPI()
    app.include_router(draft_router)
    app.state.folders = type("Folders", (), {"drafts": manager})()
    with TestClient(app) as client:
        response = client.post("/desktop/indexer/drafts", json={"path": str(root)})
        assert response.status_code == 200
        draft_id = response.json()["draft_id"]
        url = f"/desktop/indexer/drafts/{draft_id}"
        reviewed = client.post(url + "/analyze", json={}).json()
        assert client.post(url + "/start", json={"review_token": "bad"}).status_code == 409
        assert client.post(url + "/start", json={"review_token": "é"}).status_code == 409
        token = reviewed["review_token"]
        assert client.post(url + "/start", json={"review_token": token, "include_code": True}).status_code == 409
        manager._drafts[draft_id].over_limit = True
        assert client.post(url + "/start", json={"review_token": token}).status_code == 422
        manager._drafts[draft_id].over_limit = False
        assert client.post(url + "/start", json={"review_token": token}).json() == {"id": "grant-id"}
        assert client.post(url + "/start", json={"review_token": token}).json() == {"id": "grant-id"}
        assert client.delete(url).json() == {"ok": True}
        assert client.delete(url).json() == {"ok": True}
        assert client.post(url + "/analyze", json={}).status_code == 404
        assert client.post("/desktop/indexer/drafts", json={"path": str(root), "extra": 1}).status_code == 422

        def network(_path):
            raise GrantNetworkDriveError("network")

        monkeypatch.setattr(grants, "pin_draft_root", network)
        response = client.post("/desktop/indexer/drafts", json={"path": str(root)})
        assert response.status_code == 422
        assert response.json() == {"detail": NETWORK_DRIVE_DETAIL, "code": "network_drive_unsupported"}
