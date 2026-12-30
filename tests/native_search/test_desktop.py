"""Native folder boundary tests with private grants and synthetic model/DB boundaries."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import FastAPI

from ragtime import desktop_folder_store as storage
from ragtime.desktop_folder_drafts import draft_router
from ragtime.desktop_folders import DesktopFolders, router
from ragtime.search import local
from ragtime.search.contracts import SearchRecord

_VECTOR = [1.0] + [0.0] * 383


class DesktopIndexTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve()
        self.source = self.root / "notes"
        self.source.mkdir()
        self.note = self.source / "guide.md"
        self.note.write_text("# First\nIntro\n# Second\nFollow-up", encoding="utf-8")
        self.folders = DesktopFolders(self.root / "profile", self.root, "unused")
        self.addAsyncCleanup(self.folders.close)
        self.store = self.enterContext(patch.object(self.folders, "store"))
        self.rows: dict[str, list[SearchRecord]] = {}
        self.bound = ""
        self.store.inventory.side_effect = self.inventory
        self.store.publish.side_effect = self.publish
        self.store.vectors.side_effect = self.vectors
        self.store.has_vectors.side_effect = lambda ids, fingerprint: self.bound == fingerprint
        self.store.search.side_effect = self.candidates
        self.fingerprint = self.enterContext(patch.object(local, "builtin_fingerprint", return_value="pack"))
        self.model = Mock(
            aembed_documents=AsyncMock(side_effect=lambda texts: [_VECTOR for _ in texts]), aembed_query=AsyncMock(return_value=_VECTOR), aclose=AsyncMock()
        )
        self.get_model = self.enterContext(patch.object(local, "get_builtin_embeddings", return_value=self.model))
        app = FastAPI()
        app.state.folders = self.folders
        app.include_router(router)
        app.include_router(draft_router)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))

    def inventory(self, grant_id: str) -> "storage.FolderInventory":
        files = {
            path: storage.FileState(rows[0].metadata["signature"], len(rows), all(row.embedding is not None for row in rows), rows[0].metadata["source_hash"])
            for path, rows in self.rows.items()
        }
        return storage.FolderInventory(self.bound, files)

    def publish(self, grant_id: str, delta: "storage.FolderDelta", **_: object) -> None:
        self.bound = delta.fingerprint
        for path in delta.removed:
            self.rows.pop(path, None)
        self.rows.update(delta.changed)

    def vectors(self, grant_id: str, fingerprint: str, paths: list[str]) -> dict[str, list[float]]:
        self.assertEqual(self.bound, fingerprint)
        return {r.content: list(r.embedding) for p in paths for r in self.rows.get(p, []) if r.embedding is not None}

    def candidates(self, ids: list[str], *args: object, **kwargs: object) -> list[dict]:
        return [
            {"grant_id": ids[0], "path": p, "ordinal": r.ordinal, "content": r.content, "score": 1.0, "source_hash": r.metadata["source_hash"]}
            for p, rows in self.rows.items()
            for r in rows[:1]
        ]

    async def grant(self, **options: object) -> str:
        draft = await self.client.post("/desktop/indexer/drafts", json={"path": str(self.source)})
        self.assertEqual(draft.status_code, 200, draft.text)
        draft_id = draft.json()["draft_id"]
        analysis = await self.client.post(f"/desktop/indexer/drafts/{draft_id}/analyze", json=options)
        self.assertEqual(analysis.status_code, 200, analysis.text)
        review_token = analysis.json()["review_token"]
        response = await self.client.post(
            f"/desktop/indexer/drafts/{draft_id}/start", json={"review_token": review_token, **options}
        )
        self.assertEqual(response.status_code, 200, response.text)
        grant_id = response.json()["id"]
        await self.folders.wait(grant_id)
        self.assertEqual((await self.folders.list_folders())[0]["state"], "ready")
        return grant_id

    async def refresh(self, grant_id: str, **options: object) -> None:
        response = await self.client.post(f"/desktop/folders/{grant_id}/scan", json=options or None)
        self.assertEqual(response.status_code, 200)
        await self.folders.wait(grant_id)
        self.assertEqual((await self.folders.list_folders())[0]["state"], "ready")

    async def test_text_grant_and_bodyless_refresh_never_touch_a_model_or_vectors(self) -> None:
        grant_id = await self.grant(search_mode="text")
        await self.refresh(grant_id)
        self.assertEqual((await self.client.get("/desktop/folders")).json()[0]["search_mode"], "text")
        rows = await self.folders.search("Intro", grant_id)
        self.assertEqual(rows[0]["path"], "guide.md")
        self.assertTrue(all(r.embedding is None for r in self.rows["guide.md"]))
        self.store.has_vectors.assert_not_called()
        self.store.vectors.assert_not_called()
        self.fingerprint.assert_not_called()
        self.get_model.assert_not_called()
        self.assertIsNone(self.store.search.call_args.args[3])
        await self.refresh(grant_id, search_mode="hybrid")
        self.assertEqual(self.model.aembed_documents.await_count, 1)
        await self.refresh(grant_id, search_mode="text")
        self.fingerprint.reset_mock()
        await self.folders.search("Intro", grant_id)
        self.fingerprint.assert_not_called()
        self.model.aembed_query.assert_not_awaited()

    async def test_structural_code_is_only_available_to_local_search_after_opt_in(self) -> None:
        source = self.source / "engine.py"
        source.write_text("class Motor:\n    def start_engine(self):\n        return True\n", encoding="utf-8")
        grant_id = await self.grant(search_mode="text")
        self.assertNotIn(source.name, self.rows)
        await self.refresh(grant_id, include_code=True)
        self.assertIn("start_engine", {name for r in self.rows[source.name] for name in r.identifiers})
        self.assertTrue(any(r.metadata["structure"]["definitions"] for r in self.rows[source.name]))
        self.assertNotIn(source.name, [row["path"] for row in await self.folders.search("Motor", grant_id)])
        result = await self.client.post("/desktop/folders/search", json={"query": "Motor", "grant_id": grant_id})
        self.assertIn(source.name, [row["path"] for row in result.json()])
        await self.refresh(grant_id, include_code=False)
        self.assertNotIn(source.name, self.rows)
        self.get_model.assert_not_called()

    async def test_only_changed_sections_embed_and_unchanged_paths_skip_reading(self) -> None:
        extra = self.source / "extra.txt"
        extra.write_text("Extra", encoding="utf-8")
        grant_id = await self.grant()
        self.assertEqual(self.bound, "pack")
        self.get_model.assert_called_with(asset_dir=self.root / "models")
        self.fingerprint.assert_called_with(asset_dir=self.root / "models")
        self.model.aembed_documents.reset_mock()
        with patch.object(self.folders.grants, "read_text", wraps=self.folders.grants.read_text) as read:
            await self.refresh(grant_id)
            if self.rows["guide.md"][0].metadata["signature"]:
                read.assert_not_called()
        self.model.aembed_documents.assert_not_awaited()
        self.note.write_text("# First\nIntro\n# Second\nReplacement", encoding="utf-8")
        extra.unlink()
        await self.refresh(grant_id)
        self.model.aembed_documents.assert_awaited_once_with(["# Second\nReplacement"])
        self.assertNotIn("extra.txt", self.rows)
        self.note.write_text("", encoding="utf-8")
        await self.refresh(grant_id)
        self.assertFalse(self.rows)
        await self.folders.close()
        self.model.aclose.assert_awaited_once()

    async def test_unavailable_pack_and_failed_inference_retry_missing_sections_only(self) -> None:
        self.fingerprint.side_effect = OSError("missing")
        grant_id = await self.grant()
        self.assertEqual(self.bound, "")
        self.assertTrue(await self.folders.search("Intro", grant_id))
        self.get_model.assert_not_called()
        self.fingerprint.side_effect = None
        self.model.aembed_documents.side_effect = RuntimeError("unavailable")
        await self.refresh(grant_id)
        self.assertEqual(self.bound, "pack")
        self.assertIsNone(self.rows["guide.md"][0].embedding)
        self.model.aembed_documents.side_effect = lambda texts: [_VECTOR for _ in texts]
        await self.refresh(grant_id)
        self.assertEqual(self.rows["guide.md"][0].embedding, _VECTOR)
        self.fingerprint.return_value = "other-pack"
        self.model.aembed_documents.reset_mock()
        await self.refresh(grant_id)
        self.assertEqual(self.bound, "pack")
        self.model.aembed_documents.assert_not_awaited()
        self.assertTrue(await self.folders.search("Intro", grant_id))
        self.model.aembed_query.assert_not_awaited()
        self.assertIsNone(self.store.search.call_args.args[3])

    async def test_failed_refresh_keeps_older_state_but_stale_or_revoked_text_is_not_returned(self) -> None:
        grant_id = await self.grant()
        self.note.write_text("Replacement", encoding="utf-8")
        self.store.publish.side_effect = OSError("failed transaction")
        await self.folders.scan(grant_id)
        await self.folders.wait(grant_id)
        self.assertEqual((await self.folders.list_folders())[0]["state"], "error")
        self.assertIn("Intro", self.rows["guide.md"][0].content)
        self.assertEqual(await self.folders.search("Intro", grant_id), [])
        await self.folders.remove(grant_id)
        self.store.remove.assert_called_once_with(grant_id)
        self.assertEqual(await self.folders.search("Intro", grant_id), [])

    async def test_unproven_root_does_not_probe_pack_or_read_cached_content(self) -> None:
        grant_id = await self.grant()
        self.fingerprint.reset_mock()
        self.source.rename(self.root / "moved")
        self.source.mkdir()
        self.note.write_text("# First\nIntro\n# Second\nFollow-up", encoding="utf-8")
        self.assertEqual(await self.folders.search("Intro", grant_id), [])
        self.fingerprint.assert_not_called()
        self.store.search.assert_not_called()

    async def test_bad_vectors_leave_usable_text_and_partial_refresh_repairs_only_missing_chunks(self) -> None:
        self.note.write_text("\n".join(f"# Topic {i}\nsection {i}" for i in range(17)), encoding="utf-8")
        self.model.aembed_documents.side_effect = [[_VECTOR] * 16, [[float("nan")] * 384]]
        grant_id = await self.grant()
        rows = self.rows["guide.md"]
        self.assertEqual(len(rows), 17)
        self.assertEqual(rows[0].embedding, _VECTOR)
        self.assertIsNone(rows[-1].embedding)
        self.model.aembed_query.return_value = [0.0] * 384
        self.assertTrue(await self.folders.search("Topic", grant_id))
        self.assertIsNone(self.store.search.call_args.args[3])
        self.model.aembed_documents.side_effect = [[_VECTOR]]
        self.model.aembed_documents.reset_mock()
        await self.refresh(grant_id)
        self.model.aembed_documents.assert_awaited_once_with(["# Topic 16\nsection 16"])
        self.assertEqual(self.rows["guide.md"][-1].embedding, _VECTOR)

    async def test_close_drains_a_running_batch_and_never_publishes_cancelled_work(self) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocked(texts: list[str]) -> list[list[float]]:
            entered.set()
            await release.wait()
            return [_VECTOR for _ in texts]

        self.model.aembed_documents.side_effect = blocked
        await self.folders.grant(self.source)
        await asyncio.wait_for(entered.wait(), 2)
        closing = asyncio.create_task(self.folders.close())
        await asyncio.sleep(0)
        self.assertFalse(closing.done())
        release.set()
        await closing
        self.store.publish.assert_not_called()
        self.model.aclose.assert_awaited_once()
