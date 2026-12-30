"""Admin HTTP contract for workspace search settings and reindex intent."""

import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI, HTTPException

from ragtime.userspace import routes

INDEXES = "/indexes/userspace/code-indexes"
REINDEX = f"{INDEXES}/ws-1/reindex"


class WorkspaceSearchSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.app = FastAPI()
        self.app.include_router(routes.router)
        self.app.dependency_overrides[routes.require_admin] = lambda: object()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def test_ordinary_reindex_preserves_identity_and_only_explicit_adoption_changes_it(self) -> None:
        with patch.object(routes.workspace_code_index_service, "mark_dirty", new_callable=AsyncMock) as enqueue:
            response = await self.client.post(REINDEX)
            self.assertEqual(response.status_code, 200)
            enqueue.assert_awaited_once_with("ws-1", operation="reindex")

            for mode in ("text", "hybrid"):
                enqueue.reset_mock()
                response = await self.client.post(REINDEX, json={"search_mode": mode, "adopt_search_settings": True})
                self.assertEqual(response.status_code, 200)
                enqueue.assert_awaited_once_with("ws-1", operation="reindex", search_mode=mode, adopt_search_settings=True)

    async def test_unconfirmed_or_invalid_conversion_never_enqueues_a_job(self) -> None:
        with patch.object(routes.workspace_code_index_service, "mark_dirty", new_callable=AsyncMock) as enqueue:
            for body in (
                {"search_mode": "hybrid"},
                {"search_mode": "text", "adopt_search_settings": False},
                {"adopt_search_settings": True},
                {"search_mode": "semantic", "adopt_search_settings": True},
            ):
                with self.subTest(body=body):
                    response = await self.client.post(REINDEX, json=body)
                    self.assertEqual(response.status_code, 422)
            enqueue.assert_not_awaited()

    async def test_admin_list_distinguishes_native_mode_from_legacy_indexes(self) -> None:
        summary = {
            "workspace_name": "Parts list",
            "index_name": "private-index",
            "status": "ready",
            "file_count": 1,
            "chunk_count": 1,
            "symbol_count": 0,
            "dirty_path_count": 0,
            "created_at": "2026-07-01T00:00:00Z",
            "updated_at": "2026-07-01T00:00:00Z",
        }
        db = AsyncMock()
        db.query_raw.return_value = [
            {**summary, "workspace_id": "ws-1", "search_mode": "text"},
            {**summary, "workspace_id": "ws-2", "search_mode": None},
        ]
        with patch.object(routes, "get_db", return_value=db):
            response = await self.client.get(INDEXES)
        self.assertEqual(response.status_code, 200)
        self.assertEqual([(row["workspace_id"], row["search_mode"]) for row in response.json()], [("ws-1", "text"), ("ws-2", None)])

    async def test_non_admin_cannot_adopt_new_settings(self) -> None:
        def deny() -> None:
            raise HTTPException(status_code=403)

        self.app.dependency_overrides[routes.require_admin] = deny
        with patch.object(routes.workspace_code_index_service, "mark_dirty", new_callable=AsyncMock) as enqueue:
            response = await self.client.post(REINDEX, json={"search_mode": "hybrid", "adopt_search_settings": True})
        self.assertEqual(response.status_code, 403)
        enqueue.assert_not_awaited()
