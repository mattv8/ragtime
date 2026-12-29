import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException, Request

from ragtime.indexer import routes
from ragtime.indexer.faiss_refresh import reserve_folder_names


class FaissFolderMutationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tool = SimpleNamespace(
            name="Display name",
            tool_type=routes.ToolType.FILESYSTEM_INDEXER,
            connection_config={"base_path": "/synthetic", "index_name": "old_folder", "vector_store_type": "faiss"},
        )
        self.enterContext(patch.object(routes.repository, "get_tool_config", return_value=tool))
        self.rename = self.enterContext(patch.object(routes.repository, "rename_tool_config", return_value=(None, {})))
        self.delete_tool = self.enterContext(patch.object(routes.repository, "delete_tool_config", return_value=False))
        self.delete_index = self.enterContext(patch.object(routes.filesystem_indexer, "delete_index", return_value=0))

    async def test_rename_rejects_either_busy_name_before_repository_write(self) -> None:
        for name in ("old_folder", "new_folder"):
            with self.subTest(name=name):
                with reserve_folder_names(name), self.assertRaises(HTTPException) as caught:
                    await asyncio.create_task(routes.update_tool_config("tool", routes.UpdateToolConfigRequest(name="New Folder")))
                self.rename.assert_not_called()
                self.assertEqual(caught.exception.status_code, 409)

    async def test_tool_delete_rejects_busy_folder_before_cleanup_or_cascade(self) -> None:
        request = Request({"type": "http", "method": "DELETE", "path": "/tools/tool"})
        with reserve_folder_names("old_folder"), self.assertRaises(HTTPException) as caught:
            await asyncio.create_task(routes.delete_tool_config("tool", request, None, None))
        self.delete_index.assert_not_called()
        self.delete_tool.assert_not_called()
        self.assertEqual(caught.exception.status_code, 409)

    async def test_index_delete_rejects_busy_folder_before_cleanup(self) -> None:
        with reserve_folder_names("old_folder"), self.assertRaises(HTTPException) as caught:
            await asyncio.create_task(routes.delete_filesystem_index("tool"))
        self.delete_index.assert_not_called()
        self.assertEqual(caught.exception.status_code, 409)

    async def test_rename_does_not_reassign_rows_to_an_existing_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".filesystem-artifacts" / "new_folder").mkdir(parents=True)
            with patch("ragtime.indexer.vector_backends.FAISS_INDEX_BASE_PATH", root), self.assertRaises(HTTPException) as caught:
                await routes.update_tool_config("tool", routes.UpdateToolConfigRequest(name="New Folder"))
        self.rename.assert_not_called()
        self.assertEqual(caught.exception.status_code, 409)
