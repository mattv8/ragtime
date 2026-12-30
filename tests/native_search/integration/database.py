"""Per-test database, scope and file boundaries for server-side integration tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Literal
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

from prisma import Prisma

from ragtime.search import local
from ragtime.search.contracts import SearchGeneration, SearchScope
from ragtime.search.storage import SearchStore

DATABASE = "NATIVE_SEARCH_TEST_DATABASE_URL"
PACK = "RAGTIME_DESKTOP_EMBEDDINGS_TEST_ASSET_DIR"


@unittest.skipUnless(os.getenv(DATABASE), "Requires NATIVE_SEARCH_TEST_DATABASE_URL for a migrated throwaway database")
class DatabaseCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from ragtime.core import app_settings, database  # inline-import: keep; opt-in server only
        from ragtime.indexer.models import AppSettings  # inline-import: keep
        from ragtime.indexer.repository import IndexerRepository  # inline-import: keep

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.name = "fixture_" + uuid4().hex
        self.url = os.environ[DATABASE]
        target = urlsplit(self.url)
        self.assertIn(target.hostname, {"127.0.0.1", "::1", "localhost"})
        self.assertNotIn(target.path, {"", "/", "/postgres", "/template0", "/template1"})
        self.database_name = target.path[1:]
        self.db = Prisma(datasource={"url": self.url})
        await self.db.connect()
        self.addAsyncCleanup(self.db.disconnect)
        identity = await self.db.query_raw("SELECT current_database() AS name, current_schema() AS schema")
        self.assertEqual(identity, [{"name": self.database_name, "schema": "public"}])
        self.enterContext(patch.object(database._manager, "_db", self.db))
        self.store = SearchStore(self.db)
        self.settings = AppSettings(search_mode="text", chunking_use_tokens=False)
        self.enterContext(patch.object(IndexerRepository, "get_settings", return_value=self.settings))
        self.enterContext(patch.object(app_settings.SettingsCache.get_instance(), "_settings", self.settings.model_dump()))
        self.enterContext(patch.object(app_settings.SettingsCache, "get_settings", side_effect=self.settings.model_dump))

    def scope(self, source: str, index_id: str | None = None) -> SearchScope:
        scope = SearchScope(source, index_id or self.name)
        self.addAsyncCleanup(self.store.delete, scope)
        return scope

    async def active(self, scope: SearchScope) -> SearchGeneration:
        active = await self.store.active(scope)
        if active is None:
            self.fail(f"No published generation for {scope.source}")
        return active


class AdapterCase(DatabaseCase):
    mode: Literal["text", "hybrid"] = "text"

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from ragtime.indexer import vector_utils  # inline-import: keep; server dependencies are opt-in
        from ragtime.search import indexing  # inline-import: keep

        self.settings.search_mode = self.mode
        if self.mode == "hybrid":
            self.enterContext(patch.object(local, "_SERVER_ASSETS", Path(os.environ[PACK])))
            self.addAsyncCleanup(local.close_builtin_embeddings)
            return
        for module, name in (
            (local, "builtin_fingerprint"),
            (local, "get_builtin_embeddings"),
            (indexing, "builtin_fingerprint"),
            (indexing, "get_builtin_embeddings"),
            (vector_utils, "resolve_provider_api_key"),
        ):
            trap = self.enterContext(patch.object(module, name, side_effect=AssertionError(f"Text mode invoked {name}")))
            self.addCleanup(trap.assert_not_called)
