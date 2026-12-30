"""A fresh service must replay the action saved with a tool job, or refuse before admitting a new one."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import patch

from prisma import Json
from prisma.enums import ToolType

from ragtime.indexer.models import FilesystemConnectionConfig, VectorStoreType
from ragtime.search.contracts import SearchRecord, SearchScope
from ragtime.search.policy import policy_from_settings
from tests.native_search.integration.database import DatabaseCase

_SECRETS = ("fixture-password", "fixture-api-key", "source.invalid")
_JOB_TABLES = {"filesystem": "filesystem_index_jobs", "schema": "schema_index_jobs", "pdm": "pdm_index_jobs"}


class ToolRetryTests(DatabaseCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from ragtime.indexer import vector_utils  # inline-import: keep; opt-in server only

        self.settings.search_mode = "hybrid"
        self.settings.embedding_provider = "openai"
        self.settings.embedding_model = "text-embedding-3-small"
        self.settings.embedding_dimensions = 1536
        self.settings.openai_api_key = "fixture-api-key"
        provider = self.enterContext(patch.object(vector_utils, "resolve_provider_api_key", side_effect=AssertionError("Provider setup during admission")))
        self.addCleanup(provider.assert_not_called)

    async def rows(self, source: str) -> list[dict]:
        return await self.db.query_raw(
            f"SELECT id::text AS id, status::text AS status, search_intent FROM {_JOB_TABLES[source]} WHERE tool_config_id=$1 ORDER BY created_at", self.name
        )

    async def finish_as(self, source: str, status: str) -> None:
        kind = {"filesystem": "FilesystemIndexStatus", "schema": "SchemaIndexStatus", "pdm": "PdmIndexStatus"}[source]
        await self.db.execute_raw(f'UPDATE {_JOB_TABLES[source]} SET status=$2::text::"{kind}" WHERE tool_config_id=$1', self.name, status)

    async def publish_external(self, scope: SearchScope) -> None:
        generation = await self.store.begin(scope, policy_from_settings(self.settings, dimension=1536))
        await self.store.stage(generation, [SearchRecord("existing", "Serving record")])
        await self.store.publish(generation)

    async def admit(self, service: Any, action: Callable[[], Awaitable[Any]]) -> tuple[Any, Any]:
        """Persist a real job, but stop at the worker boundary so that no source or provider is contacted."""
        with patch.object(service, "_process_index") as worker:
            job = await action()
            tasks = getattr(service, "_running_tasks", None) or getattr(service, "_active_tasks", {})
            await asyncio.gather(*tasks.values())
        return job, worker

    async def check_source(self, source: str, tool_type: ToolType, config: dict, service_type: Any, trigger: Callable[..., Awaitable[Any]]) -> None:
        from ragtime.search.job_intent import JobIntentError  # inline-import: keep; server-only contract

        await self.db.toolconfig.create(data={"id": self.name, "name": self.name, "toolType": tool_type, "connectionConfig": Json(config)})
        self.addAsyncCleanup(self.db.toolconfig.delete, where={"id": self.name})
        self.addAsyncCleanup(self.db.execute_raw, f"DELETE FROM {_JOB_TABLES[source]} WHERE tool_config_id=$1", self.name)
        scope = self.scope(source)
        await self.publish_external(scope)
        serving = await self.active(scope)

        for options in ({"full_reindex": True, "search_mode": "text", "adopt_search_settings": True}, {"full_reindex": False}):
            with self.subTest(source=source, options=options):
                original = service_type()
                await self.admit(original, lambda: trigger(original, **options))
                await self.finish_as(source, "failed")
                saved = (await self.rows(source))[-1]
                intent = saved["search_intent"]
                self.assertEqual(intent["full_reindex"], options["full_reindex"])
                self.assertEqual(intent["adopt_search_settings"], options.get("adopt_search_settings", False))
                self.assertFalse([secret for secret in _SECRETS if secret in json.dumps(intent)])

                fresh = service_type()
                retried, worker = await self.admit(fresh, lambda: fresh.retry_job(saved["id"]))
                self.assertIsNotNone(retried)
                worker.assert_called_once()
                replayed = worker.call_args.kwargs["intent"]
                self.assertEqual(replayed.model_dump(mode="json"), intent)
                self.assertEqual((await self.rows(source))[-1]["search_intent"], intent)
                self.assertEqual(await self.active(scope), serving)
                await self.finish_as(source, "failed")

        latest = (await self.rows(source))[-1]["id"]

        async def refuse() -> None:
            before = await self.rows(source)
            service = service_type()
            with patch.object(service, "_process_index") as worker, self.assertRaises(JobIntentError):
                await service.retry_job(latest)
            worker.assert_not_called()
            self.assertEqual(await self.rows(source), before)

        await self.publish_external(scope)
        await refuse()
        await self.db.execute_raw(f"UPDATE {_JOB_TABLES[source]} SET search_intent=NULL WHERE tool_config_id=$1", self.name)
        await refuse()

    async def test_filesystem_retry_replays_saved_action(self) -> None:
        from ragtime.indexer.filesystem_service import FilesystemIndexerService  # inline-import: keep

        config = FilesystemConnectionConfig(base_path=str(self.root), index_name=self.name, vector_store_type=VectorStoreType.PGVECTOR)

        async def trigger(service: Any, **options: Any) -> Any:
            return await service.trigger_index(self.name, config, **options)

        await self.check_source("filesystem", ToolType.filesystem_indexer, config.model_dump(mode="json"), FilesystemIndexerService, trigger)

    async def test_schema_retry_replays_saved_action(self) -> None:
        from ragtime.indexer.schema_service import SchemaIndexerService  # inline-import: keep

        config = {"host": "source.invalid", "user": "fixture", "password": "fixture-password", "database": "fixture"}

        async def trigger(service: Any, **options: Any) -> Any:
            return await service.trigger_index(self.name, "postgres", config, tool_name=self.name, **options)

        await self.check_source("schema", ToolType.postgres, config, SchemaIndexerService, trigger)

    async def test_pdm_retry_replays_saved_action(self) -> None:
        from ragtime.indexer.pdm_service import PdmIndexerService  # inline-import: keep

        config = {"host": "source.invalid", "user": "fixture", "password": "fixture-password", "database": "fixture"}

        async def trigger(service: Any, **options: Any) -> Any:
            return await service.trigger_index(self.name, config, tool_name=self.name, **options)

        await self.check_source("pdm", ToolType.solidworks_pdm, config, PdmIndexerService, trigger)
