import asyncio
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

from ragtime.indexer.tool_health import ToolHealthCheckResult
from ragtime.main import _handle_tool_health_change
from ragtime.rag.components import RAGComponents

_FAISS_METADATA: dict[str, Any] = {
    "name": "docs",
    "enabled": True,
    "chunk_count": 1,
    "source_type": "upload",
    "vector_store_type": "faiss",
}


class RagRefreshToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_refreshes_tools_without_reinitializing_indexes_or_llm(self) -> None:
        rag = RAGComponents()
        rag._core_ready = True
        rag._request_prompt_cache[("old",)] = "old"
        settings = {"setting": "new"}
        configs = [{"name": "new"}]
        with (
            patch("ragtime.rag.components.get_app_settings", new_callable=AsyncMock, return_value=settings) as get_settings,
            patch("ragtime.rag.components.get_tool_configs", new_callable=AsyncMock, return_value=configs) as get_configs,
            patch.object(rag, "_refresh_system_prompts") as refresh_prompts,
            patch.object(rag, "_create_agent", new_callable=AsyncMock) as create_agent,
            patch.object(rag, "_load_faiss_indexes_background", new_callable=AsyncMock) as load_indexes,
            patch.object(rag, "_schedule_faiss_index_load") as schedule_indexes,
            patch.object(rag, "_init_llm", new_callable=AsyncMock) as init_llm,
        ):
            await rag.refresh_tools()

        self.assertIs(rag._app_settings, settings)
        self.assertIs(rag._tool_configs, configs)
        self.assertEqual(rag._request_prompt_cache, {})
        get_settings.assert_awaited_once()
        get_configs.assert_awaited_once()
        refresh_prompts.assert_called_once()
        create_agent.assert_awaited_once()
        load_indexes.assert_not_called()
        schedule_indexes.assert_not_called()
        init_llm.assert_not_called()

    async def test_refresh_skips_uninitialized_core(self) -> None:
        rag = RAGComponents()
        with (
            patch.object(rag, "initialize", new_callable=AsyncMock) as initialize,
            patch("ragtime.rag.components.get_tool_configs", new_callable=AsyncMock) as get_configs,
            patch.object(rag, "_create_agent", new_callable=AsyncMock) as create_agent,
        ):
            await rag.refresh_tools()
        initialize.assert_not_called()
        get_configs.assert_not_called()
        create_agent.assert_not_called()

    async def test_refresh_waits_for_core_initialization(self) -> None:
        rag = RAGComponents()
        with (
            patch("ragtime.rag.components.get_app_settings", new_callable=AsyncMock, return_value={}),
            patch("ragtime.rag.components.get_tool_configs", new_callable=AsyncMock, return_value=[]),
            patch.object(rag, "_refresh_system_prompts"),
            patch.object(rag, "_create_agent", new_callable=AsyncMock) as create_agent,
        ):
            async with rag._init_lock:
                task = asyncio.create_task(rag.refresh_tools())
                await asyncio.sleep(0)
                self.assertFalse(task.done())
                rag._core_ready = True
            await task
            create_agent.assert_awaited_once()

    async def test_faiss_completion_serializes_with_refresh(self) -> None:
        rag = RAGComponents()
        rag._core_ready = True
        rag._embedding_model = object()
        rag._index_metadata = [dict(_FAISS_METADATA)]
        rag._tool_configs = [
            {"id": "t1", "name": "t1", "tool_type": "postgres"},
            {"id": "t2", "name": "t2", "tool_type": "postgres"},
        ]
        refreshed = [rag._tool_configs[0]]
        build_started = asyncio.Event()
        release_build = asyncio.Event()
        builds: list[list[str]] = []

        async def build_tool(config: dict[str, Any]) -> list[str]:
            build_started.set()
            await release_build.wait()
            return [config["name"]]

        async def create_agent() -> None:
            built = await rag._build_tools_from_configs(skip_knowledge_tool=True)
            builds.append(built)
            rag.agent_executor = cast(Any, built)

        with (
            patch.object(rag, "_load_faiss_indexes_parallel", new_callable=AsyncMock),
            patch.object(rag, "_load_filesystem_faiss_indexes", new_callable=AsyncMock),
            patch.object(rag, "build_tools_from_runtime_config", side_effect=build_tool),
            patch.object(rag, "_create_agent", side_effect=create_agent),
            patch.object(rag, "_refresh_system_prompts"),
            patch("ragtime.rag.components.get_app_settings", new_callable=AsyncMock, return_value={}),
            patch("ragtime.rag.components.get_tool_configs", new_callable=AsyncMock, return_value=refreshed),
        ):
            load = asyncio.create_task(rag._load_faiss_indexes_background())
            await asyncio.wait_for(build_started.wait(), timeout=5)
            refresh = asyncio.create_task(rag.refresh_tools())
            await asyncio.sleep(0)
            self.assertFalse(refresh.done())
            self.assertEqual(len(rag._tool_configs), 2)
            release_build.set()
            await asyncio.wait_for(asyncio.gather(load, refresh), timeout=5)

        self.assertEqual(builds, [["t1", "t2"], ["t1"]])
        self.assertEqual(rag.agent_executor, ["t1"])

    async def test_tool_build_snapshots_configs_across_await(self) -> None:
        rag = RAGComponents()
        rag._tool_configs = [{"name": "t1"}, {"name": "t2"}]
        started = asyncio.Event()
        release = asyncio.Event()

        async def build_tool(config: dict[str, Any]) -> list[str]:
            started.set()
            await release.wait()
            return [config["name"]]

        with patch.object(rag, "build_tools_from_runtime_config", side_effect=build_tool):
            task = asyncio.create_task(rag._build_tools_from_configs(skip_knowledge_tool=True))
            await asyncio.wait_for(started.wait(), timeout=5)
            rag._tool_configs = [{"name": "t1"}]
            release.set()
            self.assertEqual(await asyncio.wait_for(task, timeout=5), ["t1", "t2"])

    async def test_health_change_refreshes_only_when_tools_changed(self) -> None:
        with (
            patch("ragtime.main.invalidate_settings_cache") as invalidate,
            patch("ragtime.main.notify_tools_changed") as notify,
            patch("ragtime.main.rag") as rag,
        ):
            rag.refresh_tools = AsyncMock()
            rag.initialize = AsyncMock()
            await _handle_tool_health_change(cast(ToolHealthCheckResult, SimpleNamespace(changed_tool_ids=[])))
            invalidate.assert_not_called()
            rag.refresh_tools.assert_not_called()
            notify.assert_not_called()
            await _handle_tool_health_change(cast(ToolHealthCheckResult, SimpleNamespace(changed_tool_ids=[1])))
            invalidate.assert_called_once()
            rag.refresh_tools.assert_awaited_once()
            notify.assert_called_once()
            rag.initialize.assert_not_called()

    async def test_overlapping_loads_coalesce_into_one_follow_up(self) -> None:
        rag = RAGComponents()
        rag._embedding_model = object()
        rag._index_metadata = [dict(_FAISS_METADATA)]
        started = [asyncio.Event(), asyncio.Event()]
        release = [asyncio.Event(), asyncio.Event()]
        rebuild_started = [asyncio.Event(), asyncio.Event()]
        rebuild_release = [asyncio.Event(), asyncio.Event()]
        rebuild_calls = 0
        calls = 0
        concurrent = 0
        maximum_concurrent = 0

        async def load(_embedding: Any) -> None:
            nonlocal calls, concurrent, maximum_concurrent
            calls += 1
            concurrent += 1
            maximum_concurrent = max(maximum_concurrent, concurrent)
            try:
                started[calls - 1].set()
                await release[calls - 1].wait()
            finally:
                concurrent -= 1

        async def rebuild() -> None:
            nonlocal rebuild_calls
            current = rebuild_calls
            rebuild_calls += 1
            rebuild_started[current].set()
            await rebuild_release[current].wait()

        with (
            patch.object(rag, "_load_faiss_indexes_parallel", side_effect=load),
            patch.object(rag, "_create_agent", side_effect=rebuild),
            patch.object(rag, "_load_filesystem_faiss_indexes", new_callable=AsyncMock),
        ):
            rag._schedule_faiss_index_load()
            task = rag._faiss_loading_task
            self.assertIsNotNone(task)
            await asyncio.wait_for(started[0].wait(), timeout=5)
            self.assertTrue(rag._indexes_loading)
            self.assertFalse(rag._indexes_ready)
            rag._schedule_faiss_index_load()
            rag._schedule_faiss_index_load()
            self.assertIs(rag._faiss_loading_task, task)
            release[0].set()
            await asyncio.wait_for(rebuild_started[0].wait(), timeout=5)
            self.assertTrue(rag._indexes_loading)
            self.assertFalse(rag._indexes_ready)
            rebuild_release[0].set()
            await asyncio.wait_for(started[1].wait(), timeout=5)
            self.assertTrue(rag._indexes_loading)
            self.assertFalse(rag._indexes_ready)
            release[1].set()
            await asyncio.wait_for(rebuild_started[1].wait(), timeout=5)
            self.assertTrue(rag._indexes_loading)
            self.assertFalse(rag._indexes_ready)
            rebuild_release[1].set()
            assert task is not None
            await asyncio.wait_for(task, timeout=5)

        self.assertFalse(rag._indexes_loading)
        self.assertTrue(rag._indexes_ready)
        self.assertEqual(calls, 2)
        self.assertEqual(maximum_concurrent, 1)
