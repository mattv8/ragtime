import asyncio
import inspect
import sys
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from ragtime.indexer.tool_health import ToolHealthMonitor, ToolHeartbeatStatus, get_heartbeat_timeout_seconds
from ragtime.rag.prompts import build_tool_system_prompt


class ToolHealthMonitorTests(unittest.TestCase):
    def test_check_once_public_signature(self) -> None:
        self.assertNotIn("on_change", inspect.signature(ToolHealthMonitor.check_once).parameters)

    def test_fast_results_publish_individually(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor()
            release_pg = asyncio.Event()
            published = asyncio.Event()

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                if tool_type == "postgres":
                    await release_pg.wait()
                return SimpleNamespace(success=True, message="")

            async def persist(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                if "http" in statuses:
                    published.set()

            monitor._persist_statuses = persist  # type: ignore[method-assign]
            tools = [{"id": "pg", "tool_type": "postgres"}, {"id": "http", "tool_type": "http_api"}]
            with patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}):
                task = asyncio.create_task(monitor.check_once(tools))
                try:
                    await asyncio.wait_for(published.wait(), 1)
                    self.assertFalse(release_pg.is_set())
                    self.assertIsNotNone(monitor.get_status("http"))
                    self.assertTrue(monitor.is_tool_healthy("http"))
                finally:
                    release_pg.set()
                    result = await asyncio.wait_for(task, 2)
                self.assertEqual(set(result.statuses), {"pg", "http"})

        asyncio.run(scenario())

    def test_heartbeat_timeouts_distinguish_remote_connections(self) -> None:
        cases: list[tuple[dict[str, Any], str, float]] = [
            ({}, "http_api", 10.0),
            ({"host": "db.local"}, "postgres", 10.0),
            ({}, "ssh_shell", 15.0),
            ({}, "windows_shell", 15.0),
            ({}, "solidworks", 15.0),
            ({"ssh_tunnel_enabled": True}, "postgres", 15.0),
            ({"docker_ssh_enabled": True}, "docker", 15.0),
        ]
        for config, tool_type, expected in cases:
            with self.subTest(config=config, tool_type=tool_type):
                self.assertEqual(get_heartbeat_timeout_seconds(config, tool_type), expected)

    def test_remote_probes_are_bounded_without_blocking_http(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor()
            release_remote = asyncio.Event()
            two_remote_started = asyncio.Event()
            current_active = 0
            max_active = 0

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal current_active, max_active
                if tool_type == "http_api":
                    await two_remote_started.wait()
                    release_remote.set()
                else:
                    current_active += 1
                    max_active = max(max_active, current_active)
                    if current_active == 3:
                        two_remote_started.set()
                    try:
                        await release_remote.wait()
                        await asyncio.sleep(0)
                    finally:
                        current_active -= 1
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            tools = [{"id": f"ssh-{i}", "tool_type": "ssh_shell"} for i in range(5)]
            tools.append({"id": "http", "tool_type": "http_api"})
            with patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}):
                result = await asyncio.wait_for(monitor.check_once(tools), timeout=2)
            self.assertEqual(max_active, 3)
            self.assertEqual(len(result.statuses), 6)
            self.assertTrue(all(status.alive for status in result.statuses.values()))

        asyncio.run(scenario())

    def test_fast_results_publish_before_remote_completion(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor()
            release_remote = asyncio.Event()
            published = asyncio.Event()
            changed_ids: set[str] = set()

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                if tool_type == "ssh_shell":
                    await release_remote.wait()
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            async def on_change(result: Any) -> None:
                changed_ids.update(result.changed_tool_ids)
                if "http" in changed_ids:
                    published.set()

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            tools = [{"id": f"ssh-{i}", "tool_type": "ssh_shell"} for i in range(4)]
            tools.append({"id": "http", "tool_type": "http_api"})
            with patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}):
                task = asyncio.create_task(monitor._check_once_internal(tools, on_change=on_change))
                try:
                    await asyncio.wait_for(published.wait(), timeout=2)
                    self.assertFalse(release_remote.is_set())
                    self.assertIsNotNone(monitor.get_status("http"))
                    self.assertTrue(monitor.is_tool_healthy("http"))
                finally:
                    release_remote.set()
                result = await asyncio.wait_for(task, timeout=2)
            self.assertEqual(len(result.statuses), 5)
            self.assertTrue(all(status.alive for status in result.statuses.values()))

        asyncio.run(scenario())

    def test_background_fast_cycles_continue_while_remote_stalls(self) -> None:
        async def scenario() -> None:
            from ragtime.indexer.repository import repository

            monitor = ToolHealthMonitor(interval_seconds=0.05, stale_after_seconds=0.14)
            release_remote = asyncio.Event()
            three_http_checks = asyncio.Event()
            http_checks = 0
            tools = [{"id": f"ssh-{i}", "tool_type": "ssh_shell"} for i in range(4)]
            tools.append({"id": "http-1", "tool_type": "http_api"})

            async def list_tools(*, enabled_only: bool) -> list[Any]:
                return tools

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal http_checks
                if tool_type == "ssh_shell":
                    await release_remote.wait()
                else:
                    http_checks += 1
                    if http_checks >= 3:
                        three_http_checks.set()
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            with (
                patch.object(repository, "list_tool_configs", side_effect=list_tools),
                patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}),
            ):
                monitor.start()
                try:
                    await asyncio.wait_for(three_http_checks.wait(), timeout=2)
                    self.assertFalse(release_remote.is_set())
                    self.assertTrue(monitor.is_tool_healthy("http-1"))
                finally:
                    release_remote.set()
                    await monitor.stop()

        asyncio.run(scenario())

    def test_remote_semaphore_is_shared_across_concurrent_checks(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor()
            release_remote = asyncio.Event()
            three_started = asyncio.Event()
            active = 0
            max_active = 0

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal active, max_active
                active += 1
                max_active = max(max_active, active)
                if active >= 3:
                    three_started.set()
                try:
                    await release_remote.wait()
                    await asyncio.sleep(0)
                finally:
                    active -= 1
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            batch_a = [{"id": f"a-{i}", "tool_type": "ssh_shell"} for i in range(4)]
            batch_b = [{"id": f"b-{i}", "tool_type": "ssh_shell"} for i in range(4)]
            with patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}):

                async def run_checks() -> None:
                    await asyncio.gather(monitor.check_once(batch_a), monitor.check_once(batch_b))

                task = asyncio.create_task(run_checks())
                try:
                    await asyncio.wait_for(three_started.wait(), timeout=2)
                    await asyncio.sleep(0.02)
                    self.assertEqual(max_active, 3)
                finally:
                    release_remote.set()
                    await asyncio.wait_for(task, timeout=2)
                self.assertEqual(max_active, 3)

        asyncio.run(scenario())

    def test_remote_timeout_retains_capacity_until_drain(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor()
            release = asyncio.Event()
            started = 0
            three_started = asyncio.Event()

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal started
                started += 1
                if started == 3:
                    three_started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    await release.wait()
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            tools = [{"id": f"ssh-{i}", "tool_type": "ssh_shell"} for i in range(4)]
            with (
                patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}),
                patch("ragtime.indexer.tool_health.get_heartbeat_timeout_seconds", return_value=0.05),
            ):
                task = asyncio.create_task(monitor.check_once(tools))
                try:
                    await asyncio.wait_for(three_started.wait(), 1)
                    await asyncio.sleep(0.1)
                    self.assertEqual(started, 3)
                finally:
                    release.set()
                    result = await asyncio.wait_for(task, 1)
                    await monitor.stop()
                self.assertEqual(started, 4)
                self.assertTrue(result.statuses["ssh-3"].alive)

        asyncio.run(scenario())

    def test_stop_waits_for_timed_out_probe_to_drain(self) -> None:
        async def scenario() -> None:
            from ragtime.indexer.repository import repository

            monitor = ToolHealthMonitor(interval_seconds=1)
            release_worker = asyncio.Event()
            cancel_count = 0

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal cancel_count
                worker = asyncio.create_task(release_worker.wait())
                while not worker.done():
                    try:
                        await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        cancel_count += 1
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            semaphore = asyncio.Semaphore(1)
            monitor._remote_probe_semaphore = semaphore
            monitor._remote_probe_semaphore_loop = asyncio.get_running_loop()
            with (
                patch.object(repository, "list_tool_configs", return_value=[{"id": "ssh-1", "tool_type": "ssh_shell"}]),
                patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}),
                patch("ragtime.indexer.tool_health.get_heartbeat_timeout_seconds", return_value=0.04),
            ):
                monitor.start()
                stop_task: asyncio.Task[None] | None = None
                try:

                    async def wait_for_timeout() -> None:
                        while not (status := monitor.get_status("ssh-1")) or not status.error or "Heartbeat timeout" not in status.error:
                            await asyncio.sleep(0.005)

                    await asyncio.wait_for(wait_for_timeout(), 2)
                    self.assertTrue(semaphore.locked())
                    stop_task = asyncio.create_task(monitor.stop())
                    await asyncio.sleep(0.05)
                    self.assertFalse(stop_task.done())
                    self.assertEqual(cancel_count, 1)
                    self.assertTrue(semaphore.locked())
                finally:
                    release_worker.set()
                    if stop_task is None:
                        stop_task = asyncio.create_task(monitor.stop())
                    await asyncio.wait_for(stop_task, 2)
                self.assertFalse(semaphore.locked())
                self.assertTrue(stop_task.done())

        asyncio.run(scenario())

    def test_change_callbacks_are_coalesced(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor()
            callback_started = asyncio.Event()
            release_callback = asyncio.Event()
            release_probes = asyncio.Event()
            calls: list[Any] = []

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                if config["id"] != 0:
                    await release_probes.wait()
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            async def on_change(result: Any) -> None:
                calls.append(result)
                callback_started.set()
                await release_callback.wait()

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            tools = [{"id": f"ssh-{i}", "tool_type": "ssh_shell", "connection_config": {"id": i}} for i in range(8)]
            with patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}):
                task = asyncio.create_task(monitor._check_once_internal(tools, on_change=on_change))
                try:
                    await asyncio.wait_for(callback_started.wait(), 1)
                    release_probes.set()
                    await asyncio.wait_for(task, 1)
                    self.assertEqual(len(calls), 1)
                finally:
                    release_probes.set()
                    release_callback.set()
                    if monitor._notify_task:
                        await monitor._notify_task
                    await monitor.stop()
            self.assertLessEqual(len(calls), 2)
            self.assertEqual(set().union(*(call.changed_tool_ids for call in calls)), {f"ssh-{i}" for i in range(8)})

        asyncio.run(scenario())

    def test_blocked_callback_does_not_stall_fast_loop(self) -> None:
        async def scenario() -> None:
            from ragtime.indexer.repository import repository

            monitor = ToolHealthMonitor(interval_seconds=0.05, stale_after_seconds=0.2)
            release = asyncio.Event()
            callback_started = asyncio.Event()
            three_checks = asyncio.Event()
            checks = 0

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal checks
                checks += 1
                if checks >= 3:
                    three_checks.set()
                return SimpleNamespace(success=True, message="")

            async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
                pass

            async def on_change(result: Any) -> None:
                callback_started.set()
                await release.wait()

            monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
            with (
                patch.object(repository, "list_tool_configs", return_value=[{"id": "http-1", "tool_type": "http_api"}]),
                patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}),
            ):
                monitor.start(on_change=on_change)
                try:
                    await asyncio.wait_for(callback_started.wait(), 1)
                    await asyncio.wait_for(three_checks.wait(), 1)
                    self.assertTrue(monitor.is_tool_healthy("http-1"))
                finally:
                    release.set()
                    await monitor.stop()

        asyncio.run(scenario())

    async def _run_started_monitor(
        self,
        monitor: ToolHealthMonitor,
        tools: list[dict[str, Any]],
        heartbeat: Any,
        body: Any,
        *,
        on_change: Any = None,
    ) -> None:
        from ragtime.indexer.repository import repository

        async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
            pass

        monitor._persist_statuses = persist_noop  # type: ignore[method-assign]
        with (
            patch.object(repository, "list_tool_configs", return_value=tools),
            patch.dict(sys.modules, {"ragtime.indexer.routes": SimpleNamespace(_heartbeat_check=heartbeat)}),
        ):
            monitor.start(on_change=on_change)
            try:
                await body()
            finally:
                await monitor.stop()

    def test_healthy_remote_remains_fresh_among_slow_peers(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor(interval_seconds=0.06, stale_after_seconds=0.25)
            fast_checks = 0
            three_checks = asyncio.Event()
            tools = [{"id": "ssh-fast", "tool_type": "ssh_shell", "connection_config": {"fast": True}}]
            tools += [{"id": f"ssh-slow-{i}", "tool_type": "ssh_shell"} for i in range(8)]

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                nonlocal fast_checks
                if config.get("fast"):
                    await asyncio.sleep(0.005)
                    fast_checks += 1
                    if fast_checks >= 3:
                        three_checks.set()
                else:
                    await asyncio.sleep(0.08)
                return SimpleNamespace(success=True, message="")

            async def assert_fresh() -> None:
                await asyncio.wait_for(three_checks.wait(), 0.5)
                await asyncio.sleep(0.01)
                self.assertGreaterEqual(fast_checks, 3)
                self.assertTrue(monitor.is_tool_healthy("ssh-fast"))

            await self._run_started_monitor(monitor, tools, heartbeat, assert_fresh)

        asyncio.run(scenario())

    def test_new_remote_tool_is_not_starved_by_healthy_tools(self) -> None:
        async def scenario() -> None:
            monitor = ToolHealthMonitor(interval_seconds=0.04, stale_after_seconds=0.4)
            now = datetime.now(timezone.utc)
            tools = [
                {
                    "id": f"healthy-{i}",
                    "tool_type": "ssh_shell",
                    "connection_config": {"id": f"healthy-{i}"},
                    "last_test_result": True,
                    "last_test_at": now,
                }
                for i in range(15)
            ]
            await monitor.seed_from_persisted_results(tools)
            tools.append({"id": "new-tool", "tool_type": "ssh_shell", "connection_config": {"id": "new-tool"}})
            probe_counts: dict[str, int] = {}
            new_checked = asyncio.Event()

            async def heartbeat(tool_type: str, config: dict[str, Any]) -> SimpleNamespace:
                await asyncio.sleep(0.02)
                tool_id = str(config["id"])
                probe_counts[tool_id] = probe_counts.get(tool_id, 0) + 1
                if tool_id == "new-tool":
                    new_checked.set()
                return SimpleNamespace(success=True, message="")

            async def assert_probed() -> None:
                await new_checked.wait()
                while not monitor.is_tool_healthy("new-tool"):
                    await asyncio.sleep(0.005)

            await self._run_started_monitor(monitor, tools, heartbeat, lambda: asyncio.wait_for(assert_probed(), 2))
            self.assertGreaterEqual(probe_counts.get("new-tool", 0), 1)
            self.assertTrue(monitor.is_tool_healthy("new-tool"))

        asyncio.run(scenario())

    def test_missing_heartbeat_is_not_healthy(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30)

        self.assertFalse(monitor.is_tool_healthy("tool-a"))
        self.assertEqual(monitor.healthy_tool_ids_for_configs([SimpleNamespace(id="tool-a")]), [])
        self.assertEqual(monitor.filter_healthy_tool_config_dicts([{"id": "tool-a"}]), [])

    def test_read_path_does_not_seed_from_persisted_results(self) -> None:
        # Reads must be pure O(1) lookups: a persisted result alone, without an
        # explicit seed, must NOT make a tool healthy.
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        now = datetime.now(timezone.utc)
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=now, last_test_error=None)

        self.assertEqual(monitor.healthy_tool_ids_for_configs([config]), [])
        self.assertEqual(monitor.filter_healthy_tool_config_dicts([{"id": "tool-a"}]), [])
        self.assertFalse(monitor.is_tool_healthy("tool-a"))

    def test_cold_start_seed_warm_starts_health_after_restart(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        now = datetime.now(timezone.utc)
        # last_test_at older than the normal stale window but within the
        # cold-start grace window — the exact restart scenario.
        last_test_at = now - timedelta(seconds=120)
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=last_test_at, last_test_error=None)

        seeded = asyncio.run(monitor.seed_from_persisted_results([config]))

        self.assertEqual(set(seeded), {"tool-a"})
        self.assertTrue(monitor.is_tool_healthy("tool-a"))
        self.assertEqual(monitor.healthy_tool_ids_for_configs([config]), ["tool-a"])

    def test_cold_start_seed_rejects_results_older_than_grace(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        too_old = datetime.now(timezone.utc) - timedelta(seconds=601)
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=too_old, last_test_error=None)

        seeded = asyncio.run(monitor.seed_from_persisted_results([config]))

        self.assertEqual(seeded, {})
        self.assertFalse(monitor.is_tool_healthy("tool-a"))

    def test_cold_start_seed_does_not_warm_start_failed_results(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        now = datetime.now(timezone.utc)
        config = SimpleNamespace(id="tool-a", last_test_result=False, last_test_at=now, last_test_error="Connection refused")

        asyncio.run(monitor.seed_from_persisted_results([config]))

        self.assertFalse(monitor.is_tool_healthy("tool-a"))
        self.assertEqual(monitor.get_unavailable_reason("tool-a"), "Connection refused")

    def test_known_unavailable_reason_returns_none_without_status(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30)

        self.assertIsNone(monitor.get_known_unavailable_reason("tool-a"))

    def test_known_unavailable_reason_returns_reason_for_stale_or_dead_status(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30)
        now = datetime.now(timezone.utc)
        monitor._statuses = {
            "offline": ToolHeartbeatStatus(tool_id="offline", alive=False, error="Connection refused", checked_at=now),
            "stale": ToolHeartbeatStatus(tool_id="stale", alive=True, checked_at=now - timedelta(seconds=60)),
            "healthy": ToolHeartbeatStatus(tool_id="healthy", alive=True, checked_at=now),
        }

        self.assertEqual(monitor.get_known_unavailable_reason("offline"), "Connection refused")
        self.assertEqual(monitor.get_known_unavailable_reason("stale"), "Heartbeat stale")
        self.assertIsNone(monitor.get_known_unavailable_reason("healthy"))

    def test_cold_start_seed_is_idempotent(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        now = datetime.now(timezone.utc)
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=now, last_test_error=None)

        first = asyncio.run(monitor.seed_from_persisted_results([config]))
        second = asyncio.run(monitor.seed_from_persisted_results([config]))

        self.assertEqual(set(first), {"tool-a"})
        self.assertEqual(second, {})

    def test_cold_start_seed_does_not_overwrite_live_status(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        now = datetime.now(timezone.utc)
        # A live heartbeat already marked the tool offline before seeding runs.
        monitor._statuses = {
            "tool-a": ToolHeartbeatStatus(tool_id="tool-a", alive=False, error="Connection refused", checked_at=now),
        }
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=now, last_test_error=None)

        seeded = asyncio.run(monitor.seed_from_persisted_results([config]))

        self.assertEqual(seeded, {})
        self.assertFalse(monitor.is_tool_healthy("tool-a"))

    def test_cold_start_seed_clamps_future_dated_results(self) -> None:
        # A backward host-clock shift can leave last_test_at in the future.
        # The seed must be clamped to <= now so a later live heartbeat still
        # out-ranks it in the newest-wins guard rather than being dropped.
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        seed_call_time = datetime.now(timezone.utc)
        future = seed_call_time + timedelta(seconds=300)
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=future, last_test_error=None)

        asyncio.run(monitor.seed_from_persisted_results([config]))

        seeded = monitor.get_status("tool-a")
        assert seeded is not None
        assert seeded.checked_at is not None
        self.assertLessEqual(seeded.checked_at, datetime.now(timezone.utc))
        self.assertTrue(monitor.is_tool_healthy("tool-a"))

        persisted: list[dict[str, ToolHeartbeatStatus]] = []

        async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
            persisted.append(statuses)

        monitor._persist_statuses = persist_noop  # type: ignore[method-assign]

        live_time = datetime.now(timezone.utc)
        asyncio.run(monitor._store_statuses({"tool-a": ToolHeartbeatStatus(tool_id="tool-a", alive=False, error="Connection refused", checked_at=live_time)}))

        status = monitor.get_status("tool-a")
        assert status is not None
        self.assertFalse(status.provisional)
        self.assertFalse(status.alive)

    def test_live_heartbeat_overwrites_provisional_seed(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, cold_start_grace_seconds=600)
        seed_time = datetime.now(timezone.utc) - timedelta(seconds=120)
        config = SimpleNamespace(id="tool-a", last_test_result=True, last_test_at=seed_time, last_test_error=None)
        asyncio.run(monitor.seed_from_persisted_results([config]))

        persisted: list[dict[str, ToolHeartbeatStatus]] = []

        async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
            persisted.append(statuses)

        monitor._persist_statuses = persist_noop  # type: ignore[method-assign]

        live_time = datetime.now(timezone.utc)
        asyncio.run(monitor._store_statuses({"tool-a": ToolHeartbeatStatus(tool_id="tool-a", alive=False, error="Connection timeout", checked_at=live_time)}))

        status = monitor.get_status("tool-a")
        assert status is not None
        self.assertFalse(status.provisional)
        self.assertFalse(status.alive)

    def test_only_recent_successful_heartbeats_are_healthy(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30)
        now = datetime.now(timezone.utc)
        monitor._statuses = {
            "healthy": ToolHeartbeatStatus(
                tool_id="healthy",
                alive=True,
                checked_at=now,
            ),
            "offline": ToolHeartbeatStatus(
                tool_id="offline",
                alive=False,
                error="Connection refused",
                checked_at=now,
            ),
            "stale": ToolHeartbeatStatus(
                tool_id="stale",
                alive=True,
                checked_at=now - timedelta(seconds=60),
            ),
        }

        configs = [
            SimpleNamespace(id="healthy"),
            SimpleNamespace(id="offline"),
            SimpleNamespace(id="stale"),
        ]
        self.assertEqual(monitor.healthy_tool_ids_for_configs(configs), ["healthy"])
        self.assertEqual(
            monitor.filter_healthy_tool_config_dicts([{"id": "healthy"}, {"id": "offline"}, {"id": "stale"}]),
            [{"id": "healthy"}],
        )
        self.assertEqual(monitor.get_unavailable_reason("offline"), "Connection refused")
        self.assertEqual(monitor.get_unavailable_reason("stale"), "Heartbeat stale")

    def test_unhealthy_tools_are_excluded_from_prompt_context(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30)
        now = datetime.now(timezone.utc)
        monitor._statuses = {
            "healthy": ToolHeartbeatStatus(
                tool_id="healthy",
                alive=True,
                checked_at=now,
            ),
            "offline": ToolHeartbeatStatus(
                tool_id="offline",
                alive=False,
                error="Connection refused",
                checked_at=now,
            ),
            "missing-heartbeat": ToolHeartbeatStatus(
                tool_id="missing-heartbeat",
                alive=True,
                checked_at=now - timedelta(seconds=60),
            ),
        }

        prompt = build_tool_system_prompt(
            monitor.filter_healthy_tool_config_dicts(
                [
                    {
                        "id": "healthy",
                        "name": "Healthy Docker",
                        "tool_type": "ssh_shell",
                    },
                    {
                        "id": "offline",
                        "name": "Offline Docker",
                        "tool_type": "ssh_shell",
                    },
                    {
                        "id": "missing-heartbeat",
                        "name": "Stale Docker",
                        "tool_type": "ssh_shell",
                    },
                ]
            )
        )

        self.assertIn("Healthy Docker", prompt)
        self.assertNotIn("Offline Docker", prompt)
        self.assertNotIn("Stale Docker", prompt)

    def test_manual_success_refreshes_stale_tool_and_reports_change(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30)
        now = datetime.now(timezone.utc)
        monitor._statuses = {
            "docker-1": ToolHeartbeatStatus(
                tool_id="docker-1",
                alive=True,
                checked_at=now - timedelta(seconds=60),
            )
        }

        persisted_statuses = []

        async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
            persisted_statuses.append(statuses)

        monitor._persist_statuses = persist_noop  # type: ignore[method-assign]

        result = asyncio.run(
            monitor.record_tool_test_result(
                "docker-1",
                success=True,
                message="OK",
                checked_at=now,
            )
        )

        self.assertEqual(result.changed_tool_ids, {"docker-1"})
        self.assertTrue(monitor.is_tool_healthy("docker-1"))
        self.assertIsNone(monitor.get_unavailable_reason("docker-1"))
        self.assertEqual(list(persisted_statuses[0]), ["docker-1"])

    def _run_no_overwrite_failure_scenario(
        self,
        *,
        failures_before_offline: int | None = None,
        checked_at_offset_seconds: int,
    ) -> tuple[ToolHealthMonitor, Any, list[Any]]:
        kwargs: dict[str, Any] = {"stale_after_seconds": 30}
        if failures_before_offline is not None:
            kwargs["failures_before_offline"] = failures_before_offline
        monitor = ToolHealthMonitor(**kwargs)
        now = datetime.now(timezone.utc)
        monitor._statuses = {
            "ssh-1": ToolHeartbeatStatus(
                tool_id="ssh-1",
                alive=True,
                checked_at=now,
            )
        }

        persisted_statuses: list[Any] = []

        async def persist_noop(statuses: Any) -> None:
            persisted_statuses.append(statuses)

        monitor._persist_statuses = persist_noop  # type: ignore[method-assign]

        result = asyncio.run(
            monitor._store_statuses(
                {
                    "ssh-1": ToolHeartbeatStatus(
                        tool_id="ssh-1",
                        alive=False,
                        error="Connection timeout",
                        checked_at=now + timedelta(seconds=checked_at_offset_seconds),
                    )
                }
            )
        )

        return monitor, result, persisted_statuses

    def test_older_heartbeat_does_not_overwrite_newer_manual_test(self) -> None:
        monitor, result, persisted_statuses = self._run_no_overwrite_failure_scenario(checked_at_offset_seconds=-1)

        self.assertEqual(result.statuses, {})
        self.assertEqual(result.changed_tool_ids, set())
        self.assertTrue(monitor.is_tool_healthy("ssh-1"))
        self.assertEqual(persisted_statuses, [])

    def test_single_transient_failure_does_not_disable_healthy_tool(self) -> None:
        monitor, result, persisted_statuses = self._run_no_overwrite_failure_scenario(failures_before_offline=2, checked_at_offset_seconds=1)

        self.assertEqual(result.statuses, {})
        self.assertEqual(result.changed_tool_ids, set())
        self.assertTrue(monitor.is_tool_healthy("ssh-1"))
        self.assertEqual(persisted_statuses, [])

    def test_consecutive_failures_disable_healthy_tool(self) -> None:
        monitor = ToolHealthMonitor(stale_after_seconds=30, failures_before_offline=2)
        now = datetime.now(timezone.utc)
        monitor._statuses = {
            "ssh-1": ToolHeartbeatStatus(
                tool_id="ssh-1",
                alive=True,
                checked_at=now,
            )
        }

        async def persist_noop(statuses: dict[str, ToolHeartbeatStatus]) -> None:
            del statuses

        monitor._persist_statuses = persist_noop  # type: ignore[method-assign]

        asyncio.run(
            monitor._store_statuses(
                {
                    "ssh-1": ToolHeartbeatStatus(
                        tool_id="ssh-1",
                        alive=False,
                        error="Timeout 1",
                        checked_at=now + timedelta(seconds=1),
                    )
                }
            )
        )
        result = asyncio.run(
            monitor._store_statuses(
                {
                    "ssh-1": ToolHeartbeatStatus(
                        tool_id="ssh-1",
                        alive=False,
                        error="Timeout 2",
                        checked_at=now + timedelta(seconds=2),
                    )
                }
            )
        )

        self.assertEqual(result.changed_tool_ids, {"ssh-1"})
        self.assertFalse(monitor.is_tool_healthy("ssh-1"))
        self.assertEqual(monitor.get_unavailable_reason("ssh-1"), "Timeout 2")


if __name__ == "__main__":
    unittest.main()
