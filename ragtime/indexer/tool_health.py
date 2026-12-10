import asyncio
import contextlib
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from ragtime.core.logging import get_logger

logger = get_logger(__name__)


TOOL_HEALTH_CHECK_INTERVAL_SECONDS = 30.0
TOOL_HEALTH_STALE_AFTER_SECONDS = TOOL_HEALTH_CHECK_INTERVAL_SECONDS * 3
TOOL_HEALTH_FAILURES_BEFORE_OFFLINE = 2
TOOL_HEARTBEAT_TIMEOUT_SECONDS = 10.0
TOOL_HEARTBEAT_REMOTE_TIMEOUT_SECONDS = 15.0
TOOL_HEALTH_MAX_CONCURRENT_REMOTE_PROBES = 3
# Cold-start grace window for provisional statuses seeded from persisted test
# results. A process restart inherently pauses live heartbeats; during that gap
# we trust the last persisted DB state so default-all workspaces do not briefly
# resolve to zero tools. This window must comfortably exceed a slow container
# boot (image pull, Postgres init, migrations) so the seed survives until the
# first live heartbeat lands and overwrites it.
TOOL_HEALTH_COLD_START_GRACE_SECONDS = 600.0


@dataclass(frozen=True)
class ToolHeartbeatStatus:
    tool_id: str
    alive: bool
    latency_ms: float | None = None
    error: str | None = None
    checked_at: datetime | None = None
    # True only for statuses seeded from persisted test results at startup.
    # Provisional statuses use the longer cold-start grace window for freshness
    # and are always overwritten by the first live heartbeat (which carries a
    # newer checked_at). They never survive a normal heartbeat cycle.
    provisional: bool = False

    def checked_at_iso(self) -> str:
        checked_at = self.checked_at or datetime.now(timezone.utc)
        return checked_at.isoformat()


@dataclass(frozen=True)
class ToolHealthCheckResult:
    statuses: dict[str, ToolHeartbeatStatus]
    changed_tool_ids: set[str]


def _is_remote_ssh_heartbeat(
    connection_config: dict[str, Any] | None,
    tool_type: str | Any | None = None,
) -> bool:
    config = connection_config or {}
    tool_type_value = getattr(tool_type, "value", tool_type)
    return (
        tool_type_value in {"ssh_shell", "windows_shell", "solidworks"}
        or bool(config.get("ssh_tunnel_enabled", False))
        or bool(config.get("docker_ssh_enabled", False))
    )


def get_heartbeat_timeout_seconds(
    connection_config: dict[str, Any] | None,
    tool_type: str | Any | None = None,
) -> float:
    """Return the heartbeat timeout for a tool connection."""
    return TOOL_HEARTBEAT_REMOTE_TIMEOUT_SECONDS if _is_remote_ssh_heartbeat(connection_config, tool_type) else TOOL_HEARTBEAT_TIMEOUT_SECONDS


def _tool_attr(tool: Any, name: str, default: Any = None) -> Any:
    if isinstance(tool, dict):
        return tool.get(name, default)
    return getattr(tool, name, default)


class ToolHealthMonitor:
    """Background heartbeat cache for runtime tool availability."""

    def __init__(
        self,
        *,
        interval_seconds: float = TOOL_HEALTH_CHECK_INTERVAL_SECONDS,
        stale_after_seconds: float = TOOL_HEALTH_STALE_AFTER_SECONDS,
        failures_before_offline: int = TOOL_HEALTH_FAILURES_BEFORE_OFFLINE,
        cold_start_grace_seconds: float = TOOL_HEALTH_COLD_START_GRACE_SECONDS,
    ) -> None:
        self.interval_seconds = interval_seconds
        self.stale_after_seconds = stale_after_seconds
        self.failures_before_offline = max(1, failures_before_offline)
        self.cold_start_grace_seconds = max(stale_after_seconds, cold_start_grace_seconds)
        self._remote_probe_semaphore: asyncio.Semaphore | None = None
        self._remote_probe_semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._statuses: dict[str, ToolHeartbeatStatus] = {}
        self._failure_counts: dict[str, int] = {}
        self._subscribers: set[asyncio.Queue[ToolHealthCheckResult]] = set()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._pending_change_statuses: dict[str, ToolHeartbeatStatus] = {}
        self._pending_changed_tool_ids: set[str] = set()
        self._notify_task: asyncio.Task[None] | None = None
        self._active_probe_tasks: set[asyncio.Task[Any]] = set()
        self._seeded = False

    def get_status(self, tool_id: str | None) -> ToolHeartbeatStatus | None:
        if not tool_id:
            return None
        return self._statuses.get(tool_id)

    def get_statuses(self) -> dict[str, ToolHeartbeatStatus]:
        return dict(self._statuses)

    async def subscribe(self) -> asyncio.Queue[ToolHealthCheckResult]:
        queue: asyncio.Queue[ToolHealthCheckResult] = asyncio.Queue(maxsize=10)
        async with self._lock:
            self._subscribers.add(queue)
        return queue

    async def unsubscribe(self, queue: asyncio.Queue[ToolHealthCheckResult]) -> None:
        async with self._lock:
            self._subscribers.discard(queue)

    def is_status_fresh(
        self,
        status: ToolHeartbeatStatus | None,
        *,
        now: datetime | None = None,
    ) -> bool:
        if status is None or status.checked_at is None:
            return False
        reference = now or datetime.now(timezone.utc)
        checked_at = status.checked_at
        if checked_at.tzinfo is None:
            checked_at = checked_at.replace(tzinfo=timezone.utc)
        limit = self.cold_start_grace_seconds if status.provisional else self.stale_after_seconds
        return (reference - checked_at).total_seconds() <= limit

    def is_tool_healthy(self, tool_id: str | None) -> bool:
        status = self.get_status(tool_id)
        return bool(status and status.alive and self.is_status_fresh(status))

    def _get_status_unavailable_reason(self, status: ToolHeartbeatStatus) -> str | None:
        if not self.is_status_fresh(status):
            return "Heartbeat stale"
        if not status.alive:
            return status.error or "Heartbeat failed"
        return None

    def get_unavailable_reason(self, tool_id: str | None) -> str | None:
        if not tool_id:
            return "Missing tool id"
        status = self.get_status(tool_id)
        if status is None:
            return "No recent heartbeat"
        return self._get_status_unavailable_reason(status)

    def get_known_unavailable_reason(self, tool_id: str | None) -> str | None:
        if not tool_id:
            return None
        status = self.get_status(tool_id)
        if status is None:
            return None
        return self._get_status_unavailable_reason(status)

    def filter_healthy_tool_config_dicts(self, tool_configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [config for config in tool_configs if self.is_tool_healthy(str(config.get("id") or ""))]

    def healthy_tool_ids_for_configs(self, tool_configs: list[Any]) -> list[str]:
        healthy_ids: list[str] = []
        for tool in tool_configs:
            tool_id = str(_tool_attr(tool, "id", "") or "")
            if tool_id and self.is_tool_healthy(tool_id):
                healthy_ids.append(tool_id)
        return healthy_ids

    def _coerce_persisted_status(self, tool: Any, *, now: datetime) -> ToolHeartbeatStatus | None:
        """Build a provisional status from a tool's persisted test result.

        Returns None when the tool has no usable persisted result or when that
        result is older than the cold-start grace window. Runs only at startup
        seeding time, never on the request hot path.
        """
        tool_id = str(_tool_attr(tool, "id", "") or "")
        if not tool_id:
            return None

        last_test_result = _tool_attr(tool, "last_test_result", None)
        if last_test_result is None:
            last_test_result = _tool_attr(tool, "lastTestResult", None)
        last_test_at = _tool_attr(tool, "last_test_at", None)
        if last_test_at is None:
            last_test_at = _tool_attr(tool, "lastTestAt", None)
        if last_test_result is None or last_test_at is None:
            return None

        if isinstance(last_test_at, str):
            try:
                last_test_at = datetime.fromisoformat(last_test_at)
            except ValueError:
                return None
        if not isinstance(last_test_at, datetime):
            return None
        if last_test_at.tzinfo is None:
            last_test_at = last_test_at.replace(tzinfo=timezone.utc)
        if (now - last_test_at).total_seconds() > self.cold_start_grace_seconds:
            return None

        last_test_error = _tool_attr(tool, "last_test_error", None)
        if last_test_error is None:
            last_test_error = _tool_attr(tool, "lastTestError", None)
        # Clamp checked_at to now so a backward host-clock shift across the
        # restart can never stamp the seed in the future. A future-dated seed
        # would otherwise out-rank the first live heartbeat in the
        # newest-wins guard in _store_statuses and pin a stale state.
        seed_checked_at = min(last_test_at, now)
        return ToolHeartbeatStatus(
            tool_id=tool_id,
            alive=bool(last_test_result),
            error=None if last_test_result else last_test_error,
            checked_at=seed_checked_at,
            provisional=True,
        )

    async def seed_from_persisted_results(self, tool_configs: list[Any] | None = None) -> dict[str, ToolHeartbeatStatus]:
        """Warm-start in-memory health from persisted test results, exactly once.

        Must be awaited during startup BEFORE the first reader (e.g.
        ``rag.initialize()``) consults tool availability, so default-all
        workspaces never observe an empty health cache. Idempotent: subsequent
        calls are no-ops. Seeds only tools that have no live status yet, so a
        heartbeat that landed first is never clobbered. Seeded entries are
        provisional and are superseded by the first live heartbeat.
        """
        if self._seeded:
            return {}

        if tool_configs is None:
            from ragtime.indexer.repository import repository

            try:
                tool_configs = await repository.list_tool_configs(enabled_only=True)
            except Exception:
                logger.warning("Tool health cold-start seed skipped: failed to load tool configs", exc_info=True)
                return {}

        now = datetime.now(timezone.utc)
        seeded: dict[str, ToolHeartbeatStatus] = {}
        async with self._lock:
            if self._seeded:
                return {}
            for tool in tool_configs:
                tool_id = str(_tool_attr(tool, "id", "") or "")
                if not tool_id or tool_id in self._statuses:
                    continue
                status = self._coerce_persisted_status(tool, now=now)
                if status is None:
                    continue
                self._statuses[tool_id] = status
                seeded[tool_id] = status
            self._seeded = True

        if seeded:
            logger.info(
                "Cold-start seeded %d tool heartbeat status(es) from persisted results",
                len(seeded),
            )
        return seeded

    def _get_remote_probe_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._remote_probe_semaphore is None or self._remote_probe_semaphore_loop is not loop:
            self._remote_probe_semaphore = asyncio.Semaphore(TOOL_HEALTH_MAX_CONCURRENT_REMOTE_PROBES)
            self._remote_probe_semaphore_loop = loop
        return self._remote_probe_semaphore

    def _enqueue_on_change(self, result: ToolHealthCheckResult, on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None) -> None:
        if not result.changed_tool_ids or on_change is None:
            return
        self._pending_change_statuses.update(result.statuses)
        self._pending_changed_tool_ids.update(result.changed_tool_ids)
        if self._notify_task is None or self._notify_task.done():
            self._notify_task = asyncio.create_task(self._drain_on_change(on_change))

    async def _drain_on_change(self, on_change: Callable[[ToolHealthCheckResult], Awaitable[None]]) -> None:
        while self._pending_changed_tool_ids:
            await asyncio.sleep(0)
            if not self._pending_changed_tool_ids:
                break
            statuses = dict(self._pending_change_statuses)
            changed_ids = set(self._pending_changed_tool_ids)
            self._pending_change_statuses.clear()
            self._pending_changed_tool_ids.clear()
            try:
                await on_change(ToolHealthCheckResult(statuses, changed_ids))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Tool health change callback failed", exc_info=True)

    async def _probe_single_tool(self, tool: Any, *, use_remote_semaphore: bool) -> ToolHeartbeatStatus | None:
        tool_id = str(_tool_attr(tool, "id", "") or "")
        if not tool_id:
            return None
        connection_config = _tool_attr(tool, "connection_config", {}) or {}
        tool_type = _tool_attr(tool, "tool_type", "")
        heartbeat_timeout = get_heartbeat_timeout_seconds(connection_config, tool_type)
        try:
            from ragtime.indexer.routes import _heartbeat_check
        except Exception as exc:
            logger.warning("Heartbeat helper unavailable: %s", exc)
            return ToolHeartbeatStatus(tool_id, False, error="Heartbeat checker unavailable", checked_at=datetime.now(timezone.utc))

        semaphore = self._get_remote_probe_semaphore() if use_remote_semaphore else None
        if semaphore is not None:
            await semaphore.acquire()
        start_time = time.monotonic()
        checked_at = datetime.now(timezone.utc)
        probe_task: asyncio.Task[Any] | None = None
        try:
            if semaphore is not None:
                try:
                    probe_task = asyncio.create_task(_heartbeat_check(tool_type, connection_config))
                except BaseException:
                    semaphore.release()
                    raise
                self._active_probe_tasks.add(probe_task)

                def release_remote_probe(done_task: asyncio.Task[Any]) -> None:
                    if not done_task.cancelled():
                        with contextlib.suppress(Exception):
                            done_task.exception()
                    self._active_probe_tasks.discard(done_task)
                    semaphore.release()

                probe_task.add_done_callback(release_remote_probe)
                result = await asyncio.wait_for(asyncio.shield(probe_task), timeout=heartbeat_timeout)
            else:
                result = await asyncio.wait_for(_heartbeat_check(tool_type, connection_config), timeout=heartbeat_timeout)
            latency_ms = (time.monotonic() - start_time) * 1000
            return ToolHeartbeatStatus(
                tool_id=tool_id,
                alive=bool(result.success),
                latency_ms=round(latency_ms, 1) if result.success else None,
                error=result.message if not result.success else None,
                checked_at=checked_at,
            )
        except asyncio.TimeoutError:
            if probe_task is not None:
                probe_task.cancel()
            return ToolHeartbeatStatus(tool_id, False, error=f"Heartbeat timeout ({int(heartbeat_timeout)}s)", checked_at=checked_at)
        except asyncio.CancelledError:
            if probe_task is not None:
                probe_task.cancel()
            raise
        except Exception as exc:
            logger.debug("Heartbeat check failed for tool %s", tool_id, exc_info=True)
            return ToolHeartbeatStatus(tool_id, False, error=str(exc) or exc.__class__.__name__, checked_at=checked_at)

    async def _probe_and_store_single_tool(
        self,
        tool: Any,
        *,
        use_remote_semaphore: bool,
        on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None,
    ) -> ToolHealthCheckResult:
        status = await self._probe_single_tool(tool, use_remote_semaphore=use_remote_semaphore)
        if status is None:
            return ToolHealthCheckResult({}, set())
        result = await self._store_statuses({status.tool_id: status})
        self._enqueue_on_change(result, on_change)
        return result

    async def check_once(self, tool_configs: list[Any] | None = None) -> ToolHealthCheckResult:
        """Refresh heartbeat status for enabled tools and persist the latest result."""
        return await self._check_once_internal(tool_configs)

    async def _check_once_internal(
        self,
        tool_configs: list[Any] | None = None,
        *,
        on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None = None,
    ) -> ToolHealthCheckResult:
        if tool_configs is None:
            from ragtime.indexer.repository import repository

            tool_configs = await repository.list_tool_configs(enabled_only=True)

        if not tool_configs:
            return ToolHealthCheckResult(statuses={}, changed_tool_ids=set())

        fast_tools: list[Any] = []
        remote_tools: list[Any] = []
        for tool in tool_configs:
            is_remote = _is_remote_ssh_heartbeat(_tool_attr(tool, "connection_config", {}) or {}, _tool_attr(tool, "tool_type", ""))
            (remote_tools if is_remote else fast_tools).append(tool)

        async def run_tool_group(group_tools: list[Any], *, use_remote_semaphore: bool) -> ToolHealthCheckResult:
            results = await asyncio.gather(
                *(self._probe_and_store_single_tool(tool, use_remote_semaphore=use_remote_semaphore, on_change=on_change) for tool in group_tools),
                return_exceptions=True,
            )
            statuses: dict[str, ToolHeartbeatStatus] = {}
            changed_tool_ids: set[str] = set()
            for result in results:
                if isinstance(result, ToolHealthCheckResult):
                    statuses.update(result.statuses)
                    changed_tool_ids.update(result.changed_tool_ids)
                elif isinstance(result, BaseException):
                    logger.debug("Tool heartbeat task failed: %s", result)
            return ToolHealthCheckResult(statuses, changed_tool_ids)

        fast_result, remote_result = await asyncio.gather(
            run_tool_group(fast_tools, use_remote_semaphore=False),
            run_tool_group(remote_tools, use_remote_semaphore=True),
        )
        return ToolHealthCheckResult(
            {**fast_result.statuses, **remote_result.statuses},
            fast_result.changed_tool_ids | remote_result.changed_tool_ids,
        )

    async def _store_statuses(
        self,
        statuses: dict[str, ToolHeartbeatStatus],
        *,
        require_consecutive_failures: bool = True,
    ) -> ToolHealthCheckResult:
        changed_tool_ids: set[str] = set()
        now = datetime.now(timezone.utc)
        subscribers: list[asyncio.Queue[ToolHealthCheckResult]] = []
        stored_statuses: dict[str, ToolHeartbeatStatus] = {}
        async with self._lock:
            for tool_id, status in statuses.items():
                previous = self._statuses.get(tool_id)
                if previous and previous.checked_at and status.checked_at:
                    previous_checked_at = previous.checked_at
                    status_checked_at = status.checked_at
                    if previous_checked_at.tzinfo is None:
                        previous_checked_at = previous_checked_at.replace(tzinfo=timezone.utc)
                    if status_checked_at.tzinfo is None:
                        status_checked_at = status_checked_at.replace(tzinfo=timezone.utc)
                    if status_checked_at < previous_checked_at:
                        continue
                # Observed health reflects what consumers see (includes a fresh
                # provisional seed) and drives change notifications.
                previous_observed_healthy = bool(previous and previous.alive and self.is_status_fresh(previous, now=now))
                if status.alive:
                    self._failure_counts.pop(tool_id, None)
                elif previous is not None and previous_observed_healthy and not previous.provisional and require_consecutive_failures:
                    # Hysteresis only smooths flaps between CONFIRMED live states.
                    # A provisional seed is a guess, so the first live failure
                    # must replace it immediately rather than earn extra grace.
                    failure_count = self._failure_counts.get(tool_id, 0) + 1
                    self._failure_counts[tool_id] = failure_count
                    if failure_count < self.failures_before_offline:
                        logger.info(
                            "Ignoring transient heartbeat failure %d/%d for tool %s: %s",
                            failure_count,
                            self.failures_before_offline,
                            tool_id,
                            status.error or "Heartbeat failed",
                        )
                        continue
                current_healthy = bool(status.alive and self.is_status_fresh(status, now=now))
                if previous is None or previous_observed_healthy != current_healthy:
                    changed_tool_ids.add(tool_id)
                self._statuses[tool_id] = status
                stored_statuses[tool_id] = status
            if changed_tool_ids:
                subscribers = list(self._subscribers)

        if stored_statuses:
            await self._persist_statuses(stored_statuses)
        result = ToolHealthCheckResult(statuses=stored_statuses, changed_tool_ids=changed_tool_ids)
        if changed_tool_ids:
            for queue in subscribers:
                if queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(result)
        return result

    async def record_tool_test_result(
        self,
        tool_id: str,
        *,
        success: bool,
        message: str | None = None,
        latency_ms: float | None = None,
        checked_at: datetime | None = None,
    ) -> ToolHealthCheckResult:
        """Record an explicit saved-tool test result in the shared health cache."""
        if not tool_id:
            return ToolHealthCheckResult(statuses={}, changed_tool_ids=set())

        status = ToolHeartbeatStatus(
            tool_id=tool_id,
            alive=success,
            latency_ms=latency_ms if success else None,
            error=None if success else message,
            checked_at=checked_at or datetime.now(timezone.utc),
        )
        return await self._store_statuses({tool_id: status}, require_consecutive_failures=False)

    async def _persist_statuses(self, statuses: dict[str, ToolHeartbeatStatus]) -> None:
        if not statuses:
            return

        from ragtime.indexer.repository import repository

        await asyncio.gather(
            *(
                repository.update_tool_test_result(
                    tool_id,
                    success=status.alive,
                    error=status.error if not status.alive else None,
                )
                for tool_id, status in statuses.items()
            ),
            return_exceptions=True,
        )

    def start(
        self,
        *,
        on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None = None,
    ) -> None:
        if self._task and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._run(on_change=on_change))

    async def stop(self) -> None:
        if self._stop_event:
            self._stop_event.set()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        if self._notify_task:
            self._notify_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._notify_task
        draining_probes = list(self._active_probe_tasks)
        for probe_task in draining_probes:
            if not probe_task.done() and not probe_task.cancelling():
                probe_task.cancel()
        if draining_probes:
            await asyncio.gather(*draining_probes, return_exceptions=True)
        self._pending_change_statuses.clear()
        self._pending_changed_tool_ids.clear()
        self._task = None
        self._notify_task = None
        self._stop_event = None

    async def _run(
        self,
        *,
        on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None,
    ) -> None:
        await asyncio.gather(
            self._run_fast_loop(on_change=on_change),
            self._run_remote_loop(on_change=on_change),
        )

    async def _run_fast_loop(
        self,
        *,
        on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None,
    ) -> None:
        from ragtime.indexer.repository import repository

        stop_event = self._stop_event
        while stop_event is not None and not stop_event.is_set():
            try:
                tool_configs = await repository.list_tool_configs(enabled_only=True)
                group_tools = [
                    tool
                    for tool in tool_configs
                    if not _is_remote_ssh_heartbeat(_tool_attr(tool, "connection_config", {}) or {}, _tool_attr(tool, "tool_type", ""))
                ]
                if group_tools:
                    await self._check_once_internal(group_tools, on_change=on_change)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Background tool heartbeat check failed", exc_info=True)

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_seconds)
            except asyncio.TimeoutError:
                pass

    async def _run_remote_loop(self, *, on_change: Callable[[ToolHealthCheckResult], Awaitable[None]] | None) -> None:
        from ragtime.indexer.repository import repository

        stop_event = self._stop_event
        next_due: dict[str, float] = {}
        in_flight: dict[str, asyncio.Task[None]] = {}
        remote_tools_by_id: dict[str, Any] = {}
        last_refresh: float | None = None

        async def run_remote_tool(tool_id: str, tool: Any) -> None:
            try:
                await self._probe_and_store_single_tool(tool, use_remote_semaphore=True, on_change=on_change)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Background remote heartbeat failed for %s", tool_id, exc_info=True)
            finally:
                if tool_id in remote_tools_by_id:
                    next_due[tool_id] = time.monotonic() + self.interval_seconds

        try:
            while stop_event is not None and not stop_event.is_set():
                now = time.monotonic()
                if last_refresh is None or now - last_refresh >= self.interval_seconds:
                    try:
                        tool_configs = await repository.list_tool_configs(enabled_only=True)
                        remote_tools_by_id = {
                            str(_tool_attr(tool, "id", "")): tool
                            for tool in tool_configs
                            if _tool_attr(tool, "id", None)
                            and _is_remote_ssh_heartbeat(_tool_attr(tool, "connection_config", {}) or {}, _tool_attr(tool, "tool_type", ""))
                        }
                        next_due = {tid: next_due.get(tid, now) for tid in remote_tools_by_id}
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning("Background remote tool refresh failed", exc_info=True)
                    last_refresh = time.monotonic()
                in_flight = {tid: task for tid, task in in_flight.items() if not task.done()}
                now = time.monotonic()
                due_tools = [tid for tid in remote_tools_by_id if tid not in in_flight and next_due[tid] <= now]
                priority_boost = self.interval_seconds * 1.5
                due_tools.sort(key=lambda tid: (next_due[tid] - (priority_boost if self.is_tool_healthy(tid) else 0.0), next_due[tid]))
                while due_tools and len(in_flight) < TOOL_HEALTH_MAX_CONCURRENT_REMOTE_PROBES:
                    tid = due_tools.pop(0)
                    in_flight[tid] = asyncio.create_task(run_remote_tool(tid, remote_tools_by_id[tid]))
                wakeup = last_refresh + self.interval_seconds
                future_due = [next_due[tid] for tid in remote_tools_by_id if tid not in in_flight]
                if future_due and len(in_flight) < TOOL_HEALTH_MAX_CONCURRENT_REMOTE_PROBES:
                    wakeup = min(wakeup, min(future_due))
                timeout = max(0.01, min(self.interval_seconds, wakeup - time.monotonic()))
                if in_flight:
                    stop_wait = asyncio.create_task(stop_event.wait())
                    try:
                        await asyncio.wait([stop_wait, *in_flight.values()], timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        stop_wait.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await stop_wait
                else:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop_event.wait(), timeout=timeout)
        finally:
            for task in in_flight.values():
                task.cancel()
            await asyncio.gather(*in_flight.values(), return_exceptions=True)


tool_health_monitor = ToolHealthMonitor()
