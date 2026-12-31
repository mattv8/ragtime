"""Packaged desktop entry point. Only the native parent supplies launch settings."""

import asyncio
import json
import os
import socket
import stat
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, redirect_stdout, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from ragtime.core.profiles import LaunchContext, read_launch_context, select_desktop_profile, set_desktop_database_url

_ACTIVATION_TIMEOUT = 180


class ActivationFence:
    """Order parent loss and the single atomic generation-pointer publication."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._deadline = 0.0

    def arm(self, seconds: int) -> None:
        with self._lock:
            if self._closed or self._deadline:
                raise TimeoutError("Desktop readiness window is closed")
            self._deadline = time.monotonic() + seconds

    def _open(self) -> bool:
        return not self._closed and time.monotonic() < self._deadline

    def allowed(self) -> bool:
        with self._lock:
            return self._open()

    def close(self) -> None:
        with self._lock:
            self._closed = True

    @contextmanager
    def commit(self) -> Iterator[None]:
        with self._lock:
            if not self._open():
                raise TimeoutError("Desktop readiness window is closed")
            self._closed = True
            yield


def _emit(event: str, **data: str | int) -> None:
    print(json.dumps({"event": event, **data}, separators=(",", ":")), file=sys.__stdout__, flush=True)


def _watch_parent(stream: BinaryIO, stop: Callable[[], None]) -> None:
    try:
        while line := stream.readline(1025):
            if len(line) > 1024 or json.loads(line) == {"operation": "shutdown"}:
                break
    except (OSError, ValueError):
        pass
    stop()


def _bind_loopback() -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        return listener
    except OSError:
        listener.close()
        raise


@dataclass
class _Startup:
    phase: str = "storage"
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    failure: Exception | None = None
    web_timeout: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _stopping: bool = False
    arm_exit: Callable[[bool], None] | None = None
    _database_live: bool = False
    report_to: Path | None = None

    def parent_stopped(self) -> None:
        with self._lock:
            self._stopping = True

    def failed(self, error: Exception) -> None:
        with self._lock:
            if not self._stopping and self.failure is None and not self.stop.is_set():
                self.failure = error

    def database_started(self) -> None:
        self._database_live = True

    def database_stopped(self) -> None:
        self._database_live = False
        self.begin_exit()
        self.report_failure()

    def report_failure(self) -> None:
        if self.failure is None or self.report_to is None:
            return
        from ragtime.desktop_generations import MissingJournalError

        profile, self.report_to = self.report_to, None
        with suppress(Exception):
            _emit("error", code="current_copy_unknown" if isinstance(self.failure, MissingJournalError) else self.phase)
        with suppress(Exception):
            _record_failure(profile, self.phase, self.failure)

    def begin_exit(self) -> None:
        with self._lock:
            if not self._database_live and self.arm_exit is not None:
                self.arm_exit(self._stopping or self.stop.is_set())
                self.arm_exit = None

    def progress(self, phase: str) -> None:
        _emit("progress", step=phase)
        self.phase = phase


async def _run(context: LaunchContext, control: BinaryIO, startup: _Startup | None = None) -> None:
    from ragtime.desktop_storage import ParentStopped  # inline-import: keep

    with suppress(ParentStopped):
        await _serve(context, control, startup or _Startup())


async def _serve(context: LaunchContext, control: BinaryIO, startup: _Startup) -> None:
    # No settings or shared application imports until the generation is selected.
    import uvicorn  # inline-import: keep

    from ragtime.desktop_storage import REQUEST_DRAIN, WEB_TEARDOWN, open_desktop_session  # inline-import: keep

    stop = startup.stop
    fence = ActivationFence()
    loop = asyncio.get_running_loop()

    def parent_stopped() -> None:
        startup.parent_stopped()
        fence.close()
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(stop.set)

    threading.Thread(target=_watch_parent, args=(control, parent_stopped), daemon=True).start()
    startup.progress("storage")
    original = context.profile_root
    async with open_desktop_session(
        original,
        context.payload_root,
        context.database_secret,
        encryption_key=context.encryption_key,
        stop=stop,
        on_failure=startup.failed,
        on_started=startup.database_started,
        on_stopped=startup.database_stopped,
    ) as session:
        if stop.is_set():
            return
        if session.mode == "upgrade":
            session.activation_guard = fence.commit
        context = replace(context, profile_root=session.profile_root)
        select_desktop_profile(context)
        set_desktop_database_url(session.url)
        startup.progress("service")
        from ragtime.application import create_desktop_app  # inline-import: keep

        with _bind_loopback() as listener:
            port = listener.getsockname()[1]
            app = create_desktop_app(context, port, storage_session=session, original_root=original, activation_fence=fence)
            # Uvicorn consumes the lifespan exception and calls sys.exit(3).
            # Keep the cause before Starlette turns it into a protocol message.
            lifespan = app.router.lifespan_context
            failure: Exception | None = None
            lifespan_task: asyncio.Task[Any] | None = None

            @asynccontextmanager
            async def capture_lifespan(application: Any) -> AsyncIterator[Any]:
                nonlocal failure, lifespan_task
                lifespan_task = asyncio.current_task()
                try:
                    async with lifespan(application) as state:
                        yield state
                except Exception as exc:
                    failure = exc
                    startup.failed(exc)
                    raise

            app.router.lifespan_context = capture_lifespan
            config = uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                ssl_certfile=str(context.tls_cert),
                ssl_keyfile=str(context.tls_key),
                proxy_headers=False,
                ws="none",
                access_log=False,
                lifespan="on",
                timeout_graceful_shutdown=REQUEST_DRAIN,
            )
            server = uvicorn.Server(config)

            async def serve() -> None:
                try:
                    await server.serve(sockets=[listener])
                except SystemExit as exc:
                    error = failure or RuntimeError("Desktop service failed readiness")
                    startup.failed(error)
                    raise error from exc
                except Exception as exc:
                    startup.failed(exc)
                    raise
                if failure is not None:
                    raise failure

            serving = asyncio.create_task(serve())
            try:
                while not server.started and not serving.done() and not stop.is_set():
                    await asyncio.sleep(0.02)
                if server.started and not stop.is_set():
                    if app.state.pending_activation:
                        fence.arm(_ACTIVATION_TIMEOUT)
                    _emit("ready", port=port)
                    parent = asyncio.create_task(stop.wait())
                    try:
                        if app.state.pending_activation:
                            async with asyncio.timeout(_ACTIVATION_TIMEOUT):
                                while app.state.pending_activation and not stop.is_set() and not serving.done():
                                    await asyncio.sleep(0.1)
                        await asyncio.wait((serving, parent), return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        parent.cancel()
                elif serving.done() and not server.started:
                    await serving
                    raise RuntimeError("Desktop service failed readiness")
            except Exception as error:
                startup.failed(error)
                raise
            finally:
                fence.close()
                app.state.quiescing = True
                server.should_exit = True
                done, _ = await asyncio.wait((serving,), timeout=REQUEST_DRAIN + WEB_TEARDOWN)
                if not done:
                    startup.web_timeout = True
                    serving.cancel()
                    if lifespan_task is not None:
                        lifespan_task.cancel()
                    raise TimeoutError("Desktop web shutdown timed out")
                await serving


def _record_failure(profile: Path, phase: str, error: Exception) -> None:
    from ragtime.desktop_generations import MissingJournalError, MountedDataError, _directory, _inspect, _publish  # inline-import: keep
    from ragtime.desktop_migrations import DesktopMigrationError  # inline-import: keep

    if isinstance(error, MountedDataError):
        return
    _directory(profile.parent)
    logs = profile.parent / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    _directory(logs)
    path = logs / "last-service-failure.json"
    existing = _inspect(path)
    if existing and (not stat.S_ISREG(existing.st_mode) or existing.st_nlink != 1):
        return
    detail = str(error) if phase == "storage" and type(error) in (DesktopMigrationError, MissingJournalError) else type(error).__name__
    _publish(path, {"time": datetime.now(timezone.utc).isoformat(), "phase": phase, "error": detail}, max_bytes=1024)


def _arm_exit_timer(stopping: bool) -> None:
    from ragtime.desktop_storage import _EXIT_MARGIN, _FAILURE_MARGIN  # inline-import: keep

    # Keep the deadline alive through Runner.close and the interpreter's
    # non-daemon thread joins. A healthy process exits before it fires.
    timer = threading.Timer(_EXIT_MARGIN if stopping else _FAILURE_MARGIN, os._exit, args=(1,))
    timer.daemon = True
    timer.start()


def main() -> int:
    if sys.argv[1:] == ["--check-rollback"]:
        from ragtime.desktop_generations import can_reinstall_previous

        version = os.environ.get("RAGTIME_DESKTOP_VERSION", "")
        if not version or not can_reinstall_previous(Path.cwd(), version):
            return 1
        record = json.loads(Path("upgrade.json").read_bytes())
        return 0 if record["old_version"] == os.environ.get("RAGTIME_ROLLBACK_VERSION") else 1
    if sys.stdin.isatty():
        _emit("error", code="launch_context")
        return 1
    try:
        # The parent may keep its write handle open after a startup error.
        # Never leave a daemon holding the interpreter's buffered stdin lock.
        control = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
        # The parent watcher always has a read pending, and Windows then blocks any other use of that pipe.
        # Native libraries such as numpy check stdin while loading, so they must find an empty one instead.
        with open(os.devnull, "rb") as empty:
            os.dup2(empty.fileno(), sys.stdin.fileno())
        context = read_launch_context(control)
    except (OSError, ValueError, RuntimeError):
        _emit("error", code="launch_context")
        return 1
    if os.name == "posix":
        os.umask(0o077)
    startup = _Startup(report_to=context.profile_root)
    startup.arm_exit = _arm_exit_timer
    runner = asyncio.Runner()
    try:
        # Dependencies may write progress to stdout even when logging is off.
        # Reserve the inherited protocol stream for explicit status frames.
        with redirect_stdout(sys.stderr):
            runner.run(_run(context, control, startup))
    except Exception as exc:
        startup.failed(exc)
        startup.begin_exit()
        if startup.failure is None:
            return 1
        startup.report_failure()
        print(f"Desktop startup failed ({type(startup.failure).__name__}).", file=sys.stderr)
        return 1
    finally:
        startup.begin_exit()
        if startup.web_timeout:
            # Storage has already closed. Runner.close() would gather the
            # unresponsive lifespan task indefinitely, even after cancellation.
            runner.get_loop().close()
            asyncio.set_event_loop(None)
        else:
            runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
