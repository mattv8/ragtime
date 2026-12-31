"""Drive the packaged service using a disposable profile, without developer Python paths."""

import asyncio
import json
import os
import re
import secrets
import ssl
import tempfile
import time
import unittest
from contextlib import suppress
from pathlib import Path, PurePath, PureWindowsPath

import httpx

from ragtime.desktop_storage import _certificate

SERVICE_STOP_TIMEOUT = 65
STARTUP_TIMEOUT = 120
STACK_INTERVAL = 10
STACK_OUTPUT_LIMIT = 24000
STACK_DUMPS = 12
STACK_FRAMES = 14
STACK_FRAME = re.compile(
    r'  File "([^"\r\n]+)", line ([0-9]{1,8}) in ([A-Za-z_][A-Za-z0-9_]{0,79}|<module>|<lambda>|<listcomp>|<genexpr>|<dictcomp>|<setcomp>)'
)
# Every thread ends with these frames, so they only hide the useful ones.
STACK_THREAD_START = re.compile(r"lib/(?:python3\.\d+/)?threading\.py:\d+ in (?:run|_bootstrap|_bootstrap_inner)", re.IGNORECASE)
# Records what every thread and asyncio task is doing. Snapshots stop while a native call holds the interpreter.
# Do not use faulthandler.dump_traceback_later here: it reads frames without the GIL and can hang the service.
BOOTSTRAP = """
import asyncio, contextlib, gc, inspect, runpy, sys, threading, time

path, interval = sys.argv[1], int(sys.argv[2])
sys.argv = ["ragtime.desktop"]


def entry(frame):
    return f'  File "{frame.f_code.co_filename}", line {frame.f_lineno} in {frame.f_code.co_name}'


def awaited(waiting):
    frames = []
    while waiting is not None:
        frame = getattr(waiting, "cr_frame", None) or getattr(waiting, "gi_frame", None) or getattr(waiting, "ag_frame", None)
        following = getattr(waiting, "cr_await", None) or getattr(waiting, "gi_yieldfrom", None) or getattr(waiting, "ag_await", None)
        if frame is not None:
            frames.append(entry(frame))
        else:
            # An async context manager hides its generator behind the object that resumes it.
            following = next(filter(inspect.isasyncgen, gc.get_referents(waiting)), None)
        waiting = following
    return reversed(frames)


def record():
    lines = ["Snapshot:"]
    for task in list(asyncio.tasks._scheduled_tasks):
        if not task.done():
            lines += ["Task:", *awaited(task.get_coro())]
    frames = sys._current_frames()
    del frames[threading.get_ident()]
    for thread, frame in sorted(frames.items(), key=lambda item: item[0] != threading.main_thread().ident):
        lines.append("Thread:")
        while frame is not None:
            lines.append(entry(frame))
            frame = frame.f_back
    with open(path, "a", encoding="utf-8") as snapshots:
        print(*lines, sep="\\n", file=snapshots)


def watch():
    while True:
        time.sleep(interval)
        # The service keeps running, so the task set can change while it is read.
        with contextlib.suppress(Exception):
            record()


with contextlib.suppress(Exception):
    threading.Thread(target=watch, daemon=True).start()
runpy.run_module("ragtime.desktop", run_name="__main__", alter_sys=True)
"""


def _stack_frame(line: str, root: PurePath) -> str | None:
    match = STACK_FRAME.fullmatch(line)
    if not match:
        return None
    path, number, function = match.groups()
    if path.startswith("<frozen "):
        return None  # Import machinery would crowd out the modules being imported.
    # Only packaged file names are known to be safe to print.
    file = type(root)(path)
    if ".." in file.parts or not file.is_relative_to(root):
        return f"(other):{number} in {function}"
    return f"{file.relative_to(root).as_posix()}:{number} in {function}"


def _stack_summary(path: Path, root: PurePath) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "snapshots unavailable"
    dumps: list[list[list[str]]] = []
    for line in lines:
        if line == "Snapshot:":
            dumps.append([])
        elif dumps and line in ("Task:", "Thread:"):
            dumps[-1].append([line])
        elif dumps and dumps[-1]:
            frame = _stack_frame(line, root)
            if frame:
                dumps[-1][-1].append(frame)
    if not dumps:
        return "no snapshots"
    output: list[str] = []
    previous: set[tuple[str, ...]] = set()
    shown_dumps = dumps[:STACK_DUMPS]
    budget = STACK_OUTPUT_LIMIT // len(shown_dumps) - 100
    for index, stacks in enumerate(shown_dumps, 1):
        current = [tuple(frame for frame in frames if not STACK_THREAD_START.fullmatch(frame)) for frames in stacks]
        section: list[str] = []
        for title, *frames in current:
            if (title, *frames) in previous:
                section.append(f"  {title} unchanged, {frames[0] if frames else 'no frames'}")
                continue
            section.append(f"  {title}")
            section.extend(f"    {frame}" for frame in frames[:STACK_FRAMES])
            if len(frames) > STACK_FRAMES:
                section.append(f"    {len(frames) - STACK_FRAMES} frames omitted")
        kept, size = 0, 0
        while kept < len(section) and size + len(section[kept]) + 1 <= budget:
            size += len(section[kept]) + 1
            kept += 1
        output += [f"snapshot {index}:", *section[:kept]]
        if kept < len(section):
            output.append(f"  {len(section) - kept} lines omitted")
        previous = set(current)
    if len(dumps) > len(shown_dumps):
        output.append(f"{len(dumps) - len(shown_dumps)} snapshots omitted")
    return "\n".join(output)


def _safe_token(value: object, pattern: str = r"[a-z_]{1,40}") -> str:
    return value if isinstance(value, str) and re.fullmatch(pattern, value) else "unknown"


def _safe_recorded_error(value: object) -> str:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9 .,:'_-]{1,120}", value)
        or "/" in value
        or "\\" in value
        or re.search(r"\b[A-Za-z]:", value)
        or re.search(r"[A-Za-z0-9_-]{32,}", value)
    ):
        return "redacted"
    return value


def _startup_diagnostic(raw: bytes, base: Path) -> str:
    if not raw:
        detail = "frame=eof"
    else:
        try:
            parsed = json.loads(raw)
        except ValueError:
            detail = "frame=non-json"
        else:
            if not isinstance(parsed, dict):
                detail = "frame=non-object"
            else:
                event = _safe_token(parsed.get("event"))
                extra = parsed.get("code") if "code" in parsed else parsed.get("step")
                detail = f"frame={event}:{_safe_token(extra)}" if extra is not None else f"frame={event}"
    record_path = base / "logs" / "last-service-failure.json"
    if record_path.is_file() and not record_path.is_symlink() and record_path.stat().st_size <= 4096:
        try:
            record = json.loads(record_path.read_bytes())
        except (OSError, ValueError):
            return detail
        if isinstance(record, dict):
            phase = _safe_token(record.get("phase"), r"[a-z_]{1,32}")
            error = _safe_recorded_error(record.get("error"))
            detail += f", recorded={phase}:{error}"
    return detail


async def _await_failure_diagnostic(process: asyncio.subprocess.Process, raw: bytes, base: Path) -> str:
    with suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=5)
    return _startup_diagnostic(raw, base)


class DesktopCertificateTests(unittest.TestCase):
    def test_stack_summary_only_names_packaged_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stacks"
            for root, separator in ((Path("/Users/alice/app/python"), "/"), (PureWindowsPath(r"D:\rtci\alice\python"), "\\")):
                packaged = [
                    f"{root}{separator}{separator.join(parts)}"
                    for parts in (("Lib", "asyncio", "events.py"), ("Lib", "site-packages", "ragtime", "desktop.py"))
                ]
                private = [
                    r"C:\Users\alice\lib\customerA\worker.py",
                    r"C:\Users\alice\workspace\alice.py",
                    "/Users/alice/lib/site-packages/customerA/worker.py",
                    f"{root}{separator}..{separator}alice.py",
                    f"{root}-alice{separator}worker.py",
                ]
                frames = [f'  File "{file}", line {number} in work' for number, file in enumerate([*packaged, *private], 1)]
                path.write_text(
                    "\n".join(["Snapshot:", "Thread:", *frames, '  File "<frozen importlib._bootstrap>", line 99 in _find_and_load', "injected secret token"]),
                    encoding="utf-8",
                )
                with self.subTest(root=str(root)):
                    self.assertEqual(
                        _stack_summary(path, root).splitlines()[2:],
                        [
                            "    Lib/asyncio/events.py:1 in work",
                            "    Lib/site-packages/ragtime/desktop.py:2 in work",
                            *(f"    (other):{n} in work" for n in range(3, 8)),
                        ],
                    )

    def test_stack_summary_bounds_output_and_handles_missing_or_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stacks"
            self.assertEqual(_stack_summary(path, Path("/x")), "snapshots unavailable")
            path.write_text("", encoding="utf-8")
            self.assertEqual(_stack_summary(path, Path("/x")), "no snapshots")
            dump = "Snapshot:\nThread:\n" + '  File "/x/module.py", line 1 in run\n' * 20
            path.write_text(dump * 500, encoding="utf-8")
            summary = _stack_summary(path, Path("/x"))
            self.assertLessEqual(len(summary), STACK_OUTPUT_LIMIT)
            self.assertIn(f"{500 - STACK_DUMPS} snapshots omitted", summary)
            path.write_text(dump, encoding="utf-8")
            self.assertIn(f"{20 - STACK_FRAMES} frames omitted", _stack_summary(path, Path("/x")))
            # A busy process must be shortened from the end, never dropped.
            worker = "Thread:\n" + "".join(f'  File "/x/worker{n}.py", line {n} in work\n' for n in range(12))
            main = 'Thread:\n  File "/x/main.py", line 7 in serve\n'
            path.write_text("".join("Snapshot:\n" + main + worker.replace("worker", f"dump{n}worker") * 200 for n in range(8)), encoding="utf-8")
            summary = _stack_summary(path, Path("/x"))
            self.assertLessEqual(len(summary), STACK_OUTPUT_LIMIT)
            self.assertEqual(summary.count("main.py:7 in serve"), 8)
            self.assertEqual(summary.count("lines omitted"), 8)

    def test_fresh_storage_certificate_and_key_load_in_tls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            certificate = _certificate(root)
            server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server.load_cert_chain(certificate, root / "server.key")
            client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            client.load_verify_locations(cafile=root / "root.crt")
            self.assertEqual(client.cert_store_stats()["x509_ca"], 1)

    def test_startup_diagnostic_reports_bounded_codes_without_leaking_paths_or_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            logs = base / "logs"
            logs.mkdir()
            record = logs / "last-service-failure.json"
            record.write_text(json.dumps({"phase": "storage", "error": "Could not initialize desktop storage"}), encoding="utf-8")
            self.assertEqual(
                _startup_diagnostic(b'{"event":"error","code":"storage"}\n', base),
                "frame=error:storage, recorded=storage:Could not initialize desktop storage",
            )
            secret = secrets.token_urlsafe(32)
            for sensitive in (r"D:\rtci\secret", "/Users/alice/key", f"token {secret}"):
                with self.subTest(sensitive=sensitive):
                    record.write_text(json.dumps({"phase": "storage", "error": sensitive}), encoding="utf-8")
                    summary = _startup_diagnostic(b'{"event":"error","code":"D:/secret"}\n', base)
                    self.assertEqual(summary, "frame=error:unknown, recorded=storage:redacted")
                    self.assertNotIn(sensitive, summary)
                    self.assertNotIn("secret", summary)
                    self.assertNotIn(secret, summary)
            record.unlink()
            self.assertEqual(_startup_diagnostic(b"", base), "frame=eof")
            self.assertEqual(_startup_diagnostic(b"traceback D:\\secret\n", base), "frame=non-json")


@unittest.skipUnless(os.environ.get("RAGTIME_DESKTOP_TEST_PAYLOAD"), "requires a native desktop payload")
class PackagedServiceTests(unittest.IsolatedAsyncioTestCase):
    async def check_folder_search(self, client: httpx.AsyncClient) -> None:
        cases = (
            ("RT-7193", "A stainless fastener secures the outdoor enclosure against salt corrosion.", "Which screw survives sea spray?"),
            ("RT-4821", "An acoustic foam liner dampens noise from the air compressor.", "How can we make the pump sound quieter?"),
            ("RT-6098", "The yellow blanket smothers small grease fires beside the cooker.", "What puts out a burning pan?"),
            ("RT-2086", "A sterile dressing covers a minor laceration until first aid arrives.", "What protects a fresh cut?"),
            ("RT-8447", "The solar charger replenishes portable batteries in direct sunlight.", "Recharge a phone outdoors without mains power."),
            ("RT-3901", "The bilingual glossary translates machining terms from English to Spanish.", "Where do I find shop vocabulary in another language?"),
            ("RT-1642", "A mechanical float prevents the reservoir from overflowing.", "Stop water spilling over the top of the tank."),
            ("RT-9294", "An insulated pouch keeps lunch chilled during the afternoon shift.", "How can food stay cold until break time?"),
            ("RT-5136", "The emergency beacon flashes when a vehicle stalls on an unlit road.", "Warn motorists about a broken down car after dark."),
            ("RT-0572", "A magnetic wand collects tiny metal shavings from the lathe bed.", "Which tool picks up iron filings?"),
        )
        # A desktop profile is protected from indexing. Use a separate directory for the documents.
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="Synthetic Café "))).resolve()
        for code, description, _ in cases:
            (folder / f"{code}.md").write_text(f"# {code}\n\n{description}\n", encoding="utf-8")

        self.assertFalse((await client.get("/desktop/provider")).raise_for_status().json()["configured"])
        draft = (await client.post("/desktop/indexer/drafts", json={"path": str(folder)})).raise_for_status().json()["draft_id"]
        review = (await client.post(f"/desktop/indexer/drafts/{draft}/analyze", json={})).raise_for_status().json()["review_token"]
        grant = (await client.post(f"/desktop/indexer/drafts/{draft}/start", json={"review_token": review})).raise_for_status().json()["id"]
        while True:
            folders = (await client.get("/desktop/folders")).raise_for_status().json()
            status = next(row for row in folders if row["id"] == grant)
            if status["state"] != "scanning":
                break
            await asyncio.sleep(0.2)
        self.assertEqual(status["state"], "ready", status)
        self.assertEqual(status["processed"], 10, status)
        self.assertEqual(status["skipped"], 0, status)

        for group in ("code", "paraphrase"):
            hits = 0
            for code, _, phrase in cases:
                query = code if group == "code" else phrase
                # Keep cancellation from the overall deadline outside unittest's subtest handler.
                response = await client.post("/desktop/folders/search", json={"grant_id": grant, "query": query})
                with self.subTest(group=group, code=code):
                    rows = response.raise_for_status().json()
                    self.assertTrue(rows, "No search results")
                    self.assertTrue(all(row["grant_id"] == grant for row in rows))
                    self.assertEqual(rows[0]["path"], f"{code}.md")
                    hits += 1
            print(f"Folder search {group}: {hits}/10 first hits", flush=True)

    async def test_only_protocol_frames_reach_stdout_through_shutdown(self) -> None:
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve(strict=True)
        python = payload / ("python/python.exe" if os.name == "nt" else "python/bin/python3")
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="Ragtime test "))).resolve()
        profile = base / "stable"
        profile.mkdir(mode=0o700)
        certificate = await asyncio.to_thread(_certificate, profile)
        frame = {
            "version": 1,
            "profile_root": str(profile),
            "payload_root": str(payload),
            "launch_token": secrets.token_urlsafe(),
            "database_secret": secrets.token_urlsafe(),
            "encryption_key": secrets.token_urlsafe(),
            "tls_cert": str(certificate),
            "tls_key": str(certificate.with_suffix(".key")),
        }
        env = {"HOME": str(profile), "TMPDIR": str(profile), "TEMP": str(profile), "TMP": str(profile), "USERPROFILE": str(profile)}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        snapshots, python_root = base / "snapshots.txt", payload / "python"
        process = await asyncio.create_subprocess_exec(
            python,
            "-I",
            "-B",
            "-u",
            "-c",
            BOOTSTRAP,
            str(snapshots),
            str(STACK_INTERVAL),
            cwd=profile,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=4096,
        )
        assert process.stdin and process.stdout
        awaiting = "storage"
        timings: dict[str, float] = {}
        started = time.monotonic()
        timeout_failure: str | None = None
        try:
            process.stdin.write(json.dumps(frame).encode() + b"\n")
            await process.stdin.drain()
            try:
                async with asyncio.timeout(STARTUP_TIMEOUT):
                    for step in ("storage", "service"):
                        awaiting = step
                        raw = await process.stdout.readline()
                        try:
                            message = json.loads(raw) if raw else None
                        except ValueError:
                            message = None
                        if message != {"event": "progress", "step": step}:
                            detail = await _await_failure_diagnostic(process, raw, base)
                            self.fail(f"missing {step} frame ({detail}; timings={timings})")
                        timings[step] = time.monotonic() - started
                    awaiting = "ready"
                    raw = await process.stdout.readline()
                    try:
                        ready = json.loads(raw) if raw else None
                    except ValueError:
                        ready = None
                    if not isinstance(ready, dict) or ready.keys() != {"event", "port"} or ready["event"] != "ready":
                        detail = await _await_failure_diagnostic(process, raw, base)
                        self.fail(f"missing ready frame ({detail}; timings={timings})")
                    self.assertTrue(type(ready["port"]) is int and 0 < ready["port"] < 65536)
                    timings["ready"] = time.monotonic() - started
            except TimeoutError:
                elapsed = ", ".join(f"{name}={seconds:.3f}s" for name, seconds in timings.items()) or "none"
                timeout_failure = f"startup timed out awaiting {awaiting} frame; received: {elapsed}\nSnapshots every {STACK_INTERVAL}s:\n{_stack_summary(snapshots, python_root)}"
            if timeout_failure:
                self.fail(timeout_failure)

            assert isinstance(ready, dict)
            async with (
                asyncio.timeout(100),
                httpx.AsyncClient(
                    base_url=f"https://127.0.0.1:{ready['port']}",
                    headers={"Authorization": f"Bearer {frame['launch_token']}"},
                    verify=ssl.create_default_context(cafile=profile / "root.crt"),
                    trust_env=False,
                    timeout=30,
                ) as client,
            ):
                await self.check_folder_search(client)

            process.stdin.write(b'{"operation":"shutdown"}\n')
            await process.stdin.drain()
            # An early EOF also stops the service; prove the command works on its own.
            await asyncio.wait_for(process.wait(), timeout=SERVICE_STOP_TIMEOUT)
        finally:
            try:
                process.stdin.close()
                if process.returncode is None:
                    try:
                        await asyncio.wait_for(process.wait(), timeout=SERVICE_STOP_TIMEOUT)
                    except TimeoutError:
                        process.kill()
                        await process.wait()
                        raise
            except Exception:
                if timeout_failure is None:
                    raise
        self.assertEqual(process.returncode, 0)
        self.assertFalse(await process.stdout.read(), "unexpected non-protocol output")
        self.assertFalse(list(profile.rglob("postmaster.pid")))
