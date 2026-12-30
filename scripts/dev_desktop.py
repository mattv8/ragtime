#!/usr/bin/env python3
"""Build and open the Ragtime_dev desktop app from a registered desktop worktree.

The runner owns host orchestration only. Packaging helpers under desktop/packaging
are imported lazily inside the build functions: the Docker python-test image copies
scripts/ without most of desktop/packaging, so a top-level import would break collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.switch_dev_worktree import (
    Runner,
    SwitchRefusal,
    Worktree,
    choose,
    fingerprint_target,
    print_error,
    repository_root,
    select_worktree,
    worktrees,
)

DEV_PRODUCT_NAME = "Ragtime_dev"
DEV_IDENTIFIER = "com.ragtime.desktop.dev"
CACHE_SCHEMA = 1
TARGETS = {
    ("Darwin", "arm64"): "macos-arm64",
    ("Linux", "x86_64"): "linux-x64",
    ("Windows", "AMD64"): "windows-x64",
}
REEXEC_ENV = "RAGTIME_DEV_DESKTOP_REEXEC"
RUNNING_MESSAGE = f"{DEV_PRODUCT_NAME} is currently running. Quit {DEV_PRODUCT_NAME} first, then rerun."
STATE_FILE = "state.json"
COMPLETE_MARKER = ".complete"
CARGO_BINARY = "ragtime-desktop"
MACOS_DEPLOYMENT_TARGET = "15.0"
MACOS_SIGNING_ENV = "RAGTIME_DEV_MACOS_SIGNING_IDENTITY"
TAURI_CLI_VERSION = "2.13.1"
UV_VERSION = "0.14.0"
PACKAGING_DIR = Path("desktop") / "packaging"
PACKAGING_SOURCES = ("build.py", "python_runtime.py", "runtime_selection.py", "macos_sign.py", "inputs.py")
FRONTEND_DIR = Path("ragtime") / "frontend"
TAURI_DIR = Path("desktop") / "src-tauri"
DESKTOP_MARKERS = ("desktop/src-tauri/tauri.conf.json", "desktop/packaging/build.py", "scripts/dev_desktop.py")
UPDATER_ENVIRONMENT = ("RAGTIME_UPDATE_PUBLIC_KEY", "RAGTIME_UPDATE_FEED")
QUIT_TIMEOUT_SECONDS = 15
POLL_SECONDS = 0.5
RENAME_ATTEMPTS = 10
RENAME_RETRY_SECONDS = 0.5
# Win32 process creation flags, spelled out so type checkers on every host accept them.
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
COMMON_TOOL_HINTS = {
    "git": "install Git",
    "node": "install Node.js",
    "npm": "install Node.js, which includes npm",
    "uv": f"python -m pip install uv=={UV_VERSION}",
    "cargo": "install Rust with rustup",
}
TAURI_CLI_HINT = f"cargo install tauri-cli --version '={TAURI_CLI_VERSION}' --locked"
XCODE_HINT = "xcode-select --install"
VISUAL_STUDIO_HINT = "Install Visual Studio Build Tools with C++ x64 workload"
LINUX_PACKAGES_HINT = "Install libwebkit2gtk-4.1-dev, librsvg2-dev, libssl-dev, libxdo-dev, libdbus-1-dev, build-essential, pkg-config"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and open the Ragtime_dev desktop app from a registered worktree.")
    parser.add_argument("selection", nargs="?", help="branch name or absolute registered worktree path")
    parser.add_argument("--list", action="store_true", help="list desktop-eligible worktrees")
    parser.add_argument("--pick", action="store_true", help="always show the numbered picker")
    parser.add_argument("--current", action="store_true", help="build the current checkout, refusing if it is not eligible")
    parser.add_argument("--selected-worktree", metavar="PATH", help="absolute worktree path to build (set by cross-worktree re-exec)")
    parser.add_argument("--no-open", action="store_true", help="build and stage without launching the app")
    parser.add_argument("--clean", action="store_true", help="discard this target's cached runtime, Cargo, and staging outputs")
    parser.add_argument("--cuda", action="store_true", help="include the CUDA search runtime (Windows and Linux only)")
    parser.add_argument("--reset-dev-profile", action="store_true", help="archive the Ragtime_dev profile before building")
    parser.add_argument(
        "--allow-migration-drift",
        action="store_true",
        help="build even when the profile was last built from migrations this worktree lacks",
    )
    return parser.parse_args(argv)


def state_root_for(primary: Path) -> Path:
    return primary / ".data" / "desktop-dev"


def is_desktop_worktree(path: Path) -> bool:
    return all((path / relative).is_file() for relative in DESKTOP_MARKERS)


def invocation_checkout(runner: Runner) -> Path:
    try:
        top = runner.run(["git", "-C", str(Path.cwd()), "rev-parse", "--show-toplevel"], capture=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ROOT.resolve()
    return Path(top).resolve() if top else ROOT.resolve()


def last_built_worktree(state_path: Path) -> Path | None:
    worktree = _read_json_dict(state_path).get("worktree")
    return Path(worktree).resolve() if isinstance(worktree, str) and worktree else None


def list_worktrees(candidates: list[Worktree], current: Path) -> None:
    for item in candidates:
        status = ",".join(label for label, applies in (("current", item.path == current), ("last-built", item.active)) if applies)
        dirty = "dirty" if item.dirty else "clean"
        print(f"{item.branch}\t{item.head[:12]}\t{dirty}\t{status}\t{item.path}")


def resolve_target_worktree(
    args: argparse.Namespace,
    candidates: list[Worktree],
    current: Path,
    last_built: Path | None,
) -> Worktree | None:
    if args.selected_worktree is not None:
        return select_worktree(candidates, args.selected_worktree)
    if args.selection:
        return select_worktree(candidates, args.selection)
    eligible = {item.path for item in candidates}
    if args.current:
        if current not in eligible:
            raise SwitchRefusal(f"current checkout is not desktop-eligible: {current}")
        return _candidate_at(candidates, current)
    if not args.pick and current in eligible:
        return _candidate_at(candidates, current)
    if not candidates:
        raise SwitchRefusal("no desktop-eligible worktrees are registered")
    if not sys.stdin.isatty():
        listed = "; ".join(f"{item.branch} {item.path}" for item in candidates)
        raise SwitchRefusal(f"select a worktree explicitly; eligible: {listed}")
    return choose(
        candidates,
        default_index=_default_index(candidates, current, last_built),
        active_label="last-built",
        inactive_label="-",
        eof_cancels=False,
    )


def _candidate_at(candidates: list[Worktree], path: Path) -> Worktree:
    return next(item for item in candidates if item.path == path)


def _default_index(candidates: list[Worktree], current: Path, last_built: Path | None) -> int:
    for wanted in (current, last_built):
        for number, item in enumerate(candidates, 1):
            if item.path == wanted:
                return number
    return 1


def forwarded_arguments(args: argparse.Namespace) -> list[str]:
    flags = (
        ("--cuda", args.cuda),
        ("--clean", args.clean),
        ("--no-open", args.no_open),
        ("--reset-dev-profile", args.reset_dev_profile),
        ("--allow-migration-drift", args.allow_migration_drift),
    )
    return [flag for flag, enabled in flags if enabled]


def reexec_into_worktree(selected: Worktree, arguments: Sequence[str]) -> int | None:
    """Run the selected worktree's own runner; return None when it is this checkout."""
    if selected.path.resolve() == ROOT.resolve():
        return None
    if os.environ.get(REEXEC_ENV) == "1":
        raise SwitchRefusal("re-exec target mismatch")
    command = [sys.executable, str(selected.path / "scripts" / "dev_desktop.py"), "--selected-worktree", str(selected.path), *arguments]
    environment = {**os.environ, REEXEC_ENV: "1"}
    return subprocess.run(command, cwd=selected.path, env=environment, check=False).returncode


def detect_host_target(system: str | None = None, machine: str | None = None) -> str:
    key = (system if system is not None else platform.system(), machine if machine is not None else platform.machine())
    target = TARGETS.get(key)
    if target is None:
        raise SwitchRefusal(f"unsupported host: {key[0]} {key[1]}")
    return target


def runtime_for(target: str, cuda: bool) -> str:
    if not cuda:
        return "cpu"
    if target == "macos-arm64":
        raise SwitchRefusal("CUDA is not available on macos-arm64")
    return "cuda"


def check_no_link_ancestors(path: Path) -> None:
    for candidate in (path, *path.parents):
        if not os.path.lexists(candidate):
            continue
        if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
            raise SwitchRefusal(f"refusing linked path: {candidate}")
        if os.name == "nt" and getattr(os.lstat(candidate), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise SwitchRefusal(f"refusing reparse point: {candidate}")


def prepare_build_environment(target: str, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    if target != "windows-x64" or (_has_command("nmake", env) and _has_command("cl", env)):
        return env
    return _merge_environment(env, _visual_studio_environment(env))


def _visual_studio_environment(env: Mapping[str, str]) -> dict[str, str]:
    program_files = env.get("ProgramFiles(x86)")
    if not program_files:
        return {}
    vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return {}
    located = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    installation = located.stdout.strip()
    dev_cmd = Path(installation) / "Common7" / "Tools" / "VsDevCmd.bat" if installation else None
    if dev_cmd is None or not dev_cmd.is_file():
        return {}
    dumped = subprocess.run(
        ["cmd.exe", "/d", "/s", "/c", f'"{dev_cmd}" -arch=x64 -host_arch=x64 >nul && set'],
        capture_output=True,
        text=True,
        check=False,
        env=dict(env),
    )
    if dumped.returncode != 0:
        return {}
    result: dict[str, str] = {}
    for line in dumped.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key and not key.startswith("="):
            result[key] = value
    return result


def _merge_environment(env: dict[str, str], updates: Mapping[str, str]) -> dict[str, str]:
    # Windows environment names are case-insensitive, so "Path" from VsDevCmd replaces "PATH".
    existing = {key.upper(): key for key in env}
    for key, value in updates.items():
        env[existing.get(key.upper(), key)] = value
    return env


@contextmanager
def _with_environ(env: Mapping[str, str]) -> Iterator[None]:
    # Packaging helpers spawn subprocesses from os.environ, so the merged build environment must be visible there.
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _has_command(name: str, env: Mapping[str, str]) -> bool:
    return shutil.which(name, path=env.get("PATH")) is not None


def _program(name: str, env: Mapping[str, str]) -> str:
    # Resolve through PATH so Windows shims such as npm.CMD launch without a shell.
    return shutil.which(name, path=env.get("PATH")) or name


def preflight_tools(target: str, env: Mapping[str, str]) -> None:
    problems = [f"{name}: {hint}" for name, hint in COMMON_TOOL_HINTS.items() if not _has_command(name, env)]
    if _has_command("cargo", env) and not _cargo_tauri_ready(env):
        problems.append(f"cargo tauri: {TAURI_CLI_HINT}")
    problems += _platform_tool_problems(target, env)
    if problems:
        raise SwitchRefusal("missing build tools:\n  " + "\n  ".join(problems))
    if target == "windows-x64" and not _has_command("dotnet", env):
        print("warning: dotnet is not installed; the Windows SolidWorks host will not be staged.", file=sys.stderr)


def _cargo_tauri_ready(env: Mapping[str, str]) -> bool:
    try:
        result = subprocess.run([_program("cargo", env), "tauri", "--version"], capture_output=True, text=True, check=False, env=dict(env))
    except OSError:
        return False
    return result.returncode == 0


def _platform_tool_problems(target: str, env: Mapping[str, str]) -> list[str]:
    if target == "macos-arm64":
        problems = [f"{name}: {XCODE_HINT}" for name in ("make", "xcrun") if not _has_command(name, env)]
        if not Path("/usr/bin/codesign").is_file():
            problems.append(f"/usr/bin/codesign: {XCODE_HINT}")
        return problems
    if target == "windows-x64":
        return [f"{name}: {VISUAL_STUDIO_HINT}" for name in ("nmake", "cl") if not _has_command(name, env)]
    problems = []
    if not _has_command("make", env):
        problems.append(f"make: {LINUX_PACKAGES_HINT}")
    if not (_has_command("cc", env) or _has_command("gcc", env)):
        problems.append(f"cc or gcc: {LINUX_PACKAGES_HINT}")
    if not _pkg_config_has_webkit(env):
        problems.append(f"webkit2gtk-4.1 (pkg-config): {LINUX_PACKAGES_HINT}")
    return problems


def _pkg_config_has_webkit(env: Mapping[str, str]) -> bool:
    if not _has_command("pkg-config", env):
        return False
    return subprocess.run(["pkg-config", "--exists", "webkit2gtk-4.1"], env=dict(env), check=False).returncode == 0


class BuildLock:
    """Single-owner build lock. A lock whose recorded pid has exited is reclaimed by atomic rename."""

    def __init__(self, lock_dir: Path) -> None:
        self.lock_dir = lock_dir
        self.pid_file = lock_dir / "pid"

    def __enter__(self) -> BuildLock:
        self.lock_dir.parent.mkdir(parents=True, exist_ok=True)
        for reclaim_attempted in (False, True):
            try:
                self.lock_dir.mkdir()
            except FileExistsError:
                # A missing or empty pid means the creator has not finished writing it: treat the lock as live.
                owner = self._owner()
                if reclaim_attempted or owner is None or _pid_alive(owner):
                    raise SwitchRefusal(f"another dev build owns {self.lock_dir} (pid {owner or 'unknown'})") from None
                self._reclaim()
                continue
            self.pid_file.write_text(str(os.getpid()), encoding="ascii")
            return self
        raise SwitchRefusal(f"unable to acquire {self.lock_dir}")

    def __exit__(self, *_exc: object) -> None:
        try:
            owner = self.pid_file.read_text(encoding="ascii").strip()
        except OSError:
            return
        if owner == str(os.getpid()):
            shutil.rmtree(self.lock_dir, ignore_errors=True)

    def _owner(self) -> int | None:
        try:
            text = self.pid_file.read_text(encoding="ascii").strip()
        except OSError:
            return None
        return int(text) if text.isdigit() else None

    def _reclaim(self) -> None:
        stale = self.lock_dir.with_name(f"{self.lock_dir.name}.stale-{uuid.uuid4().hex}")
        try:
            self.lock_dir.rename(stale)
        except OSError:
            return  # Another process reclaimed it first; the caller's retry decides.
        shutil.rmtree(stale, ignore_errors=True)


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        # On Windows, os.kill(pid, 0) sends CTRL_C_EVENT. Treat the owner as alive; the user clears the lock.
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def dev_profile_base(target: str, env: Mapping[str, str] = os.environ) -> Path:
    if target == "macos-arm64":
        return Path.home() / "Library" / "Application Support" / DEV_IDENTIFIER
    if target == "windows-x64":
        return Path(env["LOCALAPPDATA"]) / DEV_IDENTIFIER
    return Path(env.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / DEV_IDENTIFIER


# Bounded depths cover the Linux (Ragtime/data) and macOS (data) layouts without walking PostgreSQL table files.
POSTMASTER_PATTERNS = ("postmaster.pid", "*/postmaster.pid", "*/*/postmaster.pid", "*/*/*/postmaster.pid")


def live_postmaster(profile_base: Path) -> Path | None:
    for pattern in POSTMASTER_PATTERNS:
        for candidate in profile_base.glob(pattern):
            if _postmaster_is_live(candidate):
                return candidate
    return None


def _postmaster_is_live(path: Path) -> bool:
    if os.name == "nt":
        return True
    try:
        first_line = path.read_text(encoding="utf-8", errors="replace").partition("\n")[0].strip()
    except OSError:
        return True
    if not first_line.isdigit() or int(first_line) <= 0:
        return True
    return _pid_alive(int(first_line))


def running_refusal(postmaster: Path | None) -> SwitchRefusal:
    detail = f" (live postmaster: {postmaster})" if postmaster is not None else ""
    return SwitchRefusal(RUNNING_MESSAGE + detail)


def ensure_dev_app_stopped(target: str, app_dir: Path, profile_base: Path) -> None:
    if target == "macos-arm64":
        _quit_macos_app(profile_base)
        return
    postmaster = live_postmaster(profile_base)
    if postmaster is not None or _app_running(target, app_dir):
        raise running_refusal(postmaster)


def _app_running(target: str, app_dir: Path) -> bool:
    if target == "windows-x64":
        return _windows_app_running(app_dir / f"{DEV_PRODUCT_NAME}.exe")
    return _linux_app_running(app_dir / "bin" / DEV_PRODUCT_NAME)


def _macos_app_running() -> bool:
    result = subprocess.run(
        ["osascript", "-e", f'application id "{DEV_IDENTIFIER}" is running'],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() == "true"


def _quit_macos_app(profile_base: Path) -> None:
    if _macos_app_running():
        subprocess.run(["osascript", "-e", f'tell application id "{DEV_IDENTIFIER}" to quit'], capture_output=True, text=True, check=False)
        deadline = time.monotonic() + QUIT_TIMEOUT_SECONDS
        while time.monotonic() < deadline and (_macos_app_running() or live_postmaster(profile_base) is not None):
            time.sleep(POLL_SECONDS)
    postmaster = live_postmaster(profile_base)
    if _macos_app_running() or postmaster is not None:
        raise running_refusal(postmaster)


def _windows_app_running(executable: Path) -> bool:
    script = f"Get-Process -Name {DEV_PRODUCT_NAME} -ErrorAction SilentlyContinue | ForEach-Object {{ $_.Path }}"
    result = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
    expected = os.path.normcase(str(executable.resolve()))
    return any(os.path.normcase(line.strip()) == expected for line in result.stdout.splitlines() if line.strip())


def _linux_app_running(launcher: Path) -> bool:
    proc = Path("/proc")
    if not proc.is_dir():
        return False
    expected = str(launcher.resolve())
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            executable = os.readlink(entry / "exe")
        except OSError:
            continue
        if executable == expected:
            return True
    return False


def reset_dev_profile(profile_base: Path) -> None:
    if not profile_base.exists():
        return
    archived = profile_base.with_name(f"{DEV_IDENTIFIER}.reset-{int(time.time())}")
    profile_base.rename(archived)
    print(f"Archived the Ragtime_dev profile to {archived}")


def check_migration_compatibility(worktree_path: Path, state_path: Path, profile_base: Path, *, allow_drift: bool) -> list[str]:
    current = sorted(path.parent.name for path in (worktree_path / "prisma" / "migrations").glob("*/migration.sql"))
    if not allow_drift and profile_base.exists() and state_path.is_file():
        removed = sorted(set(_recorded_migrations(state_path)) - set(current))
        if removed:
            raise SwitchRefusal(
                "the Ragtime_dev profile was last built with migrations this worktree lacks: "
                f"{', '.join(removed)}. Build from the newer worktree, or pass --allow-migration-drift."
            )
    return current


def _recorded_migrations(state_path: Path) -> list[str]:
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SwitchRefusal(f"unreadable build state: {state_path}") from error
    migrations = state.get("migrations", []) if isinstance(state, dict) else []
    if not isinstance(migrations, list) or not all(isinstance(item, str) for item in migrations):
        raise SwitchRefusal(f"invalid migration record in {state_path}")
    return migrations


def runtime_cache_key(worktree_path: Path, target: str, runtime: str, env: Mapping[str, str]) -> str:
    packaging = worktree_path / PACKAGING_DIR
    sources = json.loads((packaging / "sources.json").read_text(encoding="utf-8"))
    parts: list[bytes] = [
        str(CACHE_SCHEMA).encode(),
        target.encode(),
        runtime.encode(),
        json.dumps(sources["common"], sort_keys=True, separators=(",", ":")).encode(),
        json.dumps(sources[target], sort_keys=True, separators=(",", ":")).encode(),
        (packaging / "locks" / f"{target}.txt").read_bytes(),
    ]
    if runtime == "cuda":
        parts.append((packaging / "locks" / "cuda" / f"{target}.txt").read_bytes())
    parts += [(packaging / name).read_bytes() for name in PACKAGING_SOURCES]
    parts.append(_command_output([_program("uv", env), "--version"], env))
    if target == "macos-arm64":
        parts.append(f"MACOSX_DEPLOYMENT_TARGET={MACOS_DEPLOYMENT_TARGET}".encode())
        parts.append(_command_output(["xcrun", "--show-sdk-version"], env))
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def _command_output(command: list[str], env: Mapping[str, str]) -> bytes:
    return subprocess.run(command, capture_output=True, text=True, check=True, env=dict(env)).stdout.strip().encode("utf-8")


def ensure_base_runtime(worktree_path: Path, state_root: Path, target: str, runtime: str, env: Mapping[str, str]) -> Path:
    # Runs under BuildLock, so temporaries left by a hard-killed earlier run are safe to remove.
    cache_root = state_root / "cache"
    for stale in cache_root.glob(".tmp-*"):
        shutil.rmtree(stale, ignore_errors=True)
    key = runtime_cache_key(worktree_path, target, runtime, env)
    name = f"runtime-{target}-{runtime}-{key[:16]}"
    final = cache_root / name
    marker = final / COMPLETE_MARKER
    if marker.is_file():
        os.utime(marker, None)  # Refresh recency so prune_runtime_caches evicts least-recently-used.
        return final
    cache_root.mkdir(parents=True, exist_ok=True)
    base = cache_root / f".tmp-{name}-{os.getpid()}"
    work = cache_root / f".tmp-work-{name}-{os.getpid()}"
    shutil.rmtree(base, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    try:
        _populate_base_runtime(base, work, state_root / "inputs", target, runtime, env)
        (base / COMPLETE_MARKER).write_text(key, encoding="ascii")
        shutil.rmtree(final, ignore_errors=True)
        base.rename(final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(base, ignore_errors=True)
    prune_runtime_caches(cache_root, target, runtime)
    return final


def _populate_base_runtime(base: Path, work: Path, inputs_dir: Path, target: str, runtime: str, env: Mapping[str, str]) -> None:
    from desktop.packaging import build, host_paths, inputs, macos_sign, python_runtime, runtime_selection  # inline-import: keep

    with _with_environ(env):
        assets = inputs.acquire_inputs(target, inputs_dir)
        base.mkdir(parents=True)
        work.mkdir(parents=True)
        python_runtime.select_runtime(base, target, runtime)
        build.prepare_postgres_runtime(assets, base, work, target, remap_host_paths=False)
        build.prepare_schema_engine(assets, base, target)
        build.stage_models(assets, base)
        standalone = build.extract_root(assets["python"], work / "interpreter")
        with host_paths.wheel_lock(python_runtime.LOCKS, target, base) as lock:
            python_runtime.install_python_packages(standalone, target, lock=lock)
        shutil.copytree(standalone, base / "python", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        runtime_selection.trim_python(base / "python", target)
        if target == "macos-arm64":
            macos_sign.sign_macos_runtime(base)


def prune_runtime_caches(cache_root: Path, target: str, runtime: str, keep: int = 2) -> None:
    complete = [path for path in cache_root.glob(f"runtime-{target}-{runtime}-*") if (path / COMPLETE_MARKER).is_file()]
    complete.sort(key=lambda path: (path / COMPLETE_MARKER).stat().st_mtime, reverse=True)
    for stale in complete[keep:]:
        shutil.rmtree(stale, ignore_errors=True)


def assemble_dev_payload(worktree_path: Path, state_root: Path, base_cache: Path, target: str, env: Mapping[str, str]) -> tuple[Path, str]:
    from desktop.packaging import build, python_runtime  # inline-import: keep

    staging = state_root / "staging" / target
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    payload = staging / "payload"
    _clone_runtime(base_cache, payload)
    with _with_environ(env):
        python_runtime.install_ragtime_source(payload / "python", target, worktree_path, replace=True)
    build.stage_prisma_sources(payload, worktree_path)
    shutil.copyfile(worktree_path / PACKAGING_DIR / "sources.json", payload / "sources.json")
    shutil.copyfile(worktree_path / "LICENSE", payload / "LICENSE")
    if target == "windows-x64" and _has_command("dotnet", env):
        with _with_environ(env):
            build.prepare_windows_host(payload, verify_host_paths=False)
    digest, _files = build.seal(payload)
    return payload, digest


def _clone_runtime(base_cache: Path, payload: Path) -> None:
    if sys.platform == "darwin":
        try:
            subprocess.run(["/bin/cp", "-cR", str(base_cache), str(payload)], check=True)
            (payload / COMPLETE_MARKER).unlink(missing_ok=True)
            return
        except (OSError, subprocess.CalledProcessError):
            shutil.rmtree(payload, ignore_errors=True)
    shutil.copytree(base_cache, payload, ignore=shutil.ignore_patterns(COMPLETE_MARKER))


def build_frontend(worktree_path: Path, state_root: Path, env: Mapping[str, str], *, force: bool = False) -> None:
    frontend = worktree_path / FRONTEND_DIR
    stamp_path = state_root / "frontend" / f"{hashlib.sha256(str(frontend).encode('utf-8')).hexdigest()[:16]}.json"
    stamps = _read_json_dict(stamp_path)
    install_digest = _digest_paths(frontend, [frontend / "package-lock.json"])
    install_ran = force or stamps.get("install") != install_digest or not (frontend / "node_modules").is_dir()
    if install_ran:
        subprocess.run([_program("npm", env), "ci", "--no-audit", "--no-fund"], cwd=frontend, env=dict(env), check=True)
        stamps["install"] = install_digest
        _write_json_atomic(stamp_path, stamps)
    build_digest = _digest_paths(frontend, _frontend_build_inputs(frontend))
    if install_ran or force or stamps.get("build") != build_digest or not (frontend / "dist" / "index.html").is_file():
        subprocess.run([_program("npm", env), "run", "build"], cwd=frontend, env=dict(env), check=True)
        stamps["build"] = build_digest
        _write_json_atomic(stamp_path, stamps)


def _frontend_build_inputs(frontend: Path) -> list[Path]:
    fixed = [frontend / "package.json", frontend / "package-lock.json", frontend / "index.html"]
    configs = [*sorted(frontend.glob("vite.config.*")), *sorted(frontend.glob("tsconfig*.json"))]
    sources = [path for folder in ("src", "public") for path in sorted((frontend / folder).rglob("*"))]
    return [*fixed, *configs, *sources]


def _digest_paths(root: Path, paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def write_tauri_overlay(overlay_path: Path, target: str, payload: Path, env: Mapping[str, str]) -> Path:
    overlay: dict[str, Any] = {"productName": DEV_PRODUCT_NAME, "identifier": DEV_IDENTIFIER}
    if target == "macos-arm64":
        overlay["bundle"] = {
            "resources": {str(payload) + "/": "payload/"},
            "macOS": {"signingIdentity": env.get(MACOS_SIGNING_ENV) or "-", "hardenedRuntime": False},
        }
    content = (json.dumps(overlay, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if not overlay_path.is_file() or overlay_path.read_bytes() != content:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        overlay_path.write_bytes(content)
    return overlay_path


def cargo_target_dir(state_root: Path, target: str) -> Path:
    return state_root / "cargo-target" / target


def tauri_build_environment(state_root: Path, target: str, digest: str, env: Mapping[str, str]) -> dict[str, str]:
    scrubbed = {key: value for key, value in env.items() if key not in UPDATER_ENVIRONMENT}
    if target == "macos-arm64":
        scrubbed = {key: value for key, value in scrubbed.items() if not key.startswith("APPLE_") and key != "TAURI_BUNDLER_DMG_IGNORE_CI"}
        scrubbed["MACOSX_DEPLOYMENT_TARGET"] = MACOS_DEPLOYMENT_TARGET
    scrubbed["CARGO_TARGET_DIR"] = str(cargo_target_dir(state_root, target))
    scrubbed["RAGTIME_PAYLOAD_SHA256"] = digest
    scrubbed["CI"] = "true"
    return scrubbed


def build_tauri_app(worktree_path: Path, target: str, overlay: Path, env: Mapping[str, str]) -> None:
    bundle_args = ["--bundles", "app"] if target == "macos-arm64" else ["--no-bundle"]
    command = [_program("cargo", env), "tauri", "build", "--config", str(overlay), *bundle_args, "--ci", "--", "--locked"]
    subprocess.run(command, cwd=worktree_path / TAURI_DIR, env=dict(env), check=True)


def stage_built_app(state_root: Path, target: str, payload: Path) -> Path:
    release = cargo_target_dir(state_root, target) / "release"
    next_app = state_root / "staging" / target / "app-next"
    shutil.rmtree(next_app, ignore_errors=True)
    next_app.mkdir(parents=True)
    if target == "macos-arm64":
        _stage_macos_app(release, next_app, payload)
    elif target == "windows-x64":
        _stage_windows_app(release, next_app, payload)
    else:
        _stage_linux_app(release, next_app, payload)
    return next_app


def _stage_macos_app(release: Path, next_app: Path, payload: Path) -> None:
    bundle = release / "bundle" / "macos" / f"{DEV_PRODUCT_NAME}.app"
    sealed = bundle / "Contents" / "Resources" / "payload" / "resources.json"
    if not sealed.is_file() or _sha256_file(sealed) != _sha256_file(payload / "resources.json"):
        raise RuntimeError("Built app does not carry the sealed payload")
    staged = next_app / bundle.name
    shutil.move(str(bundle), str(staged))
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(staged)], check=True)


def _stage_windows_app(release: Path, next_app: Path, payload: Path) -> None:
    shutil.copy2(release / f"{CARGO_BINARY}.exe", next_app / f"{DEV_PRODUCT_NAME}.exe")
    shutil.move(str(payload), str(next_app / "payload"))


def _stage_linux_app(release: Path, next_app: Path, payload: Path) -> None:
    launcher = next_app / "bin" / DEV_PRODUCT_NAME
    launcher.parent.mkdir(parents=True)
    shutil.copy2(release / CARGO_BINARY, launcher)
    launcher.chmod(0o755)
    resources = next_app / "lib" / DEV_PRODUCT_NAME
    resources.mkdir(parents=True)
    shutil.move(str(payload), str(resources / "payload"))
    if not (launcher.parent / f"../lib/{DEV_PRODUCT_NAME}/payload/resources.json").resolve().is_file():
        raise RuntimeError("Staged Linux app cannot find its sealed payload")


def swap_app_directory(next_app: Path, app_dir: Path) -> None:
    old = app_dir.with_name(f".old-{app_dir.name}")
    shutil.rmtree(old, ignore_errors=True)
    app_dir.parent.mkdir(parents=True, exist_ok=True)
    had_current = app_dir.exists()
    if had_current:
        _rename_with_retry(app_dir, old)
    try:
        _rename_with_retry(next_app, app_dir)
    except OSError:
        if had_current:
            old.rename(app_dir)
        raise
    shutil.rmtree(old, ignore_errors=True)


def _rename_with_retry(source: Path, destination: Path) -> None:
    for attempt in range(1, RENAME_ATTEMPTS + 1):
        try:
            source.rename(destination)
            return
        except PermissionError:
            # Windows briefly holds files after a process exits; other platforms should fail at once.
            if sys.platform != "win32" or attempt == RENAME_ATTEMPTS:
                raise
            time.sleep(RENAME_RETRY_SECONDS)


def launch_dev_app(target: str, app_dir: Path, env: Mapping[str, str]) -> None:
    if target == "macos-arm64":
        subprocess.run(["open", str((app_dir / f"{DEV_PRODUCT_NAME}.app").resolve())], check=True)
    elif target == "windows-x64":
        subprocess.Popen(
            [str(app_dir / f"{DEV_PRODUCT_NAME}.exe")],
            cwd=app_dir,
            env=dict(env),
            creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
        )
    elif env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"):
        # Detach stdio so closing the launching terminal cannot break the app's stdout or stderr writes.
        subprocess.Popen(
            [str(app_dir / "bin" / DEV_PRODUCT_NAME)],
            cwd=app_dir,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )
    else:
        print(f"No graphical display detected; start {app_dir / 'bin' / DEV_PRODUCT_NAME} manually.", file=sys.stderr)


def remove_target_caches(state_root: Path, target: str) -> None:
    for path in (*state_root.glob(f"cache/runtime-{target}-*"), cargo_target_dir(state_root, target), state_root / "staging" / target):
        shutil.rmtree(path, ignore_errors=True)


def build_dev_app(args: argparse.Namespace, state_root: Path, target: str) -> None:
    runtime = runtime_for(target, args.cuda)
    app_dir = state_root / "app" / target
    profile_base = dev_profile_base(target)
    check_no_link_ancestors(state_root)
    env = prepare_build_environment(target)
    preflight_tools(target, env)
    with BuildLock(state_root / "build.lock"):
        ensure_dev_app_stopped(target, app_dir, profile_base)
        if args.reset_dev_profile:
            reset_dev_profile(profile_base)
        migrations = check_migration_compatibility(ROOT, state_root / STATE_FILE, profile_base, allow_drift=args.allow_migration_drift)
        if args.clean:
            remove_target_caches(state_root, target)
        started = fingerprint_target(ROOT)
        base = ensure_base_runtime(ROOT, state_root, target, runtime, env)
        build_frontend(ROOT, state_root, env, force=args.clean)
        payload, digest = assemble_dev_payload(ROOT, state_root, base, target, env)
        overlay = write_tauri_overlay(state_root / f"tauri-overlay-{target}.json", target, payload, env)
        build_tauri_app(ROOT, target, overlay, tauri_build_environment(state_root, target, digest, env))
        if fingerprint_target(ROOT) != started:
            raise SwitchRefusal("Prisma schema or migrations changed during the build; rerun the build.")
        ensure_dev_app_stopped(target, app_dir, profile_base)
        next_app = stage_built_app(state_root, target, payload)
        check_no_link_ancestors(app_dir)
        swap_app_directory(next_app, app_dir)
        _write_json_atomic(
            state_root / STATE_FILE,
            {
                "schema": CACHE_SCHEMA,
                "worktree": str(ROOT),
                "target": target,
                "app": str(app_dir),
                "payload_sha256": digest,
                "migrations": migrations,
                "built_at": int(time.time()),
            },
        )
        shutil.rmtree(state_root / "staging" / target, ignore_errors=True)
    print(f"Built {DEV_PRODUCT_NAME} for {target} at {app_dir}")
    if not args.no_open:
        launch_dev_app(target, app_dir, env)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_atomic(path: Path, data: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> int:
    runner = Runner()
    primary = repository_root(runner, Path(__file__).resolve()).resolve()
    state_root = state_root_for(primary)
    last_built = last_built_worktree(state_root / STATE_FILE)
    current = invocation_checkout(runner)
    candidates = worktrees(
        runner,
        primary,
        eligible=is_desktop_worktree,
        is_active=lambda path: last_built is not None and path.resolve() == last_built,
    )
    if args.list:
        list_worktrees(candidates, current)
        return 0
    selected = resolve_target_worktree(args, candidates, current, last_built)
    if selected is None:
        print("Cancelled.")
        return 0
    relayed = reexec_into_worktree(selected, forwarded_arguments(args))
    if relayed is not None:
        return relayed
    build_dev_app(args, state_root, detect_host_target())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


def _raise_keyboard_interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def _install_signal_handlers() -> None:
    # SIGHUP does not exist on Windows; install only the signals the platform has.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_keyboard_interrupt)


if __name__ == "__main__":
    _install_signal_handlers()
    try:
        raise SystemExit(main())
    except SwitchRefusal as error:
        print_error(f"Refused: {error}")
        raise SystemExit(2) from None
    except KeyboardInterrupt:
        print_error("Interrupted.")
        raise SystemExit(130) from None
    except Exception as error:
        print_error(f"Build failed: {error}")
        raise SystemExit(1) from None
