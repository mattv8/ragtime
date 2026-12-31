"""Hardened Git subprocesses for desktop repository snapshots."""

from __future__ import annotations

import asyncio
import base64
import functools
import ipaddress
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit

import psutil

from ragtime.core.git import _safe_git_error, is_git_auth_error
from ragtime.core.git_auth import git_auth_pair


class GitTransportError(RuntimeError):
    pass


class GitAuthError(GitTransportError):
    pass


@functools.lru_cache(maxsize=1)
def resolve_git_executable() -> tuple[str | None, bool]:
    if sys.platform == "darwin":
        candidates = [
            "/opt/homebrew/bin/git",
            "/usr/local/bin/git",
            "/Library/Developer/CommandLineTools/usr/bin/git",
            "/Applications/Xcode.app/Contents/Developer/usr/bin/git",
        ]
        try:
            selected = subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True, timeout=5, check=False)
            if selected.returncode == 0:
                candidates.append("/usr/bin/git")
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif os.name == "nt":
        root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git"
        candidates = [str(root / "cmd" / "git.exe"), str(root / "bin" / "git.exe")]
        found = shutil.which("git")
        if found and Path(found).resolve().parent != Path.cwd().resolve():
            candidates.append(found)
    else:
        candidates = ["/usr/bin/git", "/usr/local/bin/git"]
        found = shutil.which("git")
        if found:
            candidates.append(found)
    for candidate in candidates:
        if not Path(candidate).is_file():
            continue
        try:
            result = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=5, check=False)
            match = re.search(r"\bgit version (\d+)\.(\d+)", result.stdout)
            if result.returncode == 0 and match and tuple(map(int, match.groups())) >= (2, 31):
                return candidate, True
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None, False


def validate_git_url(url: str, *, allow_local_fixture: bool = False) -> str:
    if not url or url.startswith("-") or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c == "\\" for c in url):
        raise ValueError("Invalid Git URL")
    if allow_local_fixture and "://" not in url and Path(url).is_dir():
        return Path(url).resolve().as_uri()
    try:
        parsed = urlsplit(url)
        if allow_local_fixture and parsed.scheme == "file" and not parsed.netloc and not parsed.query and not parsed.fragment:
            path = Path(unquote(parsed.path))
            if path.is_dir():
                return path.resolve().as_uri()
        host = parsed.hostname
        _ = parsed.port
        if (
            parsed.scheme != "https"
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or len([p for p in parsed.path.split("/") if p]) < 2
        ):
            raise ValueError
        if parsed.netloc.startswith("["):
            ipaddress.IPv6Address(host)
        elif len(host) > 253 or any(not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label) for label in host.split(".")):
            raise ValueError
    except ValueError:
        raise ValueError("Invalid Git URL") from None
    return url


def derive_repo_label(url: str) -> str:
    return PurePosixPath(urlsplit(url).path.rstrip("/")).name.removesuffix(".git") or "repository"


def validate_git_branch(branch: str) -> str:
    if (
        not branch
        or branch.startswith("-")
        or ".." in branch
        or "@{" in branch
        or branch.endswith((".lock", "/"))
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in "~^:?*[\\" for c in branch)
    ):
        raise ValueError("Invalid Git branch")
    return branch


_WINDOWS_GIT_CA_BUNDLES = (
    "mingw64/etc/ssl/certs/ca-bundle.crt",
    "mingw64/ssl/certs/ca-bundle.crt",
    "usr/ssl/certs/ca-bundle.crt",
    "etc/ssl/certs/ca-bundle.crt",
)


def _windows_git_ca_bundle() -> str | None:
    executable, _ = resolve_git_executable()
    roots: list[Path] = []
    if executable:
        # Ancestors of <root>/cmd/git.exe, <root>/bin/git.exe, or <root>/mingw64/bin/git.exe.
        roots.extend(Path(executable).parents[:3])
    roots.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git")
    for root in roots:
        for relative in _WINDOWS_GIT_CA_BUNDLES:
            candidate = root / relative
            if candidate.is_file() and not candidate.is_symlink():
                return str(candidate)
    return None


def build_desktop_git_env(url: str, token: str | None = None, *, allow_local_fixture: bool = False) -> dict[str, str]:
    url = validate_git_url(url, allow_local_fixture=allow_local_fixture)
    keys = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "HTTPS_PROXY",
        "https_proxy",
        "NO_PROXY",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    )
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env.update(
        LC_ALL="C",
        LANG="C",
        GIT_TERMINAL_PROMPT="0",
        GCM_INTERACTIVE="never",
        GIT_ASKPASS="",
        SSH_ASKPASS="",
        GIT_LFS_SKIP_SMUDGE="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_ATTR_NOSYSTEM="1",
        GIT_CONFIG_NOSYSTEM="1",
    )
    parsed = urlsplit(url)
    config = [("protocol.allow", "never"), ("protocol.https.allow", "always")]
    if allow_local_fixture:
        config.append(("protocol.file.allow", "always"))
    config.extend(
        [
            ("credential.helper", ""),
            ("http.followRedirects", "false"),
            ("http.lowSpeedLimit", "1024"),
            ("http.lowSpeedTime", "20"),
            ("core.hooksPath", os.devnull),
            ("core.symlinks", "false"),
            ("core.longpaths", "true"),
            ("submodule.recurse", "false"),
            ("http.sslVerify", "true"),
        ]
    )
    if os.name == "nt" and "SSL_CERT_FILE" not in env and "SSL_CERT_DIR" not in env:
        # GIT_CONFIG_NOSYSTEM skips Git-for-Windows' etc/gitconfig, so pin TLS trust explicitly.
        ca_bundle = _windows_git_ca_bundle()
        if ca_bundle:
            config.append(("http.sslCAInfo", ca_bundle))
        else:
            config.append(("http.sslBackend", "schannel"))
    if parsed.scheme == "https" and parsed.netloc:
        # Git matches origin-scoped keys first, so pin them for this host even without a token.
        config.extend([(f"http.https://{parsed.netloc}/.followRedirects", "false"), (f"credential.https://{parsed.netloc}/.helper", "")])
        # Exact-URL keys outrank repository-path-scoped settings that would otherwise match this URL.
        config.extend([(f"http.{url}.followRedirects", "false"), (f"credential.{url}.helper", "")])
    if token:
        if parsed.scheme != "https":
            raise ValueError("Credentials require HTTPS")
        key = f"http.https://{parsed.netloc}/.extraheader"
        username, password = git_auth_pair(url, token)
        encoded = base64.b64encode(f"{username}:{password}".encode()).decode()
        config.extend([(key, ""), (key, f"Authorization: Basic {encoded}")])
    env["GIT_CONFIG_COUNT"] = str(len(config))
    for i, (key, value) in enumerate(config):
        env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = key, value
    return env


def _offline_env() -> dict[str, str]:
    env = build_desktop_git_env("https://example.invalid/a/b")
    config = [(env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"]) for i in range(int(env["GIT_CONFIG_COUNT"]))]
    for key in list(env):
        if key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            del env[key]
    config = [(key, value) for key, value in config if key != "protocol.https.allow"]
    env["GIT_CONFIG_COUNT"] = str(len(config))
    env["GIT_NO_LAZY_FETCH"] = "1"
    for i, (key, value) in enumerate(config):
        env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = key, value
    return env


def kill_tracked_processes(processes: set[asyncio.subprocess.Process]) -> None:
    for process in tuple(processes):
        try:
            parent = psutil.Process(process.pid)
            for child in reversed(parent.children(recursive=True)):
                try:
                    child.kill()
                except psutil.Error:
                    pass
            parent.kill()
        except psutil.Error:
            pass


async def _read_bounded(stream: asyncio.StreamReader, limit: int = 32 * 1024 * 1024) -> bytes:
    result = bytearray()
    while chunk := await stream.read(65536):
        result.extend(chunk)
        if len(result) > limit:
            raise GitTransportError("Git output exceeds size limit")
    return bytes(result)


def _disk_usage(root: Path) -> int:
    total = 0
    for directory, _, files in os.walk(root):
        for name in files:
            try:
                total += (Path(directory) / name).stat().st_size
            except FileNotFoundError:
                continue
    return total


async def _watch_size(root: Path, limit: int) -> None:
    while True:
        if await asyncio.to_thread(_disk_usage, root) > limit:
            raise GitTransportError("Repository exceeds size limit")
        await asyncio.sleep(0.5)


async def _run(
    args: Sequence[str],
    *,
    url: str,
    token: str | None = None,
    local: bool = False,
    timeout: float = 90,
    processes: set[asyncio.subprocess.Process] | None = None,
    scrub_paths: Sequence[Path] = (),
    offline: bool = False,
    size_limit: tuple[Path, int] | None = None,
) -> bytes:
    executable, available = resolve_git_executable()
    if not available or executable is None:
        raise GitTransportError("Git is unavailable")
    env = _offline_env() if offline else build_desktop_git_env(url, token, allow_local_fixture=local)
    # Start Git in an empty scratch directory so an ambient repository's config is never discovered.
    with tempfile.TemporaryDirectory(prefix="ragtime-git-") as scratch:
        env["GIT_CEILING_DIRECTORIES"] = os.path.realpath(scratch)
        return await _run_in(
            executable, args, env=env, cwd=scratch, url=url, token=token, timeout=timeout, processes=processes, scrub_paths=scrub_paths, size_limit=size_limit
        )


async def _run_in(
    executable: str,
    args: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: str,
    url: str,
    token: str | None = None,
    timeout: float = 90,
    processes: set[asyncio.subprocess.Process] | None = None,
    scrub_paths: Sequence[Path] = (),
    size_limit: tuple[Path, int] | None = None,
) -> bytes:
    try:
        process = await asyncio.create_subprocess_exec(executable, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=cwd, env=env)
    except OSError:
        raise GitTransportError("Unable to start Git") from None
    if processes is not None:
        processes.add(process)
    watcher = asyncio.create_task(_watch_size(*size_limit)) if size_limit else None
    try:
        try:
            assert process.stdout is not None and process.stderr is not None
            stdout_stream, stderr_stream = process.stdout, process.stderr

            async def collect() -> tuple[bytes, bytes]:
                stdout, stderr, _ = await asyncio.gather(_read_bounded(stdout_stream), _read_bounded(stderr_stream), process.wait())
                return stdout, stderr

            task = asyncio.create_task(collect())
            async with asyncio.timeout(timeout):
                if watcher:
                    done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
                    if watcher in done:
                        await watcher
                stdout, stderr = await task
        except BaseException:
            kill_tracked_processes({process})
            await process.wait()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        if process.returncode:
            detail = stderr.decode(errors="replace")
            for path in scrub_paths:
                detail = detail.replace(str(path), "[path]")
                detail = detail.replace(quote(str(path), safe=""), "[path]")
                detail = detail.replace(quote(str(path), safe="/"), "[path]")
            detail = _safe_git_error(detail, url, token)
            error = GitAuthError if is_git_auth_error(detail) else GitTransportError
            raise error(detail or "Git command failed")
        return stdout
    finally:
        if watcher:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        if processes is not None:
            processes.discard(process)


async def list_remote_branches(
    url: str,
    token: str | None = None,
    *,
    allow_local_fixture: bool = False,
    timeout: float = 20.0,
    processes: set[asyncio.subprocess.Process] | None = None,
    scrub_paths: Sequence[Path] = (),
) -> tuple[list[str], str | None]:
    url = validate_git_url(url, allow_local_fixture=allow_local_fixture)
    data = await _run(
        ["ls-remote", "--symref", "--heads", "--", url],
        url=url,
        token=token,
        local=allow_local_fixture,
        timeout=timeout,
        processes=processes,
        scrub_paths=scrub_paths,
    )
    data += await _run(
        ["ls-remote", "--symref", "--", url, "HEAD"],
        url=url,
        token=token,
        local=allow_local_fixture,
        timeout=timeout,
        processes=processes,
        scrub_paths=scrub_paths,
    )
    branches, default = [], None
    for line in data.decode(errors="replace").splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            default = line[len("ref: refs/heads/") :].split("\t")[0]
        elif "\trefs/heads/" in line:
            branches.append(line.split("\trefs/heads/", 1)[1])
    return branches, default


async def fetch_bare_commit(
    bare_dir: Path,
    url: str,
    branch: str | None = None,
    token: str | None = None,
    *,
    allow_local_fixture: bool = False,
    max_pack_bytes: int = 128 * 1024 * 1024,
    timeout: float = 90.0,
    processes: set[asyncio.subprocess.Process] | None = None,
    scrub_paths: Sequence[Path] = (),
) -> tuple[str, str]:
    bare_dir = Path(os.path.abspath(bare_dir))
    url = validate_git_url(url, allow_local_fixture=allow_local_fixture)
    if branch:
        validate_git_branch(branch)
    else:
        _, branch = await list_remote_branches(
            url, token, allow_local_fixture=allow_local_fixture, timeout=timeout, processes=processes, scrub_paths=scrub_paths
        )
        if branch:
            validate_git_branch(branch)
    if not (bare_dir / "HEAD").is_file():
        await _run(
            ["init", "--bare", str(bare_dir)],
            url=url,
            token=token,
            local=allow_local_fixture,
            timeout=timeout,
            processes=processes,
            scrub_paths=(*scrub_paths, bare_dir),
        )
    ref = f"refs/heads/{branch}" if branch else "HEAD"
    await _run(
        ["-C", str(bare_dir), "fetch", "--depth", "1", "--no-tags", "--no-recurse-submodules", "--filter=blob:limit=2097152", "--", url, ref],
        url=url,
        token=token,
        local=allow_local_fixture,
        timeout=timeout,
        processes=processes,
        scrub_paths=(*scrub_paths, bare_dir),
        size_limit=(bare_dir, max_pack_bytes),
    )
    if _disk_usage(bare_dir) > max_pack_bytes:
        raise GitTransportError("Repository exceeds size limit")
    sha = (bare_dir / "FETCH_HEAD").read_text().split()[0]
    if not re.fullmatch(r"[0-9a-f]{40,64}", sha):
        raise GitTransportError("Invalid fetched commit")
    return branch or "", sha


_WINDOWS_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))})
_WINDOWS_FORBIDDEN_CHARS = frozenset('<>"|?*:\\')


def _safe_path_part(part: str) -> bool:
    return (
        bool(part)
        and not part.startswith(".")
        and not part.endswith((" ", "."))
        and not any(c in _WINDOWS_FORBIDDEN_CHARS or ord(c) < 32 or ord(c) == 127 for c in part)
        and part.split(".", 1)[0].upper() not in _WINDOWS_RESERVED_NAMES
    )


def _safe_path(path: str, max_depth: int = 32) -> bool:
    parts = path.split("/")
    return bool(parts) and len(parts) <= max_depth and all(_safe_path_part(part) for part in parts)


def _claim_case_folded_path(path: str, seen_files: set[str], seen_dirs: set[str]) -> bool:
    """Claim a path unless it collides case-insensitively with a file or directory already claimed."""
    folded = path.casefold()
    parts = folded.split("/")
    ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
    if folded in seen_files or folded in seen_dirs or any(ancestor in seen_files for ancestor in ancestors):
        return False
    seen_files.add(folded)
    seen_dirs.update(ancestors)
    return True


async def inspect_commit_tree(
    bare_dir: Path, commit_sha: str, *, max_file_bytes: int = 2 * 1024 * 1024, max_depth: int = 32, processes: set[asyncio.subprocess.Process] | None = None
) -> tuple[list[tuple[str, str, int]], set[str], int, int]:
    if not re.fullmatch(r"[0-9a-f]{40,64}", commit_sha):
        raise ValueError("Invalid commit")
    bare_dir = Path(os.path.abspath(bare_dir))
    data = await _run(
        ["-C", str(bare_dir), "ls-tree", "-r", "-l", "-z", commit_sha],
        url="https://example.invalid/a/b",
        processes=processes,
        scrub_paths=(bare_dir,),
        offline=True,
    )
    entries: list[tuple[str, str, int]] = []
    dirs: set[str] = set()
    seen_files: set[str] = set()
    seen_dirs_folded: set[str] = set()
    skipped, scanned = 0, 0
    for line in data.split(b"\0"):
        if not line:
            continue
        scanned += 1
        try:
            metadata, raw_path = line.split(b"\t", 1)
            mode, kind, sha, size = metadata.decode("ascii").split()
            path = raw_path.decode("utf-8")
            length = int(size) if size != "-" else 0
            if mode not in ("100644", "100755") or kind != "blob" or not _safe_path(path, max_depth) or not 0 < length <= max_file_bytes:
                skipped += 1
                continue
            if not _claim_case_folded_path(path, seen_files, seen_dirs_folded):
                # File/directory names colliding by case cannot coexist on case-insensitive filesystems; keep the first.
                skipped += 1
                continue
            entries.append((path, sha, length))
            parts = path.split("/")
            dirs.update("/".join(parts[:i]) for i in range(1, len(parts)))
        except (ValueError, UnicodeDecodeError):
            skipped += 1
    return entries, dirs, skipped, scanned


async def materialize_blobs(
    bare_dir: Path,
    snapshot_dir: Path,
    blobs: Mapping[str, str],
    *,
    max_file_bytes: int = 2 * 1024 * 1024,
    processes: set[asyncio.subprocess.Process] | None = None,
) -> None:
    bare_dir = Path(os.path.abspath(bare_dir))
    for path, sha in blobs.items():
        if not _safe_path(path) or not re.fullmatch(r"[0-9a-f]{40,64}", sha):
            raise ValueError("Invalid blob")
    claimed_files: set[str] = set()
    claimed_dirs: set[str] = set()
    for path in blobs:
        if not _claim_case_folded_path(path, claimed_files, claimed_dirs):
            raise ValueError("Case-colliding blob paths")
    root_fd = _open_snapshot(snapshot_dir)
    try:
        if not blobs:
            return
        executable, available = resolve_git_executable()
        if not available or executable is None:
            raise GitTransportError("Git is unavailable")
        # Lazy fetch is blocked by GIT_NO_LAZY_FETCH and protocol.allow=never; the --no-lazy-fetch flag
        # needs Git 2.45, so it is not passed on argv. Running inside the bare repo keeps ambient config out.
        env = _offline_env()
        env["GIT_CEILING_DIRECTORIES"] = os.path.realpath(bare_dir.parent)
        try:
            process = await asyncio.create_subprocess_exec(
                executable,
                "-C",
                str(bare_dir),
                "cat-file",
                "--batch",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=str(bare_dir),
                env=env,
            )
        except OSError:
            raise GitTransportError("Unable to start Git") from None
        if processes is not None:
            processes.add(process)
        try:
            assert process.stdin is not None and process.stdout is not None
            async with asyncio.timeout(90):
                for path, sha in blobs.items():
                    process.stdin.write((sha + "\n").encode("ascii"))
                    await process.stdin.drain()
                    header = await process.stdout.readline()
                    fields = header.split()
                    if len(fields) != 3 or fields[0].decode("ascii", errors="replace") != sha or fields[1] != b"blob":
                        raise GitTransportError("Invalid or missing Git blob")
                    try:
                        size = int(fields[2])
                    except ValueError:
                        raise GitTransportError("Invalid Git blob size") from None
                    if not 0 < size <= max_file_bytes:
                        raise GitTransportError("Blob exceeds size limit")
                    data = await process.stdout.readexactly(size)
                    if await process.stdout.readexactly(1) != b"\n":
                        raise GitTransportError("Invalid Git blob framing")
                    _write_snapshot_file(snapshot_dir, root_fd, path, data)
                process.stdin.close()
                if await process.wait():
                    raise GitTransportError("Git blob extraction failed")
        except BaseException:
            kill_tracked_processes({process})
            await process.wait()
            raise
        finally:
            if processes is not None:
                processes.discard(process)
    finally:
        if root_fd is not None:
            os.close(root_fd)


def _open_snapshot(snapshot_dir: Path) -> int | None:
    absolute = Path(os.path.abspath(snapshot_dir))
    if os.name == "nt":
        current = Path(absolute.anchor)
        for part in absolute.parts[1:]:
            current /= part
            if current.is_symlink():
                raise ValueError("Invalid snapshot path")
            current.mkdir(exist_ok=True)
        return None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(absolute.anchor, flags)
    try:
        for part in absolute.parts[1:]:
            try:
                os.mkdir(part, 0o700, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _write_snapshot_file(root: Path, root_fd: int | None, path: str, data: bytes) -> None:
    parts = path.split("/")
    if root_fd is None:
        current = root
        for part in parts[:-1]:
            current /= part
            if current.is_symlink():
                raise ValueError("Invalid snapshot path")
            current.mkdir(exist_ok=True)
        target = current / parts[-1]
        if target.is_symlink():
            raise ValueError("Invalid snapshot path")
        with target.open("xb") as output:
            output.write(data)
        return
    fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, 0o700, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        file_fd = os.open(parts[-1], flags, 0o600, dir_fd=fd)
        with os.fdopen(file_fd, "wb") as output:
            output.write(data)
    finally:
        os.close(fd)
