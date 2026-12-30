"""Tests for the desktop Git transport."""

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

import psutil
import pytest

import ragtime.desktop_git_transport as transport
from ragtime.desktop_git_transport import (
    GitTransportError,
    build_desktop_git_env,
    fetch_bare_commit,
    inspect_commit_tree,
    list_remote_branches,
    materialize_blobs,
    validate_git_branch,
    validate_git_url,
)


@pytest.mark.parametrize("host", ["bad..host", "-bad.com", "bad-.com", ".bad.com", "bad.com.", "x" * 64 + ".com"])
def test_rejects_malformed_host(host):
    with pytest.raises(ValueError):
        validate_git_url(f"https://{host}/owner/repo")


def test_materialize_rejects_ancestor_symlink(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    link = tmp_path / "link"
    link.symlink_to(actual, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        asyncio.run(materialize_blobs(tmp_path, link / "snapshot", {}))


def test_missing_git():
    with patch.object(transport, "resolve_git_executable", return_value=(None, False)):
        with pytest.raises(GitTransportError, match="unavailable"):
            asyncio.run(list_remote_branches("https://example.com/owner/repo"))


def test_encoded_path_and_token_redacted(tmp_path, monkeypatch):
    secret_path = tmp_path / "private directory"
    token = "secret/token"
    fake = tmp_path / "git"
    encoded_token = quote(token, safe="")
    fake.write_text(f"#!/bin/sh\nprintf '%s' '{quote(str(secret_path))} {encoded_token}' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(fake), True))
    with pytest.raises(GitTransportError) as exc:
        asyncio.run(transport._run([], url="https://example.com/owner/repo", token=token, scrub_paths=(secret_path,)))
    assert quote(str(secret_path)) not in str(exc.value)
    assert quote(token, safe="") not in str(exc.value)


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_and_cancel_stop_process(tmp_path, monkeypatch, cancel):
    fake = tmp_path / "git"
    fake.write_text("#!/bin/sh\nexec /bin/sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(fake), True))
    async def check():
        processes = set()
        task = asyncio.create_task(transport._run(
            [], url="https://example.com/owner/repo", timeout=0.2, processes=processes))
        while not processes:
            await asyncio.sleep(0.01)
        process = next(iter(processes))
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        assert process.returncode is not None
        assert not processes
    asyncio.run(check())


def test_fetch_watchdog_stops_process(tmp_path, monkeypatch):
    fake = tmp_path / "git"
    fake.write_text("#!/bin/sh\nexec /bin/sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(fake), True))
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "HEAD").write_text("ref: refs/heads/main")
    (bare / "large").write_bytes(b"x" * 1024)
    async def check():
        with pytest.raises(GitTransportError, match="size limit"):
            await asyncio.wait_for(fetch_bare_commit(
                bare, "https://example.com/owner/repo", branch="main", max_pack_bytes=100), 3)
    asyncio.run(check())


def test_cancel_kills_descendant(tmp_path, monkeypatch):
    fake = tmp_path / "git"
    fake.write_text("#!/bin/sh\n/bin/sleep 30 &\nwait\n")
    fake.chmod(0o755)
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(fake), True))
    async def check():
        processes = set()
        task = asyncio.create_task(transport._run(
            [], url="https://example.com/owner/repo", processes=processes))
        while not processes:
            await asyncio.sleep(0.01)
        parent = psutil.Process(next(iter(processes)).pid)
        children = []
        for _ in range(100):
            children = parent.children(recursive=True)
            if children:
                break
            await asyncio.sleep(0.01)
        assert children
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _, alive = psutil.wait_procs(children, timeout=1)
        assert all(child.status() == psutil.STATUS_ZOMBIE for child in alive)
    asyncio.run(check())


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_missing_blob_fails_offline(tmp_path):
    bare = tmp_path / "bare"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    with pytest.raises(GitTransportError, match="missing"):
        asyncio.run(materialize_blobs(bare, tmp_path / "snapshot", {"missing.txt": "0" * 40}))


def test_symlink_target_refused(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "target").symlink_to(tmp_path)
    fd = transport._open_snapshot(root)
    try:
        with pytest.raises(OSError):
            transport._write_snapshot_file(root, fd, "target/file.txt", b"unsafe")
    finally:
        if fd is not None:
            os.close(fd)


@pytest.mark.parametrize("url", [
    "ssh://example.com/a/b", "git@example.com:a/b", "file:///tmp/repo",
    "https://user:pass@example.com/a/b", "https://example.com/a/b?q=1",
    "https://example.com/a/b#fragment", "-upload-pack",
])
def test_rejects_invalid_url(url):
    with pytest.raises(ValueError):
        validate_git_url(url)


@pytest.mark.parametrize("branch", ["-foo", "a..b", "foo.lock", "foo bar", "x@{y"])
def test_rejects_invalid_branch(branch):
    with pytest.raises(ValueError):
        validate_git_branch(branch)


def test_hardened_environment():
    env = build_desktop_git_env("https://github.com/owner/repo", "secret")
    config = [(env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"])
              for i in range(int(env["GIT_CONFIG_COUNT"]))]
    assert ("protocol.allow", "never") in config
    assert ("protocol.https.allow", "always") in config
    assert env["GCM_INTERACTIVE"] == "never"
    assert any(key == "http.https://github.com/.extraheader" and value.startswith("Authorization: Basic ")
               for key, value in config)


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_fetch_and_materialize_pinned_commit(tmp_path):
    asyncio.run(_check_fetch_and_materialize(tmp_path))


async def _check_fetch_and_materialize(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    (repo / "file.txt").write_text("first")
    git("add", ".")
    git("commit", "-m", "first")
    expected = git("rev-parse", "HEAD")
    branches, default = await list_remote_branches(str(repo), allow_local_fixture=True)
    assert branches == ["main"]
    assert default == "main"
    bare = tmp_path / "bare"
    branch, commit = await fetch_bare_commit(bare, str(repo), allow_local_fixture=True)
    assert (branch, commit) == ("main", expected)
    (repo / "file.txt").write_text("second")
    git("commit", "-am", "second")
    entries, _, _, _ = await inspect_commit_tree(bare, commit)
    with patch.object(transport.asyncio, "create_subprocess_exec", wraps=asyncio.create_subprocess_exec) as spawn:
        await materialize_blobs(bare, tmp_path / "snapshot", {name: sha for name, sha, _ in entries})
    assert spawn.call_count == 1
    assert "--no-lazy-fetch" not in spawn.call_args.args
    assert "--batch" in spawn.call_args.args
    env = spawn.call_args.kwargs["env"]
    config = [(env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"])
              for i in range(int(env["GIT_CONFIG_COUNT"]))]
    assert env["GIT_NO_LAZY_FETCH"] == "1"
    assert ("protocol.allow", "never") in config
    assert not any(key in {"protocol.https.allow", "protocol.file.allow"} for key, _ in config)
    assert (tmp_path / "snapshot" / "file.txt").read_text() == "first"


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_tree_skips_links_and_oversized_blobs(tmp_path):
    asyncio.run(_check_tree_skips_links(tmp_path))


async def _check_tree_skips_links(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    (repo / "file.txt").write_text("abcd")
    os.symlink("file.txt", repo / "link.txt")
    git("add", ".")
    git("commit", "-m", "first")
    sha = git("rev-parse", "HEAD")
    git("update-index", "--add", "--cacheinfo", f"160000,{sha},submodule")
    git("commit", "-m", "submodule")
    bare = tmp_path / "bare"
    _, commit = await fetch_bare_commit(bare, str(repo), allow_local_fixture=True)
    entries, _, skipped, scanned = await inspect_commit_tree(bare, commit, max_file_bytes=3)
    assert entries == []
    assert skipped == scanned == 3


def _config(env):
    return [(env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"]) for i in range(int(env["GIT_CONFIG_COUNT"]))]


def test_offline_env_blocks_lazy_fetch_without_argv_flag():
    env = transport._offline_env()
    config = _config(env)
    assert env["GIT_NO_LAZY_FETCH"] == "1"
    assert ("protocol.allow", "never") in config
    assert not any(key in {"protocol.https.allow", "protocol.file.allow"} for key, _ in config)


@pytest.mark.parametrize("token", [None, "secret"])
def test_env_scopes_redirect_and_credential_config_to_origin(token):
    env = build_desktop_git_env("https://github.com/owner/repo", token)
    config = _config(env)
    assert ("http.https://github.com/.followRedirects", "false") in config
    assert ("credential.https://github.com/.helper", "") in config
    assert env["GIT_ATTR_NOSYSTEM"] == "1"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert ("http.https://github.com/.followRedirects", "false") in config
    assert ("credential.https://github.com/.helper", "") in config
    assert ("http.https://github.com/owner/repo.followRedirects", "false") in config
    assert ("credential.https://github.com/owner/repo.helper", "") in config


def test_windows_env_disables_system_config_and_pins_ca_bundle(tmp_path, monkeypatch):
    git_root = tmp_path / "Git"
    git_exe = git_root / "cmd" / "git.exe"
    ca_bundle = git_root / "mingw64" / "etc" / "ssl" / "certs" / "ca-bundle.crt"
    ca_bundle.parent.mkdir(parents=True)
    ca_bundle.write_text("certificate bundle")
    monkeypatch.setattr(transport.os, "name", "nt")
    # pathlib picks its Windows flavour from os.name; keep the host's concrete Path class for the simulation.
    monkeypatch.setattr(transport, "Path", type(tmp_path))
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(git_exe), True))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    env = build_desktop_git_env("https://github.com/owner/repo", "secret")
    config = _config(env)
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_ATTR_NOSYSTEM"] == "1"
    assert ("http.sslCAInfo", str(ca_bundle)) in config
    assert not any(key == "http.sslBackend" for key, _ in config)
    assert ("http.sslVerify", "true") in config
    assert ("http.https://github.com/.followRedirects", "false") in config
    assert ("credential.https://github.com/.helper", "") in config
    assert ("http.https://github.com/owner/repo.followRedirects", "false") in config
    assert ("credential.https://github.com/owner/repo.helper", "") in config


def test_windows_env_falls_back_to_schannel_without_ca_bundle(tmp_path, monkeypatch):
    git_exe = tmp_path / "Git" / "cmd" / "git.exe"
    monkeypatch.setattr(transport.os, "name", "nt")
    monkeypatch.setattr(transport, "Path", type(tmp_path))
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(git_exe), True))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    config = _config(build_desktop_git_env("https://github.com/owner/repo"))
    assert ("http.sslBackend", "schannel") in config
    assert not any(key == "http.sslCAInfo" for key, _ in config)
    assert ("http.sslVerify", "true") in config


def test_windows_env_respects_explicit_cert_overrides(tmp_path, monkeypatch):
    git_exe = tmp_path / "Git" / "cmd" / "git.exe"
    monkeypatch.setattr(transport.os, "name", "nt")
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(git_exe), True))
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "custom.pem"))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    config = _config(build_desktop_git_env("https://github.com/owner/repo"))
    assert not any(key in {"http.sslBackend", "http.sslCAInfo"} for key, _ in config)


def test_list_remote_branches_runs_outside_ambient_repo(tmp_path, monkeypatch):
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    record = tmp_path / "cwd.txt"
    fake = tmp_path / "git"
    fake.write_text(f"#!/bin/sh\npwd -P > '{record}'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(transport, "resolve_git_executable", lambda: (str(fake), True))
    monkeypatch.chdir(ambient)
    assert asyncio.run(list_remote_branches("https://example.com/owner/repo")) == ([], None)
    used = Path(record.read_text().strip())
    assert ambient.resolve() not in [used, *used.parents]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_ambient_repository_config_is_ignored(tmp_path, monkeypatch):
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    subprocess.run(["git", "init", str(ambient)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(ambient), "config", "url.https://example.invalid/.insteadOf",
                    "https://example.com/"], check=True)
    subprocess.run(["git", "-C", str(ambient), "config", "http.https://example.com/.followRedirects", "true"],
                   check=True)
    monkeypatch.chdir(ambient)
    output = asyncio.run(transport._run(["config", "--list", "--show-origin"],
                                        url="https://example.com/owner/repo")).decode()
    assert "insteadof" not in output.lower()
    assert "file:" not in output


@pytest.mark.parametrize("path", ["CON.md", "aux.txt", "bad. ", "docs/nul", "COM1.log", "LPT9", "a?b", "a<b",
                                  "tab\tname", "trailing."])
def test_safe_path_rejects_windows_unsafe_names(path):
    assert not transport._safe_path(path)


def test_safe_path_accepts_portable_names():
    assert transport._safe_path("docs/Guide.md")
    assert transport._safe_path("console.md")


def test_materialize_rejects_case_colliding_blobs(tmp_path):
    sha = "0" * 40
    with pytest.raises(ValueError, match="Case-colliding"):
        asyncio.run(materialize_blobs(tmp_path, tmp_path / "snapshot", {"Guide.md": sha, "guide.md": sha}))


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_tree_skips_windows_unsafe_and_case_colliding_paths(tmp_path):
    asyncio.run(_check_windows_unsafe_tree(tmp_path))


async def _check_windows_unsafe_tree(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    # Index entries are added via hash-object/update-index so case-colliding names coexist on macOS/Windows too.
    for name in ("CON.md", "aux.txt", "bad. ", "Guide.md", "guide.md"):
        sha = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=name.encode(),
                             capture_output=True, check=True).stdout.decode().strip()
        git("update-index", "--add", "--cacheinfo", f"100644,{sha},{name}")
    git("commit", "-m", "names")
    bare = tmp_path / "bare"
    _, commit = await fetch_bare_commit(bare, str(repo), allow_local_fixture=True)
    entries, _, skipped, scanned = await inspect_commit_tree(bare, commit)
    assert [path for path, _, _ in entries] == ["Guide.md"]
    assert (skipped, scanned) == (4, 5)
    await materialize_blobs(bare, tmp_path / "snapshot", {name: sha for name, sha, _ in entries})
    assert (tmp_path / "snapshot" / "Guide.md").exists()


def test_materialize_rejects_file_directory_case_collisions(tmp_path):
    sha1, sha2 = "0" * 40, "1" * 40
    with pytest.raises(ValueError, match="Case-colliding"):
        asyncio.run(materialize_blobs(tmp_path, tmp_path / "snapshot", {"Docs.md": sha1, "docs.md/note.txt": sha2}))
    with pytest.raises(ValueError, match="Case-colliding"):
        asyncio.run(materialize_blobs(tmp_path, tmp_path / "snapshot", {"docs.md/note.txt": sha2, "Docs.md": sha1}))


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
@pytest.mark.parametrize(("names", "kept"), [
    (("Docs.md", "docs.md/note.txt"), "Docs.md"),
    (("Zdir/note.txt", "zdir"), "Zdir/note.txt"),
])
def test_tree_keeps_first_file_directory_case_collision(tmp_path, names, kept):
    asyncio.run(_check_file_directory_collision(tmp_path, names, kept))


async def _check_file_directory_collision(tmp_path, names, kept):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    # Added via update-index so case-colliding file and directory names coexist in the index on macOS too.
    for name in names:
        sha = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=f"{name}\n".encode(),
                             capture_output=True, check=True).stdout.decode().strip()
        git("update-index", "--add", "--cacheinfo", f"100644,{sha},{name}")
    git("commit", "-m", "collision")
    bare = tmp_path / "bare"
    _, commit = await fetch_bare_commit(bare, str(repo), allow_local_fixture=True)
    entries, _, skipped, scanned = await inspect_commit_tree(bare, commit)
    assert [path for path, _, _ in entries] == [kept]
    assert (skipped, scanned) == (1, 2)
    await materialize_blobs(bare, tmp_path / "snapshot", {name: sha for name, sha, _ in entries})
    assert (tmp_path / "snapshot" / kept).is_file()


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_error_scrubs_local_path(tmp_path):
    async def check():
        missing_repo = tmp_path / "private"
        missing_repo.mkdir()
        with pytest.raises(GitTransportError) as exc:
            await list_remote_branches(str(missing_repo), allow_local_fixture=True, scrub_paths=(tmp_path,))
        assert str(tmp_path) not in str(exc.value)
    asyncio.run(check())
