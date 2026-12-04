import asyncio
import hashlib
import os
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException

from ragtime.core.runtime_manager_client import RuntimeSessionStale
from ragtime.userspace.development_file_authority import FileAuthority, pinned_file_authority, saved_file_authority
from ragtime.userspace.models import UpsertWorkspaceFileRequest
from ragtime.userspace.runtime_service import userspace_runtime_service
from ragtime.userspace.service import userspace_service


@pytest.mark.parametrize("authority", [saved_file_authority("w"), FileAuthority("w", "worker")])
@pytest.mark.parametrize("ignore_content", [None, "# custom ignore\n"])
def test_scoped_snapshot_staging_excludes_default_dirs_and_mounts(tmp_path, authority, ignore_content):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    files = [
        "node_modules/root.js",
        "nested/node_modules/nested.js",
        "dist/root.js",
        "nested/dist/nested.js",
        "__pycache__/root.pyc",
        "nested/__pycache__/nested.pyc",
        "mount[1]/secret",
        "mount1/keep",
        "other/keep",
        "source.txt",
    ]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    ignore = tmp_path / ".gitignore"
    if ignore_content is not None:
        ignore.write_text(ignore_content)

    async def run_git(_workspace, args, check=True):
        result = subprocess.run(["git", *args], cwd=tmp_path, capture_output=True, text=True, check=check)
        return SimpleNamespace(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)

    async def stage():
        with (
            pinned_file_authority(authority),
            mock.patch.object(userspace_service, "_list_workspace_mount_target_repo_paths", new=mock.AsyncMock(return_value=["mount[1]"])),
            mock.patch.object(userspace_service, "_run_git", side_effect=run_git),
        ):
            await userspace_service._stage_workspace_snapshot_files("w")

    asyncio.run(stage())
    tracked = subprocess.run(["git", "ls-files"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.splitlines()
    assert set(tracked) == {"source.txt", "mount1/keep", "other/keep"} | ({".gitignore"} if ignore_content is not None else set())
    assert ignore.read_text() == ignore_content if ignore_content is not None else not ignore.exists()


@pytest.mark.parametrize(
    "authority,initialized", [(saved_file_authority("w"), True), (saved_file_authority("w"), False), (FileAuthority("w", "worker"), False)]
)
def test_scoped_git_initializes_without_refreshing_gitignore(tmp_path, authority, initialized):
    async def check():
        result = SimpleNamespace(returncode=1)
        git_dir = tmp_path / "saved" / ".git"
        if initialized:
            git_dir.mkdir(parents=True)
        with (
            pinned_file_authority(authority),
            mock.patch.object(userspace_service, "_workspace_files_dir", return_value=tmp_path / "saved"),
            mock.patch.object(userspace_service, "_workspace_git_dir", return_value=git_dir),
            mock.patch.object(userspace_service, "_run_git", new=mock.AsyncMock(return_value=result)) as git,
            mock.patch.object(userspace_service, "_ensure_workspace_git_identity", new=mock.AsyncMock()) as identity,
            mock.patch.object(userspace_service, "_ensure_active_workspace_gitignore", new=mock.AsyncMock()) as active_ignore,
            mock.patch.object(userspace_service, "_ensure_workspace_gitignore") as saved_ignore,
        ):
            await userspace_service._ensure_workspace_git_repo("w")
            if initialized:
                git.assert_not_awaited()
                identity.assert_awaited_once_with("w")
            else:
                git.assert_any_await("w", ["init"])
                identity.assert_awaited_once_with("w")
            active_ignore.assert_not_awaited()
            saved_ignore.assert_not_called()
            assert (tmp_path / "saved").exists() == authority.is_saved

    asyncio.run(check())


def test_unscoped_git_still_refreshes_gitignore():
    async def check():
        with (
            mock.patch.object(userspace_service, "_ensure_active_workspace_gitignore", new=mock.AsyncMock(return_value=True)) as active_ignore,
            mock.patch.object(userspace_service, "_run_git", new=mock.AsyncMock(return_value=SimpleNamespace(returncode=0))),
            mock.patch.object(userspace_service, "_ensure_workspace_git_identity", new=mock.AsyncMock()),
        ):
            await userspace_service._ensure_workspace_git_repo("w")
            active_ignore.assert_awaited_once_with("w")

    asyncio.run(check())


@pytest.mark.parametrize("role", ["owner", "admin", "global_admin", "denied"])
@pytest.mark.parametrize("pin", ["saved", "live", "other", "none"])
def test_access_scoped_skips_bootstrap_but_preserves_permissions(role, pin):
    async def check():
        workspace = SimpleNamespace(ownerUserId="u" if role == "owner" else "other", members=[])
        db = SimpleNamespace(
            workspace=SimpleNamespace(find_unique=mock.AsyncMock(return_value=workspace)),
            user=SimpleNamespace(find_unique=mock.AsyncMock(return_value=SimpleNamespace(role="admin" if role == "global_admin" else "user"))),
        )
        authority = saved_file_authority("other" if pin == "other" else "w") if pin != "live" else FileAuthority("w", "worker")
        context = pinned_file_authority(authority) if pin != "none" else mock.MagicMock()
        with (
            context,
            mock.patch("ragtime.userspace.service.get_db", new=mock.AsyncMock(return_value=db)),
            mock.patch.object(userspace_service, "_sync_runtime_bootstrap_config") as bootstrap,
            mock.patch.object(userspace_service, "_workspace_from_record", return_value=workspace),
        ):
            if role == "denied":
                with pytest.raises(HTTPException) as error:
                    await userspace_service._enforce_workspace_access("w", "u", required_role="editor")
                assert error.value.status_code == 404
                bootstrap.assert_not_called()
            else:
                assert await userspace_service._enforce_workspace_access("w", "u", required_role="editor", is_admin=role == "admin") is workspace
                assert bootstrap.call_count == (1 if pin in {"none", "other"} else 0)

    asyncio.run(check())


def test_saved_read_preserves_raw_line_endings(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"a\r\nb\rc\n")
    assert userspace_service._read_workspace_file_sync(path)[3] == "a\r\nb\rc\n"


def test_saved_move_checks_raw_hash_and_preserves_sidecar(tmp_path):
    asyncio.run(_check_saved_move(tmp_path))


async def _check_saved_move(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"a\r\n")
    (tmp_path / "source.txt.artifact.json").write_text("{}")

    async def resolve(_workspace, path):
        return tmp_path / path, False

    with (
        mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
        mock.patch.object(userspace_service, "_workspace_files_dir", return_value=tmp_path),
        mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path_with_provenance", new=mock.AsyncMock(side_effect=resolve)),
        mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_touch_workspace", new=mock.AsyncMock()),
        mock.patch.object(userspace_service, "_mark_workspace_code_index_dirty", new=mock.AsyncMock()),
        mock.patch.object(userspace_runtime_service, "move_active_workspace_file_internal", new=mock.AsyncMock(return_value=False)),
    ):
        with pytest.raises(HTTPException) as error:
            await userspace_service.move_workspace_file(
                "w", "source.txt", "target.txt", "u", expected_content_hash=hashlib.sha256(b"a\n").hexdigest(), require_content_hash=True
            )
        assert error.value.status_code == 409
        target = tmp_path / "target.txt"
        target.write_bytes(b"existing")
        with pytest.raises(HTTPException) as error:
            await userspace_service.move_workspace_file(
                "w", "source.txt", "target.txt", "u", expected_content_hash=hashlib.sha256(b"a\r\n").hexdigest(), require_content_hash=True
            )
        assert error.value.status_code == 409
        assert target.read_bytes() == b"existing"
        target.unlink()
        await userspace_service.move_workspace_file(
            "w", "source.txt", "target.txt", "u", expected_content_hash=hashlib.sha256(b"a\r\n").hexdigest(), require_content_hash=True
        )
    assert (tmp_path / "target.txt").read_bytes() == b"a\r\n"
    assert (tmp_path / "target.txt.artifact.json").exists()


def test_active_move_cas_passes_hash_to_runtime():
    async def check():
        with (
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
            mock.patch.object(userspace_runtime_service, "move_active_workspace_file_internal", new=mock.AsyncMock(return_value=True)) as move,
            mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_touch_workspace", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_mark_workspace_code_index_dirty", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path_with_provenance", new=mock.AsyncMock()) as resolve,
        ):
            await userspace_service.move_workspace_file("w", "a", "b", "u", expected_content_hash="hash", require_content_hash=True)
            move.assert_awaited_once_with("w", "a", "b", expected_content_hash="hash", require_content_hash=True)
            resolve.assert_not_awaited()

    asyncio.run(check())


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeSessionStale("worker"),
        HTTPException(status_code=409, detail={"code": "workspace_authority_changed"}),
        HTTPException(status_code=409, detail="unclassified conflict"),
    ],
)
def test_gitignore_does_not_retry_stale_or_unclassified_conflicts(failure):
    async def check():
        with (
            mock.patch.object(userspace_runtime_service, "read_active_workspace_file_internal", new=mock.AsyncMock(return_value={"exists": False})) as read,
            mock.patch.object(userspace_runtime_service, "write_active_workspace_file_internal", new=mock.AsyncMock(side_effect=failure)) as write,
        ):
            with pytest.raises(HTTPException) as error:
                await userspace_service._ensure_active_workspace_gitignore("w")
            assert error.value is failure
            assert read.await_count == 1
            assert write.await_count == 1

    asyncio.run(check())


def test_gitignore_retries_explicit_hash_conflict_once():
    async def check():
        conflict = HTTPException(status_code=409, detail={"code": "content_hash_conflict"})
        with (
            mock.patch.object(userspace_runtime_service, "read_active_workspace_file_internal", new=mock.AsyncMock(return_value={"exists": False})) as read,
            mock.patch.object(userspace_runtime_service, "write_active_workspace_file_internal", new=mock.AsyncMock(side_effect=[conflict, {}])) as write,
        ):
            assert await userspace_service._ensure_active_workspace_gitignore("w")
            assert read.await_count == 2
            assert write.await_count == 2

    asyncio.run(check())


@pytest.mark.parametrize("operation", ["upsert", "delete"])
def test_durable_mutation_cas_uses_raw_bytes(tmp_path, operation):
    async def check():
        source = tmp_path / "source.txt"
        source.write_bytes(b"a\r\n")
        with (
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
            mock.patch.object(userspace_service, "_workspace_files_dir", return_value=tmp_path),
            mock.patch.object(userspace_service, "_workspace_dir", return_value=tmp_path.parent),
            mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path_with_provenance", new=mock.AsyncMock(return_value=(source, False))),
            mock.patch.object(userspace_service, "_resolve_effective_workspace_tool_ids", new=mock.AsyncMock(return_value=[])),
            mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_touch_workspace", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_mark_workspace_code_index_dirty", new=mock.AsyncMock()),
            mock.patch.object(userspace_runtime_service, "write_active_workspace_file_internal", new=mock.AsyncMock(return_value=None)),
            mock.patch.object(userspace_runtime_service, "delete_active_workspace_file_internal", new=mock.AsyncMock(return_value=False)),
        ):

            async def mutate(digest):
                if operation == "upsert":
                    return await userspace_service.upsert_workspace_file(
                        "w", "source.txt", UpsertWorkspaceFileRequest(content="new"), "u", expected_content_hash=digest, require_content_hash=True
                    )
                return await userspace_service.delete_workspace_file("w", "source.txt", "u", expected_content_hash=digest, require_content_hash=True)

            with pytest.raises(HTTPException) as error:
                await mutate(hashlib.sha256(b"a\n").hexdigest())
            assert error.value.status_code == 409
            assert source.read_bytes() == b"a\r\n"
            await mutate(hashlib.sha256(b"a\r\n").hexdigest())
            if operation == "upsert":
                assert source.read_bytes() == b"new"
            else:
                assert not source.exists()

    asyncio.run(check())


def test_move_waits_for_destination_lock(tmp_path):
    async def check():
        source = tmp_path / "a.txt"
        source.write_bytes(b"source")
        resolved = asyncio.Event()

        async def resolve(_workspace, path):
            if path == "b.txt":
                resolved.set()
            return tmp_path / path, False

        destination_lock = await userspace_service._get_workspace_file_mutation_lock("lock-test", "b.txt")
        with (
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
            mock.patch.object(userspace_service, "_workspace_files_dir", return_value=tmp_path),
            mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path_with_provenance", new=mock.AsyncMock(side_effect=resolve)),
            mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_touch_workspace", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_mark_workspace_code_index_dirty", new=mock.AsyncMock()),
            mock.patch.object(userspace_runtime_service, "move_active_workspace_file_internal", new=mock.AsyncMock(return_value=False)),
        ):
            await destination_lock.acquire()
            try:
                task = asyncio.create_task(
                    userspace_service.move_workspace_file(
                        "lock-test", "a.txt", "b.txt", "u", expected_content_hash=hashlib.sha256(b"source").hexdigest(), require_content_hash=True
                    )
                )
                await asyncio.wait_for(resolved.wait(), timeout=1)
                assert not task.done()
                assert source.exists()
            finally:
                destination_lock.release()
            await asyncio.wait_for(task, timeout=1)
        assert (tmp_path / "b.txt").read_bytes() == b"source"

    asyncio.run(check())


def test_observation_without_git_rejects_nonregular_and_symlinks(tmp_path):
    async def check():
        (tmp_path / "directory").mkdir()
        (tmp_path / "text").write_bytes(b"ok\r\n")
        (tmp_path / "alias").symlink_to(tmp_path / "text")
        (tmp_path / "dirlink").symlink_to(tmp_path / "directory")
        os.mkfifo(tmp_path / "fifo")
        with (
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()) as git,
            mock.patch.object(userspace_service, "_workspace_files_dir", return_value=tmp_path),
            mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
            mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path", new=mock.AsyncMock(side_effect=lambda _w, p: (tmp_path / p).resolve())),
            mock.patch.object(userspace_runtime_service, "read_active_workspace_file_internal", new=mock.AsyncMock(return_value=None)),
        ):
            read = userspace_service.get_workspace_file
            assert (await read("w", "text", "u", initialize_git=False)).content == "ok\r\n"
            with pytest.raises(HTTPException) as absent:
                await read("w", "missing", "u", initialize_git=False)
            assert absent.value.status_code == 404
            for path in ("directory", "fifo", "alias", "dirlink/missing", "directory/../text"):
                with pytest.raises(HTTPException) as error:
                    await read("w", path, "u", initialize_git=False)
                assert error.value.status_code != 404
            git.assert_not_awaited()

    asyncio.run(check())


def test_list_without_git_initialization():
    async def check():
        with (
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()) as git,
            mock.patch.object(userspace_runtime_service, "has_active_workspace_session", new=mock.AsyncMock(return_value=True)),
            mock.patch.object(userspace_runtime_service, "list_workspace_files_internal", new=mock.AsyncMock(return_value=[])),
            mock.patch.object(userspace_service, "_list_disabled_workspace_mount_target_repo_paths", new=mock.AsyncMock(return_value=[])),
        ):
            assert await userspace_service.list_workspace_files("w", "u", include_dirs=True, initialize_git=False) == []
            git.assert_not_awaited()

    asyncio.run(check())


def test_observation_without_git_uses_active_worker():
    async def check():
        with (
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()) as git,
            mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
            mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path", new=mock.AsyncMock()) as resolve,
            mock.patch.object(
                userspace_runtime_service, "read_active_workspace_file_internal", new=mock.AsyncMock(return_value={"exists": True, "content": "active\r\n"})
            ),
        ):
            result = await userspace_service.get_workspace_file("w", "a.txt", "u", initialize_git=False)
            assert result.content == "active\r\n"
            git.assert_not_awaited()
            resolve.assert_not_awaited()

    asyncio.run(check())
