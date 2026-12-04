import asyncio
import errno
import hashlib
import os
import subprocess
import sys
import textwrap
import threading
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import pytest
from fastapi import HTTPException

from ragtime.userspace import workspace_file_locks
from ragtime.userspace.development_changesets import _failure_outcome
from ragtime.userspace.models import UpsertWorkspaceFileRequest
from ragtime.userspace.runtime_service import userspace_runtime_service
from ragtime.userspace.service import userspace_service

_LOCKED_MUTATION_SCRIPT = """
import asyncio, sys
from pathlib import Path
from ragtime.userspace import workspace_file_locks

root = Path(sys.argv[1])
workspace_file_locks.settings.index_data_path = str(root)
target = root / "workspace" / "files" / "file.txt"
async def run():
    async with workspace_file_locks.saved_path_locks(sys.argv[2], ["file.txt"]):
        print("locked", flush=True)
        if not await asyncio.to_thread(sys.stdin.readline):
            raise RuntimeError("release signal missing")
        target.write_text("child")
asyncio.run(run())
"""


def _run_cross_process_upsert(tmp_path, monkeypatch, *, initial, expected_hash, guarded):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    target = files / "file.txt"
    if initial is not None:
        target.write_text(initial)
    workspace_id = tmp_path.name
    process = subprocess.Popen(
        [sys.executable, "-c", _LOCKED_MUTATION_SCRIPT, str(tmp_path), workspace_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    async def check():
        attempted = asyncio.Event()
        read_contents = []
        write_started = threading.Event()
        original_locks = workspace_file_locks.saved_path_locks
        original_read = Path.read_bytes
        original_write = userspace_service._write_workspace_file_sync

        @asynccontextmanager
        async def observed_locks(*args):
            attempted.set()
            async with original_locks(*args):
                yield

        def observed_read(path):
            content = original_read(path)
            if path == target:
                read_contents.append(content)
            return content

        def observed_write(*args):
            write_started.set()
            return original_write(*args)

        assert process.stdout is not None
        assert await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), timeout=10) == "locked\n"
        with (
            stack,
            mock.patch.object(workspace_file_locks, "saved_path_locks", observed_locks),
            mock.patch.object(Path, "read_bytes", observed_read),
            mock.patch.object(userspace_service, "_write_workspace_file_sync", side_effect=observed_write),
        ):
            task = asyncio.create_task(
                userspace_service.upsert_workspace_file(
                    workspace_id,
                    "file.txt",
                    UpsertWorkspaceFileRequest(content="parent"),
                    "u",
                    require_content_hash=guarded,
                    expected_content_hash=expected_hash,
                )
            )
            try:
                await asyncio.wait_for(attempted.wait(), timeout=5)
                await asyncio.sleep(0.1)
                assert not task.done()
                assert not read_contents
                assert not write_started.is_set()
                assert target.read_text() == initial if initial is not None else not target.exists()
                assert process.stdin is not None
                process.stdin.write("\n")
                process.stdin.flush()
                assert await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=10) == 0
                if guarded:
                    with pytest.raises(HTTPException) as error:
                        await task
                    expected_code = "already_exists" if initial is None else "content_hash_conflict"
                    assert cast(dict[str, str], error.value.detail)["code"] == expected_code
                    assert target.read_text() == "child"
                else:
                    await task
                    assert read_contents == [b"child"]
                    assert target.read_text() == "parent"
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(check())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


def test_cross_process_create_has_one_winner(tmp_path, monkeypatch):
    _run_cross_process_upsert(tmp_path, monkeypatch, initial=None, expected_hash=None, guarded=True)


def test_cross_process_update_has_one_winner(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"base").hexdigest()
    _run_cross_process_upsert(tmp_path, monkeypatch, initial="base", expected_hash=digest, guarded=True)


def test_ordinary_writer_cannot_enter_cas_window_of_guarded_writer(tmp_path, monkeypatch):
    _run_cross_process_upsert(tmp_path, monkeypatch, initial="base", expected_hash=None, guarded=False)


def test_saved_path_lock_serializes_case_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))

    async def check():
        entered = asyncio.Event()
        async with workspace_file_locks.saved_path_locks("workspace", ["File.txt"]):

            async def acquire():
                async with workspace_file_locks.saved_path_locks("workspace", ["file.TXT"]):
                    entered.set()

            task = asyncio.create_task(acquire())
            await asyncio.sleep(0.05)
            assert not entered.is_set()
        await task
        assert entered.is_set()

    asyncio.run(check())
    lock_files = list((tmp_path / "_userspace" / "file-locks").rglob("*.lock"))
    assert len(lock_files) == 1
    assert lock_files[0].stat().st_mode & 0o777 == 0o600
    assert lock_files[0].parent.stat().st_mode & 0o777 == 0o700


def test_saved_path_lock_serializes_dot_and_slash_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))

    async def check():
        entered = asyncio.Event()
        async with workspace_file_locks.saved_path_locks("workspace", ["dir/item.txt"]):

            async def acquire():
                async with workspace_file_locks.saved_path_locks("workspace", ["dir//./item.txt"]):
                    entered.set()

            task = asyncio.create_task(acquire())
            await asyncio.sleep(0.05)
            assert not entered.is_set()
        await task

    asyncio.run(check())


def test_lock_descriptors_are_closed_when_idle(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))

    async def check():
        async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
            assert workspace_file_locks._descriptors
        assert not workspace_file_locks._descriptors

    asyncio.run(check())


def test_cancellation_at_lock_handoff_never_enters(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))

    async def check():
        entered = False

        async def waiter():
            nonlocal entered
            async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
                entered = True

        async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
            task = asyncio.create_task(waiter())
            await asyncio.sleep(0)
            asyncio.get_running_loop().call_soon(task.cancel)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not entered

    asyncio.run(check())


def test_cancelled_waiter_releases_partial_lock_set(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    paths = sorted(("a", "b", "c", "d"), key=workspace_file_locks._path_shard)
    first, last = paths[0], paths[-1]
    assert workspace_file_locks._path_shard(first) != workspace_file_locks._path_shard(last)

    async def check():
        async def waiter():
            async with workspace_file_locks.saved_path_locks("workspace", [first, last]):
                raise AssertionError("cancelled waiter entered")

        async with workspace_file_locks.saved_path_locks("workspace", [last]):
            task = asyncio.create_task(waiter())
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            async with workspace_file_locks.saved_path_locks("workspace", [first]):
                pass

    asyncio.run(check())


def test_saved_path_lock_times_out_against_another_process(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    monkeypatch.setattr(workspace_file_locks, "LOCK_TIMEOUT_SECONDS", 0.1)
    script = textwrap.dedent(
        """
        import asyncio
        import sys
        from ragtime.userspace import workspace_file_locks
        workspace_file_locks.settings.index_data_path = sys.argv[1]
        async def main():
            async with workspace_file_locks.saved_path_locks("workspace", ["file.txt"]):
                print("locked", flush=True)
                await asyncio.to_thread(sys.stdin.readline)
        asyncio.run(main())
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"

        async def acquire():
            async with workspace_file_locks.saved_path_locks("workspace", ["FILE.txt"]):
                pass

        with pytest.raises(HTTPException) as error:
            asyncio.run(acquire())
        assert error.value.status_code == 503
        assert cast(dict[str, str], error.value.detail)["code"] == "workspace_busy"
    finally:
        if process.stdin is not None:
            process.stdin.close()
        process.wait(timeout=10)


def test_cancelled_lock_holder_releases_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))

    async def check():
        entered = asyncio.Event()

        async def hold():
            async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
                entered.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(hold())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
            pass

    asyncio.run(check())


def test_cancelled_io_holds_lock_until_worker_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    started = threading.Event()
    finish = threading.Event()

    async def check():
        async def write():
            async with workspace_file_locks.saved_path_locks("workspace", ["file"]):

                def blocking():
                    started.set()
                    finish.wait()

                await workspace_file_locks.run_locked_io(blocking)

        task = asyncio.create_task(write())
        await asyncio.to_thread(started.wait)
        task.cancel()
        task.cancel()
        entered = asyncio.Event()

        async def acquire():
            async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
                entered.set()

        waiter = asyncio.create_task(acquire())
        await asyncio.sleep(0.05)
        assert not entered.is_set()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await waiter
        assert entered.is_set()

    asyncio.run(check())


def test_saved_path_lock_serializes_event_loops_in_different_threads(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()

    async def first():
        async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
            first_entered.set()
            await asyncio.to_thread(release_first.wait)

    async def second():
        async with workspace_file_locks.saved_path_locks("workspace", ["file"]):
            second_entered.set()

    first_thread = threading.Thread(target=lambda: asyncio.run(first()))
    second_thread = threading.Thread(target=lambda: asyncio.run(second()))
    first_thread.start()
    try:
        assert first_entered.wait(5)
        second_thread.start()
        assert not second_entered.wait(0.2)
    finally:
        release_first.set()
        first_thread.join(5)
        second_thread.join(5)
    assert second_entered.is_set()


def test_atomic_write_preserves_mode_and_uses_sibling_temp(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    target = files / "file"
    target.write_text("old")
    target.chmod(0o751)
    workspace_file_locks.atomic_write(target, tmp_path / "tmp", "new", create_only=False)
    assert target.read_text() == "new"
    assert target.stat().st_mode & 0o777 == 0o751
    assert list(files.iterdir()) == [target]
    assert not list((tmp_path / "tmp").iterdir())


def test_atomic_create_never_replaces_existing_file(tmp_path):
    target = tmp_path / "files" / "file"
    target.parent.mkdir()
    target.write_text("existing")
    with pytest.raises(FileExistsError):
        workspace_file_locks.atomic_write(target, tmp_path / "tmp", "new", create_only=True)
    assert target.read_text() == "existing"


def test_atomic_create_falls_back_when_links_are_unsupported(tmp_path, monkeypatch):
    target = tmp_path / "files" / "file"

    def unsupported(*_args):
        raise OSError(errno.EOPNOTSUPP, "unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    workspace_file_locks.atomic_write(target, tmp_path / "tmp", "new", create_only=True)
    assert target.read_text() == "new"
    with pytest.raises(FileExistsError):
        workspace_file_locks.atomic_write(target, tmp_path / "tmp", "other", create_only=True)
    assert target.read_text() == "new"


def test_move_does_not_replace_target_created_during_link(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_text("source")
    real_link = os.link

    def competing_link(src, dst):
        target.write_text("other")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(FileExistsError):
        userspace_service._move_workspace_file_sync(source, target, True)
    assert source.read_text() == "source"
    assert target.read_text() == "other"


def test_move_rolls_back_data_link_if_sidecar_link_fails(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_text("source")
    source.with_suffix(".artifact.json").write_text("{}")
    real_link = os.link

    def competing_sidecar(src, dst):
        if dst == target.with_suffix(".artifact.json"):
            dst.write_text("other")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", competing_sidecar)
    with pytest.raises(FileExistsError):
        userspace_service._move_workspace_file_sync(source, target, True)
    assert source.read_text() == "source"
    assert not target.exists()


def test_move_rollback_keeps_target_replaced_by_another_writer(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_text("source")
    source.with_suffix(".artifact.json").write_text("{}")
    real_link = os.link

    def replacing_sidecar(src, dst):
        if dst == target.with_suffix(".artifact.json"):
            target.unlink()
            target.write_text("other")
            raise FileExistsError(str(dst))
        real_link(src, dst)

    monkeypatch.setattr(os, "link", replacing_sidecar)
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        userspace_service._move_workspace_file_sync(source, target, True)
    assert target.read_text() == "other"
    assert source.read_text() == "source"


def test_move_rollback_removes_link_if_source_is_replaced(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_text("source")
    source.with_suffix(".artifact.json").write_text("{}")
    real_link = os.link

    def replacing_source(src, dst):
        if dst == target.with_suffix(".artifact.json"):
            source.unlink()
            source.write_text("replacement")
            raise FileExistsError(str(dst))
        real_link(src, dst)

    monkeypatch.setattr(os, "link", replacing_source)
    with pytest.raises(FileExistsError):
        userspace_service._move_workspace_file_sync(source, target, True)
    assert not target.exists()
    assert source.read_text() == "replacement"


def test_move_never_adopts_target_replaced_at_link_boundary(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_text("source")
    source.with_suffix(".artifact.json").write_text("{}")
    real_link = os.link

    def replace_immediately(src, dst):
        if dst == target.with_suffix(".artifact.json"):
            raise FileExistsError(str(dst))
        real_link(src, dst)
        if dst == target:
            target.unlink()
            target.write_text("other")

    monkeypatch.setattr(os, "link", replace_immediately)
    with pytest.raises(RuntimeError) as error:
        userspace_service._move_workspace_file_sync(source, target, True)
    assert _failure_outcome(error.value) == ("unknown", "outcome_unknown")
    assert target.read_text() == "other"
    assert source.read_text() == "source"
    assert not target.with_suffix(".artifact.json").exists()


@pytest.mark.parametrize("alias", ["dashboard/./main.ts", "dashboard//main.ts", "dashboard/alias.ts", "dashboard/./MAIN.ts"])
def test_saved_dashboard_entrypoint_alias_is_rejected(tmp_path, monkeypatch, alias):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    entrypoint = files / "dashboard" / "main.ts"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("old")
    (entrypoint.parent / "alias.ts").symlink_to(entrypoint)

    async def check():
        with stack, pytest.raises(HTTPException) as error:
            await userspace_service.upsert_workspace_file(tmp_path.name, alias, UpsertWorkspaceFileRequest(content="new"), "u")
        assert error.value.status_code == 409
        assert cast(dict[str, str], error.value.detail)["code"] == "entrypoint_overlap"

    asyncio.run(check())
    assert entrypoint.read_text() == "old"


def test_saved_canonical_dashboard_entrypoint_remains_writable(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    entrypoint = files / "dashboard" / "main.ts"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("old")

    async def check():
        with stack:
            await userspace_service.upsert_workspace_file(tmp_path.name, "dashboard/main.ts", UpsertWorkspaceFileRequest(content="new"), "u")

    asyncio.run(check())
    assert entrypoint.read_text() == "new"


def test_atomic_update_never_exposes_partial_content(tmp_path):
    target = tmp_path / "files" / "file"
    target.parent.mkdir()
    contents = ["a" * 2_000_000, "b" * 2_000_000]
    target.write_text(contents[0])
    done = threading.Event()
    failures = []
    reads = 0

    def write():
        try:
            for index in range(8):
                workspace_file_locks.atomic_write(target, tmp_path / "tmp", contents[index % 2], create_only=False)
        except BaseException as exc:
            failures.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=write)
    thread.start()
    try:
        while not done.is_set():
            assert target.read_text() in contents
            reads += 1
    finally:
        thread.join()
    assert not failures
    assert reads > 0


def test_saved_module_write_rewires_entrypoint(tmp_path, monkeypatch):
    files = tmp_path / "workspace" / "files"
    files.mkdir(parents=True)
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))

    async def resolve(_workspace, path):
        return files / path, False

    async def run():
        with (
            mock.patch.object(userspace_service, "_workspace_dir", return_value=files.parent),
            mock.patch.object(userspace_service, "_workspace_files_dir", return_value=files),
            mock.patch.object(userspace_service, "_enforce_workspace_access", new=mock.AsyncMock(return_value=SimpleNamespace())),
            mock.patch.object(userspace_service, "_ensure_workspace_git_repo", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "ensure_workspace_path_not_in_disabled_mount", new=mock.AsyncMock(side_effect=lambda _w, p: p)),
            mock.patch.object(userspace_service, "_resolve_workspace_tree_file_path_with_provenance", new=mock.AsyncMock(side_effect=resolve)),
            mock.patch.object(userspace_service, "_resolve_effective_workspace_tool_ids", new=mock.AsyncMock(return_value=[])),
            mock.patch.object(userspace_service, "clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_touch_workspace", new=mock.AsyncMock()),
            mock.patch.object(userspace_service, "_mark_workspace_code_index_dirty", new=mock.AsyncMock()),
            mock.patch.object(userspace_runtime_service, "read_active_workspace_file_internal", new=mock.AsyncMock(return_value=None)),
            mock.patch.object(userspace_runtime_service, "write_active_workspace_file_internal", new=mock.AsyncMock(return_value=None)),
        ):
            await userspace_service.upsert_workspace_file("w", "dashboard/example.ts", UpsertWorkspaceFileRequest(content="export default 1"), "u")

    asyncio.run(run())
    assert "example" in (files / "dashboard" / "main.ts").read_text()
    assert (files / "dashboard" / "example.ts").read_text() == "export default 1"


def _service_patches(tmp_path, mounts=()):
    files = tmp_path / "workspace" / "files"
    files.mkdir(parents=True, exist_ok=True)
    stack = ExitStack()
    for name, value in (
        ("_workspace_dir", mock.Mock(return_value=files.parent)),
        ("_workspace_files_dir", mock.Mock(return_value=files)),
        ("_enforce_workspace_access", mock.AsyncMock(return_value=SimpleNamespace())),
        ("_ensure_workspace_git_repo", mock.AsyncMock()),
        ("ensure_workspace_path_not_in_disabled_mount", mock.AsyncMock(side_effect=lambda _w, p: p)),
        ("resolve_workspace_mounts_for_runtime", mock.AsyncMock(return_value=list(mounts))),
        ("_resolve_effective_workspace_tool_ids", mock.AsyncMock(return_value=[])),
        ("clear_workspace_changed_file_acknowledgements_for_paths_for_all_users", mock.AsyncMock()),
        ("_touch_workspace", mock.AsyncMock()),
        ("_mark_workspace_code_index_dirty", mock.AsyncMock()),
    ):
        stack.enter_context(mock.patch.object(userspace_service, name, new=value))
    stack.enter_context(mock.patch.object(userspace_runtime_service, "read_active_workspace_file_internal", new=mock.AsyncMock(return_value=None)))
    stack.enter_context(mock.patch.object(userspace_runtime_service, "write_active_workspace_file_internal", new=mock.AsyncMock(return_value=None)))
    stack.enter_context(mock.patch.object(userspace_runtime_service, "move_active_workspace_file_internal", new=mock.AsyncMock(return_value=False)))
    return stack, files


@pytest.mark.parametrize("alias", ["dir//item.txt", "link/item.txt"])
def test_service_aliases_serialize_before_cas(tmp_path, monkeypatch, alias):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    path = files / "dir" / "item.txt"
    path.parent.mkdir()
    path.write_text("base")
    (files / "link").symlink_to(path.parent, target_is_directory=True)
    entered = threading.Event()
    release = threading.Event()
    original = userspace_service._write_workspace_file_sync
    workspace_id = tmp_path.name

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    async def check():
        with stack, mock.patch.object(userspace_service, "_write_workspace_file_sync", side_effect=blocked):
            first = asyncio.create_task(userspace_service.upsert_workspace_file(workspace_id, "dir/item.txt", UpsertWorkspaceFileRequest(content="first"), "u"))
            assert await asyncio.to_thread(entered.wait, 5)
            second = asyncio.create_task(
                userspace_service.upsert_workspace_file(
                    workspace_id,
                    alias,
                    UpsertWorkspaceFileRequest(content="second"),
                    "u",
                    require_content_hash=True,
                    expected_content_hash=hashlib.sha256(b"base").hexdigest(),
                )
            )
            await asyncio.sleep(0.1)
            assert not second.done()
            release.set()
            await first
            with pytest.raises(HTTPException) as error:
                await second
            assert cast(dict[str, str], error.value.detail)["code"] == "content_hash_conflict"

    try:
        asyncio.run(check())
    finally:
        release.set()
    assert path.read_text() == "first"


def test_saved_create_binary_target_reports_already_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    (files / "binary").write_bytes(b"\xff")

    async def check():
        with stack, pytest.raises(HTTPException) as error:
            await userspace_service.upsert_workspace_file("w", "binary", UpsertWorkspaceFileRequest(content="new"), "u", require_content_hash=True)
        assert error.value.status_code == 409
        assert cast(dict[str, str], error.value.detail)["code"] == "already_exists"

    asyncio.run(check())


def test_invalid_dashboard_entrypoint_does_not_publish_module(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    (files / "dashboard" / "main.ts").mkdir(parents=True)

    async def check():
        with stack, pytest.raises(IsADirectoryError):
            await userspace_service.upsert_workspace_file("w", "dashboard/module.ts", UpsertWorkspaceFileRequest(content="new"), "u")

    asyncio.run(check())
    assert not (files / "dashboard" / "module.ts").exists()


def test_mounted_write_and_move_ignore_shadowed_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    source = tmp_path / "mount"
    source.mkdir()
    mounts = [{"target_path": "/workspace/mounted", "source_local_path": str(source)}]
    stack, files = _service_patches(tmp_path, mounts)
    (files / "mounted").symlink_to(tmp_path / "shadow")

    async def check():
        with stack:
            await userspace_service.upsert_workspace_file("w", "mounted/a", UpsertWorkspaceFileRequest(content="new"), "u")
            await userspace_service.move_workspace_file("w", "mounted/a", "mounted/b", "u")

    asyncio.run(check())
    assert (source / "b").read_text() == "new"


def test_cancelled_module_write_finishes_dashboard_wiring(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_file_locks.settings, "index_data_path", str(tmp_path))
    stack, files = _service_patches(tmp_path)
    started = threading.Event()
    release = threading.Event()
    original = userspace_service._write_workspace_file_sync

    def blocked(*args):
        started.set()
        assert release.wait(5)
        return original(*args)

    async def check():
        with stack, mock.patch.object(userspace_service, "_write_workspace_file_sync", side_effect=blocked):
            task = asyncio.create_task(userspace_service.upsert_workspace_file("w", "dashboard/module.ts", UpsertWorkspaceFileRequest(content="new"), "u"))
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

    try:
        asyncio.run(check())
    finally:
        release.set()
    assert (files / "dashboard" / "module.ts").read_text() == "new"
    assert "module" in (files / "dashboard" / "main.ts").read_text()
