import errno
import functools
import hashlib
import io
import itertools
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from ragtime import desktop_recovery as recovery


def _inventory(root: Path) -> dict[str, tuple[int, bytes]]:
    return {str(p.relative_to(root)): (p.stat().st_ino, hashlib.sha256(p.read_bytes()).digest()) for p in root.rglob("*") if p.is_file()}


def _on_device(info: os.stat_result, device: int) -> Any:
    """Keep every other field; os.stat_result(sequence) would lose the Windows file attributes."""
    fields = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
    return SimpleNamespace(**{**fields, "st_dev": device})


def _mountinfo(path: Path) -> bytes:
    escaped = str(path).replace("\\", r"\134").replace(" ", r"\040")
    return f"11 1 8:1 /src {escaped} rw - ext4 /dev/test rw\n".encode()


@contextmanager
def _limited_disk(limit: str) -> Iterator[None]:
    """A file system without no-replace renames, or one that refuses recovery's hard links."""
    link = os.link

    def refuse_journal(source: Any, target: Any, **kwargs: Any) -> None:
        if Path(source).name == recovery._JOURNAL:
            raise OSError(errno.ENOTSUP, "no hard links")
        link(source, target, **kwargs)

    if limit == "link":
        with patch.object(os, "link", refuse_journal):
            yield
    else:
        with patch.object(recovery, "_move_exclusive", side_effect=OSError(getattr(errno, limit), "no exclusive rename")):
            yield


_DISK_LIMITS = ["ENOTSUP", "EINVAL", "ENOSYS", "link"]


def _cases(**axes: Iterable[Any]) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Mark a test for one generated method per combination, so each case gets its own setUp and count."""

    def mark(test: Callable[..., None]) -> Callable[..., None]:
        setattr(test, "cases", [dict(zip(axes, values)) for values in itertools.product(*axes.values())])
        return test

    return mark


def _expand_cases(suite: type[unittest.TestCase]) -> type[unittest.TestCase]:
    for name, test in list(vars(suite).items()):
        cases = getattr(test, "cases", None)
        if cases is None:
            continue
        delattr(suite, name)
        for index, case in enumerate(cases):
            label = re.sub(r"\W+", "_", "_".join(str(value)[:12] for value in case.values()))
            setattr(suite, f"{name}_{index:02}_{label}", functools.partialmethod(test, **case))
    return suite


@_expand_cases
class TransferFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def _interrupted(self) -> tuple[Any, Path, Mock]:
        from ragtime import desktop_recovery as recovery

        profile = self.tmp_path / "profile"
        profile.mkdir()
        transfer = recovery.Publication(profile)
        staged = transfer.work / "connections.json"
        staged.write_bytes(b"{}")
        transfer.add(staged, staged.name, os.link)
        transfer.publish(Mock())
        (transfer.work / "database.dump").write_bytes(b"sensitive")
        connection = Mock()
        connection.execute.return_value.fetchone.return_value = None
        self.enterContext(patch("psycopg.connect", lambda url: nullcontext(connection)))
        return transfer, profile / f"retained-transfer-{transfer._journal.token}", connection

    @_cases(committed=[False, True])
    def test_recovery_only_moves_and_notifies(self, committed: bool) -> None:
        from ragtime import desktop_recovery as recovery

        transfer, kept, db = self._interrupted()
        profile = transfer.profile
        if committed:
            db.execute.return_value.fetchone.return_value = (True,)
        before = _inventory(profile)
        unlink = os.unlink

        def guard(path: Any, **kwargs: Any) -> None:
            assert not kwargs and Path(path).parent == profile.parent / "logs"
            unlink(path)

        with patch.object(os, "unlink", guard), patch.object(os, "rmdir", side_effect=AssertionError("removed directory")):
            assert recovery.recover_transfer(profile, "unused") is committed
        after = _inventory(profile)
        for name, identity in before.items():
            if name.startswith(transfer.work.name + "/"):
                assert after[f"{kept.name}/{Path(name).name}"] == identity
            elif name == "connections.json" and committed:
                assert after[name] == identity
            else:
                assert name not in after
                assert identity in _inventory(kept).values()
        assert len(after) == len(before) + 1
        log = profile.parent / "logs/last-transfer-recovery.json"
        record = json.loads(log.read_bytes())
        assert record["folder"] == str(kept) and record["time"]
        message = (kept / "README.txt").read_text().strip()
        assert message == record["message"]
        outcome = (
            "Ragtime completed the restore or import and kept only its leftover files here."
            if committed
            else "Ragtime stopped an unfinished backup, restore or import and kept its files here."
        )
        assert message == f"{outcome} They can include copies of your chats. When you no longer need them, you can delete this folder."
        if os.name == "posix":
            assert kept.stat().st_mode & 0o777 == 0o700
            assert (kept / "README.txt").stat().st_mode & 0o777 == 0o600
            assert log.stat().st_mode & 0o777 == 0o600

    @_cases(limit=_DISK_LIMITS, published=[False, True])
    def test_same_run_transfer_reopens_on_limited_disk(self, limit: str, published: bool) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        with _limited_disk(limit), patch("psycopg.connect") as connect:
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (True,) if published else None
            with recovery.publication(tmp_path, "unused") as operation:
                staged = operation.work / "connections.json"
                staged.write_text("{}")
                if published:
                    operation.add(staged, staged.name, os.link)
                    operation.publish(Mock())
            assert not recovery.recover_transfer(tmp_path, "unused")
        assert [path.name for path in tmp_path.iterdir()] == (["connections.json"] if published else [])

    @_cases(limit=_DISK_LIMITS, missing=[False, True], committed=[False, True])
    def test_interrupted_transfer_recovers_on_limited_disk(self, limit: str, missing: bool, committed: bool) -> None:
        from ragtime import desktop_recovery as recovery

        transfer, kept, db = self._interrupted()
        profile = transfer.profile
        if committed:
            db.execute.return_value.fetchone.return_value = (True,)
        if missing:
            transfer.work.rename(profile / "displaced")
        live = _inventory(profile)["connections.json"]
        with _limited_disk(limit):
            assert recovery.recover_transfer(profile, "unused") is committed
            assert not recovery.recover_transfer(profile, "unused")
        assert not (profile / recovery._JOURNAL).exists() and not transfer.work.exists()
        assert _inventory(profile)["connections.json" if committed else f"{kept.name}/quarantine-connections.json"] == live
        assert (kept / "README.txt").is_file()
        if missing and os.name == "posix":
            assert (kept / "previous-journal.json").stat().st_mode & 0o777 == 0o600

    @_cases(limit=_DISK_LIMITS[:3])
    def test_mismatch_on_limited_disk_refuses_and_keeps_everything(self, limit: str) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        transfer, _, _ = self._interrupted()
        profile = transfer.profile
        owned = recovery._owned

        def swap(*args: Any) -> Any:
            for path, checked in owned(*args):
                path.rename(profile / "original")
                path.write_text("replacement")
                yield path, checked

        with _limited_disk(limit):
            with patch.object(recovery, "_owned", swap), self.assertRaises(DesktopMigrationError):
                recovery.recover_transfer(profile, "unused")
            before = _inventory(profile)
            assert (transfer.work / "quarantine-connections.json").read_text() == "replacement"
            assert (profile / "original").read_text() == "{}"
            with self.assertRaises(DesktopMigrationError):
                recovery.recover_transfer(profile, "unused")
        assert _inventory(profile) == before and recovery._JOURNAL in before

    def test_existing_quarantine_target_refuses(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        transfer, _, _ = self._interrupted()
        # The same inode passes the ownership check; POSIX would silently skip this rename.
        os.link(transfer.work / "connections.json", transfer.work / "quarantine-connections.json")
        before = _inventory(transfer.profile)
        with self.assertRaises(DesktopMigrationError):
            recovery.recover_transfer(transfer.profile, "unused")
        assert _inventory(transfer.profile) == before

    @_cases(committed=[False, True])
    def test_crash_between_readme_and_journal_move_reopens(self, committed: bool) -> None:
        from ragtime import desktop_recovery as recovery

        transfer, kept, db = self._interrupted()
        if committed:
            db.execute.return_value.fetchone.return_value = (True,)
        # The random name is chosen immediately before the journal moves.
        with patch.object(recovery.secrets, "token_hex", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            recovery.recover_transfer(transfer.profile, "unused")
        assert (transfer.profile / recovery._JOURNAL).is_file()
        readme = (kept / "README.txt").read_bytes()
        assert recovery.recover_transfer(transfer.profile, "unused") is committed
        assert (kept / "README.txt").read_bytes() == readme
        assert not (transfer.profile / recovery._JOURNAL).exists()

    @_cases(step=[1, 2, 3], failure=[errno.ENOSPC, errno.EACCES, None])
    def test_retention_can_restart_twice_at_every_move(self, step: int, failure: int | None) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        transfer, kept, _ = self._interrupted()
        profile = transfer.profile
        before = _inventory(profile)
        move = recovery._move_new
        count = 0

        def interrupt(source: Path, target: Path) -> None:
            nonlocal count
            count += 1
            if count == step and failure:
                raise OSError(failure, "synthetic")
            move(source, target)
            if count == step:
                raise KeyboardInterrupt

        with patch.object(recovery, "_move_new", interrupt), self.assertRaises(DesktopMigrationError if failure else KeyboardInterrupt):
            recovery.recover_transfer(profile, "unused")
        if (profile / recovery._JOURNAL).exists():
            with patch.object(recovery, "_move_new", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(DesktopMigrationError):
                recovery.recover_transfer(profile, "unused")
        else:
            assert step == 3 and not failure
        assert not recovery.recover_transfer(profile, "unused")
        assert not recovery.recover_transfer(profile, "unused")
        assert not (profile / recovery._JOURNAL).exists() and not transfer.work.exists()
        assert sorted(before.values()) == sorted(value for name, value in _inventory(kept).items() if name != "README.txt")

    @_cases(case=["both", "mixed-missing", "wrong-retained"])
    def test_ambiguous_retention_preserves_every_entry(self, case: str) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        transfer, kept, _ = self._interrupted()
        if case != "both":
            transfer.work.rename(transfer.profile / "saved")
        if case == "mixed-missing":
            workspace = f"{transfer.profile.stat().st_dev + 1}:1"
            recovery._write(transfer.profile, replace(transfer._journal, workspace=workspace))
        else:
            kept.mkdir()
            (kept / "foreign").write_text("unrelated")
        before = _inventory(transfer.profile)
        with self.assertRaises(DesktopMigrationError):
            recovery.recover_transfer(transfer.profile, "unused")
        assert _inventory(transfer.profile) == before

    @_cases(committed=[False, True], step=["normal", "mkdir", "copy", "journal", "rename"])
    def test_missing_legacy_workspace_recovers_after_each_step(self, committed: bool, step: str) -> None:
        from ragtime import desktop_recovery as recovery

        transfer, kept, db = self._interrupted()
        profile = transfer.profile
        live = profile / "connections.json"
        original = live.stat()
        transfer.work.rename(profile / "displaced")
        attachment = "a" * 32
        replacement = recovery._destination(profile, attachment)
        replacement.mkdir(parents=True)
        (replacement / "file").write_text("unrelated")
        transfer._journal.items[attachment] = "0" * 64
        recovery._write(profile, transfer._journal)
        if committed:
            db.execute.return_value.fetchone.return_value = (True,)
        before = _inventory(profile)
        names = set(profile.rglob("*"))
        assert recovery.check_transfer_workspace(profile) == transfer._journal
        assert set(profile.rglob("*")) == names and _inventory(profile) == before
        db.execute.assert_not_called()

        mkdir, copy, write, move = Path.mkdir, recovery._write_private, recovery._write, recovery._move_new

        def create(path: Path, *args: Any, **kwargs: Any) -> None:
            mkdir(path, *args, **kwargs)
            if step == "mkdir" and path.parent == profile:
                raise KeyboardInterrupt

        def publish(path: Path, journal: Any) -> None:
            write(path, journal)
            if step == "journal":
                raise KeyboardInterrupt

        def preserve(path: Path, content: bytes) -> None:
            copy(path, content)
            if step == "copy":
                raise KeyboardInterrupt

        def rename(source: Path, destination: Path) -> None:
            move(source, destination)
            if step == "rename" and destination == transfer.work:
                raise KeyboardInterrupt

        if step != "normal":
            with (
                patch.object(Path, "mkdir", create),
                patch.object(recovery, "_write_private", preserve),
                patch.object(recovery, "_write", publish),
                patch.object(recovery, "_move_new", rename),
                self.assertRaises(KeyboardInterrupt),
            ):
                recovery.recover_transfer(profile, "unused")
            assert (profile / recovery._JOURNAL).is_file()
            assert os.path.samestat(original, live.stat())
        assert recovery.recover_transfer(profile, "unused") is committed
        assert not (profile / recovery._JOURNAL).exists()
        assert kept.is_dir() and not transfer.work.exists()
        assert live.exists() is committed
        assert os.path.samestat(original, (live if committed else kept / "quarantine-connections.json").stat())
        assert (replacement / "file").read_text() == "unrelated"
        assert before[recovery._JOURNAL][1] in [digest for _, digest in _inventory(profile).values()]
        assert _inventory(profile / "displaced")["database.dump"] == before["displaced/database.dump"]

    @_cases(kind=["workspace", "rollback"])
    def test_late_swap_survives_recovery(self, kind: str) -> None:
        from ragtime import desktop_recovery as recovery

        transfer, kept, _ = self._interrupted()
        profile = transfer.profile
        foreign = profile / "user-file"
        foreign.write_text("unrelated")
        identity = foreign.stat().st_ino
        move = recovery._move_new
        original_stat = os.stat
        swapped = False

        def swap(target: Path) -> None:
            nonlocal swapped
            if not swapped:
                move(target, profile / "original")
                move(foreign, target)
                swapped = True

        def checked(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            info = original_stat(path, *args, **kwargs)
            if kind == "workspace" and path == "database.dump" and kwargs.get("dir_fd") is not None:
                swap(transfer.work / path)
            return info

        def move_after_check(source: Path, target: Path) -> None:
            if kind == "rollback" and source.name == "quarantine-connections.json":
                swap(source)
            if source == transfer.work:
                swap(source / ("database.dump" if kind == "workspace" else "quarantine-connections.json"))
            move(source, target)

        with patch.object(os, "stat", checked), patch.object(recovery, "_move_new", move_after_check):
            recovery.recover_transfer(profile, "unused")
        assert swapped and any(p.stat().st_ino == identity and p.read_text() == "unrelated" for p in kept.iterdir())

    def test_retained_unknown_entries_survive_recovery_update_and_transfer(self) -> None:
        from ragtime import desktop_generations as generations
        from ragtime import desktop_recovery as recovery

        transfer, kept, _ = self._interrupted()
        profile = transfer.profile
        (profile / "postgres").mkdir()
        (profile / "postgres/PG_VERSION").write_text("18")
        generations.record_first_install(profile, "1.0.0", "a" * 64)
        (transfer.work / "unknown").write_text("keep")
        (transfer.work / "rollback-anything").write_text("also keep")
        recovery.recover_transfer(profile, "unused")
        before = _inventory(kept)
        assert "unknown" in before and "rollback-anything" in before
        with recovery.publication(profile, "unused") as second:
            (second.work / "database.dump").write_text("temporary")
        recovery.Publication(profile)
        recovery.recover_transfer(profile, "unused")
        candidate = generations.prepare_upgrade(profile, "2.0.0")
        assert not list(candidate.parent.glob("retained-transfer-*"))
        assert generations.can_reinstall_previous(profile, "2.0.0")
        assert _inventory(kept) == before

    def test_recovery_notice_failure_keeps_existing_readme(self) -> None:
        from ragtime import desktop_recovery as recovery

        transfer, kept, _ = self._interrupted()
        (transfer.work / "README.txt").write_text("original")
        (transfer.profile.parent / "logs").write_text("not a folder")
        assert not recovery.recover_transfer(transfer.profile, "unused")
        assert (kept / "README.txt").read_text() == "original"
        assert not (transfer.profile / recovery._JOURNAL).exists()

    @_cases(failure=[errno.ENOSPC, errno.EACCES])
    def test_failed_move_back_preserves_replacement_and_journal(self, failure: int) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        transfer, _, _ = self._interrupted()
        profile = transfer.profile
        live = profile / "connections.json"
        move = recovery._move_new
        held = transfer.work / "quarantine-connections.json"

        def swap(source: Path, target: Path) -> None:
            if source == live:
                move(live, profile / "original")
                live.write_text("replacement")
            move(source, target)

        refuse = OSError(failure, "cannot restore")
        with patch.object(recovery, "_move_new", swap), patch.object(recovery, "_move_exclusive", side_effect=refuse), self.assertRaises(DesktopMigrationError):
            recovery.recover_transfer(profile, "unused")
        assert held.read_text() == "replacement"
        before = _inventory(profile)
        with self.assertRaises(DesktopMigrationError):
            recovery.recover_transfer(profile, "unused")
        assert _inventory(profile) == before

    @_cases(missing=[False, True])
    def test_retained_workspace_mount_refuses_before_access(self, missing: bool) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        transfer, kept, _ = self._interrupted()
        transfer.work.rename(transfer.profile / "displaced" if missing else kept)
        original = Path.read_bytes

        def read(path: Path) -> bytes:
            if path == Path("/proc/self/mountinfo"):
                return _mountinfo(transfer.profile)
            return original(path)

        with patch.object(sys, "platform", "linux"), patch.object(Path, "read_bytes", read), self.assertRaises(DesktopMigrationError):
            recovery.check_transfer_workspace(transfer.profile)
        assert (transfer.profile / recovery._JOURNAL).exists()

    @_cases(outcome=["success", "early", "published"])
    def test_same_run_cleanup_only_before_publication_or_success(self, outcome: str) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        with patch("psycopg.connect") as connect:
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (True,) if outcome == "success" else None
            with self.assertRaises(ValueError) if outcome != "success" else nullcontext():
                with recovery.publication(tmp_path, "unused") as operation:
                    staged = operation.work / "connections.json"
                    staged.write_text("{}")
                    operation.add(staged, staged.name, os.link)
                    if outcome != "early":
                        operation.publish(Mock())
                    if outcome != "success":
                        raise ValueError("failed")
        assert not list(tmp_path.glob(".transfer-*"))
        assert (tmp_path / "connections.json").exists() == (outcome == "success")
        assert bool(list(tmp_path.glob("retained-transfer-*"))) == (outcome == "published")

    @_cases(directory=[False, True], conflict=[False, True])
    def test_rollback_preserves_swap_after_ownership_check(self, directory: bool, conflict: bool) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        name = "b" * 32 if directory else "connections.json"
        staged = transfer.work / name
        if directory:
            staged.mkdir()
            (staged / "file").write_text("original")
        else:
            staged.write_text("original")
        transfer.add(staged, name, os.rename)
        live = recovery._destination(tmp_path, name)
        staged.rename(live)
        recovery._write(tmp_path, transfer._journal)
        owned = recovery._owned
        snapshot = recovery._snapshot

        def swap(*args: Any) -> Any:
            for path, checked in owned(*args):
                path.rename(tmp_path / "saved")
                if directory:
                    path.mkdir()
                    (path / "file").write_text("replacement")
                else:
                    path.write_text("replacement")
                yield path, checked

        def inspect(path: Path, *args: Any) -> Any:
            if conflict and path.is_relative_to(transfer.work) and not live.exists():
                live.write_text("new destination")
            return snapshot(path, *args)

        with patch("psycopg.connect") as connect, patch.object(recovery, "_owned", swap), patch.object(recovery, "_snapshot", inspect):
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
            with self.assertRaises(DesktopMigrationError):
                recovery.recover_transfer(tmp_path, "unused")
        assert (tmp_path / ".transfer-journal.json").exists()
        if conflict:
            assert live.read_text() == "new destination"
            with self.assertRaises(DesktopMigrationError):
                recovery._discard(tmp_path, transfer._journal)
            assert any(path.is_file() and path.read_text() == "replacement" for path in transfer.work.rglob("*"))
        else:
            assert (live / "file" if directory else live).read_text() == "replacement"

    def test_unexpected_workspace_name_prevents_all_deletion(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        for name in ("database.dump", "foreign"):
            (transfer.work / name).write_text(name)
        with self.assertRaises(DesktopMigrationError):
            recovery._discard(tmp_path, transfer._journal)
        assert {p.name for p in transfer.work.iterdir()} == {"database.dump", "foreign"}

    @_cases(location=["root", "nested", "late", "unreadable", "profile", "data", "generations", "candidate"])
    def test_workspace_mountinfo_refuses_removal(self, location: str) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        data_root = tmp_path / "space and\\slash"
        profile = data_root / "stable/generations" / ("a" * 32)
        profile.mkdir(parents=True)
        transfer = recovery.Publication(profile)
        data = transfer.work / "data"
        data.mkdir()
        (data / "foreign").write_text("keep")
        target = {"root": transfer.work, "candidate": profile, "generations": profile.parent, "profile": profile.parent.parent, "data": data_root}.get(
            location, data
        )
        mounted = _mountinfo(target)
        reads = [b"1 0 8:1 / / rw - ext4 /dev/test rw\n", mounted] if location == "late" else [mounted]
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(Path, "read_bytes", side_effect=PermissionError() if location == "unreadable" else reads),
            self.assertRaises(DesktopMigrationError),
        ):
            recovery._discard(profile, transfer._journal)
        assert (data / "foreign").read_text() == "keep"

    def test_carry_rejects_untrusted_source_workspace(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        candidate = tmp_path / "candidate"
        candidate.mkdir()
        transfer = recovery.Publication(tmp_path)
        transfer.work.rename(tmp_path / "displaced")
        transfer.work.mkdir(mode=0o700)
        with self.assertRaises(DesktopMigrationError):
            recovery.carry_interrupted_transfer(tmp_path, candidate)
        assert not list(candidate.iterdir())

    def test_owned_read_error_propagates_and_retains_journal(self) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "connection"
        staged.write_text("content")
        transfer.add(staged, "connections.json", os.link)
        os.link(staged, tmp_path / "connections.json")
        recovery._write(tmp_path, transfer._journal)
        with patch.object(recovery, "_digest", side_effect=PermissionError("synthetic")), self.assertRaises(PermissionError):
            list(recovery._owned(tmp_path, transfer._journal))
        assert (tmp_path / ".transfer-journal.json").exists()
        assert (tmp_path / "connections.json").read_text() == "content"

    @_cases(kind=["foreign", "unreadable"])
    def test_unexpected_attachment_directory_is_not_entered(self, kind: str) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "attachment"
        staged.mkdir()
        (staged / "source.txt").write_text("original")
        name = "a" * 32
        transfer.add(staged, name, os.rename)
        destination = recovery._destination(tmp_path, name)
        staged.rename(destination)
        nested = destination / "unexpected"
        nested.mkdir()
        original = Path.iterdir
        original_lstat = Path.lstat

        def guarded(path: Path) -> Any:
            if path == nested:
                raise AssertionError("unexpected directory entered")
            return original(path)

        def lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
            info = original_lstat(path, *args, **kwargs)
            if path == nested and kind == "foreign":
                return _on_device(info, info.st_dev + 1)
            return info

        with patch.object(Path, "iterdir", guarded), patch.object(Path, "lstat", lstat):
            assert list(recovery._owned(tmp_path, transfer._journal)) == []
        assert nested.is_dir()

    def test_recovery_preserves_attachment_with_unexpected_directory(self) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "attachment"
        staged.mkdir()
        (staged / "source.txt").write_text("original")
        name = "a" * 32
        transfer.add(staged, name, os.rename)
        destination = recovery._destination(tmp_path, name)
        staged.rename(destination)
        (destination / "extra").mkdir()
        recovery._write(tmp_path, transfer._journal)
        with patch("psycopg.connect") as connect:
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
            assert not recovery.recover_transfer(tmp_path, "unused")
        assert (destination / "extra").is_dir()
        assert (destination / "source.txt").read_text() == "original"

    @_cases(value=[None, 123, "00:1", "1:00", f"{2**64}:1", f"1:{2**128}"])
    def test_transfer_journal_rejects_invalid_identity_values(self, value: Any) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        data = json.loads((tmp_path / ".transfer-journal.json").read_text())
        data["workspace"] = value
        (tmp_path / ".transfer-journal.json").write_text(json.dumps(data))
        with self.assertRaises(DesktopMigrationError):
            recovery._load(tmp_path)

    @_cases(kind=["foreign", "link", "unreadable"])
    def test_unsafe_same_run_workspace_refuses_before_deletion(self, kind: str) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "connections.json"
        staged.write_text("published")
        transfer.add(staged, "connections.json", os.link)
        os.link(staged, tmp_path / "connections.json")
        recovery._write(tmp_path, transfer._journal)
        before = (tmp_path / ".transfer-journal.json").read_bytes()
        unsafe = transfer.work / "restore"
        if kind == "link":
            try:
                unsafe.symlink_to(staged)
            except OSError:
                self.skipTest("Cannot create symbolic links on this account")
        else:
            unsafe.mkdir()
        lstat = Path.lstat
        iterdir = Path.iterdir

        def fake_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
            info = lstat(path, *args, **kwargs)
            if path == unsafe and kind == "foreign":
                return _on_device(info, info.st_dev + 1)
            return info

        def fake_iterdir(path: Path) -> Any:
            if path == unsafe and kind == "unreadable":
                raise PermissionError("synthetic")
            return iterdir(path)

        with (
            patch.object(Path, "lstat", fake_lstat),
            patch.object(Path, "iterdir", fake_iterdir),
            patch("psycopg.connect") as connect,
            self.assertRaises(DesktopMigrationError),
        ):
            recovery._discard(tmp_path, transfer._journal)
        connect.assert_not_called()
        assert (tmp_path / "connections.json").read_text() == "published"
        assert (tmp_path / ".transfer-journal.json").read_bytes() == before
        assert unsafe.exists() or unsafe.is_symlink()

    @_cases(windows=[False, True])
    def test_workspace_swapped_after_walk_is_not_deleted(self, windows: bool) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        nested = transfer.work / "restore"
        nested.mkdir()
        (nested / "secret").write_text("original")
        saved = tmp_path / "held"
        original = Path.iterdir
        swapped = False

        def swap_after_listing(path: Path) -> Any:
            nonlocal swapped
            yield from original(path)
            if path == nested and not swapped:
                swapped = True
                nested.rename(saved)
                nested.mkdir()
                (nested / "secret").write_text("replacement")

        remover = patch.object(recovery, "_remove_workspace_posix", recovery._remove_workspace_windows) if windows else nullcontext()
        with remover, patch.object(Path, "iterdir", swap_after_listing), self.assertRaises(DesktopMigrationError):
            recovery._discard(tmp_path, transfer._journal)
        assert (tmp_path / ".transfer-journal.json").exists()
        assert (saved / "secret").read_text() == "original"

    @_cases(windows=[False, True])
    def test_same_run_workspace_nested_contents_removed(self, windows: bool) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        folder = transfer.work / "restore" / "nested"
        folder.mkdir(parents=True)
        (folder / "secret").write_text("sensitive")
        remover = patch.object(recovery, "_remove_workspace_posix", recovery._remove_workspace_windows) if windows else nullcontext()
        with remover:
            recovery._discard(tmp_path, transfer._journal)
        assert not transfer.work.exists()
        assert not (tmp_path / ".transfer-journal.json").exists()

    @_cases(windows=[False, True])
    def test_interrupted_workspace_deletion_can_resume(self, windows: bool) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        (transfer.work / "database.dump").write_text("one")
        (transfer.work / "connections.json").write_text("two")
        original = os.unlink
        count = 0

        def interrupt(path: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal count
            if Path(path).name in {"database.dump", "connections.json"}:
                count += 1
                if count == 2:
                    raise PermissionError("synthetic interruption")
            original(path, *args, **kwargs)

        remover = patch.object(recovery, "_remove_workspace_posix", recovery._remove_workspace_windows) if windows else nullcontext()
        with remover, patch.object(os, "unlink", interrupt), self.assertRaises(DesktopMigrationError):
            recovery._discard(tmp_path, transfer._journal)
        assert (tmp_path / ".transfer-journal.json").exists()
        recovery._discard(tmp_path, transfer._journal)
        assert not transfer.work.exists()
        assert not (tmp_path / ".transfer-journal.json").exists()

    @_cases(directory=[False, True])
    def test_stamp_matches_original_formula(self, directory: bool) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        path = tmp_path / "item"
        if directory:
            path.mkdir()
            (path / "a").write_bytes(b"alpha")
            (path / "b").write_bytes(b"beta")
            files = {child.name: child for child in path.iterdir()}
        else:
            path.write_bytes(b"alpha")
            files = {"": path}
        root = path.lstat()
        digest = hashlib.sha256(f"{root.st_dev}:{root.st_ino}".encode())
        for name, file in sorted(files.items()):
            info = file.lstat()
            content = hashlib.sha256(file.read_bytes()).hexdigest()
            digest.update(f"{name}:{info.st_dev}:{info.st_ino}:{content}".encode())
        assert recovery._stamp(path) == digest.hexdigest()

    def test_unreadable_owned_file_keeps_journal(self) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "staged"
        staged.write_text("published")
        transfer.add(staged, "connections.json", os.link)
        os.link(staged, tmp_path / "connections.json")
        recovery._write(tmp_path, transfer._journal)
        with patch.object(recovery, "_digest", side_effect=PermissionError("synthetic")), self.assertRaises(PermissionError):
            list(recovery._owned(tmp_path, transfer._journal))
        assert (tmp_path / ".transfer-journal.json").exists()
        assert (tmp_path / "connections.json").read_text() == "published"

    def test_recovery_read_error_keeps_owned_file_and_journal(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "connections.json"
        staged.write_text("published")
        transfer.add(staged, "connections.json", os.link)
        os.link(staged, tmp_path / "connections.json")
        recovery._write(tmp_path, transfer._journal)
        with patch("psycopg.connect") as connect, patch.object(recovery, "_digest", side_effect=PermissionError("synthetic")):
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
            with self.assertRaises(DesktopMigrationError) as exc:
                recovery.recover_transfer(tmp_path, "unused")
            assert isinstance(exc.exception.__cause__, PermissionError)
        assert (tmp_path / ".transfer-journal.json").exists()
        assert (tmp_path / "connections.json").read_text() == "published"

    def test_carry_refuses_changed_candidate_attachment(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        source, candidate = tmp_path / "source", tmp_path / "candidate"
        source.mkdir()
        candidate.mkdir()
        transfer = recovery.Publication(source)
        staged = transfer.work / "attachment"
        staged.mkdir()
        (staged / "source.txt").write_text("original")
        name = "b" * 32
        transfer.add(staged, name, os.rename)
        staged.rename(recovery._destination(source, name))
        recovery._write(source, transfer._journal)
        destination = candidate / recovery._ATTACHMENTS / name
        destination.mkdir(parents=True)
        (destination / "source.txt").write_text("changed")
        with self.assertRaises(DesktopMigrationError):
            recovery.carry_interrupted_transfer(source, candidate)
        assert not list(candidate.glob(".transfer-*"))

    def test_carry_uses_the_source_digest_that_proved_ownership(self) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        source, candidate = tmp_path / "source", tmp_path / "candidate"
        source.mkdir()
        candidate.mkdir()
        transfer = recovery.Publication(source)
        staged = transfer.work / "connections.json"
        staged.write_text("original")
        transfer.add(staged, "connections.json", os.link)
        live = source / "connections.json"
        os.link(staged, live)
        recovery._write(source, transfer._journal)
        (candidate / "connections.json").write_text("original")
        original = recovery._digest
        reads = 0

        def change_after_digest(path: Path) -> str:
            nonlocal reads
            value = original(path)
            if path == live:
                reads += 1
                path.write_text("later")
            return value

        with patch.object(recovery, "_digest", change_after_digest):
            recovery.carry_interrupted_transfer(source, candidate)
        assert reads == 1
        assert recovery._load(candidate) is not None

    @_cases(value=[None, 1, "01:2", "1:02", f"{2**64}:1", f"1:{2**128}", "9" * 5000 + ":1", "1:" + "9" * 5000], field=["profile", "workspace"])
    def test_invalid_transfer_identity_is_migration_error(self, field: str, value: Any) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        data = json.loads((tmp_path / ".transfer-journal.json").read_bytes())
        data[field] = value
        (tmp_path / ".transfer-journal.json").write_text(json.dumps(data))
        with self.assertRaises(DesktopMigrationError):
            recovery._load(tmp_path)

    @_cases(inode=[2**64, 2**128 - 1])
    def test_transfer_journal_accepts_128_bit_inode(self, inode: int) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        transfer.work.rmdir()
        device = transfer._journal.workspace.partition(":")[0]
        journal = replace(transfer._journal, workspace=f"{device}:{inode}")
        recovery._write(tmp_path, journal)
        assert recovery._load(tmp_path) == journal

    def test_attachment_with_empty_subdirectory_is_not_owned(self) -> None:
        from ragtime import desktop_recovery as recovery

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "attachment"
        staged.mkdir()
        (staged / "source.txt").write_text("original")
        name = "a" * 32
        transfer.add(staged, name, os.rename)
        destination = recovery._destination(tmp_path, name)
        staged.rename(destination)
        (destination / "extra").mkdir()
        assert list(recovery._owned(tmp_path, transfer._journal)) == []

    def test_carry_refuses_changed_candidate_contents(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        source = tmp_path / "source"
        candidate = tmp_path / "candidate"
        source.mkdir()
        candidate.mkdir()
        transfer = recovery.Publication(source)
        staged = transfer.work / "connections.json"
        staged.write_text("original")
        transfer.add(staged, "connections.json", os.link)
        os.link(staged, source / "connections.json")
        recovery._write(source, transfer._journal)
        (candidate / "connections.json").write_text("later user file")
        with self.assertRaises(DesktopMigrationError):
            recovery.carry_interrupted_transfer(source, candidate)
        assert not (candidate / ".transfer-journal.json").exists()
        assert not (candidate / f".transfer-{transfer._journal.token}").exists()

    def test_mixed_transfer_workspace_requires_exact_identity(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        device, _, inode = transfer._journal.workspace.partition(":")
        journal = replace(transfer._journal, workspace=f"{int(device) + 1}:{inode}")
        recovery._write(tmp_path, journal)
        with self.assertRaises(DesktopMigrationError):
            recovery._load(tmp_path)

    def test_transfer_journal_rejects_noncanonical_device(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        journal = replace(transfer._journal, profile="0" + transfer._journal.profile)
        recovery._write(tmp_path, journal)
        with self.assertRaises(DesktopMigrationError):
            recovery._load(tmp_path)

    @_cases(windows=[False, True])
    def test_workspace_foreign_directory_prevents_any_deletion(self, windows: bool) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        (transfer.work / "database.dump").write_text("secret")
        foreign = transfer.work / "restore"
        foreign.mkdir()
        original = Path.lstat

        def fake_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
            info = original(path, *args, **kwargs)
            if path != foreign:
                return info
            return _on_device(info, info.st_dev + 1)

        remover = patch.object(recovery, "_remove_workspace_posix", recovery._remove_workspace_windows) if windows else nullcontext()
        with remover, patch.object(Path, "lstat", fake_lstat), self.assertRaises(DesktopMigrationError):
            recovery._discard(tmp_path, transfer._journal)
        assert (transfer.work / "database.dump").read_text() == "secret"
        assert (tmp_path / ".transfer-journal.json").exists()

    def test_simulated_windows_removal_rejects_foreign_entry_after_walk(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        foreign = transfer.work / "restore"
        foreign.mkdir()
        (foreign / "secret").write_text("retained")
        identities = recovery._workspace(tmp_path, transfer._journal)
        original = Path.lstat

        def fake_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
            info = original(path, *args, **kwargs)
            if path == foreign:
                return _on_device(info, info.st_dev + 1)
            return info

        with patch.object(Path, "lstat", fake_lstat), self.assertRaises(DesktopMigrationError):
            recovery._remove_workspace_windows(transfer.work, identities)
        assert (foreign / "secret").read_text() == "retained"
        assert (tmp_path / ".transfer-journal.json").exists()

    def test_mixed_label_foreign_workspace_refuses_before_database(self) -> None:
        from ragtime import desktop_recovery as recovery
        from ragtime.desktop_migrations import DesktopMigrationError

        tmp_path = self.tmp_path
        transfer = recovery.Publication(tmp_path)
        staged = transfer.work / "connections.json"
        staged.write_text("secret")
        transfer.add(staged, "connections.json", os.link)
        os.link(staged, tmp_path / "connections.json")
        workspace_device = transfer.work.lstat().st_dev + 1
        journal = replace(transfer._journal, workspace=f"{workspace_device}:{transfer.work.lstat().st_ino}")
        recovery._write(tmp_path, journal)
        before = (tmp_path / ".transfer-journal.json").read_bytes()
        original = Path.lstat

        def fake_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
            info = original(path, *args, **kwargs)
            if path == transfer.work or path.is_relative_to(transfer.work):
                return _on_device(info, workspace_device)
            return info

        with patch.object(Path, "lstat", fake_lstat):
            assert recovery._load(tmp_path) == journal
            with patch("psycopg.connect") as connect, self.assertRaises(DesktopMigrationError):
                recovery.recover_transfer(tmp_path, "unused")
            connect.assert_not_called()
            assert staged.read_text() == "secret"
            assert (tmp_path / "connections.json").read_text() == "secret"
            assert (tmp_path / ".transfer-journal.json").read_bytes() == before


def _activate(target: Path, payload: Path, key: str, url: str) -> None:
    from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url  # inline-import: keep

    select_desktop_profile(LaunchContext(1, target, payload, secrets.token_urlsafe(32), key, secrets.token_urlsafe(32), target / "cert", target / "key"))
    set_desktop_database_url(url)


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), "Needs disposable PostgreSQL and schema engine")
class DesktopRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def _run_fresh(self, **fixture: str) -> None:
        flags = ["-I"] if sys.flags.isolated else []
        result = subprocess.run(
            [sys.executable, *flags, "-B", str(Path(__file__).resolve()), f"DesktopRecoveryTests.{self._testMethodName}"],
            input=json.dumps(fixture),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("synthetic-wire-secret", result.stderr + result.stdout)

    async def test_hosted_profiles_across_process_restarts(self) -> None:
        if __name__ != "__main__":
            with tempfile.TemporaryDirectory() as directory:
                fixture = dict(profile=str(Path(directory).resolve() / "hosted"), key=secrets.token_urlsafe(32), database_secret=secrets.token_urlsafe(32))
                for phase in ("openai", "anthropic", "legacy", "missing", "recovered", "repeat"):
                    self._run_fresh(phase=phase, **fixture)
            return

        import httpx
        import psycopg

        from ragtime.desktop_storage import open_desktop_storage

        fixture = json.load(sys.stdin)
        phase = fixture["phase"]
        profile = Path(fixture["profile"])
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        async with open_desktop_storage(profile, payload, fixture["database_secret"]) as url:
            _activate(profile, payload, fixture["key"], url)
            from ragtime.application import create_desktop_app
            from ragtime.core.profiles import desktop_launch
            from ragtime.indexer.repository import repository
            from tests.desktop_provider_fakes import CLASSIC, CLAUDE, KEY, ProviderServer

            context = desktop_launch()
            assert context
            app = create_desktop_app(context, 41565)
            server = ProviderServer()
            server.catalog_down = phase in ("recovered", "repeat")
            async with (
                server.serve(),
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:41565", headers={"Authorization": f"Bearer {context.launch_token}"}
                ) as client,
            ):
                endpoint = "/desktop/provider"
                current = (await client.get(endpoint)).json()
                self.assertNotIn(KEY, str(current))
                if phase != "openai":
                    with psycopg.connect(url) as db:
                        self.assertEqual(db.execute("SELECT messages->0->>'content' FROM conversations WHERE title='Matching'").fetchone(), ("Retained",))
                if phase in ("anthropic", "legacy"):
                    self.assertEqual(current["provider"], "openai" if phase == "anthropic" else "anthropic")
                    self.assertTrue(current["has_key"])
                if phase in ("openai", "anthropic"):
                    result = await client.put(endpoint, json={"provider": phase, "api_key": KEY, "model": CLASSIC if phase == "openai" else CLAUDE})
                    self.assertEqual(result.status_code, 200, result.text)
                    self.assertNotIn(KEY, result.text)
                    with psycopg.connect(url) as db:
                        row = db.execute("SELECT openai_api_key,anthropic_api_key,openai_compatible_api_key FROM app_settings").fetchone()
                        assert row
                        self.assertNotIn(KEY, str(row))
                        self.assertEqual([value.startswith("enc::") for value in row], [phase == "openai", phase == "anthropic", False])
                        self.assertEqual(getattr(await repository.get_settings(), phase + "_api_key"), KEY)
                    if phase == "openai":
                        owner = app.state.desktop_owner.id
                        match = await repository.create_conversation("Matching", model=f"openai_compatible::{CLASSIC}", user_id=owner)
                        await repository.add_message(match.id, "user", "Retained")
                        await repository.create_conversation("Other", model="openai_compatible::other", user_id=owner)
                elif phase == "legacy":
                    scoped = f"openai_compatible::{CLASSIC}"
                    with psycopg.connect(url) as db:
                        db.execute("UPDATE users SET default_chat_model=%s WHERE username='local:desktop-owner'", (scoped,))
                    await repository.update_settings(
                        {
                            "llm_provider": "openai_compatible",
                            "llm_model": CLASSIC,
                            "openai_compatible_base_url": "https://API.OpenAI.com.:443/v1",
                            "default_chat_model": scoped,
                            "allowed_chat_models": [scoped],
                            "anthropic_api_key": "",
                        }
                    )
                elif phase == "missing":
                    self.assertEqual(
                        current,
                        {
                            "configured": False,
                            "provider": "openai",
                            "model": CLASSIC,
                            "base_url": None,
                            "context_limit": None,
                            "has_key": False,
                            "needs": "openai_key",
                        },
                    )
                    self.assertEqual((await repository.get_settings()).llm_provider, "openai_compatible")
                    self.assertFalse(server.requests)
                    await repository.update_settings({"openai_compatible_api_key": KEY})
                else:
                    self.assertEqual(current["provider"], "openai")
                    saved = await repository.get_settings()
                    self.assertEqual(saved.openai_api_key, KEY)
                    self.assertFalse(saved.openai_compatible_api_key or saved.openai_compatible_base_url)
                    self.assertEqual(saved.allowed_chat_models, [f"openai::{CLASSIC}"])
                    self.assertEqual(saved.default_chat_model, f"openai::{CLASSIC}")
                    with psycopg.connect(url) as db:
                        self.assertEqual(
                            db.execute("SELECT default_chat_model FROM users WHERE username='local:desktop-owner'").fetchone(), (f"openai::{CLASSIC}",)
                        )
                        self.assertEqual(
                            db.execute("SELECT model FROM conversations ORDER BY title").fetchall(), [(f"openai::{CLASSIC}",), ("openai_compatible::other",)]
                        )
                    if phase == "repeat":
                        server.catalog_down = False
                        legacy = f"openai_compatible::{CLASSIC}"
                        for host, expected in (("other.example", legacy), ("api.openai.com", f"openai::{CLASSIC}")):
                            with psycopg.connect(url) as db:
                                db.execute("UPDATE conversations SET model=%s WHERE title='Matching'", (legacy,))
                                db.execute("UPDATE users SET default_chat_model=%s", (legacy,))
                            await repository.update_settings(
                                {
                                    "llm_provider": "openai_compatible",
                                    "openai_compatible_base_url": f"https://{host}/v1",
                                    "openai_compatible_api_key": "",
                                    "openai_api_key": "",
                                    "default_chat_model": legacy,
                                    "allowed_chat_models": [legacy],
                                }
                            )
                            result = await client.put(endpoint, json={"provider": "openai", "model": CLASSIC, "api_key": KEY})
                            self.assertEqual(result.status_code, 200, result.text)
                            with psycopg.connect(url) as db:
                                self.assertEqual(db.execute("SELECT model FROM conversations WHERE title='Matching'").fetchone(), (expected,))
                                self.assertEqual(db.execute("SELECT default_chat_model FROM users").fetchone(), (expected,))

    async def test_authenticated_transfers_across_desktop_restarts(self) -> None:
        if __name__ != "__main__":
            with tempfile.TemporaryDirectory() as directory:
                password = secrets.token_urlsafe(24)
                for operation in ("backup", "import", "restore"):
                    fixture = dict(
                        profile=str(Path(directory).resolve() / operation),
                        password=password,
                        key=secrets.token_urlsafe(32),
                        database_secret=secrets.token_urlsafe(32),
                    )
                    if operation == "backup":
                        self._run_fresh(phase=operation, **fixture)
                        continue
                    with self.subTest(transfer=operation):
                        self._run_fresh(phase=operation, **fixture)
                    with self.subTest(restart=operation):
                        self._run_fresh(phase="restart", **fixture)
            return

        from ragtime.core.profiles import LaunchContext, select_desktop_profile, set_desktop_database_url
        from ragtime.desktop_storage import open_desktop_storage

        fixture = json.load(sys.stdin)
        profile = Path(fixture["profile"])
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        context = LaunchContext(
            1,
            profile,
            payload,
            secrets.token_urlsafe(32),
            fixture["key"],
            fixture["database_secret"],
            profile / "cert",
            profile / "key",
        )
        select_desktop_profile(context)
        async with open_desktop_storage(profile, payload, context.database_secret) as url:
            set_desktop_database_url(url)
            await self._run_app(context, fixture["phase"], fixture["password"])

    async def _run_app(self, context: Any, phase: str, password: str) -> None:
        import httpx

        from ragtime.application import create_desktop_app
        from ragtime.desktop_backup import import_backup

        app = create_desktop_app(context, 41565)
        root = context.profile_root.parent
        archive = root / "portable.ragtime"
        history = root / "history.json"
        endpoint = "/desktop/data/transfer"
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:41565", trust_env=False) as client,
        ):
            owner = app.state.desktop_owner.id
            job = {"operation": phase, "path": str(archive), "password": password}
            if phase == "import":
                job = {"operation": "import", "path": str(history)}
            if phase != "restart":
                self.assertEqual((await client.post(endpoint, json=job)).status_code, 401)
            client.headers["Authorization"] = f"Bearer {context.launch_token}"
            self.assertEqual((await client.get("/auth/me")).json()["id"], owner)
            if phase == "restart":
                await self._check_restart(app.state, context.profile_root, history)
                return
            if phase == "backup":
                await self._seed_source(app.state)
                app.state.desktop_tools.vault = None
                for listing in ("/indexes/conversations", "/indexes/conversations/summaries"):
                    page = await client.get(listing, params={"limit": 1})
                    self.assertEqual(page.status_code, 200)
                    self.assertEqual(len(page.json()), 1)
                    self.assertNotIn("Scoped fixture", page.text)
                self.assertEqual((await client.get("/indexes/conversations/count")).json()["count"], 1)
                export = {"operation": "export", "path": str(history)}
                self.assertEqual((await client.post(endpoint, json=export, headers={"Authorization": "Bearer invalid"})).status_code, 401)
                self.assertEqual((await client.post(endpoint, json=export)).json(), {"ok": True, "imported": None})
                self.assertNotIn("Scoped fixture", history.read_text())
                self.assertEqual((await client.post(endpoint, json=job)).json(), {"ok": True, "imported": None})
                decoded = root / "decoded"
                self.assertEqual(import_backup(archive, decoded, password), context.encryption_key)
                dump = (decoded / "database.dump").read_bytes()
                self.assertTrue(dump.startswith(b"PGDMP"))
                self.assertIn(b"app_settings", dump)
                self.assertIn(b"users", dump)
                self.assertNotIn(b"conversations", dump)
                self.assertEqual((decoded / "data/history.json").read_bytes(), history.read_bytes())
                return
            if phase == "import":
                self.assertEqual((await client.post(endpoint, json=job)).json(), {"ok": True, "imported": 1})
                return
            with patch("asyncio.create_subprocess_exec") as subprocess_exec:
                with patch("ragtime.desktop_data._publish_connections", side_effect=OSError("disk full")) as publish:
                    self.assertEqual((await client.post(endpoint, json=job)).status_code, 422)
                    publish.assert_called_once()
                self._check_rollback(context.profile_root)
                self.assertEqual((await client.post(endpoint, json=job)).json(), {"ok": True, "imported": 1})
                subprocess_exec.assert_not_called()
            self.assertEqual((await client.get("/auth/me")).status_code, 409)

    async def _seed_source(self, state: Any) -> None:
        from fastapi import UploadFile
        from pydantic import SecretStr

        from ragtime.core.database import get_db
        from ragtime.desktop_connections import Connection
        from ragtime.desktop_db_types import AuthProvider, UserRole
        from ragtime.indexer.chat_attachments import store_chat_attachment_upload
        from ragtime.indexer.repository import repository

        owner = state.desktop_owner.id
        db = await get_db()
        await db.user.create(data={"username": "local:manual-only", "authProvider": AuthProvider.local, "role": UserRole.user})
        chat = await repository.create_conversation("Portable fixture", model="offline-fixture", user_id=owner)
        await repository.add_message(chat.id, "user", "Question")
        await repository.add_message(chat.id, "assistant", "Original reply")
        self.assertIsNotNone(await repository.create_conversation_branch(chat.id, 1, user_id=owner))
        await repository.add_message(chat.id, "assistant", "Alternative reply")
        upload = UploadFile(io.BytesIO(b"retained fixture"), filename="fixture.txt")
        await store_chat_attachment_upload(upload, chat.id, owner)
        scoped = await repository.create_conversation("Scoped fixture", model="offline-fixture", user_id=owner)
        state.desktop_tools.vault = ("synthetic-vault", "synthetic-user")
        state.desktop_tools._bind_scope(scoped.id, "pdm")
        await repository.update_settings(
            {
                "openai_compatible_api_key": "synthetic-provider",
                "openai_api_key": "synthetic-openai",
                "anthropic_api_key": "synthetic-anthropic",
                "openai_compatible_model_limits": {"fixture": {"context_limit": 4096}},
            }
        )
        connection = Connection(name="fixture", kind="http", host="fixture.example", port=443, path="/data", password=SecretStr("synthetic-connection"))
        with patch("ragtime.desktop_connections.execute_read", return_value={}):
            await state.connections.save(connection)

    def _check_rollback(self, profile: Path) -> None:
        import psycopg

        from ragtime.core.profiles import desktop_database_url

        with psycopg.connect(desktop_database_url()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM conversations").fetchone(), (0,))
            self.assertEqual(db.execute("SELECT count(*) FROM conversation_branches").fetchone(), (0,))
            self.assertEqual(db.execute("SELECT openai_compatible_api_key FROM app_settings").fetchone(), ("",))
        self.assertFalse((profile / "connections.json").exists())
        self.assertFalse(any((profile / "data/_tmp/chat_attachments").iterdir()))

    async def _check_restart(self, state: Any, profile: Path, history: Path) -> None:
        import psycopg

        from ragtime.core.profiles import desktop_database_url
        from ragtime.indexer.chat_attachments import resolve_chat_attachment
        from ragtime.indexer.repository import repository

        owner = state.desktop_owner.id
        body = json.loads(history.read_bytes())["history"]
        (chat,) = body["chats"]
        (attachment,) = body["attachments"]
        with psycopg.connect(desktop_database_url()) as db:
            self.assertEqual(db.execute("SELECT id FROM users").fetchall(), [(owner,)])
            self.assertEqual(db.execute("SELECT id,title,user_id FROM conversations").fetchall(), [(chat["id"], "Portable fixture", owner)])
            self.assertEqual(db.execute("SELECT conversation_id,created_by_user_id FROM conversation_branches").fetchall(), [(chat["id"], owner)])
            row = db.execute("SELECT openai_compatible_api_key FROM app_settings").fetchone()
            assert row is not None
            (encrypted,) = row
        _, file = resolve_chat_attachment(attachment["id"], chat["id"], owner)
        self.assertEqual(file.read_bytes(), b"retained fixture")
        if profile.name == "import":
            self.assertEqual(encrypted, "")
            self.assertEqual(state.connections.list(), [])
            return
        self.assertTrue(encrypted.startswith("enc::"))
        settings = await repository.get_settings()
        self.assertEqual(settings.openai_compatible_api_key, "synthetic-provider")
        self.assertEqual(settings.openai_api_key, "synthetic-openai")
        self.assertEqual(settings.anthropic_api_key, "synthetic-anthropic")
        self.assertEqual(settings.openai_compatible_model_limits["fixture"].context_limit, 4096)
        (saved,) = state.connections.list()
        self.assertNotIn("synthetic-connection", (profile / "connections.json").read_text())
        self.assertEqual(state.connections._resolve(saved["id"]).password.get_secret_value(), "synthetic-connection")

    async def test_encrypted_backup_restores_to_an_empty_owner_and_rewraps_credentials(self) -> None:
        if __name__ != "__main__":
            self._run_fresh()
            return
        import psycopg

        from ragtime.desktop_backup import export_backup, import_backup
        from ragtime.desktop_data import BackupService, wrap
        from ragtime.desktop_storage import open_desktop_storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
            source, target, archive = root / "first", root / "next", root / "portable.ragtime"
            key = secrets.token_urlsafe(32)
            password = secrets.token_urlsafe(24)
            async with open_desktop_storage(source, payload, secrets.token_urlsafe(32)) as url:
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO users(id,username) VALUES ('first','local:desktop-owner')")
                    db.execute(
                        "INSERT INTO conversations(id,title,user_id,messages) VALUES ('conversation','Example','first',%s::jsonb)",
                        (json.dumps([{"role": "user", "content": "fixture"}]),),
                    )
                    db.execute("INSERT INTO app_settings (id,openai_compatible_api_key) VALUES ('default',%s)", (wrap(key, "synthetic-private"),))
                connection = {"name": "fixture", "kind": "http", "host": "fixture.example", "port": 443, "path": "/data"}
                (source / "connections.json").write_text(json.dumps({"test": wrap(key, json.dumps(connection))}))
                from ragtime.desktop_recovery import Publication, recover_transfer

                interrupted = Publication(source)
                (interrupted.work / "private").write_text("must stay local")
                self.assertFalse(recover_transfer(source, url))
                kept = source / f"retained-transfer-{interrupted._journal.token}"
                before = _inventory(kept)
                await BackupService(source, payload, key).export(url, archive, password)
                self.assertNotIn(b"synthetic-private", archive.read_bytes())
                self.assertNotIn(key.encode(), archive.read_bytes())
                decoded = root / "legacy"
                import_backup(archive, decoded, password)
                self.assertFalse(list(decoded.rglob("retained-transfer-*")))
                settings_path = decoded / "data/provider.json"
                settings = json.loads(settings_path.read_bytes())
                for field in ("openai_api_key", "anthropic_api_key", "openai_compatible_model_limits"):
                    settings.pop(field, None)
                settings.update(llm_provider="openai_compatible", llm_model="fixture", openai_compatible_base_url="https://api.openai.com/v1")
                settings_path.write_text(json.dumps(settings))
                archive = root / "legacy.ragtime"
                export_backup(decoded, archive, password, key)
            other = secrets.token_urlsafe(32)
            async with open_desktop_storage(target, payload, secrets.token_urlsafe(32)) as url:
                _activate(target, payload, other, url)
                from ragtime.desktop_connections import Connections
                from ragtime.desktop_data import unwrap

                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO users(id,username) VALUES ('next','local:desktop-owner')")
                    db.execute("INSERT INTO app_settings (id) VALUES ('default')")
                service = BackupService(target, payload, other)
                with patch("ragtime.desktop_data._publish_connections", side_effect=OSError("disk full")), self.assertRaises(OSError):
                    await service.restore(url, archive, password)
                with psycopg.connect(url) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM conversations").fetchone(), (0,))
                    self.assertEqual(db.execute("SELECT openai_compatible_api_key FROM app_settings").fetchone(), ("",))
                self.assertEqual(await service.restore(url, archive, password), 1)
                self.assertFalse(list(target.glob("retained-transfer-*")))
                self.assertEqual(_inventory(kept), before)
                self.assertEqual(Connections(target).list()[0]["host"], "fixture.example")
                with psycopg.connect(url) as db:
                    self.assertEqual(db.execute("SELECT user_id FROM conversations").fetchone(), ("next",))
                    row = db.execute("SELECT openai_api_key, openai_compatible_api_key, default_chat_model FROM app_settings").fetchone()
                    assert row is not None
                    self.assertEqual(unwrap(other, row[0]), "synthetic-private")
                    self.assertEqual(row[1:], ("", "openai::fixture"))
                with self.assertRaises(ValueError):
                    await service.restore(url, archive, password)

    async def test_backup_restore_and_import_reopen_on_limited_disk(self) -> None:
        if __name__ != "__main__":
            for limit in _DISK_LIMITS:
                with self.subTest(limit=limit):
                    self._run_fresh(limit=limit)
            return
        import psycopg

        from ragtime.desktop_data import BackupService
        from ragtime.desktop_history import export_history, import_history
        from ragtime.desktop_storage import open_desktop_storage
        from tests.test_desktop_recovery_crash import _archive, _seed

        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        key, password, secret = (secrets.token_urlsafe(32) for _ in range(3))
        with tempfile.TemporaryDirectory() as directory, _limited_disk(json.load(sys.stdin)["limit"]):
            root = Path(directory).resolve()
            restored, imported, history = root / "restored", root / "imported", root / "history.json"
            await _archive(root, payload, password)
            async with open_desktop_storage(restored, payload, secret) as url:
                _activate(restored, payload, key, url)
                _seed(url, "second")
                service = BackupService(restored, payload, key)
                self.assertEqual(await service.restore(url, root / "portable.ragtime", password), 1)
                await service.export(url, root / "again.ragtime", password)
                export_history(url, restored, history)
            async with open_desktop_storage(imported, payload, secret) as url:
                _seed(url, "third")
                self.assertEqual(import_history(url, imported, history), 1)
            for profile in (root / "source", restored, imported):
                self.assertFalse(list(profile.glob(".transfer-*")) + list(profile.glob("retained-transfer-*")))
            for profile in (restored, imported):
                async with open_desktop_storage(profile, payload, secret, encryption_key=key) as url:
                    with psycopg.connect(url) as db:
                        self.assertEqual(db.execute("SELECT title FROM conversations").fetchall(), [("Original",)])
                self.assertEqual(next((profile / "data").rglob("source.txt")).read_bytes(), b"synthetic attachment")

    async def test_versioned_transcript_restores_branches_and_attachment_but_no_pending_actions(self) -> None:
        if __name__ != "__main__":
            self._run_fresh()
            return
        import psycopg

        from ragtime.desktop_history import export_history, import_history
        from ragtime.desktop_storage import open_desktop_storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
            source, target, archive = root / "source", root / "target", root / "transfer.json"
            async with open_desktop_storage(source, payload, secrets.token_urlsafe(32)) as url:
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO users (id,username) VALUES ('owner-a','local:desktop-owner')")
                    messages = json.dumps([{"role": "user", "content": "fixture question", "timestamp": "2026-01-01T10:00:00+00:00"}])
                    db.execute(
                        "INSERT INTO conversations (id,title,user_id,messages,active_task_id) VALUES ('chat-a','Fixture','owner-a',%s::jsonb,'pending')",
                        (messages,),
                    )
                    db.execute(
                        "INSERT INTO conversation_branches (id,conversation_id,branch_point_index,preserved_messages) VALUES ('branch-a','chat-a',0,%s::jsonb)",
                        (messages,),
                    )
                attachment_id = "a" * 32
                files = source / "data" / "_tmp" / "chat_attachments" / attachment_id
                files.mkdir(parents=True)
                (files / "source.txt").write_text("hello", encoding="utf-8")
                (files / "metadata.json").write_text(
                    json.dumps(
                        {"conversation_id": "chat-a", "user_id": "owner-a", "attachment_id": attachment_id, "stored_name": "source.txt", "filename": "part.txt"}
                    )
                )
                export_history(url, source, archive)
            self.assertNotIn("pending", archive.read_text())
            async with open_desktop_storage(target, payload, secrets.token_urlsafe(32)) as url:
                _activate(target, payload, secrets.token_urlsafe(32), url)
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO users (id,username) VALUES ('owner-b','local:desktop-owner')")
                self.assertEqual(import_history(url, target, archive), 1)
                self.assertEqual(import_history(url, target, archive), 0)
                with psycopg.connect(url) as db:
                    self.assertEqual(db.execute("SELECT title,user_id,active_task_id FROM conversations").fetchall(), [("Fixture", "owner-b", None)])
                    self.assertEqual(db.execute("SELECT count(*) FROM conversation_branches").fetchone(), (1,))
                self.assertEqual(next(target.rglob("source.txt")).read_bytes(), b"hello")
                from ragtime.indexer import chat_attachments

                restored = target / "data" / "_tmp" / "chat_attachments"
                self.assertEqual(chat_attachments.CHAT_ATTACHMENT_DIR, restored)
                await chat_attachments.cleanup_expired_chat_attachments()
                _, file = chat_attachments.resolve_chat_attachment(attachment_id, "chat-a", "owner-b")
                self.assertEqual(file.read_bytes(), b"hello")
                archive.write_text(archive.read_text().replace("Fixture", "Changed"))
                with self.assertRaises(ValueError):
                    import_history(url, target, archive)


if __name__ == "__main__":
    # Isolated packaged runs omit the checkout. Append it for tests.*, after the packaged ragtime.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    sys.modules["prisma"] = None  # type: ignore[assignment]
    unittest.main()
