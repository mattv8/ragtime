import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from ragtime import desktop_generations as generations
from ragtime.desktop_generations import abandon_upgrade, activate_upgrade, current_cluster, prepare_upgrade, previous_cluster


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    root = tmp_path / "profile"
    (root / "postgres/base").mkdir(parents=True)
    (root / "postgres/PG_VERSION").write_bytes(b"18\n")
    (root / "postgres/base/table").write_bytes(b"original")
    (root / "data").mkdir()
    (root / "data/attachment").write_bytes(b"file")
    (root / "connections.json").write_bytes(b"{}")
    return root


def test_first_upgrade_publishes_journal_before_creating_generations(profile, monkeypatch):
    mkdir = Path.mkdir
    observed = []

    def create(path, *args, **kwargs):
        if path == profile / "generations":
            observed.append(json.loads((profile / "upgrade.json").read_bytes())["state"])
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", create)
    prepare_upgrade(profile, "2")
    assert observed == ["initial"]


@pytest.mark.parametrize("kind", ["directory", "file", "dangling-link"])
def test_missing_journal_recognizes_any_generations_entry(profile, kind):
    entry = profile / "generations"
    if kind == "directory":
        entry.mkdir()
    elif kind == "file":
        entry.touch()
    else:
        entry.symlink_to(profile / "missing", target_is_directory=True)
    with pytest.raises(RuntimeError, match="can't tell which copy is current") as refusal:
        current_cluster(profile)
    assert isinstance(refusal.value, generations.MissingJournalError)


def test_pending_copy_and_abandon_preserve_both_clusters(profile):
    original = profile / "postgres"
    (profile / "paired_servers.json").write_bytes(b"enc::paired-servers")
    assert current_cluster(profile) == original
    assert previous_cluster(profile) is None
    candidate = prepare_upgrade(profile, "2")
    assert candidate.parent.parent == profile / "generations"
    assert re.fullmatch("[a-f0-9]{32}", candidate.parent.name)
    if os.name == "posix":
        assert candidate.parent.stat().st_mode & 0o077 == 0
    manifest = json.loads((candidate.parent / "manifest.json").read_bytes())
    for name in ("postgres/PG_VERSION", "postgres/base/table", "data/attachment", "connections.json", "paired_servers.json"):
        contents = (profile / name).read_bytes()
        assert (candidate.parent / name).read_bytes() == contents
        assert manifest[name] == hashlib.sha256(contents).hexdigest()
    (candidate / "base/table").write_bytes(b"partial")
    assert current_cluster(profile) == previous_cluster(profile) == original
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "3")
    abandon_upgrade(profile, candidate)
    with pytest.raises(RuntimeError):
        activate_upgrade(profile, candidate)
    assert current_cluster(profile) == original
    assert (candidate / "base/table").read_bytes() == b"partial"
    assert (original / "base/table").read_bytes() == b"original"
    assert prepare_upgrade(profile, "3") != candidate


def test_activation_retains_previous_and_next_copy_uses_current_data(profile):
    candidate = prepare_upgrade(profile, "2")
    (candidate / "base/table").write_bytes(b"migrated")
    activate_upgrade(profile, candidate)
    assert current_cluster(profile) == candidate
    assert previous_cluster(profile) == profile / "postgres"
    assert (profile / "postgres/base/table").read_bytes() == b"original"
    (candidate.parent / "data/attachment").write_bytes(b"updated")
    second = prepare_upgrade(profile, "3")
    assert (second / "base/table").read_bytes() == b"migrated"
    assert (second.parent / "data/attachment").read_bytes() == b"updated"
    activate_upgrade(profile, second)
    assert previous_cluster(profile) == candidate


@pytest.mark.parametrize("name,contents", [("postmaster.pid", b"123"), ("PG_VERSION", b"17")])
def test_rejects_busy_or_unfamiliar_cluster(profile, name, contents):
    candidate = prepare_upgrade(profile, "2")
    (candidate / name).write_bytes(contents)
    with pytest.raises(RuntimeError):
        activate_upgrade(profile, candidate)
    abandon_upgrade(profile, candidate)
    (profile / "postgres" / name).write_bytes(contents)
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "2")


def test_space_check_precedes_copy(profile, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "2")
    assert not list(profile.glob("generations/*/postgres"))


def test_refuses_corrupt_copy(profile, monkeypatch):
    copy = shutil.copytree

    def corrupt(src, dst, *args, **kwargs):
        result = copy(src, dst, *args, **kwargs)
        if Path(dst).name == "postgres":
            (Path(dst) / "base/table").write_bytes(b"corrupt!")
        return result

    monkeypatch.setattr(shutil, "copytree", corrupt)
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "2")
    assert current_cluster(profile) == profile / "postgres"


def test_rejects_links(profile):
    (profile / "data/link").symlink_to(profile / "postgres", target_is_directory=True)
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "2")


def test_rejects_reparse_points(profile, monkeypatch):
    original = Path.lstat

    def inspect(path):
        result = original(path)
        if path.name == "table":
            return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return result

    monkeypatch.setattr(Path, "lstat", inspect)
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "2")


def test_foreign_profile_and_replaced_candidate_fail_closed(profile):
    candidate = prepare_upgrade(profile, "2")
    foreign = shutil.copytree(profile, profile.parent / "other")
    with pytest.raises(RuntimeError):
        current_cluster(foreign)
    candidate.rename(candidate.parent / "displaced")
    shutil.copytree(profile / "postgres", candidate)
    with pytest.raises(RuntimeError):
        activate_upgrade(profile, candidate)


def test_missing_active_generation_never_falls_back(profile):
    candidate = prepare_upgrade(profile, "2")
    activate_upgrade(profile, candidate)
    candidate.rename(candidate.parent / "missing")
    with pytest.raises(RuntimeError):
        current_cluster(profile)


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_atomic_publication_selects_one_complete_cluster(profile, monkeypatch, committed):
    candidate = prepare_upgrade(profile, "2")
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise OSError("interrupted")

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError):
        activate_upgrade(profile, candidate)
    assert current_cluster(profile) == (candidate if committed else profile / "postgres")
    assert previous_cluster(profile) == profile / "postgres"


def test_missing_pointer_does_not_silently_revert(profile):
    activate_upgrade(profile, prepare_upgrade(profile, "2"))
    (profile / "upgrade.json").unlink()
    with pytest.raises(RuntimeError):
        current_cluster(profile)


def test_selected_cluster_rejects_nested_links_on_restart(profile):
    candidate = prepare_upgrade(profile, "2")
    activate_upgrade(profile, candidate)
    (candidate / "base/link").symlink_to(profile / "data", target_is_directory=True)
    with pytest.raises(RuntimeError):
        current_cluster(profile)


def test_copy_flush_failure_does_not_publish_candidate(profile, monkeypatch):
    sync = os.fsync

    def fail_copy(fd):
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode) and info.st_size == len(b"original"):
            raise OSError("flush failed")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_copy)
    with pytest.raises(OSError, match="flush failed"):
        prepare_upgrade(profile, "2")
    assert current_cluster(profile) == profile / "postgres"
    assert previous_cluster(profile) is None


def test_startup_abandons_interrupted_migration_without_deleting_either_copy(profile):
    candidate = prepare_upgrade(profile, "2")
    (candidate / "base/table").write_bytes(b"partial")
    assert generations.prepare_startup(profile, "2") == profile / "postgres"
    assert (candidate / "base/table").read_bytes() == b"partial"
    assert (profile / "postgres/base/table").read_bytes() == b"original"
    assert prepare_upgrade(profile, "2") != candidate


@pytest.mark.parametrize("pending", [False, True])
def test_startup_leaves_verified_dead_pid_for_postgres(profile, monkeypatch, pending):
    cluster = prepare_upgrade(profile, "2") if pending else profile / "postgres"
    pid = cluster / "postmaster.pid"
    pid.write_text(f"1234\n{cluster.resolve()}\n1700000000\n")
    monkeypatch.setattr(psutil, "pid_exists", lambda number: number != 1234)
    assert generations.prepare_startup(profile, "2") == profile / "postgres"
    assert pid.exists()
    if not pending:
        with pytest.raises(RuntimeError):
            current_cluster(profile)


@pytest.mark.parametrize("problem", ["live", "wrong-path", "malformed", "link", "replaced", "unknown"])
def test_unsafe_pending_candidate_blocks_reconciliation(profile, monkeypatch, problem):
    candidate = prepare_upgrade(profile, "2")
    journal = profile / "upgrade.json"
    pending = journal.read_bytes()
    pid = candidate / "postmaster.pid"
    if problem == "replaced":
        candidate.rename(candidate.parent / "displaced")
        shutil.copytree(profile / "postgres", candidate)
    elif problem == "link":
        pid.symlink_to(profile / "missing")
    elif problem == "malformed":
        pid.write_text("0\n")
    else:
        directory = profile / "postgres" if problem == "wrong-path" else candidate
        pid.write_text(f"{os.getpid()}\n{directory.resolve()}\n1700000000\n")
        if problem == "wrong-path":
            monkeypatch.setattr(psutil, "pid_exists", lambda _: False)
        if problem == "unknown":

            def denied(number):
                raise psutil.AccessDenied(number)

            monkeypatch.setattr(psutil, "pid_exists", denied)
    with pytest.raises(RuntimeError):
        generations.prepare_startup(profile, "2")
    assert journal.read_bytes() == pending


@pytest.fixture
def staged(profile):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-m", "ragtime.desktop_generations", "2.0.0"], cwd=profile, env=env, check=True)
    return next(profile.glob("generations/*/postgres"))


def test_activation_never_allows_destructive_rollback(profile, staged):
    original = profile / "postgres"
    assert generations.prepare_startup(profile, "2.0.0") == original
    assert generations.staged_upgrade(profile, "2.0.0") == staged
    (staged / "base/table").write_bytes(b"migrated")
    activate_upgrade(profile, staged)
    assert not generations.can_reinstall_previous(profile, "3.0.0")
    assert not generations.can_reinstall_previous(profile, "2.0.0")
    assert current_cluster(profile) == staged
    assert (original / "base/table").read_bytes() == b"original"
    assert (staged / "base/table").read_bytes() == b"migrated"


def test_staged_upgrade_rejects_external_data_changed_since_copy(profile, staged):
    (profile / "connections.json").write_text('{"later":"updated"}')
    with pytest.raises(RuntimeError):
        generations.staged_upgrade(profile, "2.0.0")
    assert current_cluster(profile) == profile / "postgres"
    assert (staged.parent / "connections.json").read_bytes() == b"{}"


def test_reinstall_eligibility_requires_a_stopped_unmodified_previous_release(profile):
    generations.record_first_install(profile, "1.0.0", "a" * 64)
    candidate = prepare_upgrade(profile, "2.0.0")
    assert generations.can_reinstall_previous(profile, "2.0.0")
    assert not generations.can_reinstall_previous(profile, "1.0.0")
    pid_file = candidate / "postmaster.pid"
    pid_file.write_text(f"{os.getpid()}\n{candidate.resolve()}\n")
    assert not generations.can_reinstall_previous(profile, "2.0.0")
    pid_file.unlink()
    abandon_upgrade(profile, candidate)
    assert generations.can_reinstall_previous(profile, "2.0.0")
    (profile / "data/attachment").write_bytes(b"new user work")
    assert not generations.can_reinstall_previous(profile, "2.0.0")
    assert (profile / "data/attachment").read_bytes() == b"new user work"


def test_reinstall_eligibility_never_trusts_the_candidate_manifest_alone(profile):
    generations.record_first_install(profile, "1.0.0", "a" * 64)
    candidate = prepare_upgrade(profile, "2.0.0")
    backup = candidate.parent / "manifest.json"
    entries = json.loads(backup.read_bytes())
    changed = profile / "postgres/base/table"
    changed.write_bytes(b"new user work")
    entries["postgres/base/table"] = hashlib.sha256(changed.read_bytes()).hexdigest()
    backup.write_text(json.dumps(entries))
    assert not generations.can_reinstall_previous(profile, "2.0.0")


def test_staging_cannot_select_a_downgrade(profile):
    generations.record_first_install(profile, "3.0.0", "a" * 64)
    with pytest.raises(RuntimeError):
        prepare_upgrade(profile, "2.0.0")
    assert current_cluster(profile) == profile / "postgres"


def test_mismatched_release_cannot_reuse_snapshot_after_original_reopens(profile, staged):
    assert generations.prepare_startup(profile, "1.0.0") == profile / "postgres"
    assert generations.staged_upgrade(profile, "1.0.0") is None
    assert generations.staged_upgrade(profile, "2.0.0") is None
    assert staged.exists()


def test_staged_candidate_is_reverified_before_handoff(profile, staged):
    (staged / "base/table").write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        generations.staged_upgrade(profile, "2.0.0")
    assert current_cluster(profile) == profile / "postgres"


def test_interrupted_staged_handoff_is_not_retried(profile, staged):
    assert generations.staged_upgrade(profile, "2.0.0") == staged
    assert generations.prepare_startup(profile, "2.0.0") == profile / "postgres"
    assert generations.staged_upgrade(profile, "2.0.0") is None
    assert staged.exists()


def test_replaced_pid_during_liveness_check_blocks_startup(profile, monkeypatch):
    cluster = profile / "postgres"
    pid = cluster / "postmaster.pid"
    pid.write_text(f"1234\n{cluster.resolve()}\n")

    def replace_pid(_):
        pid.rename(cluster / "previous.pid")
        pid.write_text(f"{os.getpid()}\n{cluster.resolve()}\n")
        return False

    monkeypatch.setattr(psutil, "pid_exists", replace_pid)
    with pytest.raises(RuntimeError):
        generations.prepare_startup(profile, "2")
    assert pid.exists()


def test_migration_inspection_does_not_recreate_missing_source_directories(tmp_path):
    from ragtime import desktop_recovery as recovery  # inline-import: keep

    source, candidate = tmp_path / "source", tmp_path / "candidate"
    source.mkdir()
    candidate.mkdir()
    batch = recovery.Publication(source)
    staged = batch.work / ("b" * 32)
    staged.mkdir()
    batch.add(staged, staged.name, Path.rename)
    recovery._write(source, batch._journal)
    (source / "data").rename(tmp_path / "moved-away")

    def inventory():
        return {p.relative_to(source): p.read_bytes() if p.is_file() else None for p in source.rglob("*")}

    before = inventory()
    recovery.carry_interrupted_transfer(source, candidate)
    assert inventory() == before
    assert not (source / "data").exists()
    assert not (candidate / "data").exists()
