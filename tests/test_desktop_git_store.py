import os
from dataclasses import replace

import pytest

from ragtime.desktop_git_store import DesktopGitStore, GitSourceRecord

SHA = "a" * 40


@pytest.fixture
def store(tmp_path):
    return DesktopGitStore(tmp_path)


@pytest.fixture
def record():
    return GitSourceRecord("source", "Example", "https://example.com/repo", "main", SHA)


def test_persistence_and_private_atomic_write(store, record, monkeypatch):
    store.save_record(record)
    assert DesktopGitStore(store.base_dir.parent.parent).get_record("source") == record
    if os.name == "posix":
        assert store.sources_file.stat().st_mode & 0o777 == 0o600
    original = store.sources_file.read_bytes()
    monkeypatch.setattr(os, "replace", lambda *_: (_ for _ in ()).throw(OSError("failed")))
    with pytest.raises(OSError):
        store.save_record(replace(record, label="Changed"))
    assert store.sources_file.read_bytes() == original


def test_crud_and_corrupt_store(store, record):
    store.save_record(record)
    store.save_record(replace(record, label="Changed"))
    assert len(store.list_records()) == 1
    assert store.delete_record("source")
    assert not store.delete_record("source")
    with pytest.raises(KeyError):
        store.get_record("source")
    store.sources_file.write_text("{bad")
    with pytest.raises(ValueError):
        store.list_records()


@pytest.mark.parametrize("bad", ["../outside", "", ".hidden", "a/b", "a" * 129])
def test_invalid_identifiers(store, bad):
    with pytest.raises(ValueError):
        store.draft_dir(bad)
    with pytest.raises(ValueError):
        store.snapshot_dir(bad, SHA)


@pytest.mark.parametrize("bad", ["A" * 40, "a" * 39, "../escape", "g" * 40])
def test_invalid_commit(store, bad):
    with pytest.raises(ValueError):
        store.snapshot_dir("source", bad)


def test_cleanup_and_prune(store, record):
    store.save_record(record)
    active = store.snapshot_dir("source", SHA)
    active.mkdir(parents=True)
    stale = store.snapshot_dir("source", "b" * 40)
    stale.mkdir()
    unknown = store.snapshot_dir("other", SHA)
    unknown.mkdir(parents=True)
    store.draft_dir("draft").mkdir(parents=True)
    assert store.cleanup_orphans() == {"source"}
    assert active.is_dir() and not stale.exists() and not unknown.exists()
    assert not store.draft_dir("draft").exists()
    stale.mkdir()
    store.prune_old_snapshots("source", SHA)
    assert active.is_dir() and not stale.exists()


def test_snapshot_reads_and_filters(store, record, tmp_path):
    store.save_record(record)
    root = store.snapshot_dir("source", SHA)
    root.mkdir(parents=True)
    (root / "ok.md").write_text("hello")
    (root / "code.py").write_text("print(1)")
    (root / "bad.py").write_bytes(b"a\0b")
    (root / "sensitive.txt").write_text("password=secret")
    (root / "large.txt").write_bytes(b"x" * (2 * 1024 * 1024 + 1))
    (root / ".hidden.txt").write_text("hidden")
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    assert store.read_snapshot_text("source", "ok.md") == "hello"
    assert store.read_snapshot_text("source", "code.py") == "print(1)"
    for name in ("../ok.md", ".hidden.txt", "link.txt", "large.txt", "bad.py", "sensitive.txt"):
        with pytest.raises((ValueError, OSError)):
            store.read_snapshot_text("source", name)
    assert ("ok.md", 5) in store.list_snapshot_files("source")
    assert all(not name.startswith(".") and name != "link.txt" for name, _ in store.list_snapshot_files("source"))
    store.save_record(replace(record, include_code=False, exclude_patterns=("*.md",)))
    for name in ("ok.md", "code.py"):
        with pytest.raises(ValueError):
            store.read_snapshot_text("source", name)


def test_snapshot_source_directory_symlink_is_rejected(store, record, tmp_path):
    store.save_record(record)
    external = tmp_path / "external"
    (external / SHA).mkdir(parents=True)
    (external / SHA / "ok.txt").write_text("outside")
    store.snapshots_dir.mkdir(parents=True)
    (store.snapshots_dir / record.id).symlink_to(external, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        store.read_snapshot_text(record.id, "ok.txt")


def test_publication_journal_is_private_and_round_trips(store, record):
    pending = replace(record, commit_sha="b" * 40, label="Pending")
    store.save_pending(pending, "pub-1")
    assert store.list_pending() == {"source": (pending, "pub-1")}
    if os.name == "posix":
        assert (store.pending_dir / "source.json").stat().st_mode & 0o777 == 0o600
    store.clear_pending("source")
    assert store.list_pending() == {}


def test_same_commit_publications_are_distinguished_by_publication_id(store, record):
    # A same-SHA options refresh shares the commit but must not share the publication identity.
    store.save_pending(replace(record, include_code=True), "pub-2")
    assert store.list_pending()["source"] == (replace(record, include_code=True), "pub-2")
    assert store.list_pending()["source"][1] != "pub-1"


@pytest.mark.parametrize("bad", ["", "../escape", "has space", "a" * 129])
def test_publication_journal_rejects_invalid_publication_ids(store, record, bad):
    with pytest.raises(ValueError):
        store.save_pending(record, bad)
    assert store.list_pending() == {}


def test_corrupt_publication_journal_is_rejected(store):
    store.pending_dir.mkdir(parents=True)
    (store.pending_dir / "source.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        store.list_pending()


def test_delete_clears_the_publication_journal(store, record):
    store.save_record(record)
    store.save_pending(replace(record, commit_sha="b" * 40), "pub-1")
    assert store.delete_record("source")
    assert store.list_pending() == {}


def test_cleanup_keeps_the_settled_and_journaled_snapshots(store, record):
    store.save_record(record)
    candidate = "b" * 40
    store.save_pending(replace(record, commit_sha=candidate), "pub-1")
    for sha in (SHA, candidate, "c" * 40):
        store.snapshot_dir("source", sha).mkdir(parents=True)
    # A journal entry for a source missing from sources.json keeps only its own candidate.
    store.save_pending(replace(record, id="ghost", commit_sha="d" * 40), "pub-2")
    for sha in ("d" * 40, "e" * 40):
        store.snapshot_dir("ghost", sha).mkdir(parents=True)
    store.snapshot_dir("gone", SHA).mkdir(parents=True)
    assert store.cleanup_orphans() == {"source"}
    assert store.snapshot_dir("source", SHA).is_dir()
    assert store.snapshot_dir("source", candidate).is_dir()
    assert not store.snapshot_dir("source", "c" * 40).exists()
    assert store.snapshot_dir("ghost", "d" * 40).is_dir()
    assert not store.snapshot_dir("ghost", "e" * 40).exists()
    assert not (store.snapshots_dir / "gone").exists()


def test_tree_manifest_round_trips_and_is_pruned_with_snapshots(store, record):
    store.save_record(record)
    store.save_tree_manifest("source", SHA, [("a.md", 5), ("src/b.py", 9)], skipped=2, scanned=4)
    assert store.load_tree_manifest("source", SHA) == ([("a.md", 5), ("src/b.py", 9)], 2, 4)
    if os.name == "posix":
        assert (store.trees_dir / "source" / f"{SHA}.json").stat().st_mode & 0o777 == 0o600
    assert store.load_tree_manifest("source", "b" * 40) is None
    store.save_tree_manifest("source", "b" * 40, [], skipped=0, scanned=0)
    store.prune_old_snapshots("source", "b" * 40)
    assert store.load_tree_manifest("source", SHA) is None
    assert store.load_tree_manifest("source", "b" * 40) == ([], 0, 0)
    store.remove_source_snapshots("source")
    assert store.load_tree_manifest("source", "b" * 40) is None


def test_corrupt_tree_manifest_reads_as_absent(store, record):
    store.save_record(record)
    store.save_tree_manifest("source", SHA, [("a.md", 5)], skipped=0, scanned=1)
    (store.trees_dir / "source" / f"{SHA}.json").write_text("{bad", encoding="utf-8")
    assert store.load_tree_manifest("source", SHA) is None
