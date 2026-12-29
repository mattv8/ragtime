import asyncio
import ctypes
import hashlib
import json
import os
import secrets
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import psycopg
import pytest

from ragtime import desktop_generations as generations
from ragtime import desktop_recovery as recovery
from ragtime import desktop_storage as storage
from ragtime.desktop_folder_grants import FolderGrants, GrantError, GrantIdentityError
from ragtime.desktop_migrations import DesktopMigrationError
from ragtime.desktop_storage import _boot_target, open_desktop_session, open_desktop_storage


class DeviceStat:
    def __init__(self, original, device):
        self.original = original
        self.st_dev = device

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __getitem__(self, index):
        return self.st_dev if index == 2 else self.original[index]


@pytest.fixture
def device(monkeypatch):
    current = [None]

    def wrap(original):
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            return DeviceStat(result, current[0]) if current[0] is not None else result

        return changed

    for name in ("stat", "lstat", "fstat"):
        monkeypatch.setattr(os, name, wrap(getattr(os, name)))

    scandir = os.scandir

    class Entry:
        def __init__(self, entry):
            self.entry = entry

        def __getattr__(self, name):
            return getattr(self.entry, name)

        def __fspath__(self):
            return os.fspath(self.entry)

        def stat(self, *args, **kwargs):
            result = self.entry.stat(*args, **kwargs)
            return DeviceStat(result, current[0]) if current[0] is not None else result

    class Entries:
        def __init__(self, path):
            self.entries = scandir(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.entries.close()

        def __iter__(self):
            return self

        def __next__(self):
            return Entry(next(self.entries))

        def close(self):
            self.entries.close()

    monkeypatch.setattr(os, "scandir", Entries)
    return current


@pytest.fixture(scope="session")
def database_url(tmp_path_factory):
    payload = os.environ.get("RAGTIME_DESKTOP_TEST_PAYLOAD")
    if not payload:
        pytest.skip("Needs disposable PostgreSQL and schema engine")
    runner = asyncio.Runner()
    manager = open_desktop_storage(tmp_path_factory.mktemp("identity-db").resolve(), Path(payload).resolve(), secrets.token_urlsafe(32))
    url = runner.run(manager.__aenter__())
    yield url
    runner.run(manager.__aexit__(None, None, None))
    runner.close()


@pytest.fixture
def profile(tmp_path):
    root = tmp_path / "profile"
    (root / "postgres").mkdir(parents=True)
    (root / "postgres/PG_VERSION").write_text("18")
    return root


def _tree_snapshot(root):
    result = {".": (root.lstat().st_mode, None)}
    result.update({str(p.relative_to(root)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in root.rglob("*")})
    return result


@pytest.mark.parametrize("mount", ["profile", "data"])
@pytest.mark.parametrize("damaged", [False, True])
def test_mount_refused_before_journal_read_without_changes(profile, monkeypatch, mount, damaged):
    generations.record_first_install(profile, "1", "")
    if damaged:
        (profile / "upgrade.json").write_bytes(b"{broken")
    root = profile.parent
    before = _tree_snapshot(root)
    target = profile if mount == "profile" else root
    lstat = Path.lstat
    read = Path.read_bytes

    def changed(path, *args, **kwargs):
        info = lstat(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 1) if path == target else info

    def checked_read(path):
        assert path != profile / "upgrade.json", "journal read before mount refusal"
        return read(path)

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", changed)
        context.setattr(Path, "read_bytes", checked_read)
        with pytest.raises(DesktopMigrationError, match="Another disk is mounted at Ragtime's data folder") as error:
            generations.prepare_startup(profile, "1")
        assert type(error.value).__name__ == "MountedDataError"
        assert str(error.value) == "Another disk is mounted at Ragtime's data folder. Disconnect it, then select Try again."
    assert _tree_snapshot(root) == before


@pytest.mark.parametrize("target", ["data", "profile", "parent"])
def test_mount_check_stat_failure_uses_fixed_error_without_changes(profile, monkeypatch, target):
    before = _tree_snapshot(profile.parent)
    selected = {"data": profile.parent, "profile": profile, "parent": profile.parent.parent}[target]
    lstat, stat_file = Path.lstat, Path.stat

    def lstat_checked(path, *args, **kwargs):
        if target != "parent" and path == selected:
            raise PermissionError("synthetic comparison failure")
        return lstat(path, *args, **kwargs)

    def stat_checked(path, *args, **kwargs):
        if target == "parent" and path == selected:
            raise PermissionError("synthetic comparison failure")
        return stat_file(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", lstat_checked)
        context.setattr(Path, "stat", stat_checked)
        with pytest.raises(DesktopMigrationError, match="Another disk is mounted at Ragtime's data folder") as error:
            generations.prepare_startup(profile, "1")
        assert type(error.value).__name__ == "MountedDataError"
        assert str(error.value) == "Another disk is mounted at Ragtime's data folder. Disconnect it, then select Try again."
    assert _tree_snapshot(profile.parent) == before


def test_mount_check_allows_first_run_and_device_renumbering(profile, device):
    generations.check_data_mount(profile.parent / "missing-profile")
    generations.check_data_mount(profile.parent / "missing-data" / "profile")
    with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
        generations.prepare_startup(profile.parent / "missing-profile", "1")
    generations.record_first_install(profile, "1", "")
    device[0] = profile.lstat().st_dev + 1
    assert generations.prepare_startup(profile, "1") == profile / "postgres"


def test_mount_check_follows_only_data_parent_link(tmp_path, monkeypatch):
    actual = tmp_path / "actual"
    profile = actual / "data" / "profile"
    (profile / "postgres").mkdir(parents=True)
    (profile / "postgres" / "PG_VERSION").write_text("18")
    link = tmp_path / "linked-parent"
    link.symlink_to(actual, target_is_directory=True)
    linked_profile = link / "data" / "profile"
    generations.record_first_install(linked_profile, "1", "")
    lstat = Path.lstat
    stat = Path.stat

    def checked(path, *args, **kwargs):
        assert path != link, "data parent should be followed via stat"
        return lstat(path, *args, **kwargs)

    def different_parent_device(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 1) if path == tmp_path else info

    monkeypatch.setattr(Path, "lstat", checked)
    monkeypatch.setattr(Path, "stat", different_parent_device)
    assert link.stat().st_dev != tmp_path.stat().st_dev
    assert generations.prepare_startup(linked_profile, "1") == linked_profile / "postgres"


def test_startup_allows_home_on_another_device(tmp_path, monkeypatch):
    home = tmp_path / "home"
    profile = home / "data" / "profile"
    (profile / "postgres").mkdir(parents=True)
    (profile / "postgres" / "PG_VERSION").write_text("18")
    generations.record_first_install(profile, "1", "")
    stat = Path.stat

    def different_parent_device(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 1) if path == tmp_path else info

    monkeypatch.setattr(Path, "stat", different_parent_device)
    assert home.stat().st_dev != tmp_path.stat().st_dev
    assert generations.prepare_startup(profile, "1") == profile / "postgres"


@pytest.mark.parametrize("kind", ["profile-file", "profile-link", "data-file", "data-link"])
def test_mount_check_leaves_non_directory_paths_to_existing_checks(tmp_path, kind):
    data = tmp_path / "data"
    if kind == "data-file":
        data.write_text("file")
        profile = data / "profile"
    else:
        actual = tmp_path / "actual"
        actual.mkdir()
        if kind == "data-link":
            data.symlink_to(actual, target_is_directory=True)
        else:
            data.mkdir()
        profile = data / "profile"
        if kind == "profile-file":
            profile.write_text("file")
        elif kind == "profile-link":
            profile.symlink_to(actual, target_is_directory=True)
        else:
            profile.mkdir()
    generations.check_data_mount(profile)
    if kind.startswith("profile"):
        with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
            generations.prepare_startup(profile, "1")
    elif kind == "data-file":
        with pytest.raises(NotADirectoryError):
            generations.prepare_startup(profile, "1")


@pytest.mark.parametrize("boundary", ["profile", "data"])
def test_mount_check_does_not_misclassify_reparse_points(profile, monkeypatch, boundary):
    target = profile if boundary == "profile" else profile.parent
    lstat = Path.lstat

    def reparse(path, *args, **kwargs):
        info = lstat(path, *args, **kwargs)
        if path == target:
            result = DeviceStat(info, info.st_dev)
            setattr(result, "st_file_attributes", 0x400)
            return result
        return info

    monkeypatch.setattr(Path, "lstat", reparse)
    generations.check_data_mount(profile)
    if boundary == "profile":
        with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
            generations.prepare_startup(profile, "1")


@pytest.mark.parametrize("damage", ["journal", "unreadable-journal", "cluster", "marker", "transfer", "folder-list", "unreadable-folder-list"])
def test_mount_check_preserves_non_mount_damage_errors(profile, monkeypatch, damage):
    if damage == "journal":
        (profile / "upgrade.json").write_bytes(b"{broken")
    elif damage == "unreadable-journal":
        (profile / "upgrade.json").write_bytes(b"{}")
        read = Path.read_bytes

        def unreadable(path):
            if path == profile / "upgrade.json":
                raise PermissionError("journal unavailable")
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", unreadable)
    elif damage == "cluster":
        (profile / "postgres/PG_VERSION").write_text("broken")
    elif damage == "marker":
        (profile / "postgres/postmaster.pid").write_text("broken")
    elif damage == "transfer":
        (profile / ".transfer-journal.json").write_text("{broken")
    elif damage == "unreadable-folder-list":
        (profile / "folder-grants.json").write_text("{}")
        read = Path.read_bytes

        def unreadable_list(path):
            if path == profile / "folder-grants.json":
                raise PermissionError("folder list unavailable")
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", unreadable_list)
    else:
        (profile / "folder-grants.json").write_text("{broken")
    generations.check_data_mount(profile)
    if damage == "transfer":
        with pytest.raises(DesktopMigrationError, match="Cannot verify the interrupted desktop transfer"):
            recovery._load(profile)
    elif damage == "folder-list":
        with pytest.raises(GrantError, match="folder grant store is corrupt"):
            FolderGrants(profile).list_grants()
    elif damage == "unreadable-folder-list":
        with pytest.raises(GrantError, match="folder grant store is unreadable"):
            FolderGrants(profile).list_grants()
    elif damage == "unreadable-journal":
        with pytest.raises(PermissionError, match="journal unavailable"):
            generations.prepare_startup(profile, "1")
    else:
        with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
            generations.prepare_startup(profile, "1")


@pytest.mark.parametrize("renamed", [False, True])
def test_initializing_rejects_other_build_without_changes_then_original_finishes(profile, monkeypatch, renamed):
    token = "a" * 32
    staged = profile / f".bootstrap-{token}"
    (profile / "postgres").rename(staged)

    def interrupt(*args, **kwargs):
        raise OSError("simulated interruption")

    with monkeypatch.context() as context:
        context.setattr(generations, "prepare_startup", interrupt)
        with pytest.raises(OSError, match="simulated interruption"):
            generations.begin_first_install(profile, token, "1.0.0", "b" * 64)
    if renamed:
        staged.rename(profile / "postgres")
    before = _tree_snapshot(profile.parent)
    with pytest.raises(DesktopMigrationError, match="Finish initializing with the original desktop build"):
        generations.prepare_startup(profile, "2.0.0")
    assert _tree_snapshot(profile.parent) == before
    assert generations.prepare_startup(profile, "1.0.0") == profile / "postgres"
    generations.record_first_install(profile, "1.0.0", "b" * 64)
    record = generations._load(profile)
    assert record is not None and record.state == "initial"


@pytest.mark.parametrize("state", ["staged", "pending"])
@pytest.mark.parametrize("renumbered", [False, True])
def test_prepare_startup_retains_expected_upgrade_state_after_device_change(profile, device, state, renumbered):
    generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None
    generations._publish(profile / "upgrade.json", asdict(replace(record, state=state)))
    if renumbered:
        device[0] = profile.lstat().st_dev + 1
    assert generations.prepare_startup(profile, "2") == profile / "postgres"
    reopened = generations._load(profile)
    assert reopened is not None and reopened.state == ("abandoned" if state == "pending" else "staged")


@pytest.mark.parametrize("state", ["staged", "pending"])
@pytest.mark.parametrize("target", ["old", "candidate"])
def test_prepare_startup_rejects_changed_inode_after_device_change(profile, device, monkeypatch, state, target):
    candidate = generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None
    generations._publish(profile / "upgrade.json", asdict(replace(record, state=state)))
    before = _tree_snapshot(profile.parent)
    device[0] = profile.lstat().st_dev + 1
    changed_path = profile / "postgres" if target == "old" else candidate
    lstat = Path.lstat

    def changed(path, *args, **kwargs):
        info = lstat(path, *args, **kwargs)
        if path == changed_path:
            result = DeviceStat(info, info.st_dev)
            setattr(result, "st_ino", info.st_ino + 1)
            return result
        return info

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", changed)
        with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
            generations.prepare_startup(profile, "2")
    assert _tree_snapshot(profile.parent) == before


def _remove_journal(root, version):
    if not os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"):
        pytest.skip("Needs disposable PostgreSQL")
    payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
    secret = secrets.token_urlsafe(32)

    async def exercise():
        with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
            async with open_desktop_storage(root, payload, secret) as url:
                with psycopg.connect(url) as db:
                    db.execute("INSERT INTO users(id, username, auth_provider, role) VALUES ('owner', 'local:desktop-owner', 'local', 'user')")
                    db.execute("INSERT INTO app_settings(id) VALUES ('default')")
        with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION=version):
            async with open_desktop_session(root, payload, secret) as current:
                with psycopg.connect(current.url) as db:
                    db.execute("INSERT INTO conversations(id,title,user_id,messages) VALUES ('chat','Retained','owner','[]'::jsonb)")
                    db.execute("UPDATE app_settings SET openai_compatible_base_url='https://fixture.invalid' WHERE id='default'")
                await current.activate()
                grants = FolderGrants(current.profile_root, original_root=root, saved_device=generations.saved_device(root))
                ids = []
                for name in ("one", "two"):
                    folder = root.parent / name
                    folder.mkdir()
                    (folder / "note.txt").write_text(name)
                    ids.append(grants.grant(folder))
            journal = root / "upgrade.json"
            original = generations.current_cluster(root)
            saved = journal.read_bytes()
            journal.unlink()
            return payload, secret, original, saved, ids

    return asyncio.run(exercise())


def _chat_and_settings(url):
    with psycopg.connect(url) as db:
        chat = db.execute("SELECT title FROM conversations WHERE id='chat'").fetchone()
        settings = db.execute("SELECT openai_compatible_base_url FROM app_settings WHERE id='default'").fetchone()
        return chat, settings


@pytest.fixture(scope="module")
def removed_journal(tmp_path_factory):
    root = tmp_path_factory.mktemp("journal") / "stable"
    payload, secret, original, _, ids = _remove_journal(root, "1.0.0")
    identity = original.stat()
    assert not (root / "generations").exists()

    async def reopen():
        async with open_desktop_session(root, payload, secret) as reopened:
            chat, settings = _chat_and_settings(reopened.url)
            await reopened.activate()
            grants = FolderGrants(reopened.profile_root, original_root=root, saved_device=generations.saved_device(root))
            return original, identity, reopened.mode, chat, settings, grants, ids

    with patch.dict(os.environ, RAGTIME_DESKTOP_VERSION="1.0.0"):
        return asyncio.run(reopen())


def _cluster_inventory(root):
    contents = {}
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        digest = hashlib.sha256(path.read_bytes()).digest() if path.is_file() else None
        contents[path.relative_to(root)] = (info.st_ino, info.st_mode, info.st_mtime_ns, digest)
    return contents


def _refuse_updated_profile(root, payload, secret):
    async def attempt():
        async with storage.open_desktop_session(root, payload, secret):
            pytest.fail("opened a profile without its active generation pointer")

    before = _cluster_inventory(root)
    with patch.object(storage._Cluster, "start") as start, patch.object(storage._Cluster, "initialize") as initialize:
        with pytest.raises(DesktopMigrationError) as refusal:
            asyncio.run(attempt())
        start.assert_not_called()
        initialize.assert_not_called()
    assert _cluster_inventory(root) == before
    assert str(refusal.value) == (
        "Ragtime found your saved data but can't tell which copy is current. Nothing was deleted. "
        "Put the missing upgrade.json file back and select Try again, or restore a Ragtime backup into an empty profile."
    )
    assert isinstance(refusal.value, generations.MissingJournalError)
    return before


def test_missing_journal_after_update_refuses_and_keeps_every_cluster(tmp_path, monkeypatch):
    root = tmp_path / "stable"
    monkeypatch.setenv("RAGTIME_DESKTOP_VERSION", "2.0.0")
    payload, secret, original, saved, _ = _remove_journal(root, "2.0.0")
    assert original.parent.parent == root / "generations"
    _refuse_updated_profile(root, payload, secret)
    (root / "upgrade.json").write_bytes(saved)

    async def retry():
        async with open_desktop_session(root, payload, secret) as reopened:
            assert reopened.mode == "ordinary"
            assert reopened.profile_root == original.parent
            assert _chat_and_settings(reopened.url) == (("Retained",), ("https://fixture.invalid",))

    asyncio.run(retry())


def test_empty_sibling_starts_without_changing_refused_profile(tmp_path, monkeypatch):
    root = tmp_path / "stable"
    monkeypatch.setenv("RAGTIME_DESKTOP_VERSION", "2.0.0")
    payload, secret, _, _, _ = _remove_journal(root, "2.0.0")
    before = _refuse_updated_profile(root, payload, secret)
    sibling = tmp_path / "empty"
    sibling.mkdir()

    async def fresh():
        async with open_desktop_session(sibling, payload, secrets.token_urlsafe(32)) as session:
            assert session.mode == "first"
            assert _chat_and_settings(session.url)[0] is None
            await session.confirm_owner_ready()

    asyncio.run(fresh())
    assert _cluster_inventory(root) == before


def test_missing_journal_opens_existing_chats_and_settings(removed_journal):
    _, _, _, chat, settings, _, _ = removed_journal
    assert chat == ("Retained",) and settings == ("https://fixture.invalid",)


def test_missing_journal_requires_every_folder_again(removed_journal):
    _, _, _, _, _, grants, ids = removed_journal
    assert isinstance(grants, FolderGrants), grants
    for identifier in ids:
        with pytest.raises(GrantIdentityError):
            list(grants.paths(identifier))


def test_missing_journal_never_starts_empty_profile(removed_journal):
    assert removed_journal[2] != "first"


def test_missing_journal_never_deletes_old_cluster(removed_journal):
    original, identity = removed_journal[:2]
    assert os.path.samestat(original.stat(), identity)
    assert (original / "PG_VERSION").is_file()


def _legacy_grant(profile):
    folder = profile.parent / "documents"
    folder.mkdir()
    (folder / "note.txt").write_text("available")
    old = {
        "version": 1,
        "extra": "retained",
        "grants": [{"id": "kept", "root": str(folder), "dev": profile.lstat().st_dev, "ino": folder.lstat().st_ino, "extra": "kept"}],
    }
    path = profile / "folder-grants.json"
    path.write_text(json.dumps(old))
    return folder, old


@pytest.mark.parametrize("history", ["first", "abandoned"])
def test_legacy_grant_reselected_after_upgrade_and_retry(profile, device, history):
    folder, old = _legacy_grant(profile)
    if history == "abandoned":
        prior = generations.prepare_upgrade(profile, "2")
        generations.abandon_upgrade(profile, prior)
    candidate = generations.prepare_upgrade(profile, "2")
    expected = json.loads(json.dumps(old))
    expected["grants"][0]["dev"] = 0
    assert json.loads((profile / "folder-grants.json").read_text()) == expected
    root = candidate.parent
    label = generations.saved_device(profile)
    grants = FolderGrants(root, original_root=profile, saved_device=label)
    assert grants.list_grants() == [{"id": "kept", "label": "documents"}]
    with pytest.raises(GrantIdentityError):
        list(grants.paths("kept"))
    with pytest.raises(GrantIdentityError):
        grants.read_text("kept", "note.txt")
    device[0] = profile.lstat().st_dev + 1
    with pytest.raises(GrantIdentityError):
        list(grants.paths("kept"))
    selection = grants.select(folder)
    assert selection.renew_id == "kept"
    assert grants.grant(folder, renew_id=selection.renew_id, expected=selection) == "kept"
    assert grants.read_text("kept", "note.txt") == "available"
    generations.activate_upgrade(profile, candidate)
    device[0] += 1
    restarted = FolderGrants(candidate.parent, original_root=profile, saved_device=label)
    assert restarted.read_text("kept", "note.txt") == "available"
    later = generations.prepare_upgrade(profile, "3")
    renewed = FolderGrants(later.parent, original_root=profile, saved_device=label)
    assert renewed.read_text("kept", "note.txt") == "available"


def test_first_install_rejects_prejournal_grant(profile):
    folder, _ = _legacy_grant(profile)
    (profile / "postgres").rename(profile / (".bootstrap-" + "a" * 32))
    generations.begin_first_install(profile, "a" * 32, "1", "b" * 64)
    generations.record_first_install(profile, "1", "b" * 64)
    grants = FolderGrants(profile, original_root=profile, saved_device=generations.saved_device(profile))
    assert grants.list_grants() == [{"id": "kept", "label": folder.name}]
    with pytest.raises(GrantIdentityError):
        list(grants.paths("kept"))
    with pytest.raises(GrantIdentityError):
        grants.read_text("kept", "note.txt")


def test_crash_after_grant_write_before_first_journal_is_safe(profile, monkeypatch):
    _legacy_grant(profile)
    publish = generations._publish

    def fail_journal(path, record, **kwargs):
        if path.name == "upgrade.json":
            raise OSError("simulated interruption")
        publish(path, record, **kwargs)

    monkeypatch.setattr(generations, "_publish", fail_journal)
    with pytest.raises(OSError, match="simulated interruption"):
        generations.prepare_upgrade(profile, "2")
    assert not (profile / "upgrade.json").exists()
    assert json.loads((profile / "folder-grants.json").read_text())["grants"][0]["dev"] == 0
    monkeypatch.setattr(generations, "_publish", publish)
    generations.prepare_upgrade(profile, "2")
    assert json.loads((profile / "folder-grants.json").read_text())["grants"][0]["dev"] == 0


@pytest.mark.parametrize("content", [b"{bad", b'{"version":1,"grants":[{"dev":"wrong"}]}', b'{"version":2,"grants":[]}', b"\xff", b"[" * 1200 + b"]" * 1200])
def test_malformed_grants_are_preserved_and_replaced(profile, content):
    path = profile / "folder-grants.json"
    path.write_bytes(content)
    data = generations.prepare_upgrade(profile, "2").parent
    saved = list(profile.glob("folder-grants.damaged-*.json"))
    assert len(saved) == 1 and saved[0].read_bytes() == content
    assert not path.exists()
    grants = FolderGrants(data, original_root=profile, saved_device=generations.saved_device(profile))
    assert grants.list_grants() == []
    folder = profile.parent / "new-documents"
    folder.mkdir()
    (folder / "note.txt").write_text("new")
    grant_id = grants.grant(folder)
    reopened = FolderGrants(data, original_root=profile, saved_device=generations.saved_device(profile))
    assert reopened.read_text(grant_id, "note.txt") == "new"


@pytest.mark.parametrize("method", ["upgrade", "bootstrap", "record"])
def test_damaged_grants_preserved_before_first_journal(profile, method):
    path = profile / "folder-grants.json"
    path.write_bytes(b"{damaged")
    if method == "upgrade":
        data = generations.prepare_upgrade(profile, "2").parent
    elif method == "bootstrap":
        token = "a" * 32
        (profile / "postgres").rename(profile / f".bootstrap-{token}")
        generations.begin_first_install(profile, token, "1", "b" * 64)
        data = profile
    else:
        generations.record_first_install(profile, "1", "")
        data = profile
    saved = list(profile.glob("folder-grants.damaged-*.json"))
    assert len(saved) == 1 and saved[0].read_bytes() == b"{damaged"
    grants = FolderGrants(data, original_root=profile, saved_device=generations.saved_device(profile))
    assert grants.list_grants() == []
    folder = profile.parent / "documents"
    folder.mkdir()
    (folder / "note.txt").write_text("new")
    grant_id = grants.grant(folder)
    saved[0].write_text(
        json.dumps({"version": 1, "grants": [{"id": "old", "root": str(folder), "dev": generations.saved_device(profile), "ino": folder.stat().st_ino}]})
    )
    reopened = FolderGrants(data, original_root=profile, saved_device=generations.saved_device(profile))
    assert reopened.list_grants() == [{"id": grant_id, "label": "documents"}]
    with pytest.raises(GrantError):
        reopened.read_text("old", "note.txt")
    assert reopened.read_text(grant_id, "note.txt") == "new"


def test_damaged_grants_survive_crash_before_journal(profile, monkeypatch):
    path = profile / "folder-grants.json"
    path.write_bytes(b"{broken")
    publish = generations._publish

    def fail_journal(target, record, **kwargs):
        if target.name == "upgrade.json":
            raise OSError("interrupted")
        return publish(target, record, **kwargs)

    with monkeypatch.context() as temporary:
        temporary.setattr(generations, "_publish", fail_journal)
        with pytest.raises(OSError, match="interrupted"):
            generations.prepare_upgrade(profile, "2")
    assert not path.exists() and not (profile / "upgrade.json").exists()
    saved = list(profile.glob("folder-grants.damaged-*.json"))
    assert len(saved) == 1 and saved[0].read_bytes() == b"{broken"
    generations.prepare_upgrade(profile, "2")
    assert saved[0].read_bytes() == b"{broken"


@pytest.mark.skipif(not os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), reason="Needs disposable PostgreSQL and schema engine")
def test_damaged_grants_preserve_postgres_chats_and_settings(tmp_path):
    async def check():
        root = (tmp_path / "postgres-profile").resolve()
        payload = Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]).resolve()
        secret = secrets.token_urlsafe(32)
        async with open_desktop_storage(root, payload, secret) as url:
            with psycopg.connect(url) as db:
                db.execute("INSERT INTO users(id, username, auth_provider, role) VALUES ('owner', 'local:desktop-owner', 'local', 'user')")
                db.execute(
                    "INSERT INTO app_settings(id, openai_compatible_base_url) VALUES ('default', 'https://fixture.invalid') "
                    "ON CONFLICT (id) DO UPDATE SET openai_compatible_base_url = EXCLUDED.openai_compatible_base_url"
                )
                db.execute("INSERT INTO conversations(id, title, user_id, messages) VALUES ('chat', 'Retained', 'owner', '[]'::jsonb)")
        (root / "upgrade.json").unlink()
        (root / "folder-grants.json").write_bytes(b"{broken")
        async with open_desktop_storage(root, payload, secret) as url:
            with psycopg.connect(url) as db:
                assert db.execute("SELECT title FROM conversations WHERE id='chat'").fetchone() == ("Retained",)
                assert db.execute("SELECT openai_compatible_base_url FROM app_settings WHERE id='default'").fetchone() == ("https://fixture.invalid",)
        assert next(root.glob("folder-grants.damaged-*.json")).read_bytes() == b"{broken"

    asyncio.run(check())


def test_journalled_profile_grants_are_not_rewritten(profile):
    generations.record_first_install(profile, "1", "")
    _legacy_grant(profile)
    path = profile / "folder-grants.json"
    before = path.read_bytes()
    generations.prepare_upgrade(profile, "2")
    assert path.read_bytes() == before


def test_windows_prejournal_grants_are_untouched(profile, monkeypatch):
    _legacy_grant(profile)
    path = profile / "folder-grants.json"
    before = path.read_bytes()
    native_os = generations.os

    class WindowsOS:
        name = "nt"

        def __getattr__(self, key):
            return getattr(native_os, key)

    monkeypatch.setattr(generations, "os", WindowsOS())
    generations._reset_prejournal_grants(profile)
    assert path.read_bytes() == before


def test_record_first_install_without_record_resets_grants(profile):
    _legacy_grant(profile)
    generations.record_first_install(profile, "1", "")
    assert json.loads((profile / "folder-grants.json").read_text())["grants"][0]["dev"] == 0


@pytest.mark.parametrize("method", ["upgrade", "bootstrap", "record"])
def test_unreadable_prejournal_grants_block_then_retry(profile, monkeypatch, method):
    _legacy_grant(profile)
    path = profile / "folder-grants.json"
    original = path.read_bytes()
    token = "a" * 32
    if method == "bootstrap":
        (profile / "postgres").rename(profile / f".bootstrap-{token}")

    def open_first_journal():
        if method == "upgrade":
            return generations.prepare_upgrade(profile, "2").parent
        if method == "bootstrap":
            generations.begin_first_install(profile, token, "1", "b" * 64)
        else:
            generations.record_first_install(profile, "1", "")
        return profile

    before = {str(p.relative_to(profile)): p.read_bytes() if p.is_file() else None for p in profile.rglob("*")}
    open_file = os.open

    def unreadable(p, *args, **kwargs):
        if p == path:
            raise PermissionError("synthetic read failure")
        return open_file(p, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(os, "open", unreadable)
        with pytest.raises(DesktopMigrationError, match="Cannot read the saved folder list") as caught:
            open_first_journal()
        assert isinstance(caught.value.__cause__, PermissionError)
    assert not (profile / "upgrade.json").exists()
    assert path.read_bytes() == original
    assert {str(p.relative_to(profile)): p.read_bytes() if p.is_file() else None for p in profile.rglob("*")} == before
    data = open_first_journal()
    grants = FolderGrants(data, original_root=profile, saved_device=generations.saved_device(profile))
    with pytest.raises(GrantIdentityError):
        list(grants.paths("kept"))
    with pytest.raises(GrantIdentityError):
        grants.read_text("kept", "note.txt")


@pytest.mark.parametrize("method", ["upgrade", "bootstrap", "record"])
def test_prejournal_grant_write_failure_prevents_journal(profile, monkeypatch, method):
    _legacy_grant(profile)
    path = profile / "folder-grants.json"
    before = path.read_bytes()
    publish = generations._publish
    token = "a" * 32
    if method == "bootstrap":
        (profile / "postgres").rename(profile / f".bootstrap-{token}")

    def open_first_journal():
        if method == "upgrade":
            return generations.prepare_upgrade(profile, "2").parent
        if method == "bootstrap":
            generations.begin_first_install(profile, token, "1", "b" * 64)
        else:
            generations.record_first_install(profile, "1", "")
        return profile

    def fail_grants(target, value, **kwargs):
        if target == path:
            raise OSError("synthetic write failure")
        return publish(target, value, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(generations, "_publish", fail_grants)
        with pytest.raises(DesktopMigrationError, match="Cannot read the saved folder list"):
            open_first_journal()
    assert not (profile / "upgrade.json").exists()
    assert path.read_bytes() == before
    data = open_first_journal()
    grants = FolderGrants(data, original_root=profile, saved_device=generations.saved_device(profile))
    with pytest.raises(GrantIdentityError):
        list(grants.paths("kept"))


@pytest.mark.skipif(not os.getenv("RAGTIME_DESKTOP_TEST_PAYLOAD"), reason="Needs desktop payload")
def test_record_retry_uses_upgrade_path_at_startup(profile, monkeypatch):
    _legacy_grant(profile)
    path = profile / "folder-grants.json"
    open_file = os.open

    def unreadable(target, *args, **kwargs):
        if target == path:
            raise PermissionError("synthetic read failure")
        return open_file(target, *args, **kwargs)

    with monkeypatch.context() as temporary:
        temporary.setattr(os, "open", unreadable)
        with pytest.raises(DesktopMigrationError):
            generations.record_first_install(profile, "1.0.0", "")
    assert (profile / "postgres/PG_VERSION").is_file()
    assert not (profile / "upgrade.json").exists()
    candidate, mode, _ = _boot_target(profile, Path(os.environ["RAGTIME_DESKTOP_TEST_PAYLOAD"]), "1.0.0")
    assert mode == "upgrade"
    grants = FolderGrants(candidate.parent, original_root=profile, saved_device=generations.saved_device(profile))
    with pytest.raises(GrantIdentityError):
        list(grants.paths("kept"))


@pytest.mark.parametrize("damaged", [False, True])
def test_sync_failure_after_change_is_retried_before_journal(profile, monkeypatch, damaged):
    _legacy_grant(profile)
    path = profile / "folder-grants.json"
    if damaged:
        path.write_bytes(b"{broken")
    sync = generations._sync_directory
    remaining_failures = 2

    def fail_sync(directory):
        nonlocal remaining_failures
        if directory == profile and remaining_failures:
            remaining_failures -= 1
            raise OSError("synthetic sync error")
        return sync(directory)

    with monkeypatch.context() as temporary:
        temporary.setattr(generations, "_sync_directory", fail_sync)
        for _ in range(2):
            with pytest.raises(DesktopMigrationError, match="Cannot read the saved folder list"):
                generations.record_first_install(profile, "1", "")
            assert not (profile / "upgrade.json").exists()
    assert not (profile / "upgrade.json").exists()
    if damaged:
        assert not path.exists()
        assert list(profile.glob("folder-grants.damaged-*.json"))[0].read_bytes() == b"{broken"
    else:
        assert json.loads(path.read_text())["grants"][0]["dev"] == 0
    generations.record_first_install(profile, "1", "")
    grants = FolderGrants(profile, original_root=profile, saved_device=generations.saved_device(profile))
    if damaged:
        assert grants.list_grants() == []
    else:
        with pytest.raises(GrantIdentityError):
            list(grants.paths("kept"))


@pytest.mark.parametrize("kind", ["directory", "link"])
def test_link_or_directory_grant_store_is_set_aside_without_following(profile, kind):
    path = profile / "folder-grants.json"
    outside = profile.parent / "outside"
    outside.write_text("unchanged")
    if kind == "link":
        path.symlink_to(outside)
    else:
        path.mkdir()
        (path / "entry").write_text("unchanged")
    generations.record_first_install(profile, "1", "")
    saved = list(profile.glob("folder-grants.damaged-*.json"))
    assert len(saved) == 1 and not path.exists()
    assert outside.read_text() == "unchanged"
    if kind == "link":
        assert saved[0].is_symlink()
    else:
        assert (saved[0] / "entry").read_text() == "unchanged"


@pytest.mark.parametrize(
    "content",
    [
        b"{}",
        b'{"version":1,"grants":[]}',
        b'{"version":2,"grants":[]}',
        b'{"version":1,"grants":[1]}',
        b'{"version":1,"grants":[{"id":"x","root":"/tmp","dev":1,"ino":2},{}]}',
        b'{"version":1,"grants":[{"root":"/tmp","dev":1,"ino":2}]}',
        b'{"version":1,"grants":[{"id":1,"root":"/tmp","dev":1,"ino":2}]}',
        b'{"version":1,"grants":[{"id":"x","root":1,"dev":1,"ino":2}]}',
        b'{"version":1,"grants":[{"id":"x","root":"/tmp","dev":"1","ino":2}]}',
        b'{"version":1,"grants":[{"id":"x","root":"/tmp","dev":1,"ino":"2"}]}',
        b'{"version":1,"grants":[{"id":"x","root":"/tmp","dev":true,"ino":2}]}',
        b"\xff",
        b"[" * 1200 + b"]" * 1200,
    ],
)
def test_damaged_detection_matches_grant_store(profile, content):
    path = profile / "folder-grants.json"
    path.write_bytes(content)
    try:
        FolderGrants(profile).list_grants()
        refused = False
    except (GrantError, RecursionError):
        refused = True
    generations.record_first_install(profile, "1", "")
    assert bool(list(profile.glob("folder-grants.damaged-*.json"))) == refused


def test_damaged_grant_name_collision_preserves_existing_file(profile, monkeypatch):
    path = profile / "folder-grants.json"
    path.write_bytes(b"{broken")
    existing = profile / f"folder-grants.damaged-{'a' * 32}.json"
    existing.write_bytes(b"previous data")
    monkeypatch.setattr(generations.secrets, "token_hex", lambda size: "a" * 32)
    with pytest.raises(DesktopMigrationError, match="Cannot read the saved folder list"):
        generations.record_first_install(profile, "1", "")
    assert path.read_bytes() == b"{broken"
    assert existing.read_bytes() == b"previous data"
    assert not (profile / "upgrade.json").exists()


def test_damaged_grant_set_aside_without_libc_rename(profile, monkeypatch):
    path = profile / "folder-grants.json"
    path.write_bytes(b"{broken")

    def unavailable(*args, **kwargs):
        raise OSError("exclusive rename unavailable")

    monkeypatch.setattr(ctypes, "CDLL", unavailable)
    generations.record_first_install(profile, "1", "")
    assert next(profile.glob("folder-grants.damaged-*.json")).read_bytes() == b"{broken"
    assert not path.exists()


def test_saved_device_without_journal(profile):
    assert generations.saved_device(profile) is None


def test_mount_preflight_windows_is_noop(profile, monkeypatch):
    native_os = generations.os

    class WindowsOS:
        name = "nt"

        def __getattr__(self, name):
            return getattr(native_os, name)

    monkeypatch.setattr(generations, "os", WindowsOS())
    monkeypatch.setattr(Path, "lstat", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected stat")))
    generations.check_data_mount(profile)


@pytest.mark.parametrize(
    "operation",
    [
        "saved_device",
        "current_cluster",
        "prepare_startup",
        "begin_first_install",
        "initializing",
        "record_first_install",
        "requires_upgrade",
        "staged_upgrade",
        "can_reinstall_previous",
        "previous_cluster",
        "prepare_upgrade",
        "pending_source",
        "activate_upgrade",
        "activate_running_upgrade",
        "abandon_upgrade",
        "finish_unactivated",
    ],
)
def test_public_journal_entrypoints_refuse_mount_before_journal(profile, monkeypatch, operation):
    generations.record_first_install(profile, "1", "")
    journal = profile / "upgrade.json"
    journal.write_bytes(b"{damaged")
    before = journal.read_bytes()
    previous = Path.lstat
    read = Path.read_bytes

    def mounted(path, *args, **kwargs):
        info = previous(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 1) if path == profile else info

    def forbid_journal(path):
        assert path != journal, "journal was read before mount refusal"
        return read(path)

    candidate = profile / "candidate"
    calls = {
        "saved_device": lambda: generations.saved_device(profile),
        "current_cluster": lambda: generations.current_cluster(profile),
        "prepare_startup": lambda: generations.prepare_startup(profile, "1"),
        "begin_first_install": lambda: generations.begin_first_install(profile, "a" * 32, "1", "b" * 64),
        "initializing": lambda: generations.initializing(profile, "b" * 64),
        "record_first_install": lambda: generations.record_first_install(profile, "1", ""),
        "requires_upgrade": lambda: generations.requires_upgrade(profile, "1", ""),
        "staged_upgrade": lambda: generations.staged_upgrade(profile, "1"),
        "can_reinstall_previous": lambda: generations.can_reinstall_previous(profile, "1"),
        "previous_cluster": lambda: generations.previous_cluster(profile),
        "prepare_upgrade": lambda: generations.prepare_upgrade(profile, "2"),
        "pending_source": lambda: generations.pending_source(profile, candidate),
        "activate_upgrade": lambda: generations.activate_upgrade(profile, candidate),
        "activate_running_upgrade": lambda: generations.activate_running_upgrade(profile, candidate, 1, ""),
        "abandon_upgrade": lambda: generations.abandon_upgrade(profile, candidate),
        "finish_unactivated": lambda: generations.finish_unactivated(profile, candidate),
    }
    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", mounted)
        context.setattr(Path, "read_bytes", forbid_journal)
        if operation == "can_reinstall_previous":
            assert calls[operation]() is False
        else:
            with pytest.raises(DesktopMigrationError, match="Another disk is mounted at Ragtime's data folder"):
                calls[operation]()
    assert journal.read_bytes() == before


@pytest.mark.parametrize("journalled", [False, True])
@pytest.mark.parametrize("foreign", ["source", "version", "data", "attachment", "settings"])
def test_upgrade_refuses_foreign_copy_content_without_changes(profile, monkeypatch, journalled, foreign):
    if journalled:
        generations.record_first_install(profile, "1", "")
    (profile / "folder-grants.json").write_text('{"version":1,"grants":[]}')
    (profile / "postgres/foreign").mkdir()
    (profile / "postgres/foreign/file").write_text("database")
    (profile / "data/attachments").mkdir(parents=True)
    (profile / "data/attachments/file").write_text("attachment")
    (profile / "connections.json").write_text("connections")
    foreign_path = {
        "source": profile / "postgres/foreign",
        "version": profile / "postgres/PG_VERSION",
        "data": profile / "data",
        "attachment": profile / "data/attachments/file",
        "settings": profile / "connections.json",
    }[foreign]

    def snapshot():
        result = {".": (profile.lstat().st_mode, None)}
        result.update({str(path.relative_to(profile)): (path.lstat().st_mode, path.read_bytes() if path.is_file() else None) for path in profile.rglob("*")})
        return result

    before = snapshot()
    lstat = Path.lstat
    iterdir = Path.iterdir
    open_file = Path.open

    def foreign_stat(path, *args, **kwargs):
        info = lstat(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 1) if path == foreign_path else info

    def checked_iterdir(path):
        assert path != foreign_path, "foreign directory was listed"
        return iterdir(path)

    def checked_open(path, *args, **kwargs):
        assert path != foreign_path, "foreign file was opened"
        return open_file(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", foreign_stat)
        context.setattr(Path, "iterdir", checked_iterdir)
        context.setattr(Path, "open", checked_open)
        with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
            generations.prepare_upgrade(profile, "2")
    assert snapshot() == before


def test_preflight_folder_grant_stat_error_preserves_retry_message(profile, monkeypatch):
    path = profile / "folder-grants.json"
    path.write_text('{"version":1,"grants":[]}')
    previous = Path.lstat

    def inaccessible(current, *args, **kwargs):
        if current == path:
            raise PermissionError("synthetic stat failure")
        return previous(current, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", inaccessible)
        with pytest.raises(DesktopMigrationError, match="Cannot read the saved folder list") as caught:
            generations.prepare_upgrade(profile, "2")
        assert isinstance(caught.value.__cause__, PermissionError)
    assert not (profile / "upgrade.json").exists()


@pytest.fixture
def split_profile(profile, monkeypatch, request):
    state, mount = request.param
    source = profile / "postgres"
    if state == "active":
        source = profile / "generations" / ("a" * 32) / "postgres"
        source.mkdir(parents=True)
        (source / "PG_VERSION").write_text("18")
        (source.parent / "data").mkdir()
        (source.parent / "data/file").write_text("data")
    foreign = profile / "generations" if mount == "generations" else (source.parent if state == "active" else source)
    previous = Path.lstat
    offset = [1]

    def changed(path, *args, **kwargs):
        info = previous(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + offset[0]) if path == foreign or foreign in path.parents else info

    monkeypatch.setattr(Path, "lstat", changed)
    profile_id = generations._directory(profile)
    source_id = generations._directory(source)
    if state == "initial":
        record = generations._Journal(profile_id, "initial", "1", "", source_id)
    else:
        record = generations._Journal(
            profile_id, "active", "1", "", generations._directory(profile / "postgres"), candidate="a" * 32, candidate_id=source_id, manifest_digest="a" * 64
        )
    generations._publish(profile / "upgrade.json", asdict(record))
    return source, source_id, profile_id, offset


@pytest.mark.parametrize("split_profile", [("initial", "source"), ("active", "source"), ("active", "generations")], indirect=True)
def test_split_journal_upgrade_activate_restart_and_upgrade_again(profile, split_profile):
    source, source_id, profile_id, _ = split_profile
    candidate = generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None and record.profile_id == profile_id and record.old_id == source_id
    assert record.candidate_id == generations._directory(candidate)
    generations.activate_upgrade(profile, candidate)
    assert generations.prepare_startup(profile, "2") == candidate
    later = generations.prepare_upgrade(profile, "3")
    assert later != source
    generations.activate_upgrade(profile, later)
    assert generations.prepare_startup(profile, "3") == later


@pytest.mark.parametrize("split_profile", [("initial", "source"), ("active", "generations")], indirect=True)
def test_split_journal_abandon_retry_and_changed_device_refused(profile, split_profile):
    _, source_id, _, offset = split_profile
    candidate = generations.prepare_upgrade(profile, "2")
    generations.abandon_upgrade(profile, candidate)
    retry = generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None and record.old_id == source_id
    generations.abandon_upgrade(profile, retry)

    def snapshot():
        return {str(p.relative_to(profile)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in profile.rglob("*")}

    before = snapshot()
    offset[0] = 2
    with pytest.raises(DesktopMigrationError):
        generations.prepare_upgrade(profile, "2")
    offset[0] = 1
    assert snapshot() == before


@pytest.mark.parametrize("split_profile", [("initial", "source"), ("active", "generations")], indirect=True)
def test_split_journal_refuses_nested_foreign_device(profile, split_profile, monkeypatch):
    source, _, _, _ = split_profile
    foreign = source / "foreign"
    foreign.mkdir()
    (foreign / "file").write_text("contents")

    def snapshot():
        return {str(p.relative_to(profile)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in profile.rglob("*")}

    before = snapshot()
    lstat = Path.lstat
    iterdir = Path.iterdir

    def changed(path, *args, **kwargs):
        info = lstat(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 10) if path == foreign else info

    def refuse_listing(path):
        assert path != foreign, "foreign directory was listed"
        return iterdir(path)

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", changed)
        context.setattr(Path, "iterdir", refuse_listing)
        with pytest.raises(DesktopMigrationError):
            generations.prepare_upgrade(profile, "2")
    assert snapshot() == before


def test_no_journal_split_source_is_refused_without_changes(profile, monkeypatch):
    source = profile / "postgres"
    original = Path.lstat

    def changed(path, *args, **kwargs):
        info = original(path, *args, **kwargs)
        return DeviceStat(info, info.st_dev + 1) if path == source else info

    before = {str(p.relative_to(profile)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in profile.rglob("*")}
    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", changed)
        with pytest.raises(DesktopMigrationError):
            generations.prepare_upgrade(profile, "2")
    assert {str(p.relative_to(profile)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in profile.rglob("*")} == before


@pytest.mark.parametrize("target", ["profile", "old", "candidate"])
@pytest.mark.parametrize("split_profile", [("active", "generations")], indirect=True)
def test_split_journal_refuses_changed_saved_inode(profile, split_profile, monkeypatch, target):
    source, _, _, _ = split_profile
    target_path = {"profile": profile, "old": profile / "postgres", "candidate": source}[target]
    before = {str(p.relative_to(profile)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in profile.rglob("*")}
    original = Path.lstat

    def changed(path, *args, **kwargs):
        info = original(path, *args, **kwargs)
        if path == target_path:
            result = DeviceStat(info, info.st_dev)
            setattr(result, "st_ino", info.st_ino + 1)
            return result
        return info

    with monkeypatch.context() as context:
        context.setattr(Path, "lstat", changed)
        with pytest.raises(DesktopMigrationError):
            generations.prepare_upgrade(profile, "2")
    assert {str(p.relative_to(profile)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None) for p in profile.rglob("*")} == before


def test_device_simulation_covers_path_and_handle(profile, device):
    original = profile.lstat().st_dev
    device[0] = original + 1
    with (profile / "postgres/PG_VERSION").open("rb") as stream:
        assert os.fstat(stream.fileno()).st_dev == device[0]
    assert profile.stat().st_dev == profile.lstat().st_dev == device[0]
    with os.scandir(profile) as entries:
        assert next(entries).stat().st_dev == device[0]


def test_initial_survives_multiple_device_changes(profile, device):
    generations.record_first_install(profile, "1", "")
    journal = (profile / "upgrade.json").read_bytes()
    original = profile.lstat().st_dev
    for number in (original + 1, original + 2, original):
        device[0] = number
        assert generations.current_cluster(profile) == profile / "postgres"
        assert generations.saved_device(profile) == original
        assert (profile / "upgrade.json").read_bytes() == journal


def test_upgrade_keeps_original_device_label(profile, device):
    generations.record_first_install(profile, "1", "")
    original = profile.lstat().st_dev
    device[0] = original + 1
    candidate = generations.prepare_upgrade(profile, "2")
    journal = json.loads((profile / "upgrade.json").read_text())
    assert {journal[key].split(":")[0] for key in ("profile_id", "old_id", "candidate_id")} == {str(original)}
    device[0] = original
    assert generations._directory(profile) == journal["profile_id"]
    assert generations._directory(profile / "postgres") == journal["old_id"]
    assert generations._directory(candidate) == journal["candidate_id"]


@pytest.mark.parametrize("directory", [False, True])
def test_interrupted_publication_remains_owned_after_device_change(profile, device, directory):
    original = profile.lstat().st_dev
    device[0] = original + 1
    transfer = recovery.Publication(profile)
    item = transfer.work / "item"
    name = "a" * 32 if directory else "connections.json"
    if directory:
        item.mkdir()
        (item / "file").write_text("content")
    else:
        item.write_text("content")
    transfer.add(item, name, os.rename)
    destination = recovery._destination(profile, name)
    item.rename(destination)
    recovery._write(profile, transfer._journal)
    device[0] = original + 2
    journal = recovery._load(profile)
    assert journal is not None
    assert [path for path, _ in recovery._owned(profile, journal)] == [destination]


@pytest.mark.parametrize("state", ["staged", "pending", "active", "abandoned"])
def test_upgrade_states_survive_device_change(profile, device, state):
    candidate = generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None
    generations._publish(profile / "upgrade.json", asdict(replace(record, state=state)))
    before = (profile / "upgrade.json").read_bytes()
    original = profile.lstat().st_dev
    expected = candidate if state == "active" else profile / "postgres"
    for number in (original + 1, original + 2, original):
        device[0] = number
        assert generations.current_cluster(profile) == expected
        assert (profile / "upgrade.json").read_bytes() == before


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("restart", [1, 2, 0])
def test_initializing_survives_device_change(profile, device, renamed, restart):
    token = "a" * 32
    staged = profile / f".bootstrap-{token}"
    (profile / "postgres").rename(staged)
    record = generations._Journal(generations._directory(profile), "initializing", "1", "", generations._directory(staged), schema="a" * 64, bootstrap=token)
    generations._publish(profile / "upgrade.json", asdict(record))
    if renamed:
        staged.rename(profile / "postgres")
    original = profile.lstat().st_dev
    device[0] = original + restart
    assert generations.prepare_startup(profile, "1") == profile / "postgres"
    generations.record_first_install(profile, "1", "a" * 64)
    assert generations.saved_device(profile) == int(record.profile_id.split(":")[0])


def test_mixed_label_journal_retains_exact_matching(profile, device):
    candidate = generations.prepare_upgrade(profile, "2")
    journal_path = profile / "upgrade.json"
    record = json.loads(journal_path.read_text())
    record["candidate_id"] = f"{int(record['candidate_id'].split(':')[0]) + 1}:{candidate.lstat().st_ino}"
    journal_path.write_text(json.dumps(record))
    device[0] = profile.lstat().st_dev + 1
    with pytest.raises(RuntimeError):
        generations.current_cluster(profile)


@pytest.mark.parametrize("field", ["profile_id", "old_id", "candidate_id"])
def test_malformed_identity_is_refused(profile, field):
    generations.prepare_upgrade(profile, "2")
    path = profile / "upgrade.json"
    record = json.loads(path.read_text())
    record[field] = "1:2\n"
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError):
        generations.saved_device(profile)


@pytest.mark.parametrize("field", ["profile_id", "old_id", "candidate_id"])
@pytest.mark.parametrize(
    "invalid",
    [
        "01:2",
        "1:02",
        "-1:2",
        "+1:2",
        "1: 2",
        "1:2\n",
        "١:2",
        "1:٢",
        ":2",
        "1:",
        "12",
        "1:2:3",
        f"{2**64}:2",
        f"1:{2**128}",
        pytest.param("9" * 5001 + ":2", id="oversized-device"),
        pytest.param("1:" + "9" * 5001, id="oversized-inode"),
        None,
    ],
)
def test_invalid_journal_identity_rejected_without_changes(profile, field, invalid):
    generations.prepare_upgrade(profile, "2")
    path = profile / "upgrade.json"
    record = json.loads(path.read_text())
    record[field] = invalid
    path.write_text(json.dumps(record))
    before = path.read_bytes()
    for load in (generations._load, generations.saved_device, lambda root: generations.prepare_startup(root, "2")):
        with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
            load(profile)
        assert path.read_bytes() == before


def test_maximum_identity_values_load_and_match(profile, monkeypatch):
    maximum = f"{2**64 - 1}:{2**128 - 1}"
    monkeypatch.setattr(generations, "_directory", lambda path: maximum)
    generations.record_first_install(profile, "1", "")
    record = generations._load(profile)
    assert record is not None and record.profile_id == maximum
    assert generations.saved_device(profile) == 2**64 - 1
    assert generations.prepare_startup(profile, "1") == profile / "postgres"


def test_large_inode_profile_recorded_and_reloaded(profile, monkeypatch):
    directory = generations._directory
    inode = 2**64 + 123

    def large_inode(path):
        identity = directory(path)
        return f"{identity.partition(':')[0]}:{inode}" if path == profile else identity

    monkeypatch.setattr(generations, "_directory", large_inode)
    generations.record_first_install(profile, "1", "")
    record = generations._load(profile)
    assert record is not None and record.profile_id.endswith(f":{inode}")
    assert generations.prepare_startup(profile, "1") == profile / "postgres"


def test_empty_candidate_identity_is_valid_for_initial_profile(profile):
    generations.record_first_install(profile, "1", "")
    record = generations._load(profile)
    assert record is not None and record.candidate_id == ""
    assert generations.prepare_startup(profile, "1") == profile / "postgres"


@pytest.mark.parametrize("identity, valid", [("0:0", True), (f"{2**64 - 1}:{2**128 - 1}", True), (None, False), (1, False)])
def test_valid_identity_handles_boundaries_and_non_strings(identity, valid):
    assert generations._valid_identity(identity) is valid


@pytest.mark.parametrize("identity", ["01:2", f"{2**64}:2", f"1:{2**128}", pytest.param("9" * 5001 + ":2", id="oversized")])
def test_identity_matches_refuses_noncanonical_or_out_of_range(identity):
    with pytest.raises(DesktopMigrationError, match="Unrecognized desktop storage generation"):
        generations._identity_matches(identity, identity, identity.partition(":")[0], exact=True)


def test_mixed_labels_require_exact_cluster_and_profile_identity(profile, monkeypatch):
    candidate = generations.prepare_upgrade(profile, "2")
    journal = profile / "upgrade.json"
    record = json.loads(journal.read_text())
    device, inode = record["candidate_id"].split(":")
    record["candidate_id"] = f"{int(device) + 1}:{inode}"
    journal.write_text(json.dumps(record))
    directory = generations._directory

    def mixed_directory(path):
        if path == candidate:
            return record["candidate_id"]
        return directory(path)

    monkeypatch.setattr(generations, "_directory", mixed_directory)
    assert generations.prepare_startup(profile, "2") == profile / "postgres"
    loaded = generations._load(profile)
    assert loaded is not None
    assert loaded.cluster(profile, loaded.candidate, loaded.candidate_id) == candidate
    for field in ("profile_id", "old_id", "candidate_id"):
        label, number = record[field].split(":")
        for identity in (f"{int(label) + 2}:{number}", f"{label}:{int(number) + 1}"):
            changed = record.copy()
            changed[field] = identity
            journal.write_text(json.dumps(changed))
            with pytest.raises(DesktopMigrationError):
                generations.prepare_startup(profile, "2")
    journal.write_text(json.dumps(record))


def test_moved_profile_gives_fixed_message(profile):
    generations.record_first_install(profile, "1", "")
    copy = shutil.copytree(profile, profile.parent / "copy")
    with pytest.raises(RuntimeError, match="This Ragtime data was moved or restored outside Ragtime"):
        generations.current_cluster(copy)


def test_replaced_cluster_refused_after_device_change(profile, device):
    generations.record_first_install(profile, "1", "")
    (profile / "postgres").rename(profile / "displaced")
    shutil.copytree(profile / "displaced", profile / "postgres")
    device[0] = profile.lstat().st_dev + 1
    with pytest.raises(RuntimeError):
        generations.current_cluster(profile)


@pytest.mark.parametrize("target", ["postgres", "generations", "generation", "candidate"])
def test_mount_over_cluster_or_generation_is_refused(profile, device, monkeypatch, target):
    candidate = generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None
    generations._publish(profile / "upgrade.json", asdict(replace(record, state="active")))
    device[0] = profile.lstat().st_dev + 1
    mounted = {
        "postgres": profile / "postgres",
        "generations": profile / "generations",
        "generation": candidate.parent,
        "candidate": candidate,
    }[target]
    previous = Path.lstat

    def lstat(path, *args, **kwargs):
        result = previous(path, *args, **kwargs)
        return DeviceStat(result, result.st_dev + 1) if path == mounted else result

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(RuntimeError):
        generations.current_cluster(profile)


def test_transfer_on_another_device_is_not_owned(profile, device, monkeypatch):
    transfer = recovery.Publication(profile)
    item = transfer.work / "item"
    item.write_text("content")
    transfer.add(item, "connections.json", os.rename)
    destination = profile / "connections.json"
    item.rename(destination)
    recovery._write(profile, transfer._journal)
    device[0] = profile.lstat().st_dev + 1
    previous = Path.lstat

    def lstat(path, *args, **kwargs):
        result = previous(path, *args, **kwargs)
        return DeviceStat(result, result.st_dev + 1) if path == destination else result

    monkeypatch.setattr(Path, "lstat", lstat)
    journal = recovery._load(profile)
    assert journal is not None
    assert list(recovery._owned(profile, journal)) == []


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("committed", [False, True])
def test_recovery_after_device_change(profile, device, monkeypatch, directory, carried, committed):
    transfer = recovery.Publication(profile)
    item = transfer.work / "item"
    name = "a" * 32 if directory else "connections.json"
    if directory:
        item.mkdir()
        (item / "file").write_text("content")
    else:
        item.write_text("content")
    transfer.add(item, name, os.rename)
    destination = recovery._destination(profile, name)
    item.rename(destination)
    recovery._write(profile, transfer._journal)
    device[0] = profile.lstat().st_dev + 1
    if carried:
        candidate = profile.parent / "candidate"
        candidate.mkdir()
        new_destination = recovery._destination(candidate, name)
        new_destination.parent.mkdir(parents=True, exist_ok=True)
        if directory:
            shutil.copytree(destination, new_destination)
        else:
            shutil.copy2(destination, new_destination)
        recovery.carry_interrupted_transfer(profile, candidate)
        profile, destination = candidate, new_destination
    device[0] += 1

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute(self, query, *args):
            return self

        def fetchone(self):
            return (True,) if committed else None

    monkeypatch.setattr(psycopg, "connect", lambda url: Connection())
    assert recovery.recover_transfer(profile, "unused") is committed
    assert destination.exists() is committed


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("restart", [1, 2, 0])
def test_real_transaction_recovery_across_restarts(database_url, profile, device, directory, carried, committed, restart):
    original = profile.lstat().st_dev + 10
    device[0] = original
    transfer = recovery.Publication(profile)
    item = transfer.work / "item"
    name = "a" * 32 if directory else "connections.json"
    if directory:
        item.mkdir()
        (item / "source.txt").write_text("content")
        (item / "metadata.json").write_text(json.dumps({"attachment_id": name, "stored_name": "source.txt", "size_bytes": 7}))
    else:
        item.write_text("{}")
    transfer.add(item, name, os.rename)
    with psycopg.connect(database_url) as db:
        transfer.publish(db)
        if not committed:
            db.rollback()
    destination = recovery._destination(profile, name)
    if carried:
        device[0] = original + 1
        candidate = profile.parent / "candidate"
        candidate.mkdir()
        copied = recovery._destination(candidate, name)
        copied.parent.mkdir(parents=True, exist_ok=True)
        if directory:
            shutil.copytree(destination, copied)
        else:
            shutil.copy2(destination, copied)
        recovery.carry_interrupted_transfer(profile, candidate)
        profile, destination = candidate, copied
    device[0] = original + restart
    assert recovery.recover_transfer(profile, database_url, encryption_key="a" * 32) is committed
    assert destination.exists() is committed


@pytest.mark.parametrize("case", ["swapped", "link", "missing", "malformed", "foreign_candidate", "profile_mount"])
def test_refusals_after_device_change(profile, device, monkeypatch, case):
    candidate = generations.prepare_upgrade(profile, "2")
    record = generations._load(profile)
    assert record is not None
    generations._publish(profile / "upgrade.json", asdict(replace(record, state="active")))
    original = profile.lstat().st_dev
    device[0] = original + 1
    if case == "swapped":
        old = profile / "postgres"
        old.rename(profile / "displaced")
        candidate.rename(old)
        (profile / "displaced").rename(candidate)
    elif case == "link":
        candidate.rename(candidate.parent / "displaced")
        candidate.symlink_to(profile / "postgres", target_is_directory=True)
    elif case == "missing":
        (profile / "upgrade.json").unlink()
    elif case == "malformed":
        (profile / "upgrade.json").write_text("{")
    elif case == "foreign_candidate":
        other = profile.parent / "other"
        (other / "postgres").mkdir(parents=True)
        (other / "postgres/PG_VERSION").write_text("18")
        foreign = generations.prepare_upgrade(other, "2")
        candidate.rename(candidate.parent / "displaced")
        foreign.rename(candidate)
    else:
        previous = Path.lstat

        def lstat(path, *args, **kwargs):
            result = previous(path, *args, **kwargs)
            return DeviceStat(result, result.st_dev + 1) if path == profile else result

        monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(RuntimeError):
        generations.current_cluster(profile)
