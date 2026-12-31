from __future__ import annotations

import contextlib
import inspect
import json
import os
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

from ragtime import desktop_folder_grants as module
from ragtime.desktop_documents import DESKTOP_SUFFIXES, document_text
from ragtime.desktop_folder_grants import FolderGrants, GrantError

MIB = 1024 * 1024


def _saved_grants(profile: Path, label: int) -> FolderGrants:
    if "saved_device" in inspect.signature(FolderGrants).parameters:
        return FolderGrants(profile, original_root=profile, saved_device=label)
    return FolderGrants(profile)


@unittest.skipIf(os.name == "nt", "folder grants are POSIX-only until a Windows handle pin exists")
class FolderGrantTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.profile = self.base / "profile"
        self.profile.mkdir()
        self.folder = self.base / "notes"
        self.folder.mkdir()
        self.outside = self.base / "outside"
        self.outside.mkdir()
        (self.outside / "secret.txt").write_text("outside secret", encoding="utf-8")
        (self.folder / "a.txt").write_text("alpha", encoding="utf-8")
        self.grants = FolderGrants(self.profile)

    def test_patterns_persist_and_empty_patterns_keep_legacy_bytes(self) -> None:
        grant_id = self.grants.grant(self.folder)
        store = self.profile / module.STORE_FILE_NAME
        original = store.read_bytes()
        self.grants.configure(grant_id, file_patterns=[], exclude_patterns=[])
        self.assertEqual(store.read_bytes(), original)
        self.grants.configure(grant_id, file_patterns=[" ./a.txt "], exclude_patterns=["sub/**"])
        self.assertEqual(FolderGrants(self.profile).full_options(grant_id)["file_patterns"], ["a.txt"])
        self.assertEqual(self.grants.full_options(grant_id)["exclude_patterns"], ["sub/**"])
        self.assertEqual(self.grants.options(grant_id), ("hybrid", False))

    def test_invalid_stored_patterns_fail_closed(self) -> None:
        self.grants.grant(self.folder)
        store = self.profile / module.STORE_FILE_NAME
        original = json.loads(store.read_text())
        for value in ("*.txt", [1], ["bad\0glob"]):
            payload = json.loads(json.dumps(original))
            payload["grants"][0]["file_patterns"] = value
            store.write_text(json.dumps(payload))
            with self.subTest(value=value), self.assertRaises(GrantError):
                self.grants.list_grants()

    def test_draft_pin_refuses_overlap_without_saving(self) -> None:
        with self.assertRaises(GrantError):
            self.grants.pin_draft_root(self.profile)
        self.assertFalse((self.profile / module.STORE_FILE_NAME).exists())

    def test_analysis_truncates_without_reading_contents(self) -> None:
        root, identity = self.grants.pin_draft_root(self.folder)
        with mock.patch.object(module, "MAX_TRAVERSAL_ENTRIES", 0), mock.patch.object(module.os, "read", side_effect=AssertionError):
            result = self.grants.analyze_pinned(root, identity)
        self.assertTrue(result["truncated"])
        self.assertTrue(result["over_limit"])

    def test_analysis_filters_and_skips_invalid_files_without_reading(self) -> None:
        (self.folder / "empty.txt").write_bytes(b"")
        (self.folder / "code.py").write_text("print(1)")
        (self.folder / ".hidden.txt").write_text("hidden")
        os.symlink(self.outside / "secret.txt", self.folder / "link.txt")
        root, identity = self.grants.pin_draft_root(self.folder)
        with mock.patch.object(module.os, "read", side_effect=AssertionError):
            result = self.grants.analyze_pinned(root, identity, file_patterns=["*.txt"])
        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["skipped_files"], 4)

    def test_windows_network_error_is_translated(self) -> None:
        path = self.folder
        with (
            mock.patch.object(module.os, "name", "nt"),
            mock.patch.object(module.windows, "pinned_root", side_effect=module.windows.NetworkDriveError),
            self.assertRaises(module.GrantNetworkDriveError),
        ):
            module._pin_root(path)

    def test_excluded_directory_walk_matches_filtered_inventory(self) -> None:
        (self.folder / "sub").mkdir()
        (self.folder / "sub" / "x.txt").write_text("x")
        grant_id = self.grants.grant(self.folder)
        unfiltered = set(self.grants.paths(grant_id))
        self.grants.configure(grant_id, exclude_patterns=["sub/**"])
        self.assertEqual(set(self.grants.paths(grant_id)), {p for p in unfiltered if not p.startswith("sub/")})

    def test_grant_returns_random_id_and_lists_basename_only(self) -> None:
        grant_id = self.grants.grant(self.folder)
        other_id = self.grants.grant(self.folder)

        self.assertGreaterEqual(len(grant_id), 32)
        self.assertNotEqual(grant_id, other_id)
        listing = self.grants.list_grants()
        self.assertIn({"id": grant_id, "label": "notes"}, listing)
        self.assertNotIn(str(self.folder), json.dumps(listing))

    def test_pin_root_refuses_swap_between_first_and_last_stat(self) -> None:
        original_lstat = os.lstat
        first = True

        def swap(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            nonlocal first
            result = original_lstat(path, *args, **kwargs)
            if Path(path) == self.folder and first:
                first = False
                self.folder.rename(self.base / "moved")
                self.folder.mkdir()
            return result

        with mock.patch.object(module.os, "lstat", side_effect=swap):
            with self.assertRaises(GrantError):
                self.grants.grant(self.folder)

    def test_upgraded_profile_cannot_grant_previous_data_or_reuse_an_old_grant_to_it(self) -> None:
        candidate = self.profile / "generations" / "next"
        candidate.mkdir(parents=True)
        old_data = self.profile / "data"
        old_data.mkdir()
        (old_data / "private.txt").write_text("not indexed")
        stale = FolderGrants(candidate).grant(old_data)
        grants = FolderGrants(candidate, protected_roots=(self.profile,))
        for path in (self.profile, old_data, candidate):
            with self.assertRaises(GrantError):
                grants.grant(path)
        self.assertEqual(grants.list_grants(), [])
        with self.assertRaises(GrantError):
            grants.read_text(stale, "private.txt")

    def test_reads_allowed_utf8_text_types(self) -> None:
        for name in ("b.txt", "c.MD", "d.csv", "e.json", "f.log"):
            (self.folder / name).write_text(f"content of {name} é", encoding="utf-8")
        grant_id = self.grants.grant(self.folder)

        for name in ("b.txt", "c.MD", "d.csv", "e.json", "f.log"):
            with self.subTest(name=name):
                self.assertEqual(self.grants.read_text(grant_id, name), f"content of {name} é")

    def test_rejects_disallowed_suffixes(self) -> None:
        (self.folder / "run.py").write_text("print(1)", encoding="utf-8")
        (self.folder / "tool.exe").write_bytes(b"MZ")
        grant_id = self.grants.grant(self.folder)

        for name in ("run.py", "tool.exe", "a"):
            with self.subTest(name=name), self.assertRaises(GrantError):
                self.grants.read_text(grant_id, name)

    def test_legacy_options_are_read_only_and_renewal_cannot_enable_code(self) -> None:
        grant_id = self.grants.grant(self.folder)
        store = self.profile / module.STORE_FILE_NAME
        payload = json.loads(store.read_text())
        entry = payload["grants"][0]
        entry.pop("search_mode", None)
        entry.pop("include_code", None)
        legacy = json.dumps(payload)
        store.write_text(legacy)
        with mock.patch.object(FolderGrants, "_profile_device", side_effect=AssertionError):
            self.assertEqual(FolderGrants(self.profile).options(grant_id), ("hybrid", False))
        self.assertEqual(store.read_text(), legacy)
        self.grants.grant(self.folder, renew_id=grant_id, search_mode="text", include_code=True)
        self.assertEqual(self.grants.options(grant_id), ("hybrid", False))

    def test_code_is_per_grant_and_preserved_on_restart_and_renewal(self) -> None:
        label = self.profile.stat().st_dev + 1000
        grants = _saved_grants(self.profile, label)
        grant_id = grants.grant(self.folder, search_mode="text", include_code=True)
        other = grants.grant(self.folder)
        (self.folder / "run.PY").write_text("print('é')\n")
        grants.grant(self.folder, renew_id=grant_id)
        reopened = _saved_grants(self.profile, label)
        self.assertEqual(reopened.options(grant_id), ("text", True))
        snapshot = reopened.list_snapshot()[0][1]
        self.assertEqual((snapshot.search_mode, snapshot.include_code), ("text", True))
        self.assertEqual(reopened.read_text(grant_id, "run.PY"), "print('é')\n")
        self.assertIn("run.PY", reopened.paths(grant_id))
        self.assertNotIn("run.PY", reopened.paths(other))
        self.assertTrue(module.is_folder_code("run.PY"))
        self.assertFalse(module.is_folder_code("a.txt"))
        self.assertNotIn(".py", DESKTOP_SUFFIXES)
        with self.assertRaises(ValueError):
            document_text("run.PY", b"print(1)")
        reopened.configure(grant_id, include_code=False)
        self.assertEqual(grants.options(grant_id), ("text", False))
        self.assertNotIn("run.PY", grants.paths(grant_id))
        with self.assertRaises(GrantError):
            grants.read_text(grant_id, "run.PY")
        reopened.configure(other, include_code=True)
        reopened.configure(other, search_mode="text")
        self.assertEqual(grants.options(other), ("text", True))
        self.assertEqual(_saved_grants(self.profile, label).read_text(other, "a.txt"), "alpha")

    def test_cannot_enable_code_on_replaced_folder(self) -> None:
        grant_id = self.grants.grant(self.folder)
        self.folder.rename(self.base / "original")
        self.folder.mkdir()
        with self.assertRaises(GrantError):
            self.grants.configure(grant_id, include_code=True)
        self.assertEqual(self.grants.options(grant_id), ("hybrid", False))

    def test_invalid_stored_options_fail_closed(self) -> None:
        grant_id = self.grants.grant(self.folder)
        store = self.profile / module.STORE_FILE_NAME
        raw = store.read_text()
        for key, value in (("include_code", 1), ("include_code", "false"), ("search_mode", "auto")):
            payload = json.loads(raw)
            payload["grants"][0][key] = value
            store.write_text(json.dumps(payload))
            with self.subTest(key=key, value=value), self.assertRaises(GrantError):
                list(self.grants.paths(grant_id))

    def test_opted_in_code_still_requires_safe_paths_and_bounded_utf8(self) -> None:
        grant_id = self.grants.grant(self.folder, include_code=True)
        (self.folder / "credentials").mkdir()
        os.symlink(self.outside / "secret.txt", self.folder / "linked.py")
        for path in ("credentials/run.py", "secrets.js", "credentials.json", ".hidden.py", "app.db", "binary.exe"):
            (self.folder / path).write_bytes(b"test")
        self.assertEqual(list(self.grants.paths(grant_id)), ["a.txt"])
        for path in ("credentials/run.py", "secrets.js", "credentials.json", ".hidden.py", "linked.py", "../outside/run.py", "app.db"):
            with self.subTest(path=path), self.assertRaises(GrantError):
                self.grants.read_text(grant_id, path)
        for data in (b"\xff", b"a\x00", b"x" * (2 * MIB + 1)):
            (self.folder / "bad.py").write_bytes(data)
            with self.assertRaises(GrantError):
                self.grants.read_text(grant_id, "bad.py")

    def test_inventory_signature_tracks_changes_and_permissions(self) -> None:
        grant_id = self.grants.grant(self.folder)
        path = self.folder / "a.txt"
        path.chmod(0o600)
        before = dict(self.grants.inventory(grant_id))
        self.assertTrue(before["a.txt"])
        self.assertEqual(before, dict(self.grants.inventory(grant_id)))
        path.write_text("updated")
        changed = dict(self.grants.inventory(grant_id))
        self.assertNotEqual(before, changed)
        path.chmod(0o400)
        self.assertNotEqual(changed, dict(self.grants.inventory(grant_id)))

    def test_rejects_unsafe_relative_paths(self) -> None:
        grant_id = self.grants.grant(self.folder)
        unsafe = [
            "../outside/secret.txt",
            str(self.folder / "a.txt"),
            "sub/../a.txt",
            "sub\\a.txt",
            ".hidden.txt",
            "sub/.h/a.txt",
            "",
            "a//b.txt",
            "a\x00.txt",
            "C:a.txt",
            "trailing/",
            "./a.txt",
        ]

        for relative_path in unsafe:
            with self.subTest(relative_path=relative_path), self.assertRaises(GrantError):
                self.grants.read_text(grant_id, relative_path)

    def test_unknown_and_revoked_grants_are_rejected(self) -> None:
        grant_id = self.grants.grant(self.folder)

        with self.assertRaises(GrantError):
            self.grants.read_text("missing-grant", "a.txt")
        self.assertTrue(self.grants.revoke(grant_id))
        self.assertFalse(self.grants.revoke(grant_id))
        self.assertEqual(self.grants.list_grants(), [])
        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "a.txt")
        with self.assertRaises(GrantError):
            list(self.grants.paths(grant_id))

    def test_grants_and_revocations_survive_restart(self) -> None:
        label = self.profile.stat().st_dev
        self.grants = _saved_grants(self.profile, label)
        grant_id = self.grants.grant(self.folder)

        restarted = _saved_grants(self.profile, label)
        self.assertEqual(restarted.read_text(grant_id, "a.txt"), "alpha")
        self.assertTrue(restarted.revoke(grant_id))

        after_second_restart = FolderGrants(self.profile)
        self.assertEqual(after_second_restart.list_grants(), [])
        with self.assertRaises(GrantError):
            after_second_restart.read_text(grant_id, "a.txt")

    def test_own_disk_label_survives_changed_device_numbers(self) -> None:
        label = self.profile.stat().st_dev + 1000
        grants = _saved_grants(self.profile, label)
        grant_id = grants.grant(self.folder)
        payload = json.loads((self.profile / module.STORE_FILE_NAME).read_text())
        self.assertEqual(payload["grants"][0]["dev"], label)
        reopened = _saved_grants(self.profile, label)
        self.assertEqual(list(reopened.paths(grant_id)), ["a.txt"])
        self.assertEqual(reopened.read_text(grant_id, "a.txt"), "alpha")

    def test_legacy_grant_survives_two_device_changes_and_rejects_mount(self) -> None:
        label = self.profile.stat().st_dev
        inode = self.folder.stat().st_ino
        grant_id = self.grants.grant(self.folder)
        store = self.profile / module.STORE_FILE_NAME
        payload = json.loads(store.read_text())
        payload["grants"][0]["dev"] = label
        store.write_text(json.dumps(payload))
        real_fstat = os.fstat

        def device_stat(fd: int, device: int) -> os.stat_result:
            value = real_fstat(fd)
            if value.st_ino != inode:
                return value
            parts = list(value)
            parts[2] = device
            return os.stat_result(parts)

        for device in (label + 100, label + 200, label):
            reopened = _saved_grants(self.profile, label)
            with (
                mock.patch.object(reopened, "_profile_device", return_value=device, create=True),
                mock.patch.object(module.os, "fstat", side_effect=lambda fd: device_stat(fd, device)),
            ):
                self.assertEqual(reopened.read_text(grant_id, "a.txt"), "alpha")
                self.assertEqual(list(reopened.paths(grant_id)), ["a.txt"])
            with (
                mock.patch.object(reopened, "_profile_device", return_value=device, create=True),
                mock.patch.object(module.os, "fstat", side_effect=lambda fd: device_stat(fd, device + 1)),
            ):
                with self.assertRaises(GrantError):
                    reopened.read_text(grant_id, "a.txt")
                with self.assertRaises(GrantError):
                    list(reopened.paths(grant_id))

    def test_saved_grant_without_label_fails_closed(self) -> None:
        grant_id = self.grants.grant(self.folder)
        reopened = FolderGrants(self.profile)
        with self.assertRaises(GrantError):
            reopened.read_text(grant_id, "a.txt")
        with self.assertRaises(GrantError):
            list(reopened.paths(grant_id))

    def test_other_disk_missing_then_returned_requires_reselection(self) -> None:
        grant_id = self.grants.grant(self.folder)
        self.folder.rename(self.base / "disconnected")
        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "a.txt")
        (self.base / "disconnected").rename(self.folder)
        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "a.txt")

    def test_own_disk_missing_then_returned_remains_authorized(self) -> None:
        label = self.profile.stat().st_dev
        grants = _saved_grants(self.profile, label)
        grant_id = grants.grant(self.folder)
        self.folder.rename(self.base / "disconnected")
        with self.assertRaises(GrantError):
            grants.require_current(grant_id)
        (self.base / "disconnected").rename(self.folder)
        self.assertEqual(grants.read_text(grant_id, "a.txt"), "alpha")

    def test_changed_folder_forgets_selection(self) -> None:
        grant_id = self.grants.grant(self.folder)
        self.folder.rename(self.base / "original")
        self.folder.mkdir()
        with self.assertRaises(GrantError):
            list(self.grants.paths(grant_id))
        self.folder.rmdir()
        (self.base / "original").rename(self.folder)
        with self.assertRaises(GrantError):
            self.grants.require_current(grant_id)

    def test_other_disk_replacement_seen_then_original_returned_is_refused(self) -> None:
        grant_id = self.grants.grant(self.folder)
        self.folder.rename(self.base / "disconnected")
        self.folder.mkdir()
        with self.assertRaises(GrantError):
            self.grants.require_current(grant_id)
        self.folder.rmdir()
        (self.base / "disconnected").rename(self.folder)
        with self.assertRaises(GrantError):
            list(self.grants.paths(grant_id))

    def test_permission_denied_does_not_forget_selected_identity(self) -> None:
        grant_id = self.grants.grant(self.folder)
        real_open = os.open

        def deny(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            if path == self.folder:
                raise PermissionError("denied")
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(module.os, "open", side_effect=deny), self.assertRaises(GrantError):
            self.grants.require_current(grant_id)
        self.assertEqual(self.grants.read_text(grant_id, "a.txt"), "alpha")

    def test_other_disk_with_old_label_is_never_saved_as_own(self) -> None:
        label = self.folder.stat().st_dev
        grants = _saved_grants(self.profile, label)
        with mock.patch.object(grants, "_profile_device", return_value=label + 1, create=True):
            grant_id = grants.grant(self.folder)
        payload = json.loads((self.profile / module.STORE_FILE_NAME).read_text())
        self.assertEqual(payload["grants"][0]["dev"], 0)
        reopened = _saved_grants(self.profile, label)
        with self.assertRaises(GrantError):
            reopened.read_text(grant_id, "a.txt")
        with self.assertRaises(GrantError):
            list(reopened.paths(grant_id))

    def test_legacy_exact_other_disk_identity_does_not_prove_access(self) -> None:
        label = self.profile.stat().st_dev + 1000
        grant_id = self.grants.grant(self.folder)
        store = self.profile / module.STORE_FILE_NAME
        payload = json.loads(store.read_text())
        payload["grants"][0]["dev"] = self.folder.stat().st_dev
        store.write_text(json.dumps(payload))
        reopened = _saved_grants(self.profile, label)
        with self.assertRaises(GrantError):
            reopened.read_text(grant_id, "a.txt")
        with self.assertRaises(GrantError):
            list(reopened.paths(grant_id))

    def test_store_is_owner_only_json(self) -> None:
        self.grants.grant(self.folder)

        store = self.profile / module.STORE_FILE_NAME
        self.assertEqual(store.stat().st_mode & 0o777, 0o600)
        payload = json.loads(store.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], module.STORE_VERSION)
        self.assertEqual(len(payload["grants"]), 1)

    def test_corrupt_store_fails_closed(self) -> None:
        self.profile.mkdir(exist_ok=True)
        (self.profile / module.STORE_FILE_NAME).write_text("{not json", encoding="utf-8")

        with self.assertRaises(GrantError):
            self.grants.list_grants()

    def test_grant_rejects_application_data_overlap(self) -> None:
        child = self.profile / "child"
        child.mkdir()

        for candidate in (self.profile, child, self.base):
            with self.subTest(candidate=candidate.name), self.assertRaises(GrantError):
                self.grants.grant(candidate)

    def test_grant_rejects_symlink_file_hidden_and_filesystem_root(self) -> None:
        link = self.base / "link"
        os.symlink(self.folder, link, target_is_directory=True)
        hidden = self.base / ".secret"
        hidden.mkdir()

        for candidate in (link, self.folder / "a.txt", hidden, Path("/")):
            with self.subTest(candidate=str(candidate)), self.assertRaises(GrantError):
                self.grants.grant(candidate)

    def test_traversal_lists_only_plain_allowed_files(self) -> None:
        (self.folder / "sub").mkdir()
        (self.folder / "sub" / "deep.md").write_text("deep", encoding="utf-8")
        (self.folder / "sub" / "skip.py").write_text("x", encoding="utf-8")
        (self.folder / ".hidden").mkdir()
        (self.folder / ".hidden" / "x.txt").write_text("x", encoding="utf-8")
        (self.folder / ".dot.txt").write_text("x", encoding="utf-8")
        os.symlink(self.outside, self.folder / "outlink", target_is_directory=True)
        os.symlink(self.outside / "secret.txt", self.folder / "leak.txt")
        grant_id = self.grants.grant(self.folder)

        self.assertEqual(sorted(self.grants.paths(grant_id)), ["a.txt", "sub/deep.md"])

    def test_symlinked_file_and_directory_are_not_read(self) -> None:
        os.symlink(self.outside / "secret.txt", self.folder / "leak.txt")
        os.symlink(self.outside, self.folder / "outlink", target_is_directory=True)
        grant_id = self.grants.grant(self.folder)

        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "leak.txt")
        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "outlink/secret.txt")

    def test_file_swapped_for_symlink_after_grant_is_rejected(self) -> None:
        grant_id = self.grants.grant(self.folder)
        (self.folder / "a.txt").unlink()
        os.symlink(self.outside / "secret.txt", self.folder / "a.txt")

        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "a.txt")

    def test_root_replacement_is_rejected(self) -> None:
        grant_id = self.grants.grant(self.folder)
        self.folder.rename(self.base / "moved")
        self.folder.mkdir()
        (self.folder / "a.txt").write_text("replacement", encoding="utf-8")

        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "a.txt")
        with self.assertRaises(GrantError):
            list(self.grants.paths(grant_id))

    def test_root_replaced_by_link_is_rejected_by_both_reads(self) -> None:
        grant_id = self.grants.grant(self.folder)
        self.folder.rename(self.base / "moved")
        os.symlink(self.outside, self.folder, target_is_directory=True)
        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "a.txt")
        with self.assertRaises(GrantError):
            list(self.grants.paths(grant_id))

    def test_list_grants_does_not_inspect_folder_or_profile_devices(self) -> None:
        grant_id = self.grants.grant(self.folder)
        with (
            mock.patch.object(module, "_open_root", side_effect=AssertionError("opened folder")),
            mock.patch.object(module, "_pin_root", side_effect=AssertionError("pinned folder")),
            mock.patch.object(module.os, "lstat", side_effect=AssertionError("inspected disk")),
        ):
            self.assertEqual(self.grants.list_grants(), [{"id": grant_id, "label": "notes"}])

    def test_file_size_limit_is_inclusive_at_two_mib(self) -> None:
        (self.folder / "exact.txt").write_bytes(b"a" * (2 * MIB))
        (self.folder / "over.txt").write_bytes(b"a" * (2 * MIB + 1))
        grant_id = self.grants.grant(self.folder)

        self.assertEqual(len(self.grants.read_text(grant_id, "exact.txt")), 2 * MIB)
        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "over.txt")

    def test_invalid_utf8_is_rejected(self) -> None:
        (self.folder / "bad.txt").write_bytes(b"\xff\xfe\xfa")
        grant_id = self.grants.grant(self.folder)

        with self.assertRaises(GrantError):
            self.grants.read_text(grant_id, "bad.txt")

    def test_traversal_entry_budget_fails_closed(self) -> None:
        for index in range(5):
            (self.folder / f"f{index}.txt").write_text("x", encoding="utf-8")
        grant_id = self.grants.grant(self.folder)

        with mock.patch.object(module, "MAX_TRAVERSAL_ENTRIES", 3), self.assertRaises(GrantError):
            list(self.grants.paths(grant_id))

    def test_wide_directory_enumeration_stops_at_the_budget(self) -> None:
        for index in range(50):
            (self.folder / f"wide-{index:02}.txt").write_text("x", encoding="utf-8")
        root, identity = self.grants.pin_draft_root(self.folder)
        real_scandir = os.scandir
        read_entries: list[str] = []

        @contextlib.contextmanager
        def counting_scandir(directory: Any) -> Iterator[Any]:
            with real_scandir(directory) as entries:

                def counted() -> Iterator[os.DirEntry[str]]:
                    for entry in entries:
                        read_entries.append(entry.name)
                        yield entry

                yield counted() if isinstance(directory, int) else entries

        with (
            mock.patch.object(module, "MAX_TRAVERSAL_ENTRIES", 5),
            mock.patch.object(module.os, "scandir", counting_scandir),
        ):
            result = self.grants.analyze_pinned(root, identity)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(read_entries), module.MAX_TRAVERSAL_ENTRIES + 1)

    def test_traversal_depth_is_bounded(self) -> None:
        deep = self.folder
        for index in range(module.MAX_DEPTH + 2):
            deep = deep / f"d{index}"
            deep.mkdir()
        (deep / "bottom.txt").write_text("x", encoding="utf-8")
        grant_id = self.grants.grant(self.folder)

        self.assertEqual(list(self.grants.paths(grant_id)), ["a.txt"])


if __name__ == "__main__":
    unittest.main()
