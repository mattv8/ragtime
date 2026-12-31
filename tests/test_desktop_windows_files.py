from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from typing import cast
from unittest.mock import patch

from ragtime import desktop_windows_files as windows
from ragtime.desktop_folder_grants import FolderGrants, GrantError


class WindowsPathTests(unittest.TestCase):
    def test_remote_drive_and_invalid_root_are_distinct(self) -> None:
        with patch.object(windows, "_kernel") as kernel:
            kernel.GetDriveTypeW.return_value = 4
            with self.assertRaises(windows.NetworkDriveError):
                with windows.pinned_root(cast(Path, PureWindowsPath(r"C:\docs"))):
                    pass
            with self.assertRaisesRegex(OSError, "not a local folder"):
                with windows.pinned_root(cast(Path, PureWindowsPath(r"\\server\share"))):
                    pass

    def test_only_plain_drive_paths_below_root(self) -> None:
        self.assertTrue(windows.valid_root(PureWindowsPath(r"C:\Docs\Letters")))
        for name in ("C:\\", "C:docs", r"\docs", r"\\server\share\docs", r"\\?\C:\docs", r"C:\NUL\docs"):
            with self.subTest(name=name):
                self.assertFalse(windows.valid_root(PureWindowsPath(name)))

    def test_rejects_aliases_devices_and_streams(self) -> None:
        for name in ("con.txt", "Aux .md", "COM¹.log", "LPT9", "CONOUT$", "doc.", "doc ", "x:y", ".x", "a/b", "a\x00"):
            with self.subTest(name=name):
                self.assertFalse(windows.valid_component(name))
        self.assertTrue(windows.valid_component("contact notes.md"))


@unittest.skipUnless(os.name == "nt", "requires native Windows handles")
class WindowsGrantTests(unittest.TestCase):
    def setUp(self) -> None:
        # The default Windows temporary directory is under hidden AppData.
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "docs"
        self.root.mkdir()
        self.profile = self.base / "profile"
        self.grants = FolderGrants(self.profile)
        self.token = self.grants.grant(self.root)

    def test_read_after_restart_and_replacement_refusal(self) -> None:
        (self.root / "nested").mkdir()
        (self.root / "nested/note.md").write_bytes(b"hello")
        reopened = FolderGrants(self.profile)
        self.assertEqual(list(reopened.paths(self.token)), ["nested/note.md"])
        self.assertEqual(reopened.read_text(self.token, "nested/note.md"), "hello")
        self.root.rename(self.base / "old")
        self.root.mkdir()
        (self.root / "note.md").write_bytes(b"other")
        with self.assertRaises(GrantError):
            reopened.read_text(self.token, "note.md")
        with self.assertRaises(GrantError):
            list(reopened.paths(self.token))

    def test_pins_exclude_renames_until_released(self) -> None:
        child = self.root / "note.md"
        child.write_bytes(b"hello")
        with windows.pinned_root(self.root), windows.pinned_child(self.root, child.name):
            for path in (child, self.root, self.base):
                with self.subTest(path=path), self.assertRaises(OSError):
                    path.rename(path.with_name(path.name + "-moved"))
        child.rename(self.root / "moved.md")

    def test_hard_links_and_hidden_or_system_files_are_excluded(self) -> None:
        external = self.base / "other.txt"
        external.write_bytes(b"other")
        (self.root / "linked.txt").hardlink_to(external)
        for flag in ("h", "s"):
            file = self.root / f"{flag}.txt"
            file.write_bytes(b"text")
            subprocess.run(["attrib", f"+{flag}", str(file)], check=True)
        self.assertEqual(list(self.grants.paths(self.token)), [])
        for name in ("linked.txt", "h.txt", "s.txt"):
            with self.assertRaises(GrantError):
                self.grants.read_text(self.token, name)

    def test_junction_rejected_even_above_selected_folder(self) -> None:
        target = self.base / "other"
        (target / "nested").mkdir(parents=True)
        (target / "nested/note.txt").write_bytes(b"other")
        junction = self.root / "junction"
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(junction), str(target)], check=True)
        with self.assertRaises(GrantError):
            self.grants.grant(junction / "nested")
        with self.assertRaises(GrantError):
            self.grants.read_text(self.token, "junction/nested/note.txt")
        self.assertEqual(list(self.grants.paths(self.token)), [])

    def test_limits_and_profile_exclusion(self) -> None:
        with self.assertRaises(GrantError):
            self.grants.grant(self.base)
        (self.root / "large.txt").write_bytes(b"x" * (2 * 1024 * 1024 + 1))
        with self.assertRaises(GrantError):
            self.grants.read_text(self.token, "large.txt")
        with patch("ragtime.desktop_folder_grants.MAX_TRAVERSAL_ENTRIES", 0), self.assertRaises(GrantError):
            list(self.grants.paths(self.token))
