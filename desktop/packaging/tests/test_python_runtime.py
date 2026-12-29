"""Offline checks for desktop Python payload boundaries."""

import tempfile
import unittest
from pathlib import Path

from desktop.packaging import python_runtime


class PythonRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.repo = Path(root.name)
        self.source = self.repo / "ragtime"
        self.source.mkdir()
        self.destination = self.repo / "site-packages" / "ragtime"

    def test_only_copies_runtime_files(self) -> None:
        allowed = {"desktop.py", "core/logging_config.json", "solidworks/guidance/overview.md"}
        excluded = {
            "desktop_query_engine.py",
            ".env",
            ".sessions/a.py",
            "docs/note.md",
            "frontend/a.py",
            "tests/test.py",
            "core/fixtures/a.json",
            "assets/a.json",
            "data.db",
            "notes.md",
            "local.json",
        }
        for name in allowed | excluded:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        python_runtime._copy_ragtime(self.source, self.destination)
        copied = {p.relative_to(self.destination).as_posix() for p in self.destination.rglob("*") if p.is_file()}
        self.assertEqual(copied, allowed)

    def test_does_not_follow_links_to_other_files_or_trees(self) -> None:
        outside = self.repo / "outside"
        outside.mkdir()
        (outside / "secret.py").touch()
        try:
            (self.source / "file.py").symlink_to(outside / "secret.py")
            (self.source / "package").symlink_to(outside, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Symlinks unavailable: {error}")
        python_runtime._copy_ragtime(self.source, self.destination)
        self.assertEqual(list(self.destination.rglob("*")), [])

    def test_rejects_unrecognized_target_before_installing(self) -> None:
        with self.assertRaises(ValueError):
            python_runtime.install_python_runtime(self.repo, "../other", self.repo)

    def test_rejects_missing_interpreter_before_installing(self) -> None:
        with self.assertRaises(FileNotFoundError):
            python_runtime.install_python_runtime(self.repo, "linux-x64", self.repo)

    def test_drops_wheel_launchers_and_their_records_only(self) -> None:
        site = self.repo / "site"
        kept = b'pkg/__init__.py,sha256=abc,1\r\n../../../bin/pip,sha256=def,2\r\n"pkg/a,b.py",,\r\n'
        for folder in ("bin", "Scripts"):
            launcher = site / folder / "tool"
            launcher.parent.mkdir(parents=True)
            launcher.touch()
            record = site / f"{folder}-1.dist-info/RECORD"
            record.parent.mkdir()
            record.write_bytes(f"{folder}/tool,sha256=123,3\r\n".encode() + kept)
            python_runtime._remove_launchers(site)
            self.assertFalse((site / folder).exists())
            self.assertEqual(record.read_bytes(), kept)

    def test_launcher_removal_refuses_unowned_or_linked_content(self) -> None:
        site = self.repo / "site"
        (site / "bin").mkdir(parents=True)
        (site / "bin/unowned").touch()
        with self.assertRaises(ValueError):
            python_runtime._remove_launchers(site)
        (site / "bin/unowned").unlink()
        (site / "bin").rmdir()
        outside = self.repo / "outside"
        outside.mkdir()
        (outside / "tool").touch()
        try:
            (site / "bin").symlink_to(outside, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Symlinks unavailable: {error}")
        record = site / "pkg-1.dist-info/RECORD"
        record.parent.mkdir()
        record.write_text("bin/tool,sha256=123,3\n")
        with self.assertRaises(ValueError):
            python_runtime._remove_launchers(site)
        self.assertTrue((outside / "tool").is_file())

    def test_no_record_can_delete_a_non_launcher_or_modify_files_before_validation(self) -> None:
        site = self.repo / "site"
        (site / "bin").mkdir(parents=True)
        (site / "pkg-1.dist-info").mkdir()
        record = site / "pkg-1.dist-info/RECORD"
        victim = site / "module.py"
        victim.write_bytes(b"kept")
        for name in ("bin/../module.py", "Scripts\\..\\module.py", "bin/sub/tool", "bin//tool"):
            (site / "bin/tool").touch()
            raw = f"bin/tool,,\n{name},,\n".encode()
            record.write_bytes(raw)
            with self.subTest(name=name), self.assertRaises(ValueError):
                python_runtime._remove_launchers(site)
            self.assertEqual(victim.read_bytes(), b"kept")
            self.assertEqual(record.read_bytes(), raw)
            self.assertTrue((site / "bin/tool").exists())

    def test_windows_separator_and_multiline_csv(self) -> None:
        site = self.repo / "site"
        (site / "Scripts").mkdir(parents=True)
        (site / "Scripts/tool.exe").touch()
        (site / "pkg-1.dist-info").mkdir()
        record = site / "pkg-1.dist-info/RECORD"
        kept = b'"pkg/a,\nb",,\r\n'
        record.write_bytes(kept + b"Scripts\\tool.exe,,\n")
        python_runtime._remove_launchers(site)
        self.assertFalse((site / "Scripts").exists())
        self.assertEqual(record.read_bytes(), kept)

    def test_rejects_generated_client_and_query_engines(self) -> None:
        python_runtime._validate_runtime(self.repo)
        for name in ("prisma", "nodeenv", "query-engine-windows.exe", "node_modules", "libquery_engine.so.node"):
            with self.subTest(name=name):
                artifact = self.repo / name
                artifact.touch()
                with self.assertRaises(RuntimeError):
                    python_runtime._validate_runtime(self.repo)
                artifact.unlink()
