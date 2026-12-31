"""Verify the Linux-only preseal boundary without downloading a toolchain."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import build


class LinuxLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.python = self.root / "interpreter"
        self.vector = "pg/lib/vector.so"
        self.tcl = ("python/lib/libtcl9.0.so", "python/lib/libtcl9tk9.0.so")
        self.origin = "python/lib/example.so"
        self.inputs = {}
        for name in ("model", "tokenizer", "model_license", "cl100k_base"):
            path = self.root / name
            path.write_bytes(b"public fixture")
            self.inputs[name] = path
        for name in self.tcl:
            self.write_elf(self.python / Path(name).relative_to("python"), "/tools/deps/lib")
        self.write_elf(self.python / "lib/example.so", "$ORIGIN/../lib")
        self.enterContext(patch.object(build, "acquire_inputs", return_value=self.inputs))
        self.enterContext(patch.object(build, "extract_root", return_value=self.python))
        self.inputs["python"] = self.python
        self.enterContext(patch.object(build, "_prepare_database", side_effect=self.database))
        for dependency in ("add_notices", "check_payload", "_prepare_engine", "install_python_runtime", "_prepare_windows_host", "verify_windows_runtime"):
            self.enterContext(patch.object(build, dependency))
        self.enterContext(patch.object(build.windows_manifests, "prepare"))
        self.enterContext(patch.object(shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"))
        self.patched: list[Path] = []
        self.tag = "RUNPATH"
        self.dependency = "libc.so.6"
        self.command = self.enterContext(patch.object(subprocess, "run", side_effect=self.tool))

    @staticmethod
    def write_elf(path: Path, search: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x7fELF" + search.encode())

    def database(self, assets: dict, payload: Path, work: Path, target: str) -> None:
        self.write_elf(payload / self.vector, "")

    def tool(self, argv: list, **kwargs) -> subprocess.CompletedProcess:
        self.assertTrue(kwargs["check"])
        file = Path(argv[-1])
        search = file.read_bytes()[4:].decode()
        output = "Dynamic section at offset 0x20 contains 2 entries:\n"
        output += f" 0x0000000000000001 (NEEDED) Shared library: [{self.dependency}]\n"
        if Path(argv[0]).name == "patchelf":
            self.assertEqual(argv[1], "--remove-rpath")
            self.patched.append(file)
            self.write_elf(file, "")
        elif search:
            output += f" 0x000000000000001d ({self.tag}) Library runpath: [{search}]\n"
        return subprocess.CompletedProcess(argv, 0, stdout=output, stderr="")

    def prepare(self, target: str) -> Path:
        output = Path(tempfile.mkdtemp(dir=self.root))
        return build.prepare(target, output)

    def test_only_staged_linux_files_are_changed_before_sealing(self) -> None:
        payload = self.prepare("linux-x64")
        self.assertCountEqual(self.patched, [payload / name for name in self.tcl])
        self.assertEqual((payload / self.origin).read_bytes(), b"\x7fELF$ORIGIN/../lib")
        self.assertEqual((self.python / "lib/libtcl9.0.so").read_bytes(), b"\x7fELF/tools/deps/lib")
        self.assertFalse((payload / "resources.json").exists())

    def test_other_platforms_need_no_elf_tools(self) -> None:
        with patch.object(shutil, "which", side_effect=AssertionError("unexpected ELF tool lookup")):
            for target in ("windows-x64", "macos-arm64"):
                self.prepare(target)
        self.command.assert_not_called()

    def test_rejects_absolute_path_in_an_unrelated_extensionless_elf(self) -> None:
        self.write_elf(self.python / "lib/helper", "/tmp/build")
        with self.assertRaisesRegex(ValueError, "helper"):
            self.prepare("linux-x64")

    def test_rpath_repair_keeps_origin_relative_libpython_dependency(self) -> None:
        self.tag = "RPATH"
        self.dependency = "$ORIGIN/../lib/libpython3.12.so.1.0"
        payload = self.prepare("linux-x64")
        self.assertCountEqual(self.patched, [payload / name for name in self.tcl])
        self.assertEqual((payload / self.origin).read_bytes(), b"\x7fELF$ORIGIN/../lib")

    def test_dependency_paths_must_remain_relative_to_the_payload(self) -> None:
        for dependency in ("/build/lib.so", "lib/relative.so", "${ORIGIN}/../../../escape.so"):
            self.dependency = dependency
            with self.subTest(dependency=dependency), self.assertRaisesRegex(ValueError, "dependency"):
                self.prepare("linux-x64")
        self.assertFalse(self.patched)

    def test_tools_must_exist_and_succeed(self) -> None:
        with patch.object(shutil, "which", return_value=None), self.assertRaises(FileNotFoundError):
            self.prepare("linux-x64")

        def failed_patch(argv: list, **kwargs) -> subprocess.CompletedProcess:
            if Path(argv[0]).name == "patchelf":
                raise subprocess.CalledProcessError(1, "patchelf")
            return self.tool(argv, **kwargs)

        for failure in (subprocess.CalledProcessError(1, "readelf"), failed_patch):
            self.command.side_effect = failure
            with self.assertRaises(subprocess.CalledProcessError):
                self.prepare("linux-x64")

    def test_patch_success_without_removing_the_path_is_a_failure(self) -> None:
        def ineffective(argv: list, **kwargs) -> subprocess.CompletedProcess:
            if Path(argv[0]).name == "patchelf":
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            return self.tool(argv, **kwargs)

        self.command.side_effect = ineffective
        with self.assertRaises(ValueError):
            self.prepare("linux-x64")

    def test_unrecognized_inspection_output_fails_closed(self) -> None:
        self.command.side_effect = None
        self.command.return_value = subprocess.CompletedProcess([], 0, stdout="unexpected output", stderr="")
        with self.assertRaises(ValueError):
            self.prepare("linux-x64")

    def test_mixed_search_paths_cannot_silently_drop_an_origin(self) -> None:
        self.write_elf(self.python / "lib/libtcl9.0.so", "$ORIGIN:/tools/deps/lib")
        with self.assertRaises(ValueError):
            self.prepare("linux-x64")
        self.assertFalse(self.patched)

    def test_rejects_link_to_unstaged_input_without_writing_through_it(self) -> None:
        original = self.root / "outside"
        self.write_elf(original, "/tools/deps/lib")

        def linked(assets: dict, payload: Path, work: Path, target: str) -> None:
            path = payload / self.vector
            path.parent.mkdir(parents=True)
            path.hardlink_to(original)

        with patch.object(build, "_prepare_database", side_effect=linked), self.assertRaises(ValueError):
            self.prepare("linux-x64")
        self.assertEqual(original.read_bytes(), b"\x7fELF/tools/deps/lib")
