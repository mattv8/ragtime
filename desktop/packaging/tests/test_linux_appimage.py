"""Linux shell deployment must never process or collect private runtime tools."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import build, linux_appimage
from desktop.packaging.linux_appimage import stage_runtime


class AppImageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.payload = self.out / "payload"
        self.binary = self.payload / "python/bin/python3"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"private ELF")
        self.binary.chmod(0o755)
        self.pin, _ = build.seal(self.payload)
        self.bundle = self.out / "target/release/bundle/appimage"
        self.app = self.bundle / "Ragtime.AppDir"
        (self.app / "usr/lib").mkdir(parents=True)
        (self.bundle / "tools").mkdir()
        self.tool = self.bundle / "tools/linuxdeploy.AppImage"
        self.image = self.bundle / "Ragtime_0.1.0_amd64.AppImage"
        self.shell = self.out / "target/release/ragtime-desktop"
        self.shell.write_bytes(b"native shell")
        for file in (self.tool, self.image):
            file.write_bytes(b"\x7fELF\x02\x01\x01\x00AI\x02")
            file.chmod(0o755)

    def test_other_platform_installers_retain_native_subdirectories(self) -> None:
        target = self.out / "target"
        for platform, name in (("macos-arm64", "dmg/Ragtime.dmg"), ("windows-x64", "nsis/Ragtime-setup.exe")):
            installer = target / "release/bundle" / name
            installer.parent.mkdir()
            installer.write_bytes(b"installer")
            self.assertEqual(list(build.installers(target, platform, "0.1.0")), [installer])

    def test_linux_build_keeps_the_runtime_out_of_regular_resource_deployment(self) -> None:
        tauri = self.out / "tauri"
        tauri.mkdir()
        (tauri / "tauri.conf.json").write_text('{"version":"0.1.0"}')

        def run(command, **kwargs):
            if "--config" in command:
                config = json.loads(Path(command[command.index("--config") + 1]).read_bytes())
                self.assertNotIn("resources", config["bundle"])
            self.assertEqual(kwargs["env"]["RAGTIME_PAYLOAD_SHA256"], self.pin)
            stage_runtime(self.app, self.payload, self.pin)

        with (
            patch.object(build, "TAURI", tauri),
            patch.object(build.subprocess, "run", side_effect=run),
            patch.object(build.subprocess, "check_output", side_effect=[(self.payload / "resources.json").read_bytes(), "a" * 40]),
            patch.object(build, "linux_environment", return_value={}),
        ):
            build.bundle("linux-x64", self.out, self.payload)
        self.assertEqual([file.name for file in (self.out / "packages").iterdir()], [self.image.name])

    def test_final_squashfs_must_contain_the_original_seal(self) -> None:
        (self.out / "tauri.conf.json").write_text('{"version":"0.1.0"}')
        stage_runtime(self.app, self.payload, self.pin)
        with (
            patch.object(build, "TAURI", self.out),
            patch.object(build.subprocess, "check_output", side_effect=lambda args, **kwargs: "a" * 40 if "git" in args else b"unrelated image"),
            self.assertRaisesRegex(ValueError, "embedded seal"),
        ):
            build.collect("linux-x64", self.out, self.payload, [])
        self.assertFalse((self.out / "manifest.json").exists())

    def test_real_application_is_the_only_candidate_beside_nested_tools(self) -> None:
        target = self.out / "target"
        self.assertEqual(list(build.installers(target, "linux-x64", "0.1.0")), [self.image])
        self.image.unlink()
        with self.assertRaises(ValueError):
            list(build.installers(target, "linux-x64", "0.1.0"))

    def test_rejects_ambiguous_misnamed_or_linked_outputs(self) -> None:
        extra = self.image.with_name("wrong.AppImage")
        extra.write_bytes(b"second")
        for case in ("ambiguous", "misnamed", "linked"):
            if case == "misnamed":
                self.image.unlink()
            elif case == "linked":
                extra.unlink()
                self.image.symlink_to(self.tool)
            with self.subTest(case=case), self.assertRaises(ValueError):
                list(build.installers(self.out / "target", "linux-x64", "0.1.0"))

    def test_stages_an_exact_executable_copy_with_original_seal(self) -> None:
        stage_runtime(self.app, self.payload, self.pin)
        nested = self.app / "usr/lib/Ragtime/payload"
        shipped = nested / "python/bin/python3"
        self.assertEqual(shipped.read_bytes(), b"private ELF")
        self.assertEqual(shipped.stat().st_mode & 0o777, 0o755)
        self.assertNotEqual(shipped.stat().st_ino, self.binary.stat().st_ino)
        self.assertEqual(hashlib.sha256((nested / "resources.json").read_bytes()).hexdigest(), self.pin)

    def test_changed_bytes_or_altered_seal_cannot_be_packaged(self) -> None:
        self.binary.write_bytes(b"changed ELF")
        with self.assertRaises(ValueError):
            stage_runtime(self.app, self.payload, self.pin)
        (self.payload / "resources.json").write_text(json.dumps([]))
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            stage_runtime(self.bundle / "Fresh.AppDir", self.payload, self.pin)

    def test_rejects_outside_destination_or_preexisting_private_tree(self) -> None:
        parent = self.app / "usr/lib/Ragtime"
        parent.symlink_to(self.out, target_is_directory=True)
        with self.assertRaises(ValueError):
            stage_runtime(self.app, self.payload, self.pin)
        parent.unlink()
        (parent / "payload").mkdir(parents=True)
        with self.assertRaises(ValueError):
            stage_runtime(self.app, self.payload, self.pin)

    def test_native_shell_must_exist_and_not_name_the_build_home(self) -> None:
        self.enterContext(patch.object(build, "TAURI", self.out))
        (self.out / "tauri.conf.json").write_text('{"version":"0.1.0"}')
        stage_runtime(self.app, self.payload, self.pin)
        self.shell.write_bytes(str(Path.home()).encode() + b"/.cargo/registry/src/lib.rs")
        with self.assertRaisesRegex(ValueError, "ragtime-desktop"):
            build.collect("linux-x64", self.out, self.payload, [])
        self.shell.unlink()
        with self.assertRaisesRegex(ValueError, "ragtime-desktop"):
            build.collect("linux-x64", self.out, self.payload, [])
        self.assertFalse((self.out / "packages").exists())

    def test_plugin_trims_the_shell_libraries_before_it_adds_the_runtime(self) -> None:
        """Runs as linuxdeploy starts it: a separate, isolated Python."""
        scripts = self.out / "scripts"
        scripts.mkdir()
        plugin = Path(shutil.copy2(linux_appimage.__file__, scripts))
        step = "(appdir / 'steps').open('a').write(f'{name} {(appdir / \"usr/lib/Ragtime\").exists()}\\n')"
        (scripts / "linux_packages.py").write_text(
            f"def _record(name, appdir): {step}\ndef trim_appdir(appdir): _record('libraries', appdir)\ndef trim_appdir_data(appdir): _record('data', appdir)\n"
        )
        writer = self.out / "appimage-inputs/linuxdeploy-plugin-appimage.AppImage"
        writer.parent.mkdir()
        writer.write_text(f"#!/bin/sh\ntest -f '{self.app}/usr/lib/Ragtime/payload/resources.json' && echo image >> '{self.app}/steps'\n")
        writer.chmod(0o755)
        command = [sys.executable, "-I", "-B", str(plugin), str(self.out)]
        env = {**os.environ, "RAGTIME_PAYLOAD_SHA256": self.pin}
        subprocess.run([*command, f"--appdir={self.app}"], env=env, check=True, capture_output=True)
        self.assertEqual((self.app / "steps").read_text().splitlines(), ["libraries False", "data False", "image"])

    def test_missing_output_plugin_cannot_publish_a_shell_only_image(self) -> None:
        tauri = self.out / "tauri"
        tauri.mkdir()
        (tauri / "tauri.conf.json").write_text('{"version":"0.1.0"}')
        with (
            patch.object(build, "TAURI", tauri),
            patch.object(build.subprocess, "check_output", return_value="a" * 40),
            self.assertRaisesRegex(ValueError, "sealed runtime"),
        ):
            build.collect("linux-x64", self.out, self.payload, [])
        self.assertFalse((self.out / "manifest.json").exists())
