"""Mac publisher-free builds must sign the final inner bytes before pinning them."""

import hashlib
import json
import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import build, host_paths
from scripts import desktop_ci


class MacSigningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.payload = self.directory / "payload"
        self.shell = self.directory / "target/release/ragtime-desktop"
        self.shell.parent.mkdir(parents=True)
        self.shell.write_bytes(b"native")
        self.tauri = self.directory / "tauri"
        self.tauri.mkdir()
        (self.tauri / "tauri.conf.json").write_text('{"version":"0.1.0"}')
        self.enterContext(patch.object(build, "TAURI", self.tauri))
        self.binary = self.payload / "pg/lib/vector.dylib"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"\xcf\xfa\xed\xfe" + bytes(48))

    def test_compiled_pin_includes_the_signed_runtime_and_a_real_app_signature(self) -> None:
        def sign(payload: Path) -> None:
            self.assertFalse((payload / "resources.json").exists())
            self.binary.write_bytes(b"final signed bytes")

        def assemble(command, **kwargs):
            self.assertEqual(command[:3], ["cargo", "tauri", "build"])
            self.assertNotIn("--no-sign", command)
            config = json.loads((self.directory / "bundle.json").read_bytes())
            self.assertEqual(config["bundle"]["macOS"], {"signingIdentity": "-", "hardenedRuntime": False})
            env = kwargs["env"]
            self.assertFalse(any(name.startswith("APPLE_") for name in env))
            self.assertNotIn("TAURI_BUNDLER_DMG_IGNORE_CI", env)
            seal = (self.payload / "resources.json").read_bytes()
            self.assertEqual(env["RAGTIME_PAYLOAD_SHA256"], hashlib.sha256(seal).hexdigest())
            self.assertEqual(json.loads(seal)[0]["sha256"], hashlib.sha256(b"final signed bytes").hexdigest())
            folder = self.directory / "target/release/bundle/dmg"
            folder.mkdir(parents=True)
            (folder / "fixture.dmg").write_bytes(b"dmg")

        with (
            patch.dict(os.environ, {"APPLE_SIGNING_IDENTITY": "unexpected", "APPLE_API_KEY": "fixture", "TAURI_BUNDLER_DMG_IGNORE_CI": "true"}),
            patch.object(build, "sign_macos_runtime", side_effect=sign),
            patch.object(build.subprocess, "run", side_effect=assemble),
            patch.object(build.subprocess, "check_output", return_value="a" * 40),
        ):
            build.bundle("macos-arm64", self.directory, self.payload)
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        self.assertEqual(manifest["payload"][0]["sha256"], hashlib.sha256(b"final signed bytes").hexdigest())

    def test_a_failed_nested_signature_prevents_any_seal_or_installer(self) -> None:
        with (
            patch.object(build, "sign_macos_runtime", side_effect=ValueError("cannot sign")),
            patch.object(build.subprocess, "run", side_effect=AssertionError("should not assemble an invalid app")),
            self.assertRaisesRegex(ValueError, "cannot sign"),
        ):
            build.bundle("macos-arm64", self.directory, self.payload)
        self.assertFalse((self.payload / "resources.json").exists())

    @unittest.skipUnless(sys.platform == "darwin", "Requires the native Apple linker and codesign")
    def test_linker_signature_does_not_seal_an_application(self) -> None:
        app = self.directory / "Ragtime.app"
        contents = app / "Contents"
        (contents / "Resources/payload").mkdir(parents=True)
        (contents / "MacOS").mkdir()
        binary = contents / "MacOS/ragtime-desktop"
        (contents / "Info.plist").write_bytes(
            plistlib.dumps({"CFBundleIdentifier": "test.ragtime.local", "CFBundleExecutable": binary.name, "LSMinimumSystemVersion": "15.0"})
        )
        subprocess.run(["clang", "-x", "c", "-", "-o", binary], input=b"int main(void) { return 0; }\n", check=True)
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            desktop_ci.check_macos_app(contents / "Resources/payload")
        self.assertEqual(Path(caught.exception.cmd[0]).name, "codesign")

    @unittest.skipUnless(sys.platform == "darwin", "Requires the native Apple linker and codesign")
    def test_signed_wheel_evidence_still_needs_the_exact_pinned_original(self) -> None:
        file = self.payload / "fixture.so"
        subprocess.run(["clang", "-dynamiclib", "-x", "c", "-", "-o", file], input=b'const char *path = "/Users/fixture/src";\n', check=True)
        wheel = self.directory / "fixture.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.write(file, file.name)
        lock = self.directory / "macos-arm64.txt"
        lock.write_text(f"fixture==1 --hash=sha256:{hashlib.sha256(wheel.read_bytes()).hexdigest()}\n")
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", file], check=True)
        with patch.object(host_paths, "_homes", return_value=["/Users/fixture"]):
            host_paths.check_shipped(self.payload, [file], [wheel], lock=lock)
            file.write_bytes(file.read_bytes() + b"altered")
            with self.assertRaisesRegex(ValueError, "fixture.so"):
                host_paths.check_shipped(self.payload, [file], [wheel], lock=lock)
