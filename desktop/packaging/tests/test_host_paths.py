"""Nothing shipped may start or name a directory that exists only on the build machine."""

import base64
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import build, host_paths


class ShippedFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.home = "/Users/sample"
        self.enterContext(patch.object(host_paths, "_homes", return_value=[self.home]))

    def ship(self, name: str, data: bytes) -> Path:
        path = self.payload / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def check(self, archives: tuple[Path, ...] = ()) -> None:
        host_paths.check_shipped(self.payload, self.payload.rglob("*"), archives)

    def test_a_system_library_may_keep_only_the_paths_of_its_original(self) -> None:
        # systemd names /root itself, and that is also the build account's home in GitHub's container.
        self.enterContext(patch.object(host_paths, "_homes", return_value=["/root"]))
        system = self.root / "system"
        system.mkdir()
        (system / "libsystemd.so.0").write_bytes(b"\x7fELF\0HOME\0/root\0old search path\0")
        library = self.ship("usr/lib/libsystemd.so.0", b"\x7fELF\0HOME\0/root\0$ORIGIN\0")
        with self.assertRaisesRegex(ValueError, "libsystemd"):
            self.check()
        host_paths.check_shipped(self.payload, [library], system_libraries=system)
        for data in (b"\x7fELF\0/root\0/root/build/secret.c\0", b"\x7fELF\0/root/build\0"):
            library.write_bytes(data)
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "libsystemd"):
                host_paths.check_shipped(self.payload, [library], system_libraries=system)
        wide = "/root/original".encode("utf-16-le") + b"\0\0"
        (system / "libsystemd.so.0").write_bytes(b"\x7fELF\0/root\0" + wide)
        library.write_bytes(b"\x7fELF\0" + "/root/.cargo/secret".encode("utf-16-le") + b"\0\0")
        with self.assertRaisesRegex(ValueError, "libsystemd"):
            host_paths.check_shipped(self.payload, [library], system_libraries=system)
        for name in ("usr/lib/unknown.so", "usr/bin/libsystemd.so.0"):
            other = self.ship(name, b"\x7fELF\0/root\0")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                host_paths.check_shipped(self.payload, [other], system_libraries=system)

    def test_reports_the_file_but_not_the_home_directory(self) -> None:
        self.ship("pg/lib/vector.dylib", b"\xcf\xfa\0/Users/sample/build/include/simplehash.h\0")
        with self.assertRaisesRegex(ValueError, "pg/lib/vector.dylib") as caught:
            self.check()
        self.assertNotIn("sample", str(caught.exception))

    def test_windows_publish_rejects_host_debug_paths_before_collection(self) -> None:
        def publish(command, **_kwargs):
            if command[1] == "publish":
                directory = Path(command[command.index("-o") + 1])
                directory.mkdir()
                (directory / "agent.exe").write_bytes(b"MZ\0RSDS\0/Users/sample/native/host.pdb")

        with (
            patch.object(subprocess, "run", side_effect=publish),
            patch.object(build, "stage_host"),
            self.assertRaisesRegex(ValueError, "agent.exe"),
        ):
            build._prepare_windows_host(self.payload)

    def test_finds_windows_spellings(self) -> None:
        self.enterContext(patch.object(host_paths, "_homes", return_value=["C:\\Users\\sample"]))
        for text in (
            b"C:\\Users\\sample\\obj\\host.pdb",
            b"c:/users/sample/include/x.h",
            b'"C:\\\\Users\\\\sample\\\\x"',
            "C:\\Users\\sample\\x".encode("utf-16-le"),
        ):
            with self.subTest(text=text):
                self.ship("solidworks/host.exe", b"MZ\0" + text)
                with self.assertRaisesRegex(ValueError, "solidworks/host.exe"):
                    self.check()

    def test_accepts_neutral_and_similarly_named_directories(self) -> None:
        self.ship("a", b"/build/home/.cargo/registry/src/lib.rs /Users/sample2/x /Users/sampled")
        self.check()

    def test_rejects_launchers_for_an_unshipped_interpreter(self) -> None:
        for script in (
            b"#!/opt/build/python/bin/python3\nimport sys\n",
            b"#!/bin/sh\n'''exec' /opt/build/python/bin/python3 \"$0\" \"$@\"\n' '''\n",
            b"#!/bin/sh\n'''exec' '/opt/a b/python/bin/python3' \"$0\" \"$@\"\n' '''\n",
            b"#!C:\\build\\python\\python.exe\r\n",
            b"#!/usr/local/bin/python3\n",
            b"#!/usr/bin/env /build/python3\n",
            b"#!/usr/bin/env -S /opt/stage/python -I\n",
            b"MZ\0\0launcher\0#!C:\\temp\\python.exe\r\nPK\x03\x04",
            b'#!/bin/sh\nexec /opt/build/python3 "$@"\n',
            b'#!/bin/sh\n\n# generated launcher\n   exec "/tmp/not shipped/python3" "$@"\n',
            b"#!/bin/sh\n# generated\n\n'''exec' /tmp/build/bin/python3 \"$@\"\n",
        ):
            with self.subTest(script=script):
                self.ship("python/tool", script)
                with self.assertRaisesRegex(ValueError, "python/tool"):
                    self.check()

    def test_root_runner_and_checkout_are_not_exempt(self) -> None:
        with patch.dict(os.environ, {"HOME": "/root"}), patch.object(host_paths, "_homes", return_value=["/root"]):
            for data in (b"\0/root/include/local.h\0", b"HOME=/root\0", "HOME=/root".encode("utf-16-le")):
                self.ship("linux", data)
                with self.subTest(data=data), self.assertRaisesRegex(ValueError, "linux"):
                    self.check()
            self.ship("linux", b'url = f"{prefix}/root/children"')
            self.check()

    def test_verifier_retains_distinct_builder_roots_after_account_and_checkout_switch(self) -> None:
        roots = ["/home/producer", "/checkout/ragtime", "/custom/rustup"]
        (self.root / "verification-roots.json").write_text(json.dumps(roots))
        for root in roots:
            self.ship("outer-shell", f"\0{root}/file.rs\0".encode())
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "outer-shell"):
                host_paths.check_application(self.payload, self.root, "linux-x64")

    def test_wheel_provenance_uses_the_build_python_because_the_payload_has_no_pip(self) -> None:
        self.ship("python/lib/python3.12/site-packages/sample.so", b"\0/Users/sample/registry")
        with patch.dict(os.environ, {}, clear=True), patch.object(subprocess, "run") as acquisition:
            with self.assertRaisesRegex(ValueError, "sample.so"):
                host_paths.check_payload(self.payload, self.root, "linux-x64")
            command = acquisition.call_args.args[0]
            self.assertEqual(command[0], sys.executable)
            self.assertEqual(command[command.index("--python-version") + 1], "3.12")
            self.assertIn("--require-hashes", command)
            # The locks leave out dependencies on purpose; see overrides.in.
            self.assertIn("--no-deps", command)

    def test_link_escaping_the_bundle_is_not_a_shipped_file(self) -> None:
        folder = self.root / "outside"
        folder.mkdir()
        (self.payload / "loose").symlink_to(folder)
        with self.assertRaisesRegex(ValueError, "loose"):
            self.check()

    def test_rejects_scripts_for_the_interpreter_name_we_no_longer_ship(self) -> None:
        self.ship("pip", b'#!/bin/sh\n\'\'\'exec\' "$(dirname -- "$(realpath -- "$0")")/python3.12" "$0" "$@"\n\' \'\'\'\n')
        with self.assertRaisesRegex(ValueError, "pip"):
            self.check()

    def test_standard_library_scripts_must_match_the_pinned_python(self) -> None:
        # cgi.py names the python3.12 program that we remove; nothing starts it as a program.
        script = b'#!/bin/sh\n\'\'\'exec\' "$(dirname -- "$(realpath -- "$0")")/python3.12" "$0" "$@"\n\' \'\'\'\n'
        archive = self.root / "python.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            entry = tarfile.TarInfo("python/lib/python3.12/cgi.py")
            entry.size = len(script)
            stream.addfile(entry, io.BytesIO(script))
        module = self.ship("python/lib/python3.12/cgi.py", script)
        self.check((archive,))
        with self.assertRaisesRegex(ValueError, "cgi.py: starts an interpreter"):
            self.check()
        module.write_bytes(script + b"changed")
        with self.assertRaisesRegex(ValueError, "cgi.py: starts an interpreter"):
            self.check((archive,))
        module.unlink()
        for name in ("python/lib/python3.12/site-packages/tool.py", "python/lib/python3.12/tool"):
            other = self.ship(name, script)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "tool"):
                self.check((archive,))
            other.unlink()

    def test_accepts_system_scripts(self) -> None:
        self.ship("trace.py", b"#!/usr/bin/env python3\n")
        self.ship("missing", b"#! /bin/sh\n# comment\n")
        self.check()

    def test_windows_cgi_requires_its_exact_pinned_interpreter_member(self) -> None:
        self.payload = self.root / "app/payload"
        packaging = self.root / "packaging"
        (packaging / "locks").mkdir(parents=True)
        (packaging / "locks/windows-x64.txt").write_text("")
        self.enterContext(patch.object(host_paths, "_PACKAGING", packaging))
        self.enterContext(patch.dict(os.environ, {"UV_OFFLINE": "1", "UV_FIND_LINKS": ""}))
        (self.root / "verification-roots.json").write_text(json.dumps([self.home]))
        inputs = self.root / "inputs"
        inputs.mkdir()
        original = b"#! /usr/local/bin/python\r\n"
        altered = original + b"# changed\r\n"
        name = "python/Lib/cgi.py"
        cgi = self.ship(name, original)

        def pin(filename: str, members: dict[str, bytes]) -> dict[str, str]:
            archive = inputs / filename
            with tarfile.open(archive, "w:gz") as stream:
                for member, content in members.items():
                    entry = tarfile.TarInfo(member)
                    entry.size = len(content)
                    stream.addfile(entry, io.BytesIO(content))
            return {"url": f"https://example.invalid/{filename}", "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}

        sources = {
            "python": pin("python.tar.gz", {name: original, "python/Lib/unrelated.py": altered}),
            "postgres": pin("postgres.tar.gz", {name: altered}),
            "schema_engine": {"url": "https://example.invalid/unused", "sha256": "0" * 64},
        }
        (packaging / "sources.json").write_text(json.dumps({"windows-x64": sources}))
        for check, root in ((host_paths.check_payload, self.payload), (host_paths.check_application, self.payload.parent)):
            with self.subTest(gate=check.__name__):
                check(root, self.root, "windows-x64")
                cgi.write_bytes(altered)
                with self.assertRaisesRegex(ValueError, "cgi.py: starts an interpreter"):
                    check(root, self.root, "windows-x64")
                cgi.write_bytes(original)
                for relative in ("elsewhere/" + name, "python/Lib/site-packages/cgi.py", "python/Lib/other.py"):
                    copy = self.ship(relative, original)
                    with self.assertRaisesRegex(ValueError, "starts an interpreter"):
                        check(root, self.root, "windows-x64")
                    copy.unlink()
        archive = inputs / "python.tar.gz"
        archive.write_bytes(archive.read_bytes() + b"unpinned")
        for fault in ("wrong digest", "missing archive"):
            if fault == "missing archive":
                archive.unlink()
            for check, root in ((host_paths.check_payload, self.payload), (host_paths.check_application, self.payload.parent)):
                with self.subTest(fault=fault, gate=check.__name__), self.assertRaisesRegex(ValueError, "cgi.py: starts an interpreter"):
                    check(root, self.root, "windows-x64")

    def test_unmodified_upstream_file_may_name_its_own_build_machine(self) -> None:
        """Hosted runners share a home directory with the machines that built public wheels."""
        native = b"\x7fELF/Users/sample/.cargo/registry/src/lib.rs"
        archive = self.root / "postgres.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            entry = tarfile.TarInfo("postgres/lib/a.so")
            entry.size = len(native)
            stream.addfile(entry, io.BytesIO(native))
        self.ship("pg/lib/a.so", native)
        self.check((archive,))
        site = "python/lib/python3.12/site-packages"
        digest = base64.urlsafe_b64encode(hashlib.sha256(native + b"2").digest()).rstrip(b"=").decode()
        wheel = self.ship(f"{site}/pkg/b.so", native + b"2")
        self.ship(f"{site}/pkg-1.dist-info/RECORD", f"pkg/b.so,sha256={digest},9\n".encode())
        with self.assertRaisesRegex(ValueError, "pkg/b.so"):
            self.check((archive,))
        original = self.root / "pkg-1-py3-none-any.whl"
        with zipfile.ZipFile(original, "w") as package:
            package.writestr("pkg/b.so", native + b"2")
        checksum = hashlib.sha256(original.read_bytes()).hexdigest()
        lock = self.root / "requirements.txt"
        lock.write_text(f"pkg==1 --hash=sha256:{checksum}\n")
        host_paths.check_shipped(self.payload, [wheel], (original,), lock=lock)
        with zipfile.ZipFile(original, "a") as package:
            package.writestr("added", b"post-install")
        with self.assertRaisesRegex(ValueError, "pkg/b.so"):
            host_paths.check_shipped(self.payload, [wheel], (original,), lock=lock)
        wheel.write_bytes(native + b"changed")
        with self.assertRaisesRegex(ValueError, "pkg/b.so"):
            self.check((archive,))

    def test_installer_metadata_is_never_trusted_as_upstream(self) -> None:
        data = b'{"url":"file:///Users/sample/x.whl"}'
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        self.ship("site/pkg-1.dist-info/direct_url.json", data)
        self.ship("site/pkg-1.dist-info/RECORD", f"pkg-1.dist-info/direct_url.json,sha256={digest},9\n".encode())
        with self.assertRaisesRegex(ValueError, "direct_url.json"):
            self.check()

    def _wheel_evidence(self, member: str, data: bytes) -> Path:
        packaging = self.root / "packaging"
        (packaging / "locks").mkdir(parents=True)
        shutil.copyfile(host_paths._PACKAGING / "sources.json", packaging / "sources.json")
        self.enterContext(patch.object(host_paths, "_PACKAGING", packaging))
        self.enterContext(patch.dict(os.environ, {"UV_OFFLINE": "1", "UV_FIND_LINKS": ""}))
        (self.root / "verification-roots.json").write_text(json.dumps([self.home]))
        wheel = self.root / "wheel-evidence/demo_package-1.0-py3-none-any.whl"
        wheel.parent.mkdir()
        dist = member.split("/")[0]
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("demo_package/data.json", data)
            archive.writestr(member, data)
            archive.writestr(f"{dist}/direct_url.json", data)
            archive.writestr(f"{dist}/sboms/other.json", data)
        return wheel

    def test_wheel_sbom_requires_original_member_at_the_exact_packaged_site(self) -> None:
        dist = "demo_package-1.0.dist-info"
        member = f"{dist}/sboms/demo.cyclonedx.json"
        data = b'{"source":"file:///Users/sample/build"}'
        wheel = self._wheel_evidence(member, data)
        original = wheel.read_bytes()
        checksum = hashlib.sha256(original).hexdigest()
        pin = f"demo-package==1.0 --hash=sha256:{checksum}\n"
        for target, prefix, site in (
            ("macos-arm64", "Ragtime.app/Contents/Resources/payload", "python/lib/python3.12/site-packages"),
            ("windows-x64", "payload", "python/Lib/site-packages"),
            ("linux-x64", "usr/lib/Ragtime/payload", "python/lib/python3.12/site-packages"),
        ):
            lock = host_paths._PACKAGING / "locks" / f"{target}.txt"
            lock.write_text(pin)
            app = self.root / target
            payload = app / prefix
            path = payload / site / member
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            with self.subTest(target=target, stage="prepare"):
                host_paths.check_payload(payload, self.root, target)
            with self.subTest(target=target, stage="installed"):
                host_paths.check_application(app, self.root, target)

            def reject_both() -> None:
                with self.assertRaisesRegex(ValueError, "contains the build machine"):
                    host_paths.check_payload(payload, self.root, target)
                with self.assertRaisesRegex(ValueError, "contains the build machine"):
                    host_paths.check_application(app, self.root, target)

            with self.subTest(target=target, case="wrong lock"):
                lock.with_name("other.txt").write_text(pin)
                lock.write_text(f"demo-package==1.0 --hash=sha256:{'0' * 64}\n")
                reject_both()
                lock.write_text(pin)
            with self.subTest(target=target, case="missing evidence"):
                wheel.unlink()
                reject_both()
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr(member, data)
                reject_both()
                wheel.write_bytes(original)
            with self.subTest(target=target, case="altered bytes with matching installed RECORD"):
                path.write_bytes(data + b" ")
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
                (payload / site / dist / "RECORD").write_text(f"{member},sha256={digest},{path.stat().st_size}\n")
                reject_both()
                path.write_bytes(data)
            for relative in (
                f"elsewhere/{member}",
                f"{site}/other-1.dist-info/sboms/demo.cyclonedx.json",
                f"{site}/{dist}/direct_url.json",
                f"{site}/{dist}/sboms/other.json",
                f"{site}/{dist}/sboms/copy.cyclonedx.json",
            ):
                with self.subTest(target=target, copy=relative):
                    copy = payload / relative
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    copy.write_bytes(data)
                    reject_both()
                    copy.unlink()
            with self.subTest(target=target, case="wrong application prefix"):
                copy = app / "wrong/payload" / site / member
                copy.parent.mkdir(parents=True)
                copy.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "wrong/payload"):
                    host_paths.check_application(app, self.root, target)

    def test_only_original_windows_delvewheel_metadata_at_the_installed_site_is_accepted(self) -> None:
        self.payload = self.root / "app/payload"
        member = "demo_package-1.0.dist-info/DELVEWHEEL"
        data = b"Arguments: /Users/sample/build"
        wheel = self._wheel_evidence(member, data)
        raw = wheel.read_bytes()
        pin = f"demo-package==1.0 --hash=sha256:{hashlib.sha256(raw).hexdigest()}\n"
        lock = host_paths._PACKAGING / "locks/windows-x64.txt"
        lock.write_text(pin)
        site = "python/Lib/site-packages/"
        path = self.ship(site + member, data)
        for check, root in ((host_paths.check_payload, self.payload), (host_paths.check_application, self.payload.parent)):
            with self.subTest(gate=check.__name__):
                check(root, self.root, "windows-x64")
                for relative in ("other/" + member, site + "other-1.0.dist-info/DELVEWHEEL", site + member + ".json"):
                    copy = self.ship(relative, data)
                    with self.assertRaisesRegex(ValueError, "DELVEWHEEL"):
                        check(root, self.root, "windows-x64")
                    copy.unlink()
                path.write_bytes(data + b" ")
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
                (path.parent / "RECORD").write_text(f"{member},sha256={digest},{path.stat().st_size}\n")
                with self.assertRaisesRegex(ValueError, "DELVEWHEEL"):
                    check(root, self.root, "windows-x64")
                path.write_bytes(data)
                wheel.unlink()
                with self.assertRaisesRegex(ValueError, "DELVEWHEEL"):
                    check(root, self.root, "windows-x64")
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr(member, data)
                with self.assertRaisesRegex(ValueError, "DELVEWHEEL"):
                    check(root, self.root, "windows-x64")
                wheel.write_bytes(raw)
                lock.write_text("")
                with self.assertRaisesRegex(ValueError, "DELVEWHEEL"):
                    check(root, self.root, "windows-x64")
                lock.write_text(pin)
        (lock.parent / "linux-x64.txt").write_text(pin)
        self.ship("unix/python/lib/python3.12/site-packages/" + member, data)
        with self.assertRaisesRegex(ValueError, "python/lib/python3.12/site-packages/.*DELVEWHEEL"):
            host_paths.check_payload(self.payload / "unix", self.root, "linux-x64")

    def test_explicit_checkout_and_toolchain_paths_are_detected_outside_home(self) -> None:
        self.ship("shell", b"/opt/toolchain/sdk/a.h\0")
        with self.assertRaisesRegex(ValueError, "shell"):
            host_paths.check_shipped(self.payload, self.payload.rglob("*"), roots=["/opt/toolchain"])

    def refusal(self, data: bytes, **options) -> str:
        self.ship("pg/lib/vector.dll", data)
        with self.assertRaises(ValueError) as caught:
            host_paths.check_shipped(self.payload, self.payload.rglob("*"), **options)
        return str(caught.exception)

    def test_refusal_counts_each_kind_of_root(self) -> None:
        roots = {
            "C:\\Users\\sample": "profile",
            "C:\\Users\\sample\\checkout": "checkout",
            "D:\\stage\\desktop": "output",
            "C:\\Users\\sample\\.cargo": "cargo",
            "E:\\rustup": "rustup",
        }
        self.enterContext(patch.object(host_paths, "_homes", return_value=["C:\\Users\\sample"]))
        for root, kind in roots.items():
            for data in (f"MZ\0{root}\\x.h\0".encode(), b"MZ\0\0" + f"{root}\\x.h\0".encode("utf-16-le")):
                with self.subTest(kind=kind, data=data):
                    self.assertIn(f"(matches: 1; root: {kind} 1; file: header 1; ", self.refusal(data, roots=list(roots), root_kinds=roots))
        self.assertIn("; root: other 1; ", self.refusal(b"MZ\0E:\\rustup\\x.h\0", roots=iter(["E:\\rustup"])))
        self.enterContext(patch.object(host_paths, "_homes", return_value=["/root"]))
        self.assertIn("; root: profile 2; ", self.refusal(b"\0/root/x.h\0" + "/root/x.c".encode("utf-16-le") + b"\0\0"))

    def test_refusal_counts_each_kind_of_file(self) -> None:
        for name, kind in (
            ("include/simplehash.h", "header"),
            ("src/HNSW.C", "source"),
            ("src/lib.rs:12:5", "source"),
            ("with space/vector.pdb", "PDB"),
            ("lib/postgres.lib", "library"),
            ("target/libfoo.rlib", "library"),
            ("bin/ragtime-desktop.exe", "binary"),
            ("pg/lib/vector.dll", "binary"),
            ("payload/WINDOWS-LICENSE.txt", "text"),
            ("data/blob.bin", "other"),
            ("", "other"),
        ):
            for encoding in ("latin-1", "utf-16-le"):
                data = b"MZ\0\0" + f"/Users/sample/{name}\0after.h".encode(encoding)
                with self.subTest(name=name, encoding=encoding):
                    self.assertIn(f"(matches: 1; root: profile 1; file: {kind} 1; ", self.refusal(data))
        mixed = b"MZ\0/Users/sample/a.h\0/Users/sample/b.h\0/Users/sample/a.c\0RSDS/Users/sample/v.pdb\0"
        self.assertIn("(matches: 4; root: profile 4; file: PDB 1, header 2, source 1; ", self.refusal(mixed))

    def test_windows_bundle_keeps_license_file_out_of_rust_compilation(self) -> None:
        output = self.root / "desktop-output"
        payload = output / "payload"
        payload.mkdir(parents=True)
        (payload / "model").write_bytes(b"abc")
        tauri = self.root / "tauri"
        tauri.mkdir()
        (tauri / "tauri.conf.json").write_text('{"version":"0.1.0"}', encoding="utf-8")
        shell = output / "target/release/ragtime-desktop.exe"
        shell.parent.mkdir(parents=True)
        shell.write_bytes(b"MZ")
        calls: list[tuple[list[str], dict[str, str]]] = []

        def run(command: list[str], **kwargs) -> None:
            calls.append((command, dict(kwargs["env"])))
            if command[:3] == ["cargo", "tauri", "bundle"]:
                installer = output / "target/release/bundle/nsis/Ragtime_0.1.0_x64-setup.exe"
                installer.parent.mkdir(parents=True, exist_ok=True)
                installer.write_bytes(b"setup")

        with (
            patch.dict(
                os.environ,
                {"TAURI_CONFIG": '{"bundle":{"licenseFile":"inherited"}}', "CARGO_HOME": str(self.root / "private-cargo")},
                clear=False,
            ),
            patch.object(host_paths, "_clang_cl", return_value=r"C:\Program Files\LLVM\bin\clang-cl.exe"),
            patch.object(build, "TAURI", tauri),
            patch.object(build.subprocess, "run", side_effect=run),
            patch.object(build.subprocess, "check_output", return_value="a" * 40),
        ):
            build.bundle("windows-x64", output, payload)
        self.assertEqual(len(calls), 2)
        build_cmd, build_env = calls[0]
        bundle_cmd, bundle_env = calls[1]
        self.assertEqual(build_cmd, ["cargo", "tauri", "build", "--no-bundle", "--ci", "--", "--locked"])
        self.assertNotIn("--config", build_cmd)
        self.assertNotIn("TAURI_CONFIG", build_env)
        seal = (payload / "resources.json").read_bytes()
        self.assertEqual(build_env["RAGTIME_PAYLOAD_SHA256"], hashlib.sha256(seal).hexdigest())
        self.assertIn("CARGO_ENCODED_RUSTFLAGS", build_env)
        self.assertEqual(build_env["CC_x86_64_pc_windows_msvc"], r"C:\Program Files\LLVM\bin\clang-cl.exe")
        self.assertEqual(build_env["CC_SHELL_ESCAPED_FLAGS"], "1")
        self.assertNotIn("AWS_LC_SYS_CFLAGS", build_env)
        cflags = shlex.split(build_env["CFLAGS_x86_64_pc_windows_msvc"])
        self.assertIn(f"/clang:-ffile-prefix-map={(self.root / 'private-cargo').resolve()}=/build/cargo", cflags)
        self.assertIn(f"/clang:-ffile-prefix-map={build.ROOT}=/build/source", cflags)
        self.assertIn(f"/clang:-ffile-prefix-map={output}=/build/output", cflags)
        overlay = output / "bundle.json"
        self.assertEqual(bundle_cmd, ["cargo", "tauri", "bundle", "--config", str(overlay), "--bundles", "nsis", "--no-sign", "--ci"])
        self.assertEqual(bundle_env["RAGTIME_PAYLOAD_SHA256"], hashlib.sha256(seal).hexdigest())
        config = json.loads(overlay.read_text(encoding="utf-8"))
        self.assertEqual(config["bundle"]["resources"], {str(payload) + "/": "payload/"})
        self.assertEqual(config["bundle"]["licenseFile"], str(payload / "WINDOWS-LICENSE.txt"))
        self.assertEqual([item.name for item in (output / "packages").iterdir()], ["Ragtime_0.1.0_x64-setup.exe"])

    def test_collect_reports_exact_root_and_file_kinds_without_leaking_paths(self) -> None:
        output = self.root / "private-output"
        release = output / "target/release"
        build_dir = release / "build/pkg/out"
        build_dir.mkdir(parents=True)
        tauri = self.root / "tauri"
        tauri.mkdir()
        (tauri / "tauri.conf.json").write_text('{"version":"0.1.0"}', encoding="utf-8")
        source = build.ROOT
        environment = {"CARGO_HOME": str(self.root / "private-cargo"), "RUSTUP_HOME": str(self.root / "private-rustup")}
        paths = [
            f"{self.home}/secret-a.pdb",
            f"{source}/secret-b.rs",
            f"{output}/payload/WINDOWS-LICENSE.txt",
            f"{environment['CARGO_HOME']}/secret-c.lib",
            f"{environment['CARGO_HOME']}/secret-d.dll",
            f"{environment['RUSTUP_HOME']}/secret-e.exe",
            f"{output}/secret-f",
        ]
        (build_dir / "native.obj").write_bytes(paths[3].encode() + b"\0")
        (release / "ragtime-desktop.exe").write_bytes(b"\0".join([b"MZ", *(path.encode() for path in paths), b""]))
        with (
            patch.dict(os.environ, environment, clear=False),
            patch.object(build, "TAURI", tauri),
            self.assertRaises(ValueError) as caught,
        ):
            build.collect("windows-x64", output, output / "payload", [])
        message = str(caught.exception)
        self.assertEqual(
            message,
            "Build output is not safe to ship:\nragtime-desktop.exe: contains the build machine's home directory (matches: 7; "
            "root: cargo 2, checkout 1, output 2, profile 1, rustup 1; "
            "file: PDB 1, binary 2, library 1, other 1, source 1, text 1; also in a compiled object: 1 (1 checked))",
        )
        for token in (self.home, str(source), str(output), environment["CARGO_HOME"], environment["RUSTUP_HOME"], "secret-", "WINDOWS-LICENSE"):
            self.assertNotIn(token, message)

    def test_refusal_says_whether_the_same_path_is_in_a_compiled_object(self) -> None:
        work = self.root / "work"
        (work / "vector/src").mkdir(parents=True)
        dll = b"MZ\0/Users/sample/a.h\0RSDS/Users/sample/vector.pdb\0"
        self.assertIn("also in a compiled object: not checked)", self.refusal(dll))
        self.assertIn("also in a compiled object: not checked)", self.refusal(dll, build=work))
        for name in ("a.obj", "b.o"):
            (work / "vector/src" / name).write_bytes(b"\x64\x86\0/Users/sample/other.h\0")
        (work / "vector/src/a.c").write_bytes(b"/Users/sample/vector.pdb")
        self.assertIn("also in a compiled object: 0 (2 checked))", self.refusal(dll, build=work))
        (work / "vector/src/a.obj").write_bytes(b"\x64\x86\0/Users/sample/a.h\0")
        self.assertIn("also in a compiled object: 1 (2 checked))", self.refusal(dll, build=work))

    def test_payload_refusal_is_one_line_of_categories_and_counts(self) -> None:
        output = self.root / "private-output"
        self.payload = output / "payload"
        source = host_paths._PACKAGING.parents[1]
        environment = {"CARGO_HOME": str(self.root / "private-cargo"), "RUSTUP_HOME": str(self.root / "private-rustup"), "UV_OFFLINE": "1"}
        paths = [
            f"{self.home}/secret-a.pdb",
            f"{source}/secret-b.c",
            f"{output}/secret-c.h",
            *(f"{environment[key]}/secret-d" for key in ("CARGO_HOME", "RUSTUP_HOME")),
        ]
        data = b"\0".join([b"MZ", *(path.encode() for path in paths), b""])
        (output / "work").mkdir(parents=True)
        (output / "work/vector.obj").write_bytes(paths[2].encode() + b"\0")
        self.ship("pg/lib/vector.dll", data)
        with patch.dict(os.environ, environment), self.assertRaises(ValueError) as caught:
            host_paths.check_payload(self.payload, output, "windows-x64")
        self.assertEqual(
            str(caught.exception),
            "Build output is not safe to ship:\npg/lib/vector.dll: contains the build machine's home directory (matches: 5; "
            "root: cargo 1, checkout 1, output 1, profile 1, rustup 1; file: PDB 1, header 1, other 2, source 1; also in a compiled object: 1 (1 checked))",
        )

    def test_origin_details_never_change_the_verdict(self) -> None:
        work = self.root / "work"
        work.mkdir()
        (work / "a.obj").write_bytes(b"/Users/sample/a.h\0")
        self.ship("a", b"/build/home/a.h /Users/sample2/a.h")
        host_paths.check_shipped(self.payload, self.payload.rglob("*"), root_kinds={"/Users/sample2": "cargo"}, build=work)
        self.assertIn("matches: 1;", self.refusal(b"/Users/sample/a.h\0", root_kinds={}, build=work))


class CompilerFlagTests(unittest.TestCase):
    def setUp(self) -> None:
        # The real home directory of this machine is the value that must disappear.
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.output = self.root / "source/with space"
        self.output.mkdir(parents=True)

    def test_specific_directories_win_and_existing_flags_survive(self) -> None:
        with patch.dict("os.environ", {"RUSTFLAGS": "-C opt-level=2"}):
            flags = host_paths.rust_environment(self.root / "source", self.output)["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        self.assertEqual(flags[:2], ["-C", "opt-level=2"])
        source = flags.index(f"--remap-path-prefix={self.root / 'source'}=/build/source")
        output = flags.index(f"--remap-path-prefix={self.output}=/build/output")
        self.assertLess(source, output)
        with patch.dict("os.environ", {"CARGO_ENCODED_RUSTFLAGS": "--cfg\x1fa b", "RUSTFLAGS": "ignored"}):
            encoded = host_paths.rust_environment(self.root, self.output)["CARGO_ENCODED_RUSTFLAGS"]
        self.assertTrue(encoded.startswith("--cfg\x1fa b\x1f"))
        with patch.dict("os.environ", {"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": "ignored"}):
            self.assertNotIn("ignored", host_paths.rust_environment(self.root, self.output)["CARGO_ENCODED_RUSTFLAGS"])
        with patch.dict("os.environ", {"COPT": "-DRETAINED"}):
            self.assertIn("-DRETAINED", host_paths.make_flags(self.root, self.output))

    def test_windows_nmake_uses_the_same_relative_pgroot_for_build_and_install(self) -> None:
        postgres = self.output / "database/pg"
        vector = self.output / "vector/pgvector"
        headers = ("lib/simplehash.h", "access/tupmacs.h", "libpq/pqformat.h")
        sources = [*(postgres / "include/server" / name for name in headers), vector / "src/hnswutils.c", vector / "src/halfutils.h"]
        original = b"/* upstream */\r\nconst char *site = __FILE__;\r\n"
        for path in sources:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(original)
        other = postgres / "lib/postgres.lib"
        other.parent.mkdir()
        other.write_bytes(original)

        def compile_or_install(command, **kwargs):
            for path in sources:
                self.assertEqual(path.read_bytes(), f'#line 1 "{path.name}"\n'.encode("ascii") + original)
            self.assertEqual(other.read_bytes(), original)
            if command[-1] == "install":
                raise InterruptedError

        with (
            patch.object(build, "extract_root", side_effect=[postgres, vector]),
            patch.object(subprocess, "run", side_effect=compile_or_install) as run,
            self.assertRaises(InterruptedError),
        ):
            build._prepare_database({"postgres": Path(), "pgvector": Path()}, self.root, self.output, "windows-x64")
        self.assertEqual([call.args[0] for call in run.call_args_list], [["nmake", "/F", "Makefile.win"], ["nmake", "/F", "Makefile.win", "install"]])
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["cwd"], vector)
            self.assertEqual(call.kwargs["env"]["PGROOT"], str(Path("../../database/pg")))

    def test_windows_vector_does_not_write_a_linked_compiler_input(self) -> None:
        postgres = self.output / "database/pg"
        vector = self.output / "vector/pgvector"
        source = vector / "src/vector.c"
        source.parent.mkdir(parents=True)
        header = postgres / "include/server/lib/simplehash.h"
        header.parent.mkdir(parents=True)
        header.write_bytes(b"header")
        other = self.root / "other"
        other.write_bytes(b"untouched")
        source.hardlink_to(other)
        with (
            patch.object(build, "extract_root", side_effect=[postgres, vector]),
            patch.object(subprocess, "run", side_effect=AssertionError("must reject before nmake")),
            self.assertRaisesRegex(ValueError, "compiler input"),
        ):
            build._prepare_database({"postgres": Path(), "pgvector": Path()}, self.root, self.output, "windows-x64")
        self.assertEqual(other.read_bytes(), b"untouched")

    def test_configured_cargo_flags_survive_before_remapping(self) -> None:
        cargo = self.root / "cargo"
        cargo.mkdir()
        (cargo / "config.toml").write_text('[build]\nrustflags = ["--cfg", "vendor"]\n')
        with patch.dict("os.environ", {"CARGO_HOME": str(cargo), "HOME": str(self.root)}, clear=True):
            flags = host_paths.rust_environment(self.root, self.output)["CARGO_ENCODED_RUSTFLAGS"]
        self.assertEqual(flags.split("\x1f")[:2], ["--cfg", "vendor"])

    def test_root_runner_home_is_retained(self) -> None:
        with patch.object(Path, "home", return_value=Path("/root")):
            self.assertIn(str(Path("/root")), host_paths._homes())

    def test_windows_c_environment_remaps_all_roots_and_requires_clang_cl(self) -> None:
        vs = self.root / "vs"
        vs_clang = vs / "VC/Tools/Llvm/x64/bin/clang-cl.exe"
        vs_clang.parent.mkdir(parents=True)
        vs_clang.write_bytes(b"MZ")
        pf = self.root / "Program Files"
        pf_clang = pf / "LLVM/bin/clang-cl.exe"
        pf_clang.parent.mkdir(parents=True)
        pf_clang.write_bytes(b"MZ")
        with patch.object(shutil, "which", return_value="/path/clang-cl"), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(host_paths._clang_cl(), "/path/clang-cl")
        with patch.object(shutil, "which", return_value=None), patch.dict(os.environ, {"VSINSTALLDIR": str(vs), "ProgramFiles": str(pf)}, clear=True):
            self.assertEqual(host_paths._clang_cl(), str(vs_clang))
        with patch.object(shutil, "which", return_value=None), patch.dict(os.environ, {"ProgramFiles": str(pf)}, clear=True):
            self.assertEqual(host_paths._clang_cl(), str(pf_clang))
        pf_clang.unlink()
        pf_clang.symlink_to(vs_clang)
        with (
            patch.object(shutil, "which", return_value=None),
            patch.dict(os.environ, {"ProgramFiles": str(pf)}, clear=True),
            self.assertRaises(FileNotFoundError),
        ):
            host_paths._clang_cl()
        with patch.object(shutil, "which", return_value=None), patch.dict(os.environ, {}, clear=True), self.assertRaises(FileNotFoundError):
            host_paths._clang_cl()

        home = r"C:\Users\sample user"
        cargo = r"C:\Users\sample user\.cargo"
        rustup = r"D:\rust toolchains\rustup"
        source = Path(r"D:\src\ragtime")
        output = Path(r"D:\out with space\desktop")
        neutral = [(home, "/build/home"), (cargo, "/build/cargo"), (rustup, "/build/rustup"), (str(source), "/build/source"), (str(output), "/build/output")]
        with (
            patch.object(host_paths, "_clang_cl", return_value=r"C:\Program Files\LLVM\bin\clang-cl.exe"),
            patch.object(host_paths, "_neutral_roots", return_value=neutral),
        ):
            with patch.dict(os.environ, {"CFLAGS_x86_64_pc_windows_msvc": "/DFOO /DBAR"}, clear=True):
                env = host_paths.windows_c_environment(source, output)
            self.assertEqual(env["CC_x86_64_pc_windows_msvc"], r"C:\Program Files\LLVM\bin\clang-cl.exe")
            self.assertEqual(env["CC_SHELL_ESCAPED_FLAGS"], "1")
            flags = shlex.split(env["CFLAGS_x86_64_pc_windows_msvc"])
            self.assertEqual(flags[:2], ["/DFOO", "/DBAR"])
            self.assertEqual(flags[2:], [f"/clang:-ffile-prefix-map={path}={mapped}" for path, mapped in neutral])
            self.assertLess(flags.index(f"/clang:-ffile-prefix-map={home}=/build/home"), flags.index(f"/clang:-ffile-prefix-map={cargo}=/build/cargo"))

            with patch.dict(os.environ, {"CFLAGS_x86_64_pc_windows_msvc": "'/DNAME=a b'", "CC_SHELL_ESCAPED_FLAGS": "1"}, clear=True):
                escaped_env = host_paths.windows_c_environment(source, output)
            escaped_flags = shlex.split(escaped_env["CFLAGS_x86_64_pc_windows_msvc"])
            self.assertEqual(escaped_flags[0], "/DNAME=a b")
            self.assertEqual(escaped_flags[1:], [f"/clang:-ffile-prefix-map={path}={mapped}" for path, mapped in neutral])

    def test_clang_cl_remaps_source_and_header_paths_with_spaces(self) -> None:
        compiler = shutil.which("clang-cl") or ("/opt/homebrew/opt/llvm/bin/clang-cl" if Path("/opt/homebrew/opt/llvm/bin/clang-cl").is_file() else None)
        if not compiler:
            self.skipTest("Needs clang-cl")
        inc = self.output / "inc"
        src_dir = self.output / "src"
        inc.mkdir()
        src_dir.mkdir()
        forced = inc / "forced.h"
        header = inc / "hdr.h"
        src = src_dir / "unit.c"
        obj = self.root / "unit.obj"
        forced.write_text("static inline const char *forced_site(void) { return __FILE__; }\n", encoding="utf-8")
        header.write_text("static inline const char *hdr_site(void) { return __FILE__; }\n", encoding="utf-8")
        src.write_text(
            '#include "hdr.h"\nconst char *src_site(void) { return __FILE__; }\n'
            "const char *from_hdr(void) { return hdr_site(); }\nconst char *from_forced(void) { return forced_site(); }\n",
            encoding="utf-8",
        )
        with patch.object(host_paths, "_clang_cl", return_value=compiler):
            env = host_paths.windows_c_environment(self.root, self.output)
        command = [
            env["CC_x86_64_pc_windows_msvc"],
            "--target=x86_64-pc-windows-msvc",
            "/nologo",
            "/O2",
            *shlex.split(env["CFLAGS_x86_64_pc_windows_msvc"]),
            f"/FI{forced}",
            f"/I{inc}",
            "/c",
            f"/Fo{obj}",
            "--",
            str(src),
        ]
        subprocess.run(command, check=True, capture_output=True)
        built = obj.read_bytes()
        self.assertNotIn(str(self.root).encode(), built)
        self.assertIn(b"\\build\\output\\", built)
        self.assertIn(b"unit.c", built)
        self.assertIn(b"hdr.h", built)
        self.assertIn(b"forced.h", built)
        linker = shutil.which("lld-link")
        if linker:
            dll = self.root / "unit.dll"
            subprocess.run(
                [
                    linker,
                    "/nologo",
                    "/DLL",
                    "/NOENTRY",
                    "/NODEFAULTLIB",
                    "/EXPORT:src_site",
                    "/EXPORT:from_hdr",
                    "/EXPORT:from_forced",
                    f"/OUT:{dll}",
                    str(obj),
                ],
                check=True,
                capture_output=True,
            )
            linked = dll.read_bytes()
            self.assertNotIn(str(self.root).encode(), linked)
            self.assertIn(b"\\build\\output\\", linked)

    def test_make_passes_a_path_with_spaces_to_the_c_compiler(self) -> None:
        compiler = shutil.which("cc")
        if not compiler or not shutil.which("make"):
            self.skipTest("Needs a Unix C toolchain")
        (self.output / "probe.c").write_text("const char *where = __FILE__;\n")
        makefile = self.root / "Makefile"
        makefile.write_text(f"all:\n\t{compiler} $(COPT) -c '{self.output / 'probe.c'}' -o '{self.root / 'probe.o'}'\n")
        subprocess.run(["make", "-f", makefile, f"COPT={host_paths.make_flags(self.root, self.output)}"], check=True, capture_output=True)
        built = (self.root / "probe.o").read_bytes()
        self.assertIn(b"/build/output/probe.c", built)
        self.assertNotIn(str(self.root).encode(), built)


if __name__ == "__main__":
    unittest.main()
