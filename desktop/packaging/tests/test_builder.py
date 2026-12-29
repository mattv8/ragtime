import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path


class BuilderTests(unittest.TestCase):
    def test_windows_downloads_webview_only_when_needed_and_preserves_wry_defaults(self) -> None:
        import tomllib

        root = Path(__file__).resolve().parents[3]
        tauri = root / "desktop/src-tauri"
        config = json.loads((tauri / "tauri.conf.json").read_bytes())
        self.assertEqual(config["bundle"]["windows"]["webviewInstallMode"]["type"], "downloadBootstrapper")
        # Recheck Wry's SmartScreen default and the Microsoft notice if either changes.
        packages = tomllib.loads((tauri / "Cargo.lock").read_text())["package"]
        self.assertEqual([item["version"] for item in packages if item["name"] == "wry"], ["0.58.2"])
        for path in [*tauri.glob("tauri*.json"), *(tauri / "src").rglob("*.rs")]:
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?i)additional_?browser_?args|WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")

    def test_windows_setup_shows_the_license_it_installs(self) -> None:
        from desktop.packaging import build

        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory)
            shown = Path(build.windows_bundle(payload)["licenseFile"])
            build.stage_windows_license(payload)
            self.assertTrue(shown.is_relative_to(payload))
            data = shown.read_bytes()
        # The NSIS license page only breaks lines at CRLF; Git checks this file out with LF.
        self.assertEqual(data.count(b"\n"), data.count(b"\r\n"))
        self.assertGreater(data.count(b"\r\n"), 20)
        text = data.decode("ascii").replace("\r\n", "\n")
        self.assertIn((build.ROOT / "LICENSE").read_text(encoding="utf-8").strip(), text)
        self.assertLessEqual(max(map(len, text.splitlines())), 80)

    def test_linux_database_module_is_linked_without_a_search_path(self) -> None:
        # patchelf would remove the entry later but leave the build folder's name in the file.
        from unittest.mock import patch

        from desktop.packaging import build

        with tempfile.TemporaryDirectory() as directory, patch.object(build, "extract_root", return_value=Path(directory)):
            with patch.object(build.subprocess, "run", side_effect=InterruptedError) as run, self.assertRaises(InterruptedError):
                build._prepare_database({"postgres": Path(), "pgvector": Path()}, Path(directory), Path(directory), "linux-x64")
            self.assertIn("enable_rpath=no", run.call_args.args[0])

    def test_notices_name_the_built_source_archive_and_every_collector(self) -> None:
        from unittest.mock import patch

        from desktop.packaging import build

        for target in ("macos-arm64", "linux-x64"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                payload = Path(directory) / "payload"
                payload.mkdir()
                (payload / "LICENSE").write_text("text", encoding="utf-8")
                row = lambda name: [(name, "1", "MIT", ["LICENSE"])]  # noqa: E731
                with (
                    patch.object(build, "build_sources", return_value="ab" * 32) as sources,
                    patch.object(build, "component_rows", return_value=row("engine")),
                    patch.object(build, "python_rows", return_value=row("wheel")),
                    patch.object(build, "graph_notices", return_value=row("crate")),
                    patch.object(build, "linux_notices", return_value=row("gtk")),
                    patch.object(build, "check_coverage") as coverage,
                ):
                    build.add_notices(payload, Path(directory), target)
                sources.assert_called_once_with(target, Path(directory))
                coverage.assert_called_once_with(payload, target)
                lines = (payload / "THIRD-PARTY-NOTICES").read_text(encoding="utf-8").splitlines()
                self.assertIn("ab" * 32, lines[0])
                expected = {"engine", "wheel", "crate"} | ({"gtk"} if target == "linux-x64" else set())
                self.assertEqual({line.split("\t")[0] for line in lines[2:]}, expected)

    def test_host_copy_rejects_unexpected_binaries_and_unverified_dependency(self) -> None:
        from desktop.packaging.build import stage_host

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            published = root / "published"
            published.mkdir()
            for name in ("ragtime-solidworks-host.exe", "ragtime-solidworks-host.exe.config", "StaleDesktopFixture.dll"):
                (published / name).write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                stage_host(published, root / "packaged")
            self.assertFalse((root / "packaged").exists())
            (published / "StaleDesktopFixture.dll").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                stage_host(published, root / "packaged")

    def test_archive_cannot_write_through_a_link(self) -> None:
        from desktop.packaging.build import extract_root

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "bad.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                entry = tarfile.TarInfo("python/../../outside")
                entry.size = 3
                stream.addfile(entry, io.BytesIO(b"bad"))
            with self.assertRaises((tarfile.FilterError, ValueError)):
                extract_root(archive, root / "work")
            self.assertFalse((root / "outside").exists())

    def test_seal_records_each_payload_byte_and_excludes_its_own_digest(self) -> None:
        from desktop.packaging.build import seal

        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory)
            (payload / "model").write_bytes(b"abc")
            digest, files = seal(payload)
            self.assertEqual(len(digest), 64)
            self.assertEqual(files, [{"path": "model", "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "size": 3}])
