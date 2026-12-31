"""The source archive must be complete, exact and reproducible, or the build must fail."""

import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import call, patch

from desktop.packaging import build, third_party_sources

COMMIT = "0123456789abcdef0123456789abcdef01234567"
LOCKS = Path(third_party_sources.__file__).with_name("locks")
TARGETS = ("linux-x64", "macos-arm64", "windows-x64")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SourceArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "output"
        self.remote: dict[str, bytes] = {}
        self.pins: dict = {"components": [], "debian": {"snapshot": "20260101T000000Z", "sources": {}, "packages": {}}}
        self.enterContext(patch.object(third_party_sources, "PINS", self.root / "pins.json"))
        self.enterContext(patch.object(third_party_sources, "_acquire", self.acquire))
        self.enterContext(patch.object(subprocess, "check_output", return_value=COMMIT + "\n"))

    def acquire(self, source: dict[str, str], output: Path) -> Path:
        data = self.remote[source["url"]]
        if digest(data) != source["sha256"]:
            raise ValueError("SHA-256 mismatch")
        path = output / source["filename"]
        path.write_bytes(data)
        return path

    def component(self, name: str = "alpha", version: str = "1.0", **changes) -> dict:
        url = f"https://example.org/{name}-{version}.tar.gz"
        data = f"{name} {version}".encode()
        self.remote[url] = data
        entry = {
            "name": name,
            "version": version,
            "licence": "MPL-2.0",
            "targets": list(TARGETS),
            "files": [{"url": url, "sha256": digest(data)}],
            **changes,
        }
        self.pins["components"].append(entry)
        return entry

    def debian_source(self, name: str, copyleft: bool = True) -> None:
        filename = f"{name}_1.0-1~deb12u1.dsc"
        url = f"https://snapshot.debian.org/archive/debian-security/20260101T000000Z/pool/main/{name}/{filename}"
        self.remote[url] = name.encode()
        self.pins["debian"]["sources"][name] = {
            "version": "2:1.0-1~deb12u1",
            "licence": "LGPL-2.1-or-later",
            "copyleft": copyleft,
            "archive": "debian-security",
            "directory": f"pool/main/{name}",
            "files": {filename: digest(name.encode())},
        }

    def build(self, target: str = "macos-arm64") -> str:
        third_party_sources.PINS.write_text(json.dumps(self.pins))
        return third_party_sources.build_sources(target, self.output)

    def members(self) -> dict[str, bytes]:
        with tarfile.open(self.output / "third-party-sources.tar") as archive:
            return {member.name: archive.extractfile(member).read() for member in archive}  # type: ignore[union-attr]

    def assert_rejected(self, message: str, target: str = "macos-arm64") -> None:
        with self.assertRaisesRegex(ValueError, message):
            self.build(target)
        self.assertFalse((self.output / "third-party-sources.tar").exists())

    def test_archives_original_files_and_describes_each_component(self) -> None:
        self.component("beta", "2.0", note="Built with recipe X.")
        alpha = self.component()
        result = self.build()
        self.assertEqual(result, digest((self.output / "third-party-sources.tar").read_bytes()))
        members = self.members()
        self.assertEqual(list(members), ["README.txt", "sources/alpha-1.0/alpha-1.0.tar.gz", "sources/beta-2.0/beta-2.0.tar.gz"])
        self.assertEqual(members["sources/alpha-1.0/alpha-1.0.tar.gz"], b"alpha 1.0")
        readme = members["README.txt"].decode()
        for text in (
            COMMIT,
            "macos-arm64",
            "MPL-2.0",
            alpha["files"][0]["url"],
            alpha["files"][0]["sha256"],
            "Built with recipe X.",
        ):
            self.assertIn(text, readme)

    def test_archive_is_reproducible(self) -> None:
        self.component("beta")
        self.component("alpha")
        first = self.build()
        self.pins["components"].reverse()
        self.assertEqual(self.build(), first)
        with tarfile.open(self.output / "third-party-sources.tar") as archive:
            for member in archive:
                self.assertEqual((member.mtime, member.uid, member.gid, member.uname, member.gname, member.mode), (0, 0, 0, "", "", 0o644))

    def test_selects_only_components_of_the_target(self) -> None:
        self.component("everywhere")
        self.component("windows-only", targets=["windows-x64"])
        self.build()
        self.assertNotIn("sources/windows-only-1.0/windows-only-1.0.tar.gz", self.members())

    def test_linux_adds_copyleft_debian_sources_under_their_original_names(self) -> None:
        self.component()
        self.debian_source("gtk")
        self.debian_source("zlib", copyleft=False)
        self.build("linux-x64")
        self.assertEqual(
            list(self.members()),
            ["README.txt", "sources/alpha-1.0/alpha-1.0.tar.gz", "sources/gtk-1.0-1~deb12u1/gtk_1.0-1~deb12u1.dsc"],
        )
        self.build("windows-x64")
        self.assertNotIn("sources/gtk-1.0-1~deb12u1/gtk_1.0-1~deb12u1.dsc", self.members())

    def test_rejects_changed_content_and_removes_an_older_archive(self) -> None:
        entry = self.component()
        self.build()
        self.remote[entry["files"][0]["url"]] = b"changed"
        self.assert_rejected("mismatch")

    def test_rejects_incomplete_or_unsafe_pins(self) -> None:
        digest_of_nothing = digest(b"")
        cases = {
            "missing licence": ({"licence": " "}, "alpha"),
            "missing files": ({"files": []}, "alpha"),
            "missing targets": ({"targets": []}, "alpha"),
            "unknown target": ({"targets": ["linux"]}, "alpha"),
            "unsafe name": ({"name": "../alpha"}, "name"),
            "unsafe version": ({"version": "1/0"}, "name"),
            "unsafe filename": ({"files": [{"url": "https://example.org/a", "sha256": digest_of_nothing, "filename": "../a"}]}, "name"),
            "plain http": ({"files": [{"url": "http://example.org/a", "sha256": digest_of_nothing}]}, "HTTPS"),
            "credentials": ({"files": [{"url": "https://user@example.org/a", "sha256": digest_of_nothing}]}, "HTTPS"),
            "missing hash": ({"files": [{"url": "https://example.org/a"}]}, "SHA-256"),
            "short hash": ({"files": [{"url": "https://example.org/a", "sha256": "ab"}]}, "SHA-256"),
        }
        for case, (changes, message) in cases.items():
            with self.subTest(case):
                self.pins["components"] = []
                self.component(**changes)
                self.assert_rejected(message)

    def test_rejects_missing_fields_duplicates_and_empty_selection(self) -> None:
        del self.component()["licence"]
        self.assert_rejected("licence")
        self.pins["components"] = []
        self.component()
        self.component()
        self.assert_rejected("Duplicate")
        self.pins["components"] = []
        self.assert_rejected("No source")

    def test_rejects_an_unknown_target(self) -> None:
        self.component()
        self.assert_rejected("target", target="common")

    def test_gives_up_when_downloads_exceed_the_time_limit(self) -> None:
        self.component()
        release = threading.Event()
        self.addCleanup(release.set)

        def stalled(source: dict[str, str], output: Path) -> Path:
            release.wait(10)
            return output

        with (
            patch.object(third_party_sources, "_acquire", stalled),
            patch.object(third_party_sources, "_TIME_LIMIT", 0.01),
            self.assertRaisesRegex(TimeoutError, "limit"),
        ):
            self.build()


class RebuildInstructionTests(unittest.TestCase):
    """The commands in the text must keep a file that the user replaced between them."""

    def text(self, target: str) -> str:
        return third_party_sources.rebuild_instructions(target, COMMIT)

    def commands(self, target: str) -> list[str]:
        return re.findall(r'python -c "([^"]+)"', self.text(target))

    def test_documented_commands_build_from_the_payload_the_user_changed(self) -> None:
        for target in TARGETS:
            with self.subTest(target), tempfile.TemporaryDirectory() as directory:
                output = Path(directory).resolve() / "new"
                library = output / "payload/pg/lib/library"
                sealed = []

                def prepare(_target: str, folder: Path) -> Path:
                    (folder / "payload/pg/lib").mkdir(parents=True)
                    library.write_bytes(b"original")
                    return folder / "payload"

                def bundle(*args: object) -> None:
                    sealed.append((args, library.read_bytes()))

                first, last, *after_replacing = (command.replace("OUTPUT", output.as_posix()) for command in self.commands(target))
                with (
                    patch.object(build, "prepare", side_effect=prepare) as prepared,
                    patch.object(build, "bundle", bundle),
                    patch.object(build.windows_manifests, "prepare") as manifests,
                ):
                    exec(first, {})
                    library.write_bytes(b"changed")
                    for command in after_replacing:
                        exec(command, {})
                    exec(last, {})
                prepared.assert_called_once_with(target, output)
                self.assertEqual(manifests.call_args_list, [call(output / "payload", output / "work")] if target == "windows-x64" else [])
                self.assertEqual(sealed, [((target, output, output / "payload"), b"changed")])

    def test_instructions_follow_the_order_replace_after_prepare(self) -> None:
        for target in TARGETS:
            text = self.text(target)
            self.assertLess(text.index("build.prepare"), text.index("4. Replace"))
            self.assertLess(text.index("4. Replace"), text.index("build.bundle"))
            self.assertIn(COMMIT, text)
            self.assertIn("unsigned", text)

    def test_only_linux_describes_system_libraries_and_the_appimage_runtime(self) -> None:
        for target in TARGETS:
            for subject in ("GTK", "runtime-x86_64", "Debian 12"):
                self.assertEqual(subject in self.text(target), target == "linux-x64", (target, subject))

    def test_tool_versions_match_the_workflow(self) -> None:
        workflow = (build.ROOT / ".github/workflows/desktop-ci.yml").read_text(encoding="utf-8")
        for target in TARGETS:
            text = self.text(target)
            for pattern in (r"uv==([\d.]+)", r"--version '=([\d.]+)'", r"node-version: '(\d+)'", r"--default-toolchain ([\d.]+)"):
                self.assertIn(re.search(pattern, workflow)[1], text)  # type: ignore[index]


class PinnedDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pins = json.loads(third_party_sources.PINS.read_text(encoding="utf-8"))

    def test_every_target_has_valid_pins(self) -> None:
        for target in TARGETS:
            names = {component.name for component in third_party_sources.source_components(target)}
            self.assertLessEqual({"occt-import-js", "option-ext", "freetds", "psycopg-binary"}, names)

    def test_python_component_versions_match_the_locks(self) -> None:
        for target in TARGETS:
            lock = dict(re.findall(r"^([a-z0-9-]+)==([^ ;\\]+)", (LOCKS / f"{target}.txt").read_text(encoding="utf-8"), re.MULTILINE))
            pinned: dict[str, set[str]] = {}
            for component in self.pins["components"]:
                if target in component["targets"]:
                    pinned.setdefault(component["name"], set()).add(component["version"])
            for name in pinned.keys() & lock.keys():
                with self.subTest(target=target, package=name):
                    self.assertIn(lock[name], pinned[name])


if __name__ == "__main__":
    unittest.main()
