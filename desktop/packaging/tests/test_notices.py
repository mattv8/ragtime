import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from desktop.packaging import graph_notices, notices
from desktop.packaging.python_notices import python_rows
from scripts.desktop_ci import verify_notices

TARGET = "linux-x64"
SOURCES = "a" * 64
SITE = "python/lib/python3.12/site-packages"


class WriteNoticesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.payload = Path(directory.name) / "payload"
        (self.payload / "licenses").mkdir(parents=True)
        for name in ("a", "b"):
            (self.payload / f"licenses/{name}.txt").write_text(name)

    def write(self, rows, digest=SOURCES):
        notices.write_notices(self.payload, rows, digest)

    def test_output_is_sorted_deduplicated_and_accepted_by_ci(self):
        zlib = ("zlib", "1.3", "Zlib", ["licenses/a.txt"])
        attrs = ("attrs", "26", "MIT", ["licenses/b.txt", "licenses/a.txt"])
        self.write([zlib, attrs, zlib])
        self.assertEqual(verify_notices(self.payload), SOURCES)
        self.assertEqual(
            (self.payload / "THIRD-PARTY-NOTICES").read_bytes().decode(),
            f"Source: third-party-sources.tar (SHA-256: {SOURCES})\n"
            "Component\tVersion\tLicense\tLicense files\n"
            "attrs\t26\tMIT\tlicenses/b.txt;licenses/a.txt\n"
            "zlib\t1.3\tZlib\tlicenses/a.txt\n",
        )

    def test_invalid_rows_fail_without_writing(self):
        (self.payload / "licenses/empty.txt").write_text(" \n")
        (self.payload.parent / "outside.txt").write_text("text")
        (self.payload / "licenses/link.txt").symlink_to(self.payload.parent / "outside.txt")
        good = ["licenses/a.txt"]
        cases = {
            "no rows": [],
            "no name": [("", "1", "MIT", good)],
            "blank version": [("x", " ", "MIT", good)],
            "tab": [("x\ty", "1", "MIT", good)],
            "newline": [("x", "1", "MIT\nBSD", good)],
            "unicode line break": [("x", "1", "MIT\u2028BSD", good)],
            "no texts": [("x", "1", "MIT", [])],
            "missing": [("x", "1", "MIT", ["licenses/none.txt"])],
            "empty": [("x", "1", "MIT", ["licenses/empty.txt"])],
            "escape": [("x", "1", "MIT", ["../outside.txt"])],
            "absolute": [("x", "1", "MIT", [str(self.payload / "licenses/a.txt")])],
            "backslash": [("x", "1", "MIT", ["licenses\\a.txt"])],
            "separator": [("x", "1", "MIT", ["licenses/a.txt;licenses/b.txt"])],
            "link": [("x", "1", "MIT", ["licenses/link.txt"])],
            "conflict": [("x", "1", "MIT", good), ("x", "1", "BSD", good)],
        }
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.write(rows)
        with self.assertRaises(ValueError):
            self.write([("x", "1", "MIT", good)], "ABC")
        self.assertFalse((self.payload / "THIRD-PARTY-NOTICES").exists())


class ComponentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.payload = root / "payload"
        self.data = root / "native_licenses.json"
        self.pin = next(notices.TEXT_DIR.glob("*.txt")).stem
        self.contents = {
            "crates": {"ring@1": ["ISC", [self.pin]]},
            "first_party": {TARGET: {"solidworks": "host.exe"}},
            "python": {
                "sample@1": {"reviewed": [TARGET], "embedded": {TARGET: [["libz", "1.3", "Zlib", ["pg/COPYRIGHT"], {"{site}/sample.libs": "libz.so.1"}]]}}
            },
            "runtime": {
                TARGET: {
                    "components": [
                        ["PostgreSQL", "18", "PostgreSQL", ["pg/COPYRIGHT"], {"pg/bin": "postgres", "pg/lib": "vector.so"}],
                        ["ICU", "72", "ICU", [self.pin], {"pg/lib": "libicu.so.72"}],
                        ["loader", "2", "BSD", [self.pin], {}],
                    ],
                    "crates": {"files": {"engine": "schema-engine"}, "names": ["ring@1"]},
                }
            },
        }
        self.save()
        patcher = mock.patch.object(notices, "DATA", self.data)
        patcher.start()
        self.addCleanup(patcher.stop)
        for path in ("pg/bin/postgres", "pg/lib/vector.so", "pg/lib/libicu.so.72", "engine/schema-engine", "solidworks/host.exe"):
            self.add(path, b"\x7fELF")
        self.add("pg/COPYRIGHT", b"terms")
        info = f"{SITE}/sample-1.dist-info"
        self.add(f"{info}/METADATA", b"Metadata-Version: 2.4\nName: sample\nVersion: 1\nLicense-Expression: MIT\n\n")
        self.add(f"{info}/LICENSE", b"terms")
        self.add(f"{SITE}/sample/core.so", b"\x7fELF")
        self.add(f"{SITE}/sample.libs/libz.so.1", b"\x7fELF")
        self.record("sample-1", "sample/core.so", "sample.libs/libz.so.1")

    def save(self):
        self.data.write_text(json.dumps(self.contents))

    def add(self, path, data):
        (self.payload / path).parent.mkdir(parents=True, exist_ok=True)
        (self.payload / path).write_bytes(data)

    def record(self, name, *files):
        info = f"{name}.dist-info"
        self.add(f"{SITE}/{info}/RECORD", "".join(f"{path},,\n" for path in (f"{info}/METADATA", f"{info}/LICENSE", *files)).encode())

    def write(self):
        rows = [*notices.component_rows(self.payload, TARGET), *python_rows(self.payload, TARGET)]
        notices.write_notices(self.payload, rows, SOURCES)

    def test_rows_follow_the_files_that_are_present(self):
        names = [row[0] for row in notices.component_rows(self.payload, TARGET)]
        self.assertEqual(names, ["PostgreSQL", "ICU", "loader", "ring (Rust crate)"])
        (self.payload / "pg/lib/libicu.so.72").unlink()
        (self.payload / "engine/schema-engine").unlink()
        names = [row[0] for row in notices.component_rows(self.payload, TARGET)]
        self.assertEqual(names, ["PostgreSQL", "loader"])

    def test_pinned_texts_are_copied_and_verified(self):
        row = notices.component_rows(self.payload, TARGET)[1]
        self.assertEqual(row[3], [f"licenses/{self.pin}.txt"])
        self.assertEqual(hashlib.sha256((self.payload / row[3][0]).read_bytes()).hexdigest(), self.pin)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(notices, "TEXT_DIR", Path(directory)):
            with self.assertRaisesRegex(ValueError, "missing"):
                notices.component_rows(self.payload, TARGET)
            (Path(directory) / f"{self.pin}.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                notices.component_rows(self.payload, TARGET)

    def test_unknown_target_fails(self):
        with self.assertRaisesRegex(ValueError, "unknown target"):
            notices.component_rows(self.payload, "plan9")

    def test_complete_payload_is_covered(self):
        self.write()
        notices.check_coverage(self.payload, TARGET)

    def test_unlisted_native_files_fail(self):
        self.write()
        cases = {
            "pg/lib/libnew.so.1": b"\x7fELF",
            "pg/bin/renamed": b"\x7fELF",
            "python/extra.dylib": b"text",
            "python/tool": b"\xcf\xfa\xed\xfe",
            "python/tool.dat": b"MZ\x90\x00",
            f"{SITE}/orphan.pyd": b"",
        }
        for path, data in cases.items():
            with self.subTest(path):
                self.add(path, data)
                with self.assertRaisesRegex(ValueError, path):
                    notices.check_coverage(self.payload, TARGET)
                (self.payload / path).unlink()
        notices.check_coverage(self.payload, TARGET)

    def test_new_vendored_library_in_a_reviewed_wheel_fails(self):
        self.write()
        self.add(f"{SITE}/sample.libs/libnew.so.2", b"\x7fELF")
        self.record("sample-1", "sample/core.so", "sample.libs/libz.so.1", "sample.libs/libnew.so.2")
        with self.assertRaisesRegex(ValueError, "libnew.so.2"):
            notices.check_coverage(self.payload, TARGET)

    def test_distribution_missing_from_the_notices_fails(self):
        self.write()
        self.add(f"{SITE}/late-3.dist-info/METADATA", b"Metadata-Version: 2.4\nName: late\nVersion: 3\nLicense-Expression: MIT\n\n")
        self.add(f"{SITE}/late-3.dist-info/LICENSE", b"terms")
        self.record("late-3")
        with self.assertRaisesRegex(ValueError, "late 3"):
            notices.check_coverage(self.payload, TARGET)

    def test_component_row_removed_from_the_notices_fails(self):
        self.write()
        path = self.payload / "THIRD-PARTY-NOTICES"
        path.write_text("".join(line for line in path.read_text().splitlines(keepends=True) if not line.startswith("ICU\t")))
        with self.assertRaisesRegex(ValueError, "ICU 72"):
            notices.check_coverage(self.payload, TARGET)


class PinnedDataTests(unittest.TestCase):
    def test_parts_outside_the_payload_are_always_listed(self):
        # The installer and the viewer bring code that no file in the payload shows.
        everywhere = {"Open CASCADE Technology in occt-import-js"}
        outer = {
            "linux-x64": {f"{name} in the AppImage runtime" for name in ("type2-runtime", "libfuse", "squashfuse", "musl", "zlib", "Zstandard", "mimalloc")}
            | {"AppImageKit AppRun", "linuxdeploy GTK start script"},
            "macos-arm64": set(),
            "windows-x64": {"NSIS", "nsis_tauri_utils"},
        }
        with tempfile.TemporaryDirectory() as directory:
            for target, names in outer.items():
                with self.subTest(target=target):
                    listed = {row[0]: row for row in notices.component_rows(Path(directory), target)}
                    self.assertLessEqual(names | everywhere, listed.keys())
                    texts = "".join((Path(directory) / path).read_text() for path in listed["Open CASCADE Technology in occt-import-js"][3])
                    self.assertIn("Open CASCADE exception", texts)
                    self.assertIn("LESSER GENERAL PUBLIC LICENSE", texts)

    def test_every_pinned_text_exists_and_matches(self):
        data = json.loads(notices.DATA.read_bytes())
        used = {ref for value in _strings(data) for ref in [value] if notices.is_pin(ref)}
        self.assertTrue(used)
        for digest in used:
            self.assertEqual(hashlib.sha256((notices.TEXT_DIR / f"{digest}.txt").read_bytes()).hexdigest(), digest)

    def test_every_text_file_is_used(self):
        used = {value for data in (notices.DATA, graph_notices.MAPPING) for value in _strings(json.loads(data.read_bytes())) if notices.is_pin(value)}
        self.assertEqual({path.name for path in notices.TEXT_DIR.iterdir()}, {f"{digest}.txt" for digest in used})

    def test_every_wheel_entry_is_locked_and_reviewed(self):
        locks = {path.stem: set(re.findall(r"^([\w.-]+==[^\s;]+)", path.read_text(), re.MULTILINE)) for path in notices.DATA.with_name("locks").glob("*.txt")}
        self.assertEqual(len(locks), 3)
        for overlay in notices.DATA.with_name("locks").glob("cuda/*.txt"):
            locks[overlay.stem].add(overlay.read_text().split()[0])
        for key, entry in json.loads(notices.DATA.read_bytes())["python"].items():
            with self.subTest(key):
                locked = {target for target, pins in locks.items() if key.replace("@", "==") in pins}
                self.assertTrue(locked, "not in any lock")
                reviewed = set(entry.get("reviewed", []))
                self.assertLessEqual(reviewed, locked)
                embedded = set(entry.get("embedded", {})) | set(entry.get("crates", {}))
                self.assertLessEqual(embedded - {"all"}, reviewed)
                self.assertTrue(reviewed or not embedded, "embedded parts without a review")

    def test_crate_references_resolve(self):
        data = json.loads(notices.DATA.read_bytes())
        names = [name for entry in data["python"].values() for group in entry.get("crates", {}).values() for name in group]
        names += [name for runtime in data["runtime"].values() for name in runtime["crates"]["names"]]
        self.assertEqual(set(names), set(data["crates"]))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


if __name__ == "__main__":
    unittest.main()
