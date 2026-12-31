import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from desktop.packaging import notices, python_notices

TARGET = "linux-x64"
SITE = "python/lib/python3.12/site-packages"


class PythonNoticesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.payload = root / "payload"
        self.site = self.payload / SITE
        self.data = root / "native_licenses.json"
        self.set_data({})
        patcher = mock.patch.object(notices, "DATA", self.data)
        patcher.start()
        self.addCleanup(patcher.stop)

    def set_data(self, python, crates=None):
        self.data.write_text(json.dumps({"crates": crates or {}, "first_party": {}, "python": python, "runtime": {}}))

    def install(self, name, version, metadata="License-Expression: MIT\n", files=(), texts=("licenses/LICENSE",)):
        info = f"{name.replace('-', '_')}-{version}.dist-info"
        contents = {
            f"{info}/METADATA": f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n{metadata}\n",
            **{f"{info}/{text}": "terms" for text in texts},
        }
        contents.update({file: "\x7fELF" for file in files})
        for path, text in contents.items():
            (self.site / path).parent.mkdir(parents=True, exist_ok=True)
            (self.site / path).write_text(text)
        (self.site / info / "RECORD").write_text("".join(f"{path},,\n" for path in [*contents, f"{info}/RECORD"]))
        return info

    def rows(self):
        return python_notices.python_rows(self.payload, TARGET)

    def test_pure_package_uses_installed_metadata_and_texts(self):
        info = self.install("sample-pkg", "1.2", texts=("LICENSE", "licenses/vendor/AUTHORS"))
        self.assertEqual(self.rows(), [("sample-pkg", "1.2", "MIT", [f"{SITE}/{info}/LICENSE", f"{SITE}/{info}/licenses/vendor/AUTHORS"])])

    def test_licence_falls_back_to_short_field_then_single_classifier(self):
        cases = {
            "License: BSD\n": "BSD",
            "License: UNKNOWN\nClassifier: License :: OSI Approved :: MIT License\n": "MIT License",
            "Classifier: License :: OSI Approved :: MIT License\n": "MIT License",
        }
        for metadata, expected in cases.items():
            with self.subTest(metadata=metadata):
                self.install("sample", "1", metadata)
                self.assertEqual(self.rows()[0][2], expected)

    def test_ambiguous_licence_needs_a_reviewed_value(self):
        metadata = "Classifier: License :: OSI Approved :: MIT License\nClassifier: License :: OSI Approved :: BSD License\n"
        for text in (metadata, "", "License: MIT License\n        \n        Permission is granted\n"):
            with self.subTest(metadata=text):
                self.set_data({})
                self.install("sample", "1", text)
                with self.assertRaisesRegex(ValueError, "sample@1"):
                    self.rows()
                self.set_data({"sample@1": {"licence": "MIT OR BSD-2-Clause"}})
                self.assertEqual(self.rows()[0][2], "MIT OR BSD-2-Clause")

    def test_missing_text_fails_until_one_is_pinned(self):
        self.install("sample", "1", texts=())
        with self.assertRaisesRegex(ValueError, "no licence text for sample@1"):
            self.rows()
        digest = next(notices.TEXT_DIR.glob("*.txt")).stem
        self.set_data({"sample@1": {"texts": [digest]}})
        self.assertEqual(self.rows()[0][3], [f"licenses/{digest}.txt"])
        self.assertTrue((self.payload / f"licenses/{digest}.txt").is_file())

    def test_native_wheel_needs_review_for_its_exact_version_and_target(self):
        self.install("sample", "2", files=("sample/core.so",))
        for python in ({}, {"sample@1": {"reviewed": [TARGET]}}, {"sample@2": {"reviewed": ["windows-x64"]}}):
            with self.subTest(python=python):
                self.set_data(python)
                with self.assertRaisesRegex(ValueError, "sample@2.*not been reviewed"):
                    self.rows()
        self.set_data({"sample@2": {"reviewed": [TARGET]}})
        self.assertEqual(len(self.rows()), 1)

    def test_embedded_parts_and_crates_get_rows(self):
        info = self.install("sample", "2", files=("sample/core.so", "sample.libs/libz-1.so"))
        text = f"{{site}}/{info}/licenses/LICENSE"
        self.set_data(
            {
                "sample@2": {
                    "reviewed": [TARGET],
                    "embedded": {
                        "all": [["helper", "not stated by the wheel", "MIT", [text]]],
                        TARGET: [["zlib", "1.3", "Zlib", [text], {"{site}/sample.libs": "libz-1.so"}]],
                        "windows-x64": [["other", "1", "MIT", [text]]],
                    },
                    "crates": {TARGET: ["serde@1.0"]},
                }
            },
            {"serde@1.0": ["MIT", [next(notices.TEXT_DIR.glob("*.txt")).stem]]},
        )
        self.assertEqual(
            [row[:3] for row in self.rows()],
            [
                ("sample", "2", "MIT"),
                ("helper in sample", "not stated by the wheel", "MIT"),
                ("zlib in sample", "1.3", "Zlib"),
                ("serde (Rust crate)", "1.0", "MIT"),
            ],
        )

    def test_embedded_library_removed_from_the_payload_gets_no_row(self):
        info = self.install("sample", "2", files=("sample/core.so",))
        zlib = ["zlib", "1.3", "Zlib", [f"{{site}}/{info}/licenses/LICENSE"], {"{site}/sample.libs": "libz-1.so"}]
        self.set_data({"sample@2": {"reviewed": [TARGET], "embedded": {"all": [zlib]}}})
        self.assertEqual([row[0] for row in self.rows()], ["sample"])

    def test_missing_record_and_duplicate_installation_fail(self):
        info = self.install("sample", "1")
        (self.site / info / "RECORD").unlink()
        with self.assertRaisesRegex(ValueError, "RECORD"):
            self.rows()
        self.install("sample", "1")
        self.install("sample", "2")
        with self.assertRaisesRegex(ValueError, "installed twice"):
            self.rows()

    def test_empty_site_fails(self):
        self.site.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "no installed Python packages"):
            self.rows()


if __name__ == "__main__":
    unittest.main()
