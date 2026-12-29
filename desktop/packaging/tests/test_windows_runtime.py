"""Offline checks for the pinned Windows C runtime in the desktop payload."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import windows_runtime

VCRUNTIME = "python/vcruntime140.dll"
VCRUNTIME_1 = "python/vcruntime140_1.dll"
MSVCP = "python/Lib/site-packages/numpy.libs/msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll"
ONNX = "python/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
MICROSOFT_SIGNER = "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US"


class WindowsRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve() / "payload"
        self.system_root = Path(directory).resolve() / "Windows"
        self.enterContext(patch.dict(os.environ, {"SystemRoot": str(self.system_root)}))
        self.contents = {VCRUNTIME: b"vcruntime", VCRUNTIME_1: b"vcruntime-1", MSVCP: b"msvcp"}
        pins = {
            VCRUNTIME: ("14.44.35211.0", hashlib.sha256(self.contents[VCRUNTIME]).hexdigest()),
            VCRUNTIME_1: ("14.44.35211.0", hashlib.sha256(self.contents[VCRUNTIME_1]).hexdigest()),
            MSVCP: ("14.40.33810.0", hashlib.sha256(self.contents[MSVCP]).hexdigest()),
        }
        self.enterContext(patch.object(windows_runtime, "_PINNED", {k: windows_runtime._Pin(*v) for k, v in pins.items()}))
        self.versions = {VCRUNTIME: "14.44.35211.0", VCRUNTIME_1: "14.44.35211.0", MSVCP: "14.40.33810.0"}
        for relative, data in self.contents.items():
            self._write(relative, data)
        self.records: dict[str, dict[str, str]] = {}
        for relative in self.contents:
            self.records[relative] = self._microsoft(relative)
        self.run = self.enterContext(patch.object(windows_runtime.subprocess, "run", side_effect=self._powershell))

    def _write(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def _microsoft(self, relative: str) -> dict[str, str]:
        return {
            "FileVersion": self.versions.get(relative, ""),
            "CompanyName": "Microsoft Corporation",
            "SignatureStatus": "Valid",
            "Signer": MICROSOFT_SIGNER,
        }

    def _powershell(self, argv, **kwargs):
        paths = json.loads(kwargs["input"].decode("utf-8"))
        by_path = {str(self.root / relative): relative for relative in self.records}
        items = []
        for path in paths:
            relative = by_path.get(path)
            record = self.records.get(relative, {"FileVersion": "", "CompanyName": "Vendor", "SignatureStatus": "NotSigned", "Signer": ""})
            items.append({"Path": path, **record})
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(items).encode("utf-8"), stderr=b"")

    def test_accepts_pinned_runtime_and_unrelated_unsigned_dll(self) -> None:
        self._write("python/_ssl.pyd", b"ssl")
        self._write("po/bin/libpq.dll", b"pq")
        self.records["po/bin/libpq.dll"] = {"FileVersion": "18.0.7.0", "CompanyName": "PostgreSQL", "SignatureStatus": "NotSigned", "Signer": ""}
        windows_runtime.verify_windows_runtime(self.root)
        self.assertEqual(self.run.call_count, 1)

    def test_invokes_windows_powershell_safely_without_user_strings_in_argv(self) -> None:
        windows_runtime.verify_windows_runtime(self.root)
        argv = self.run.call_args.args[0]
        expected = self.system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        self.assertEqual(argv[0], str(expected))
        self.assertEqual(argv[1:4], ["-NoProfile", "-NonInteractive", "-Command"])
        self.assertEqual(len(argv), 5)
        for relative in self.contents:
            self.assertNotIn(str(self.root / relative), argv[4])
        self.assertTrue(self.run.call_args.kwargs["check"])

    def test_requires_windows_system_root(self) -> None:
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            windows_runtime.verify_windows_runtime(self.root)
        self.run.assert_not_called()

    def test_rejects_missing_pinned_file_before_powershell(self) -> None:
        (self.root / MSVCP).unlink()
        with self.assertRaises(FileNotFoundError):
            windows_runtime.verify_windows_runtime(self.root)
        self.run.assert_not_called()

    def test_rejects_changed_pinned_bytes(self) -> None:
        self._write(VCRUNTIME, b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_wrong_pinned_version(self) -> None:
        self.records[VCRUNTIME_1]["FileVersion"] = "14.44.35212.0"
        with self.assertRaisesRegex(ValueError, "version"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_pinned_file_without_valid_authenticode(self) -> None:
        self.records[MSVCP]["SignatureStatus"] = "HashMismatch"
        with self.assertRaisesRegex(ValueError, "signature"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_pinned_file_signed_by_other_publisher(self) -> None:
        self.records[VCRUNTIME]["Signer"] = "CN=Microsoft Corporation Fake, O=Other, C=US"
        with self.assertRaisesRegex(ValueError, "signer"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_allows_only_the_exact_mit_licensed_onnx_runtime(self) -> None:
        self._write(ONNX, b"onnx")
        self.records[ONNX] = self._microsoft(ONNX)
        digest = hashlib.sha256(b"onnx").hexdigest()
        with patch.object(windows_runtime, "_OPEN_SOURCE", {ONNX: digest}):
            windows_runtime.verify_windows_runtime(self.root)
            self._write(ONNX, b"other")
            with self.assertRaisesRegex(ValueError, "Unexpected Microsoft"):
                windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_extra_microsoft_dll(self) -> None:
        self._write("python/Lib/site-packages/onnxruntime.dll", b"onnx")
        self.records["python/Lib/site-packages/onnxruntime.dll"] = self._microsoft("python/Lib/site-packages/onnxruntime.dll")
        with self.assertRaisesRegex(ValueError, "Unexpected Microsoft"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_extra_microsoft_signed_dll_with_other_company_name(self) -> None:
        self._write("dotnet/extra.dll", b"extra")
        self.records["dotnet/extra.dll"] = {"FileVersion": "", "CompanyName": "Vendor", "SignatureStatus": "Valid", "Signer": MICROSOFT_SIGNER}
        with self.assertRaisesRegex(ValueError, "Unexpected Microsoft"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_unpinned_vc_family_dll(self) -> None:
        self._write("python/vcruntime140_app.dll", b"app")
        self.records["python/vcruntime140_app.dll"] = {"FileVersion": "", "CompanyName": "Vendor", "SignatureStatus": "NotSigned", "Signer": ""}
        with self.assertRaisesRegex(ValueError, "Unexpected Microsoft"):
            windows_runtime.verify_windows_runtime(self.root)

    def test_rejects_symlinked_dll_before_powershell(self) -> None:
        outside = self.root.parent / "outside.dll"
        outside.write_bytes(b"outside")
        link = self.root / "po/bin/linked.dll"
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(outside)
        except OSError as error:
            self.skipTest(f"Symlinks unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "link"):
            windows_runtime.verify_windows_runtime(self.root)
        self.run.assert_not_called()

    def test_rejects_missing_payload_directory(self) -> None:
        with self.assertRaises(FileNotFoundError):
            windows_runtime.verify_windows_runtime(self.root / "absent")


if __name__ == "__main__":
    unittest.main()
