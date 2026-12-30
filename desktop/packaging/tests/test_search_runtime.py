"""Cross-check local-search wheel selection against the dependency and notice gates."""

import hashlib
import tempfile
import tomllib
import unittest
from pathlib import Path

from packaging.requirements import Requirement

from desktop.packaging import host_paths, python_notices, python_runtime, third_party_sources
from scripts import desktop_ci

ROOT = Path(__file__).resolve().parents[3]
LOCKS = ROOT / "desktop/packaging/locks"


class SearchRuntimeTests(unittest.TestCase):
    def test_server_and_legacy_resolve_the_locked_native_cpu_runtime(self) -> None:
        groups = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        for platform, python, expected in (("linux", "3.12", "1.28.0"), ("linux", "3.10", "1.23.2"), ("win32", "3.12", "1.20.1")):
            environment = {"sys_platform": platform, "python_version": python}
            app = [req for req in map(Requirement, groups["app"]) if req.marker is None or req.marker.evaluate(environment)]
            with self.subTest(platform=platform, python=python):
                self.assertEqual([str(req.specifier) for req in app if req.name.startswith("onnxruntime")], [f"=={expected}"])
                self.assertEqual([str(req.specifier) for req in app if req.name == "tokenizers"], ["==0.22.2"])
        for target in ("linux-x64", "windows-x64", "macos-arm64"):
            versions = desktop_ci.check_wheel_lock(target)
            self.assertEqual(versions["onnxruntime"], "1.28.0")
            self.assertEqual(versions["tokenizers"], "0.22.2")

    def test_cuda_selects_one_locked_runtime_without_changing_other_dependencies(self) -> None:
        for target in ("linux-x64", "windows-x64"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                payload = Path(directory)
                python_runtime.select_runtime(payload, target, "cuda")
                cpu = desktop_ci.check_wheel_lock(target)
                gpu = desktop_ci.check_wheel_lock(target, payload)
                self.assertEqual(gpu.pop("onnxruntime-gpu"), cpu.pop("onnxruntime"))
                self.assertEqual(gpu, cpu)
                with host_paths.wheel_lock(LOCKS, target, payload) as lock:
                    lines = lock.read_text().replace("\\\n", " ").splitlines()
                    runtime_lines = [line for line in lines if line.startswith("onnxruntime")]
                    self.assertEqual(runtime_lines, [(LOCKS / "cuda" / f"{target}.txt").read_text().strip()])

    def test_wrong_platform_or_modified_overlay_is_not_a_valid_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory)
            with self.assertRaises(ValueError):
                python_runtime.select_runtime(payload, "macos-arm64", "cuda")
            python_runtime.select_runtime(payload, "linux-x64", "cuda")
            for invalid in [(LOCKS / "cuda/windows-x64.txt").read_bytes(), hashlib.sha256(b"wrong").digest()]:
                (payload / "cuda.txt").write_bytes(invalid)
                with self.assertRaises(ValueError):
                    desktop_ci.check_wheel_lock("linux-x64", payload)
                with self.assertRaises(ValueError), host_paths.wheel_lock(LOCKS, "linux-x64", payload):
                    self.fail("untrusted lock accepted")

    def test_cuda_inventory_retains_runtime_components_and_adds_header_notices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory)
            site = payload / "python/lib/python3.12/site-packages"
            info = site / "onnxruntime_gpu-1.28.0.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_bytes(b"Name: onnxruntime-gpu\nVersion: 1.28.0\nLicense: MIT License\n\n")
            (info / "RECORD").write_text("onnxruntime/capi/libonnxruntime_providers_cuda.so,,\n")
            (site / "onnxruntime/capi").mkdir(parents=True)
            (site / "onnxruntime/capi/libonnxruntime_providers_cuda.so").write_bytes(b"\x7fELF")
            for name in ("LICENSE", "ThirdPartyNotices.txt"):
                (site / "onnxruntime" / name).write_text("notice")
            rows = {row[0]: row for row in python_notices.python_rows(payload, "linux-x64")}
            self.assertLessEqual(
                {"onnxruntime-gpu", "Eigen in onnxruntime-gpu", "CUTLASS in onnxruntime-gpu", "cuDNN Frontend in onnxruntime-gpu"}, rows.keys()
            )
            for name in ("CUTLASS", "cuDNN Frontend"):
                self.assertTrue(all((payload / path).is_file() for path in rows[f"{name} in onnxruntime-gpu"][3]))

    def test_source_archive_rebuilds_the_selected_runtime(self) -> None:
        instructions = third_party_sources.rebuild_instructions("windows-x64", "a" * 40, runtime="cuda")
        self.assertIn("build.prepare('windows-x64', o, 'cuda')", instructions)
