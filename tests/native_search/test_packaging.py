import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from base64 import b64decode
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from desktop.packaging import inputs

install_local_search = import_module("docker.scripts.install_local_search")

# Synthetic ONNX Expand(1.0, [1, 1, 384]) with the three BERT inputs, opset 13.
MODEL = b64decode(
    "CAg6lQEKGQoFdmFsdWUKBXNoYXBlEgF5IgZFeHBhbmQSBHRlc3QqEQgBEAEiBAAAgD9CBXZhbHVlKhEIAxAHOgQBAYADQgVzaGFwZVoRCglpbnB1"
    "dF9pZHMSBAoCCAdaFgoOYXR0ZW50aW9uX21hc2sSBAoCCAdaFgoOdG9rZW5fdHlwZV9pZHMSBAoCCAdiCQoBeRIECgIIAUICEA0="
)
TOKENIZER = b'{"model":{"type":"WordLevel","vocab":{"[UNK]":0,"[PAD]":1},"unk_token":"[UNK]"}}'


class LocalSearchPackagingTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory = root / "models"
        self.manifest = root / "sources.json"
        self.common = json.loads(inputs.SOURCES.read_text())["common"]
        self.download = self.enterContext(patch.object(inputs, "urlopen"))

    def install(self, model: bytes = MODEL) -> None:
        assets = {"model": model, "tokenizer": TOKENIZER, "model_license": b"fixture license"}
        for key, data in assets.items():
            self.common[key]["sha256"] = hashlib.sha256(data).hexdigest()
        self.manifest.write_text(json.dumps({"common": self.common}))
        self.download.side_effect = [io.BytesIO(data) for data in assets.values()]
        install_local_search.install(self.directory, self.manifest)

    def test_installs_only_readable_model_pack_and_attribution_and_runs_offline(self) -> None:
        self.install()
        if os.name != "nt":
            self.assertEqual(self.directory.stat().st_mode & 0o777, 0o755)
            for path in self.directory.iterdir():
                self.assertEqual(path.stat().st_mode & 0o777, 0o644)
        self.assertEqual((self.directory / "FlagEmbedding-LICENSE").read_bytes(), b"fixture license")
        notice = json.loads((self.directory / "NOTICE.json").read_text())
        self.assertEqual(notice["id"], "bge-small-en-v1.5")
        self.assertEqual(notice["sources"], {key: self.common[key] for key in ("model", "tokenizer", "model_license")})
        # Start without a populated cache or imported runtime, as the image verification does.
        script = """
import os, sys
from pathlib import Path
def offline(event, args):
    if event.startswith("socket."):
        raise AssertionError("offline verification attempted networking")
sys.addaudithook(offline)
from docker.scripts.install_local_search import verify
assert 'onnxruntime' not in sys.modules
verify(Path(sys.argv[1]), Path(sys.argv[2]))
assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'
"""
        environment = dict(os.environ, ORT_DISABLE_TELEMETRY="0", HF_HOME=str(self.directory.parent / "empty"))
        subprocess.run([sys.executable, "-B", "-c", script, self.directory, self.manifest], env=environment, check=True, timeout=60)

    def test_source_revision_and_attribution_cannot_drift_before_download(self) -> None:
        self.download.side_effect = AssertionError("invalid manifest reached the downloader")
        for key, field in (("model", "version"), ("tokenizer", "url"), ("model_license", "notice")):
            with self.subTest(key=key, field=field), patch.dict(self.common[key], {field: "https://example.invalid/latest"}):
                self.manifest.write_text(json.dumps({"common": self.common}))
                with self.assertRaises(ValueError):
                    install_local_search.install(self.directory, self.manifest)
                self.download.assert_not_called()

    def test_image_rejects_unpinned_or_conflicting_native_dependencies(self) -> None:
        for names in (["onnxruntime", "onnxruntime-gpu"], ["onnxruntime-directml"], ["onnxruntime"], []):
            installed = [SimpleNamespace(name=name, version="1.29.0" if names == ["onnxruntime"] else "1.28.0") for name in names]
            installed.append(SimpleNamespace(name="tokenizers", version="0.22.2"))
            with self.subTest(names=names), patch.object(install_local_search, "distributions", return_value=installed), self.assertRaises(ValueError):
                install_local_search.verify_image_runtime(self.directory)

    def test_image_requires_its_selected_distribution_before_ort_import(self) -> None:
        tokenizer = SimpleNamespace(name="tokenizers", version="0.22.2")
        cpu = SimpleNamespace(name="onnxruntime", version="1.28.0")
        gpu = SimpleNamespace(name="onnxruntime_gpu", version="1.28.0")
        marker = self.directory.parent / "licenses/cuda.txt"
        with patch.object(install_local_search, "distributions", return_value=[tokenizer, cpu]):
            install_local_search.verify_image_runtime(self.directory)
            marker.parent.mkdir()
            marker.touch()
            with self.assertRaises(ValueError):
                install_local_search.verify_image_runtime(self.directory)
        with patch.object(install_local_search, "distributions", return_value=[gpu, tokenizer]):
            install_local_search.verify_image_runtime(self.directory)
            marker.unlink()
            with self.assertRaises(ValueError):
                install_local_search.verify_image_runtime(self.directory)

    def test_linked_install_directory_cannot_redirect_cache_writes(self) -> None:
        redirected = self.directory.parent / "elsewhere"
        redirected.mkdir()
        try:
            self.directory.symlink_to(redirected, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Symlinks unavailable: {error}")
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual(list(redirected.iterdir()), [])

    def test_tampered_cache_cannot_be_replaced_with_unverified_download(self) -> None:
        self.install()
        (self.directory / "model.onnx").write_bytes(b"bad cache")
        self.download.side_effect = [io.BytesIO(b"bad download")]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            install_local_search.install(self.directory, self.manifest)
        self.assertEqual((self.directory / "model.onnx").read_bytes(), b"bad cache")

    def test_offline_check_rejects_missing_or_tampered_assets(self) -> None:
        self.install()
        for filename in ("model.onnx", "tokenizer.json", "FlagEmbedding-LICENSE", "NOTICE.json"):
            path = self.directory / filename
            original = path.read_bytes()
            for content in (None, original + b" "):
                with self.subTest(filename=filename, missing=content is None):
                    path.unlink()
                    if content is not None:
                        path.write_bytes(content)
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        install_local_search.verify(self.directory, self.manifest)
                    path.write_bytes(original)

    def test_valid_digest_does_not_excuse_wrong_embedding_dimension(self) -> None:
        # Change the serialized Expand width from 384 to 385.
        self.install(MODEL.replace(b"\x80\x03", b"\x81\x03"))
        with self.assertRaisesRegex(ValueError, "embedding"):
            install_local_search.verify(self.directory, self.manifest)
