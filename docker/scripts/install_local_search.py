"""Install pinned BGE assets at image build time, then verify them without networking."""

import argparse
import hashlib
import json
import os
import re
from importlib import import_module
from importlib.metadata import distributions
from pathlib import Path

from desktop.packaging import inputs

MODEL_DIR = Path("/opt/ragtime/models")
FILES = {"model": "model.onnx", "tokenizer": "tokenizer.json", "model_license": "FlagEmbedding-LICENSE"}


def _sources(manifest: Path) -> dict[str, dict[str, str]]:
    common = json.loads(manifest.read_text(encoding="utf-8"))["common"]
    sources = {key: common[key] for key in FILES}
    revision = sources["model"]["version"]
    license_revision = sources["model_license"]["version"]
    if not all(re.fullmatch("[a-f0-9]{40}", pin) for pin in (revision, license_revision)) or sources["tokenizer"]["version"] != revision:
        raise ValueError("Expected immutable matching BGE revisions")
    repo = "https://huggingface.co/BAAI/bge-small-en-v1.5"
    license_url = f"https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/{license_revision}/LICENSE"
    urls = {"model": f"{repo}/resolve/{revision}/onnx/model.onnx", "tokenizer": f"{repo}/resolve/{revision}/tokenizer.json", "model_license": license_url}
    for name, source in sources.items():
        if source["url"] != urls[name] or source["license"] != license_url or source["notice"] != f"{repo}/blob/{revision}/README.md#license":
            raise ValueError(f"Incorrect source or notice for {name}")
    return sources


def _notice(sources: dict[str, dict[str, str]]) -> str:
    return json.dumps({"id": "bge-small-en-v1.5", "license": "MIT", "sources": sources}, indent=2) + "\n"


def install(directory: Path, manifest: Path = inputs.SOURCES) -> None:
    sources = _sources(manifest)
    if directory.is_symlink():
        raise ValueError("Linked model directory")
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o755)
    for key, filename in FILES.items():
        asset = inputs._acquire(sources[key] | {"filename": filename}, directory)
        asset.chmod(0o644)
    notice = directory / "NOTICE.json"
    notice.unlink(missing_ok=True)
    notice.write_text(_notice(sources), encoding="utf-8")
    notice.chmod(0o644)


def verify(directory: Path, manifest: Path = inputs.SOURCES) -> None:
    sources = _sources(manifest)
    if directory.is_symlink():
        raise ValueError("Linked model directory")
    for key, filename in FILES.items():
        path = directory / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or invalid asset: {filename}")
        with path.open("rb") as asset:
            if hashlib.file_digest(asset, "sha256").hexdigest() != sources[key]["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {filename}")
    notice = directory / "NOTICE.json"
    if notice.is_symlink() or notice.read_text(encoding="utf-8") != _notice(sources):
        raise ValueError("Incorrect BGE attribution")
    _verify_inference(directory)


def verify_image_runtime(directory: Path) -> None:
    """Reject a stale externally selected dependency image before loading native libraries."""
    cuda = (directory.parent / "licenses/cuda.txt").is_file()
    runtime = "onnxruntime-gpu" if cuda else "onnxruntime"
    installed = []
    for dist in distributions():
        name = re.sub(r"[-_.]+", "-", dist.name.lower())
        if name.startswith("onnxruntime") or name == "tokenizers":
            installed.append((name, dist.version))
    if sorted(installed) != [(runtime, "1.28.0"), ("tokenizers", "0.22.2")]:
        raise ValueError(f"Expected only {runtime} 1.28.0 and tokenizers 0.22.2 for local search")


def _verify_inference(directory: Path) -> None:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    ort = import_module("onnxruntime")
    ort.disable_telemetry_events()
    np = import_module("numpy")
    tokenizer = import_module("tokenizers").Tokenizer.from_file(str(directory / FILES["tokenizer"]))
    encoding = tokenizer.encode("offline search")
    session = ort.InferenceSession(str(directory / FILES["model"]), providers=["CPUExecutionProvider"])
    feeds = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask}
    if "token_type_ids" in {item.name for item in session.get_inputs()}:
        feeds["token_type_ids"] = encoding.type_ids
    outputs = session.run(None, {name: np.asarray([values], dtype=np.int64) for name, values in feeds.items()})
    if not encoding.ids or not outputs or outputs[0].shape != (1, len(encoding.ids), 384):
        raise ValueError("Unexpected embedding shape")
    if not np.isfinite(outputs[0]).all() or not np.any(outputs[0][0, 0]):
        raise ValueError("Invalid embedding values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "verify"))
    if parser.parse_args().action == "install":
        install(MODEL_DIR)
    else:
        verify_image_runtime(MODEL_DIR)
        verify(MODEL_DIR)
