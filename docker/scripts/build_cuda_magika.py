"""Build the Linux CUDA image's Magika wheel without changing its code or model.

Chonkie requires Magika 0.6.x, whose metadata requires the CPU distribution by
name. The GPU wheel also provides its Python module and CPU execution provider.
"""

import csv
import hashlib
import io
import zipfile
from base64 import urlsafe_b64encode
from pathlib import Path

from desktop.packaging import inputs

SOURCE_URL = "https://files.pythonhosted.org/packages/a2/e4/35c323beb3280482c94299d61626116856ac2d4ec16ecef50afc4fdd4291/magika-0.6.3-py3-none-any.whl"
SOURCE_SHA256 = "eda443d08006ee495e02083b32e51b98cb3696ab595a7d13900d8e2ef506ec9d"
METADATA_SHA256 = "ac739e5e64e6e40ab43b6316f28cffbc483b10a51b5563976c2a07dc4d017ba3"
VERSION = "0.6.3+ragtime.cuda"
ORIGINAL_INFO = "magika-0.6.3.dist-info"
INFO = f"magika-{VERSION}.dist-info"


def _metadata(original: bytes) -> bytes:
    if hashlib.sha256(original).hexdigest() != METADATA_SHA256:
        raise ValueError("Unexpected Magika wheel metadata")
    requirement = b"Requires-Dist: onnxruntime>=1.17.0; python_version > '3.9'\n"
    if original.count(requirement) != 1 or original.count(b"\nVersion: 0.6.3\n") != 1:
        raise ValueError("Expected exactly one Linux ONNX Runtime requirement and Magika version")
    updated = original.replace(requirement, b"Requires-Dist: onnxruntime-gpu==1.28.0; python_version > '3.9'\n")
    return updated.replace(b"\nVersion: 0.6.3\n", f"\nVersion: {VERSION}\n".encode())


def rebuild(source: Path, destination: Path) -> Path:
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected Magika wheel SHA-256")
    with zipfile.ZipFile(io.BytesIO(original)) as wheel:
        metadata = _metadata(wheel.read(f"{ORIGINAL_INFO}/METADATA"))
        files = {name.replace(ORIGINAL_INFO, INFO): wheel.read(name) for name in wheel.namelist() if name != f"{ORIGINAL_INFO}/RECORD"}
    files[f"{INFO}/METADATA"] = metadata
    files[f"{INFO}/NOTICE"] = (
        f"Magika {VERSION} (Apache-2.0), rebuilt by Ragtime from {SOURCE_URL}\nSHA-256: {SOURCE_SHA256}\n"
        "Changed the distribution version and Linux Python 3.12 ONNX requirement to onnxruntime-gpu. Code and model are unmodified.\n"
    ).encode()
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"magika-{VERSION}-py3-none-any.whl"
    record = io.StringIO(newline="")
    rows = csv.writer(record)
    with zipfile.ZipFile(output, "x") as rebuilt:
        for name, data in sorted(files.items()):
            # ZipInfo fixes the timestamp; store verbatim so zlib versions cannot affect the output pin.
            rebuilt.writestr(zipfile.ZipInfo(name), data)
            digest = urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.writerow([name, f"sha256={digest}", len(data)])
        rows.writerow([f"{INFO}/RECORD", "", ""])
        rebuilt.writestr(zipfile.ZipInfo(f"{INFO}/RECORD"), record.getvalue())
    return output


if __name__ == "__main__":
    upstream = inputs._acquire({"url": SOURCE_URL, "sha256": SOURCE_SHA256}, Path.cwd())
    rebuild(upstream, Path("/wheelhouse"))
