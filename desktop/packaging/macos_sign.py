"""Complete nested Mach-O signatures before the runtime inventory is pinned."""

import base64
import csv
import hashlib
import io
import subprocess
from pathlib import Path

_MACH_O = {bytes.fromhex(value) for value in ("feedface", "cefaedfe", "feedfacf", "cffaedfe", "cafebabe", "bebafeca", "cafebabf", "bfbafeca")}
_VERIFY = ["/usr/bin/codesign", "--verify", "--all-architectures", "--strict"]


def _update_records(site: Path, changed: set[Path]) -> None:
    for record in site.glob("*.dist-info/RECORD"):
        replaced = False
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        with record.open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream, strict=True):
                path = site / row[0]
                if path in changed:
                    digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
                    row = [row[0], f"sha256={digest}", str(path.stat().st_size)]
                    replaced = True
                writer.writerow(row)
        if replaced:
            record.write_bytes(output.getvalue().encode())


def sign_macos_runtime(payload: Path) -> None:
    """Preserve valid upstream signatures; repair unsigned slices on private copies only."""
    if payload.is_symlink() or (payload / "resources.json").exists():
        raise ValueError("Expected an unsealed Mac payload")
    native = []
    for path in payload.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected link in Mac runtime")
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            if stream.read(4) not in _MACH_O:
                continue
        if path.stat().st_nlink != 1:
            raise ValueError(f"Linked Mac runtime binary: {path.relative_to(payload)}")
        native.append(path)
    if not native:
        raise ValueError("No Mach-O files in Mac runtime")
    changed = set()
    for path in sorted(native, key=lambda file: len(file.parts), reverse=True):
        if subprocess.run([*_VERIFY, path], capture_output=True).returncode:
            subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", path], check=True)
            changed.add(path)
    for start in range(0, len(native), 64):
        subprocess.run([*_VERIFY, *native[start : start + 64]], check=True)
    _update_records(payload / "python/lib/python3.12/site-packages", changed)
