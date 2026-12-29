"""Collect the original licence texts of the frontend and Rust packages each target ships."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

_PACKAGING = Path(__file__).resolve().parent
MAPPING = _PACKAGING / "graph_licenses.json"
TEXT_DIR = _PACKAGING / "license_texts"
_TRIPLES = {
    "linux-x64": "x86_64-unknown-linux-gnu",
    "windows-x64": "x86_64-pc-windows-msvc",
    "macos-arm64": "aarch64-apple-darwin",
}
_RUST_TEXTS = (
    "172020dbfd5b53a226dfde77616190a48dcff519b0bc0e6deb91a8450782c4af",
    "62c7a1e35f56406896d7aa7ca52d0cc0d272ac022b5d2796e7d6905db8a3636a",
    "b71bd43a069ca0641a9ecfe585ca7b3c53b5cc1608f8b68321168698e28b5ea1",
)
_LICENCE_FILE = re.compile(r"(?i)(licen[cs]e|copying|notice|copyright)([._-].*)?")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CARGO_NOTES = re.compile(r"\((\*|proc-macro|build)\)")


def graph_notices(payload: Path, target: str, root: Path) -> list[tuple[str, str, str, list[str]]]:
    """Return (name, version, licence, payload paths) for each frontend and runtime Rust package of the target."""
    triple = _TRIPLES.get(target)
    if triple is None:
        raise ValueError(f"unknown target: {target}")
    rows = [_standard_library_row(payload, root)] + _frontend_rows(payload, root) + _runtime_rows(payload, triple, root)
    unique = {(name, version): (name, version, licence, paths) for name, version, licence, paths in rows}
    return [unique[key] for key in sorted(unique)]


def _frontend_rows(payload: Path, root: Path) -> list[tuple[str, str, str, list[str]]]:
    frontend = root / "ragtime/frontend"
    lock = json.loads((frontend / "package-lock.json").read_bytes())
    rows = []
    for key, entry in lock["packages"].items():
        if not key.startswith("node_modules/") or entry.get("dev") or entry.get("devOptional") or entry.get("link"):
            continue
        name = key.rsplit("node_modules/", 1)[1]
        directory = frontend / key
        if not (directory / "package.json").is_file():
            if entry.get("optional"):
                continue
            raise ValueError(f"{name}@{entry['version']} is not installed")
        manifest = json.loads((directory / "package.json").read_bytes())
        version = manifest["version"]
        if version != entry["version"]:
            raise ValueError(f"{name} is installed at {version}, but the lock pins {entry['version']}")
        licence = _npm_licence(manifest, name, version)
        rows.append((name, version, licence, _store_texts(payload, name, version, directory)))
    return rows


def _npm_licence(manifest: dict, name: str, version: str) -> str:
    licence = manifest.get("license")
    if isinstance(licence, dict):
        licence = licence.get("type")
    if not isinstance(licence, str) or not licence.strip():
        raise ValueError(f"{name}@{version} has no licence field")
    return licence.strip()


def _standard_library_row(payload: Path, root: Path) -> tuple[str, str, str, list[str]]:
    # Each runner brings its own compiler, and its standard library is linked into the application.
    output = subprocess.run(["rustc", "--version"], cwd=root, check=True, capture_output=True, text=True).stdout
    match = re.match(r"rustc (\d+\.\d+\.\d+\S*) ", output)
    if match is None:
        raise ValueError("unrecognised rustc version")
    texts = [_store(payload, _pinned_text(digest)) for digest in _RUST_TEXTS]
    return "Rust standard library in Ragtime Desktop", match.group(1), "MIT OR Apache-2.0", texts


def _runtime_rows(payload: Path, triple: str, root: Path) -> list[tuple[str, str, str, list[str]]]:
    result = subprocess.run(
        [
            "cargo",
            "tree",
            "--locked",
            "--prefix",
            "none",
            "--edges",
            "normal,no-proc-macro",
            "--target",
            triple,
            "--manifest-path",
            "desktop/src-tauri/Cargo.toml",
            "--format",
            "{p}|{l}",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        entry, _, licence = line.removesuffix(" (*)").partition("|")
        package = _cargo_package(entry)
        if package is None:
            continue
        name, version = package
        if not licence.strip():
            raise ValueError(f"{name}@{version} has no licence expression")
        rows.append((name, version, licence.strip(), _store_texts(payload, name, version, _crate_dir(name, version))))
    return rows


def _cargo_package(entry: str) -> tuple[str, str] | None:
    entry = entry.replace(" (*)", "").strip()
    match = re.fullmatch(r"(\S+) v(\S+)(.*)", entry)
    if match is None:
        raise ValueError("unrecognised cargo tree entry")
    name, version, source = match.group(1), match.group(2), _CARGO_NOTES.sub("", match.group(3)).strip()
    if not source:
        return name, version
    if "://" in source:
        raise ValueError(f"{name}@{version} comes from a git source, which has no packaged licence rule")
    return None


def _crate_dir(name: str, version: str) -> Path | None:
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    for index in sorted((cargo_home / "registry/src").glob("index.crates.io-*")):
        directory = index / f"{name}-{version}"
        if directory.is_dir():
            return directory
    return None


def _store_texts(payload: Path, name: str, version: str, directory: Path | None) -> list[str]:
    texts = []
    if directory is not None:
        for path in sorted(directory.iterdir()):
            if path.is_file() and _LICENCE_FILE.fullmatch(path.name):
                data = path.read_bytes()
                if data.strip():
                    texts.append(data)
    if not texts:
        texts = _pinned_texts(f"{name}@{version}")
    if not texts:
        raise ValueError(f"no licence text for {name}@{version}")
    paths = []
    for data in texts:
        path = _store(payload, data)
        if path not in paths:
            paths.append(path)
    return paths


def _store(payload: Path, data: bytes) -> str:
    relative = f"licenses/{hashlib.sha256(data).hexdigest()}.txt"
    destination = payload / relative
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    return relative


def _pinned_texts(key: str) -> list[bytes]:
    mapping = _load_mapping()
    return [_pinned_text(digest) for digest in mapping.get(key, [])]


def _pinned_text(digest: str) -> bytes:
    path = TEXT_DIR / f"{digest}.txt"
    if not path.is_file():
        raise ValueError(f"pinned licence text {digest} is missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"pinned licence text {digest} has changed")
    if not data.strip():
        raise ValueError(f"pinned licence text {digest} is empty")
    return data


def _load_mapping() -> dict[str, list[str]]:
    if not MAPPING.is_file():
        return {}
    mapping = json.loads(MAPPING.read_bytes())
    if not isinstance(mapping, dict):
        raise ValueError("invalid licence mapping")
    for key, digests in mapping.items():
        if not isinstance(digests, list) or not all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in digests):
            raise ValueError(f"invalid licence mapping for {key}")
    return mapping
