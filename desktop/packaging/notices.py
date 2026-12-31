"""Write THIRD-PARTY-NOTICES and check that every shipped native file belongs to a listed component."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

Row = tuple[str, str, str, list[str]]

_PACKAGING = Path(__file__).resolve().parent
DATA = _PACKAGING / "native_licenses.json"
TEXT_DIR = _PACKAGING / "license_texts"
NOTICES = "THIRD-PARTY-NOTICES"
_HEADER = "Component\tVersion\tLicense\tLicense files"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TARGETS = {"linux-x64", "macos-arm64", "windows-x64"}
_NATIVE_SUFFIXES = {".so", ".dylib", ".dll", ".pyd", ".exe"}
_NATIVE_MAGIC = (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"MZ")


@dataclass(frozen=True)
class Component:
    """A shipped component. Texts are pinned SHA-256 digests or payload paths; files are payload paths."""

    name: str
    version: str
    licence: str
    texts: list[str]
    files: set[str] = field(default_factory=set)


def write_notices(payload: Path, rows: Iterable[Row], sources_sha256: str) -> None:
    """Write the inventory, or raise ValueError without writing if any row is incomplete or contradictory."""
    if _SHA256.fullmatch(sources_sha256) is None:
        raise ValueError("invalid SHA-256 for the source archive")
    unique: dict[tuple[str, str], Row] = {}
    for row in rows:
        _check_row(payload, row)
        key = row[0], row[1]
        if unique.setdefault(key, row) != row:
            raise ValueError(f"conflicting notices for {row[0]} {row[1]}")
    if not unique:
        raise ValueError("no components to list")
    lines = [f"Source: third-party-sources.tar (SHA-256: {sources_sha256})", _HEADER]
    for key in sorted(unique, key=lambda item: (item[0].casefold(), item)):
        name, version, licence, paths = unique[key]
        lines.append("\t".join((name, version, licence, ";".join(paths))))
    (payload / NOTICES).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def component_rows(payload: Path, target: str) -> list[Row]:
    """Return one row per component outside the Python packages whose files are in the payload."""
    return [component_row(payload, component) for component in _runtime_components(payload, target)]


def check_coverage(payload: Path, target: str) -> None:
    """Raise ValueError unless each native file, Python package and present component is in the written notices."""
    if __package__:
        from .python_notices import python_components
    else:
        from python_notices import python_components

    components = [*_runtime_components(payload, target), *python_components(payload, target)]
    listed = _listed_components(payload)
    problems = {f"{item.name} {item.version} is not listed" for item in components if (item.name, item.version) not in listed}
    owned = expand_files(load_data()["first_party"].get(target, {})).union(*(component.files for component in components))
    problems.update(f"{path} belongs to no listed component" for path in _native_files(payload) if path not in owned)
    if problems:
        raise ValueError("incomplete third-party notices: " + "; ".join(sorted(problems)))


def component_row(payload: Path, component: Component) -> Row:
    paths = [_store_pinned_text(payload, text) if is_pin(text) else text for text in component.texts]
    return component.name, component.version, component.licence, paths


def crate_components(names: list[str], files: set[str]) -> list[Component]:
    crates = load_data()["crates"]
    components = []
    for key in names:
        name, _, version = key.partition("@")
        licence, texts = crates[key]
        components.append(Component(f"{name} (Rust crate)", version, licence, texts, files))
    return components


def present_components(payload: Path, components: list[Component]) -> list[Component]:
    """Drop components whose files were all removed. A component without files is linked into another binary and stays."""
    return [component for component in components if not component.files or any((payload / path).is_file() for path in component.files)]


def expand_files(folders: dict[str, str]) -> set[str]:
    """Expand {folder: "name name"} into payload paths."""
    return {f"{folder}/{name}" for folder, names in folders.items() for name in names.split()}


def load_data() -> dict:
    return json.loads(DATA.read_bytes())


def check_target(target: str) -> None:
    if target not in _TARGETS:
        raise ValueError(f"unknown target: {target}")


def is_pin(text: str) -> bool:
    return _SHA256.fullmatch(text) is not None


def is_native(path: Path) -> bool:
    if path.suffix.lower() in _NATIVE_SUFFIXES:
        return True
    with path.open("rb") as stream:
        return stream.read(4).startswith(_NATIVE_MAGIC)


def _runtime_components(payload: Path, target: str) -> list[Component]:
    check_target(target)
    runtime = load_data()["runtime"][target]
    components = [Component(name, version, licence, texts, expand_files(folders)) for name, version, licence, texts, folders in runtime["components"]]
    crates = runtime["crates"]
    components += crate_components(crates["names"], expand_files(crates["files"]))
    return present_components(payload, components)


def _store_pinned_text(payload: Path, digest: str) -> str:
    source = TEXT_DIR / f"{digest}.txt"
    if not source.is_file():
        raise ValueError(f"pinned licence text {digest} is missing")
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"pinned licence text {digest} has changed")
    relative = f"licenses/{digest}.txt"
    destination = payload / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return relative


def _check_row(payload: Path, row: Row) -> None:
    name, version, licence, paths = row
    for value in (name, version, licence):
        if not value.strip() or "\t" in value or len(value.splitlines()) != 1:
            raise ValueError(f"invalid notice field for {name!r}")
    if not paths:
        raise ValueError(f"no licence text for {name} {version}")
    for path in paths:
        _check_text_path(payload, path)


def _check_text_path(payload: Path, path: str) -> None:
    unsafe = not path or path.startswith("/") or ".." in path.split("/") or any(character in path for character in "\\:;\t") or len(path.splitlines()) != 1
    if unsafe or path == NOTICES:
        raise ValueError(f"invalid licence text path: {path!r}")
    file = payload / path
    if file.resolve() != payload.resolve() / path or not file.is_file() or not file.read_bytes().strip():
        raise ValueError(f"missing, linked or empty licence text: {path}")


def _listed_components(payload: Path) -> set[tuple[str, str]]:
    listed = set()
    for line in (payload / NOTICES).read_text(encoding="utf-8").splitlines()[2:]:
        name, version, _, _ = line.split("\t")
        listed.add((name, version))
    return listed


def _native_files(payload: Path) -> Iterator[str]:
    for path in payload.rglob("*"):
        if path.is_file() and is_native(path):
            yield path.relative_to(payload).as_posix()
