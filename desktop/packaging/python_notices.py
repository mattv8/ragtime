"""List the installed Python packages and the native parts reviewed for each exact wheel."""

from __future__ import annotations

import csv
import re
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .notices import Component, Row, check_target, component_row, crate_components, expand_files, is_native, load_data, present_components
else:
    from notices import Component, Row, check_target, component_row, crate_components, expand_files, is_native, load_data, present_components

_LICENCE_FILE = re.compile(r"(?i)(licen[cs]es?|copying|notice|copyright|authors)([._-].*)?")
_VENDORED_FOLDER = (".libs", ".dylibs")
_MAX_LICENCE_LENGTH = 100


def python_rows(payload: Path, target: str) -> list[Row]:
    """Return one row per installed distribution and one per native component embedded in its wheel."""
    return [component_row(payload, component) for component in python_components(payload, target)]


def python_components(payload: Path, target: str) -> list[Component]:
    check_target(target)
    site = "python/Lib/site-packages" if target == "windows-x64" else "python/lib/python3.12/site-packages"
    reviews = load_data()["python"]
    components: list[Component] = []
    installed = set()
    for info in sorted((payload / site).glob("*.dist-info")):
        metadata = BytesParser().parsebytes((info / "METADATA").read_bytes(), headersonly=True)
        name = re.sub(r"[-_.]+", "-", metadata["Name"]).lower()
        if name in installed:
            raise ValueError(f"{name} is installed twice")
        installed.add(name)
        key = f"{name}@{metadata['Version']}"
        review = reviews.get(key, {})
        natives = _recorded_natives(payload, info)
        if natives and target not in review.get("reviewed", []):
            raise ValueError(f"{key} has native files, but its embedded parts have not been reviewed for {target}")
        components.append(_distribution(payload, info, metadata, review, natives))
        if "includes" in review:
            shared = reviews[review["includes"]]
            if target not in shared["reviewed"]:
                raise ValueError(f"unreviewed base components for {key} on {target}")
            components += present_components(payload, _embedded_components(name, _for_site(shared, site), target))
        components += present_components(payload, _embedded_components(name, _for_site(review, site), target))
    if not components:
        raise ValueError("no installed Python packages")
    return components


def _distribution(payload: Path, info: Path, metadata: Message, review: dict, natives: set[str]) -> Component:
    name, version = metadata["Name"], metadata["Version"]
    licence = review.get("licence") or _declared_licence(metadata)
    if licence is None:
        raise ValueError(f"{name}@{version} does not declare one clear licence")
    site = info.parent.relative_to(payload).as_posix()
    texts = [path.relative_to(payload).as_posix() for path in _installed_texts(info)] + _for_site(review.get("texts", []), site)
    if not texts:
        raise ValueError(f"no licence text for {name}@{version}")
    # A vendored library must match an embedded component, so a new one cannot pass as part of the package.
    own = {path for path in natives if not Path(path).parent.name.endswith(_VENDORED_FOLDER)}
    return Component(name, version, licence, texts, own)


def _declared_licence(metadata: Message) -> str | None:
    for header in ("License-Expression", "License"):
        value = (metadata.get(header) or "").strip()
        if value and value.upper() != "UNKNOWN" and "\n" not in value and len(value) <= _MAX_LICENCE_LENGTH:
            return value
    classifiers = [value.rsplit("::", 1)[-1].strip() for value in metadata.get_all("Classifier", []) if value.startswith("License ::")]
    return classifiers[0] if len(classifiers) == 1 else None


def _installed_texts(info: Path) -> list[Path]:
    return [
        path
        for path in sorted(info.rglob("*"))
        if path.is_file() and (_LICENCE_FILE.fullmatch(path.name) or "licenses" in path.relative_to(info).parts[:-1]) and path.read_bytes().strip()
    ]


def _recorded_natives(payload: Path, info: Path) -> set[str]:
    record = info / "RECORD"
    if not record.is_file():
        raise ValueError(f"{info.name} has no RECORD")
    natives = set()
    with record.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            path = (info.parent / row[0]).resolve()
            if path.is_relative_to(payload.resolve()) and path.is_file() and is_native(path):
                natives.add(path.relative_to(payload.resolve()).as_posix())
    return natives


def _embedded_components(distribution: str, review: dict, target: str) -> list[Component]:
    components = []
    for name, version, licence, texts, *folders in _for_target(review.get("embedded", {}), target):
        components.append(Component(f"{name} in {distribution}", version, licence, texts, expand_files(folders[0]) if folders else set()))
    return components + crate_components(_for_target(review.get("crates", {}), target), set())


def _for_target(groups: dict[str, list], target: str) -> list:
    return groups.get("all", []) + groups.get(target, [])


def _for_site(value, site: str):
    """Replace the {site} placeholder in reviewed paths with the site-packages folder of the target."""
    if isinstance(value, str):
        return value.replace("{site}", site)
    if isinstance(value, list):
        return [_for_site(item, site) for item in value]
    if isinstance(value, dict):
        return {_for_site(key, site): _for_site(item, site) for key, item in value.items()}
    return value
