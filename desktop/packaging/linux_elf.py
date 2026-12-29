"""Remove known build-directory search paths from a private, unsealed Linux payload."""

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

_TARGETS = {Path("pg/lib/vector.so"), Path("python/lib/libtcl9.0.so"), Path("python/lib/libtcl9tk9.0.so")}


def _tool(name: str) -> str:
    executable = shutil.which(name)
    if not executable:
        raise FileNotFoundError(f"Linux desktop packaging requires {name}")
    return executable


def _inside_payload(entry: str, file: Path, root: Path) -> bool:
    origin, _, rest = entry.partition("/")
    return origin in {"$ORIGIN", "${ORIGIN}"} and (file.parent / rest).resolve().is_relative_to(root)


def _search_paths(readelf: str, file: Path, root: Path) -> list[str]:
    result = subprocess.run(
        [readelf, "--wide", "--dynamic", file],
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout.strip()
    if result.stderr or not output.startswith(("Dynamic section at offset ", "There is no dynamic section in this file.")):
        raise ValueError(f"Cannot inspect ELF tags: {file.relative_to(root)}")
    paths: list[str] = []
    for line in output.splitlines():
        tag = re.search(r"\((RPATH|RUNPATH|NEEDED)\)", line)
        if not tag:
            continue
        value = re.search(r"\[([^\]]*)\]\s*$", line)
        if not value:
            raise ValueError(f"Malformed ELF tag: {file.relative_to(root)}")
        if tag[1] == "NEEDED":
            if "/" in value[1] and not _inside_payload(value[1], file, root):
                raise ValueError(f"Nonportable dependency: {file.relative_to(root)}")
        else:
            paths.extend(value[1].split(":"))
    return paths


def _raise_walk_error(error: OSError) -> None:
    raise error


def prepare_linux_payload(payload: Path) -> None:
    if payload.name != "payload" or payload.is_symlink() or (payload / "resources.json").exists():
        raise ValueError("Expected a private unsealed payload")
    root = payload.resolve(strict=True)
    readelf = _tool("readelf")
    patchelf = _tool("patchelf")
    missing = _TARGETS.copy()
    repairs = []
    for directory, _, files in root.walk(on_error=_raise_walk_error):
        for name in files:
            file = directory / name
            relative = file.relative_to(root)
            info = file.lstat()
            if not stat.S_ISREG(info.st_mode) or (relative in _TARGETS and info.st_nlink != 1):
                raise ValueError(f"Expected an unlinked staged file: {relative}")
            with file.open("rb") as stream:
                if stream.read(4) != b"\x7fELF":
                    continue
            missing.discard(relative)
            paths = _search_paths(readelf, file, root)
            if all(_inside_payload(entry, file, root) for entry in paths):
                continue
            # --remove-rpath clears the entire tag. Never discard a legitimate $ORIGIN entry.
            if relative not in _TARGETS or any(entry != "/tools/deps/lib" for entry in paths):
                raise ValueError(f"Unexpected Linux loader path: {relative}")
            repairs.append(file)
    if missing:
        raise ValueError(f"Missing expected Linux ELF files: {sorted(missing)}")
    for file in repairs:
        subprocess.run([patchelf, "--remove-rpath", file], check=True)
        if _search_paths(readelf, file, root):
            raise ValueError(f"Linux loader path still present: {file.relative_to(root)}")
