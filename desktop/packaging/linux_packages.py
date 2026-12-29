"""Hold the Linux build to one Debian snapshot and account for every file the AppImage takes from it."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .third_party_sources import load_pins
else:
    from third_party_sources import load_pins

_DOCS = Path("/usr/share/doc")
_KEYRING = "/usr/share/keyrings/debian-archive-keyring.gpg"
_SUITES = {"debian": "bookworm bookworm-updates", "debian-security": "bookworm-security"}
_PAYLOAD = Path("usr/lib/Ragtime/payload")
_LIBRARIES = Path("usr/lib")
_TYPELIBS = Path("usr/lib/girepository-1.0")
_SCHEMAS = Path("usr/share/glib-2.0/schemas")
_LOADERS_CACHE = Path("usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache")
_TIFF_LOADER = "libpixbufloader-tiff.so"
_MODULES_CACHE = Path("usr/lib/gio/modules/giomodule.cache")
_PROXY_MODULE = "libgiolibproxy.so"
_NEEDED = re.compile(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]")
# GPL terms that do not reach the shipped file: none at all, only on parts that are not shipped,
# replaced by the licence we chose, or lifted by an exception. Anything else is refused.
_REVIEWED_TERMS = {"separate", "choice", "exception"}
_GPL = re.compile(r"(?<!L)GPL|(?<!Lesser )(?<!Library )General Public License")


def apt_sources() -> str:
    """Return the only apt sources a Linux build may use, with signature checks on."""
    snapshot = load_pins()["debian"]["snapshot"]
    # A snapshot never renews its Release files, so only their expiry date is ignored.
    return "\n".join(
        f"Types: deb\nURIs: https://snapshot.debian.org/archive/{archive}/{snapshot}/\nSuites: {suites}\n"
        f"Components: main\nSigned-By: {_KEYRING}\nCheck-Valid-Until: no\n"
        for archive, suites in _SUITES.items()
    )


def apt_settings() -> str:
    # Without the error mode, apt-get update succeeds even when an archive cannot be reached.
    return 'APT::Update::Error-Mode "any";\nAcquire::Retries "4";\nAcquire::http::Timeout "60";\nAcquire::https::Timeout "60";\n'


def check_installed() -> None:
    """Fail unless every package that supplies AppImage files is installed at its pinned version."""
    pinned = {name: package["version"] for name, package in load_pins()["debian"]["packages"].items()}
    # dpkg-query exits with 1 when a package is unknown; the comparison below names it.
    result = subprocess.run(
        ["dpkg-query", "--show", "--showformat=${Package}\t${Version}\t${db:Status-Status}\n", *sorted(pinned)],
        check=False,
        capture_output=True,
        text=True,
    )
    installed: dict[str, list[str]] = {}
    for line in result.stdout.splitlines():
        name, version, status = line.split("\t")
        if status != "not-installed":
            installed.setdefault(name, []).append(version if status == "installed" else status)
    wrong = [f"{name}: expected {version}, found {installed.get(name, 'none')}" for name, version in pinned.items() if installed.get(name) != [version]]
    if wrong:
        raise ValueError("Debian packages differ from the pinned snapshot: " + "; ".join(sorted(wrong)))


def trim_appdir(appdir: Path) -> None:
    """Remove the reviewed modules and system libraries with whatever only they needed, or change nothing and fail."""
    root = _appdir_root(appdir)
    if (root / _PAYLOAD).exists():
        raise ValueError("Trim the AppDir before the payload is staged")
    trimmed = load_pins()["debian"]["trimmed"]
    expected = set(trimmed["files"])
    removed = _files_only_needed_by(root, trimmed["seeds"])
    if removed != expected:
        raise ValueError(f"Unexpected AppDir trim, missing: {sorted(expected - removed)}, unexpected: {sorted(removed - expected)}")
    caches = {root / _LOADERS_CACHE: _without_loader(root / _LOADERS_CACHE, _TIFF_LOADER)}
    if (root / _MODULES_CACHE).exists():
        caches[root / _MODULES_CACHE] = _without_module(root / _MODULES_CACHE, _PROXY_MODULE)
    for path in removed:
        (root / path).unlink()
    for package in trimmed["packages"]:
        shutil.rmtree(root / "usr/share/doc" / package, ignore_errors=True)
    for cache, text in caches.items():
        cache.write_text(text, encoding="utf-8")


def trim_appdir_data(appdir: Path) -> None:
    """Remove the GObject typelibs, which nothing in the AppDir can read, and the schemas of GPL packages."""
    root = _appdir_root(appdir)
    readers = [path.name for path in root.rglob("libgirepository-*")]
    if readers:
        raise ValueError(f"The AppDir can read typelibs: {readers}")
    shutil.rmtree(root / _TYPELIBS)
    for name in load_pins()["debian"]["trimmed"]["schemas"]:
        (root / _SCHEMAS / name).unlink(missing_ok=True)
    subprocess.run(["glib-compile-schemas", "--strict", root / _SCHEMAS], check=True)


def check_appdir(appdir: Path) -> None:
    """Fail if the finished AppDir holds a file without a pinned source or without accepted GPL terms."""
    root = _appdir_root(appdir)
    debian = load_pins()["debian"]
    owners = {path: name for name, package in debian["packages"].items() for path in package["files"]}
    problems = _unresolved_libraries(root, set(debian["system_libraries"]))
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            if not path.resolve().is_relative_to(root):
                problems.append(f"{relative.as_posix()} links outside the AppDir")
        elif not path.is_file():
            continue
        elif relative.is_relative_to(_PAYLOAD):
            problems.extend(_payload_problems(path, relative.relative_to(_PAYLOAD), debian["payload"]))
        elif _needs_source(path, relative) and relative.as_posix() not in debian["application"]:
            owner = owners.get(relative.as_posix())
            if owner is None:
                problems.append(f"{relative.as_posix()} has no pinned source")
            elif not _gpl_accepted(debian["sources"][debian["packages"][owner]["source"]].get("gpl")):
                problems.append(f"{relative.as_posix()} from {owner} has GPL terms that were not accepted")
    if problems:
        raise ValueError("AppDir files cannot be shipped: " + "; ".join(problems))


def _appdir_root(appdir: Path) -> Path:
    root = appdir.resolve()
    if not root.is_dir():
        raise ValueError(f"Missing AppDir: {appdir}")
    return root


def _unresolved_libraries(root: Path, system: set[str]) -> list[str]:
    available = {path.name for path in (root / _LIBRARIES).glob("*")} | system
    return [
        f"{path.relative_to(root).as_posix()} needs {name}, which is neither shipped nor expected on the system"
        for path in _shell_libraries(root)
        for name in sorted(_needed(path) - available)
    ]


def _shell_libraries(root: Path) -> list[Path]:
    """Return every ELF file outside the payload."""
    return [path for path in sorted(root.rglob("*")) if not path.is_symlink() and path.is_file() and not path.is_relative_to(root / _PAYLOAD) and _is_elf(path)]


def _files_only_needed_by(root: Path, seeds: list[str]) -> set[str]:
    """Return the seeds, the libraries that nothing else needs once they are gone, and the links to all of them."""
    links = {path.relative_to(root).as_posix(): path.resolve() for path in root.rglob("*") if path.is_symlink()}
    needed = {path: _needed(path) for path in _shell_libraries(root)}
    removed = {root / seed for seed in seeds}
    absent = sorted(path.relative_to(root).as_posix() for path in removed - needed.keys())
    if absent:
        raise ValueError(f"Missing in the AppDir: {absent}")
    while True:
        dropped = set().union(*(needed[path] for path in removed))
        kept = set().union(*(names for path, names in needed.items() if path not in removed))
        orphans = {
            path
            for path in needed.keys() - removed
            if path.parent == root / _LIBRARIES and (names := {path.name} | _names(path, links)) & dropped and not names & kept
        }
        if not orphans:
            return {path.relative_to(root).as_posix() for path in removed} | {link for link, target in links.items() if target in removed}
        removed |= orphans


def _names(path: Path, links: dict[str, Path]) -> set[str]:
    return {link.rpartition("/")[2] for link, target in links.items() if target == path}


def _needed(path: Path) -> set[str]:
    environment = {**os.environ, "LC_ALL": "C"}
    return set(_NEEDED.findall(subprocess.check_output(["readelf", "--wide", "--dynamic", path], env=environment, text=True)))


def _without_loader(cache: Path, loader: str) -> str:
    blocks = cache.read_text(encoding="utf-8").split("\n\n")
    kept = [block for block in blocks if f'"{loader}"' not in block.splitlines()]
    if len(blocks) - len(kept) != 1 or loader in "".join(kept):
        raise ValueError(f"Expected one {loader} entry in loaders.cache")
    return "\n\n".join(kept)


def _without_module(cache: Path, module: str) -> str:
    lines = cache.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(f"{module}:")]
    if len(lines) - len(kept) != 1:
        raise ValueError(f"Expected one {module} entry in giomodule.cache")
    return "".join(kept)


def _payload_problems(path: Path, relative: Path, parts: list[dict]) -> Iterable[str]:
    name = relative.as_posix()
    if path.name == "METADATA" and path.parent.suffix == ".dist-info":
        if _declares_gpl(path):
            yield f"{name} declares the GPL"
    elif _is_elf(path):
        owners = [part for part in parts if any(fnmatchcase(name, pattern) for pattern in part["files"])]
        if not owners:
            yield f"payload file {name} has no GPL review"
        yield from (f"payload file {name} from {part['part']} has GPL terms that were not accepted" for part in owners if not _gpl_accepted(part.get("gpl")))


def _declares_gpl(metadata: Path) -> bool:
    headers = metadata.read_text(encoding="utf-8", errors="replace").partition("\n\n")[0]
    return any(_GPL.search(line) for line in headers.splitlines() if line.startswith(("License:", "License-Expression:", "Classifier: License ::")))


def _gpl_accepted(review: dict | None) -> bool:
    if not review:
        return False
    if review.get("status") == "none":
        return True
    return review.get("status") in _REVIEWED_TERMS and all(review.get(field, "").strip() for field in ("terms", "basis"))


def _needs_source(path: Path, relative: Path) -> bool:
    return relative.parent in (_TYPELIBS, _SCHEMAS) or _is_elf(path)


def _is_elf(path: Path) -> bool:
    with path.open("rb") as stream:
        return stream.read(4) == b"\x7fELF"


def linux_notices(payload: Path) -> list[tuple[str, str, str, list[str]]]:
    """Copy the Debian copyright file of each AppImage package and return its notice row."""
    check_installed()
    debian = load_pins()["debian"]
    rows = []
    for name, package in sorted(debian["packages"].items()):
        copyright_file = _DOCS / name / "copyright"
        text = copyright_file.read_bytes() if copyright_file.is_file() else b""
        if not text.strip():
            raise ValueError(f"Missing Debian copyright file for {name}")
        relative = f"licenses/{hashlib.sha256(text).hexdigest()}.txt"
        destination = payload / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(text)
        rows.append((name, package["version"], debian["sources"][package["source"]]["licence"], [relative]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sources", "settings", "check"])
    action = parser.parse_args().action
    if action == "check":
        check_installed()
    else:
        print(apt_sources() if action == "sources" else apt_settings(), end="")


if __name__ == "__main__":
    main()
