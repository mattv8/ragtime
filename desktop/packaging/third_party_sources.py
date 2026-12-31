"""Archive the exact source of every copyleft component that a target ships."""

import hashlib
import io
import json
import re
import subprocess
import tarfile
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING or __package__:
    from .inputs import _acquire
else:
    from inputs import _acquire

PINS = Path(__file__).with_name("third_party_sources.json")
_ROOT = Path(__file__).resolve().parents[2]
_ARCHIVE = "third-party-sources.tar"
_TARGETS = {"linux-x64", "macos-arm64", "windows-x64"}
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+~-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PARALLEL_DOWNLOADS = 4
_TIME_LIMIT = 15 * 60

_INTRODUCTION = """\
Corresponding source for the copyleft components in Ragtime Desktop ({target})

Each folder under sources/ holds the original, unmodified files of one component:
upstream or distribution archives, distribution patches and build recipes.
Check a file with its SHA-256 below.

USE A CHANGED COMPONENT

You can build Ragtime with your own version of a component and install that build
in place of ours. Replacing a payload file in an installed copy does not work: the
application compares its payload with a list that is fixed when it is built.

You need
- a Git checkout of https://github.com/mattv8/ragtime at commit
  {commit}
- Python 3.12, uv 0.14.0, Node.js 22, Rust 1.99.1 and tauri-cli 2.13.1
{prerequisites}
Run these commands from the top folder of the checkout. OUTPUT is the full path of
a folder that does not exist yet, written with forward slashes.

1. Build your version of the component with the recipe in its folder. A .src.rpm
   holds its patches and .spec file. For Debian sources, run dpkg-source -x on the
   .dsc file, then dpkg-buildpackage -b.
2. Build the interface:
   npm --prefix ragtime/frontend ci
   npm --prefix ragtime/frontend run build
3. Prepare the payload. This downloads and checks our original files:
   python -c "{prepare}"
4. Replace the file in OUTPUT/payload with yours. Keep its name and folder, and
   copy the file instead of linking to it.
5. Build the installer from that same payload:
   python -c "{bundle}"
6. Install the file from OUTPUT/packages in place of our version. It is an
   unsigned build, so your system may warn about it.

Do not run build.py itself for a payload change. It prepares a new payload and your
file would be lost. If a step fails, start again at step 3 with a new folder.

WHERE EACH CHANGE GOES

- Python packages, PostgreSQL and their libraries, and engine/schema-engine with the
  Rust crates linked into it: step 4. For code linked into a library, rebuild and
  replace the whole library file.
- The model viewer, occt-import-js: between the two commands of step 2, copy your
  files over ragtime/frontend/node_modules/occt-import-js/dist.
- option-ext, a Rust crate linked into the application: before step 3, add this to
  desktop/src-tauri/Cargo.toml, then update the lock file:
  [patch.crates-io]
  option-ext = {{ path = "/full/path/to/option-ext" }}
  cargo update -p option-ext --manifest-path desktop/src-tauri/Cargo.toml
{cases}
CHECKS

Step 3 checks our original files: licence coverage, file origin and, on Windows, the
Microsoft files. These checks do not run again after your change. Step 5 makes a new
list of all payload files, with your file in it, and builds that list into the
application. {checks}

COMPONENTS
"""
_PREPARE_COMMAND = (
    "from pathlib import Path; from desktop.packaging import build; o = Path('OUTPUT').resolve(); o.mkdir(parents=True); build.prepare('{target}', o{runtime})"
)
_BUNDLE_COMMAND = "from pathlib import Path; from desktop.packaging import build; o = Path('OUTPUT').resolve(); build.bundle('{target}', o, o / 'payload')"
_PREREQUISITES = {
    "linux-x64": """\
- Debian 12 on x64 with the packages that .github/workflows/desktop-ci.yml installs
  in "Install native tools on Debian 12"
""",
    "macos-arm64": """\
- a Mac with Apple silicon, macOS 15 or later and the Xcode command line tools
""",
    "windows-x64": """\
- Windows on x64 with the Visual Studio 2022 C++ tools and the .NET 8 SDK. Use the
  x64 developer command prompt.
- the checkout, OUTPUT and CARGO_HOME in folders outside your user profile. Step 5
  refuses a program that contains the path of your profile.
""",
}
_LINUX_CASES = """\
- GTK, WebKit and the other libraries in usr/lib of the AppImage: step 5 copies them
  from your system. Build the changed Debian package outside your home folder and
  install it with dpkg -i after step 3. Step 3 requires the package versions listed
  in desktop/packaging/third_party_sources.json. To install your package earlier,
  keep that version or change it in that file.
- libfuse in the AppImage runtime: before step 5, save your runtime as
  OUTPUT/appimage-inputs/runtime-x86_64. In desktop/packaging/linux_appimage.py, set
  its SHA-256 in _TOOLS and its size in bytes in _RUNTIME_SIZE.
"""
_WINDOWS_CASES = """\
- python/python.exe and the programs in pg/bin: step 3 sets UTF-8 as their code page.
  After step 4, set it in your files too, or folders with some characters in their
  names stop working:
  python -c "from pathlib import Path; from desktop.packaging import windows_manifests; o = Path('OUTPUT').resolve(); windows_manifests.prepare(o / 'payload', o / 'work')"
"""
_CASES = {"linux-x64": _LINUX_CASES, "macos-arm64": "", "windows-x64": _WINDOWS_CASES}
_CHECKS = {
    "linux-x64": """\
It refuses library files with new names, libraries that need a
library not listed in third_party_sources.json, and files outside the payload that
contain the path of your home folder. Add new names to that file.""",
    "macos-arm64": "It also signs changed libraries for local use, without a developer\nidentity.",
    "windows-x64": "It does not sign anything.",
}


def rebuild_instructions(target: str, commit: str, runtime: str = "cpu") -> str:
    """Explain how to build and install Ragtime with a changed component."""
    return _INTRODUCTION.format(
        target=target,
        commit=commit,
        prerequisites=_PREREQUISITES[target],
        prepare=_PREPARE_COMMAND.format(target=target, runtime=", 'cuda'" if runtime == "cuda" else ""),
        bundle=_BUNDLE_COMMAND.format(target=target),
        cases=_CASES[target],
        checks=_CHECKS[target],
    )


@dataclass(frozen=True)
class SourceFile:
    name: str
    url: str
    sha256: str


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    licence: str
    note: str
    files: tuple[SourceFile, ...]

    @property
    def folder(self) -> str:
        return f"sources/{self.name}-{self.version}"


def load_pins() -> dict:
    return json.loads(PINS.read_text(encoding="utf-8"))


def source_components(target: str) -> list[Component]:
    """Return the validated components that need source for the target, in archive order."""
    if target not in _TARGETS:
        raise ValueError(f"Unsupported desktop target: {target}")
    pins = load_pins()
    components = [_component(entry) for entry in pins["components"] if target in _entry_targets(entry)]
    if target == "linux-x64":
        components.extend(_debian_components(pins["debian"]))
    if not components:
        raise ValueError(f"No source components for {target}")
    folders = [component.folder for component in components]
    if len(folders) != len(set(folders)):
        raise ValueError("Duplicate source component")
    return sorted(components, key=lambda component: component.folder)


def build_sources(target: str, output: Path) -> str:
    """Write the source archive for the target and return its SHA-256."""
    components = source_components(target)
    downloads = output / "source-inputs"
    downloads.mkdir(parents=True, exist_ok=True)
    archive = output / _ARCHIVE
    archive.unlink(missing_ok=True)
    _download({file.sha256: file for component in components for file in component.files}, downloads)
    partial = output / f"{_ARCHIVE}.partial"
    runtime = "cuda" if (output / "payload/cuda.txt").is_file() else "cpu"
    _write_archive(partial, _readme(target, components, runtime), components, downloads)
    partial.replace(archive)
    with archive.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _entry_targets(entry: dict) -> set[str]:
    targets = set(entry.get("targets", []))
    if not targets or not targets <= _TARGETS:
        raise ValueError(f"Invalid targets for source component {entry.get('name')}")
    return targets


def _component(entry: dict) -> Component:
    files = tuple(_source_file(file) for file in entry.get("files", []))
    return _checked(Component(entry.get("name", ""), entry.get("version", ""), entry.get("licence", ""), entry.get("note", ""), files))


def _debian_components(debian: dict) -> list[Component]:
    components = []
    for name, source in debian["sources"].items():
        if not source["copyleft"]:
            continue
        base = f"https://snapshot.debian.org/archive/{source['archive']}/{debian['snapshot']}/{source['directory']}"
        files = tuple(_source_file({"filename": filename, "url": f"{base}/{filename}", "sha256": digest}) for filename, digest in source["files"].items())
        version = source["version"].rpartition(":")[2]
        components.append(_checked(Component(name, version, source["licence"], source.get("note", ""), files)))
    return components


def _source_file(entry: dict) -> SourceFile:
    url = entry.get("url", "")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError(f"Expected a public HTTPS source URL: {url}")
    name = entry.get("filename", parsed.path.rpartition("/")[2])
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"Unsafe source file name: {name}")
    if not _SHA256.fullmatch(entry.get("sha256", "")):
        raise ValueError(f"Missing or invalid SHA-256 for {name}")
    return SourceFile(name, url, entry["sha256"])


def _checked(component: Component) -> Component:
    if not _SAFE_NAME.fullmatch(component.name) or not _SAFE_NAME.fullmatch(component.version):
        raise ValueError(f"Unsafe source component name: {component.name} {component.version}")
    if not component.licence.strip():
        raise ValueError(f"Missing licence for source component {component.name}")
    names = [file.name for file in component.files]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Missing or duplicate files for source component {component.name}")
    return component


def _download(files: dict[str, SourceFile], downloads: Path) -> None:
    executor = ThreadPoolExecutor(_PARALLEL_DOWNLOADS)
    try:
        pending = [executor.submit(_fetch, file, downloads) for file in files.values()]
        done, unfinished = wait(pending, timeout=_TIME_LIMIT, return_when=FIRST_EXCEPTION)
        for download in done:
            download.result()
        if unfinished:
            raise TimeoutError(f"Source downloads exceeded the {_TIME_LIMIT} second limit")
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _fetch(file: SourceFile, downloads: Path) -> None:
    # Named by hash: Debian file names may contain "~", which the shared downloader rejects.
    source = {"url": file.url, "sha256": file.sha256, "filename": file.sha256}
    _acquire(source, downloads)


def _readme(target: str, components: list[Component], runtime: str) -> bytes:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    sections = [rebuild_instructions(target, commit, runtime)]
    for component in components:
        lines = [f"{component.name} {component.version}", f"Licence: {component.licence}", f"Folder: {component.folder}"]
        if component.note:
            lines.append(component.note)
        for file in component.files:
            lines.extend([f"  {file.name}", f"    {file.url}", f"    SHA-256 {file.sha256}"])
        sections.append("\n".join(lines) + "\n")
    return "\n".join(sections).encode()


def _write_archive(path: Path, readme: bytes, components: list[Component], downloads: Path) -> None:
    with tarfile.open(path, "w", format=tarfile.GNU_FORMAT) as archive:
        entry = tarfile.TarInfo("README.txt")
        entry.size = len(readme)
        archive.addfile(entry, io.BytesIO(readme))
        for component in components:
            for file in sorted(component.files, key=lambda file: file.name):
                source = downloads / file.sha256
                entry = tarfile.TarInfo(f"{component.folder}/{file.name}")
                entry.size = source.stat().st_size
                with source.open("rb") as stream:
                    archive.addfile(entry, stream)
