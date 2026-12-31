"""Keep the build machine's directories out of everything the installers ship."""

import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

_ENV_COMMANDS = {"sh", "bash", "python", "python3", "perl"}
_PACKAGING = Path(__file__).resolve().parent
_INSTALLED_PAYLOAD = {
    "macos-arm64": "Ragtime.app/Contents/Resources/payload",
    "linux-x64": "usr/lib/Ragtime/payload",
    "windows-x64": "payload",
}
_WHEEL_SBOM = re.compile(r"[A-Za-z0-9_.]+-[A-Za-z0-9_.+]+\.dist-info/sboms/[A-Za-z0-9_.+-]+\.cyclonedx\.json")
_DELVEWHEEL = re.compile(r"[A-Za-z0-9_.]+-[A-Za-z0-9_.+]+\.dist-info/DELVEWHEEL")
SYSTEM_LIBRARIES = Path("/usr/lib/x86_64-linux-gnu")
_ROOT_KINDS = {"/build/home": "profile", "/build/source": "checkout", "/build/output": "output", "/build/cargo": "cargo", "/build/rustup": "rustup"}
_FILE_KINDS = {
    **dict.fromkeys((".h", ".hh", ".hpp", ".hxx", ".inl"), "header"),
    **dict.fromkeys((".c", ".cc", ".cpp", ".cxx", ".cs", ".rs"), "source"),
    ".pdb": "PDB",
    **dict.fromkeys((".a", ".lib", ".rlib"), "library"),
    **dict.fromkeys((".dll", ".dylib", ".exe", ".pyd", ".so"), "binary"),
    **dict.fromkeys((".json", ".toml", ".txt"), "text"),
}
_PATH_TAIL = re.compile(r"[^\x00-\x1f\"'<>|*?;:]*")
_LONGEST_PATH_TAIL = 4096


def _homes() -> list[str]:
    homes = {str(Path.home())}
    if sys.platform != "win32":
        import pwd

        # HOME may point to scratch space while sources still sit in the account's directory.
        homes.add(pwd.getpwuid(os.getuid()).pw_dir)
    return sorted(home for home in homes if home and Path(home).parent != Path(home))


def _neutral_roots(source: Path, output: Path) -> list[tuple[str, str]]:
    roots = {home: "/build/home" for home in _homes()}
    for name, directory in (("CARGO_HOME", "cargo"), ("RUSTUP_HOME", "rustup")):
        path = Path(os.environ.get(name) or Path.home() / f".{directory}")
        roots[str(path.resolve())] = f"/build/{directory}"
    roots |= {str(source): "/build/source", str(output): "/build/output"}
    # rustc and GCC apply the last matching map, so nested directories follow their parents.
    return sorted(roots.items(), key=lambda root: len(Path(root[0]).parts))


def root_kinds(source: Path, output: Path) -> dict[str, str]:
    """Map each build root for this host to its fixed diagnostic category."""
    return {path: _ROOT_KINDS[neutral] for path, neutral in _neutral_roots(source, output)}


def _rust_flags(source: Path) -> list[str]:
    if "CARGO_ENCODED_RUSTFLAGS" in os.environ:
        encoded = os.environ["CARGO_ENCODED_RUSTFLAGS"]
        return encoded.split("\x1f") if encoded else []
    if "RUSTFLAGS" in os.environ:
        return os.environ["RUSTFLAGS"].split()
    cargo = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    working = source / "desktop/src-tauri"
    configs = [cargo, *(p / ".cargo" for p in reversed((working, *working.parents)))]
    flags: list[str] = []
    for directory in dict.fromkeys(configs):
        config = directory / "config"
        if not config.is_file():
            config = directory / "config.toml"
        if not config.is_file():
            continue
        settings = tomllib.loads(config.read_text(encoding="utf-8"))
        if any("rustflags" in entry for entry in settings.get("target", {}).values()):
            raise ValueError("Set CARGO_ENCODED_RUSTFLAGS explicitly to preserve target-specific Cargo flags")
        configured = settings.get("build", {}).get("rustflags", [])
        if isinstance(configured, str):
            flags = configured.split()
        else:
            flags.extend(configured)
    if any(key.startswith("CARGO_TARGET_") and key.endswith("_RUSTFLAGS") for key in os.environ):
        raise ValueError("Set CARGO_ENCODED_RUSTFLAGS explicitly to preserve target-specific Cargo flags")
    return flags + os.environ.get("CARGO_BUILD_RUSTFLAGS", "").split()


def rust_environment(source: Path, output: Path) -> dict[str, str]:
    flags = _rust_flags(source)
    flags += [f"--remap-path-prefix={path}={neutral}" for path, neutral in _neutral_roots(source, output)]
    return {"CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}


def _clang_cl() -> str:
    found = shutil.which("clang-cl")
    if found:
        return found
    candidates = []
    vs = os.environ.get("VSINSTALLDIR")
    if vs:
        candidates.append(Path(vs) / "VC/Tools/Llvm/x64/bin/clang-cl.exe")
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        candidates.append(Path(program_files) / "LLVM/bin/clang-cl.exe")
    for candidate in candidates:
        if candidate.is_file() and not candidate.is_symlink():
            return str(candidate)
    raise FileNotFoundError("Windows C builds require clang-cl to remap host paths")


def windows_c_environment(source: Path, output: Path) -> dict[str, str]:
    """Compile Windows C crates with clang-cl so __FILE__ paths remap to neutral prefixes."""
    existing = os.environ.get("CFLAGS_x86_64_pc_windows_msvc", "")
    escaped = os.environ.get("CC_SHELL_ESCAPED_FLAGS", "").lower() not in {"", "0", "no", "false"}
    inherited = existing if escaped else shlex.join(existing.split())
    remap = shlex.join(f"/clang:-ffile-prefix-map={path}={neutral}" for path, neutral in _neutral_roots(source, output))
    return {
        "CC_x86_64_pc_windows_msvc": _clang_cl(),
        "CFLAGS_x86_64_pc_windows_msvc": " ".join(filter(None, (inherited, remap))),
        "CC_SHELL_ESCAPED_FLAGS": "1",
    }


def write_verification_roots(source: Path, output: Path) -> None:
    """Only the verifier receives this file, never the app or its manifest."""
    roots = [path for path, _ in _neutral_roots(source, output)]
    (output / "verification-roots.json").write_text(json.dumps(roots), encoding="utf-8")


def make_flags(source: Path, output: Path) -> str:
    """GCC and Clang flags for a make variable that a recipe expands through the shell."""
    flags = [f"-ffile-prefix-map={path}={neutral}" for path, neutral in _neutral_roots(source, output)]
    return " ".join(filter(None, (os.environ.get("COPT"), shlex.join(flags).replace("$", "$$"))))


def _home_pattern(roots: Iterable[str]) -> re.Pattern[bytes]:
    return _path_pattern(set(_homes()).union(roots))


def _path_pattern(paths: Collection[str]) -> re.Pattern[bytes]:
    alternatives: list[bytes] = []
    for home in paths:
        if home == "/root":
            # Exclude route templates, URLs and markup that use "root" as a component.
            alternatives.extend((rb"(?<![\w/}<])/root(?=[/\0\s'\"\\]|$)", rb"(?<!}\0)/\0r\0o\0o\0t\0(?=[/\0\s'\"\\]\0|$)"))
            continue
        spellings = {home}
        if PureWindowsPath(home).drive:
            spellings |= {home.replace("\\", "/"), home.replace("\\", "\\\\")}
        for text in spellings:
            alternatives.append(re.escape(text.encode()) + rb"(?![\w.-])")
            alternatives.append(re.escape(text.encode("utf-16-le")) + rb"(?![\w.-]\0)")
    windows = any(PureWindowsPath(home).drive for home in paths)
    return re.compile(b"|".join(alternatives) or rb"(?!)", re.IGNORECASE if windows else 0)


def _strings_with(pattern: re.Pattern[bytes], data: bytes) -> set[bytes]:
    found = set()
    for match in pattern.finditer(data):
        end = data.find(b"\0", match.end())
        found.add(data[data.rfind(b"\0", 0, match.start()) + 1 : end if end >= 0 else len(data)])
    return found


def _build_paths(pattern: re.Pattern[bytes], data: bytes) -> Iterator[tuple[int, str]]:
    for match in pattern.finditer(data):
        encoding, width = ("utf-16-le", 2) if b"\0" in match.group() else ("latin-1", 1)
        text = data[match.start() : match.end() + _LONGEST_PATH_TAIL].decode(encoding, "replace")
        tail = _PATH_TAIL.match(text, len(match.group()) // width)
        yield match.start(), text[: tail.end()] if tail else text


def _counts(kinds: Counter[str]) -> str:
    return ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items()))


def _describe_origins(files: Iterable[Path], root_kinds: Mapping[str, str], build: Path | None) -> dict[Path, str]:
    """Say where refused paths come from, in fixed categories and counts. The paths themselves must stay out of public logs."""
    pattern = _path_pattern(root_kinds)
    # A checkout or output directory often sits inside the profile, so the longest root decides.
    roots = [(_path_pattern([root]), root_kinds[root]) for root in sorted(root_kinds, key=len, reverse=True)]
    objects = [p for p in build.rglob("*") if p.suffix in {".o", ".obj"} and p.is_file() and not p.is_symlink()] if build else []
    compiled = {text for path in objects for _, text in _build_paths(pattern, path.read_bytes())}
    descriptions = {}
    for path in files:
        data = path.read_bytes()
        found = list(_build_paths(pattern, data))
        by_root = Counter(next((kind for root, kind in roots if root.match(data, start)), "other") for start, _ in found)
        by_file = Counter(_FILE_KINDS.get(os.path.splitext(text)[1].lower(), "other") for _, text in found)
        shared = f"{sum(text in compiled for _, text in found)} ({len(objects)} checked)" if objects else "not checked"
        descriptions[path] = f"matches: {len(found)}; root: {_counts(by_root)}; file: {_counts(by_file)}; also in a compiled object: {shared}"
    return descriptions


def _starts_unshipped_interpreter(data: bytes) -> bool:
    if data.startswith(b"MZ"):
        return bool(re.search(rb"#![^\r\n\0]{1,4096}pythonw?\.exe[^\r\n\0]*\r?\nPK\x03\x04", data, re.IGNORECASE))
    if not data.startswith(b"#!"):
        return False
    lines = data[:4096].decode("utf-8", "replace").splitlines()
    command = lines[0][2:].strip().split()
    if not command:
        return True
    if command[0] in ("/usr/bin/env", "usr/bin/env"):
        return len(command) != 2 or command[1] not in _ENV_COMMANDS
    if command[0] in ("/bin/sh", "/bin/bash"):
        first = next((line.strip() for line in lines[1:] if line.strip() and not line.lstrip().startswith("#")), "")
        return first.startswith(("'''exec'", "exec "))
    return not re.fullmatch(r"/usr/bin/python(?:3(?:\.\d+)?)?", command[0])


def _signed_wheel_digest(name: str, original: bytes) -> str:
    # Reproduce the local signature on a throwaway copy of the *pinned* input. The
    # installed RECORD was rewritten after signing and cannot prove provenance.
    with tempfile.TemporaryDirectory() as directory:
        copy = Path(directory) / Path(name).name
        copy.write_bytes(original)
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", copy], check=True, capture_output=True)
        return hashlib.sha256(copy.read_bytes()).hexdigest()


def _upstream_digests(
    archives: Iterable[Path], lock: Path | None, collisions: dict[Path, str], wheel_site: Path | None
) -> tuple[set[str], set[tuple[str, str]]]:
    digests = set()
    exact_members: set[tuple[str, str]] = set()
    windows = lock is not None and lock.name == "windows-x64.txt"
    python_url = json.loads((_PACKAGING / "sources.json").read_bytes())["windows-x64"]["python"]["url"] if windows else ""
    mac_binaries = {p.name: digest for p, digest in collisions.items() if p.suffix in {".so", ".dylib"}} if sys.platform == "darwin" else {}
    wheel_hashes = set(re.findall(r"--hash=sha256:([a-f0-9]{64})", lock.read_text())) if lock else set()
    for archive in archives:
        if archive.suffix == ".whl":
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() not in wheel_hashes:
                    continue
                with zipfile.ZipFile(stream) as wheel:
                    for entry_name in wheel.namelist():
                        # SBOMs and delvewheel repair arguments can name the upstream runner. Bind their bytes to the exact
                        # installed member, never to the general digest set or installer-written RECORD.
                        if wheel_site is not None and (_WHEEL_SBOM.fullmatch(entry_name) or (windows and _DELVEWHEEL.fullmatch(entry_name))):
                            exact_members.add(((wheel_site / entry_name).as_posix(), hashlib.sha256(wheel.read(entry_name)).hexdigest()))
                        elif not entry_name.endswith("/") and ".dist-info/" not in entry_name:
                            original = wheel.read(entry_name)
                            digest = hashlib.sha256(original).hexdigest()
                            digests.add(digest)
                            installed = mac_binaries.get(Path(entry_name).name)
                            if installed and digest != installed and lock and lock.name == "macos-arm64.txt":
                                digests.add(_signed_wheel_digest(entry_name, original))
        elif archive.name.endswith(".tar.gz"):
            # _inputs verifies the archive hash. Only the selected CPython tar may supply Windows cgi.py.
            python_archive = windows and archive.name == python_url.rsplit("/", 1)[1]
            with tarfile.open(archive, "r:gz") as package:
                for entry in package:
                    member = package.extractfile(entry) if entry.isfile() else None
                    if member:
                        digest = hashlib.sha256(member.read()).hexdigest()
                        if python_archive and wheel_site is not None and entry.name == "python/Lib/cgi.py":
                            exact_members.add(((wheel_site.parent / "cgi.py").as_posix(), digest))
                        else:
                            digests.add(digest)
        else:
            opened = gzip.open(archive) if archive.suffix == ".gz" else archive.open("rb")
            with opened as content:
                digests.add(hashlib.sha256(content.read()).hexdigest())
    return digests, exact_members


def _inputs(output: Path, target: str) -> Iterable[Path]:
    sources = json.loads((_PACKAGING / "sources.json").read_bytes())
    for key in ("python", "postgres", "schema_engine"):
        source = sources[target][key]
        path = output / "inputs" / source["url"].rsplit("/", 1)[1]
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == source["sha256"]:
                    yield path
    yield from (output / "wheel-evidence").glob("*.whl")


def check_shipped(
    root: Path,
    files: Iterable[Path],
    archives: Iterable[Path] = (),
    *,
    roots: Iterable[str] = (),
    lock: Path | None = None,
    wheel_site: Path | None = None,
    dmg: bool = False,
    system_libraries: Path | None = None,
    root_kinds: Mapping[str, str] | None = None,
    build: Path | None = None,
) -> None:
    """Reject launchers for an unshipped interpreter and files naming the builder's home.

    Unmodified files from hash-pinned inputs may name the machine that built them upstream. A library that linuxdeploy
    copied from the system, and changed, may keep the paths that its original in system_libraries has.

    root_kinds and build, the directory with compiled objects, only add detail to a refusal.
    """
    roots = list(roots)
    pattern = _home_pattern(roots)
    problems: list[str] = []
    leaks: dict[Path, str] = {}
    scripts: set[Path] = set()
    windows_cgi = wheel_site.parent / "cgi.py" if lock is not None and lock.name == "windows-x64.txt" and wheel_site is not None else None
    for path in files:
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or path.is_junction():
            target = os.readlink(path)
            if dmg and name == "Applications" and target == "/Applications":
                continue
            try:
                inside = path.resolve(strict=True).is_relative_to(root.resolve())
            except (OSError, RuntimeError):
                inside = False
            if not inside or pattern.search(os.fsencode(target)):
                problems.append(f"{name}: invalid application link")
            continue
        if not path.is_file():
            continue
        data = path.read_bytes()
        if any(folder in f"/{name.casefold()}" for folder in ("/site-packages/bin/", "/site-packages/scripts/")):
            problems.append(f"{name}: unexpected generated console launcher")
        elif _starts_unshipped_interpreter(data):
            # Standard library modules such as cgi.py are imported, never started, but must be the pinned originals.
            if path == windows_cgi or (path.suffix == ".py" and "python/lib/python3.12/" in name and "/site-packages/" not in name):
                leaks[path] = hashlib.sha256(data).hexdigest()
                scripts.add(path)
            else:
                problems.append(f"{name}: starts an interpreter outside the payload")
        elif found := _strings_with(pattern, data):
            original = system_libraries / path.name if system_libraries and name == f"usr/lib/{path.name}" else None
            # Only plain text: a UTF-16 string is cut at its first zero byte and cannot be compared.
            plain = all(pattern.search(text) and b"\0" not in text for text in found)
            if plain and original and original.is_file() and found <= _strings_with(pattern, original.read_bytes()):
                continue
            leaks[path] = hashlib.sha256(data).hexdigest()
    refused: list[Path] = []
    if leaks:
        upstream, exact_members = _upstream_digests(archives, lock, leaks, wheel_site)
        for path, digest in leaks.items():
            metadata = ".dist-info/" in path.relative_to(root).as_posix()
            if (path.as_posix(), digest) in exact_members or (not metadata and path != windows_cgi and digest in upstream):
                print(f"Verified upstream path in {path.relative_to(root).as_posix()}")
            elif path in scripts:
                problems.append(f"{path.relative_to(root).as_posix()}: starts an interpreter outside the payload")
            else:
                refused.append(path)
    if refused:
        kinds = dict.fromkeys(roots, "other") | dict.fromkeys(_homes(), "profile") | dict(root_kinds or {})
        for path, origins in _describe_origins(refused, kinds, build).items():
            problems.append(f"{path.relative_to(root).as_posix()}: contains the build machine's home directory ({origins})")
    if problems:
        raise ValueError("Build output is not safe to ship:\n" + "\n".join(sorted(problems)))


def _wheel_site(payload: Path, target: str) -> Path:
    return payload / "python" / ("Lib/site-packages" if target == "windows-x64" else "lib/python3.12/site-packages")


@contextmanager
def wheel_lock(locks: Path, target: str, payload: Path) -> Iterator[Path]:
    """Use one lock for installation and independent evidence checks, including the standalone Windows verifier."""
    base = locks / f"{target}.txt"
    selected = payload / "cuda.txt"
    if selected.is_symlink():
        raise ValueError("Linked runtime selection")
    if not selected.exists():
        yield base
        return
    overlay = locks / "cuda" / base.name
    if target not in {"linux-x64", "windows-x64"} or selected.read_bytes() != overlay.read_bytes():
        raise ValueError("Unrecognized CUDA wheel selection")
    pin = overlay.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"onnxruntime-gpu==1\.28\.0 --hash=sha256:[0-9a-f]{64}", pin):
        raise ValueError("Incorrect CUDA wheel lock")
    lines = base.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    runtimes = [line for line in lines if line.strip().lower().startswith("onnxruntime")]
    if len(runtimes) != 1 or not runtimes[0].startswith("onnxruntime==1.28.0 "):
        raise ValueError("Expected one matching locked CPU runtime")
    lines[lines.index(runtimes[0])] = pin
    with tempfile.TemporaryDirectory(prefix="ragtime-lock-") as directory:
        lock = Path(directory) / base.name
        lock.write_text("\n".join(lines) + "\n", encoding="utf-8")
        yield lock


def check_payload(payload: Path, output: Path, target: str) -> None:
    """Keep independently hash-verified wheels for the installer verifier only on a build-root collision."""
    with wheel_lock(_PACKAGING / "locks", target, payload) as lock:
        _check_payload(payload, output, target, lock)


def _check_payload(payload: Path, output: Path, target: str, lock: Path) -> None:
    roots = [name for name, _ in _neutral_roots(_PACKAGING.parents[1], output)]
    site = _wheel_site(payload, target)
    pattern = _home_pattern(roots)
    # Installer-written RECORD rows cannot establish provenance. Only original, locked wheels can.
    if any(
        pattern.search(p.read_bytes())
        for p in site.rglob("*")
        if p.is_file() and not p.is_symlink() and p.relative_to(site).parts[0] not in {"ragtime", "bin", "Scripts"}
    ):
        evidence = output / "wheel-evidence"
        links = os.environ.get("UV_FIND_LINKS")
        if links and Path(links).is_dir():
            evidence.mkdir(exist_ok=True)
            for wheel in Path(links).glob("*.whl"):
                shutil.copyfile(wheel, evidence / wheel.name)
        elif not os.environ.get("UV_OFFLINE"):
            # The payload ships without pip, so the Python that runs this build fetches the wheels.
            pip = [sys.executable, "-I", "-B", "-m", "pip", "download", "--python-version", "3.12"]
            subprocess.run([*pip, "--no-deps", "--require-hashes", "--only-binary=:all:", "-r", lock, "-d", evidence], check=True)
    kinds = root_kinds(_PACKAGING.parents[1], output)
    check_shipped(payload, payload.rglob("*"), _inputs(output, target), roots=roots, lock=lock, wheel_site=site, root_kinds=kinds, build=output / "work")


def check_application(application: Path, output: Path, target: str) -> None:
    handoff = output / "verification-roots.json"
    roots = json.loads(handoff.read_bytes()) if handoff.is_file() else []
    if not isinstance(roots, list) or any(not isinstance(root, str) or not root for root in roots):
        raise ValueError("Invalid verification-roots.json")
    system = SYSTEM_LIBRARIES if target == "linux-x64" else None
    payload = application / _INSTALLED_PAYLOAD[target]
    with wheel_lock(_PACKAGING / "locks", target, payload) as lock:
        check_shipped(
            application,
            application.rglob("*"),
            _inputs(output, target),
            roots=roots,
            lock=lock,
            wheel_site=_wheel_site(payload, target),
            dmg=target == "macos-arm64",
            system_libraries=system,
        )
    if not roots:
        raise ValueError("Missing original build roots: verification-roots.json")
