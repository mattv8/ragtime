#!/usr/bin/env python3
"""Offline, byte-exact Ragtime workspace mirror."""

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


STATE = ".ragtime-mirror/manifest.json"
INTERNAL = {
    ".git",
    ".hg",
    ".svn",
    ".ragtime-mirror",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ssh",
    ".aws",
    ".gnupg",
    "build",
    "dist",
    ".next",
    ".cache",
    "target",
}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


RESERVED_DEVICE_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
FORBIDDEN_PATH_CHARACTERS = set(':*?"<>|') | {chr(code) for code in range(32)}


def path_check(path):
    """Accept only relative, NFC, POSIX-separated paths that are portable to Windows and POSIX.

    Rejects absolute or drive/UNC forms, backslashes, empty, dot or dot-dot segments,
    control and reserved characters, reserved device names, and trailing dot or space.
    """
    if not is_portable_path(path):
        raise ValueError("invalid path")
    return path


def is_portable_path(path: object) -> bool:
    return not (
        not isinstance(path, str)
        or not path
        or path.startswith("/")
        or "\\" in path
        or any(part in ("", ".", "..") for part in path.split("/"))
        or any(c in FORBIDDEN_PATH_CHARACTERS for c in path)
        or any(part.endswith((" ", ".")) or part.split(".")[0].casefold() in RESERVED_DEVICE_NAMES for part in path.split("/"))
        or unicodedata.normalize("NFC", path) != path
    )


def is_excluded(path):
    parts = path.casefold().split("/")
    name = parts[-1]
    return (
        any(p in INTERNAL for p in parts)
        or (
            parts[0] == ".ragtime"
            and len(parts) > 1
            and (parts[1] == "s3" or parts[1].startswith(".runtime-") or (parts[1] == "db" and len(parts) > 2 and parts[2] != "migrations"))
        )
        or name == ".env"
        or name.startswith(".env.")
        or name in {"credentials", "credentials.json", "secrets.json", ".netrc", "id_rsa", "id_ed25519", "id_ecdsa", ".npmrc", ".pypirc"}
        or Path(name).suffix in SECRET_SUFFIXES
    )


def blocked(path, state):
    return is_excluded(path) or any(path == prefix or path.startswith(prefix + "/") for prefix in state["excluded_prefixes"] + state["skipped_paths"])


def validate_paths(paths):
    aliases = {}
    files = set()
    for path in paths:
        path_check(path)
        parts = path.split("/")
        for i in range(1, len(parts) + 1):
            prefix = "/".join(parts[:i])
            key = unicodedata.normalize("NFC", prefix).casefold()
            if key in aliases and aliases[key] != prefix:
                raise ValueError("case-insensitive path collision")
            aliases[key] = prefix
        if path in files:
            raise ValueError("duplicate path")
        files.add(path)
    if any("/".join(path.split("/")[:i]) in files for path in files for i in range(1, len(path.split("/")))):
        raise ValueError("file/directory collision")


def load_json(path):
    return json.loads(Path(path).read_bytes().decode("utf-8"))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def no_symlinks(path):
    path = Path(path).absolute()
    for item in [path, *path.parents]:
        if item.is_symlink():
            raise ValueError("symlink is not allowed")


def read_state(root):
    no_symlinks(root / STATE)
    state = load_json(root / STATE)
    if not isinstance(state, dict) or not isinstance(state.get("workspace_id"), str):
        raise ValueError("invalid manifest")
    if state.get("needs_refresh"):
        raise ValueError("fresh export required")
    return state


def write_state(root, state):
    no_symlinks(root / STATE)
    directory = root / STATE
    fd, temporary = tempfile.mkstemp(dir=directory.parent, prefix=".manifest-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded(state))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def state_lock(root):
    no_symlinks(root / STATE)
    directory = (root / STATE).parent
    if os.name == "nt":
        lock_path = directory / "lock"
        no_symlinks(lock_path)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o600)
    else:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.name == "nt":
            if not os.fstat(fd).st_size:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def create_file(path, data):
    """Create a new file exclusively; remove only the partial file this call created."""
    no_symlinks(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def unpack(export_path, root):
    data = load_json(export_path)
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("workspace_id"), str)
        or not data["workspace_id"]
        or type(data.get("complete")) is not bool
        or not isinstance(data.get("files"), list)
        or not isinstance(data.get("excluded_prefixes"), list)
        or not isinstance(data.get("skipped"), list)
    ):
        raise ValueError("invalid export metadata")
    prefixes = [path_check(p) for p in data["excluded_prefixes"]]
    skipped = [path_check(item["path"]) for item in data["skipped"] if isinstance(item, dict)]
    if len(skipped) != len(data["skipped"]):
        raise ValueError("invalid skipped metadata")
    entries = {}
    for item in data["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            raise ValueError("invalid file metadata")
        path = path_check(item.get("path"))
        raw = item["content"].encode("utf-8")
        if not isinstance(item.get("sha256"), str) or digest(raw) != item["sha256"]:
            raise ValueError("digest mismatch")
        if path in entries:
            raise ValueError("duplicate path")
        entries[path] = raw
    validate_paths(entries)
    state = {
        "workspace_id": data["workspace_id"],
        "complete": data["complete"],
        "excluded_prefixes": prefixes,
        "skipped_paths": skipped,
        "files": {p: digest(raw) for p, raw in entries.items()},
    }
    if any(blocked(path, state) for path in entries):
        raise ValueError("export includes excluded path")
    no_symlinks(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("destination must be empty")
    root.mkdir(parents=True, exist_ok=True)
    for path, raw in entries.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        create_file(dest, raw)
    (root / STATE).parent.mkdir()
    write_state(root, state)


def local_files(root):
    files = {}
    paths = []
    directories = {}
    visited = set()

    def directory_identity(path):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("directory changed during scan")
        return info.st_dev, info.st_ino

    directories[root] = directory_identity(root)

    def scan_error(error):
        raise error

    for current, dirs, names in os.walk(root, followlinks=False, onerror=scan_error):
        current_path = Path(current)
        if current_path not in directories or directory_identity(current_path) != directories[current_path]:
            raise ValueError("directory changed during scan")
        visited.add(current_path)
        for name in dirs + names:
            item = current_path / name
            mode = item.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError("symlink is not allowed")
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError("non-regular file")
            relative = item.relative_to(root).as_posix()
            path_check(relative)
            paths.append(relative)
        dirs[:] = [name for name in dirs if not is_excluded((current_path / name).relative_to(root).as_posix())]
        for name in dirs:
            child = current_path / name
            directories[child] = directory_identity(child)
        for name in names:
            item = current_path / name
            if not item.is_file():
                raise ValueError("non-regular file")
            files[item.relative_to(root).as_posix()] = item
    if visited != set(directories) or any(directory_identity(path) != identity for path, identity in directories.items()):
        raise ValueError("directory skipped or changed during scan")
    # Directory names participate in case collision detection, but are not files.
    aliases = {}
    for path in paths:
        key = unicodedata.normalize("NFC", path).casefold()
        if key in aliases and aliases[key] != path:
            raise ValueError("case-insensitive path collision")
        aliases[key] = path
    return files


def diff(root, out, additions):
    state = read_state(root)
    if "pending" in state:
        raise ValueError("previous changeset is pending reconciliation")
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("changeset output must be outside the mirror")
    files = local_files(root)
    validate_paths(set(files) | set(state["files"]))
    validate_paths(additions)
    if additions and not state["complete"]:
        raise ValueError("cannot add files from an incomplete baseline")
    for path in additions:
        if path not in files or path in state["files"] or blocked(path, state):
            raise ValueError(f"invalid addition: {path}")
    candidates = []
    changes = []
    for path in sorted(set(files) | set(state["files"])):
        if blocked(path, state):
            continue
        old = state["files"].get(path)
        if path not in files:
            if state["complete"] and old:
                changes.append({"op": "delete", "path": path, "base_hash": old})
            continue
        if old is None and path not in additions:
            candidates.append(path)
            continue
        no_symlinks(files[path])
        raw = files[path].read_bytes()
        if digest(raw) == old:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"unsupported UTF-8 file: {path}") from None
        if b"\0" in raw:
            raise ValueError(f"unsupported binary file: {path}")
        changes.append({"op": "write", "path": path, "base_hash": old, "content": text})
    payload = encoded({"changes": changes})
    # Publish the output first: an existing or unwritable --out must not leave pending state behind.
    no_symlinks(out)
    create_file(out, payload)
    try:
        if changes:
            state["pending"] = [
                {"op": c["op"], "path": c["path"], "content_hash": digest(c["content"].encode("utf-8")) if c["op"] == "write" else None} for c in changes
            ]
            write_state(root, state)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    print(f"sha256={digest(payload)} bytes={len(payload)} changes={len(changes)}")
    for path in candidates:
        print(f"candidate: {path}")


def reconcile(root, result_path):
    state = read_state(root)
    try:
        reconcile_result(root, result_path, state)
    except (ValueError, OSError, KeyError, TypeError):
        if "pending" in state:
            state["needs_refresh"] = True
            write_state(root, state)
        raise


def reconcile_result(root, result_path, state):
    result = load_json(result_path)
    if isinstance(result, dict) and result.get("requires_manifest_refresh") is True:
        raise ValueError("result requires fresh export")
    pending = state.get("pending")
    if (
        not isinstance(result, dict)
        or result.get("workspace_id") != state["workspace_id"]
        or not isinstance(pending, list)
        or not isinstance(result.get("results"), list)
        or not isinstance(result.get("touched"), list)
    ):
        raise ValueError("invalid result or no pending changes")
    expected = {entry["path"]: entry for entry in pending}
    results = result["results"]
    touched = result["touched"]
    clean = len(results) == len(expected)
    seen_results, seen_touched = set(), set()
    for item in results:
        if not isinstance(item, dict) or item.get("path") not in expected:
            clean = False
            continue
        path = item["path"]
        entry = expected[path]
        if (
            path in seen_results
            or item.get("status") != "applied"
            or item.get("op") != entry["op"]
            or (entry["op"] == "write" and item.get("content_hash") != entry["content_hash"])
        ):
            clean = False
        seen_results.add(path)
    for item in touched:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            clean = False
            continue
        path = item["path"]
        if path in seen_touched or "content_hash" not in item:
            clean = False
        elif path in expected:
            if item["content_hash"] != expected[path]["content_hash"]:
                clean = False
        elif not blocked(path_check(path), state):
            validate_paths(set(state["files"]) | set(local_files(root)) | {path})
            no_symlinks(root / path)
            try:
                local_hash = digest((root / path).read_bytes())
            except FileNotFoundError:
                local_hash = None
            except OSError:
                clean = False
                local_hash = False
            if item["content_hash"] != local_hash or (path not in state["files"] and local_hash is None):
                clean = False
        else:
            clean = False
        seen_touched.add(path)
    if not set(expected).issubset(seen_touched):
        clean = False
    if not clean:
        state["needs_refresh"] = True
        write_state(root, state)
        raise ValueError("incomplete or unmatched result; fresh export required")
    for path, entry in expected.items():
        if entry["content_hash"] is None:
            state["files"].pop(path, None)
        else:
            state["files"][path] = entry["content_hash"]
    for item in touched:
        if item["path"] not in expected:
            if item["content_hash"] is None:
                state["files"].pop(item["path"], None)
            else:
                state["files"][item["path"]] = item["content_hash"]
    state.pop("pending", None)
    write_state(root, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    unpack_parser = commands.add_parser("unpack")
    unpack_parser.add_argument("export")
    unpack_parser.add_argument("--dir", required=True, type=Path)
    diff_parser = commands.add_parser("diff")
    diff_parser.add_argument("--dir", required=True, type=Path)
    diff_parser.add_argument("--out", required=True, type=Path)
    diff_parser.add_argument("--add", action="append", default=[])
    reconcile_parser = commands.add_parser("reconcile")
    reconcile_parser.add_argument("--dir", required=True, type=Path)
    reconcile_parser.add_argument("result")
    args = parser.parse_args()
    try:
        if args.command == "unpack":
            unpack(args.export, args.dir)
        elif args.command == "diff":
            with state_lock(args.dir):
                diff(args.dir, args.out, args.add)
        else:
            with state_lock(args.dir):
                reconcile(args.dir, args.result)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"ragtime-mirror: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
