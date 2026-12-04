"""Private, single-host transfer state; callers must perform live authorization."""

import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

MAX_BYTES = 25 * 1024 * 1024
MAX_RESERVED_BYTES = 256 * 1024 * 1024
MAX_RECORDS = 1024
GRANT_SECONDS = 300
STAGED_SECONDS = 900
_ID = re.compile(r"^[0-9a-f]{32}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class TransferError(Exception):
    """A transfer is invalid, unavailable, expired, or over quota."""


class TransferStorageError(TransferError):
    """Private storage state or payload integrity is invalid."""


@dataclass(frozen=True)
class Binding:
    workspace_id: str
    user_id: str
    scope: str
    auth_kind: str
    auth_ref: str
    surface: str
    route: str


@dataclass(frozen=True)
class Transfer:
    resource_id: str
    binding: Binding
    direction: str
    sha256: str
    bytes: int
    grant_expires: float
    expires: float


class TransferStore:
    """A shared-volume POSIX store. Never pass credentials in Binding fields."""

    def __init__(self, index_data_path: Path, *, clock: Callable[[], float] = time.time):
        self._base = Path(index_data_path)
        self._root = self._base / "development-transfers"
        self._clock = clock

    @contextmanager
    def _locked(self, *, write: bool = True, write_if_changed: bool = False) -> Iterator[dict]:
        # The configured base must be trusted and outside every workspace.
        self._base.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self._base.is_symlink() or not self._base.is_dir():
            raise TransferStorageError("invalid storage base")
        self._root.mkdir(mode=0o700, exist_ok=True)
        if self._root.is_symlink() or not self._root.is_dir():
            raise TransferStorageError("invalid storage directory")
        os.chmod(self._root, 0o700)
        fd = os.open(self._root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            state_path = self._root / "state.json"
            if state_path.exists():
                with state_path.open("r", encoding="utf-8") as source:
                    state = json.load(source)
                if not isinstance(state, dict) or len(state) > MAX_RECORDS:
                    raise TransferStorageError("invalid transfer state")
            else:
                state = {}
            now = self._clock()
            for resource, record in list(state.items()):
                if record["expires"] <= now or (record["state"] in ("issued", "claimed", "revoked") and record["grant_expires"] <= now):
                    del state[resource]
            original = deepcopy(state) if write_if_changed else None
            yield state
            if write and (not write_if_changed or state != original):
                self._write_state(state)
        finally:
            os.close(fd)

    def cleanup_expired(self) -> None:
        """Remove expired payloads and abandoned files without a redemption."""
        if not self._root.exists():
            return
        with self._locked() as state:
            self._sweep_orphans(state)

    def _sweep_orphans(self, state: dict) -> None:
        # The private directory may contain leftovers from a killed writer.
        with os.scandir(self._root) as entries:
            for entry in entries:
                if not entry.name.endswith(".payload"):
                    continue
                resource = entry.name[:-8]
                record = state.get(resource)
                retained = record and (record["state"] == "staged" or (record["direction"] == "download" and record.get("export_ready")))
                if _ID.fullmatch(resource) and not retained:
                    os.unlink(entry.path)

    def _write_state(self, state: dict) -> None:
        path = self._root / ".state.tmp"
        fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(state, output, separators=(",", ":"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(path, self._root / "state.json")
        directory_fd = os.open(self._root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _payload_path(self, resource: str) -> Path:
        if not isinstance(resource, str) or not _ID.fullmatch(resource):
            raise TransferError("invalid resource")
        return self._root / (resource + ".payload")

    def _delete_payload(self, resource: str) -> None:
        self._payload_path(resource).unlink(missing_ok=True)

    @staticmethod
    def _transfer(resource: str, record: dict) -> Transfer:
        return Transfer(
            resource, Binding(**record["binding"]), record["direction"], record["sha256"], record["bytes"], record["grant_expires"], record["expires"]
        )

    def issue(self, binding: Binding, direction: str, sha256: str, size: int) -> tuple[str, str]:
        if not isinstance(binding, Binding) or any(not isinstance(value, str) or not value or len(value) > 512 for value in asdict(binding).values()):
            raise TransferError("invalid binding")
        if direction not in ("upload", "download") or not isinstance(sha256, str) or not _DIGEST.fullmatch(sha256):
            raise TransferError("invalid transfer")
        if type(size) is not int or not 0 <= size <= MAX_BYTES:
            raise TransferError("invalid size")
        with self._locked() as state:
            self._sweep_orphans(state)
            owner = (binding.workspace_id, binding.user_id)
            if sum((r["binding"]["workspace_id"], r["binding"]["user_id"]) == owner for r in state.values()) >= 3:
                raise TransferError("transfer quota exceeded")
            if len(state) >= MAX_RECORDS or sum(r["bytes"] for r in state.values()) + size > MAX_RESERVED_BYTES:
                raise TransferError("storage quota exceeded")
            resource = secrets.token_hex(16)
            while resource in state:
                resource = secrets.token_hex(16)
            bearer = secrets.token_urlsafe(32)
            now = self._clock()
            state[resource] = {
                "binding": asdict(binding),
                "direction": direction,
                "sha256": sha256,
                "bytes": size,
                "bearer_hash": hashlib.sha256(bearer.encode()).hexdigest(),
                "grant_expires": now + GRANT_SECONDS,
                "expires": now + STAGED_SECONDS,
                "state": "issued",
            }
            return resource, bearer

    def _grant(self, state: dict, resource: str, bearer: str) -> dict:
        self._payload_path(resource)
        record = state.get(resource)
        if not isinstance(bearer, str) or len(bearer) > 256 or record is None:
            raise TransferError("invalid grant")
        digest = hashlib.sha256(bearer.encode("utf-8")).hexdigest()
        if record["state"] != "issued" or not hmac.compare_digest(digest, record["bearer_hash"]):
            raise TransferError("invalid grant")
        return record

    def lookup(self, resource: str, bearer: str) -> Transfer:
        with self._locked(write=False) as state:
            return self._transfer(resource, self._grant(state, resource, bearer))

    def revoke_bearers(self, bearers: list[str]) -> None:
        hashes = {hashlib.sha256(bearer.encode("ascii")).hexdigest() for bearer in bearers}
        if not hashes:
            return
        with self._locked(write_if_changed=True) as state:
            for record in state.values():
                if record["state"] == "issued" and record.get("bearer_hash") in hashes:
                    record["state"] = "revoked"
                    record.pop("bearer_hash")

    def claim(self, resource: str, bearer: str) -> Transfer:
        with self._locked() as state:
            record = self._grant(state, resource, bearer)
            if record["direction"] == "download" and not record.get("export_ready"):
                raise TransferError("export not ready")
            record["state"] = "claimed"
            record.pop("bearer_hash")
            return self._transfer(resource, record)

    @staticmethod
    def _bound(state: dict, resource: str, binding: Binding, direction: str, status: str) -> dict:
        record = state.get(resource)
        if record is None or record["binding"] != asdict(binding) or record["direction"] != direction or record["state"] != status:
            raise TransferError("transfer unavailable")
        return record

    def _write_payload(self, resource: str, record: dict, data: bytes) -> None:
        if not isinstance(data, bytes) or len(data) != record["bytes"] or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), record["sha256"]):
            raise TransferError("payload mismatch")
        path = self._payload_path(resource)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def store_upload(self, resource: str, data: bytes) -> None:
        with self._locked() as state:
            record = state.get(resource)
            if record is None or record["direction"] != "upload" or record["state"] != "claimed":
                raise TransferError("transfer unavailable")
            self._write_payload(resource, record, data)
            record["state"] = "staged"

    def store_export(self, resource: str, data: bytes, binding: Binding) -> None:
        with self._locked() as state:
            record = self._bound(state, resource, binding, "download", "issued")
            self._write_payload(resource, record, data)
            record["export_ready"] = True

    def _read_payload(self, resource: str, record: dict) -> bytes:
        fd = os.open(self._payload_path(resource), os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) != record["bytes"] or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), record["sha256"]):
            raise TransferStorageError("payload mismatch")
        return data

    def read_staged(self, resource: str, binding: Binding) -> bytes:
        with self._locked(write=False) as state:
            return self._read_payload(resource, self._bound(state, resource, binding, "upload", "staged"))

    def take_staged(self, resource: str, binding: Binding) -> bytes:
        return self._take(resource, binding, "upload", "staged")

    def take_export(self, resource: str, binding: Binding) -> bytes:
        return self._take(resource, binding, "download", "claimed")

    def _take(self, resource: str, binding: Binding, direction: str, status: str) -> bytes:
        with self._locked() as state:
            record = self._bound(state, resource, binding, direction, status)
            data = self._read_payload(resource, record)
            del state[resource]
            self._delete_payload(resource)
            return data
