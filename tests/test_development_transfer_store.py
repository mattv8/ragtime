import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pytest

from ragtime.userspace import development_transfer_store
from ragtime.userspace.development_transfer_store import (
    MAX_BYTES,
    Binding,
    TransferError,
    TransferStore,
)


def binding(user="user"):
    return Binding("workspace", user, "write", "credential", "ref", "mcp", "/mcp")


def issue(store, data=b"hello", direction="upload"):
    return store.issue(binding(), direction, hashlib.sha256(data).hexdigest(), len(data))


def claim_in_process(args):
    root, resource, bearer = args
    try:
        TransferStore(root).claim(resource, bearer)
        return True
    except TransferError:
        return False


def test_claim_is_single_use_across_processes(tmp_path):
    resource, bearer = issue(TransferStore(tmp_path))
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim_in_process, [(tmp_path, resource, bearer)] * 2))
    assert sorted(results) == [False, True]


def test_claim_is_single_use_across_instances(tmp_path):
    stores = [TransferStore(tmp_path), TransferStore(tmp_path)]
    resource, bearer = issue(stores[0])

    def claim(store):
        try:
            store.claim(resource, bearer)
            return True
        except TransferError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(claim, stores)) == [False, True]


def test_upload_binding_and_one_time_take(tmp_path):
    store = TransferStore(tmp_path)
    resource, bearer = issue(store)
    assert store.lookup(resource, bearer).binding == binding()
    store.claim(resource, bearer)
    with pytest.raises(TransferError):
        store.store_upload(resource, b"wrong")
    store.store_upload(resource, b"hello")
    with pytest.raises(TransferError):
        store.read_staged(resource, binding("other"))
    assert store.read_staged(resource, binding()) == b"hello"
    assert store.take_staged(resource, binding()) == b"hello"
    with pytest.raises(TransferError):
        store.take_staged(resource, binding())


def test_expiry_and_quota(tmp_path):
    now = [1000.0]
    store = TransferStore(tmp_path, clock=lambda: now[0])
    tickets = [issue(store) for _ in range(3)]
    with pytest.raises(TransferError):
        issue(store)
    now[0] += 301
    with pytest.raises(TransferError):
        store.claim(*tickets[0])
    issue(store)


def test_rejects_invalid_declared_size_and_digest(tmp_path):
    store = TransferStore(tmp_path)
    with pytest.raises(TransferError):
        store.issue(binding(), "upload", "0" * 64, MAX_BYTES + 1)
    with pytest.raises(TransferError):
        store.issue(binding(), "upload", "not-a-digest", 0)


def test_export_is_bound_and_consumed(tmp_path):
    store = TransferStore(tmp_path)
    resource, bearer = issue(store, direction="download")
    store.store_export(resource, b"hello", binding())
    store.claim(resource, bearer)
    assert store.take_export(resource, binding()) == b"hello"
    with pytest.raises(TransferError):
        store.take_export(resource, binding())


def test_bearer_never_persisted(tmp_path):
    store = TransferStore(tmp_path)
    resource, bearer = issue(store)
    assert resource != bearer
    assert bearer.encode() not in b"".join(path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


def test_staged_expiry_and_orphan_cleanup(tmp_path):
    now = [1000.0]
    store = TransferStore(tmp_path, clock=lambda: now[0])
    resource, bearer = issue(store)
    store.claim(resource, bearer)
    store.store_upload(resource, b"hello")
    now[0] += 301
    assert store.read_staged(resource, binding()) == b"hello"
    orphan = tmp_path / "development-transfers" / ("a" * 32 + ".payload")
    orphan.write_bytes(b"orphan")
    now[0] += 599
    store.cleanup_expired()
    assert not orphan.exists()
    assert not (tmp_path / "development-transfers" / (resource + ".payload")).exists()
    with pytest.raises(TransferError):
        store.read_staged(resource, binding())


def test_expired_export_cleanup_preserves_unexpired_staged_bytes(tmp_path):
    now = [1000.0]
    store = TransferStore(tmp_path, clock=lambda: now[0])
    export_id, _ = issue(store, direction="download")
    store.store_export(export_id, b"hello", binding())
    staged_id, bearer = issue(store)
    store.claim(staged_id, bearer)
    store.store_upload(staged_id, b"hello")

    now[0] += 301
    store.cleanup_expired()

    assert not (tmp_path / "development-transfers" / f"{export_id}.payload").exists()
    assert store.take_staged(staged_id, binding()) == b"hello"


def test_issue_reclaims_expired_and_many_orphan_payloads(tmp_path):
    now = [1000.0]
    store = TransferStore(tmp_path, clock=lambda: now[0])
    resource, _ = issue(store, direction="download")
    store.store_export(resource, b"hello", binding())
    root = tmp_path / "development-transfers"
    for number in range(2200):
        (root / f"{number:032x}.payload").write_bytes(b"x")
    now[0] += 301

    issue(store)

    assert list(root.glob("*.payload")) == []


def test_issue_reclaims_expired_bytes_but_preserves_live_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(development_transfer_store, "MAX_RESERVED_BYTES", 10)
    now = [1000.0]
    store = TransferStore(tmp_path, clock=lambda: now[0])
    expired, _ = issue(store, direction="download")
    store.store_export(expired, b"hello", binding())
    live, bearer = issue(store)
    store.claim(live, bearer)
    store.store_upload(live, b"hello")
    with pytest.raises(TransferError, match="storage quota"):
        issue(store)
    now[0] += 301
    issue(store)
    root = tmp_path / "development-transfers"
    assert not (root / f"{expired}.payload").exists()
    assert store.read_staged(live, binding()) == b"hello"
    assert sum(path.stat().st_size for path in root.glob("*.payload")) <= 10


def test_revocation_is_terminal_and_no_match_does_not_write(tmp_path, monkeypatch):
    store = TransferStore(tmp_path)
    resource, bearer = issue(store)
    writer = store._write_state
    calls = []
    monkeypatch.setattr(store, "_write_state", lambda state: (calls.append(True), writer(state)))
    store.revoke_bearers(["A" * 43])
    assert calls == []
    store.revoke_bearers([bearer])
    assert len(calls) == 1
    state = json.loads((tmp_path / "development-transfers" / "state.json").read_text())
    assert state[resource]["state"] == "revoked"
    with pytest.raises(TransferError):
        store.store_upload(resource, b"hello")

    export, export_bearer = issue(store, direction="download")
    store.store_export(export, b"hello", binding())
    store.revoke_bearers([export_bearer])
    with pytest.raises(TransferError):
        store.take_export(export, binding())
