import pytest

from ragtime.desktop_mcp_store import McpStore


def test_encrypted_records_round_trip(tmp_path):
    store = McpStore(tmp_path)
    assert store.load() == {}
    records = {"server": {"name": "private-name", "token": "private-token"}}
    store.save(records)
    assert store.load() == records
    assert b"private-" not in store.path.read_bytes()


@pytest.mark.parametrize("content", [b"plaintext", b"enc::invalid"])
def test_invalid_store_fails_closed(tmp_path, content):
    store = McpStore(tmp_path)
    store.path.write_bytes(content)
    with pytest.raises(ValueError):
        store.load()


def test_store_rejects_symlink(tmp_path):
    store = McpStore(tmp_path)
    target = tmp_path / "target"
    target.write_text("keep")
    store.path.symlink_to(target)
    with pytest.raises(ValueError):
        store.save({"id": {}})
    assert target.read_text() == "keep"
