import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ragtime import desktop_provider_catalog as catalog


class Transaction:
    def __init__(self):
        self.payload = None

    async def query_raw(self, query, *args):
        assert "desktop_verified_models" in query
        assert not args
        return [] if self.payload is None else [{"catalog": json.loads(self.payload)}]

    async def execute_raw(self, query, *args):
        assert "desktop_verified_models" in query
        assert len(args) == 1
        self.payload = args[0]


@pytest.fixture
def launch():
    with patch.object(catalog, "desktop_launch", return_value=SimpleNamespace(encryption_key="synthetic-profile-key")):
        yield


@pytest.mark.anyio
async def test_round_trip_scoped_catalog_without_credential(launch):
    tx = Transaction()
    identity = catalog.connection_identity("openai_compatible", "https://EXAMPLE.com/v1/", "synthetic-credential")
    entries = {"openai_compatible": {"identity": identity, "models": {"openai_compatible::same": 4096}}}
    assert await catalog.load(tx) == {}
    await catalog.save(tx, entries)
    assert tx.payload is not None
    assert "synthetic-credential" not in tx.payload
    assert await catalog.load(tx) == entries


def test_identity_is_bound_to_provider_endpoint_credential_and_profile(launch):
    identity = catalog.connection_identity("openai_compatible", "https://EXAMPLE.com/v1/", "key")
    assert catalog.identity_matches(identity, "openai_compatible", "https://example.com/v1", "key")
    assert not catalog.identity_matches(identity, "openai_compatible", "https://example.com/other", "key")
    assert not catalog.identity_matches(identity, "openai_compatible", "https://example.com/v1", "other")
    assert not catalog.identity_matches(identity, "openai", "https://example.com/v1", "key")
    with patch.object(catalog, "desktop_launch", return_value=SimpleNamespace(encryption_key="rotated-profile-key")):
        assert not catalog.identity_matches(identity, "openai_compatible", "https://example.com/v1", "key")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "entries",
    [
        {"openai": {"identity": "x" * 64, "models": {"openai::m": 1}}},
        {"openai": {"identity": "a" * 64, "models": {"anthropic::m": 1}}},
        {"openai": {"identity": "a" * 64, "models": {"openai::m": True}}},
        {"openai": {"identity": "a" * 64, "models": {"openai::m": 0}}},
        {"openai": {"identity": "a" * 64, "models": {"openai::m": 1}, "credential": "secret"}},
    ],
)
async def test_rejects_malformed_catalog_without_writing(entries):
    tx = Transaction()
    with pytest.raises(ValueError):
        await catalog.save(tx, entries)
    assert tx.payload is None


@pytest.mark.anyio
async def test_invalid_or_unknown_version_fails_closed():
    tx = Transaction()
    tx.payload = json.dumps({"version": 2, "providers": {}})
    with pytest.raises(ValueError):
        await catalog.load(tx)
    tx.payload = json.dumps({"version": 1, "providers": {"openai": {"identity": "a" * 64, "models": {"anthropic::same": 4096}}}})
    with pytest.raises(ValueError):
        await catalog.load(tx)


@pytest.mark.anyio
async def test_same_model_name_retains_distinct_provider_contexts():
    tx = Transaction()
    entries = {
        "openai": {"identity": "a" * 64, "models": {"openai::same": 4096}},
        "anthropic": {"identity": "b" * 64, "models": {"anthropic::same": 8192}},
    }
    await catalog.save(tx, entries)
    assert await catalog.load(tx) == entries


@pytest.mark.anyio
async def test_oversized_catalog_is_rejected_without_writing():
    tx = Transaction()
    models = {f"openai::{i}": 1 for i in range(2049)}
    with pytest.raises(ValueError):
        await catalog.save(tx, {"openai": {"identity": "a" * 64, "models": models}})
    assert tx.payload is None


def test_identity_fails_closed_without_profile_or_with_unsafe_endpoint(launch):
    identity = catalog.connection_identity("openai_compatible", "https://example.com/v1", "key")
    assert not catalog.identity_matches(identity, "openai_compatible", "https://user:secret@example.com/v1", "key")
    with patch.object(catalog, "desktop_launch", return_value=None):
        assert not catalog.identity_matches(identity, "openai_compatible", "https://example.com/v1", "key")
