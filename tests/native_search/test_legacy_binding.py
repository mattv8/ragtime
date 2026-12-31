"""Exercise observed identities without making any embedding or network request."""

import json
import unittest
from types import SimpleNamespace

from ragtime.search.retrieval.legacy import legacy_embedding_identity, legacy_identity


class LegacyBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = {"embedding_provider": "ollama", "embedding_model": "nomic-embed-text"}
        self.client = SimpleNamespace(provider="ollama", model="nomic-embed-text", endpoint="https://fixture.invalid")

    def test_old_placeholder_does_not_override_observed_identity(self) -> None:
        observed = legacy_embedding_identity(self.settings, self.client, 768)
        self.assertIsNotNone(observed)
        self.assertNotIn("fixture.invalid", json.dumps(observed))
        snapshot = {"embedding_model": "text-embedding-3-small", "embedding_identity": observed}
        proof = legacy_identity(self.settings, snapshot=snapshot, dimension=768)
        assert proof is not None
        self.assertTrue(proof.matches(self.client))
        self.client.endpoint = "https://other.invalid"
        self.assertFalse(proof.matches(self.client))
        self.assertIsNone(legacy_identity(self.settings, snapshot=snapshot, dimension=384))
        self.assertIsNone(legacy_identity({**self.settings, "embedding_model": "other"}, snapshot=snapshot, dimension=768))

    def test_text_builtin_or_unguarded_clients_do_not_attest_to_a_legacy_artifact(self) -> None:
        for settings in ({**self.settings, "search_mode": "text"}, {**self.settings, "embedding_provider": "builtin"}):
            self.assertIsNone(legacy_embedding_identity(settings, self.client, 768))
        self.assertIsNone(legacy_embedding_identity(self.settings, object(), 768))
        self.assertIsNone(legacy_embedding_identity(self.settings, self.client, 0))
        self.client.model = "other"
        self.assertIsNone(legacy_embedding_identity(self.settings, self.client, 768))

    def test_incomplete_binding_and_stale_tracking_cannot_fall_back_to_width(self) -> None:
        for placeholder in ("text-embedding-3-small", "bge-small-en-v1.5"):
            snapshot = {"embedding_model": placeholder}
            self.assertIsNone(legacy_identity(self.settings, snapshot=snapshot, dimension=768))
            changed = {**self.settings, "embedding_config_hash": "ollama:other:default", "embedding_dimension": 768}
            self.assertIsNone(legacy_identity(changed, snapshot=snapshot, dimension=768))
            self.assertIsNone(legacy_identity(changed))
        matched = {**self.settings, "embedding_config_hash": "ollama:nomic-embed-text:default"}
        self.assertIsNone(legacy_identity(matched, snapshot={"embedding_identity": {}}, dimension=768))
        self.assertIsNotNone(legacy_identity(matched))
