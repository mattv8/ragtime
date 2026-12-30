import unittest
from types import SimpleNamespace

from ragtime.search.contracts import SearchGeneration, SearchPolicy, SearchScope
from ragtime.search.policy import compatible, policy_from_settings, resolve_policy


class IndexPolicyTests(unittest.TestCase):
    def test_fresh_default_is_builtin_and_does_not_inherit_external_dimensions(self) -> None:
        policy = resolve_policy({"embedding_model": "old", "embedding_dimensions": 1536}, backend="faiss", fingerprint="pack-a")
        self.assertEqual(policy, SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "faiss", "pack-a"))
        self.assertEqual(policy_from_settings({}).config_hash, "")

    def test_text_bypasses_even_inspection_of_provider_settings(self) -> None:
        class TextOnly:
            search_mode = "text"

            @property
            def embedding_provider(self) -> str:
                raise AssertionError("Embeddings are disabled")

        self.assertEqual(policy_from_settings(TextOnly()), SearchPolicy("text", "", "", 0, "pgvector"))
        self.assertFalse(compatible(policy_from_settings({}, fingerprint="pack"), TextOnly(), fingerprint="pack"))

    def test_legacy_and_active_generations_are_not_implicitly_adopted(self) -> None:
        self.assertIsNone(resolve_policy({}, existing=True, search_mode="text"))
        adopted = resolve_policy({}, existing=True, search_mode="text", rebuild=True)
        self.assertEqual(adopted, SearchPolicy("text", "", "", 0, "pgvector"))
        prior = SearchPolicy("hybrid", "ollama", "example", 8, "faiss", "ollama:example:default")
        active = SearchGeneration(SearchScope("filesystem", "folder-1"), "version-1", prior)
        self.assertEqual(resolve_policy({"search_mode": "text"}, active=active), prior)
        self.assertEqual(resolve_policy({}, active=active, search_mode="text", rebuild=True), adopted)

    def test_only_matching_builtin_pack_can_enrich_regardless_of_new_provider_default(self) -> None:
        policy = policy_from_settings({}, fingerprint="pack-a")
        other_default = SimpleNamespace(embedding_provider="ollama", embedding_model="other")
        self.assertTrue(compatible(policy, other_default, fingerprint="pack-a"))
        self.assertFalse(compatible(policy, other_default, fingerprint="pack-b"))
        self.assertFalse(compatible(policy, other_default))
        self.assertFalse(compatible(policy_from_settings({}), {}, fingerprint="pack-a"))
        self.assertFalse(compatible(policy_from_settings({}, search_mode="text"), {}))

    def test_external_snapshot_requires_exact_model_endpoint_and_dimension(self) -> None:
        settings = {
            "embedding_provider": "openai_compatible",
            "openai_compatible_base_url": "https://example.invalid/embeddings/v1/",
            "embedding_model": "embedding",
        }
        policy = policy_from_settings(settings, dimension=768)
        self.assertEqual(policy.config_hash, "openai_compatible:embedding:default:https://example.invalid/embeddings/v1")
        self.assertTrue(compatible(policy, settings, dimension=768))
        self.assertFalse(compatible(policy, settings, dimension=384))
        self.assertFalse(compatible(policy, {**settings, "embedding_model": "replacement"}))
        self.assertFalse(compatible(policy, {**settings, "openai_compatible_base_url": "https://other.invalid"}))
        self.assertFalse(compatible(policy, {**settings, "embedding_dimensions": 768}))
        self.assertFalse(compatible(policy, {}))

    def test_invalid_mode_backend_or_incomplete_external_identity_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_settings({}, search_mode="semantic")
        with self.assertRaises(ValueError):
            policy_from_settings({}, backend="unsupported")
        with self.assertRaises(ValueError):
            policy_from_settings({"embedding_provider": "openai", "embedding_model": "model"})
        with self.assertRaises(ValueError):
            policy_from_settings({"embedding_provider": "ollama"}, dimension=384)
