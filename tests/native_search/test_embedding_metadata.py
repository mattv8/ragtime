import unittest
from unittest import mock

from ragtime.core import embedding_models


class EmbeddingContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_builtin_context_is_local_even_when_external_model_preference_is_saved(self) -> None:
        with mock.patch.object(embedding_models, "get_embedding_models", return_value={}) as catalog:
            limit = await embedding_models.get_embedding_model_context_limit("previous-external-model", provider="builtin")
        self.assertEqual(limit, 512)
        catalog.assert_not_awaited()

    async def test_external_catalog_context_is_preserved(self) -> None:
        model = embedding_models.EmbeddingModelInfo("text-embedding-3-small", "openai", max_input_tokens=8192)
        with mock.patch.object(embedding_models, "get_embedding_models", return_value={model.id: model}):
            limit = await embedding_models.get_embedding_model_context_limit(model.id, provider="openai")
        self.assertEqual(limit, 8192)
