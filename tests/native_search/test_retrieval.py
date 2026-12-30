"""Offline contract tests for shared native search."""

import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchRecord, SearchScope
from ragtime.search.retrieval import format_hit, rank_hits, search

GIT = SearchScope("git", "one")
UPLOAD = SearchScope("upload", "one")
TEXT = SearchPolicy("text", "", "", 0, "pgvector")
LOCAL = SearchPolicy("hybrid", "builtin", "bge-small-en-v1.5", 384, "pgvector", "assets")
REMOTE = SearchPolicy("hybrid", "external", "model", 2, "faiss", "settings")
EXACT = SearchHit(GIT, SearchRecord("src/a.py", "find_me", 2, 4, 7), 0.1, "exact")
VECTOR = SearchHit(GIT, SearchRecord("b.py", "similar"), 100, "semantic")


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.access = AsyncMock(return_value=True)
        self.store = AsyncMock()
        self.store.active.return_value = SearchGeneration(GIT, "current", LOCAL)
        self.store.embedding_coverage.return_value = "complete"
        self.store.candidates.return_value = [EXACT, VECTOR]
        self.embed = AsyncMock(return_value=[1.0] * 384)

    def test_rank_is_stable_across_input_order_and_limits_unique_hits(self) -> None:
        hits = [VECTOR, EXACT, replace(VECTOR, channel="structure"), EXACT, replace(EXACT, channel="text", scope=UPLOAD)]
        ranked = rank_hits(hits, limit=2)
        self.assertEqual([hit.channel for hit in ranked], ["exact", "structure"])
        self.assertEqual(rank_hits(hits[::-1], limit=2), ranked)
        self.assertEqual(rank_hits(hits, limit=-1), ())

    async def test_commit_filter_requires_only_git_scopes_and_no_document_type(self) -> None:
        for scopes, kind, document in (([GIT, UPLOAD], "git_commit", None), ([GIT], "file", None), ([GIT], "git_commit", "Part")):
            with self.assertRaises(ValueError):
                await search("q", store=self.store, scopes=scopes, reauthorize=self.access, record_type=kind, document_type=document)
        self.store.active.assert_not_awaited()

    async def test_git_filter_precedes_coverage_and_native_channel_limits(self) -> None:
        commit = SearchRecord("git:commit:abcdef12", "q", metadata={"type": "git_commit"})

        async def candidates(scope, query, *, limit, embedding, record_type=None, semantic_only=False, **kwargs):
            channel = "semantic" if semantic_only else "exact"
            rows = [SearchHit(scope, SearchRecord(f"{i}.py", query), 2, channel) for i in range(250)]
            rows.append(SearchHit(scope, commit, 1, channel))
            return [hit for hit in rows if not record_type or hit.record.metadata.get("type") == record_type][:limit]

        self.store.candidates.side_effect = candidates
        for mode in ("text", "hybrid", "semantic"):
            result = await search(
                "q", store=self.store, scopes=[GIT], reauthorize=self.access, record_type="git_commit", mode=mode, embed_query=self.embed, limit=1
            )
            self.assertEqual([hit.record for hit in result.hits], [commit])
            self.assertEqual(result.hits[0].channel, "semantic" if mode == "semantic" else "exact")
            if mode != "text":
                self.assertEqual(self.store.embedding_coverage.await_args.kwargs["record_type"], "git_commit")

    async def test_commit_filter_also_restricts_legacy_and_external_hits_before_ranking(self) -> None:
        other = SearchScope("git", "legacy")
        self.store.active.side_effect = lambda scope: SearchGeneration(GIT, "g", REMOTE) if scope == GIT else None
        self.embed.return_value = [1.0, 0.5]
        commit = SearchRecord("git:commit:abcdef12", "q", metadata={"type": "git_commit"})
        matches = [VECTOR, SearchHit(GIT, commit, 0.1, "semantic")]
        result = await search(
            "q",
            store=self.store,
            scopes=[GIT, other],
            reauthorize=self.access,
            record_type="git_commit",
            mode="semantic",
            embed_query=self.embed,
            semantic=AsyncMock(return_value=matches),
            legacy=AsyncMock(return_value=[replace(hit, scope=other) for hit in matches]),
            limit=2,
        )
        self.assertEqual({hit.scope for hit in result.hits}, {GIT, other})
        self.assertEqual([hit.record for hit in result.hits], [commit, commit])

    def test_primary_exact_precedes_hundreds_of_fused_references_before_limit(self) -> None:
        primary = replace(EXACT, score=2.0, record=SearchRecord("z/target.py", "def target(): ..."))
        references = [
            SearchHit(GIT, SearchRecord(f"a/{i}.py", "target()"), 1.0, channel) for i in range(250) for channel in ("exact", "structure", "text", "semantic")
        ]
        for hits in ([*references, primary], [primary, *reversed(references)]):
            self.assertEqual(rank_hits(hits, limit=1)[0].identity, primary.identity)

    async def test_semantic_no_vectors_is_unavailable_without_inference(self) -> None:
        self.store.embedding_coverage.return_value = "none"
        result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed, mode="semantic")
        self.assertFalse(result.semantic_available)
        self.assertEqual((result.hits, result.unavailable_scopes, result.coverage), ((), (GIT,), {GIT: "none"}))
        self.store.candidates.assert_not_awaited()
        hybrid = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed)
        self.assertEqual([hit.identity for hit in hybrid.hits], [EXACT.identity])
        self.assertNotIn("semantic_only", self.store.candidates.await_args.kwargs)
        self.embed.assert_not_awaited()

    async def test_empty_filtered_pdm_is_a_valid_empty_result_not_unavailable(self) -> None:
        scope = SearchScope("pdm", "vault")
        generation = SearchGeneration(scope, "g", LOCAL)
        self.store.active.return_value = generation
        self.store.embedding_coverage.return_value = "empty"
        result = await search("q", store=self.store, scopes=[scope], reauthorize=self.access, embed_query=self.embed, mode="semantic", document_type="Part")
        self.store.embedding_coverage.assert_awaited_once_with(generation, document_type="Part")
        self.assertEqual((result.hits, result.unavailable_scopes, result.missing_scopes, result.coverage), ((), (), (), {scope: "empty"}))
        self.assertTrue(result.semantic_available)
        self.embed.assert_not_awaited()
        self.store.candidates.assert_not_awaited()

    async def test_partial_then_repaired_coverage_uses_filtered_vector_only_lookup(self) -> None:
        scope = SearchScope("pdm", "vault")
        self.store.active.return_value = SearchGeneration(scope, "g", LOCAL)
        self.store.embedding_coverage.side_effect = ["partial", "complete"]
        part = replace(VECTOR, scope=scope, record=SearchRecord("item", "body", metadata={"document_type": "PART"}))
        self.store.candidates.return_value = [part, replace(VECTOR, scope=scope), replace(part, channel="exact")]
        for state in ("partial", "complete"):
            result = await search("q", store=self.store, scopes=[scope], reauthorize=self.access, embed_query=self.embed, mode="semantic", document_type="Part")
            options = self.store.candidates.await_args.kwargs
            self.assertTrue(options.get("semantic_only"))
            self.assertEqual(options["document_type"], "Part")
            self.assertEqual([hit.identity for hit in result.hits], [part.identity])
            self.assertEqual((result.semantic_available, result.unavailable_scopes, result.coverage), (True, (), {scope: state}))

    async def test_stale_coverage_cannot_disclose_state_or_fall_back(self) -> None:
        self.store.embedding_coverage.return_value = None
        legacy = AsyncMock()
        result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed, legacy=legacy)
        self.embed.assert_not_awaited()
        self.store.candidates.assert_not_awaited()
        legacy.assert_not_awaited()
        self.assertEqual((result.hits, result.missing_scopes, result.unavailable_scopes, result.coverage), ((), (), (), {}))

    async def test_legacy_and_external_callbacks_cannot_spoof_primary_exact(self) -> None:
        self.store.active.side_effect = lambda scope: SearchGeneration(GIT, "g", REMOTE) if scope == GIT else None
        self.embed.return_value = [1.0, 0.5]
        semantic = AsyncMock(return_value=[replace(EXACT, score=2.0), VECTOR])
        legacy = AsyncMock(return_value=[replace(EXACT, scope=UPLOAD, score=2.0)])
        result = await search(
            "q", store=self.store, scopes=[UPLOAD, GIT], reauthorize=self.access, embed_query=self.embed, semantic=semantic, legacy=legacy, mode="semantic"
        )
        self.assertEqual([hit.identity for hit in result.hits], [VECTOR.identity])
        self.store.embedding_coverage.assert_not_awaited()

    async def test_unbound_builtin_never_probes_assets(self) -> None:
        self.store.active.return_value = SearchGeneration(GIT, "g", replace(LOCAL, config_hash=""))
        local = Mock()
        with patch.dict(sys.modules, {"ragtime.search.local": local}):
            result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access)
        self.assertFalse(result.semantic_available)
        local.builtin_fingerprint.assert_not_called()

    async def test_denied_or_forged_generation_never_reaches_provider(self) -> None:
        self.access.side_effect = lambda scope: scope == UPLOAD
        result = await search("q", store=self.store, scopes=[GIT, UPLOAD], reauthorize=self.access, embed_query=self.embed)
        self.store.active.assert_awaited_once_with(UPLOAD)
        self.store.embedding_coverage.assert_not_awaited()
        self.store.candidates.assert_not_awaited()
        self.embed.assert_not_awaited()
        self.assertEqual((result.hits, result.missing_scopes), ((), ()))

    async def test_revocation_suppresses_hits_and_missing_scope(self) -> None:
        for generation in (None, self.store.active.return_value):
            self.store.active.return_value = generation
            self.access.side_effect = [True, False]
            result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed)
            self.assertEqual((result.hits, result.missing_scopes, result.semantic_available), ((), (), False))
            self.assertEqual(result.coverage, {})

    async def test_swapped_or_retired_generation_cannot_fall_back(self) -> None:
        current = self.store.active.return_value
        for new in (None, replace(current, generation="replacement")):
            self.store.active.side_effect = [current, new]
            result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed)
            self.assertEqual((result.hits, result.missing_scopes, result.semantic_available), ((), (), False))
            self.assertEqual(result.coverage, {})

    async def test_text_policy_and_missing_vs_empty_need_no_provider(self) -> None:
        self.store.active.side_effect = lambda scope: SearchGeneration(GIT, "g", TEXT) if scope == GIT else None
        self.store.candidates.return_value = [VECTOR, replace(EXACT, scope=UPLOAD)]
        result = await search("q", store=self.store, scopes=[GIT, UPLOAD, UPLOAD], reauthorize=self.access, embed_query=self.embed)
        self.assertEqual((result.hits, result.missing_scopes, result.semantic_available), ((), (UPLOAD,), False))
        self.store.embedding_coverage.assert_not_awaited()
        self.embed.assert_not_awaited()

    async def test_text_query_skips_inference_on_hybrid_index(self) -> None:
        result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed, mode="text")
        self.assertEqual([hit.channel for hit in result.hits], ["exact"])
        self.store.embedding_coverage.assert_not_awaited()
        self.embed.assert_not_awaited()

    async def test_exact_precedes_fused_evidence_and_duplicates_do_not_vote_twice(self) -> None:
        duplicate = replace(EXACT, channel="text", record=replace(EXACT.record, ordinal=3))
        self.store.candidates.return_value = [duplicate, duplicate, VECTOR, replace(VECTOR, channel="structure"), EXACT, EXACT]
        result = await search("q", store=self.store, scopes=[GIT, GIT], reauthorize=self.access, embed_query=self.embed, limit=3)
        self.assertEqual([hit.identity for hit in result.hits], [EXACT.identity, VECTOR.identity, duplicate.identity])
        self.assertTrue(result.semantic_available)
        self.assertEqual(self.store.candidates.await_args.kwargs["embedding"], [1.0] * 384)
        self.store.candidates.assert_awaited_once()

    async def test_semantic_only_reuses_identity_across_backends_and_rejects_foreign_hits(self) -> None:
        self.store.active.side_effect = lambda scope: SearchGeneration(scope, "g", REMOTE if scope == GIT else replace(REMOTE, backend="pgvector"))
        self.embed.return_value = [1.0, 0.5]
        semantic = AsyncMock(return_value=[VECTOR, replace(VECTOR, scope=SearchScope("desktop", "one")), EXACT])
        result = await search("q", store=self.store, scopes=[UPLOAD, GIT], reauthorize=self.access, embed_query=self.embed, semantic=semantic, mode="semantic")
        self.assertEqual([hit.identity for hit in result.hits], [VECTOR.identity])
        self.embed.assert_awaited_once()
        self.assertEqual(semantic.await_count, 2)
        self.assertTrue(result.semantic_available)

    async def test_provider_failure_cached_per_identity_and_never_mislabeled(self) -> None:
        other = SearchScope("git", "two")
        self.store.active.side_effect = lambda scope: SearchGeneration(scope, "g", LOCAL if scope != other else replace(LOCAL, config_hash="other"))
        self.embed.side_effect = RuntimeError("private")
        for mode in ("hybrid", "semantic"):
            self.embed.reset_mock()
            result = await search("q", store=self.store, scopes=[GIT, UPLOAD, other], reauthorize=self.access, embed_query=self.embed, mode=mode)
            self.assertEqual(self.embed.await_count, 2)
            self.assertFalse(result.semantic_available)
            self.assertEqual([hit.channel for hit in result.hits], ["exact"] if mode == "hybrid" else [])

    async def test_incompatible_vectors_are_not_used(self) -> None:
        for vector in ([1.0], [float("nan")] * 384, [0.0] * 384):
            self.embed.return_value = vector
            result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access, embed_query=self.embed)
            self.assertFalse(result.semantic_available)
            self.assertIsNone(self.store.candidates.await_args.kwargs["embedding"])

    async def test_default_builtin_requires_matching_model_dimension_and_assets(self) -> None:
        model = AsyncMock()
        model.aembed_query.return_value = [1.0] * 384
        local = SimpleNamespace(builtin_fingerprint=Mock(return_value="assets"), get_builtin_embeddings=Mock(return_value=model))
        with patch.dict(sys.modules, {"ragtime.search.local": local}):
            for policy in (replace(LOCAL, model="other"), replace(LOCAL, dimension=1), replace(LOCAL, config_hash="old"), LOCAL):
                self.store.active.return_value = SearchGeneration(GIT, "g", policy)
                result = await search("q", store=self.store, scopes=[GIT], reauthorize=self.access)
                self.assertEqual(result.semantic_available, policy == LOCAL)
        model.aembed_query.assert_awaited_once_with("q")

    def test_citation_keeps_relative_location_not_private_paths_or_arbitrary_metadata(self) -> None:
        citation = format_hit(replace(EXACT, record=replace(EXACT.record, metadata={"commit": "abcdef123", "token": "private"})))
        for part in ("git", "src/a.py", "2", "4-7", "find_me", "abcdef123"):
            self.assertIn(part, citation)
        self.assertNotIn("private", citation)
        for path in (
            "/private/folder/a.py",
            "C:\\private\\a.py",
            "../../private/a.py",
            "https://private@example.org/a.py?private",
            "https://private@example.org",
        ):
            self.assertNotIn("private", format_hit(replace(EXACT, record=replace(EXACT.record, path=path))))
