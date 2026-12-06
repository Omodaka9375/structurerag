"""
Regression tests for defects fixed in 0.2.0.

Each test names the defect it guards against. Run with:
    python -m pytest tests/test_regression.py -v
"""

import pytest

from structurerag import (
    StructureRAG, StructureRetriever, StructureBuilder, SemanticExpander,
    HolisticStructuralForm, Claim, create_default_expander,
)



# ── Lossless reconstruction ──────────────────────────────────────────────


class TestLosslessReconstruction:
    """reconstruct_text() replayed recorded separators instead of assuming spaces."""

    @pytest.mark.parametrize("text", [
        "Hello world. Second sentence here!",
        "Punctuation, tight; spacing:wide.",
        "Double  space   and   tabs\there.",
        "Trailing newline goes away\n",
        "Leading newline appears\nBelow.",
        "No trailing punctuation at all",
        "Dr. Smith went to Washington.",
        "Mixed!!! punctuation??? Yes.",
        "  padded both sides  ",
        "",
        "   ",
    ])
    def test_round_trips_exactly(self, text):
        hsf = StructureBuilder("doc").build(text)
        assert hsf.reconstruct_text() == text

    def test_round_trips_over_generated_text(self):
        """Fuzz: reconstruction must be exact for arbitrary punctuation runs."""
        import random
        random.seed(1234)
        alphabet = "ab c..!?\n,\t"
        for _ in range(200):
            text = "".join(random.choice(alphabet) for _ in range(random.randint(1, 60)))
            assert StructureBuilder("fuzz").build(text).reconstruct_text() == text

    def test_round_trip_survives_json_export(self, tmp_path):
        """HSF is persisted as JSON, so separators must serialize too."""
        text = "Commas, matter. So   does   spacing!"
        hsf = StructureBuilder("doc").build(text)
        path = tmp_path / "hsf.json"
        hsf.save(str(path))

        assert HolisticStructuralForm.load(str(path)).reconstruct_text() == text

    def test_rag_can_rebuild_a_document(self):
        text = "StructureRAG is deterministic. Retrieval  is structure based!"
        rag = StructureRAG()
        doc_id = rag.add_document(text, title="T")
        assert rag.reconstruct_text(doc_id) == text


# ── build_from_chunks ────────────────────────────────────────────────────


class TestBuildFromChunks:
    """Chunks recorded children but never child_ids, so indexing found nothing."""

    def test_chunked_document_is_searchable(self):
        hsf = StructureBuilder("chunks").build_from_chunks([
            "Alpha beta gamma.",
            "Delta epsilon zeta.",
        ])
        retriever = StructureRetriever(hsf)
        results = retriever.search("alpha", top_k=3)

        assert len(results) == 1
        assert "Alpha" in results[0].content

    def test_chunks_get_their_own_sentence_features(self):
        hsf = StructureBuilder("chunks").build_from_chunks([
            "First chunk sentence.", "Second chunk sentence.",
        ])
        sentences = [f for f in hsf.composite_features.values()
                     if f.feature_type == 'sentence']
        assert len(sentences) == 2

    def test_chunk_sentences_are_consistent_with_child_ids(self):
        """
        Sentence children and child_ids must agree.

        Indexing walks children while the document composite holds children by
        id only, so a mismatch left chunked documents with an empty index.
        """
        hsf = StructureBuilder("chunks").build_from_chunks(["Alpha beta.", "Gamma delta."])
        sentences = [f for f in hsf.composite_features.values()
                     if f.feature_type == 'sentence']

        assert sentences
        for sentence in sentences:
            assert sentence.child_ids == [c.id for c in sentence.children]

    def test_reconstruction_joins_chunks_with_a_space(self):
        """Inter-chunk gaps are not knowable, so a single space is the contract."""
        hsf = StructureBuilder("chunks").build_from_chunks(["Alpha beta.", "Gamma delta."])
        assert hsf.reconstruct_text() == "Alpha beta. Gamma delta."

    def test_empty_chunk_list_is_harmless(self):
        hsf = StructureBuilder("chunks").build_from_chunks([])
        assert hsf.composite_features == {}


# ── Scores stay on a relevance scale ─────────────────────────────────────
# A former defect let rank-fusion scores (capped near 0.033) overwrite BM25
# scores, silently failing the 0.7 grounding gate. Retrieval is now lexical
# only, so these tests assert the surviving invariant: reported scores mean
# what query() compares them against.


CORPUS = (
    "StructureRAG is a deterministic retrieval system. "
    "It replaces embedding based retrieval with structure based matching. "
    "The system provides full traceability to source documents."
)
QUERIES = ["What is StructureRAG?", "full traceability to source documents",
           "deterministic retrieval"]


class TestScoresStayHonest:
    """Search scores must be relevance scores, not rank artifacts."""

    @pytest.mark.parametrize("query", QUERIES)
    def test_query_grounds_on_a_relevance_scale(self, query):
        rag = StructureRAG()
        rag.add_document(CORPUS, title="T")
        answer = rag.query(query)

        assert answer.grounding_confidence > 0.7
        assert answer.is_fully_grounded

    @pytest.mark.parametrize("query", QUERIES)
    def test_search_scores_are_comparable_magnitudes(self, query):
        rag = StructureRAG()
        rag.add_document(CORPUS, title="T")

        results = rag.search(query, top_k=3)
        assert results
        # A rank-sum artifact would land near 1/61. A relevance score does not.
        assert all(0.3 < r.score <= 1.0 for r in results)


# ── Corpus-level statistics ──────────────────────────────────────────────


class TestCorpusLevelIndex:
    """Each document used to own its index, so scores were not comparable."""

    def _rag(self, *texts):
        rag = StructureRAG()
        for i, text in enumerate(texts):
            rag.add_document(text, document_id=f"d{i}")
        return rag

    def test_one_index_covers_every_document(self):
        rag = self._rag("Alpha one.", "Beta two.", "Gamma three.")
        assert rag.retriever.inverted_index.num_features == 3

    def test_document_frequency_spans_the_corpus(self):
        rag = self._rag("shared token here.", "shared token too.", "unrelated text.")
        assert rag.retriever.inverted_index.doc_freq["shared"] == 2

    def test_feature_ids_are_unique_across_documents(self):
        """Identical sentences in different documents must not overwrite each other."""
        rag = self._rag("Identical sentence.", "Identical sentence.")
        keys = {(d, f) for d in rag.documents for f in rag.documents[d].composite_features}
        assert len(keys) == 4

    def test_results_from_different_documents_are_comparable(self):
        rag = self._rag(
            "The deterministic engine returns exact matches.",
            "Embedding systems approximate meaning with vectors.",
        )
        results = rag.search("deterministic engine exact matches", top_k=5)

        assert len(results) > 0
        assert {r.metadata['document_id'] for r in results}
        assert all(r.score > 0 for r in results)

    def test_search_can_be_scoped_to_one_document(self):
        rag = self._rag("quantum cryptography note.", "gardening tip about soil.")
        results = rag.search("quantum cryptography", document_ids=["d0"], top_k=5)

        assert results
        assert all(r.metadata['document_id'] == "d0" for r in results)

    def test_removing_a_document_reindexes_the_corpus(self):
        rag = self._rag("alpha beta.", "gamma delta.")
        assert rag.remove_document("d0") is True

        assert rag.retriever.inverted_index.num_features == 1
        assert rag.search("alpha", top_k=5) == []
        assert len(rag.search("gamma", top_k=5)) == 1

    def test_removing_an_unknown_document_reports_false(self):
        rag = self._rag("alpha beta.")
        assert rag.remove_document("missing") is False


# ── Scoring must not double count synonyms ───────────────────────────────


class TestSynonymScoring:
    """expand_query emitted synonyms as extra query terms, and scoring re-tested them."""

    def _retriever_with_synonym(self, text):
        expander = SemanticExpander()
        expander.add_synonym("search", "find")
        hsf = StructureBuilder("syn").build(text)
        return StructureRetriever(hsf, semantic_expander=expander)

    def test_matching_synonyms_do_not_inflate_the_score(self):
        """One query term earns one contribution, however many ways it matches."""
        both = self._retriever_with_synonym("search find search find search find")
        one = self._retriever_with_synonym("search")

        score_both = both.search("search", top_k=1)[0].score
        score_one = one.search("search", top_k=1)[0].score

        assert score_both / score_one < 1.6

    def test_morphology_rules_actually_apply(self):
        """add_morphology_rule keyed rules by a base that never matched the term."""
        expander = SemanticExpander()
        expander.add_morphology_rule("s", "")

        assert expander.morphological_variants("embeddings") == {"embedding"}

    def test_default_expander_stems_plurals(self):
        expander = create_default_expander()

        assert "embedding" in expander.expand_term("embeddings")
        assert "document" in expander.expand_term("documents")

    def test_morphology_guards_against_gutting_short_words(self):
        expander = create_default_expander()

        assert expander.morphological_variants("is") == set()
        assert expander.morphological_variants("as") == set()

    def test_plural_search_matches_singular_text(self):
        rag = StructureRAG()
        rag.add_document("One embedding vector is enough.", title="T")

        results = rag.search("embeddings", top_k=3)

        assert len(results) == 1

    def test_expanded_query_never_scores_more_than_original(self):
        rag = StructureRAG()
        rag.add_document(CORPUS, title="T")

        expanded = rag.retriever.search("deterministic retrieval", top_k=3)
        plain = rag.retriever.search("deterministic retrieval", top_k=3,
                                     use_semantic_expansion=False)

        assert [r.feature_id for r in expanded] == [r.feature_id for r in plain]


# ── Verification must always run ─────────────────────────────────────────


class TestVerificationAlwaysRuns:
    """query() skipped verification whenever more than one passage was retrieved."""

    def _rag(self):
        rag = StructureRAG()
        rag.add_document("The retrieval engine uses BM25 scoring. "
                         "Traceability is preserved end to end.", document_id="d0")
        rag.add_document("BM25 saturates term frequency. "
                         "Scoring is deterministic and reproducible.", document_id="d1")
        return rag

    def test_false_answer_is_rejected_across_multiple_documents(self):
        """A fabricated answer must not be reported as grounded."""
        rag = self._rag()
        false_claim = "The engine embeds every sentence into a 768 dimensional vector."

        answer = rag.query("BM25 scoring", llm_callback=lambda q, r: false_claim)

        assert answer.is_fully_grounded is False
        assert len(answer.hallucinated_segments) == 1

    def test_true_answer_is_grounded_across_multiple_documents(self):
        rag = self._rag()
        true_claim = "The retrieval engine uses BM25 scoring."

        answer = rag.query("BM25 scoring", llm_callback=lambda q, r: true_claim)

        assert answer.is_fully_grounded is True
        assert answer.hallucinated_segments == []
        assert len(answer.citations) >= 1

    def test_answer_keeps_its_own_document_in_citations(self):
        rag = self._rag()
        answer = rag.query("deterministic reproducible scoring")

        assert answer.citations
        for citation in answer.citations:
            assert citation.document_id in rag.documents

    def test_contradiction_is_still_rejected(self):
        rag = StructureRAG()
        rag.add_document("StructureRAG uses deterministic BM25 retrieval. "
                         "It needs no vector database.", title="T")

        report = rag.verify_answer(
            "StructureRAG relies on embedding based vector similarity and is non-deterministic."
        )

        assert report['verified_claims'] == 0
        assert report['unverified_claims'] == 1

    def test_verify_answer_can_be_scoped_to_a_document(self):
        rag = self._rag()
        scoped = rag.verify_answer("BM25 saturates term frequency.", document_ids=["d1"])
        assert scoped['verified_claims'] == 1

    def test_verify_answer_rejects_an_unknown_document(self):
        rag = self._rag()
        with pytest.raises(KeyError):
            rag.verify_answer("anything at all", document_ids=["nope"])


# ── Result hygiene ───────────────────────────────────────────────────────


class TestResultHygiene:
    """Results carried a live reference into HSF metadata, so writing to one mutated the store."""

    def test_search_does_not_mutate_stored_metadata(self):
        rag = StructureRAG()
        doc_id = rag.add_document("Deterministic retrieval here.", title="T")
        rag.search("deterministic", top_k=3)

        for feature in rag.documents[doc_id].composite_features.values():
            assert 'document_id' not in feature.metadata

    def test_path_starts_at_the_document(self):
        rag = StructureRAG()
        rag.add_document("One sentence only.", document_id="d0")

        result = rag.search("sentence", top_k=1)[0]

        assert result.path == ["document_d0", result.feature_id]

    def test_duplicate_document_id_is_refused(self):
        rag = StructureRAG()
        rag.add_document("First text here.", document_id="dup")

        with pytest.raises(ValueError):
            rag.add_document("Second text here.", document_id="dup")

    def test_import_hsf_refuses_a_colliding_id(self, tmp_path):
        rag = StructureRAG()
        rag.add_document("Original content.", document_id="keep")
        path = tmp_path / "hsf.json"
        rag.export_hsf("keep", str(path))

        with pytest.raises(ValueError):
            rag.import_hsf(str(path), "keep")

    def test_cross_document_lookups_resolve(self):
        """get_by_id spans the corpus, so a bare feature id must still resolve."""
        rag = StructureRAG()
        rag.add_document("First document sentence.", document_id="d0")
        rag.add_document("Second document sentence.", document_id="d1")

        target = next(iter(rag.documents["d1"].composite_features))
        result = rag.retriever.get_by_id(target)

        assert result is not None
        assert result.feature_id == target

    def test_search_by_structure_spans_documents(self):
        rag = StructureRAG()
        rag.add_document("One sentence.", document_id="d0")
        rag.add_document("Two sentence.", document_id="d1")

        assert len(rag.retriever.search_by_structure('sentence')) == 2

    def test_empty_and_whitespace_documents_yield_nothing(self):
        rag = StructureRAG()
        rag.add_document("", title="Empty")
        rag.add_document("   \n  ", title="Blank")

        assert rag.query("anything").answer == "No relevant information found."
        assert rag.search("anything", top_k=5) == []

    def test_determinism_across_rebuilds(self):
        """The whole point of the library: same input, same output, always."""
        runs = []
        for _ in range(2):
            rag = StructureRAG()
            rag.add_document(CORPUS, title="T")
            runs.append([(r.feature_id, r.score)
                         for r in rag.search("deterministic retrieval", top_k=3)])

        assert runs[0] == runs[1]


# ── Fail-closed verification ──────────────────────────────────────────────


class TestFailClosedVerification:
    """
    The verifier used to fail open: confidence measured only how much of the
    claim the evidence *explained*, so a real sentence with one word swapped in
    was accepted at full confidence. Grounding is now per-term licensing: every
    content term in a claim must be accounted for by one supporting passage.
    """

    def _rag(self):
        rag = StructureRAG()
        rag.add_document(
            "Yeast ferments simple sugars and releases carbon dioxide that leavens the dough. "
            "A burr grinder produces a more uniform particle distribution than a blade grinder.",
            document_id="bread",
        )
        return rag

    def test_fabricated_term_is_refused(self):
        """A word absent from the corpus blocks the claim, at any overlap."""
        result = self._rag().verify_answer(
            "Yeast ferments simple sugars and releases carbon monoxide that leavens the dough."
        )
        assert result['verified_claims'] == 0

    def test_fabricated_term_is_reported(self):
        """Refusal must name the word, not just say 'unverified'."""
        result = self._rag().verify_answer(
            "Yeast ferments simple sugars and releases carbon monoxide that leavens the dough."
        )
        hallucination = result['hallucinations'][0]
        assert 'monoxide' in hallucination['unexplained_terms']
        assert 'yeast' not in hallucination['unexplained_terms']

    def test_single_verb_reversal_is_refused_without_an_antonym_table(self):
        """
        'more' vs 'less' is not in any curated antonym list, so the old
        enumeration approach let this through. Per-term licensing does not need
        the pair listed: 'less' is simply not in the passage.
        """
        result = self._rag().verify_answer(
            "A burr grinder produces a less uniform particle distribution than a blade grinder."
        )
        assert result['verified_claims'] == 0

    def test_genuine_sentence_is_still_accepted(self):
        """The gate must not reject the truth it was built to admit."""
        result = self._rag().verify_answer(
            "Yeast ferments simple sugars and releases carbon dioxide that leavens the dough."
        )
        assert result['verified_claims'] == 1

    def test_morphological_variant_is_licensed(self):
        """
        'sugar' (singular) in the claim is licensed by 'sugars' (plural) in the
        passage. Licensing runs the claim term and the evidence through the
        same morphological expansion, so a word-form difference is not
        mistaken for an unexplained term.
        """
        result = self._rag().verify_answer(
            "Yeast ferments sugar and releases carbon dioxide that leavens the dough."
        )
        assert result['verified_claims'] == 1

    def test_grounding_is_per_passage_not_pooled(self):
        """
        Every term here exists in the corpus, but no single sentence holds them
        all: the yeast terms live in one sentence, the grinder terms in another.
        Retrieval still finds a supporting passage (supp >= 1), yet the claim is
        refused because no one passage licenses it. Pooling vocabulary across
        retrieved passages would wrongly accept it.
        """
        rag = self._rag()
        claim_text = ("Yeast releases carbon dioxide and a burr grinder produces "
                      "a uniform particle distribution")

        result = rag.verify_answer(claim_text)
        assert result['verified_claims'] == 0

        # Confirm it is the per-passage gate doing the work, not a retrieval miss:
        # some passage was found, but it cannot account for the whole claim.
        res = rag.verifier.verify_claim(Claim(
            id="c", text=claim_text, start_pos=0, end_pos=len(claim_text)))
        assert res.supporting_evidence          # retrieval succeeded
        assert res.unexplained_terms            # but no single passage licenses all terms

    def test_query_surfaces_unexplained_terms_in_metadata(self):
        rag = self._rag()
        answer = rag.query(
            "yeast carbon monoxide",
            llm_callback=lambda q, r:
            "Yeast ferments simple sugars and releases carbon monoxide.",
        )
        assert answer.is_fully_grounded is False
        assert answer.hallucinated_segments
        assert 'monoxide' in answer.hallucinated_segments[0]['unexplained_terms']

    def test_verification_confidence_is_capped_below_one_when_damped(self):
        """Confidence is now coverage-damped, never a bare 1.0 for a gap."""
        rag = self._rag()
        result = rag.verifier.verify_claim(Claim(
            id="c",
            text="A burr grinder produces a less uniform particle distribution than a blade grinder.",
            start_pos=0,
            end_pos=88,
        ))
        assert result.confidence < 1.0
        assert 'less' in result.unexplained_terms

    def test_off_corpus_claim_is_refused(self):
        """Nothing retrieves, so nothing licenses the claim."""
        result = self._rag().verify_answer(
            "The Leaning Tower of Pisa was stabilized during a restoration."
        )
        assert result['verified_claims'] == 0


# ── Optimizer equivalence ────────────────────────────────────────────────


class TestOptimizerEquivalence:
    """
    The scorer reads build-time caches (per-sentence text, tf, idf) instead of
    re-flattening sentences per query. This guards that the cached fast path
    produces EXACTLY the ranking the uncached reference math produces: same
    order, same scores. Any drift here means the cache and the corpus diverged.
    """

    DOCS = [
        ("coffee", "Coffee beans contain caffeine. A burr grinder produces a uniform grind. "
                   "Espresso uses pressurized water and finely ground coffee. "
                   "Water temperature affects extraction quality."),
        ("tea", "Tea leaves are dried and rolled. Green tea contains less caffeine than coffee. "
                "Steeping temperature matters for delicate tea leaves. "
                "Loose leaf tea offers more flavor."),
        ("grinders", "Blade grinders chop beans unevenly. Burr grinders crush beans to a "
                     "consistent size. Grind size controls extraction speed. "
                     "Consistent grind size matters more than grinder price."),
    ]

    QUERIES = [
        "coffee", "coffee caffeine", "caffeine coffee caffeine", "burr grinder",
        "grind size", "extraction", "water temperature", "tea leaves",
        "green tea caffeine", "steeping", "grinder price", "beans",
        "coffee or tea", "temperature", "grind", "flavor", "loose leaf",
        "pressurized water", "uniform grind", "chop beans", "crush beans",
        "delicate tea", "extraction speed", "espresso", "dried rolled",
        "caffeine content", "more flavor", "consistent size", "unevenly",
        "coffee caffeine extraction temperature",
    ]

    def _rag(self):
        rag = StructureRAG()
        for title, text in self.DOCS:
            rag.add_document(text, title=title)
        return rag

    def _reference_scores(self, rag, query):
        """Recompute raw BM25 from scratch, no caches: the slow, obvious way."""
        import math
        retriever = rag.retriever
        normalized, _ = retriever.phrase_matcher.normalize_query(query)
        terms = retriever._tokenize(normalized)
        if not terms:
            return {}

        idx = retriever.inverted_index
        N = idx.num_features
        avgdl = idx.avg_feature_length
        k1, b = 1.5, 0.75

        scores = {}
        for key, feature in retriever._sentences.items():
            # Uncached tf: flatten the sentence fresh from the HSF.
            words = [w.value for w in sorted(feature.children, key=lambda c: c.position)]
            tf_counts = {}
            for w in words:
                tf_counts[w.lower()] = tf_counts.get(w.lower(), 0) + 1
            doc_len = idx.feature_lengths.get(key, len(words))

            score = 0.0
            for term in terms:
                matched = term if term in tf_counts else next(
                    (alt for alt in retriever._alternatives_of(term)
                     if alt in tf_counts), None)
                if matched is None:
                    continue
                tf = tf_counts[matched]
                df = idx.doc_freq.get(matched, 1)
                idf = max(0.1, math.log((N - df + 0.5) / (df + 0.5) + 1))
                num = tf * (k1 + 1)
                den = tf + k1 * (1 - b + b * doc_len / max(1, avgdl))
                contribution = idf * (num / den)
                if matched != term:
                    contribution *= 0.9
                score += contribution
            scores[key] = score
        return scores

    def test_cache_contents_match_the_corpus(self):
        rag = self._rag()
        idx = rag.retriever.inverted_index
        for key, feature in rag.retriever._sentences.items():
            expected = " ".join(
                w.value for w in sorted(feature.children, key=lambda c: c.position))
            assert idx.feature_texts[key] == expected
            expected_tf = {}
            for w in expected.lower().split():
                expected_tf[w] = expected_tf.get(w, 0) + 1
            assert idx.feature_tf[key] == expected_tf

    def test_ranking_matches_uncached_reference(self):
        """Same order, same scores as the from-scratch computation."""
        rag = self._rag()
        for query in self.QUERIES:
            results = rag.search(query, top_k=10, fuzzy_threshold=0.0)
            reference = self._reference_scores(rag, query)

            # Every reported result must carry the reference score.
            for r in results:
                key = rag.retriever._key_of[r.feature_id]
                raw = reference[key]
                assert r.score == pytest.approx(raw / (raw + 1.0), abs=1e-12), \
                    f"score drift on {query!r} for {r.feature_id}"

            # And the order must be the reference order (positive scores only).
            ref_ranked = [key for key, raw in
                          sorted(reference.items(), key=lambda kv: (-kv[1], kv[0]))
                          if raw > 0.0]
            got_ranked = [rag.retriever._key_of[r.feature_id] for r in results
                          if r.score > 0.0]
            assert got_ranked == ref_ranked[:len(got_ranked)], \
                f"rank drift on {query!r}"

    def test_same_query_twice_is_identical(self):
        rag = self._rag()
        a = rag.search("burr grinder extraction", top_k=5)
        b = rag.search("burr grinder extraction", top_k=5)
        assert [(r.feature_id, r.score) for r in a] == \
               [(r.feature_id, r.score) for r in b]

    def test_numpy_and_python_paths_agree(self, monkeypatch):
        """The vectorized scorer must be bit-identical to the Python loop."""
        from structurerag.grounding import retriever as rmod
        rag = self._rag()
        expected = [(q, rag.search(q, top_k=10, fuzzy_threshold=0.0))
                    for q in self.QUERIES]
        monkeypatch.setattr(rmod, 'np', None)
        for q, a in expected:
            b = rag.search(q, top_k=10, fuzzy_threshold=0.0)
            assert [(r.feature_id, r.score) for r in a] == \
                   [(r.feature_id, r.score) for r in b], f"drift on {q!r}"


# ── Document-level scoring ───────────────────────────────────────────────


class TestDocLevelScoring:
    """
    search_documents() ranks whole documents with textbook Okapi BM25 where a
    document's tf is the sum of its sentences' tfs. This pins it to the
    from-scratch computation and pins the doc aggregates to the sentence index.
    """

    DOCS = [
        ("coffee", "Coffee beans contain caffeine. A burr grinder produces a uniform grind. "
                   "Espresso uses pressurized water and finely ground coffee. "
                   "Water temperature affects extraction quality."),
        ("tea", "Tea leaves are dried and rolled. Green tea contains less caffeine than coffee. "
                "Steeping temperature matters for delicate tea leaves. "
                "Loose leaf tea offers more flavor."),
        ("grinders", "Blade grinders chop beans unevenly. Burr grinders crush beans to a "
                     "consistent size. Grind size controls extraction speed. "
                     "Consistent grind size matters more than grinder price."),
    ]

    def _rag(self):
        rag = StructureRAG()
        for title, text in self.DOCS:
            rag.add_document(text, document_id=title)
        return rag

    def _reference(self, rag, query):
        """Textbook doc-level BM25 computed from the raw texts."""
        import math
        import re
        from collections import Counter

        k1, b = 1.5, 0.75
        postings = {}
        for title, text in self.DOCS:
            postings[title] = Counter(
                w.group(0) for w in re.finditer(r"\b\w+\b", text.lower()))
        n = len(postings)
        avgdl = sum(sum(c.values()) for c in postings.values()) / n
        df = Counter()
        for c in postings.values():
            df.update(set(c))

        terms = [w.group(0) for w in re.finditer(r"\b\w+\b", query.lower())]
        scores = {}
        for doc_id, counts in postings.items():
            s = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                idf = max(0.1, math.log((n - df[term] + 0.5) / (df[term] + 0.5) + 1))
                s += idf * tf * (k1 + 1) / (
                    tf + k1 * (1 - b + b * sum(counts.values()) / avgdl))
            scores[doc_id] = s
        return scores

    def test_doc_aggregates_match_sentence_index(self):
        """A doc's tf/length must be the sum of its sentences' cached values.

        Punctuation-only tokens are excluded from doc aggregates by design
        (they can never match a query and would drift from textbook BM25).
        """
        import re
        rag = self._rag()
        idx = rag.retriever.inverted_index
        for doc_id, tf_map in idx.doc_tf.items():
            sent_tf = {}
            total = 0
            for (d, fid), counts in idx.feature_tf.items():
                if d != doc_id:
                    continue
                total += sum(c for w, c in counts.items()
                             if re.fullmatch(r'\w+', w))
                for w, c in counts.items():
                    if re.fullmatch(r'\w+', w):
                        sent_tf[w] = sent_tf.get(w, 0) + c
            assert tf_map == sent_tf
            assert idx.doc_lengths[doc_id] == total

    def test_ranking_matches_textbook_reference(self):
        rag = self._rag()
        for query in ["coffee caffeine", "burr grinder", "tea temperature",
                      "grind size extraction", "beans", "coffee tea grinder price"]:
            results = rag.search_documents(query, top_k=5)
            reference = self._reference(rag, query)
            got = [(r.feature_id, r.score) for r in results if r.score > 0]
            ref_ranked = [d for d, s in
                          sorted(reference.items(), key=lambda kv: (-kv[1], kv[0]))
                          if s > 0]
            assert [d for d, _ in got] == ref_ranked[:len(got)], \
                f"rank drift on {query!r}"
            for doc_id, score in got:
                raw = reference[doc_id]
                assert score == pytest.approx(raw / (raw + 1.0), abs=1e-12), \
                    f"score drift on {query!r} for {doc_id}"

    def test_results_are_documents_with_paths(self):
        rag = self._rag()
        results = rag.search_documents("coffee caffeine", top_k=3)
        assert results
        for r in results:
            assert r.feature_type == 'document'
            assert r.path == [r.feature_id]
            assert r.metadata['document_id'] == r.feature_id
            assert r.content  # document text present

    def test_document_ids_filter(self):
        rag = self._rag()
        results = rag.search_documents("coffee caffeine", top_k=5,
                                       document_ids=["tea"])
        assert all(r.feature_id == 'tea' for r in results)

    def test_deterministic(self):
        rag = self._rag()
        a = rag.search_documents("grind size extraction", top_k=5)
        b = rag.search_documents("grind size extraction", top_k=5)
        assert [(r.feature_id, r.score) for r in a] == \
               [(r.feature_id, r.score) for r in b]

    def test_numpy_and_python_docs_agree(self, monkeypatch):
        """Vectorized doc scoring must be bit-identical to the Python loop."""
        from structurerag.grounding import retriever as rmod
        rag = self._rag()
        queries = ["coffee caffeine", "burr grinder", "tea temperature",
                   "grind size extraction", "beans", "coffee tea grinder price"]
        expected = [(q, rag.search_documents(q, top_k=5)) for q in queries]
        monkeypatch.setattr(rmod, 'np', None)
        for q, a in expected:
            b = rag.search_documents(q, top_k=5)
            assert [(r.feature_id, r.score) for r in a] == \
                   [(r.feature_id, r.score) for r in b], f"drift on {q!r}"


# ── December 2026 bug sweep ──────────────────────────────────────────────


class TestBugfixesDecember2026:
    """Guards for the bugs found in the pre-publish review."""

    def test_acronym_expansion_actually_fires(self):
        """acronym_map keys were uppercased but the query lowercased first:
        expansion could never match. Now 'RAG' expands."""
        from structurerag.semantic import create_default_phrase_matcher
        matcher = create_default_phrase_matcher()
        normalized, replacements = matcher.normalize_query("What is RAG?")
        assert ("rag", "retrieval augmented generation") in replacements

    def test_acronym_replacement_respects_word_boundaries(self):
        """        Substring replace corrupted 'storage' into a broken word via 'rag'."""
        from structurerag.semantic import create_default_phrase_matcher
        matcher = create_default_phrase_matcher()
        for text in ("storage", "training", "html"):
            normalized, replacements = matcher.normalize_query(text)
            assert replacements == [], f"{text!r} was corrupted: {normalized!r}"
            assert normalized == text

    def test_antonym_check_ignores_substring_hits(self):
        """'breakfast' contains 'fast' as a substring and must not count as
        the antonym pair member."""
        from structurerag.grounding.verifier import GroundingVerifier
        verifier = GroundingVerifier.__new__(GroundingVerifier)
        # 'fast' only appears inside 'breakfast': not an asserted member.
        assert verifier._has_conflict(
            "Breakfast was served at noon.", "The process is slow.") is False

    def test_negation_must_cover_shared_content(self):
        """A negation aimed at an unrelated clause must not veto the claim."""
        from structurerag.grounding.verifier import GroundingVerifier
        verifier = GroundingVerifier.__new__(GroundingVerifier)
        # Old code: any negation word on one side only -> conflict.
        assert verifier._has_conflict(
            "The charger is fast and the kit has no case included.",
            "The charger is fast.") is False
        # Real contradiction still caught: the negation covers 'fast'.
        assert verifier._has_conflict(
            "The charger is fast.",
            "There is no fast charger.") is True

    def test_repeated_sentences_get_their_own_offsets(self):
        """text.find() without a cursor mapped every repeat to the first
        occurrence."""
        from structurerag.grounding.verifier import GroundingVerifier
        verifier = GroundingVerifier.__new__(GroundingVerifier)
        text = "The turbine spins fast. The turbine spins fast."
        claims = verifier._extract_claims(text, "sentence")
        assert len(claims) == 2
        assert claims[0].start_pos == 0
        assert claims[1].start_pos == len("The turbine spins fast. ")

    def test_auto_document_id_never_reused_after_remove(self):
        """doc_{len(documents)+1} collided after a remove_document."""
        rag = StructureRAG()
        first = rag.add_document("Coffee brewing basics.")
        rag.remove_document(first)
        second = rag.add_document("Tea steeping basics.")
        assert second != first
        assert second in rag.documents

    def test_expand_query_order_is_deterministic(self):
        """expand_term returns a set; unsorted iteration order follows the
        hash seed and varies between processes."""
        expander = SemanticExpander()
        expander.add_synonym("retrieval", "search")
        expander.add_synonym("retrieval", "locate")
        _, expansion_map = expander.expand_query("retrieval")
        assert expansion_map["retrieval"] == sorted(expansion_map["retrieval"])


# ── Span-level grounding output ──────────────────────────────────────────


class TestSpanLevelGrounding:
    """LettuceDetect-style output: which parts of a claim are grounded.

    A span is a contiguous region of the claim text; grounded spans are
    licensed by the single best supporting passage, ungrounded spans name the
    content words nothing licensed. No model involved.
    """

    CORPUS = ("The turbine spins at 3000 RPM. The turbine uses a bronze "
              "bearing. The pump moves water uphill.")

    def _verifier(self):
        rag = StructureRAG()
        rag.add_document(self.CORPUS)
        return rag.verifier

    def _claim(self, text):
        return Claim(id="c", text=text, start_pos=0, end_pos=len(text))

    def test_grounded_claim_is_all_grounded(self):
        verifier = self._verifier()
        result = verifier.verify_claim(
            self._claim("The turbine spins at 3000 RPM."))
        assert result.is_verified
        assert result.spans
        assert all(s.grounded for s in result.spans)
        assert all(not s.terms for s in result.spans)

    def test_fabricated_word_gets_an_ungrounded_span(self):
        verifier = self._verifier()
        text = "The turbine spins at 3000 RPM and has a titanium bearing."
        result = verifier.verify_claim(self._claim(text))
        bad = [s for s in result.spans if not s.grounded]
        assert bad, "a fabricated word must produce an ungrounded span"
        assert any("titanium" in s.terms for s in bad)
        for s in bad:
            assert text[s.start:s.end] == s.text

    def test_spans_tile_the_claim_in_order(self):
        verifier = self._verifier()
        text = "The turbine spins at 3000 RPM and has a titanium bearing."
        result = verifier.verify_claim(self._claim(text))
        spans = result.spans
        assert spans
        assert [s.start for s in spans] == sorted(s.start for s in spans)
        for prev, nxt in zip(spans, spans[1:]):
            assert prev.end <= nxt.start
        assert spans[-1].end == len(text)
        for s in spans:
            assert text[s.start:s.end] == s.text

    def test_off_corpus_claim_is_fully_ungrounded(self):
        verifier = self._verifier()
        result = verifier.verify_claim(
            self._claim("Quantum dragons dance nightly."))
        assert result.spans
        assert all(not s.grounded for s in result.spans)
        assert {"quantum", "dragons", "dance", "nightly"} <= set(
            t for s in result.spans for t in s.terms)

    def test_spans_survive_to_dict_and_hallucination_report(self):
        rag = StructureRAG()
        rag.add_document(self.CORPUS)
        text = "The turbine spins at 3000 RPM and has a titanium bearing."
        result = rag.verifier.verify_claim(self._claim(text))
        d = result.to_dict()
        assert len(d["spans"]) == len(result.spans)
        assert d["spans"] == [s.to_dict() for s in result.spans]
        report = rag.verify_answer(text)
        assert report["hallucinations"], "the claim must not verify"
        assert report["hallucinations"][0]["spans"] == d["spans"]


# ── Deterministic number checking ────────────────────────────────────────


class TestNumberChecking:
    """Numbers compare canonically and have no fuzzy path.

    A number in the claim must appear in the same passage that accounts for
    the words: '3,000' == '3000', '3.50' == '3.5', '007' == '7' - but 5000
    is never a synonym of 3000, and '3 km' never satisfies '3000 m'.
    """

    CORPUS = ("The turbine spins at 3,000 RPM. The reactor produces 3.50 MW. "
              "Serial number is 007.")

    def _rag(self):
        rag = StructureRAG()
        rag.add_document(self.CORPUS)
        return rag

    def test_decimal_numbers_survive_indexing(self):
        """The builder used to split '3.50 MW.' into two sentences at the
        decimal point, destroying the number for retrieval and verification."""
        rag = self._rag()
        result = rag.verify_answer("The reactor produces 3.5 MW.")
        assert result["verified_claims"] == 1
        assert not result["hallucinations"]
        assert rag.reconstruct_text("doc_1") == self.CORPUS

    def test_wrong_number_is_refused_and_named(self):
        rag = self._rag()
        report = rag.verify_answer("The turbine spins at 5000 RPM.")
        assert not report["verified_claims"]
        assert report["hallucinations"][0]["unverified_numbers"] == ["5000"]

    def test_number_spellings_compare_equal(self):
        rag = self._rag()
        for claim in ("The turbine spins at 3000 RPM.",
                      "Serial number is 7."):
            assert rag.verify_answer(claim)["verified_claims"] == 1, claim

    def test_numbers_have_no_fuzzy_path(self):
        rag = self._rag()
        report = rag.verify_answer("Serial number is 008.")
        assert not report["verified_claims"]
        assert report["hallucinations"][0]["unverified_numbers"] == ["8"]

    def test_unverified_numbers_reach_every_output(self):
        rag = self._rag()
        claim = "The turbine spins at 5000 RPM."
        result = rag.verifier.verify_claim(
            Claim(id="c", text=claim, start_pos=0, end_pos=len(claim)))
        assert result.unverified_numbers == ["5000"]
        assert result.to_dict()["unverified_numbers"] == ["5000"]
        report = rag.verify_answer(claim)
        assert report["hallucinations"][0]["unverified_numbers"] == ["5000"]


# ── Deterministic repair ─────────────────────────────────────────────────


class TestDeterministicRepair:
    """Refused claims come back with a corrected version proposed from the
    passage the gate judged them against. No model, no generation: anchors
    into the passage pick the replacement, closest to the licensed neighbor
    wins, ties break by passage position.
    """

    def _rag(self, corpus):
        rag = StructureRAG()
        rag.add_document(corpus)
        return rag

    def test_fabricated_word_replaced_from_passage(self):
        rag = self._rag(
            "The turbine uses a bronze bearing. The pump moves water uphill.")
        report = rag.verify_answer("The turbine uses a titanium bearing.")
        repair = report["hallucinations"][0]["repair"]
        assert repair["text"] == "The turbine uses a bronze bearing."
        assert repair["replacements"] == [{"from": "titanium", "to": "bronze"}]
        assert repair["source"]["content"] == "The turbine uses a bronze bearing ."
        assert repair["source"]["document_id"] == "doc_1"

    def test_wrong_number_repaired(self):
        rag = self._rag("The turbine spins at 3,000 RPM.")
        report = rag.verify_answer("The turbine spins at 5000 RPM.")
        repair = report["hallucinations"][0]["repair"]
        assert repair["replacements"] == [{"from": "5000", "to": "3000"}]
        assert repair["text"] == "The turbine spins at 3000 RPM."

    def test_unrepairable_terms_stay_untouched(self):
        """The repair only uses the one passage the gate judged the claim
        against. A term that passage cannot fix is left as-is, honestly."""
        rag = self._rag("The turbine spins at 3,000 RPM.")
        report = rag.verify_answer(
            "The turbine spins at 5000 RPM with a titanium bearing.")
        repair = report["hallucinations"][0]["repair"]
        assert repair["replacements"] == [{"from": "5000", "to": "3000"}]
        assert "titanium" in repair["text"]

    def test_verified_claim_gets_no_repair(self):
        rag = self._rag("The turbine spins at 3,000 RPM.")
        result = rag.verifier.verify_claim(
            Claim(id="c", text="The turbine spins at 3,000 RPM.",
                  start_pos=0, end_pos=31))
        assert result.is_verified
        assert result.repair is None

    def test_no_supporting_passage_no_repair(self):
        rag = self._rag("The turbine spins at 3,000 RPM.")
        result = rag.verifier.verify_claim(
            Claim(id="c", text="Quantum dragons dance nightly.",
                  start_pos=0, end_pos=28))
        assert result.repair is None

    def test_repair_reaches_to_dict_and_report(self):
        rag = self._rag("The turbine uses a bronze bearing.")
        claim = "The turbine uses a titanium bearing."
        result = rag.verifier.verify_claim(
            Claim(id="c", text=claim, start_pos=0, end_pos=len(claim)))
        assert result.to_dict()["repair"] == result.repair
        report = rag.verify_answer(claim)
        assert report["hallucinations"][0]["repair"]["text"] == \
            "The turbine uses a bronze bearing."


# ── Corpus-level auditing (RAGTruth protocol) ────────────────────────────


class TestCorpusLevelVerification:
    """verify_*_against_corpus: the whole corpus is one evidence passage.

    For RAG-style auditing a summary sentence legitimately synthesizes facts
    scattered across the source, so per-sentence licensing would refuse it.
    In this mode ordinary paraphrased vocabulary is tolerated and only
    salient terms - proper nouns and numbers - can make a claim ungrounded.
    Numbers must come from a corpus sentence that shares at least two content
    words with the claim, so a wrong date next to the right story is caught
    even when the article mentions the wrong year elsewhere.
    """

    CORPUS = ("Anne Frank died of typhus in February 1945 at the "
              "Bergen-Belsen camp. The research was published in 2023 by the "
              "museum in Amsterdam. Noelle Velentzas and Asia Siddiqui were "
              "arrested in April.")

    def _rag(self):
        rag = StructureRAG()
        rag.add_document(self.CORPUS)
        return rag

    def test_summary_spanning_sentences_verifies(self):
        """A sentence synthesizing two corpus sentences: fine in corpus mode,
        refused by the per-passage gate."""
        rag = self._rag()
        claim = "Anne Frank died of typhus and the research was published."
        assert rag.verifier.verify_claim_against_corpus(claim).is_verified
        assert not rag.verifier.verify_claim(
            Claim(id="c", text=claim, start_pos=0, end_pos=len(claim))
        ).is_verified

    def test_wrong_date_next_to_right_story_is_caught(self):
        rag = self._rag()
        result = rag.verifier.verify_claim_against_corpus(
            "Anne Frank died of typhus in February 2022.")
        assert "2022" in result.unverified_numbers
        assert not result.is_verified
        # The refused number also shows up as an ungrounded span.
        assert any("2022" in s.terms for s in result.spans
                   if not s.grounded)

    def test_fabricated_proper_noun_is_caught(self):
        rag = self._rag()
        result = rag.verifier.verify_claim_against_corpus(
            "Anne Frank died at the Bergen-Belsen camp near Hanover.")
        assert "hanover" in result.unexplained_terms
        assert not result.is_verified

    def test_paraphrased_common_word_is_tolerated(self):
        """Corpus says 'arrested'; a paraphrase saying 'arrests' does not
        refuse the claim in auditing mode."""
        rag = self._rag()
        result = rag.verifier.verify_claim_against_corpus(
            "Noelle Velentzas and Asia Siddiqui faced arrest in April.")
        assert result.is_verified

    def test_claim_offsets_map_spans_to_the_response(self):
        rag = self._rag()
        text = "Anne Frank died of typhus in February 2022. She was 15."
        results = rag.verifier.verify_text_against_corpus(text)
        assert len(results) == 2
        first = results[0]
        assert text[first.claim_start_pos:first.claim_end_pos] == \
            "Anne Frank died of typhus in February 2022."
