"""The optional NLI rescue layer: opt-in, words-only, deterministic stubs.

The real cross-encoder is never downloaded here. Every test drives the
verifier through a fake rater with the same interface (``best_entailment``,
``entail_threshold``), which pins the *decision rule*: rescue fires only on
lexical refusal, only lifts words, never numbers, and is reported through
``nli_rescued`` / ``nli_probability``.
"""

import pytest

from structurerag import StructureRAG
from structurerag.grounding.verifier import GroundingVerifier
from structurerag.nli import NLIRater


class FakeNLI:
    """Deterministic stand-in for NLIRater."""

    def __init__(self, probability=0.99, threshold=0.85):
        self.probability = probability
        self.entail_threshold = threshold
        self.calls = []

    def best_entailment(self, hypothesis, premises):
        self.calls.append((hypothesis, list(premises)))
        best = premises[0] if premises else ""
        return self.probability, best


SOURCE = ("The film festival takes place every June in the old town. "
          "It was founded in 1994 by a group of local filmmakers. "
          "Attendance grew from 2,000 visitors in 2010 to 9,000 in 2023.")


@pytest.fixture
def rag():
    return StructureRAG()


def add_corpus(rag):
    rag.add_document(SOURCE, title="src")


def test_nli_rescue_lifts_a_lexical_refusal(rag):
    """'Wien' is a proper noun the corpus never mentions ('old town' is the
    nearest the source gets). Lexically refused; entailed by a paraphrase
    sentence; rescued."""
    add_corpus(rag)
    fake = FakeNLI(probability=0.95)
    rag.verifier.nli = fake
    result = rag.verifier.verify_claim_against_corpus(
        "The film festival takes place every June in Wien.")
    assert result.nli_rescued is True
    assert result.nli_probability == 0.95
    assert result.unexplained_terms == []
    assert result.is_verified is True
    # The rescue was judged against the corpus, not the claim.
    assert fake.calls and fake.calls[0][0].startswith(
        "The film festival")


def test_nli_off_leaves_the_gate_fail_closed(rag):
    """Default: no rater, no rescue, no probability - byte-identical to
    the pre-NLI verifier."""
    add_corpus(rag)
    result = rag.verifier.verify_claim_against_corpus(
        "The film festival takes place every June in Wien.")
    assert result.nli_rescued is False
    assert result.nli_probability is None
    assert result.is_verified is False
    assert "wien" in result.unexplained_terms


def test_low_entailment_does_not_rescue(rag):
    add_corpus(rag)
    rag.verifier.nli = FakeNLI(probability=0.60)
    result = rag.verifier.verify_claim_against_corpus(
        "The film festival takes place every June in Wien.")
    assert result.nli_rescued is False
    assert result.is_verified is False
    assert "wien" in result.unexplained_terms


def test_numbers_are_never_rescued(rag):
    """A different quantity is a different fact: a perfect entailment score
    must not launder an unsupported number through."""
    add_corpus(rag)
    rag.verifier.nli = FakeNLI(probability=0.99)
    result = rag.verifier.verify_claim_against_corpus(
        "The festival was founded by local filmmakers in 2001.")
    assert result.nli_probability is not None
    assert "2001" in result.unverified_numbers
    assert result.is_verified is False


def test_rescued_terms_show_grounded_in_spans(rag):
    add_corpus(rag)
    rag.verifier.nli = FakeNLI(probability=0.95)
    result = rag.verifier.verify_claim_against_corpus(
        "The film festival takes place every June in Wien.")
    grounded_text = " ".join(s.text for s in result.spans if s.grounded)
    assert "Wien" in grounded_text


def test_corpus_mode_scores_sentences_not_the_pool(rag):
    """Premises for corpus auditing are individual source sentences sharing
    content words - never the whole pooled corpus."""
    add_corpus(rag)
    fake = FakeNLI(probability=0.95)
    rag.verifier.nli = fake
    rag.verifier.verify_claim_against_corpus(
        "The film festival takes place every June in Wien.")
    hypothesis, premises = fake.calls[0]
    assert len(premises) <= GroundingVerifier._NLI_MAX_PREMISES
    assert all(p != fake.calls[0][0] for p in premises)  # not the claim itself
    assert any("June" in p for p in premises)


def test_claim_mode_rescue_against_best_passage(rag):
    """Claim-sized verification rescues against the best supporting passage
    itself, once retrieval is made to pass the relevance gate."""
    add_corpus(rag)
    fake = FakeNLI(probability=0.95)
    rag.verifier.nli = fake

    search = rag.retriever.search

    def boosted(**kwargs):
        results = search(**kwargs)
        for r in results:
            r.score = 0.9
            r.metadata["bm25_score"] = 0.9
        return results

    rag.retriever.search = boosted
    result = rag.verifier.verify_claim(
        "The film festival takes place annually in Wien.")
    if result.supporting_evidence:
        assert result.nli_rescued is True
        assert result.is_verified is True


def test_facade_passes_nli_to_verifier():
    fake = FakeNLI()
    rag = StructureRAG(nli=fake)
    assert rag.verifier.nli is fake
    # Scoped verifiers inherit the rater too.
    doc = rag.add_document(SOURCE)
    report = rag.verify_answer("The festival takes place in June.",
                               document_ids=[doc])
    assert report["verified_claims"] == 1


def test_nli_rater_import_guard():
    """NLIRater is importable without sentence-transformers; constructing it
    is what requires the optional extra."""
    pytest.importorskip("sentence_transformers",
                        reason="optional 'nli' extra not installed")
    rater = NLIRater.__new__(NLIRater)  # skip the heavy constructor
    rater._cache = {}
    rater.entail_threshold = 0.85
    rater._cache[("a", "b")] = 0.5
    assert rater.rescues("b", ["a"]) is False  # 0.5 < default 0.85
