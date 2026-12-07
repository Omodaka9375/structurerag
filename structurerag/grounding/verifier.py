"""
Grounding Verifier: Verifies LLM claims against HSF knowledge base.

This is the core innovation - deterministic verification of LLM outputs
by checking if claims can be traced back to source structures.
"""

import re
from typing import List, Dict, Optional, Set, Any
from dataclasses import dataclass, field
from ..core.hsf import HolisticStructuralForm
from ..nli import NLIRater
from ..semantic import SemanticExpander, create_default_expander
from .retriever import StructureRetriever, SearchResult


@dataclass
class Claim:
    """A single claim extracted from text."""
    id: str
    text: str
    start_pos: int
    end_pos: int
    confidence: float = 1.0


@dataclass
class GroundingSpan:
    """A contiguous region of a claim, marked grounded or not.

    Offsets are character positions within the claim text (Claim.start_pos ..
    end_pos). ``terms`` lists the content words of an ungrounded span that no
    single passage licensed - the same words the licensing gate refused.
    """
    start: int
    end: int
    text: str
    grounded: bool
    terms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'start': self.start,
            'end': self.end,
            'text': self.text,
            'grounded': self.grounded,
            'terms': self.terms,
        }


@dataclass
class VerificationResult:
    """Result of verifying a claim against HSF."""
    claim_id: str
    claim_text: str
    is_verified: bool
    confidence: float
    supporting_evidence: List[SearchResult]
    contradicting_evidence: List[SearchResult]
    source_references: List[Dict[str, Any]]
    unexplained_terms: List[str] = field(default_factory=list)
    spans: List[GroundingSpan] = field(default_factory=list)
    unverified_numbers: List[str] = field(default_factory=list)
    repair: Optional[Dict[str, Any]] = None
    # True when the optional NLI rescue layer lifted a lexical refusal: the
    # gate could not license every term, but an entailment model judged the
    # best passage to entail the whole claim (a paraphrase, not a fabrication).
    nli_rescued: bool = False
    # Best entailment probability the rescue layer measured for this claim,
    # when an NLI rater is attached and the lexical gate refused terms. None
    # means the layer never scored the claim (no rater, or nothing refused).
    nli_probability: Optional[float] = None
    # Offsets of the claim inside the verified text, so claim-relative spans
    # can be mapped back to the coordinates of the full response.
    claim_start_pos: int = 0
    claim_end_pos: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'claim_id': self.claim_id,
            'claim_text': self.claim_text,
            'is_verified': self.is_verified,
            'confidence': self.confidence,
            'supporting_evidence': [e.to_dict() for e in self.supporting_evidence],
            'contradicting_evidence': [e.to_dict() for e in self.contradicting_evidence],
            'source_references': self.source_references,
            'unexplained_terms': self.unexplained_terms,
            'spans': [s.to_dict() for s in self.spans],
            'unverified_numbers': self.unverified_numbers,
            'repair': self.repair,
            'nli_rescued': self.nli_rescued,
            'nli_probability': self.nli_probability,
            'claim_start_pos': self.claim_start_pos,
            'claim_end_pos': self.claim_end_pos,
        }


class GroundingVerifier:
    """
    Verifies claims from LLM outputs against the HSF knowledge base.
    
    Key capabilities:
    - Extract claims from text
    - Match claims against structured knowledge
    - Detect hallucinations (unverified claims)
    - Provide source citations for verified claims
    - Calculate grounding confidence scores
    """
    
    def __init__(self, hsf: Optional[HolisticStructuralForm] = None,
                 retriever: Optional['StructureRetriever'] = None,
                 document_ids: Optional[List[str]] = None,
                 semantic_expander: Optional[SemanticExpander] = None,
                 nli: Optional[NLIRater] = None):
        """
        Args:
            hsf: The knowledge base to verify against. Optional when
                ``retriever`` is supplied; a corpus-wide verifier has no single
                document to name.
            retriever: Retriever to use. Pass the corpus-level retriever so
                verification scores sit on the same scale as search scores.
                Defaults to a private BM25 index over ``hsf`` alone.
            document_ids: Restrict evidence to these documents. Use alongside a
                shared corpus retriever to keep evidence inside one document.
            semantic_expander: Defines which paraphrases count as the same claim.
                The retriever's own expander is reused when one is available, so
                verification and retrieval agree on what a word means.
            nli: Optional semantic rescue layer (see nli.NLIRater). When a
                claim is refused by the lexical gate, the best available
                passage is re-judged by a small local entailment model; a
                high entailment probability lifts the refusal. Numbers are
                never rescued: a different quantity is a different fact.
        """
        if hsf is None and retriever is None:
            raise ValueError("GroundingVerifier needs either hsf or retriever")

        self.hsf = hsf
        self.document_ids = list(document_ids) if document_ids is not None else None
        self.retriever = retriever or StructureRetriever(hsf)
        self.semantic_expander = (
            semantic_expander
            or getattr(self.retriever, 'semantic_expander', None)
            or create_default_expander()
        )
        self.nli = nli
    
    @staticmethod
    def _relevance(result: SearchResult) -> float:
        """Retrieval-scale relevance of a result, even after reranking.

        Rerankers replace ``SearchResult.score`` with their own scale (a 0-1
        heuristic composite or a squashed cross-encoder logit). The BM25
        score rides along in metadata, so relevance thresholds and confidence
        stay on the retrieval scale regardless of reranking.
        """
        return float(result.metadata.get('bm25_score', result.score))

    def _corpus_evidence(self) -> Optional[SearchResult]:
        """The whole indexed corpus as one synthetic evidence passage."""
        texts = [t for t in self.retriever.inverted_index.feature_texts.values()
                 if t and t.strip()]
        if not texts:
            return None
        return SearchResult(
            feature_id="corpus", feature_type="corpus",
            content=" ".join(texts), score=1.0, path=["corpus"],
            metadata={"document_id": "corpus"},
        )

    def verify_claim_against_corpus(self, claim_text: str) -> VerificationResult:
        """Verify a claim against the ENTIRE corpus pooled as one passage.

        ``verify_claim`` demands that one sentence entail the whole claim -
        right for claim-sized checks, wrong for RAG auditing, where a summary
        sentence legitimately synthesizes facts scattered across the source
        document. This is the documented counterpart: every content term may
        be licensed from anywhere in the corpus. The antonym contradiction
        check is NOT run here - a news article legitimately contains both
        sides of a contrast - so textual conflicts surface only through the
        salience gate (fabricated proper nouns) and the corpus-story number
        check. Used for span-level hallucination detection
        (see benchmarks/ragtruth.py).
        """
        evidence = self._corpus_evidence()
        if evidence is None:
            claim = Claim(id="claim_0", text=claim_text,
                          start_pos=0, end_pos=len(claim_text))
            return self.verify_claim(claim)
        return self.verify_claim(claim_text, evidence_override=evidence)

    def verify_text_against_corpus(self, text: str,
                                   claim_extraction_method: str = "sentence"
                                   ) -> List[VerificationResult]:
        """verify_text, but every claim is judged against the whole corpus."""
        evidence = self._corpus_evidence()
        results = []
        for claim in self._extract_claims(text, claim_extraction_method):
            if evidence is None:
                results.append(self.verify_claim(claim))
            else:
                results.append(self.verify_claim(
                    claim, evidence_override=evidence))
        return results

    def verify_text(self, text: str, claim_extraction_method: str = "sentence") -> List[VerificationResult]:
        """
        Verify all claims in a text against the HSF.
        
        Args:
            text: The text containing claims to verify
            claim_extraction_method: How to extract claims ("sentence", "clause", "full")
            
        Returns:
            List of VerificationResult for each claim
        """
        claims = self._extract_claims(text, claim_extraction_method)
        results = []
        
        for claim in claims:
            result = self.verify_claim(claim)
            results.append(result)
        
        return results
    
    def verify_claim(self, claim, evidence_override: Optional[SearchResult] = None) -> VerificationResult:
        if isinstance(claim, str):
            claim = Claim(id="claim_0", text=claim,
                          start_pos=0, end_pos=len(claim))
        """
        Verify a single claim against the HSF.

        Verification requires that the claim content actually aligns with
        the retrieved evidence, not just that keywords overlap. A claim
        that contradicts the source is rejected even if many words match.

        Args:
            claim: The claim to verify

        Returns:
            VerificationResult with verification status and evidence
        """
        if evidence_override is not None:
            # Corpus-level mode: the evidence is fixed, no retrieval. The
            # contradiction check below still runs against its content.
            supporting = [evidence_override]
            contradicting = []
        else:
            # Search for relevant evidence (broad search). Thresholds sit on the
            # squashed score scale: see grounding/SCORING.md for raw equivalents.
            search_results = self.retriever.search(
                query=claim.text,
                top_k=5,
                fuzzy_threshold=0.20,
                document_ids=self.document_ids,
            )

            # Classify each result. Anything left unexplained is handled by the
            # licensing gate below, not by this loop.
            supporting = []
            contradicting = []

            for result in search_results:
                if self._has_conflict(claim.text, result.content):
                    contradicting.append(result)
                elif self._relevance(result) >= 0.35:
                    supporting.append(result)

        # Licensing is per passage, never pooled. Pooling across retrieved
        # passages would let a term be "explained" by an unrelated sentence: a
        # claim about water could borrow 'increases' from a sentence about
        # coffee. One passage must account for the whole claim.
        salient_only = evidence_override is not None
        unexplained, best_vocab, best_result = self._best_passage_grounding(
            claim.text, supporting, salient_only=salient_only)

        # Optional semantic rescue: only where the lexical gate refused, and
        # only for words. If the best available passage *entails* the claim,
        # the refusal was a paraphrase the synonym list did not know, not a
        # fabrication. Numbers are never rescued - a different quantity is a
        # different fact, and their deterministic check runs below.
        rescued_terms: Set[str] = set()
        nli_rescued = False
        nli_probability: Optional[float] = None
        if self.nli is not None and best_result is not None and unexplained:
            premises = self._nli_premises(
                claim.text, evidence_override, best_result)
            nli_probability, _ = self.nli.best_entailment(
                claim.text, premises)
            if nli_probability >= self.nli.entail_threshold:
                rescued_terms = set(unexplained)
                unexplained = set()
                nli_rescued = True

        corpus_sentences = None
        verified_numbers = None
        if salient_only and evidence_override is not None:
            corpus_sentences = self._split_sentences(
                self._normalize_text(evidence_override.content))
        unverified_numbers = self._unverified_numbers(
            claim.text, best_result, corpus_sentences=corpus_sentences)
        if salient_only:
            # Numbers the corpus-story check accepted keep their grounded
            # spans; refused ones show up ungrounded.
            verified_numbers = (set(self._extract_numbers(claim.text))
                                - set(unverified_numbers))
        spans = self._grounding_spans(claim.text, best_vocab,
                                      salient_only=salient_only,
                                      verified_numbers=verified_numbers,
                                      rescued_terms=rescued_terms)

        confidence = self._calculate_confidence(claim, supporting, contradicting, unexplained)
        is_verified = (
            len(supporting) > 0
            and len(contradicting) == 0
            and not unexplained
            and not unverified_numbers
            and confidence >= 0.35
        )

        # Deterministic repair: only for refused claims, and only proposed
        # against the one passage the gate judged the claim against. A
        # contradicted claim gets no repair - nothing trustworthy to aim at.
        repair = None
        if not is_verified and best_result is not None:
            repair = self._suggest_repair(
                claim.text, set(unexplained), set(unverified_numbers),
                best_result, best_vocab)

        # Build source references
        source_refs = []
        for result in supporting[:3]:
            source_refs.append({
                'feature_id': result.feature_id,
                'feature_type': result.feature_type,
                'content': result.content,
                'path': result.path,
                'relevance_score': result.score,
                'document_id': result.metadata.get('document_id')
            })

        return VerificationResult(
            claim_id=claim.id,
            claim_text=claim.text,
            is_verified=is_verified,
            confidence=confidence,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            source_references=source_refs,
            unexplained_terms=sorted(unexplained),
            spans=spans,
            unverified_numbers=unverified_numbers,
            repair=repair,
            nli_rescued=nli_rescued,
            nli_probability=nli_probability,
            claim_start_pos=claim.start_pos,
            claim_end_pos=claim.end_pos,
        )
    
    def _extract_claims(self, text: str, method: str) -> List[Claim]:
        """Extract individual claims from text."""
        claims = []
        
        if method == "sentence":
            # Split by sentence boundaries
            sentences = re.split(r'(?<=[.!?])\s+', text)
            cursor = 0
            for i, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if sentence and len(sentence) > 10:  # Skip very short sentences
                    # find() from the cursor: a repeated sentence maps to its
                    # own occurrence, not all of them to the first.
                    start = text.find(sentence, cursor)
                    if start == -1:
                        start = text.find(sentence)
                    if start != -1:
                        cursor = start + len(sentence)
                    claim = Claim(
                        id=f"claim_{i}",
                        text=sentence,
                        start_pos=start,
                        end_pos=start + len(sentence)
                    )
                    claims.append(claim)
        
        elif method == "clause":
            # Split by clauses (simplified)
            clauses = re.split(r'[,;:]\s+', text)
            cursor = 0
            for i, clause in enumerate(clauses):
                clause = clause.strip()
                if clause and len(clause) > 20:
                    start = text.find(clause, cursor)
                    if start == -1:
                        start = text.find(clause)
                    else:
                        cursor = start + len(clause)
                    claim = Claim(
                        id=f"claim_{i}",
                        text=clause,
                        start_pos=start,
                        end_pos=start + len(clause)
                    )
                    claims.append(claim)
        
        else:  # full
            # Treat entire text as one claim
            claims.append(Claim(
                id="claim_full",
                text=text,
                start_pos=0,
                end_pos=len(text)
            ))
        
        return claims
    
    # ── Negation / antonym dictionaries for contradiction detection ────────

    _NEGATION_WORDS = frozenset({
        'not', 'no', 'never', 'neither', 'nor', 'cannot', 'unable',
        'without', 'lack', 'lacks', 'lacking', 'absent',
        "don't", "doesn't", "didn't", "won't", "wouldn't", "isn't",
        "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
    })

    # Phrases that negate whatever follows them
    _NEGATION_PHRASES = [
        'instead of', 'rather than', 'as opposed to', 'unlike',
        'not use', 'not using', 'does not use', 'without using',
        'no need for', 'eliminates the need for', 'replaces',
    ]

    _ANTONYM_PAIRS = [
        ('deterministic', 'non-deterministic'), ('deterministic', 'stochastic'),
        ('deterministic', 'probabilistic'),
        ('structure-based', 'embedding-based'), ('structure', 'embedding'),
        ('structural', 'embedding'), ('structural', 'vector'),
        ('lossless', 'lossy'),
        ('fast', 'slow'), ('efficient', 'inefficient'),
        ('exact', 'approximate'), ('precise', 'imprecise'),
        ('include', 'exclude'),
        ('enable', 'disable'), ('allow', 'prevent'),
        ('increase', 'decrease'), ('improve', 'degrade'),
    ]

    _STOP_WORDS = frozenset({
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'shall', 'can',
        'and', 'or', 'but', 'if', 'of', 'at', 'by', 'for', 'with',
        'about', 'to', 'from', 'in', 'on', 'that', 'this', 'it',
        'its', 'as', 'into', 'through',
        # Pronouns, relatives, and connectors carry no grounding signal; left
        # in, a summary sentence was refused over 'who' or 'which'.
        'who', 'whom', 'whose', 'which', 'what', 'when', 'where', 'why',
        'how', 'they', 'them', 'their', 'there', 'these', 'those', 'we',
        'our', 'you', 'your', 'he', 'she', 'his', 'her', 'him', 'i', 'me',
        'my', 'also', 'than', 'then', 'so', 'such', 'very', 'own', 'same',
        'other', 'some', 'any', 'all', 'more', 'most', 'while', 'because',
        'both', 'each', 'few', 'again', 'further', 'once', 'here',
        # Discourse connectors: flagged constantly on news text, never the
        # hallucination itself.
        'despite', 'however', 'due', 'including', 'over', 'before',
        'after', 'now', 'still', 'already', 'according', 'per', 'among',
        'against', 'between', 'during', 'without', 'within', 'across',
        'toward', 'towards', 'upon', 'along', 'since', 'until', 'whether',
        'though', 'although', 'yet', 'instead', 'rather', 'therefore',
        'moreover', 'furthermore', 'additionally', 'overall', 'currently',
        'recently', 'later', 'earlier', 'soon',
    })

    # A number possibly grouped with thousands commas and/or decimal:
    # '3,000', '3000', '3.5', '1,500.25'. Tried before the word pattern so a
    # number is one token, never split at its comma.
    _TOKEN_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b|\b\w+(?:'\w+)?\b")

    # Bare numbers for the dedicated number check.
    _NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

    # Cap on how many corpus sentences the NLI rescue scores per refused
    # claim - one bounded batch, whatever the article length.
    _NLI_MAX_PREMISES = 12

    @staticmethod
    def _canonicalize_numbers(text: str) -> str:
        """Collapse number spellings so comparisons are exact yet fair.

        '3,000' == '3000', '007' == '7', '3.50' == '3.5'. Verifier-side only;
        stored text is never touched. Unit conversion is deliberately out of
        scope: '3 km' does not satisfy '3000 m'.
        """
        text = re.sub(r'(?<=\d)\s*,\s*(?=\d)', '', text)  # '3 , 000' -> '3,000'
        text = re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', text)  # '3 . 50' -> '3.50'
        text = re.sub(r'(?<=\d),(?=\d)', '', text)        # 3,000 -> 3000
        # 007 -> 7 (not 0.5: no stripping after a digit or decimal point)
        text = re.sub(r'(?<![\d.])0+(\d)', r'\1', text)
        text = re.sub(r'(\d+)\.(\d*?)0+\b', r'\1.\2', text)  # 3.50 -> 3.5
        text = re.sub(r'(\d+)\.(?!\d)', r'\1', text)      # 3. -> 3
        return text

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Comparison-side text normalization: numbers, possessives, U.S."""
        text = GroundingVerifier._canonicalize_numbers(text.lower())
        # "Clinton's" is stored as 'clinton' + "'" + 's' by the builder, so a
        # claim possessive must shed its 's to meet it.
        text = re.sub(r"(?<=\w)'s\b", "", text)
        # 'U.S.' and 'u.s' tokenize apart; the corpus usually has one form.
        text = re.sub(r"\bu\.s(?=[^\w]|\Z)", "us", text)
        return text

    @staticmethod
    def _canonical_token(token: str) -> str:
        """Token-level counterpart of _normalize_text."""
        token = token.lower()
        if any(ch.isdigit() for ch in token):
            token = GroundingVerifier._canonicalize_numbers(token)
        token = re.sub(r"(?<=\w)'s$", "", token)
        if token in ("u.s", "u.s."):
            token = "us"
        return token

    def _tokenize_for_comparison(self, text: str) -> set:
        """Tokenize text into a lowercase word set for comparison.

        Number-aware: '3.5' and '3,000' are single tokens, and canonicalized
        so '3.50' in the corpus equals '3.5' in a claim.
        """
        return set(re.findall(self._TOKEN_RE, self._normalize_text(text)))

    def _tokenize_ordered(self, text: str) -> List[str]:
        """Same tokens as _tokenize_for_comparison, in original order."""
        return re.findall(self._TOKEN_RE, self._normalize_text(text))

    def _extract_numbers(self, text: str) -> List[str]:
        """Canonical number strings in text, in order of appearance."""
        return self._NUMBER_RE.findall(self._canonicalize_numbers(text.lower()))

    @staticmethod
    def _contains_term(tokens: set, text_lower: str, term: str) -> bool:
        """Whole-word presence of ``term``.

        Substring membership puts 'fast' inside 'breakfast' and 'exact'
        inside 'exactly', inventing contradictions out of unrelated words.
        """
        if re.fullmatch(r'\w+', term):
            return term in tokens
        # Multi-word / hyphenated terms: boundary match on the raw text.
        return re.search(rf'\b{re.escape(term)}\b', text_lower) is not None

    @staticmethod
    def _negation_covers_shared(negations: set, ordered: List[str],
                                shared: set) -> bool:
        """True when a negation word sits within a few words of a shared term."""
        for i, word in enumerate(ordered):
            if word in negations:
                if any(t in shared for t in ordered[i + 1:i + 5]):
                    return True
        return False

    def _is_negated_in_text(self, term: str, text: str) -> bool:
        """Check if a term is negated by a preceding phrase in the text."""
        text_lower = text.lower()
        term_lower = term.lower()
        if term_lower not in text_lower:
            return False
        for phrase in self._NEGATION_PHRASES:
            pattern = phrase + r'\s+(?:\w+\s+){0,3}' + re.escape(term_lower)
            if re.search(pattern, text_lower):
                return True
        return False

    def _has_conflict(self, claim: str, evidence: str) -> bool:
        """
        True when this evidence asserts the opposite of the claim.

        Detects two asymmetries: a negation carried by exactly one side while
        the rest of the content matches, and an antonym pair where each side
        carries a different member.

        This is an asymmetry detector, not a general contradiction detector.
        A single-verb reversal ("increases" versus "suppresses") carries no
        negation and no listed antonym pair, so it is not caught here; the
        licensing gate in _unexplained_terms is what refuses such a claim.
        """
        claim_words = self._tokenize_for_comparison(claim)
        evidence_words = self._tokenize_for_comparison(evidence)
        claim_ordered = self._tokenize_ordered(claim)
        evidence_ordered = self._tokenize_ordered(evidence)

        claim_negations = claim_words & self._NEGATION_WORDS
        evidence_negations = evidence_words & self._NEGATION_WORDS
        content_claim = claim_words - self._NEGATION_WORDS
        content_evidence = evidence_words - self._NEGATION_WORDS
        shared = content_claim & content_evidence

        # A negation only contradicts when it actually negates the content the
        # two texts share. A bare set difference fired on any negation word
        # anywhere: 'The kit has no case included. The charger is fast.' was
        # judged to contradict evidence that only says 'the charger is fast'.
        if shared:
            claim_negates_shared = self._negation_covers_shared(
                claim_negations, claim_ordered, shared)
            evidence_negates_shared = self._negation_covers_shared(
                evidence_negations, evidence_ordered, shared)
            if claim_negates_shared != evidence_negates_shared:
                return True

        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        for a, b in self._ANTONYM_PAIRS:
            a_in_claim = self._contains_term(claim_words, claim_lower, a)
            b_in_claim = self._contains_term(claim_words, claim_lower, b)
            a_in_ev = self._contains_term(evidence_words, evidence_lower, a)
            b_in_ev = self._contains_term(evidence_words, evidence_lower, b)

            # Each side asserts a different member of the pair.
            if a_in_claim and not b_in_claim and b_in_ev and not a_in_ev:
                return True
            if b_in_claim and not a_in_claim and a_in_ev and not b_in_ev:
                return True

            # Evidence carries both, one of them negated, and the claim asserts
            # the negated member outright.
            if a_in_ev and b_in_ev:
                if a_in_claim and not b_in_claim and self._is_negated_in_text(a, evidence):
                    return True
                if b_in_claim and not a_in_claim and self._is_negated_in_text(b, evidence):
                    return True

        return False

    def _normalize_terms(self, terms: Set[str]) -> Set[str]:
        """
        Widen a term set to everything it licenses, using the same expansion
        retrieval uses: the term itself, its morphological forms, and its
        synonym group. Both sides of the comparison go through this, so
        'embeddings' in a claim matches 'embedding' in the evidence.
        """
        out: Set[str] = set()
        for term in terms:
            out.add(term)
            out.update(self.semantic_expander.morphological_variants(term))
            group = self.semantic_expander.synonym_groups.get(term)
            if group is not None:
                out.update(group.all_terms())
        return out

    def _evidence_vocabulary(self, result: SearchResult) -> Set[str]:
        """Every content term one passage can account for."""
        words = self._tokenize_for_comparison(result.content)
        return self._normalize_terms(words - self._STOP_WORDS)

    def _best_passage_grounding(self, claim: str,
                                supporting: List[SearchResult],
                                salient_only: bool = False) -> tuple:
        """
        ``(unexplained_terms, best_passage_vocabulary, best_passage)``.

        Each supporting passage is tested alone and the best (fewest unexplained
        terms) wins; ties prefer the higher-scoring passage, so the result is
        reproducible. Grounding means *some* passage entails the claim, which one
        passage must do on its own. The winning passage is returned with its
        vocabulary, so span-level output and number checking judge the claim
        against the same passage the gate used.

        A hallucinated sentence usually reuses most of a real sentence and swaps
        in one word. Token overlap stays high, so overlap alone cannot find it;
        what survives is the word that came from nowhere. An antonym list cannot
        catch it either, because that word contradicts nothing - it is simply
        absent from the corpus. Per-term licensing does, and needs no list.
        """
        if not supporting:
            # Nothing was retrieved, so nothing in the claim is explained.
            return self._unexplained_terms(claim, set()), set(), None

        scored = [
            (self._unexplained_terms(claim, self._evidence_vocabulary(result),
                                     salient_only=salient_only),
             self._relevance(result),
             result)
            for result in supporting
        ]
        # Fewest unexplained terms wins; ties go to the higher-scoring passage.
        unexplained, _, best_result = min(
            scored, key=lambda triple: (len(triple[0]), -triple[1]))
        return unexplained, self._evidence_vocabulary(best_result), best_result

    def _unverified_numbers(self, claim: str, best_passage: Optional[SearchResult],
                            corpus_sentences: Optional[List[str]] = None
                            ) -> List[str]:
        """Numbers in the claim the evidence does not support.

        Numbers are compared canonically ('3,000' == '3000', '3.50' == '3.5',
        '007' == '7') and per passage, like every other term: the number must
        come from the same passage that accounts for the words. There is no
        fuzzy path for numbers - a claim of '5000 RPM' against a corpus of
        '3000 RPM' is a different fact, not a synonym away.

        With ``corpus_sentences`` (corpus-level auditing), the article as a
        whole is too generous a source - it mentions many years - so a number
        counts as verified only if it appears in a sentence that shares at
        least two content words with the claim, i.e. a sentence telling the
        same story. A claim of 'died in February 2022' next to a corpus
        sentence 'died ... before February 7, 1945' is refused even though the
        article elsewhere mentions 2022.
        """
        claim_numbers = self._extract_numbers(claim)
        if not claim_numbers:
            return []
        if best_passage is None:
            return claim_numbers
        if corpus_sentences is not None:
            claim_words = self._tokenize_for_comparison(claim) \
                - self._STOP_WORDS - set(self._extract_numbers(claim))
            present = set()
            for sentence in corpus_sentences:
                words = self._tokenize_for_comparison(sentence) \
                    - self._STOP_WORDS
                if len(words & claim_words) >= 2:
                    present.update(self._extract_numbers(sentence))
        else:
            present = set(self._extract_numbers(best_passage.content))
        # Keep order of appearance, drop duplicates.
        seen = set()
        out = []
        for number in claim_numbers:
            if number not in present and number not in seen:
                seen.add(number)
                out.append(number)
        return out

    def _grounding_spans(self, claim_text: str,
                         evidence_vocab: Set[str],
                         salient_only: bool = False,
                         verified_numbers: Optional[Set[str]] = None,
                         rescued_terms: Optional[Set[str]] = None
                         ) -> List[GroundingSpan]:
        """Mark the claim token by token: licensed by the best passage, or not.

        Contiguous tokens of the same status merge into one span. Stop words
        and negation words carry no grounding status of their own; they glue
        onto the surrounding spans, so the spans tile the claim from the first
        content word to the end of the text.
        """
        runs: List[List[Any]] = []  # [grounded, start, end, terms]
        for match in self._TOKEN_RE.finditer(claim_text):
            token = self._canonical_token(match.group(0))
            if token in self._STOP_WORDS or token in self._NEGATION_WORDS:
                if runs:
                    runs[-1][2] = match.end()
                continue
            if verified_numbers is not None and any(ch.isdigit() for ch in token):
                grounded = token in verified_numbers
            else:
                licensed = bool(self._normalize_terms({token}) & evidence_vocab)
                # A term the NLI rescue lifted counts as grounded: the best
                # passage was judged to entail the whole claim. In auditing
                # mode a paraphrased ordinary word is tolerated, not reported
                # as ungrounded; numbers and proper nouns always count.
                grounded = (licensed
                            or token in (rescued_terms or set())
                            or (salient_only
                                and not self._is_salient(token, claim_text)))
            if runs and runs[-1][0] == grounded:
                runs[-1][2] = match.end()
            else:
                if runs:
                    # Punctuation between spans belongs to the previous one.
                    runs[-1][2] = match.start()
                runs.append([grounded, match.start(), match.end(), []])
            if not grounded:
                runs[-1][3].append(token)
        if not runs:
            return []
        runs[-1][2] = len(claim_text)
        return [
            GroundingSpan(
                start=start, end=end, text=claim_text[start:end],
                grounded=grounded, terms=terms,
            )
            for grounded, start, end, terms in runs
        ]

    def _nli_premises(self, claim: str,
                      evidence_override: Optional[SearchResult],
                      best_result: SearchResult) -> List[str]:
        """Passages the NLI rescue judges the claim against.

        Claim-sized mode: the best supporting passage itself. Corpus-level
        auditing mode: the individual sentences of the pooled corpus that
        share at least one content word with the claim, most shared words
        first - the sentences that could plausibly be the source of the
        claim, capped so a long article costs one bounded batch. Entailment
        is judged per sentence, never pooled across sentences, like every
        other check in this library.
        """
        if evidence_override is None:
            return [best_result.content]
        claim_words = (self._tokenize_for_comparison(claim)
                       - self._STOP_WORDS - set(self._extract_numbers(claim)))
        scored = []
        for i, sentence in enumerate(self._split_sentences(
                evidence_override.content)):
            words = self._tokenize_for_comparison(sentence) - self._STOP_WORDS
            overlap = len(words & claim_words)
            if overlap:
                scored.append((-overlap, i, sentence))
        scored.sort()
        return [sentence for _, _, sentence in scored[:self._NLI_MAX_PREMISES]]

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Sentence split for corpus-story checks, tolerant of abbreviations.

        A fragment starting with a lowercase letter or digit is a continuation
        ('He died on Feb. 3, 2022, at home.' must not strand '2022' away from
        'died'), so it is merged back into the previous sentence.
        """
        sentences = []
        for fragment in re.split(r'(?<=[.!?])\s+', text):
            if not fragment:
                continue
            first = fragment[:1]
            if sentences and (first.islower() or first.isdigit()):
                sentences[-1] += " " + fragment
            else:
                sentences.append(fragment)
        return sentences

    @staticmethod
    def _is_salient(token: str, claim_text: str) -> bool:
        """Salient terms are the classic carriers of a fabricated fact.

        Numbers are always salient. A word is salient when it appears
        capitalized in the claim at a non-sentence-start position - a proper
        noun ('Noelle Velentzas', 'February'). Ordinary lowercase vocabulary
        ('decision', 'criticized') is not: summaries legitimately re-word, and
        flagging every paraphrase buries the signal. Claim-start capitals are
        deliberately NOT salient: QA answers routinely open with ordinary
        sentence words, and measuring on RAGTruth showed the precision loss
        outweighs the recall gain.
        """
        if any(ch.isdigit() for ch in token):
            return True
        for m in re.finditer(rf"\b{re.escape(token)}\b", claim_text,
                             re.IGNORECASE):
            prefix = claim_text[:m.start()]
            segment = re.split(r'[.!?!\n\"\u201d]\s*', prefix)[-1]
            if segment.strip() and m.group(0)[0].isupper():
                return True
        return False

    def _unexplained_terms(self, claim: str, evidence_vocab: Set[str],
                           salient_only: bool = False) -> Set[str]:
        """
        Content terms of ``claim`` not licensed by ``evidence_vocab``.

        A term is licensed when any of its own forms — the term itself, its
        morphological variants, or a member of its synonym group — is present.
        Both sides pass through _normalize_terms, so 'embeddings' in a claim is
        satisfied by 'embedding' in the passage.

        With ``salient_only`` (corpus-level auditing), ordinary vocabulary that
        happens to be paraphrased is tolerated; only numbers and proper nouns
        can make a claim ungrounded.
        """
        unexplained: Set[str] = set()
        for term in self._tokenize_for_comparison(claim) - self._STOP_WORDS:
            # One form in the evidence is enough; a claim term is not required
            # to appear in every one of its own forms.
            if self._normalize_terms({term}) & evidence_vocab:
                continue
            if salient_only and not self._is_salient(term, claim):
                continue
            unexplained.add(term)
        return unexplained

    def _calculate_confidence(self, claim: Claim,
                             supporting: List[SearchResult],
                             contradicting: List[SearchResult],
                             unexplained: Set[str]) -> float:
        """
        Confidence, damped by how much of the claim the corpus cannot explain.

        Retrieval scores are already capped at 1.0, so confidence without this
        damping reached 1.0 for sentences containing a fabricated term. A claim
        is trusted in proportion to the share of its own terms the evidence
        accounts for.
        """
        if contradicting:
            # Contradicting evidence dominates; confidence is near zero.
            return max(0.0, 0.1 - 0.05 * len(contradicting))

        if not supporting:
            return 0.0

        claim_terms = self._tokenize_for_comparison(claim.text) - self._STOP_WORDS
        if not claim_terms:
            return 0.0

        # Base confidence from the best supporting passage.
        base = max(self._relevance(s) for s in supporting)
        base += min(0.2, len(supporting) * 0.05)  # independent corroboration

        coverage = (len(claim_terms) - len(unexplained & claim_terms)) / len(claim_terms)
        return max(0.0, min(1.0, base * coverage))
    
    def _suggest_repair(self, claim_text: str, unexplained: Set[str],
                        unverified_numbers: Set[str],
                        best_result: SearchResult,
                        best_vocab: Set[str]) -> Dict[str, Any]:
        """Propose a corrected claim from the best supporting passage.

        For every refused term (unexplained word or unverified number) the
        claim's licensed content neighbors anchor into the passage; passage
        tokens sitting within two words of an anchor and absent from the claim
        are replacement candidates. Closest to the anchor wins, ties broken by
        passage position - no model, no generation, fully reproducible.

        Refused terms with no licensed neighbor stay untouched: the repair is
        honest about what it could not fix. The passage itself rides along as
        the citation the corrected sentence must be checked against.
        """
        def canonical(token: str) -> str:
            return self._canonical_token(token)

        def is_content(token: str) -> bool:
            return (token not in self._STOP_WORDS
                    and token not in self._NEGATION_WORDS)

        def is_licensed(token: str) -> bool:
            return bool(self._normalize_terms({token}) & best_vocab)

        claim_tokens = [(canonical(m.group(0)), m.start(), m.end())
                        for m in self._TOKEN_RE.finditer(claim_text)]
        claim_words = {tok for tok, _, _ in claim_tokens}
        repairable = set(unexplained) | set(unverified_numbers)

        passage = [canonical(m.group(0))
                   for m in self._TOKEN_RE.finditer(best_result.content)]
        positions: Dict[str, List[int]] = {}
        for i, tok in enumerate(passage):
            positions.setdefault(tok, []).append(i)

        rep_map: Dict[str, str] = {}
        first_at: Dict[str, int] = {}
        for target in sorted(repairable):
            best = None  # (anchor distance, passage position, candidate)
            for i, (tok, start, _) in enumerate(claim_tokens):
                if tok != target:
                    continue
                first_at.setdefault(target, start)
                for j in range(max(0, i - 2), min(len(claim_tokens), i + 3)):
                    if j == i:
                        continue
                    anchor = claim_tokens[j][0]
                    if not is_content(anchor) or not is_licensed(anchor):
                        continue
                    for pi in positions.get(anchor, []):
                        for pj in range(max(0, pi - 2), min(len(passage), pi + 3)):
                            cand = passage[pj]
                            if (cand in claim_words or not is_content(cand)
                                    or cand in repairable):
                                continue
                            ranked = (abs(pj - pi), pi, cand)
                            if best is None or ranked < best:
                                best = ranked
            if best is not None:
                rep_map[target] = best[2]

        corrected = claim_text
        if rep_map:
            for tok, start, end in reversed(claim_tokens):
                if tok in rep_map:
                    corrected = corrected[:start] + rep_map[tok] + corrected[end:]

        return {
            'text': corrected,
            'replacements': [
                {'from': target, 'to': rep_map[target]}
                for target in sorted(rep_map, key=lambda t: first_at[t])
            ],
            'source': {
                'content': best_result.content,
                'feature_id': best_result.feature_id,
                'path': best_result.path,
                'document_id': best_result.metadata.get('document_id'),
            },
        }

    def detect_hallucinations(self, text: str) -> List[Dict[str, Any]]:
        """
        Detect potentially hallucinated content in text.
        
        Returns list of unverified claims that may be hallucinations.
        """
        results = self.verify_text(text)
        
        hallucinations = []
        for result in results:
            if not result.is_verified and result.confidence < 0.5:
                hallucinations.append({
                    'claim': result.claim_text,
                    'confidence': result.confidence,
                    'unexplained_terms': result.unexplained_terms,
                    'spans': [s.to_dict() for s in result.spans],
                    'unverified_numbers': result.unverified_numbers,
                    'repair': result.repair,
                    'reason': 'No supporting evidence found in knowledge base',
                    'suggestion': 'Verify this claim against source documents'
                })
        
        return hallucinations
    
    def generate_citation_report(self, text: str) -> Dict[str, Any]:
        """
        Generate a comprehensive citation report for text.
        
        Shows which parts of the text are grounded and which are not.
        """
        results = self.verify_text(text)
        
        report = {
            'total_claims': len(results),
            'verified_claims': sum(1 for r in results if r.is_verified),
            'unverified_claims': sum(1 for r in results if not r.is_verified),
            'average_confidence': sum(r.confidence for r in results) / len(results) if results else 0,
            'claims': []
        }
        
        for result in results:
            report['claims'].append({
                'text': result.claim_text,
                'verified': result.is_verified,
                'confidence': result.confidence,
                'sources': result.source_references
            })
        
        return report
