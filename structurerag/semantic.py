"""
Semantic Expansion Module — merged v1/v2/v3.

Provides deterministic synonym recognition, phrase normalization,
and acronym expansion while maintaining core deterministic properties.
"""

import json
import re
from typing import Dict, List, Set, Tuple, Any
from dataclasses import dataclass, field


# ─── Synonym Handling ────────────────────────────────────────────────────────


@dataclass
class SynonymGroup:
    """A group of semantically equivalent terms with optional context awareness."""
    canonical: str
    synonyms: Set[str] = field(default_factory=set)
    contexts: Dict[str, Set[str]] = field(default_factory=dict)

    def all_terms(self) -> Set[str]:
        return {self.canonical} | self.synonyms

    def get_relevant(self, context: str = None) -> Set[str]:
        if context and context in self.contexts:
            return {self.canonical} | self.contexts[context]
        return self.all_terms()


class SemanticExpander:
    """Deterministic semantic expansion with context-aware synonyms and morphology."""

    def __init__(self):
        self.synonym_groups: Dict[str, SynonymGroup] = {}
        # Each rule is (suffix, replacement, min_stem_length).
        self.morphology_rules: List[Tuple[str, str, int]] = []

    def add_synonym(self, canonical: str, synonym: str, context: str = None):
        canonical = canonical.lower()
        synonym = synonym.lower()
        if canonical not in self.synonym_groups:
            self.synonym_groups[canonical] = SynonymGroup(canonical=canonical)
        group = self.synonym_groups[canonical]
        group.synonyms.add(synonym)
        if synonym not in self.synonym_groups:
            self.synonym_groups[synonym] = SynonymGroup(canonical=canonical, synonyms={canonical})
        if context:
            group.contexts.setdefault(context, set()).add(synonym)

    def add_morphology_rule(self, suffix: str, replacement: str = "",
                            min_stem_length: int = 3):
        """
        Register a suffix rule.

        A rule applies when the term ends with ``suffix`` and what remains is at
        least ``min_stem_length`` characters. The guard stops short common words
        from being shredded ("is" -> "i").
        """
        self.morphology_rules.append((suffix, replacement, min_stem_length))

    def morphological_variants(self, term: str) -> Set[str]:
        """Suffix-stripped forms of a term. Rules only ever shorten, never extend."""
        term = term.lower()
        variants = set()
        for suffix, replacement, min_stem_length in self.morphology_rules:
            if not suffix or len(term) <= len(suffix) or not term.endswith(suffix):
                continue
            stem = term[:-len(suffix)]
            if len(stem) < min_stem_length:
                continue
            variants.add(stem + replacement)
        return variants

    def expand_term(self, term: str, context: str = None) -> Set[str]:
        term = term.lower()
        results = {term}
        if term in self.synonym_groups:
            results.update(self.synonym_groups[term].get_relevant(context))
        results.update(self.morphological_variants(term))
        return results

    def expand_query(self, query: str, context: str = None) -> Tuple[List[str], Dict[str, List[str]]]:
        tokens = re.findall(r'\b\w+\b', query.lower())
        expanded_terms = []
        expansion_map = {}
        for token in tokens:
            # sorted() makes the expansion order deterministic across
            # processes: expand_term returns a set, whose iteration order
            # follows the hash seed.
            expansions = sorted(self.expand_term(token, context))
            expanded_terms.extend(expansions)
            expansion_map[token] = expansions
        seen = set()
        unique = []
        for term in expanded_terms:
            if term not in seen:
                seen.add(term)
                unique.append(term)
        return unique, expansion_map

    def load_from_dict(self, synonym_dict: Dict[str, Any]):
        for canonical, data in synonym_dict.items():
            if isinstance(data, dict):
                for synonym in data.get('synonyms', []):
                    self.add_synonym(canonical, synonym)
                for ctx, ctx_synonyms in data.get('contexts', {}).items():
                    for synonym in ctx_synonyms:
                        self.add_synonym(canonical, synonym, context=ctx)
            else:
                for synonym in data:
                    self.add_synonym(canonical, synonym)

    def load_from_file(self, filepath: str):
        with open(filepath, 'r', encoding='utf-8') as f:
            self.load_from_dict(json.load(f))

    def save_to_file(self, filepath: str):
        data = {}
        for canonical, group in self.synonym_groups.items():
            data[canonical] = list(group.synonyms - {canonical})
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, sort_keys=True)

    def get_statistics(self) -> Dict[str, int]:
        total_groups = len(self.synonym_groups)
        total_synonyms = sum(len(g.synonyms) for g in self.synonym_groups.values())
        return {
            'total_groups': total_groups,
            'total_synonyms': total_synonyms,
            'average_synonyms_per_group': total_synonyms / max(1, total_groups)
        }


# ─── Phrase Matching & Normalization ─────────────────────────────────────────


@dataclass
class PhrasePattern:
    """A recognized phrase pattern with normalization."""
    pattern: str
    canonical_form: str
    synonyms: Set[str] = field(default_factory=set)
    priority: int = 0

    def matches(self, text: str) -> bool:
        text_lower = text.lower()
        return self.pattern.lower() in text_lower or any(s in text_lower for s in self.synonyms)


class PhraseMatcher:
    """Pattern matcher for phrase normalization, acronym expansion, and synonyms."""

    def __init__(self):
        self.patterns: Dict[str, PhrasePattern] = {}
        self.acronym_map: Dict[str, str] = {}
        self.full_to_acronym: Dict[str, str] = {}

    def add_pattern(self, pattern: str, canonical: str = None,
                   synonyms: List[str] = None, priority: int = 0):
        canonical = canonical or pattern
        self.patterns[pattern.lower()] = PhrasePattern(
            pattern=pattern, canonical_form=canonical,
            synonyms=set(s.lower() for s in (synonyms or [])), priority=priority
        )

    def add_acronym(self, full_form: str, acronym: str):
        # Keys are stored lowercased: queries are lowercased before lookup,
        # so an uppercase key could never match (see normalize_query).
        self.acronym_map[acronym.lower()] = full_form.lower()
        self.full_to_acronym[full_form.lower()] = acronym.upper()

    def find_patterns(self, text: str) -> List[Tuple[str, str, float]]:
        text_lower = text.lower()
        matches = []
        for pattern, pp in self.patterns.items():
            if pp.matches(text_lower):
                if pattern in text_lower:
                    confidence = 1.0
                elif any(s in text_lower for s in pp.synonyms):
                    confidence = 0.85
                else:
                    confidence = 0.7
                matches.append((pattern, pp.canonical_form, confidence))
        matches.sort(key=lambda x: (self.patterns[x[0]].priority, x[2]), reverse=True)
        return matches

    @staticmethod
    def _replace_whole_word(text: str, term: str, replacement: str) -> str:
        """Replace ``term`` only at word boundaries ('rag' never hits 'storage')."""
        return re.sub(rf'\b{re.escape(term)}\b', replacement, text)

    def normalize_query(self, query: str) -> Tuple[str, List[Tuple[str, str]]]:
        # Expand acronyms first. Keys are lowercase and iterated in sorted
        # order so the result is identical in every process, regardless of
        # the hash seed.
        normalized = query.lower()
        replacements = []
        for acronym in sorted(self.acronym_map):
            full_form = self.acronym_map[acronym]
            if re.search(rf'\b{re.escape(acronym)}\b', normalized):
                normalized = self._replace_whole_word(normalized, acronym, full_form)
                replacements.append((acronym, full_form))
        # Apply phrase patterns
        for original, canonical, _ in self.find_patterns(normalized):
            if original != canonical and re.search(rf'\b{re.escape(original)}\b', normalized):
                normalized = self._replace_whole_word(normalized, original, canonical)
                replacements.append((original, canonical))
        return normalized, replacements

    def expand_query_with_patterns(self, query: str) -> Tuple[str, List[Tuple[str, str]]]:
        return self.normalize_query(query)


# ─── Default Dictionaries ────────────────────────────────────────────────────

DEFAULT_SYNONYM_DICT = {
    "retrieval": {"synonyms": ["search", "find", "locate", "query", "fetch"],
                  "contexts": {"database": ["query", "fetch"], "information": ["search", "find"]}},
    "generation": ["create", "produce", "generate", "synthesize"],
    "embedding": ["vector", "representation", "encoding", "projection"],
    "deterministic": ["predictable", "consistent", "reproducible"],
    "structure": ["format", "organization", "hierarchy"],
    "matching": ["compare", "match", "align"],
    "similarity": ["resemblance", "likeness", "comparable"],
    "semantic": ["meaning", "interpretation", "context"],
    "system": {"synonyms": ["platform", "framework", "architecture", "solution"],
               "contexts": {"software": ["platform", "framework"], "design": ["architecture"]}},
    "method": ["approach", "technique", "way", "strategy"],
    "process": ["procedure", "workflow", "operation", "mechanism"],
    "feature": ["characteristic", "attribute", "property", "aspect"],
    "component": ["part", "element", "module"],
    "model": ["framework", "structure", "representation"],
    "transform": ["convert", "change", "modify"],
    "analyze": ["examine", "inspect", "evaluate"],
    "identify": ["recognize", "detect", "find"],
    "extract": ["retrieve", "pull", "obtain"],
    "accurate": ["precise", "correct", "exact"],
    "efficient": ["fast", "quick", "optimized"],
    "reliable": ["consistent", "dependable", "stable"],
    "document": ["text", "content", "passage", "file"],
    "sentence": ["statement", "clause", "utterance"],
    "paragraph": ["section", "block", "chunk", "segment"],
    "word": ["term", "token", "string"],
    "use": ["utilize", "employ", "apply", "leverage"],
    "provide": ["offer", "give", "deliver", "supply"],
    "enable": ["allow", "permit", "facilitate"],
    "fast": ["quick", "rapid", "efficient", "swift"],
    "traceability": ["tracking", "audit trail", "lineage"],
}

DEFAULT_PATTERNS = {
    "structure based": {"canonical": "structure-based", "priority": 10},
    "embedding based": {"canonical": "embedding-based", "priority": 10},
    "vector similarity": {"canonical": "vector-similarity", "synonyms": ["cosine similarity", "semantic similarity"]},
    "machine learning": {"canonical": "ml", "synonyms": ["ml", "ai", "deep learning"]},
    "natural language processing": {"canonical": "nlp", "synonyms": ["nlp", "language processing"]},
    "information retrieval": {"canonical": "ir", "synonyms": ["ir", "document retrieval"]},
    "retrieval augmented generation": {"canonical": "rag", "synonyms": ["rag"]},
    "knowledge base": {"canonical": "knowledge-base", "synonyms": ["kb", "database", "repository"]},
    "hallucination detection": {"canonical": "hallucination-detection", "synonyms": ["hallucination", "verification"]},
}

DEFAULT_ACRONYMS = [
    ("retrieval augmented generation", "RAG"),
    ("machine learning", "ML"),
    ("natural language processing", "NLP"),
    ("information retrieval", "IR"),
    ("large language model", "LLM"),
    ("artificial intelligence", "AI"),
    ("deep learning", "DL"),
    ("knowledge base", "KB"),
    ("state of the art", "SOTA"),
]


# ─── Factory Functions ───────────────────────────────────────────────────────

def create_default_expander() -> SemanticExpander:
    expander = SemanticExpander()
    expander.load_from_dict(DEFAULT_SYNONYM_DICT)
    # Longest suffix first, so "es" wins over "s" where both apply.
    expander.add_morphology_rule("es", "")
    expander.add_morphology_rule("s", "")
    # Past tense and gerund: without these, 'arrested' never licensed a claim
    # saying 'arrests'. Two 'ed' rules cover both verb classes ('arrested' ->
    # 'arrest', 'charged' -> 'charge'); 'ing' mirrors the trick.
    expander.add_morphology_rule("ied", "y", 4)
    expander.add_morphology_rule("ed", "", 4)
    expander.add_morphology_rule("ed", "e", 3)
    expander.add_morphology_rule("ing", "", 5)
    expander.add_morphology_rule("ing", "e", 4)
    return expander


def create_default_phrase_matcher() -> PhraseMatcher:
    matcher = PhraseMatcher()
    for pattern, config in DEFAULT_PATTERNS.items():
        matcher.add_pattern(
            pattern, canonical=config.get("canonical", pattern),
            synonyms=config.get("synonyms", []), priority=config.get("priority", 0)
        )
    for full_form, acronym in DEFAULT_ACRONYMS:
        matcher.add_acronym(full_form, acronym)
    return matcher


# ─── Backwards compatibility aliases ─────────────────────────────────────────

EnhancedSemanticExpander = SemanticExpander
EnhancedPhraseMatcher = PhraseMatcher
create_enhanced_expander = create_default_expander
create_enhanced_phrase_matcher = create_default_phrase_matcher